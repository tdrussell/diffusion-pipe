"""Caching pass orchestration (design §9). One process per GPU; gloo only for barriers and small broadcasts.

Library entry point: run_caching(datasets, spec, opts). The CLI (cache_dataset.py) resolves the spec and calls this.
"""
import json
import math
import os
import pickle
import shutil
import socket
import sys
import tempfile
import time
import traceback
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.distributed as tdist

from . import records
from .buckets import bucket_group, group_suffix, target_rules
from .config import BatchConfig, DatasetConfig, DirectoryConfig
from .keys import hilo_to_key, keys_to_hilo
from .legacy import check_no_legacy_cache, delete_legacy_cache, legacy_cache_models
from .media import SkipItem, SourceMedia, describe_error, preprocess_item
from .plan import (FragmentBuilder, concat_fragments, empty_te_key, item_captions, latent_key, latent_store_dir,
                   load_manifest, model_dir, plan_dir, plan_fingerprint, te_key, te_store_dir, write_fragment)
from .scan import Manifest, SourceReader, ensure_manifest, listing_dir, listing_fingerprint
from .spec import DatasetSpec, LatentEncodeBatch, TextEncodeBatch, te_without_callables, validate_spec, without_callables
from .storage import LocalStorage, default_storage
from .store import (STATUS_OK, KeyIndex, StoreLock, StoreWriter, gc_plan, gc_store, merge_store, read_arrow,
                    read_record_bytes)

ITEM_CHUNK = 50_000


class CachingError(RuntimeError):
    """A caching process failed; every process was stopped."""


class RankFailed(RuntimeError):
    """Raised on the other ranks when a rank0_step fails on rank 0 (whose own error says what happened)."""


@dataclass
class CacheOptions:
    regenerate_cache: bool = False
    rescan: bool = False
    caching_batch_size: int = 8
    video_caching_batch_size: int = 1
    text_encoder_caching_batch_size: int = 32
    caching_num_workers: int = 8
    scan_threads: int | None = None     # None: per source disk (scan.scan_threads_for)
    commit_interval_s: float = 30.0
    pack_size_bytes: int = 2 << 30
    max_pending_bytes: int = 4 << 30
    batch_config: BatchConfig | None = None     # only for the summary (dropped-by-rounding column)
    progress: bool = True

    @classmethod
    def from_training_config(cls, t, **kw):
        return cls(caching_batch_size=t.caching_batch_size, video_caching_batch_size=t.video_caching_batch_size,
                   text_encoder_caching_batch_size=t.text_encoder_caching_batch_size,
                   caching_num_workers=t.caching_num_workers, scan_threads=t.scan_threads,
                   batch_config=BatchConfig.from_training_config(t, 1), **kw)


# ---------------------------------------------------------------- distributed helpers


class Dist:
    def __init__(self, rank: int, world: int, port: int | None):
        self.rank, self.world = rank, world
        self.enabled = world > 1
        if self.enabled:
            tdist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=world)

    def barrier(self):
        if self.enabled:
            tdist.barrier()

    def broadcast(self, obj):
        if not self.enabled:
            return obj
        lst = [obj]
        tdist.broadcast_object_list(lst, src=0)
        return lst[0]

    def gather(self, obj):
        if not self.enabled:
            return [obj]
        out = [None] * self.world
        tdist.all_gather_object(out, obj)
        return out

    def rank0_step(self, fn):
        """Run fn on rank 0; propagate its failure to every rank instead of hanging at a barrier."""
        err = None
        result = None
        if self.rank == 0:
            try:
                result = fn()
            except BaseException as e:  # noqa
                err = e
        status = self.broadcast(None if err is None else f'{type(err).__name__}: {err}')
        if err is not None:
            raise err
        if status is not None:
            raise RankFailed(f'rank 0 failed: {status}')
        return result

    def close(self):
        if self.enabled and tdist.is_initialized():
            tdist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def log(msg):
    print(f'[dataset_v2] {msg}', flush=True)


def _tqdm(total, desc, rank, enabled):
    from tqdm import tqdm
    return tqdm(total=total, desc=desc, position=rank, disable=not enabled or rank != 0, leave=True, dynamic_ncols=True)


# ---------------------------------------------------------------- run layout


@dataclass
class Group:
    """Directories sharing one manifest (same cache_dir and listing settings)."""
    key: tuple
    dirs: list                      # [DirectoryConfig]
    manifest: Manifest | None = None
    offset: int = 0                 # global work-group counter offset

    @property
    def d0(self) -> DirectoryConfig:
        return self.dirs[0]

    def partition(self, rank, world) -> np.ndarray:
        n = len(self.manifest)
        idx = np.arange(n, dtype=np.int64)
        return idx[(idx + self.offset) % world == rank]


def _dir_key(d: DirectoryConfig):
    from .plan import dir_plan_settings
    return (repr(d.listing_settings()), repr(dir_plan_settings(d)), d.cache_dir)


def collect_directories(datasets) -> list[DirectoryConfig]:
    seen = OrderedDict()
    for ds in datasets:
        for d in ds.directories:
            seen.setdefault(_dir_key(d), d)
    return list(seen.values())


def make_groups(dirs) -> list[Group]:
    groups = OrderedDict()
    for d in dirs:
        k = (d.cache_dir, listing_fingerprint(d))
        groups.setdefault(k, Group(k, []))
        groups[k].dirs.append(d)
    return [groups[k] for k in sorted(groups)]


def _chunks(a, n=ITEM_CHUNK):
    for i in range(0, len(a), n):
        yield a[i:i + n]


# ---------------------------------------------------------------- media pass workers


@dataclass
class Prepared:
    store: str
    key: bytes
    shape: tuple                    # target (w, h, frames)
    src_size: tuple                 # the item's own (w, h)
    pixels: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    refs: list = field(default_factory=list)
    is_video: bool = False
    has_mask: bool = False


@dataclass
class Skipped:
    store: str
    key: bytes
    reason: str
    path: str


@dataclass
class MediaTask:
    """Compact description of one rank's missing media entries in one group."""
    listing_dir: str
    root: str
    store: str
    rules: list                     # flat list of TargetRule across the group's directories
    item_idx: np.ndarray            # per missing entry
    rule_idx: np.ndarray
    key_hi: np.ndarray
    key_lo: np.ndarray


def process_media_item(row, entries, spec, reader, store) -> list:
    """Probe, bucket and (VAE models) decode one item for each of its missing entries."""
    pixel_space = spec.is_pixel_space
    out = []
    sm = SourceMedia(row, reader, spec.framerate, spec.audio_sample_rate)
    if row.is_video and not spec.supports_video:
        return [Skipped(store, k, 'video_unsupported', row.path) for k, _ in entries]
    try:
        probe = (pixel_space and sm.probe_from_hints()) or sm.probe()
    except Exception as e:
        return [Skipped(store, k, describe_error(e), row.path) for k, _ in entries]
    src_size = (probe.w, probe.h)
    for key, rule in entries:
        a = rule.assign(probe.w, probe.h, probe.frames, probe.is_video)
        if isinstance(a, str):
            out.append(Skipped(store, key, a, row.path))
            continue
        try:
            if pixel_space:
                if row.mask:
                    sm.mask((a.w, a.h))       # validates the mask size
                out.append(Prepared(store, key, a.shape, src_size, is_video=row.is_video,
                                    has_mask=bool(row.mask)))
            else:
                mt = preprocess_item(row, a.shape, spec, reader, rule.clip_mode, media=sm,
                                     ref_sizing=rule.ref_sizing)
                out.append(Prepared(store, key, a.shape, src_size, mt.pixels, mt.audio, mt.mask, mt.refs,
                                    row.is_video, mt.mask is not None))
        except Exception as e:
            out.append(Skipped(store, key, describe_error(e), row.path))
    return out


class MediaWorkDataset(torch.utils.data.IterableDataset):
    def __init__(self, tasks: list, spec):
        self.tasks = tasks
        self.spec = without_callables(spec)  # pickled into the workers

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if wi is None else (wi.id, wi.num_workers)
        storage = default_storage()
        for t in self.tasks:
            if len(t.item_idx) == 0:
                continue
            manifest = Manifest(t.root, read_arrow(os.path.join(t.listing_dir, 'manifest.arrow')), {})
            reader = SourceReader(t.root, storage)
            # boundaries of consecutive entries with the same item
            starts = np.flatnonzero(np.r_[True, t.item_idx[1:] != t.item_idx[:-1]])
            ends = np.r_[starts[1:], len(t.item_idx)]
            mine = np.arange(len(starts))[np.arange(len(starts)) % nw == wid]
            for chunk in _chunks(mine, 2000):
                rows = manifest.rows(t.item_idx[starts[chunk]])
                for row, gi in zip(rows, chunk):
                    s, e = starts[gi], ends[gi]
                    entries = [(hilo_to_key(t.key_hi[j], t.key_lo[j]), t.rules[t.rule_idx[j]]) for j in range(s, e)]
                    yield process_media_item(row, entries, self.spec, reader, t.store)


def _own_memory(x):
    """x with its tensors copied out of the shared memory they arrived in from a worker."""
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, (list, tuple)):
        return type(x)(_own_memory(v) for v in x)
    if isinstance(x, Prepared):
        return replace(x, **{k: _own_memory(getattr(x, k)) for k in ('pixels', 'audio', 'mask', 'refs')})
    return x


def _load(dataset, num_workers):
    """Yield the dataset's items, prepared by DataLoader workers (in this process if num_workers is 0).

    The caller can keep any number of items. A tensor from a worker holds an open file descriptor for as long as it
    is in shared memory, and items wait for a full batch (thousands of them, when there are many shapes), which would
    exceed the open files limit (`ulimit -n`, often 1024). So each item is copied into ordinary memory first."""
    if num_workers == 0:
        yield from torch.utils.data.DataLoader(dataset, batch_size=None)
        return
    for x in torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=num_workers, prefetch_factor=4):
        yield _own_memory(x)


# ---------------------------------------------------------------- the rank


class RankRunner:
    def __init__(self, rank, world, port, datasets, spec: DatasetSpec, opts: CacheOptions, device_type: str,
                 error_dir: str | None = None):
        self.rank, self.world = rank, world
        self.error_dir = error_dir      # set in spawned ranks: fail fast (_fail_fast)
        self.dist = Dist(rank, world, port)
        self.datasets = datasets
        self.spec = spec
        self.opts = opts
        self.device = torch.device(f'cuda:{rank}') if device_type == 'cuda' else torch.device('cpu')
        if device_type == 'cuda':
            torch.cuda.set_device(self.device)
        self.storage = default_storage()
        self.dirs = collect_directories(datasets)
        self.groups = make_groups(self.dirs)
        self.writers = {}
        self.locks = []
        self.output_keys = {}      # store kind -> set of record keys seen (for collision checks)

    # -------------------------------------------------- helpers
    def model_dirs(self):
        return sorted({model_dir(g.d0, self.spec) for g in self.groups})

    def writer(self, store: str) -> StoreWriter:
        w = self.writers.get(store)
        if w is None:
            w = StoreWriter(store, self.storage, self.opts.pack_size_bytes, self.opts.commit_interval_s)
            self.writers[store] = w
        return w

    def close_writers(self):
        for w in self.writers.values():
            w.close()
        self.writers = {}

    def merge(self, stores):
        def fn():
            for s in stores:
                if os.path.isdir(s):
                    merge_store(s, self.storage)
        self.dist.barrier()
        self.dist.rank0_step(fn)
        self.dist.barrier()

    def all_stores(self):
        out = []
        for md in self.model_dirs():
            out.append(os.path.join(md, 'latents'))
            for i, te in self.spec.cached_text_encoders():
                out.append(os.path.join(md, f'te_{i}_{te.name}'))
        return out

    # -------------------------------------------------- setup
    def setup(self):
        def fn():
            source_paths = sorted({d.path for d in self.dirs})
            if not self.opts.regenerate_cache:
                # Before creating anything, so a failed run leaves the dataset folders untouched.
                check_no_legacy_cache(source_paths, self.spec.model_name)
            # Lock before deleting anything: --regenerate_cache must not delete stores another run is using.
            for md in self.model_dirs():
                self.storage.makedirs(md)
                self.locks.append(StoreLock(os.path.join(md, '.lock'), os.path.dirname(md)).acquire())
            if self.opts.regenerate_cache:
                # Empty each model dir but keep .lock (deleting it would let another run take a new lock).
                for md in self.model_dirs():
                    for name in sorted(os.listdir(md)):
                        if name != '.lock':
                            p = os.path.join(md, name)
                            log(f'--regenerate_cache: deleting {p}')
                            self.storage.delete(p)
                for cd in sorted({g.d0.cache_dir for g in self.groups}):
                    p = os.path.join(cd, 'listing')
                    if os.path.exists(p):
                        log(f'--regenerate_cache: deleting {p}')
                        self.storage.delete(p)
                for path in source_paths:
                    delete_legacy_cache(path, self.spec.model_name, self.storage, log)
            for g in self.groups:
                ensure_manifest(g.d0, self.storage, rescan=self.opts.rescan, threads=self.opts.scan_threads,
                                progress=self.opts.progress)
            for s in self.all_stores():
                if os.path.isdir(s):
                    merge_store(s, self.storage)
        self.dist.rank0_step(fn)
        self.dist.barrier()
        off = 0
        for g in self.groups:
            g.manifest = load_manifest(g.d0)
            if g.manifest is None:
                raise RuntimeError(f'{g.d0.name()}: manifest missing after listing')
            g.offset = off
            off += len(g.manifest)

    # -------------------------------------------------- media pass
    def media_tasks(self):
        spec = self.spec
        tasks = []
        n_total = n_missing_items = 0
        for g in self.groups:
            store = latent_store_dir(g.d0, spec)
            idx = KeyIndex(store)
            rules, dir_rules = [], []
            for d in g.dirs:
                rs = target_rules(d, spec.rounding)
                dir_rules.append((d, list(range(len(rules), len(rules) + len(rs)))))
                rules.extend(rs)
            ii, ri, keys = [], [], []
            for chunk in _chunks(g.partition(self.rank, self.world)):
                c_ii, c_ri, c_keys = [], [], []
                for row in g.manifest.rows(chunk):
                    seen = set()
                    for d, rids in dir_rules:
                        if not row.raw_captions and d.skip_empty_caption:
                            continue
                        for r in rids:
                            k = latent_key(spec.latent_fingerprint, row, rules[r])
                            if k not in seen:
                                seen.add(k)
                                c_ii.append(row.item_idx)
                                c_ri.append(r)
                                c_keys.append(k)
                if not c_keys:
                    continue
                n_total += len(set(c_ii))
                missing = ~idx.contains_many(*keys_to_hilo(c_keys))
                for j in np.flatnonzero(missing):
                    ii.append(c_ii[j])
                    ri.append(c_ri[j])
                    keys.append(c_keys[j])
            hi, lo = keys_to_hilo(keys)
            item_idx = np.asarray(ii, np.int64)
            n_missing_items += len(np.unique(item_idx))
            tasks.append(MediaTask(listing_dir(g.d0), g.d0.path, store, rules, item_idx,
                                   np.asarray(ri, np.int64), hi, lo))
        return tasks, n_total, n_missing_items

    def media_pass(self):
        spec = self.spec
        tasks, n_total, n_missing = self.media_tasks()
        log_all = self.dist.gather((n_total, n_missing))
        if self.rank == 0:
            tot = sum(a for a, _ in log_all)
            mis = sum(b for _, b in log_all)
            log(f'media pass: {tot - mis}/{tot} items already cached, {mis} to process'
                + (' (probe only: pixel-space model)' if spec.is_pixel_space else ''))
        if any(len(t.item_idx) for t in tasks):
            if not spec.is_pixel_space:
                spec.load_vae(self.device)
            try:
                self._run_media(tasks, n_missing, n_total - n_missing)
            finally:
                self.close_writers()
                if not spec.is_pixel_space:
                    spec.unload_vae()
        self.merge(sorted({t.store for t in tasks}))

    def _run_media(self, tasks, n_missing, n_done):
        o = self.opts
        queues = defaultdict(list)
        pending = [0]
        bar = _tqdm(n_missing + n_done, 'latents' if not self.spec.is_pixel_space else 'probe', self.rank, o.progress)
        bar.update(n_done)

        def qbytes(p: Prepared):
            return p.pixels.numel() + sum(r.numel() for r in p.refs)

        def flush(qk):
            batch = queues.pop(qk)
            pending[0] -= sum(qbytes(p) for p in batch)
            self._encode_latents(batch)

        # A named iterator: on an error, the traceback keeps it (and its workers) alive, so a failing spawned rank
        # exits at once (_fail_fast) instead of first shutting the workers down, which can take a minute.
        batches = _load(MediaWorkDataset(tasks, self.spec), o.caching_num_workers)
        for results in batches:
            for r in results:
                w = self.writer(r.store)
                if isinstance(r, Skipped):
                    w.append_skipped(r.key, r.reason, {'path': r.path})
                elif r.pixels is None:
                    w.append(r.key, None, *r.shape, has_mask=r.has_mask, src_size=r.src_size)
                else:
                    qk = (tuple(r.pixels.shape), tuple(tuple(x.shape) for x in r.refs))
                    queues[qk].append(r)
                    pending[0] += qbytes(r)
                    bs = o.video_caching_batch_size if r.shape[2] > 1 else o.caching_batch_size
                    if len(queues[qk]) >= bs:
                        flush(qk)
            while pending[0] > o.max_pending_bytes and queues:
                flush(max(queues, key=lambda k: len(queues[k])))
            bar.update(1)
        for qk in list(queues):
            flush(qk)
        bar.close()
        del batches

    @torch.no_grad()
    def _encode_latents(self, batch: list):
        spec = self.spec
        pixels = torch.stack([p.pixels for p in batch]).to(self.device)
        refs = [[r.to(self.device) for r in p.refs] for p in batch]
        out = spec.encode_latents(LatentEncodeBatch(pixels, [p.audio for p in batch], refs, [p.is_video for p in batch]))
        if 'latents' not in self.output_keys:
            records.check_output_keys(out, 'encode_latents')
            self.output_keys['latents'] = set(out)
        recs = records.unbatch(out, len(batch), 'encode_latents')
        for p, rec in zip(batch, recs):
            if p.mask is not None:
                rec['mask'] = p.mask
            self.writer(p.store).append(p.key, records.encode(rec), *p.shape, has_mask=p.mask is not None,
                                        src_size=p.src_size)

    # -------------------------------------------------- text encoder passes
    def _sample_keys(self, store):
        """Record keys of some existing record in a store (for collision checks across runs)."""
        idx = KeyIndex(store)
        if len(idx) == 0:
            return set()
        ok = np.flatnonzero((idx.col('status') == STATUS_OK) & (idx.col('length') > 0))
        if len(ok) == 0:
            return set()
        r = ok[0]
        rec = records.decode(read_record_bytes(self.storage, store, idx.pack_name(idx.col('pack_id')[r]),
                                               idx.col('offset')[r], idx.col('length')[r]))
        return set(rec) - {'mask'}

    def te_work(self, i, te):
        """This rank's missing TE work: list of (store, key, caption, is_video, refs, ref_root, size)."""
        spec = self.spec
        work = OrderedDict()
        n_keys = 0
        for g in self.groups:
            lstore = latent_store_dir(g.d0, spec)
            tstore = te_store_dir(g.d0, spec, i)
            li, ti = KeyIndex(lstore), KeyIndex(tstore)
            cand = OrderedDict()
            for d in g.dirs:
                rules = target_rules(d, spec.rounding)
                dropout = d.caption_dropout > 0
                for chunk in _chunks(g.partition(self.rank, self.world)):
                    rows = g.manifest.rows(chunk)
                    sel, lkeys = [], []
                    for row in rows:
                        caps = item_captions(row, d)
                        if caps is None:
                            continue
                        sel.append((row, caps))
                        lkeys.extend(latent_key(spec.latent_fingerprint, row, r) for r in rules)
                    if not sel:
                        continue
                    lr = li.locate_keys(lkeys)
                    for n, (row, caps) in enumerate(sel):
                        sizes = []
                        for r in range(len(rules)):
                            k = lr[n * len(rules) + r]
                            if k >= 0 and li.col('status')[k] == STATUS_OK:
                                sizes.append((int(li.col('w')[k]), int(li.col('h')[k]), int(li.col('frames')[k])))
                        if not sizes:
                            continue
                        if not te.depends_on_resolution:
                            sizes = sizes[:1]
                        for size in sizes:
                            texts = list(caps) + ([''] if dropout else [])
                            for c in texts:
                                k = te_key(te, c, row.is_video, row.ref_revisions, size)
                                if k not in cand:
                                    cand[k] = (tstore, k, c, row.is_video, list(row.refs), g.d0.path, size)
            if self.rank == 0 and not te.depends_on_resolution:
                for v in sorted({False, bool(spec.supports_video)}):
                    k = empty_te_key(te, v)
                    cand.setdefault(k, (tstore, k, '', v, [], g.d0.path, None))
            keys = list(cand)
            n_keys += len(keys)
            if keys:
                have = ti.contains_many(*keys_to_hilo(keys))
                for k, h in zip(keys, have):
                    if not h:
                        work[(tstore, k)] = cand[k]
        return list(work.values()), n_keys

    def te_pass(self, i, te):
        spec, o = self.spec, self.opts
        work, n_keys = self.te_work(i, te)
        counts = self.dist.gather((n_keys, len(work)))
        if self.rank == 0:
            log(f'text encoder {i} ({te.name}): {sum(a for a, _ in counts)} records needed, '
                f'{sum(b for _, b in counts)} to compute')
        stores = sorted({te_store_dir(g.d0, spec, i) for g in self.groups})
        if work:
            te.load(self.device)
            try:
                self._run_te(i, te, work)
            finally:
                self.close_writers()
                te.unload()
        self.merge(stores)

    def _run_te(self, i, te, work):
        o = self.opts
        bs = o.text_encoder_caching_batch_size
        chunk = 64 * bs
        bar = _tqdm(len(work), f'text encoder {i}', self.rank, o.progress)

        def prepared():
            if not te.uses_refs:
                for w in work:
                    yield w, None, None
                return
            yield from _load(RefWorkDataset(work, te, self.spec), o.caching_num_workers)

        buf = []
        items = prepared()      # named, as in _run_media: on an error, its DataLoader isn't shut down first
        for w, refs, err in items:
            if err is not None:
                self.writer(w[0]).append_skipped(w[1], err, {'caption': w[2]})
                bar.update(1)
                continue
            buf.append((w, refs))
            if len(buf) >= chunk:
                self._encode_te_chunk(i, te, buf, bs, bar)
                buf = []
        if buf:
            self._encode_te_chunk(i, te, buf, bs, bar)
        bar.close()

    @torch.no_grad()
    def _encode_te_chunk(self, i, te, buf, bs, bar):
        buf.sort(key=lambda x: len(x[0][2]))
        for s in range(0, len(buf), bs):
            part = buf[s:s + bs]
            refs = [[r.to(self.device) for r in x[1]] for x in part] if te.uses_refs else None
            sizes = [x[0][6] for x in part] if te.depends_on_resolution else None
            out = te.encode(TextEncodeBatch([x[0][2] for x in part], [x[0][3] for x in part], refs, sizes))
            kind = f'te{i}'
            if kind not in self.output_keys:
                other = set()
                for k, v in self.output_keys.items():
                    other |= v
                if 'latents' not in self.output_keys and not self.spec.is_pixel_space:
                    for g in self.groups:
                        other |= self._sample_keys(latent_store_dir(g.d0, self.spec))
                        break
                for j, t in self.spec.cached_text_encoders():
                    if j != i and f'te{j}' not in self.output_keys:
                        for g in self.groups:
                            other |= self._sample_keys(te_store_dir(g.d0, self.spec, j))
                            break
                records.check_output_keys(out, f'text encoder {i} ({te.name})', other)
                self.output_keys[kind] = set(out)
            for x, rec in zip(part, records.unbatch(out, len(part), f'text encoder {i}')):
                rec = records.strip_padding(rec, te.padding_masks, f'text encoder {i} ({te.name})')
                self.writer(x[0][0]).append(x[0][1], records.encode(rec))
            bar.update(len(part))

    # -------------------------------------------------- plans
    def plans(self):
        spec = self.spec
        todo = []
        for g in self.groups:
            for d in g.dirs:
                fp = plan_fingerprint(d, g.manifest.manifest_id, spec)
                if not os.path.exists(os.path.join(plan_dir(d, spec, fp), 'plan.json')):
                    todo.append((g, d, fp))
        self.dist.barrier()
        for g, d, fp in todo:
            li = KeyIndex(latent_store_dir(d, spec))
            tis = {i: KeyIndex(te_store_dir(d, spec, i)) for i, _ in spec.cached_text_encoders()}
            fb = FragmentBuilder(d, spec, li, tis)
            for chunk in _chunks(g.partition(self.rank, self.world)):
                fb.add_rows(g.manifest.rows(chunk))
            pdir = plan_dir(d, spec, fp)
            write_fragment(self.storage, pdir, self.rank, fb)
            self.dist.barrier()

            def fn():
                concat_fragments(self.storage, d, spec, fp, g.manifest, self.world, li, tis,
                                 _skip_reasons(latent_store_dir(d, spec)))
            self.dist.rank0_step(fn)
            self.dist.barrier()

    # -------------------------------------------------- main
    def run(self):
        try:
            self.setup()
            self.media_pass()
            for i, te in self.spec.cached_text_encoders():
                self.te_pass(i, te)
            self.plans()
            if self.rank == 0:
                print_summary(self.datasets, self.spec, self.opts.batch_config)
        except KeyboardInterrupt:
            for w in self.writers.values():
                try:
                    w.close()
                except Exception:
                    pass
            log(f'rank {self.rank}: interrupted; committed what was done. Run again to resume.')
            raise
        except BaseException as e:  # noqa
            if self.error_dir is not None:
                _fail_fast(self.rank, e, self.error_dir)     # before the cleanup below; does not return
            raise
        finally:
            for l in self.locks:
                l.release()
            self.dist.close()


class RefWorkDataset(torch.utils.data.IterableDataset):
    """Decodes references for a ref-using text encoder. Yields (work item, refs, error)."""

    def __init__(self, work, te, spec):
        # te and spec are pickled into the workers
        self.work = work
        self.te = te_without_callables(te)
        self.spec = without_callables(spec)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid, nw = (0, 1) if wi is None else (wi.id, wi.num_workers)
        readers = {}
        from .media import decode_image_full, convert_crop_and_resize, pil_to_u8, ref_target_size
        for j in range(wid, len(self.work), nw):
            w = self.work[j]
            _, _, _, _, refs, root, size = w
            reader = readers.get(root) or readers.setdefault(root, SourceReader(root, default_storage()))
            try:
                out = []
                for rp in refs:
                    img = decode_image_full(reader.read_path(rp))
                    sz = ref_target_size(img.width, img.height, self.te.ref_sizing, size[:2] if size else None,
                                         self.spec.round_w, self.spec.round_h)
                    out.append(pil_to_u8(convert_crop_and_resize(img, sz)).unsqueeze(1))
                yield w, out, None
            except Exception as e:
                yield w, None, describe_error(e)


def _skip_reasons(store) -> dict:
    p = os.path.join(store, 'skipped.jsonl')
    out = {}
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    out[r['key']] = r['reason']
                except Exception:
                    pass
    return out


# ---------------------------------------------------------------- summary


def print_summary(datasets, spec, batch_config: BatchConfig | None):
    from .plan import load_plan
    for ds in datasets:
        bucket_examples = defaultdict(float)
        bucket_media = defaultdict(int)
        for d in ds.directories:
            try:
                plan = load_plan(d, spec)
            except Exception as e:
                log(f'{d.name()}: no plan ({e})')
                continue
            c = plan.meta['counts']
            log(f'{d.name()}: {c["items"]} items, {c["media_entries"]} media entries, {c["examples"]} examples; '
                f'skipped: no caption {c.get("no_caption", 0)}, entries {dict(c.get("skipped_by_reason", {}))}, '
                f'items with failed text-encoder inputs {c.get("te_skipped", 0)}')
            m = plan.media
            if m.num_rows == 0:
                continue
            kind = m.column('bucket_kind').to_numpy()
            w, h, f = (m.column(x).to_numpy() for x in ('w', 'h', 'frames'))
            area = m.column('bucket_area').to_numpy()
            ec = m.column('example_count').to_numpy()
            rep = d.num_repeats if ds.sampling == 'fixed' else 1.0
            for j in range(len(w)):
                b = ('free', int(area[j]), int(f[j])) if kind[j] == 1 else (int(w[j]), int(h[j]), int(f[j]))
                b += group_suffix(d.group)
                bucket_media[b] += 1
                bucket_examples[b] += ec[j] * rep
        if not bucket_media:
            continue
        width = max(26, *(len(str(b)) for b in bucket_media))
        lines = [f'{"bucket":{width}s}   media   examples' + ('   dropped@bs' if batch_config else '')]
        for b in sorted(bucket_media, key=str):
            ex = int(bucket_examples[b])
            line = f'{str(b):{width}s} {bucket_media[b]:7d} {ex:10d}'
            if batch_config:
                side = math.sqrt(b[1]) if b[0] == 'free' else math.sqrt(b[0] * b[1])
                gbs = batch_config.gbs(side, b[2], bucket_group(b))
                line += f' {ex % gbs:12d}'
            lines.append(line)
        log(f'dataset {ds.source or ""} buckets:\n  ' + '\n  '.join(lines))


# ---------------------------------------------------------------- entry points


def _fail_fast(rank, e, error_dir):
    """Report a spawned rank's failure and exit right away, skipping the cleanup (the process group, DataLoader
    workers), which can take a minute or hang while the other ranks keep working. mp.spawn stops them as soon as this
    process is gone. Only the first failure is recorded: a rank records before its process exits, so before the others
    notice it is gone (e.g. gloo's "Connection closed by peer" in a rank waiting at a barrier)."""
    try:
        sys.stdout.flush()
        if isinstance(e, RankFailed):
            # rank 0 reports the error itself
            sys.stderr.write(f'[dataset_v2] rank {rank}: stopping ({e})\n')
        else:
            sys.stderr.write(f'[dataset_v2] rank {rank} failed:\n{"".join(traceback.format_exception(e))}')
            try:
                fd = os.open(os.path.join(error_dir, 'first'), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, 'w') as f:
                    f.write(f'{rank}\n{type(e).__name__}: {e}')
        sys.stderr.flush()
    finally:
        os._exit(1)


def _run_rank(rank, world, port, datasets, spec, opts, device_type, error_dir=None):
    if device_type == 'cuda':
        # First, before anything initializes CUDA: unpickling the spec imports the model, and importing ComfyUI
        # initializes CUDA on the current device, which would leave a context (~400 MiB) on GPU 0 in every rank.
        torch.cuda.set_device(rank)
    if isinstance(spec, bytes):
        spec = pickle.loads(spec)
    if not isinstance(spec, DatasetSpec):
        spec = spec()       # a spec factory: build the model in this process, on its own GPU
    validate_spec(spec, datasets)
    RankRunner(rank, world, port, datasets, spec, opts, device_type, error_dir).run()


def _rank_entry(rank, world, port, datasets, spec, opts, device_type, error_dir=None):
    if world == 1:
        _run_rank(rank, world, port, datasets, spec, opts, device_type)
        return
    try:
        _run_rank(rank, world, port, datasets, spec, opts, device_type, error_dir)
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa
        _fail_fast(rank, e, error_dir)


def _spec_model_name(payload: bytes) -> str:
    spec = pickle.loads(payload)
    return (spec if isinstance(spec, DatasetSpec) else spec()).model_name


def _check_legacy_before_spawn(datasets, spec, payload):
    """The legacy-cache check (also done by rank 0 in setup) in the calling process, so that a run that would fail
    on it fails before starting a process per GPU. Listing the cache folders is cheap; only if one holds some model's
    legacy cache is the model's name needed, and with a spec factory that means building the model: in a short-lived
    process, so this one never initializes CUDA (see run_caching)."""
    paths = sorted({d.path for d in collect_directories(datasets)})
    if not any(legacy_cache_models(p) for p in paths):
        return
    if isinstance(spec, DatasetSpec):
        name = spec.model_name
    else:
        import multiprocessing
        with multiprocessing.get_context('spawn').Pool(1) as pool:
            name = pool.apply(_spec_model_name, (payload,))
    check_no_legacy_cache(paths, name)


def _failure_message(e, error_dir, device_type):
    # The first error a rank wrote (not necessarily from the first process to exit), else the process mp.spawn saw
    # exit (killed by a signal, or failed before it could write).
    first = os.path.join(error_dir, 'first')
    what = None
    if os.path.exists(first):
        with open(first) as f:
            rank, what = f.read().split('\n', 1)
        rank = int(rank)
    else:
        rank = e.error_index
    where = f'rank {rank}' + (f' (GPU {rank})' if device_type == 'cuda' else '')
    if what is not None:
        pass
    elif getattr(e, 'signal_name', None):
        what = f'killed by {e.signal_name}' + (' (out of system memory?)' if e.signal_name == 'SIGKILL' else '')
    else:
        what = str(e).strip()
    return (f'caching failed on {where}: {what}\n'
            'Every caching process was stopped. Work committed before the failure is kept.')


def run_caching(datasets: list, spec, opts: CacheOptions | None = None, num_procs: int | None = None,
                device_type: str | None = None):
    """Cache every dataset (training + eval). num_procs defaults to the number of CUDA devices (1 process on CPU).

    spec: a DatasetSpec, or a picklable zero-argument callable returning one, which each caching process calls after
    selecting its GPU (so the calling process never builds the model, nor touches a GPU).
    If any process fails, every process is stopped at once and CachingError is raised."""
    opts = opts or CacheOptions()
    if isinstance(spec, DatasetSpec):
        validate_spec(spec, datasets)
    if device_type is None:
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
    if num_procs is None:
        num_procs = torch.cuda.device_count() if device_type == 'cuda' else 1
    if device_type == 'cuda' and num_procs == 0:
        device_type, num_procs = 'cpu', 1
    num_procs = max(1, num_procs)
    if num_procs == 1:
        _rank_entry(0, 1, None, datasets, spec, opts, device_type)
        return
    port = _free_port()
    import torch.multiprocessing as mp
    from torch.multiprocessing.spawn import ProcessException
    # The spec goes as bytes, so each process unpickles it (importing the model) only after selecting its GPU.
    payload = pickle.dumps(spec)
    if not opts.regenerate_cache:
        _check_legacy_before_spawn(datasets, spec, payload)
    error_dir = tempfile.mkdtemp(prefix='dataset_v2_errors_')
    try:
        mp.spawn(_rank_entry, args=(num_procs, port, datasets, payload, opts, device_type, error_dir),
                 nprocs=num_procs, join=True)
    except ProcessException as e:
        raise CachingError(_failure_message(e, error_dir, device_type)) from None
    finally:
        shutil.rmtree(error_dir, ignore_errors=True)


# ---------------------------------------------------------------- garbage collection (--gc)


def _fmt_bytes(n):
    for u in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if n < 1024 or u == 'TiB':
            return f'{n:.1f} {u}' if u != 'B' else f'{n} B'
        n /= 1024


def run_gc(datasets: list, spec: DatasetSpec, yes: bool = False, input_fn=input) -> dict:
    """Delete records not referenced by the current config's plans, and plans other than the current ones (§7.6).
    Every current plan must exist (run caching first)."""
    import shutil
    from .plan import load_plan
    validate_spec(spec)
    storage = default_storage()
    dirs = collect_directories(datasets)
    by_model = OrderedDict()
    for d in dirs:
        by_model.setdefault(model_dir(d, spec), []).append(d)
    locks = []
    try:
        for md in by_model:
            locks.append(StoreLock(os.path.join(md, '.lock'), os.path.dirname(md)).acquire())
        actions = []
        for md, ds in by_model.items():
            keep = defaultdict(set)
            current_plans = set()
            for d in ds:
                p = load_plan(d, spec)        # raises DatasetNotCachedError if not cached
                current_plans.add(p.plan_fp)
                keep['latents'].update(p.meta['packs']['latents'])
                for i, te in spec.cached_text_encoders():
                    keep[f'te_{i}_{te.name}'].update(p.meta['packs'][f'te{i}'])
            stores = ['latents'] + [f'te_{i}_{te.name}' for i, te in spec.cached_text_encoders()]
            for s in stores:
                sd = os.path.join(md, s)
                if os.path.isdir(sd):
                    merge_store(sd, storage)
                    gp = gc_plan(sd, keep[s])
                    if gp['packs']:
                        actions.append(('store', sd, keep[s], gp['bytes'], len(gp['packs'])))
            pd = os.path.join(md, 'plans')
            for fp in sorted(os.listdir(pd)) if os.path.isdir(pd) else []:
                if fp not in current_plans:
                    path = os.path.join(pd, fp)
                    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
                    actions.append(('plan', path, None, size, 1))
        total = sum(a[3] for a in actions)
        if not actions:
            log('gc: nothing to delete')
            return {'deleted_bytes': 0, 'actions': []}
        for kind, path, _, size, n in actions:
            what = f'{n} unreferenced pack(s) in {path}' if kind == 'store' else f'stale plan {path}'
            log(f'gc: will delete {what}: {_fmt_bytes(size)}')
        log(f'gc: total {_fmt_bytes(total)}')
        if not yes:
            ans = input_fn('Delete? [y/N] ').strip().lower()
            if ans not in ('y', 'yes'):
                log('gc: aborted')
                return {'deleted_bytes': 0, 'actions': actions, 'aborted': True}
        for kind, path, keep, _, _ in actions:
            if kind == 'store':
                gc_store(path, keep, storage)
            else:
                shutil.rmtree(path)
        log(f'gc: deleted {_fmt_bytes(total)}')
        return {'deleted_bytes': total, 'actions': actions}
    finally:
        for l in locks:
            l.release()
