"""Training-time dataset: global view over plans, batch loading, collate, caption dropout, DataLoader wrapper
(design §12)."""
import math
import os
import time
import warnings

import numpy as np
import pyarrow as pa
import torch

from . import caption_fn as caption_fns
from . import records
from .buckets import bucket_group, group_suffix
from .config import BatchConfig, ConfigError, DatasetConfig, with_eval_overrides
from .media import preprocess_item
from .plan import load_plan
from .sampling import (DirView, FixedSampler, RandomSampler, build_fixed_order, compute_item_split, default_order_dir,
                       load_or_build_fixed_order, load_or_build_item_split, order_fingerprint, split_fingerprint)
from .scan import SourceReader
from .storage import default_storage
from .store import NO_PACK, col_np

KIND_SHIFT = 63
A_SHIFT = 38
B_SHIFT = 13
MASK25 = (1 << 25) - 1
MASK13 = (1 << 13) - 1


def _bucket_codes(kind, w, h, frames, area) -> np.ndarray:
    kind = kind.astype(np.uint64)
    a = np.where(kind == 1, area, w).astype(np.uint64)
    b = np.where(kind == 1, 0, h).astype(np.uint64)
    if (a > MASK25).any() or (b > MASK25).any() or (frames > MASK13).any():
        raise ValueError('bucket dimensions too large')
    return (kind << np.uint64(KIND_SHIFT)) | (a << np.uint64(A_SHIFT)) | (b << np.uint64(B_SHIFT)) | frames.astype(np.uint64)


def _decode_code(c: int) -> tuple:
    c = int(c)
    kind = c >> KIND_SHIFT
    a = (c >> A_SHIFT) & MASK25
    b = (c >> B_SHIFT) & MASK25
    f = c & MASK13
    return ('free', a, f) if kind == 1 else (a, b, f)


def bucket_side(key) -> float:
    return math.sqrt(key[1]) if key[0] == 'free' else math.sqrt(key[0] * key[1])


class _Dir:
    def __init__(self, k, d, plan):
        self.k = k
        self.d = d
        self.plan = plan
        self.manifest = plan.manifest
        m, e, it = plan.media, plan.examples, plan.items
        self.m_item_row = col_np(m, 'item_row')
        self.m_res_idx = col_np(m, 'res_idx')
        self.m_w, self.m_h, self.m_f = col_np(m, 'w'), col_np(m, 'h'), col_np(m, 'frames')
        self.m_kind, self.m_area = col_np(m, 'bucket_kind'), col_np(m, 'bucket_area')
        self.m_pack, self.m_off, self.m_len = col_np(m, 'pack_id'), col_np(m, 'offset'), col_np(m, 'length')
        self.m_ex_start, self.m_ex_count = col_np(m, 'example_start'), col_np(m, 'example_count')
        self.e_media = col_np(e, 'media_row')
        self.e_caption = col_np(e, 'caption_row')
        self.e_te = {i: col_np(e, f'te{i}_row') for i in plan.te_records}
        self.e_te_u = {i: col_np(e, f'te{i}_uncond_row') for i in plan.te_records if f'te{i}_uncond_row' in e.column_names}
        self.te_rec = {i: (col_np(t, 'pack_id'), col_np(t, 'offset'), col_np(t, 'length')) for i, t in plan.te_records.items()}
        self.i_item_idx = col_np(it, 'item_idx')
        self.i_weight = col_np(it, 'weight')
        self.i_is_video = col_np(it, 'is_video')
        self.i_media_count = col_np(it, 'media_count')
        self.captions = plan.captions.column('text')
        self.extra_cols = {c[len('extra_'):]: self.manifest.table.column(c) for c in self.manifest.extra_cols}
        self.n_examples = len(self.e_media)
        self.n_media = len(self.m_w)


class TrainingDataset(torch.utils.data.Dataset):
    """Map-style dataset indexed by the global batch counter s. Returns this DP rank's slice as a list of
    `batch_cfg.grad_accum` micro-batches, each collated from its own examples."""

    def __init__(self, dataset_cfg: DatasetConfig, spec, batch_cfg: BatchConfig, dp_rank: int = 0, dp_world: int = 1,
                 barrier_fn=None, is_eval: bool = False, iteration_order_dir: str | None = None, storage=None,
                 split: str | None = None):
        if batch_cfg.dp_world != dp_world:
            from dataclasses import replace
            batch_cfg = replace(batch_cfg, dp_world=dp_world)
        if split not in (None, 'train', 'eval', 'eval_train'):
            raise ValueError(f"split must be None, 'train', 'eval', or 'eval_train', got {split!r}")
        if split is None and not is_eval and dataset_cfg.has_eval_splits:
            split = 'train'
        if split in ('eval', 'eval_train'):
            is_eval = True
        elif split == 'train' and is_eval:
            raise ValueError("split='train' cannot be used with is_eval=True")
        if is_eval and split is None:
            if dataset_cfg.has_eval_splits:
                raise ConfigError('standalone eval dataset cannot define inline eval splits')
            dataset_cfg = with_eval_overrides(dataset_cfg)
            if dataset_cfg.sampling != 'fixed':
                raise ValueError('eval datasets must use fixed sampling')
        self.cfg = dataset_cfg
        self.spec = spec
        self.batch_cfg = batch_cfg
        self.dp_rank, self.dp_world = dp_rank, dp_world
        self.is_eval = is_eval
        self.split = split
        self.grad_accum = batch_cfg.grad_accum
        self.mode = 'fixed' if split in ('eval', 'eval_train') else dataset_cfg.sampling
        self.seed = dataset_cfg.seed
        self.storage = storage or default_storage()
        self._readers = {}
        uses_caption_fn = [d for d in dataset_cfg.directories if d.caption_fn]
        if uses_caption_fn:
            cached = [te.name for _, te in spec.cached_text_encoders()]
            if cached:
                raise ConfigError(f'{uses_caption_fn[0].name()}: caption_fn builds captions at training time, but this model '
                                 f'caches the embeddings of text encoder(s) {cached}; turn text embedding caching off '
                                 '(the model\'s config) or remove caption_fn')
            for d in uses_caption_fn:
                caption_fns.load(d.caption_fn)      # fail now, not in a dataloader worker

        # Canonical directory order (by d_hash): toml order never changes ids.
        ordered = sorted(dataset_cfg.directories, key=lambda d: d.d_hash())
        self.dirs = [_Dir(k, d, load_plan(d, spec)) for k, d in enumerate(ordered)]
        self.ex_off = np.cumsum([0] + [x.n_examples for x in self.dirs]).astype(np.int64)
        self.media_off = np.cumsum([0] + [x.n_media for x in self.dirs]).astype(np.int64)

        order_dir = iteration_order_dir or default_order_dir()
        item_masks, example_masks, split_keys = [], [], []
        if split is not None:
            for x in self.dirs:
                d = x.d
                n_items = len(x.i_item_idx)
                if d.has_eval_split:
                    s_fp = split_fingerprint(x.plan.plan_fp, d.d_hash(), d.eval_split_settings())

                    def _build_split(x=x, d=d):
                        paths = x.manifest.table.column('path').take(pa.array(x.i_item_idx, pa.int64())).to_pylist()
                        return compute_item_split(
                            paths, d.d_hash(), d.eval_seed, d.eval_size, d.eval_fraction,
                            d.eval_train_size, d.eval_train_fraction, d.name(),
                        )

                    eval_items, eval_train_items = load_or_build_item_split(
                        order_dir, s_fp, dp_rank == 0, barrier_fn, _build_split)
                    if split == 'train':
                        im = np.ones(n_items, dtype=bool)
                        im[eval_items] = False
                        sk = ('train', s_fp) if len(eval_items) else None
                    elif split == 'eval':
                        im = np.zeros(n_items, dtype=bool)
                        im[eval_items] = True
                        eff_res = [list(r) for r in (d.eval_resolutions or d.resolutions)]
                        sk = ('eval', s_fp, eff_res)
                    else:
                        im = np.zeros(n_items, dtype=bool)
                        im[eval_train_items] = True
                        eff_res = [list(r) for r in (d.eval_resolutions or d.resolutions)]
                        sk = ('eval_train', s_fp, eff_res)
                elif split == 'train':
                    im, sk = None, None
                else:
                    im, sk = np.zeros(n_items, dtype=bool), (split, 'empty')

                if im is None:
                    em = None
                else:
                    mm = im[x.m_item_row]
                    if split in ('eval', 'eval_train') and d.eval_resolutions:
                        allowed = [d.resolutions.index(r) for r in d.eval_resolutions]
                        mm = mm & np.isin(x.m_res_idx, allowed)
                    em = mm[x.e_media]
                item_masks.append(im)
                example_masks.append(em)
                split_keys.append(sk)
        else:
            item_masks = [None] * len(self.dirs)
            example_masks = [None] * len(self.dirs)
            split_keys = [None] * len(self.dirs)

        self.n_examples = sum(int(m.sum()) if m is not None else x.n_examples
                              for x, m in zip(self.dirs, example_masks))

        # Global bucket table. A bucket is a shape within one group. Sorted with the default group first and by code, as
        # random sampling depends on the order of the bucket ids.
        suffixes = [group_suffix(x.d.group) for x in self.dirs]
        shapes = [np.unique(_bucket_codes(x.m_kind, x.m_w, x.m_h, x.m_f, x.m_area), return_inverse=True)
                  for x in self.dirs]
        table = sorted({(sfx, int(c)) for sfx, (codes, _) in zip(suffixes, shapes) for c in codes})
        bucket_ids = {b: i for i, b in enumerate(table)}
        self.bucket_keys = [_decode_code(c) + sfx for sfx, c in table]
        self.media_bucket = np.concatenate([np.zeros(0, np.int32)] + [
            np.array([bucket_ids[sfx, int(c)] for c in codes], np.int32)[inverse]
            for sfx, (codes, inverse) in zip(suffixes, shapes)])
        shapes_and_groups = [(bucket_side(k), k[2], bucket_group(k)) for k in self.bucket_keys]
        self.bucket_per_rank = np.array([batch_cfg.per_rank(*b) for b in shapes_and_groups], np.int64)
        self.bucket_grad_scale = [batch_cfg.grad_scale(*b) for b in shapes_and_groups]
        self.bucket_gbs = self.bucket_per_rank * dp_world

        views = [DirView(x.d.d_hash(), x.plan.plan_fp,
                         1.0 if split in ('eval', 'eval_train') else x.d.num_repeats,
                         x.d.sampling_weight, int(self.ex_off[k]), x.n_examples, int(self.media_off[k]), x.n_media,
                         example_masks[k], split_keys[k], x.d.group)
                 for k, x in enumerate(self.dirs)]
        self.order_fp = None
        if self.mode == 'fixed':
            gbs_map = {k: int(g) for k, g in zip(self.bucket_keys, self.bucket_gbs)}
            self.order_fp = order_fingerprint(views, gbs_map, self.seed)

            def build():
                ex_bucket = np.concatenate([
                    self.media_bucket[self.media_off[k] + x.e_media.astype(np.int64)] for k, x in enumerate(self.dirs)
                ]) if self.dirs else np.zeros(0, np.int32)
                return build_fixed_order(views, ex_bucket.astype(np.int64), self.bucket_keys, self.bucket_gbs, self.seed)

            order, batches, self.order_meta = load_or_build_fixed_order(
                order_dir, self.order_fp, dp_rank == 0, barrier_fn, build)
            self.sampler = FixedSampler(order, batches, self.seed)
            self.n_batches = self.sampler.n_batches
            if self.n_batches == 0:
                raise RuntimeError('Processed dataset was empty after rounding each bucket down to its global batch '
                                   'size. Decrease the batch size or increase num_repeats.')
        else:
            mass, ex_start, ex_count = [], [], []
            n_images = 0
            for k, x in enumerate(self.dirs):
                m_i = x.d.sampling_weight * x.i_weight.astype(np.float64)
                im = item_masks[k]
                if im is not None:
                    m_i = np.where(im, m_i, 0.0)
                    n_images += int(im.sum())
                else:
                    n_images += len(x.i_weight)
                n_res = x.i_media_count[x.m_item_row].astype(np.float64)
                mass.append(m_i[x.m_item_row] / n_res)
                ex_start.append(x.m_ex_start.astype(np.int64) + self.ex_off[k])
                ex_count.append(x.m_ex_count.astype(np.int64))
            self.sampler = RandomSampler(np.concatenate(mass), self.media_bucket, self.bucket_gbs,
                                         np.concatenate(ex_start), np.concatenate(ex_count), n_images, self.seed)
            self.n_batches = self.sampler.nominal_len

    # -------------------------------------------------- indexing
    def __len__(self):
        return self.n_batches

    def epoch_of(self, s: int) -> int:
        return int(s) // self.n_batches if self.n_batches else 0

    def global_batch(self, s: int) -> np.ndarray:
        return self.sampler.global_batch(s)

    @property
    def mean_global_batch_size(self) -> float:
        """Examples per batch: the average over an epoch (fixed), or the expected value (random). The same on every rank,
        and exact if all batches have one size."""
        return self.sampler.mean_gbs

    def rank_slice(self, s: int) -> tuple[np.ndarray, int]:
        g = self.global_batch(s)
        per = len(g) // self.dp_world
        return g[self.dp_rank * per:(self.dp_rank + 1) * per], self.dp_rank * per

    def locate(self, g: int):
        k = int(np.searchsorted(self.ex_off, g, 'right') - 1)
        return self.dirs[k], int(g - self.ex_off[k])

    def bucket_id_of_example(self, g: int) -> int:
        x, e = self.locate(g)
        return int(self.media_bucket[self.media_off[x.k] + int(x.e_media[e])])

    def bucket_of_example(self, g: int):
        return self.bucket_keys[self.bucket_id_of_example(g)]

    def __getitem__(self, s: int) -> list:
        ids, slot0 = self.rank_slice(s)
        exs = [self.load_example(int(g), s, slot0 + j) for j, g in enumerate(ids)]
        b = self.bucket_id_of_example(int(ids[0]))
        batch_info = {'bucket': self.bucket_keys[b], 'grad_scale': self.bucket_grad_scale[b]}
        # Each micro-batch is collated from its own examples, so its tensors stack when its items share a shape, even
        # if the step as a whole mixes shapes (free-AR mode; with micro-batch size 1, always).
        m = len(exs) // self.grad_accum
        return [{**collate(exs[i:i + m]), **batch_info} for i in range(0, len(exs), m)]

    # -------------------------------------------------- loading
    def _read(self, path, offset, length) -> dict:
        return records.decode(self.storage.read_bytes(path, int(offset), int(length)))

    def _reader(self, x: _Dir):
        r = self._readers.get(x.k)
        if r is None:
            r = self._readers[x.k] = SourceReader(x.d.path, self.storage)
        return r

    def dropout_draw(self, s: int, slot: int, p: float) -> bool:
        if p <= 0:
            return False
        return bool(np.random.default_rng([self.seed, 4, int(s), int(slot)]).random() < p)

    def load_example(self, g: int, s: int = 0, slot: int = 0) -> dict:
        x, e = self.locate(g)
        m = int(x.e_media[e])
        item_row = int(x.m_item_row[m])
        item_idx = int(x.i_item_idx[item_row])
        is_video = bool(x.i_is_video[item_row])
        out = {}
        if x.m_len[m] > 0:
            out.update(self._read(x.plan.latent_pack_paths[int(x.m_pack[m])], x.m_off[m], x.m_len[m]))
        elif self.spec.is_pixel_space:
            row = x.manifest.row(item_idx)
            mt = preprocess_item(row, (int(x.m_w[m]), int(x.m_h[m]), int(x.m_f[m])), self.spec, self._reader(x),
                                 x.d.video_clip_mode, ref_sizing=x.d.ref_sizing)
            out['pixels'] = mt.pixels
            if mt.mask is not None:
                out['mask'] = mt.mask
            if self.spec.audio_sample_rate:
                out['audio_pixels'] = mt.audio
            out['ref_pixels'] = mt.refs
        drop = False if self.is_eval else self.dropout_draw(s, slot, x.d.caption_dropout)
        for i in x.te_rec:
            rows = x.e_te_u[i] if drop else x.e_te[i]
            r = int(rows[e])
            p, o, l = x.te_rec[i]
            out.update(self._read(x.plan.te_pack_paths[i][int(p[r])], o[r], l[r]))
        out['_hw'] = (int(x.m_h[m]), int(x.m_w[m]))
        out['is_video'] = is_video
        out['extra'] = {k: c[item_idx].as_py() for k, c in x.extra_cols.items()}
        out['caption'] = '' if drop else self.build_caption(x, x.captions[int(x.e_caption[e])].as_py(), out['extra'], s, slot)
        return out

    def build_caption(self, x: _Dir, caption: str, extra: dict, s: int, slot: int) -> str:
        d = x.d
        if not d.caption_fn:
            return caption
        rng = np.random.default_rng([self.seed, 5, int(s), int(slot)])
        out = caption_fns.load(d.caption_fn)(caption, dict(extra), rng, **d.caption_fn_args)
        if not isinstance(out, str):
            raise TypeError(f'caption_fn {d.caption_fn!r} returned {type(out).__name__}, not str')
        return out

    def get_uncond_record(self, te_index: int, is_video: bool) -> dict:
        te = self.spec.text_encoders[te_index]
        if te.depends_on_resolution:
            raise ValueError(f'text encoder {te_index} depends on resolution; it has no resolution-free empty-caption record')
        for x in self.dirs:
            u = x.plan.meta.get('uncond', {}).get(f'te{te_index}', {}).get('video' if is_video else 'image')
            if u:
                return self._read(x.plan.te_pack_paths[te_index][u[0]], u[1], u[2])
        raise KeyError(f'no empty-caption record for text encoder {te_index} (is_video={is_video})')


# ---------------------------------------------------------------- collate


def _stack_or_list(vals):
    if all(torch.is_tensor(v) for v in vals):
        shape = vals[0].shape
        if all(v.shape == shape for v in vals):
            return torch.stack(vals)
    return list(vals)


# Keys collate always keeps as per-item lists; every other tensor-valued key is stacked when shapes match.
_LIST_KEYS = ('caption', 'is_video', 'extra', 'audio_pixels', 'ref_pixels')


def collate(examples: list) -> dict:
    """Batch the examples of one micro-batch (design §12.4). Each example may carry '_hw' (pixel h, w) used to fill
    missing masks."""
    base = set(examples[0]) - {'mask', '_hw'}
    for ex in examples[1:]:
        diff = (set(ex) - {'mask', '_hw'}) ^ base
        if diff:
            raise ValueError(f'collate: key {sorted(diff)[0]!r} is missing from some examples in the batch')
    out = {}
    for k in base:
        if k in _LIST_KEYS:
            continue
        vals = [ex[k] for ex in examples]
        out[k] = _stack_or_list(vals) if torch.is_tensor(vals[0]) else list(vals)
    masks = [ex.get('mask') for ex in examples]
    if all(m is None for m in masks):
        out['mask'] = None
    else:
        fl = []
        for m, ex in zip(masks, examples):
            if m is None:
                hw = ex.get('_hw') or tuple(next(x for x in masks if x is not None).shape)
                fl.append(torch.ones(hw, dtype=torch.float32))
            else:
                fl.append(m.float() / 255)
        out['mask'] = _stack_or_list(fl)
    if 'audio_pixels' in base:
        out['audio_pixels'] = [ex['audio_pixels'] for ex in examples]
    if 'ref_pixels' in base:
        out['ref_pixels'] = [ex['ref_pixels'] for ex in examples]
    out['caption'] = [ex['caption'] for ex in examples]
    out['is_video'] = [ex['is_video'] for ex in examples]
    extra_keys = sorted({k for ex in examples for k in ex['extra']})
    out['extra'] = {k: [ex['extra'].get(k) for ex in examples] for k in extra_keys}   # None where a directory lacks it
    return out


# ---------------------------------------------------------------- DataLoader wrapper


class _CounterSampler(torch.utils.data.Sampler):
    def __init__(self):
        self.start = 0

    def __iter__(self):
        s = self.start
        while True:
            yield s
            s += 1


def _identity(x):
    return x


class DataLoaderWrapper:
    """Infinite iteration, gradient-accumulation micro-batches, epoch tracking, checkpoint state (design §12.6).

    Yields one micro-batch per next(); `dataset.grad_accum` of them make one batch (one optimizer step). The optional
    `prepare_fn(micro_batch)` runs in the main process on each micro-batch, for all of a batch's micro-batches as
    soon as the batch is loaded, in order.
    """

    WAIT_WARN_FRACTION = 0.10
    WAIT_WINDOW = 100

    def __init__(self, dataset: TrainingDataset, num_workers: int = 2, prepare_fn=None):
        if len(dataset) == 0:
            raise RuntimeError('dataset is empty')
        self.dataset = dataset
        self.grad_accum = dataset.grad_accum
        self.prepare_fn = prepare_fn
        self.sampler = _CounterSampler()
        kw = dict(batch_size=None, sampler=self.sampler, num_workers=num_workers, collate_fn=_identity,
                  persistent_workers=num_workers > 0)
        if num_workers > 0:
            kw['prefetch_factor'] = 2
        self.loader = torch.utils.data.DataLoader(dataset, **kw)
        self._it = None
        self.batches_consumed = 0
        self.last_global_batch_size = 0     # examples in the last batch loaded, over all data-parallel ranks
        self._pending = []
        self._wait = 0.0
        self._busy = 0.0
        self._n_waited = 0
        self._last_return = None
        self.epoch = 1

    @property
    def n_batches(self):
        return len(self.dataset)

    def __len__(self):
        return self.n_batches * self.grad_accum

    def __iter__(self):
        return self

    def _update_epoch(self):
        self.epoch = self.batches_consumed // self.n_batches + 1

    def reset(self):
        """Back to the first batch of epoch 1 (eval runs one full pass per timestep quantile)."""
        self._it = None
        self._pending = []
        self._last_return = None
        self.batches_consumed = 0
        self._update_epoch()

    def __next__(self):
        if not self._pending:
            if self._it is None:
                self.sampler.start = self.batches_consumed
                self._it = iter(self.loader)
            t0 = time.monotonic()
            if self._last_return is not None:
                self._busy += t0 - self._last_return
            micro_batches = next(self._it)
            t1 = time.monotonic()
            self._wait += t1 - t0
            self._n_waited += 1
            self._check_wait()
            self.last_global_batch_size = sum(len(mb['caption']) for mb in micro_batches) * self.dataset.dp_world
            if self.prepare_fn is not None:
                micro_batches = [self.prepare_fn(mb) for mb in micro_batches]
            self._pending = list(micro_batches)
        mb = self._pending.pop(0)
        if not self._pending:
            self.batches_consumed += 1
            self._update_epoch()
        self._last_return = time.monotonic()
        return mb

    def _check_wait(self):
        if self._n_waited >= self.WAIT_WINDOW:
            total = self._wait + self._busy
            if total > 0 and self._wait / total > self.WAIT_WARN_FRACTION:
                warnings.warn(f'training waited on data for {100 * self._wait / total:.0f}% of the last {self._n_waited} '
                              'steps; consider more num_dataloader_workers or faster storage')
            self._wait = self._busy = 0.0
            self._n_waited = 0

    def state_dict(self) -> dict:
        return {'mode': self.dataset.mode, 'batches_consumed': self.batches_consumed,
                'order_fp': self.dataset.order_fp, 'n_batches': self.n_batches}

    def load_state_dict(self, state: dict):
        if self._it is not None:
            raise RuntimeError('load_state_dict must be called before iterating')
        bc = int(state['batches_consumed'])
        if self.dataset.mode == 'fixed' and state.get('mode') == 'fixed' and state.get('order_fp') != self.dataset.order_fp:
            n_old, n_new = int(state['n_batches']), self.n_batches
            e, i_old = divmod(bc, n_old)
            i_new = min(n_new - 1, int(round(i_old / n_old * n_new))) if i_old else 0
            warnings.warn(f'dataset or batch size changed since the checkpoint; resuming epoch {e + 1} at batch '
                          f'{i_new}/{n_new} (was {i_old}/{n_old})')
            bc = e * n_new + i_new
        self.batches_consumed = bc
        self._update_epoch()

    def sync_epoch(self):
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            return
        out = [None] * dist.get_world_size()
        dist.all_gather_object(out, self.epoch)
        self.epoch = max(out)
