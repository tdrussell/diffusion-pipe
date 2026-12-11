"""Training-time dataset: global view over plans, batch loading, collate, caption dropout, DataLoader wrapper
(design §12)."""
import math
import os
import time
import warnings

import numpy as np
import torch

from . import records
from .config import BatchConfig, DatasetConfig, with_eval_overrides
from .media import preprocess_item
from .plan import load_plan
from .sampling import (DirView, FixedSampler, RandomSampler, build_fixed_order, default_order_dir,
                       load_or_build_fixed_order, order_fingerprint)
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
    """Map-style dataset indexed by the global batch counter s. Returns this DP rank's collated slice."""

    def __init__(self, dataset_cfg: DatasetConfig, spec, batch_cfg: BatchConfig, dp_rank: int = 0, dp_world: int = 1,
                 barrier_fn=None, is_eval: bool = False, iteration_order_dir: str | None = None, storage=None):
        if batch_cfg.dp_world != dp_world:
            from dataclasses import replace
            batch_cfg = replace(batch_cfg, dp_world=dp_world)
        if is_eval:
            dataset_cfg = with_eval_overrides(dataset_cfg)
            if dataset_cfg.sampling != 'fixed':
                raise ValueError('eval datasets must use fixed sampling')
        self.cfg = dataset_cfg
        self.spec = spec
        self.batch_cfg = batch_cfg
        self.dp_rank, self.dp_world = dp_rank, dp_world
        self.is_eval = is_eval
        self.mode = dataset_cfg.sampling
        self.seed = dataset_cfg.seed
        self.storage = storage or default_storage()
        self._readers = {}

        # Canonical directory order (by d_hash): toml order never changes ids.
        ordered = sorted(dataset_cfg.directories, key=lambda d: d.d_hash())
        self.dirs = [_Dir(k, d, load_plan(d, spec)) for k, d in enumerate(ordered)]
        self.ex_off = np.cumsum([0] + [x.n_examples for x in self.dirs]).astype(np.int64)
        self.media_off = np.cumsum([0] + [x.n_media for x in self.dirs]).astype(np.int64)
        self.n_examples = int(self.ex_off[-1])

        # Global bucket table.
        codes = [_bucket_codes(x.m_kind, x.m_w, x.m_h, x.m_f, x.m_area) for x in self.dirs]
        uniq = np.unique(np.concatenate([np.unique(c) for c in codes])) if codes else np.zeros(0, np.uint64)
        self.bucket_keys = [_decode_code(c) for c in uniq]
        self.media_bucket = (np.concatenate([np.searchsorted(uniq, c) for c in codes]).astype(np.int32)
                             if codes else np.zeros(0, np.int32))
        self.bucket_per_rank = np.array([batch_cfg.per_rank(bucket_side(k), k[2]) for k in self.bucket_keys], np.int64)
        self.bucket_gbs = self.bucket_per_rank * dp_world

        views = [DirView(x.d.d_hash(), x.plan.plan_fp, x.d.num_repeats, x.d.sampling_weight, int(self.ex_off[k]),
                         x.n_examples, int(self.media_off[k]), x.n_media) for k, x in enumerate(self.dirs)]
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
                iteration_order_dir or default_order_dir(), self.order_fp, dp_rank == 0, barrier_fn, build)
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
                n_res = x.i_media_count[x.m_item_row].astype(np.float64)
                mass.append(m_i[x.m_item_row] / n_res)
                ex_start.append(x.m_ex_start.astype(np.int64) + self.ex_off[k])
                ex_count.append(x.m_ex_count.astype(np.int64))
                n_images += len(x.i_weight)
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

    def rank_slice(self, s: int) -> tuple[np.ndarray, int]:
        g = self.global_batch(s)
        per = len(g) // self.dp_world
        return g[self.dp_rank * per:(self.dp_rank + 1) * per], self.dp_rank * per

    def locate(self, g: int):
        k = int(np.searchsorted(self.ex_off, g, 'right') - 1)
        return self.dirs[k], int(g - self.ex_off[k])

    def bucket_of_example(self, g: int):
        x, e = self.locate(g)
        return self.bucket_keys[self.media_bucket[self.media_off[x.k] + int(x.e_media[e])]]

    def __getitem__(self, s: int) -> dict:
        ids, slot0 = self.rank_slice(s)
        exs = [self.load_example(int(g), s, slot0 + j) for j, g in enumerate(ids)]
        batch = collate(exs)
        batch['bucket'] = self.bucket_of_example(int(ids[0]))
        return batch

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
                                 x.d.video_clip_mode)
            out['pixels'] = mt.pixels
            if mt.mask is not None:
                out['mask'] = mt.mask
            if self.spec.audio_sample_rate:
                out['audio_pixels'] = mt.audio
            out['ref_pixels'] = mt.refs
        drop = self.dropout_draw(s, slot, x.d.caption_dropout)
        for i in x.te_rec:
            rows = x.e_te_u[i] if drop else x.e_te[i]
            r = int(rows[e])
            p, o, l = x.te_rec[i]
            out.update(self._read(x.plan.te_pack_paths[i][int(p[r])], o[r], l[r]))
        out['_hw'] = (int(x.m_h[m]), int(x.m_w[m]))
        out['caption'] = '' if drop else x.captions[int(x.e_caption[e])].as_py()
        out['is_video'] = is_video
        out['extra'] = {k: c[item_idx].as_py() for k, c in x.extra_cols.items()}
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
    """Batch examples (design §12.4). Each example may carry '_hw' (pixel h, w) used to fill missing masks."""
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


def split_batch(batch: dict, n: int) -> list:
    """Default micro-batch split: tensors on dim 0, lists sliced, None kept, dicts recursively; tuples copied.

    A value that collate left as a list because shapes differed (free-AR mode) is stacked again in each micro-batch
    whose items all have the same shape, so a micro-batch looks as if collate had built it from its own items.
    """
    def size_of(b):
        for v in b.values():
            if torch.is_tensor(v) or isinstance(v, list):
                return len(v)
            if isinstance(v, dict):
                s = size_of(v)
                if s is not None:
                    return s
        return None

    B = size_of(batch)
    if B is None or n == 1:
        return [batch] if n == 1 else [dict(batch) for _ in range(n)]
    if B % n:
        raise ValueError(f'batch of {B} cannot be split into {n} micro-batches')
    m = B // n

    def part(v, i):
        if torch.is_tensor(v):
            return v[i * m:(i + 1) * m]
        if isinstance(v, list):
            return v[i * m:(i + 1) * m]
        if isinstance(v, dict):
            return {k: part(x, i) for k, x in v.items()}
        return v

    def restack(k, v):
        if k in _LIST_KEYS or not isinstance(v, list) or not v or not all(torch.is_tensor(x) for x in v):
            return v
        return _stack_or_list(v)

    return [{k: restack(k, part(v, i)) for k, v in batch.items()} for i in range(n)]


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
    """Infinite iteration, gradient-accumulation micro-batches, epoch tracking, checkpoint state (design §12.6)."""

    WAIT_WARN_FRACTION = 0.10
    WAIT_WINDOW = 100

    def __init__(self, dataset: TrainingDataset, gradient_accumulation_steps: int = 1, num_workers: int = 2,
                 prepare_fn=None, split_fn=None):
        if len(dataset) == 0:
            raise RuntimeError('dataset is empty')
        self.dataset = dataset
        self.grad_accum = gradient_accumulation_steps
        self.prepare_fn = prepare_fn
        self.split_fn = split_fn or split_batch
        self.sampler = _CounterSampler()
        kw = dict(batch_size=None, sampler=self.sampler, num_workers=num_workers, collate_fn=_identity,
                  persistent_workers=num_workers > 0)
        if num_workers > 0:
            kw['prefetch_factor'] = 2
        self.loader = torch.utils.data.DataLoader(dataset, **kw)
        self._it = None
        self.batches_consumed = 0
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
            batch = next(self._it)
            t1 = time.monotonic()
            self._wait += t1 - t0
            self._n_waited += 1
            self._check_wait()
            if self.prepare_fn is not None:
                batch = self.prepare_fn(batch)
            self._pending = list(self.split_fn(batch, self.grad_accum))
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
