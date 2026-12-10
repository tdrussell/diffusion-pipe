"""Fixed iteration order and random sampling (design §12.2, §12.3)."""
import json
import math
import os
import warnings
from dataclasses import dataclass

import numpy as np

from .keys import h128, h128_int64

ORDER_VERSION = 1


def default_order_dir() -> str:
    return os.path.join(os.path.expanduser('~'), '.cache', 'diffusion-pipe', 'iteration_orders')


@dataclass
class DirView:
    """What the samplers need to know about one directory (global ids)."""
    d_hash: int
    plan_fp: str
    num_repeats: float
    sampling_weight: float
    ex_offset: int
    n_examples: int
    media_offset: int
    n_media: int


def order_fingerprint(dirs: list, bucket_gbs: dict, seed: int) -> str:
    """bucket_gbs: {bucket key tuple: GBS}."""
    return h128('order', sorted([(d.plan_fp, float(d.num_repeats)) for d in dirs]),
                sorted([(list(k), int(v)) for k, v in bucket_gbs.items()], key=repr), int(seed), ORDER_VERSION).hex()


def build_fixed_order(dirs: list, example_bucket: np.ndarray, bucket_keys: list, bucket_gbs: np.ndarray, seed: int):
    """example_bucket: global bucket id per global example. bucket_keys: key tuple per bucket id.
    Returns (order int64, batches int64 [n, 2], stats dict)."""
    ids = []
    for d in dirs:
        base = np.arange(d.ex_offset, d.ex_offset + d.n_examples, dtype=np.int64)
        k = int(math.floor(d.num_repeats))
        frac = d.num_repeats - k
        parts = [base] * k
        n_sub = int(round(frac * d.n_examples))
        if n_sub > 0:
            rng = np.random.default_rng([seed, d.d_hash, 1])
            parts.append(np.sort(rng.choice(base, size=n_sub, replace=False)))
        ids.extend(parts)
    ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    b = example_bucket[ids] if len(ids) else np.zeros(0, np.int64)
    so = np.argsort(b, kind='stable')
    ids, b = ids[so], b[so]
    order_parts, batches = [], []
    pos = 0
    stats = {'buckets': [], 'dropped': 0, 'total': int(len(ids))}
    # Canonical bucket order: by key, so the layout doesn't depend on bucket id assignment.
    bucket_order = sorted(range(len(bucket_keys)), key=lambda i: repr(bucket_keys[i]))
    starts = np.searchsorted(b, np.arange(len(bucket_keys)), 'left')
    ends = np.searchsorted(b, np.arange(len(bucket_keys)), 'right')
    for bi in bucket_order:
        sel = ids[starts[bi]:ends[bi]].copy()
        gbs = int(bucket_gbs[bi])
        rng = np.random.default_rng([seed, h128_int64('bucket', list(bucket_keys[bi]))])
        rng.shuffle(sel)
        keep = (len(sel) // gbs) * gbs
        dropped = len(sel) - keep
        stats['buckets'].append({'bucket': list(bucket_keys[bi]), 'examples': int(len(sel)), 'gbs': gbs,
                                 'batches': keep // gbs, 'dropped': int(dropped)})
        stats['dropped'] += int(dropped)
        if len(sel) and keep == 0:
            warnings.warn(f'bucket {bucket_keys[bi]} has {len(sel)} examples, fewer than its global batch size {gbs}; '
                          'all of them are dropped')
        elif dropped:
            print(f'[dataset_v2] bucket {bucket_keys[bi]}: dropping {dropped} of {len(sel)} examples (global batch size {gbs})')
        sel = sel[:keep]
        order_parts.append(sel)
        for s in range(0, keep, gbs):
            batches.append((pos + s, gbs))
        pos += keep
    order = np.concatenate(order_parts) if order_parts else np.zeros(0, np.int64)
    batches = np.array(batches, dtype=np.int64).reshape(-1, 2)
    stats['n_batches'] = int(len(batches))
    return order.astype(np.int64), batches, stats


def load_or_build_fixed_order(order_dir: str, order_fp: str, is_builder: bool, barrier_fn, build_fn):
    """Rank 0 builds the order if missing; the other ranks wait at barrier_fn() and then memory-map it."""
    d = os.path.join(order_dir, order_fp)
    oj = os.path.join(d, 'order.json')
    if is_builder and not os.path.exists(oj):
        order, batches, stats = build_fn()
        os.makedirs(d, exist_ok=True)
        for name, arr in (('order.npy', order), ('batches.npy', batches)):
            tmp = os.path.join(d, f'{name}.tmp.{os.getpid()}')
            with open(tmp, 'wb') as f:
                np.save(f, arr)
            os.replace(tmp, os.path.join(d, name))
        tmp = oj + f'.tmp.{os.getpid()}'
        with open(tmp, 'w') as f:
            json.dump({'order_fp': order_fp, **stats}, f, indent=1)
        os.replace(tmp, oj)
    if barrier_fn is not None:
        barrier_fn()
    if not os.path.exists(oj):
        raise RuntimeError(f'iteration order {d} missing (built by rank 0)')
    with open(oj) as f:
        meta = json.load(f)
    order = np.load(os.path.join(d, 'order.npy'), mmap_mode='r')
    batches = np.load(os.path.join(d, 'batches.npy'), mmap_mode='r')
    return order, batches, meta


class FixedSampler:
    def __init__(self, order, batches, seed: int):
        self.order = order
        self.batches = batches
        self.seed = seed
        self.n_batches = len(batches)
        self._perms = {}

    def perm(self, epoch: int) -> np.ndarray:
        p = self._perms.get(epoch)
        if p is None:
            p = np.random.default_rng([self.seed, 2, epoch]).permutation(self.n_batches)
            self._perms[epoch] = p
            while len(self._perms) > 2:
                self._perms.pop(next(iter(self._perms)))
        return p

    def global_batch(self, s: int) -> np.ndarray:
        if self.n_batches == 0:
            raise IndexError('empty dataset')
        epoch, i = divmod(int(s), self.n_batches)
        start, size = self.batches[self.perm(epoch)[i]]
        return np.asarray(self.order[start:start + size])

    def epoch_of(self, s: int) -> int:
        return int(s) // self.n_batches


class RandomSampler:
    """Image-level weighted sampling: bucket ∝ mass/GBS, then a weighted draw within the bucket (with replacement)."""

    def __init__(self, media_mass: np.ndarray, media_bucket: np.ndarray, bucket_gbs: np.ndarray,
                 example_start: np.ndarray, example_count: np.ndarray, n_images: int, seed: int):
        self.seed = seed
        self.example_start = example_start
        self.example_count = example_count
        order = np.argsort(media_bucket, kind='stable')
        nb = len(bucket_gbs)
        starts = np.searchsorted(media_bucket[order], np.arange(nb), 'left')
        ends = np.searchsorted(media_bucket[order], np.arange(nb), 'right')
        self.entries, self.cums, self.mass = [], [], np.zeros(nb)
        for b in range(nb):
            e = order[starts[b]:ends[b]]
            c = np.cumsum(media_mass[e], dtype=np.float64)
            self.entries.append(e)
            self.cums.append(c)
            self.mass[b] = c[-1] if len(c) else 0.0
        self.gbs = np.asarray(bucket_gbs, np.int64)
        w = self.mass / self.gbs
        if w.sum() <= 0:
            raise ValueError('random sampling: total sampling mass is zero')
        self.bucket_cum = np.cumsum(w)
        p = w / w.sum()
        self.mean_gbs = float((p * self.gbs).sum())
        self.nominal_len = int(math.ceil(n_images / self.mean_gbs)) if n_images else 0

    def global_batch(self, s: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, 3, int(s)])
        b = int(np.searchsorted(self.bucket_cum, rng.random() * self.bucket_cum[-1], 'right'))
        b = min(b, len(self.gbs) - 1)
        n = int(self.gbs[b])
        c = self.cums[b]
        pick = np.searchsorted(c, rng.random(n) * c[-1], 'right')
        pick = np.minimum(pick, len(c) - 1)
        media = self.entries[b][pick]
        j = rng.integers(0, self.example_count[media])
        return (self.example_start[media] + j).astype(np.int64)

    def bucket_probs(self):
        w = self.mass / self.gbs
        return w / w.sum()
