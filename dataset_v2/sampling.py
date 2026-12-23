"""Fixed iteration order, random sampling, and deterministic item-level eval splits (design §12.2, §12.3)."""
import hashlib
import json
import math
import os
import warnings
from dataclasses import dataclass

import numpy as np

from .keys import h128, h128_int64

ORDER_VERSION = 1
SPLIT_VERSION = 1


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
    example_mask: np.ndarray | None = None    # bool[n_examples] when split/filtered; None = all examples
    split_key: object = None                  # included in order_fingerprint when not None
    group: str | None = None                  # likewise


def split_fingerprint(plan_fp: str, d_hash: int, split_settings: tuple) -> str:
    return h128('split', plan_fp, int(d_hash), list(split_settings), SPLIT_VERSION).hex()


def _resolve_split_count(size: int | None, frac: float | None, total: int, what: str, dir_name: str) -> int:
    if size is not None:
        return int(size)
    if frac is not None:
        n = int(round(frac * total))
        if frac > 0 and n == 0:
            raise ValueError(f'{dir_name}: {what}_fraction={frac} rounds to 0 items out of {total}')
        return n
    return 0


def compute_item_split(paths: list[str], d_hash: int, eval_seed: int,
                       eval_size: int | None, eval_fraction: float | None,
                       eval_train_size: int | None, eval_train_fraction: float | None,
                       dir_name: str = '') -> tuple[np.ndarray, np.ndarray]:
    """Deterministically select (eval_items, eval_train_items) item-row indices for one directory.

    Each item is hashed by its relative path with keyed blake2b-64 so membership stays stable across rescans.
    `eval_items` takes the smallest hashes (held out from train); `eval_train_items` takes the largest hashes
    among the remaining training items, so the two sets are always disjoint and independent.
    """
    n_items = len(paths)
    n_eval = _resolve_split_count(eval_size, eval_fraction, n_items, 'eval', dir_name)
    if n_eval > 0 and n_eval >= n_items:
        raise ValueError(
            f'{dir_name}: eval split requests {n_eval} items, leaving no training items (valid items: {n_items})')
    n_train = n_items - n_eval
    n_eval_train = _resolve_split_count(eval_train_size, eval_train_fraction, n_train, 'eval_train', dir_name)
    if n_eval_train > n_train:
        raise ValueError(
            f'{dir_name}: eval_train split requests {n_eval_train} items, but only {n_train} training items '
            f'remain after holding out {n_eval} eval items')
    if n_eval == 0 and n_eval_train == 0:
        empty = np.zeros(0, np.int64)
        return empty, empty

    key = h128('eval_split', int(eval_seed), int(d_hash))
    b2b = hashlib.blake2b
    from_bytes = int.from_bytes
    hs = np.fromiter(
        (from_bytes(b2b(p.encode('utf-8'), digest_size=8, key=key).digest(), 'little') for p in paths),
        dtype=np.uint64, count=n_items,
    )

    if n_eval > 0:
        part = np.argpartition(hs, n_eval - 1)
        thresh = hs[part[n_eval - 1]]
        less = np.flatnonzero(hs < thresh)
        eq = np.flatnonzero(hs == thresh)
        eval_items = np.sort(np.concatenate([less, eq[:n_eval - len(less)]])).astype(np.int64)
    else:
        eval_items = np.zeros(0, np.int64)

    if n_eval_train == 0:
        eval_train_items = np.zeros(0, np.int64)
    else:
        train_mask = np.ones(n_items, dtype=bool)
        train_mask[eval_items] = False
        train_idx = np.flatnonzero(train_mask)
        if n_eval_train == len(train_idx):
            eval_train_items = train_idx.astype(np.int64)
        else:
            th = hs[train_idx]
            pos = len(th) - n_eval_train
            part = np.argpartition(th, pos)
            thresh = th[part[pos]]
            greater = train_idx[th > thresh]
            eq = train_idx[th == thresh]
            need = n_eval_train - len(greater)
            tail = eq[-need:] if need > 0 else np.zeros(0, np.int64)
            eval_train_items = np.sort(np.concatenate([greater, tail])).astype(np.int64)

    return eval_items, eval_train_items


def load_or_build_item_split(order_dir: str, split_fp: str, is_builder: bool, barrier_fn, build_fn):
    """Rank 0 computes and caches (eval_items, eval_train_items) under order_dir/splits/<split_fp>/."""
    d = os.path.join(order_dir, 'splits', split_fp)
    sj = os.path.join(d, 'split.json')
    if is_builder and not os.path.exists(sj):
        eval_items, eval_train_items = build_fn()
        os.makedirs(d, exist_ok=True)
        for name, arr in (('eval.npy', eval_items), ('eval_train.npy', eval_train_items)):
            tmp = os.path.join(d, f'{name}.tmp.{os.getpid()}')
            with open(tmp, 'wb') as f:
                np.save(f, arr)
            os.replace(tmp, os.path.join(d, name))
        tmp = sj + f'.tmp.{os.getpid()}'
        with open(tmp, 'w') as f:
            json.dump({'split_fp': split_fp, 'n_eval': int(len(eval_items)),
                       'n_eval_train': int(len(eval_train_items))}, f, indent=1)
        os.replace(tmp, sj)
    if barrier_fn is not None:
        barrier_fn()
    if not os.path.exists(sj):
        raise RuntimeError(f'eval split {d} missing (built by rank 0)')
    return np.load(os.path.join(d, 'eval.npy')), np.load(os.path.join(d, 'eval_train.npy'))


def order_fingerprint(dirs: list, bucket_gbs: dict, seed: int) -> str:
    """bucket_gbs: {bucket key tuple: GBS}."""
    dir_entries = [
        (d.plan_fp, float(d.num_repeats)) if d.split_key is None
        else (d.plan_fp, float(d.num_repeats), d.split_key)
        for d in dirs
    ]
    # The bucket keys name the groups, but not which directory is in which group.
    dir_entries = [e if d.group is None else (*e, 'group', d.group) for e, d in zip(dir_entries, dirs)]
    return h128('order', sorted(dir_entries, key=repr),
                sorted([(list(k), int(v)) for k, v in bucket_gbs.items()], key=repr), int(seed), ORDER_VERSION).hex()


def build_fixed_order(dirs: list, example_bucket: np.ndarray, bucket_keys: list, bucket_gbs: np.ndarray, seed: int):
    """example_bucket: global bucket id per global example. bucket_keys: key tuple per bucket id.
    Returns (order int64, batches int64 [n, 2], stats dict)."""
    ids = []
    for d in dirs:
        if d.example_mask is None:
            base = np.arange(d.ex_offset, d.ex_offset + d.n_examples, dtype=np.int64)
        else:
            base = d.ex_offset + np.flatnonzero(d.example_mask).astype(np.int64)
        k = int(math.floor(d.num_repeats))
        frac = d.num_repeats - k
        parts = [base] * k
        n_sub = int(round(frac * len(base)))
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
        self.mean_gbs = len(order) / len(batches) if len(batches) else 0.0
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
            e = e[media_mass[e] > 0]
            c = np.cumsum(media_mass[e], dtype=np.float64)
            self.entries.append(e)
            self.cums.append(c)
            self.mass[b] = c[-1] if len(c) else 0.0
        self.gbs = np.asarray(bucket_gbs, np.int64)
        w = self.mass / self.gbs
        if w.sum() <= 0:
            raise ValueError('random sampling: total sampling mass is zero')
        self.active_buckets = np.flatnonzero(w > 0)
        self.bucket_cum = np.cumsum(w[self.active_buckets])
        p = w / w.sum()
        sizes = np.unique(self.gbs[self.active_buckets])
        self.mean_gbs = float(sizes[0] if len(sizes) == 1 else (p * self.gbs).sum())   # no rounding error for one size
        self.nominal_len = int(math.ceil(n_images / self.mean_gbs)) if n_images else 0

    def global_batch(self, s: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, 3, int(s)])
        idx = int(np.searchsorted(self.bucket_cum, rng.random() * self.bucket_cum[-1], 'right'))
        b = int(self.active_buckets[min(idx, len(self.active_buckets) - 1)])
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
