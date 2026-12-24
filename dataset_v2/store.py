"""Append-only record stores: packs, index segments, merge, lookup, locking (design §7.4)."""
import errno
import fcntl
import json
import os
import time
import uuid

import numpy as np
import pyarrow as pa

from .keys import keys_to_hilo
from .storage import LocalStorage, default_storage

STATUS_OK = 0
STATUS_SKIPPED = 1
NO_PACK = 0xFFFFFFFF

SEG_SCHEMA = pa.schema([
    ('key_hi', pa.uint64()), ('key_lo', pa.uint64()), ('pack', pa.string()), ('offset', pa.uint64()),
    ('length', pa.uint32()), ('status', pa.uint8()), ('w', pa.uint32()), ('h', pa.uint32()),
    ('frames', pa.uint32()), ('has_mask', pa.bool_()), ('src_w', pa.uint32()), ('src_h', pa.uint32()),
])
INDEX_SCHEMA = pa.schema([
    ('key_hi', pa.uint64()), ('key_lo', pa.uint64()), ('pack_id', pa.uint32()), ('offset', pa.uint64()),
    ('length', pa.uint32()), ('status', pa.uint8()), ('w', pa.uint32()), ('h', pa.uint32()),
    ('frames', pa.uint32()), ('has_mask', pa.bool_()), ('src_w', pa.uint32()), ('src_h', pa.uint32()),
])
_COLS = ('offset', 'length', 'status', 'w', 'h', 'frames', 'has_mask')


# ---------------------------------------------------------------- arrow helpers

def table_to_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, table.schema) as w:
        w.write_table(table, max_chunksize=max(1, table.num_rows))
    return sink.getvalue().to_pybytes()


def write_arrow(storage, path: str, table: pa.Table):
    storage.write_atomic(path, table_to_bytes(table))


def read_arrow(path: str) -> pa.Table:
    """Memory-mapped read of an Arrow IPC file (zero-copy)."""
    t = pa.ipc.open_file(pa.memory_map(path, 'r')).read_all()
    return t


def col_np(table: pa.Table, name: str) -> np.ndarray:
    c = table.column(name)
    if c.num_chunks == 1:
        return c.chunk(0).to_numpy(zero_copy_only=False)
    if c.num_chunks == 0:
        return np.zeros(0, dtype=c.type.to_pandas_dtype())
    return c.combine_chunks().to_numpy(zero_copy_only=False)


# ---------------------------------------------------------------- writer

class StoreWriter:
    """One writer per rank per run. Appends records to packs and commits index segments periodically."""

    def __init__(self, store_dir: str, storage=None, pack_size_bytes: int = 2 << 30, commit_interval_s: float = 30.0,
                 writer_id: str | None = None):
        self.store_dir = store_dir
        self.storage = storage or default_storage()
        self.pack_size_bytes = pack_size_bytes
        self.commit_interval_s = commit_interval_s
        self.writer_id = writer_id or uuid.uuid4().hex[:12]
        self.pack_seq = 0
        self.seg_seq = 0
        self.pack = None
        self.pack_name = None
        self.pending = []          # rows since last commit
        self.pending_skips = []    # skipped.jsonl lines since last commit
        self.written = set()       # keys written in this run
        self.last_commit = time.monotonic()
        self.num_appended = 0
        self.storage.makedirs(os.path.join(store_dir, 'packs'))
        self.storage.makedirs(os.path.join(store_dir, 'segments'))

    def _open_pack(self):
        self.pack_name = f'{self.writer_id}-{self.pack_seq:05d}.pack'
        self.pack_seq += 1
        self.pack = self.storage.open_append(os.path.join(self.store_dir, 'packs', self.pack_name))

    def __contains__(self, key: bytes) -> bool:
        return key in self.written

    def append(self, key: bytes, data: bytes | None, w: int = 0, h: int = 0, frames: int = 0, has_mask: bool = False,
               src_size: tuple = (0, 0)):
        """(w, h, frames) is the target size, src_size the item's own (w, h) before cropping and resizing."""
        if key in self.written:
            return
        if data:
            if self.pack is None or self.pack.size >= self.pack_size_bytes:
                if self.pack is not None:
                    self.pack.flush_durable()
                    self.pack.close()
                self._open_pack()
            off = self.pack.write(data)
            row = (key, self.pack_name, off, len(data), STATUS_OK, w, h, frames, has_mask, *src_size)
        else:
            row = (key, '', 0, 0, STATUS_OK, w, h, frames, has_mask, *src_size)
        self.written.add(key)
        self.pending.append(row)
        self.num_appended += 1
        self.maybe_commit()

    def append_skipped(self, key: bytes, reason: str, info: dict | None = None):
        if key in self.written:
            return
        self.written.add(key)
        self.pending.append((key, '', 0, 0, STATUS_SKIPPED, 0, 0, 0, False, 0, 0))
        self.pending_skips.append(json.dumps({'key': key.hex(), 'reason': reason, **(info or {})}))
        self.num_appended += 1
        self.maybe_commit()

    def maybe_commit(self):
        if time.monotonic() - self.last_commit >= self.commit_interval_s:
            self.commit()

    def commit(self):
        self.last_commit = time.monotonic()
        if not self.pending:
            return
        if self.pack is not None:
            self.pack.flush_durable()
        rows = self.pending
        hi, lo = keys_to_hilo([r[0] for r in rows])
        table = pa.table({
            'key_hi': pa.array(hi, pa.uint64()), 'key_lo': pa.array(lo, pa.uint64()),
            'pack': pa.array([r[1] for r in rows], pa.string()),
            'offset': pa.array([r[2] for r in rows], pa.uint64()),
            'length': pa.array([r[3] for r in rows], pa.uint32()),
            'status': pa.array([r[4] for r in rows], pa.uint8()),
            'w': pa.array([r[5] for r in rows], pa.uint32()),
            'h': pa.array([r[6] for r in rows], pa.uint32()),
            'frames': pa.array([r[7] for r in rows], pa.uint32()),
            'has_mask': pa.array([bool(r[8]) for r in rows], pa.bool_()),
            'src_w': pa.array([r[9] for r in rows], pa.uint32()),
            'src_h': pa.array([r[10] for r in rows], pa.uint32()),
        }, schema=SEG_SCHEMA)
        seg = os.path.join(self.store_dir, 'segments', f'{self.writer_id}-{self.seg_seq:05d}.seg.arrow')
        self.seg_seq += 1
        write_arrow(self.storage, seg, table)
        if self.pending_skips:
            # O_APPEND of whole lines: safe with concurrent writers on a local filesystem.
            fd = os.open(os.path.join(self.store_dir, 'skipped.jsonl'), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, ('\n'.join(self.pending_skips) + '\n').encode())
            finally:
                os.close(fd)
        self.pending = []
        self.pending_skips = []

    def close(self):
        self.commit()
        if self.pack is not None:
            self.pack.close()
            self.pack = None


# ---------------------------------------------------------------- merge

class OldStoreError(RuntimeError):
    pass


def _read_index(path: str, schema: pa.Schema) -> pa.Table:
    t = read_arrow(path)
    if missing := [c for c in schema.names if c not in t.column_names]:
        raise OldStoreError(f'{path} was written by an older version of the caching code (no {", ".join(missing)}). '
                            'Run cache_dataset.py again with --regenerate_cache to delete the cache and build a new one.')
    return t


def _load_pack_table(store_dir) -> list:
    p = os.path.join(store_dir, 'index.json')
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return json.load(f)['packs']


def merge_store(store_dir: str, storage=None) -> int:
    """Merge index + segments into a new sorted, deduplicated index (first occurrence wins). Returns rows in index.
    Pack ids are stable: the pack table only grows (gc sets entries to null)."""
    storage = storage or default_storage()
    seg_dir = os.path.join(store_dir, 'segments')
    segs = sorted(f for f in (os.listdir(seg_dir) if os.path.isdir(seg_dir) else []) if f.endswith('.seg.arrow'))
    index_path = os.path.join(store_dir, 'index.arrow')
    if not segs and os.path.exists(index_path):
        return _read_index(index_path, INDEX_SCHEMA).num_rows
    packs = _load_pack_table(store_dir)
    pack_ids = {p: i for i, p in enumerate(packs) if p is not None}

    parts = []
    if os.path.exists(index_path):
        t = _read_index(index_path, INDEX_SCHEMA)
        parts.append({c: col_np(t, c) for c in INDEX_SCHEMA.names})
    for s in segs:
        t = _read_index(os.path.join(seg_dir, s), SEG_SCHEMA)
        names = t.column('pack').to_pylist()
        ids = np.empty(len(names), np.uint32)
        for i, n in enumerate(names):
            if not n:
                ids[i] = NO_PACK
            else:
                if n not in pack_ids:
                    pack_ids[n] = len(packs)
                    packs.append(n)
                ids[i] = pack_ids[n]
        d = {c: col_np(t, c) for c in SEG_SCHEMA.names if c != 'pack'}
        d['pack_id'] = ids
        parts.append(d)

    if parts:
        cols = {c: np.concatenate([p[c] for p in parts]) for c in INDEX_SCHEMA.names}
    else:
        cols = {c: np.zeros(0, dtype=INDEX_SCHEMA.field(c).type.to_pandas_dtype()) for c in INDEX_SCHEMA.names}
    n = len(cols['key_hi'])
    order = np.lexsort((np.arange(n), cols['key_lo'], cols['key_hi']))
    hi, lo = cols['key_hi'][order], cols['key_lo'][order]
    keep = np.ones(n, bool)
    if n > 1:
        keep[1:] = (hi[1:] != hi[:-1]) | (lo[1:] != lo[:-1])
    sel = order[keep]
    table = pa.table({c: pa.array(cols[c][sel], INDEX_SCHEMA.field(c).type) for c in INDEX_SCHEMA.names}, schema=INDEX_SCHEMA)

    # json first (a superset pack table is harmless), then the index, then delete merged segments.
    storage.write_atomic(os.path.join(store_dir, 'index.json'), json.dumps({'packs': packs}).encode())
    write_arrow(storage, index_path, table)
    for s in segs:
        storage.delete(os.path.join(seg_dir, s))
    return table.num_rows


# ---------------------------------------------------------------- lookup

class KeyIndex:
    """Memory-mapped view of a merged index. Vectorized lookup by (key_hi, key_lo)."""

    def __init__(self, store_dir: str):
        self.store_dir = store_dir
        path = os.path.join(store_dir, 'index.arrow')
        if os.path.exists(path):
            self.table = _read_index(path, INDEX_SCHEMA)
        else:
            self.table = INDEX_SCHEMA.empty_table()
        self.packs = _load_pack_table(store_dir)
        self.key_hi = col_np(self.table, 'key_hi')
        self.key_lo = col_np(self.table, 'key_lo')
        self._cols = {}

    def __len__(self):
        return len(self.key_hi)

    def col(self, name) -> np.ndarray:
        if name not in self._cols:
            self._cols[name] = col_np(self.table, name)
        return self._cols[name]

    def locate_many(self, hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
        hi = np.asarray(hi, np.uint64)
        lo = np.asarray(lo, np.uint64)
        out = np.full(len(hi), -1, np.int64)
        if len(self.key_hi) == 0 or len(hi) == 0:
            return out
        left = np.searchsorted(self.key_hi, hi, 'left')
        right = np.searchsorted(self.key_hi, hi, 'right')
        n = len(self.key_hi)
        lc = np.minimum(left, n - 1)
        fast = (right - left == 1) & (self.key_lo[lc] == lo)
        out[fast] = left[fast]
        slow = np.nonzero((right - left > 1))[0]
        for i in slow:
            a, b = left[i], right[i]
            j = a + np.searchsorted(self.key_lo[a:b], lo[i], 'left')
            if j < b and self.key_lo[j] == lo[i]:
                out[i] = j
        return out

    def contains_many(self, hi, lo) -> np.ndarray:
        return self.locate_many(hi, lo) >= 0

    def locate_keys(self, keys) -> np.ndarray:
        return self.locate_many(*keys_to_hilo(keys))

    def pack_name(self, pack_id: int) -> str | None:
        if pack_id == NO_PACK:
            return None
        return self.packs[pack_id]


def read_record_bytes(storage, store_dir: str, pack_name: str, offset: int, length: int) -> bytes:
    return storage.read_bytes(os.path.join(store_dir, 'packs', pack_name), int(offset), int(length))


# ---------------------------------------------------------------- locking

class StoreLockedError(RuntimeError):
    pass


class StoreLock:
    def __init__(self, lock_path: str, what: str = ''):
        self.lock_path = lock_path
        self.what = what
        self.fd = None

    def acquire(self):
        os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
        self.fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            os.close(self.fd)
            self.fd = None
            if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                raise StoreLockedError(f'another cache_dataset.py is running on {self.what or self.lock_path}') from None
            raise
        return self

    def release(self):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *a):
        self.release()


# ---------------------------------------------------------------- garbage collection


def gc_plan(store_dir: str, keep_packs: set) -> dict:
    """What gc_store would delete: {'packs': [names], 'bytes': n}."""
    pdir = os.path.join(store_dir, 'packs')
    names = sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []
    dead = [n for n in names if n not in keep_packs]
    return {'packs': dead, 'bytes': sum(os.path.getsize(os.path.join(pdir, n)) for n in dead)}


def gc_store(store_dir: str, keep_packs: set, storage=None) -> dict:
    """Delete packs not in keep_packs, and the index rows that point into them. Call with the store lock held.
    Order: new index (rows removed) → index.json (entries nulled) → delete pack files. A crash in between leaves
    only unreferenced files or stale json entries, never index rows pointing at missing packs."""
    storage = storage or default_storage()
    merge_store(store_dir, storage)
    plan = gc_plan(store_dir, keep_packs)
    dead = set(plan['packs'])
    if not dead:
        return plan
    packs = _load_pack_table(store_dir)
    dead_ids = np.array([i for i, p in enumerate(packs) if p in dead], np.uint32)
    index_path = os.path.join(store_dir, 'index.arrow')
    if os.path.exists(index_path):
        t = _read_index(index_path, INDEX_SCHEMA)
        pid = col_np(t, 'pack_id')
        keep = ~np.isin(pid, dead_ids)
        cols = {c: col_np(t, c)[keep] for c in INDEX_SCHEMA.names}
        nt = pa.table({c: pa.array(cols[c], INDEX_SCHEMA.field(c).type) for c in INDEX_SCHEMA.names}, schema=INDEX_SCHEMA)
        write_arrow(storage, index_path, nt)
    packs = [None if p in dead else p for p in packs]
    storage.write_atomic(os.path.join(store_dir, 'index.json'), json.dumps({'packs': packs}).encode())
    for n in sorted(dead):
        storage.delete(os.path.join(store_dir, 'packs', n))
    return plan
