"""Listing → manifest; rescan diff; tar member indexing; source reader (design §5, §6.1)."""
import datetime
import io
import json
import os
import posixpath
import tarfile
import threading
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .config import DirectoryConfig
from .keys import h128, item_revision
from .storage import LocalStorage, default_storage, is_rotational
from .store import read_arrow, table_to_bytes

LISTING_VERSION = 1

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
try:
    from PIL import features as _pil_features
    if _pil_features.check('avif'):
        IMAGE_EXTENSIONS.add('.avif')
except Exception:  # pragma: no cover
    pass
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v', '.gif'}
CAPTION_EXTENSION = '.txt'
REJECTED_SUFFIXES = ('.tar.gz', '.tgz')

MEDIA_IMAGE = 0
MEDIA_VIDEO = 1

# Threads for listing when scan_threads is not set: 1 on a spinning disk, where parallel reads of different files make
# the head seek back and forth; otherwise 4 (header parsing holds the GIL, so more threads gain nothing).
DEFAULT_SCAN_THREADS = 4


class ListingError(RuntimeError):
    pass


def ext_of(path: str) -> str:
    return posixpath.splitext(path)[1].lower()


def media_type_of(path: str) -> int | None:
    e = ext_of(path)
    if e in IMAGE_EXTENSIONS:
        return MEDIA_IMAGE
    if e in VIDEO_EXTENSIONS:
        return MEDIA_VIDEO
    return None


def stem_key(path: str) -> str:
    return posixpath.splitext(path)[0]


# ---------------------------------------------------------------- containers


def normalize_member_name(name: str) -> str | None:
    """Container member name → the name used in item paths: `.` and empty components dropped (`./a//b.jpg` →
    `a/b.jpg`), matching what `posixpath.normpath` does to metadata file paths. None for names with `..` or nothing
    left."""
    parts = [p for p in name.split('/') if p not in ('', '.')]
    if not parts or '..' in parts:
        return None
    return '/'.join(parts)


@dataclass(frozen=True)
class MemberInfo:
    name: str
    data_offset: int
    size: int


class TarHandler:
    """Uncompressed tar: walk headers only; members are read as byte ranges of the tar file.

    Member names are normalized (`normalize_member_name`), so a tar made with `tar -cf x.tar .` (names like
    `./a.jpg`) gives the item path `x.tar/a.jpg`. Names with `..` are skipped. If a name appears more than once,
    the last entry wins, as when extracting."""

    @staticmethod
    def list_members(fileobj, on_member=None) -> Iterator[MemberInfo]:
        """on_member(end offset of the member in the tar) is called as each header is read."""
        members = {}
        try:
            with tarfile.open(fileobj=fileobj, mode='r:') as tf:
                for ti in tf:
                    if on_member is not None:
                        on_member(ti.offset_data + ti.size)
                    if not ti.isreg():
                        continue
                    name = normalize_member_name(ti.name)
                    if name is not None:
                        members[name] = MemberInfo(name, ti.offset_data, ti.size)
        except tarfile.ReadError as e:
            raise ListingError(f'cannot read tar (compressed or corrupt tars are not supported): {e}') from e
        yield from members.values()


CONTAINER_SUFFIXES = {'.tar': TarHandler}


def container_suffix(name: str) -> str | None:
    lname = name.lower()
    for s in CONTAINER_SUFFIXES:
        if lname.endswith(s):
            return s
    return None


class SourceReader:
    """All reads of source data go through here (design §6.1). Paths are relative to `root` or absolute."""

    def __init__(self, root: str, storage=None):
        self.root = root
        self.storage = storage or default_storage()
        self._isfile = {}
        self._members = {}
        self._lock = threading.Lock()

    def __getstate__(self):
        return {'root': self.root, 'storage': self.storage}

    def __setstate__(self, s):
        self.__init__(s['root'], s['storage'])

    def abspath(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.root, path)

    def _is_container_file(self, p: str) -> bool:
        r = self._isfile.get(p)
        if r is None:
            st = self.storage.stat(p)
            r = st is not None and not st.is_dir
            self._isfile[p] = r
        return r

    def resolve(self, path: str) -> tuple[str, str | None]:
        """→ (file path, member name or None). The first component with a container suffix that is a regular file
        is the container."""
        full = self.abspath(path)
        parts = full.split('/')
        for i in range(1, len(parts) - 1):
            if container_suffix(parts[i]):
                prefix = '/'.join(parts[: i + 1])
                if self._is_container_file(prefix):
                    return prefix, '/'.join(parts[i + 1:])
        return full, None

    def list_container(self, path: str, on_member=None) -> Iterator[MemberInfo]:
        full = self.abspath(path)
        handler = CONTAINER_SUFFIXES[container_suffix(full)]
        with self.storage.open_read(full) as f:
            yield from handler.list_members(f, on_member)

    def index_containers(self, paths: list, threads: int, progress: bool):
        """Read the member lists of these containers now, in parallel and with a progress bar, instead of one by one
        when a path in them is first used."""
        files = [(p, self.storage.stat(p).size) for p in paths]
        for members, (p, _) in zip(walk_containers(self, files, threads, progress), files):
            self._members[p] = {mi.name: mi for mi in members}

    def _member_map(self, container: str) -> dict:
        with self._lock:
            m = self._members.get(container)
        if m is None:
            m = {mi.name: mi for mi in self.list_container(container)}
            with self._lock:
                self._members[container] = m
        return m

    def read_item(self, row) -> bytes:
        if row.container_offset >= 0:
            container, _ = self.resolve(row.path)
            return self.storage.read_bytes(container, row.container_offset, row.container_size)
        return self.storage.read_bytes(self.abspath(row.path))

    def read_path(self, path: str) -> bytes:
        f, member = self.resolve(path)
        if member is None:
            return self.storage.read_bytes(f)
        # Normalized, so paths in manifests listed before names were normalized (`x.tar/./a.png`) still resolve.
        mi = self._member_map(f).get(normalize_member_name(member) or member)
        if mi is None:
            raise FileNotFoundError(f'{member} not found in {f}')
        return self.storage.read_bytes(f, mi.data_offset, mi.size)


# ---------------------------------------------------------------- progress


def _bar(progress: bool, **kw):
    """A progress bar that goes away when done, and never shows for work that takes under a second."""
    from tqdm import tqdm
    return tqdm(disable=not progress, dynamic_ncols=True, leave=False, delay=1, **kw)


def _map_with_bar(fn, items: list, threads: int, desc: str, progress: bool) -> list:
    """[fn(x) for x in items] in a thread pool. In chunks: a task per item takes long to queue for millions of items."""
    size = 256
    chunks = [items[i:i + size] for i in range(0, len(items), size)]
    out = []
    with _bar(progress, desc=desc, total=len(items), unit=' items') as bar, ThreadPoolExecutor(threads) as pool:
        for res in pool.map(lambda chunk: [fn(x) for x in chunk], chunks):
            out.extend(res)
            bar.update(len(res))
    return out


def walk_containers(reader: SourceReader, files: list, threads: int, progress: bool) -> Iterator[list[MemberInfo]]:
    """The member list of each container in files ([(path, size)]), in order.

    How many members there are is only known at the end, so the bar measures the position in the container files."""
    lock = threading.Lock()
    n_members = n_done = 0
    bar = _bar(progress, desc='reading tar headers', total=sum(size for _, size in files), unit='B', unit_scale=True)

    def advance(nbytes, members, done=0):
        nonlocal n_members, n_done
        with lock:
            n_members += members
            n_done += done
            rate = n_members / max(bar.format_dict['elapsed'], 1e-3) if progress else 0
            bar.set_postfix_str(f'{n_members:,} files ({rate:,.0f}/s), {n_done}/{len(files)} tars', refresh=False)
            bar.update(nbytes)

    def walk(file):
        path, size = file
        pos = pending = 0

        def on_member(end):
            nonlocal pos, pending
            pending += 1
            if pending >= 100:
                advance(end - pos, pending)
                pos, pending = end, 0

        members = list(reader.list_container(path, on_member))
        advance(size - pos, pending, done=1)
        return members

    with bar, ThreadPoolExecutor(threads) as pool:
        yield from pool.map(walk, files)


# ---------------------------------------------------------------- listing a tree (files + container members)


@dataclass
class Entry:
    path: str            # item path relative to the listed root
    size: int
    mtime_ns: int
    container_offset: int = -1
    container_size: int = -1


def list_tree(root: str, storage, reader: SourceReader, threads: int, exclude=None, progress: bool = True) -> list[Entry]:
    """Recursively list files under root, expanding containers into their members. Rejects compressed tars."""
    with _bar(progress, desc=f'listing {root}', unit=' files') as bar:
        files = list(storage.list_dir_recursive(root, exclude=exclude, on_progress=bar.update))
    for f in files:
        if f.relpath.lower().endswith(REJECTED_SUFFIXES):
            raise ListingError(f'{os.path.join(root, f.relpath)}: compressed tar files (.tar.gz/.tgz) are not supported; '
                               'use uncompressed .tar')
    entries = []
    containers = []
    for f in files:
        if container_suffix(f.relpath):
            containers.append(f)
        else:
            entries.append(Entry(f.relpath, f.size, f.mtime_ns))

    if containers:
        _log(f'listing {root}: found {len(files)} files, {len(containers)} of them tars; reading the tar headers')
        paths = [(os.path.join(root, f.relpath), f.size) for f in containers]
        for members, f in zip(walk_containers(reader, paths, threads, progress), containers):
            entries.extend(Entry(f'{f.relpath}/{m.name}', m.size, f.mtime_ns, m.data_offset, m.size)
                           for m in members if not posixpath.basename(m.name).startswith('.'))
    _log(f'listing {root}: found {len(entries)} files' + (' (including tar members)' if containers else ''))
    return entries


def _log(msg):
    print(f'[dataset_v2] {msg}', flush=True)


def scan_threads_for(path: str, threads: int | None) -> int:
    """threads if set; otherwise 1 on a spinning disk, else DEFAULT_SCAN_THREADS."""
    if threads is not None:
        return threads
    if is_rotational(path):
        _log(f'{path}: on a spinning disk, listing with 1 thread (set scan_threads to override)')
        return 1
    return DEFAULT_SCAN_THREADS


def _stem_map(entries: list[Entry], where: str) -> dict:
    """stem key → Entry for the image files of a control or mask folder."""
    out = {}
    for e in entries:
        if media_type_of(e.path) != MEDIA_IMAGE:
            continue
        k = stem_key(e.path)
        if k in out:
            raise ListingError(f'{where}: two files with the same stem {k!r}: {out[k].path} and {e.path}')
        out[k] = e
    return out


# ---------------------------------------------------------------- manifest


MANIFEST_BASE_FIELDS = [
    ('path', pa.string()), ('container_offset', pa.int64()), ('container_size', pa.int64()),
    ('size', pa.int64()), ('mtime_ns', pa.int64()), ('media_type', pa.int8()),
    ('raw_captions', pa.list_(pa.large_string())), ('weight', pa.float32()), ('mask', pa.string()),
    ('refs', pa.list_(pa.string())), ('ref_revisions', pa.list_(pa.binary(16))), ('mask_revision', pa.binary(16)),
    ('hint_width', pa.int64()), ('hint_height', pa.int64()), ('hint_frames', pa.int64()), ('hint_fps', pa.float64()),
]
HINT_COLS = ('hint_width', 'hint_height', 'hint_frames', 'hint_fps')


@dataclass
class ManifestRow:
    item_idx: int
    path: str
    container_offset: int
    container_size: int
    size: int
    mtime_ns: int
    media_type: int
    raw_captions: list
    weight: float
    mask: str | None
    refs: list
    ref_revisions: list
    mask_revision: bytes | None
    hint_width: int | None = None
    hint_height: int | None = None
    hint_frames: int | None = None
    hint_fps: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def is_video(self) -> bool:
        return self.media_type == MEDIA_VIDEO

    @property
    def revision(self) -> bytes:
        return item_revision(self.path, self.size, self.mtime_ns, self.container_offset)


class Manifest:
    """Memory-mapped manifest of one directory."""

    def __init__(self, dir_path: str, table: pa.Table, meta: dict):
        self.dir_path = dir_path
        self.table = table
        self.meta = meta
        self.extra_cols = [c for c in table.column_names if c.startswith('extra_')]

    @property
    def manifest_id(self) -> str:
        return self.meta['manifest_id']

    def __len__(self):
        return self.table.num_rows

    def rows(self, indices=None) -> list[ManifestRow]:
        t = self.table if indices is None else self.table.take(pa.array(np.asarray(indices, dtype=np.int64)))
        idx = range(self.table.num_rows) if indices is None else [int(i) for i in indices]
        cols = {c: t.column(c).to_pylist() for c in t.column_names}
        out = []
        for j, i in enumerate(idx):
            kw = {name: cols[name][j] for name, _ in MANIFEST_BASE_FIELDS}
            kw['raw_captions'] = kw['raw_captions'] or []
            kw['refs'] = kw['refs'] or []
            kw['ref_revisions'] = kw['ref_revisions'] or []
            extra = {c[len('extra_'):]: cols[c][j] for c in self.extra_cols}
            out.append(ManifestRow(item_idx=i, extra=extra, **kw))
        return out

    def row(self, i: int) -> ManifestRow:
        return self.rows([i])[0]


def listing_fingerprint(d: DirectoryConfig) -> str:
    mf = None
    if d.metadata_file:
        st = os.stat(d.metadata_file)
        mf = (d.metadata_file, st.st_size, st.st_mtime_ns)
    key = ['listing', d.path, list(d.control_paths), d.mask_path, mf, LISTING_VERSION]
    if d.caption_columns:   # appended only when set, so listings made without it keep their fingerprint
        key.append(('caption_columns', list(d.caption_columns)))
    return h128(*key).hex()


def listing_dir(d: DirectoryConfig) -> str:
    return os.path.join(d.cache_dir, 'listing', listing_fingerprint(d))


def load_manifest(d: DirectoryConfig) -> Manifest | None:
    ld = listing_dir(d)
    mj = os.path.join(ld, 'manifest.json')
    ma = os.path.join(ld, 'manifest.arrow')
    if not (os.path.exists(mj) and os.path.exists(ma)):
        return None
    with open(mj) as f:
        meta = json.load(f)
    return Manifest(d.path, read_arrow(ma), meta)


def _rel_or_abs(p: str, root: str) -> str:
    """Store paths relative to the dataset directory when under it (so moving the dataset keeps keys valid)."""
    rp = os.path.relpath(p, root)
    return p if rp.startswith('..') else rp


def _read_metadata_rows(reader: SourceReader, path: str) -> list[dict]:
    data = reader.read_path(path)
    if path.endswith('.parquet'):
        import pyarrow.parquet as pq
        # use_threads=False: with pyarrow 26.0.1, a threaded read from an in-memory buffer makes the process abort
        # at exit ("terminate called without an active exception", exit 134), even long after the read.
        return pq.read_table(io.BytesIO(data), use_threads=False).to_pylist()
    rows = []
    for ln, line in enumerate(data.decode('utf-8').splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ListingError(f'{path}:{ln + 1}: invalid JSON: {e}') from None
    return rows


META_KNOWN = {'file', 'caption', 'weight', 'refs', 'mask', 'width', 'height', 'frames', 'fps'}


def _check_caption_columns(d: DirectoryConfig, rows: list, where: str):
    """caption_columns must name columns of the metadata file other than the reserved ones, and replaces its
    caption column."""
    if not rows:
        return
    keys = set().union(*(r.keys() for r in rows))
    has_caption = any(r.get('caption') is not None for r in rows)
    if d.caption_columns:
        reserved = [c for c in d.caption_columns if c in META_KNOWN and c != 'caption']
        if reserved:
            raise ListingError(f'{where}: caption_columns: {reserved} are reserved metadata columns')
        missing = [c for c in d.caption_columns if c not in keys]
        if missing:
            raise ListingError(f'{where}: caption_columns: {missing} not in the metadata file')
        if has_caption and 'caption' not in d.caption_columns:
            raise ListingError(f'{where}: the metadata file has a caption column, which caption_columns replaces; '
                               f"add 'caption' to caption_columns or drop the column")


def _check_some_caption(d: DirectoryConfig, m: 'Manifest'):
    """A metadata file that gives no item a caption (no caption column, no sidecars) but has other string columns
    most likely has its captions under other names: an error rather than training on empty captions. Checked on
    every use of the listing, cached or not, since caption_fn and sidecars don't change the listing's key."""
    if not d.metadata_file or d.caption_columns or d.caption_fn or m.table.num_rows == 0:
        return
    if (pc.sum(pc.list_value_length(m.table['raw_captions'])).as_py() or 0) > 0:
        return
    text_cols = sorted(
        c[len('extra_'):] for c in m.extra_cols
        if pa.types.is_string(m.table.schema.field(c).type) or pa.types.is_large_string(m.table.schema.field(c).type)
    )
    if text_cols:
        raise ListingError(f'{d.name()}: no item has a caption, but the metadata file has string columns '
                           f'{text_cols}: list the ones to train on in caption_columns (or build captions with '
                           f'caption_fn)')


def scan_directory(d: DirectoryConfig, storage=None, threads: int | None = None,
                   progress: bool = True) -> tuple[pa.Table, dict]:
    """List one directory. Returns (manifest table sorted by path, skipped counts). threads=None: chosen per
    source path by scan_threads_for."""
    storage = storage or default_storage()
    path_threads = threads
    threads = scan_threads_for(d.path, path_threads)
    reader = SourceReader(d.path, storage)
    skipped = {'missing_file': 0, 'missing_mask': 0}
    where = d.name()

    default_cache = os.path.join(d.path, 'cache')
    excl_meta = os.path.relpath(d.metadata_file, d.path) if d.metadata_file else None

    def exclude(rel, is_dir):
        if is_dir and rel == 'cache' and d.cache_dir == default_cache:
            return True
        return excl_meta is not None and rel == excl_meta

    # ---- items
    meta_rows = None
    items = {}            # path -> Entry
    sidecars = {}         # stem key -> Entry
    if d.metadata_file:
        _log(f'{where}: reading {d.metadata_file}')
        meta_rows = _read_metadata_rows(reader, d.metadata_file)
        _check_caption_columns(d, meta_rows, where)
    else:
        for e in list_tree(d.path, storage, reader, threads, exclude, progress):
            mt = media_type_of(e.path)
            if mt is not None:
                items[e.path] = e
            elif ext_of(e.path) == CAPTION_EXTENSION:
                sidecars[stem_key(e.path)] = e

    def stat_path(rel: str) -> Entry | None:
        f, member = reader.resolve(rel)
        if member is None:
            st = storage.stat(f)
            if st is None or st.is_dir:
                return None
            return Entry(rel, st.size, st.mtime_ns)
        try:
            mi = reader._member_map(f).get(normalize_member_name(member) or member)
        except FileNotFoundError:
            return None
        if mi is None:
            return None
        st = storage.stat(f)
        return Entry(rel, mi.size, st.mtime_ns, mi.data_offset, mi.size)

    def norm_meta_path(p, col):
        if not isinstance(p, str) or not p:
            raise ListingError(f'{where}: metadata column {col!r} must be a non-empty path string, got {p!r}')
        if os.path.isabs(p):
            rp = os.path.relpath(os.path.realpath(p) if not container_suffix(p) else p, d.path)
            if rp.startswith('..'):
                raise ListingError(f'{where}: metadata path {p!r} is not under the directory')
            return rp
        return posixpath.normpath(p)

    meta_by_path = {}
    if meta_rows is not None:
        has_refs = any(r.get('refs') for r in meta_rows)
        if has_refs and d.control_paths:
            raise ListingError(f'{where}: the metadata refs column cannot be combined with control_path')
        paths = [norm_meta_path(r.get('file'), 'file') for r in meta_rows]
        resolved = [reader.resolve(p) for p in paths if any(f'{s}/' in p.lower() for s in CONTAINER_SUFFIXES)]
        reader.index_containers(sorted({f for f, member in resolved if member is not None}), threads, progress)
        stats = _map_with_bar(stat_path, paths, threads, 'checking files', progress)
        for p, r, st in zip(paths, meta_rows, stats):
            if media_type_of(p) is None:
                raise ListingError(f'{where}: metadata file entry {p!r} is not a supported image/video type')
            if st is None:
                skipped['missing_file'] += 1
                continue
            if p in items:
                raise ListingError(f'{where}: metadata file lists {p!r} twice')
            items[p] = st
            meta_by_path[p] = r
        if skipped['missing_file']:
            warnings.warn(f'{where}: {skipped["missing_file"]} files listed in the metadata file are missing; dropped')

    paths = sorted(items)

    # ---- controls
    ctrl_maps = []
    for k, cp in enumerate(d.control_paths):
        cr = SourceReader(cp, storage)
        ents = list_tree(cp, storage, cr, scan_threads_for(cp, path_threads), progress=progress)
        ctrl_maps.append((cp, _stem_map(ents, f'{where} control_path {cp}')))
    mask_map = None
    if d.mask_path:
        mr = SourceReader(d.mask_path, storage)
        ents = list_tree(d.mask_path, storage, mr, scan_threads_for(d.mask_path, path_threads), progress=progress)
        mask_map = _stem_map(ents, f'{where} mask_path {d.mask_path}')

    # ---- captions (parallel reads)
    def caption_for(p):
        r = meta_by_path.get(p)
        if r is not None and d.caption_columns:
            caps = [r[c] for c in d.caption_columns if r.get(c) is not None]
            if not all(isinstance(c, str) for c in caps):
                raise ListingError(f'{where}: caption_columns values for {p!r} must be strings')
            if caps:
                return caps
        elif r is not None and r.get('caption') is not None:
            c = r['caption']
            if isinstance(c, str):
                return [c]
            if isinstance(c, (list, tuple)) and all(isinstance(x, str) for x in c):
                return list(c)
            raise ListingError(f'{where}: caption for {p!r} must be a string or list of strings')
        sk = stem_key(p)
        sc = sidecars.get(sk)
        if sc is None and meta_rows is not None:
            sc = stat_path(sk + CAPTION_EXTENSION)
        if sc is None:
            return []
        # By the offset found when listing: read_path would walk the tar's headers again to find the member.
        return [reader.read_item(sc).decode('utf-8', errors='replace').strip()]

    captions = _map_with_bar(caption_for, paths, threads, 'reading captions', progress)

    # ---- refs, masks, revisions
    cols = {name: [] for name, _ in MANIFEST_BASE_FIELDS}
    extra_cols = {}
    for p, caps in _bar(progress, iterable=zip(paths, captions), desc='building the manifest', total=len(paths),
                        unit=' items'):
        e = items[p]
        r = meta_by_path.get(p, {})
        refs, ref_revs = [], []
        if d.control_paths:
            sk = stem_key(p)
            for cp, m in ctrl_maps:
                ce = m.get(sk)
                if ce is None:
                    raise ListingError(f'{where}: missing reference image for {p!r} in control_path {cp} (stem {sk!r})')
                full = os.path.join(cp, ce.path)
                rp = _rel_or_abs(full, d.path)
                refs.append(rp)
                ref_revs.append(item_revision(rp, ce.size, ce.mtime_ns, ce.container_offset))
        elif r.get('refs'):
            for rr in r['refs']:
                rp = norm_meta_path(rr, 'refs')
                if media_type_of(rp) != MEDIA_IMAGE:
                    raise ListingError(f'{where}: reference {rr!r} of {p!r} must be an image (videos are not supported as references)')
                st = stat_path(rp)
                if st is None:
                    raise ListingError(f'{where}: missing reference image {rr!r} for {p!r}')
                refs.append(rp)
                ref_revs.append(item_revision(rp, st.size, st.mtime_ns, st.container_offset))
        mask, mask_rev = None, None
        if r.get('mask'):
            mp = norm_meta_path(r['mask'], 'mask')
            st = stat_path(mp)
            if st is None:
                skipped['missing_mask'] += 1
            else:
                mask, mask_rev = mp, item_revision(mp, st.size, st.mtime_ns, st.container_offset)
        elif mask_map is not None:
            me = mask_map.get(stem_key(p))
            if me is None:
                skipped['missing_mask'] += 1
            else:
                mp = _rel_or_abs(os.path.join(d.mask_path, me.path), d.path)
                mask, mask_rev = mp, item_revision(mp, me.size, me.mtime_ns, me.container_offset)

        w = r.get('weight')
        cols['path'].append(p)
        cols['container_offset'].append(e.container_offset)
        cols['container_size'].append(e.container_size)
        cols['size'].append(e.size)
        cols['mtime_ns'].append(e.mtime_ns)
        cols['media_type'].append(media_type_of(p))
        cols['raw_captions'].append(caps)
        cols['weight'].append(1.0 if w is None else float(w))
        cols['mask'].append(mask)
        cols['refs'].append(refs)
        cols['ref_revisions'].append(ref_revs)
        cols['mask_revision'].append(mask_rev)
        cols['hint_width'].append(r.get('width'))
        cols['hint_height'].append(r.get('height'))
        cols['hint_frames'].append(r.get('frames'))
        cols['hint_fps'].append(None if r.get('fps') is None else float(r['fps']))
        for k, v in r.items():
            if k in META_KNOWN or k in d.caption_columns:
                continue
            if v is not None and not isinstance(v, (bool, int, float, str)):
                raise ListingError(f'{where}: extra metadata column {k!r} must be a scalar (bool/int/float/str), got {type(v).__name__}')
            extra_cols.setdefault(k, {})[p] = v

    arrays = {name: pa.array(cols[name], typ) for name, typ in MANIFEST_BASE_FIELDS}
    for k in sorted(extra_cols):
        vals = [extra_cols[k].get(p) for p in paths]
        if any(isinstance(v, str) for v in vals) and all(v is None or isinstance(v, str) for v in vals):
            arrays[f'extra_{k}'] = pa.array(vals, pa.large_string())
        else:
            arrays[f'extra_{k}'] = pa.array(vals)
    table = pa.table(arrays)
    if skipped['missing_mask'] and mask_map is not None:
        _log(f'{where}: {skipped["missing_mask"]} items have no mask')
    return table, skipped


def _manifest_rows_signature(table: pa.Table) -> dict:
    cols = [c for c in table.column_names]
    data = {c: table.column(c).to_pylist() for c in cols}
    return {data['path'][i]: tuple((c, data[c][i]) for c in cols) for i in range(table.num_rows)}


def diff_manifests(old: pa.Table, new: pa.Table) -> dict:
    a, b = _manifest_rows_signature(old), _manifest_rows_signature(new)
    added = [p for p in b if p not in a]
    removed = [p for p in a if p not in b]
    changed = [p for p in b if p in a and a[p] != b[p]]
    same_schema = old.schema.equals(new.schema)
    return {'added': added, 'removed': removed, 'changed': changed, 'any': bool(added or removed or changed or not same_schema)}


def write_manifest(d: DirectoryConfig, table: pa.Table, skipped: dict, storage) -> Manifest:
    ld = listing_dir(d)
    meta = {
        'manifest_id': uuid.uuid4().hex,
        'listing_fingerprint': listing_fingerprint(d),
        'num_items': table.num_rows,
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'skipped': skipped,
    }
    storage.makedirs(ld)
    storage.write_atomic(os.path.join(ld, 'manifest.arrow'), table_to_bytes(table))
    storage.write_atomic(os.path.join(ld, 'manifest.json'), json.dumps(meta, indent=1).encode())
    return Manifest(d.path, read_arrow(os.path.join(ld, 'manifest.arrow')), meta)


def write_source_json(d: DirectoryConfig, storage):
    p = os.path.join(d.cache_dir, 'source.json')
    if not os.path.exists(p):
        storage.write_atomic(p, json.dumps({'path': d.path}).encode())


def check_cache_writable(d: DirectoryConfig):
    target = d.cache_dir
    probe = target
    while not os.path.exists(probe):
        probe = os.path.dirname(probe)
    if not os.access(probe, os.W_OK):
        hint = '' if d.cache_dir != os.path.join(d.path, 'cache') else '; set cache_root in the dataset config'
        raise PermissionError(f'{d.name()}: cache directory {target} is not writable{hint}')


def ensure_manifest(d: DirectoryConfig, storage=None, rescan: bool = False, threads: int | None = None,
                    log=_log, progress: bool = True) -> Manifest:
    """Rank 0: trust an existing manifest, or list (again). Returns the current manifest."""
    storage = storage or default_storage()
    check_cache_writable(d)
    storage.makedirs(d.cache_dir)
    write_source_json(d, storage)
    old = load_manifest(d)
    if old is not None and not rescan:
        _check_some_caption(d, old)
        return old
    table, skipped = scan_directory(d, storage, threads, progress)
    if old is not None:
        diff = diff_manifests(old.table, table)
        log(f'{d.name()}: rescan: {len(diff["added"])} added, {len(diff["removed"])} removed, {len(diff["changed"])} changed')
        if not diff['any']:
            _check_some_caption(d, old)
            return old
    m = write_manifest(d, table, skipped, storage)
    log(f'{d.name()}: listed {m.meta["num_items"]} items')
    _check_some_caption(d, m)
    return m
