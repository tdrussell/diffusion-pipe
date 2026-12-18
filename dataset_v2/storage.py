"""Storage interface + LocalStorage (design §6). All cache and source file I/O goes through this."""
import os
import re
import shutil
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import BinaryIO, Iterator, Protocol


@dataclass(frozen=True)
class FileStat:
    relpath: str
    size: int
    mtime_ns: int
    is_dir: bool


class AppendWriter(Protocol):
    def write(self, data: bytes) -> int: ...          # returns the offset the data was written at
    def flush_durable(self) -> None: ...
    def close(self) -> None: ...
    @property
    def size(self) -> int: ...


class Storage(Protocol):
    def list_dir_recursive(self, root: str, exclude=None) -> Iterator[FileStat]: ...
    def stat(self, path: str) -> FileStat | None: ...
    def read_bytes(self, path: str, offset: int = 0, length: int | None = None) -> bytes: ...
    def open_read(self, path: str) -> BinaryIO: ...
    def write_atomic(self, path: str, data: bytes) -> None: ...
    def open_append(self, path: str) -> AppendWriter: ...
    def delete(self, path: str) -> None: ...
    def makedirs(self, path: str) -> None: ...


class _FdCache:
    """Per-process LRU of open read-only file descriptors. Keyed by PID so forked workers never share descriptors."""

    def __init__(self, capacity=256):
        self.capacity = capacity
        self.pid = None
        self.fds = OrderedDict()
        self.lock = threading.Lock()

    def get(self, path: str) -> int:
        with self.lock:
            if self.pid != os.getpid():
                # Inherited descriptors belong to the parent's cache; forget (don't close: the parent still uses them).
                self.fds = OrderedDict()
                self.pid = os.getpid()
            fd = self.fds.get(path)
            if fd is not None:
                self.fds.move_to_end(path)
                return fd
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0))
            self.fds[path] = fd
            while len(self.fds) > self.capacity:
                _, old = self.fds.popitem(last=False)
                os.close(old)
            return fd

    def invalidate(self, path: str):
        with self.lock:
            if self.pid == os.getpid() and path in self.fds:
                os.close(self.fds.pop(path))


class LocalAppendWriter:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, 'ab')
        self._size = self.f.tell()

    def write(self, data) -> int:
        off = self._size
        self.f.write(data)
        self._size += len(data)
        return off

    @property
    def size(self) -> int:
        return self._size

    def flush_durable(self):
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        if not self.f.closed:
            self.f.close()


def _fsync_dir(d: str):
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class LocalStorage:
    def __init__(self, fd_cache_size=256, list_threads=32):
        self._fds = _FdCache(fd_cache_size)
        self.list_threads = list_threads

    def __getstate__(self):
        return {'fd_cache_size': self._fds.capacity, 'list_threads': self.list_threads}

    def __setstate__(self, s):
        self.__init__(s['fd_cache_size'], s['list_threads'])

    def list_dir_recursive(self, root: str, exclude=None, on_progress=None) -> Iterator[FileStat]:
        """Recursive listing in a thread pool. Hidden entries (leading '.') are skipped.
        exclude(relpath, is_dir) -> bool can prune more. on_progress(n_files) is called as files are found.
        Yields files only (is_dir=False), in no particular order."""
        root = root.rstrip('/') or '/'
        results = []
        lock = threading.Lock()
        pending = [0]
        done = threading.Event()
        errors = []

        def scan(rel):
            try:
                full = os.path.join(root, rel) if rel else root
                out, subdirs = [], []
                with os.scandir(full) as it:
                    for e in it:
                        if e.name.startswith('.'):
                            continue
                        r = f'{rel}/{e.name}' if rel else e.name
                        if e.is_dir(follow_symlinks=True):
                            if exclude is None or not exclude(r, True):
                                subdirs.append(r)
                        elif e.is_file(follow_symlinks=True):
                            if exclude is not None and exclude(r, False):
                                continue
                            st = e.stat(follow_symlinks=True)
                            out.append(FileStat(r, st.st_size, st.st_mtime_ns, False))
                with lock:
                    results.extend(out)
                    pending[0] += len(subdirs)
                if on_progress is not None and out:
                    on_progress(len(out))
                for s in subdirs:
                    pool.submit(scan, s)
            except BaseException as ex:  # noqa
                with lock:
                    errors.append(ex)
            finally:
                with lock:
                    pending[0] -= 1
                    if pending[0] == 0:
                        done.set()

        with ThreadPoolExecutor(self.list_threads) as pool:
            pending[0] = 1
            pool.submit(scan, '')
            done.wait()
        if errors:
            raise errors[0]
        yield from results

    def stat(self, path: str) -> FileStat | None:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return None
        import stat as stat_mod
        return FileStat(path, st.st_size, st.st_mtime_ns, stat_mod.S_ISDIR(st.st_mode))

    def read_bytes(self, path: str, offset: int = 0, length: int | None = None) -> bytes:
        fd = self._fds.get(path)
        if length is None:
            length = os.fstat(fd).st_size - offset
        chunks = []
        got = 0
        while got < length:
            b = os.pread(fd, length - got, offset + got)
            if not b:
                raise EOFError(f'short read: {path} offset={offset} length={length} got={got}')
            chunks.append(b)
            got += len(b)
        return chunks[0] if len(chunks) == 1 else b''.join(chunks)

    def open_read(self, path: str) -> BinaryIO:
        return open(path, 'rb')

    def write_atomic(self, path: str, data: bytes) -> None:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = f'{path}.tmp.{os.getpid()}.{threading.get_ident()}'
        with open(tmp, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(d or '.')
        self._fds.invalidate(path)

    def open_append(self, path: str) -> LocalAppendWriter:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        return LocalAppendWriter(path)

    def delete(self, path: str) -> None:
        self._fds.invalidate(path)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    def makedirs(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def listdir(self, path: str) -> list[str]:
        try:
            return sorted(os.listdir(path))
        except FileNotFoundError:
            return []


_default = None


def default_storage() -> LocalStorage:
    global _default
    if _default is None:
        _default = LocalStorage()
    return _default


# ---------------------------------------------------------------- disk type


def is_rotational(path: str, sys_root: str = '/sys', mountinfo: str = '/proc/self/mountinfo') -> bool | None:
    """Whether `path` is on a spinning disk, from Linux sysfs. None when unknown (not Linux, a network or virtual
    filesystem, or a device not visible here)."""
    try:
        dev = os.stat(path).st_dev
    except OSError:
        return None
    return _dev_is_rotational(dev, os.path.realpath(path), sys_root, mountinfo)


def _dev_is_rotational(dev: int, realpath: str, sys_root: str, mountinfo: str) -> bool | None:
    if os.major(dev) != 0:
        dev_dir = os.path.join(sys_root, 'dev', 'block', f'{os.major(dev)}:{os.minor(dev)}')
    else:
        # Anonymous device number (btrfs, among others): find the device from the mount's source instead.
        name = _mount_source_device(realpath, mountinfo)
        if name is None:
            return None
        dev_dir = os.path.join(sys_root, 'class', 'block', name)
    dev_dir = os.path.realpath(dev_dir)
    # A partition has no queue/ of its own; its parent directory is the whole disk.
    for d in (dev_dir, os.path.dirname(dev_dir)):
        try:
            with open(os.path.join(d, 'queue', 'rotational')) as f:
                return f.read().strip() == '1'
        except OSError:
            continue
    return None


def _mount_source_device(realpath: str, mountinfo: str) -> str | None:
    """Block device name (e.g. 'sda1') of the mount containing realpath, if its source is a /dev path."""
    try:
        with open(mountinfo) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    best, source = -1, None
    for line in lines:
        fields = line.split(' ')
        if '-' not in fields:
            continue
        sep = fields.index('-')
        if len(fields) < 5 or len(fields) < sep + 3:
            continue
        mp = _unescape_mountinfo(fields[4])
        if (realpath == mp or realpath.startswith(mp.rstrip('/') + '/')) and len(mp) > best:
            best, source = len(mp), _unescape_mountinfo(fields[sep + 2])
    if source is None or not source.startswith('/dev/'):
        return None
    if os.path.exists(source):
        source = os.path.realpath(source)   # /dev/mapper/x -> /dev/dm-0
    return os.path.basename(source)


def _unescape_mountinfo(s: str) -> str:
    # mountinfo escapes space, tab, newline and backslash as \ooo octal.
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), s)
