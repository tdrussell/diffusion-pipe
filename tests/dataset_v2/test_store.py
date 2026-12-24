import os
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import torch

from dataset_v2 import records
from dataset_v2.keys import h128, keys_to_hilo
from dataset_v2.storage import LocalStorage
from dataset_v2.store import (KeyIndex, OldStoreError, StoreLock, StoreLockedError, StoreWriter, merge_store, read_arrow,
                              read_record_bytes, write_arrow, STATUS_SKIPPED)


def rec(i):
    return records.encode({'x': torch.full((4,), float(i)), 'i': i})


def test_storage_basics(tmp_path):
    s = LocalStorage(fd_cache_size=2)
    p = str(tmp_path / 'a' / 'f.bin')
    s.write_atomic(p, b'hello world')
    assert s.read_bytes(p) == b'hello world'
    assert s.read_bytes(p, 6, 5) == b'world'
    for i in range(5):
        s.write_atomic(str(tmp_path / f'{i}'), bytes([i]) * 3)
        assert s.read_bytes(str(tmp_path / f'{i}'), 1, 1) == bytes([i])
    # rewrite invalidates cached fd
    s.write_atomic(p, b'new')
    assert s.read_bytes(p) == b'new'
    w = s.open_append(str(tmp_path / 'ap'))
    assert w.write(b'abc') == 0 and w.write(b'de') == 3
    w.flush_durable()
    w.close()
    assert s.stat(str(tmp_path / 'ap')).size == 5
    assert s.stat(str(tmp_path / 'nope')) is None
    (tmp_path / 'tree' / 'sub' / '.hidden').mkdir(parents=True)
    (tmp_path / 'tree' / 'sub' / 'x.txt').write_text('1')
    (tmp_path / 'tree' / 'sub' / '.hidden' / 'y.txt').write_text('1')
    (tmp_path / 'tree' / '.z').write_text('1')
    (tmp_path / 'tree' / 'y.txt').write_text('12')
    files = sorted((f.relpath, f.size) for f in s.list_dir_recursive(str(tmp_path / 'tree')))
    assert files == [('sub/x.txt', 1), ('y.txt', 2)]


def test_write_commit_read(tmp_path):
    st = LocalStorage()
    d = str(tmp_path / 'store')
    w = StoreWriter(d, st, pack_size_bytes=500)
    keys = [h128('k', i) for i in range(20)]
    for i, k in enumerate(keys[:15]):
        w.append(k, rec(i), w=i, h=2 * i, frames=1, has_mask=i % 2 == 0)
    w.append(keys[15], None, w=7, h=8, frames=9)          # probe-only
    w.append_skipped(keys[16], 'decode_error: boom', {'path': 'x.jpg'})
    w.append(keys[0], rec(99))                             # duplicate within run: ignored
    w.close()
    assert len(os.listdir(os.path.join(d, 'packs'))) > 1   # rolled over
    assert merge_store(d, st) == 17
    idx = KeyIndex(d)
    rows = idx.locate_keys(keys)
    assert (rows[:17] >= 0).all() and (rows[17:] == -1).all()
    for i in range(15):
        r = rows[i]
        data = read_record_bytes(st, d, idx.pack_name(idx.col('pack_id')[r]), idx.col('offset')[r], idx.col('length')[r])
        out = records.decode(data)
        assert out['i'] == i
        assert idx.col('w')[r] == i and idx.col('h')[r] == 2 * i and bool(idx.col('has_mask')[r]) == (i % 2 == 0)
    assert idx.col('length')[rows[15]] == 0 and idx.col('frames')[rows[15]] == 9
    assert idx.col('status')[rows[16]] == STATUS_SKIPPED
    assert 'boom' in open(os.path.join(d, 'skipped.jsonl')).read()
    assert os.listdir(os.path.join(d, 'segments')) == []
    # contains_many
    hi, lo = keys_to_hilo(keys)
    assert idx.contains_many(hi, lo).tolist() == [True] * 17 + [False] * 3


def test_merge_idempotent_and_dedupe(tmp_path):
    st = LocalStorage()
    d = str(tmp_path / 'store')
    for run in range(3):
        w = StoreWriter(d, st)
        for i in range(10):
            w.append(h128('k', i), rec(i + 100 * run))
        w.close()
    merge_store(d, st)
    t1 = read_arrow(os.path.join(d, 'index.arrow'))
    assert t1.num_rows == 10
    merge_store(d, st)
    t2 = read_arrow(os.path.join(d, 'index.arrow'))
    assert t1.equals(t2)
    # first occurrence (the earliest segment by name is not guaranteed to be run 0, but it must be consistent)
    hi = t2.column('key_hi').to_numpy()
    assert (np.diff(hi.astype(np.float64)) >= 0).all()


def test_search_with_equal_hi(tmp_path):
    from dataset_v2.keys import hilo_to_key
    st = LocalStorage()
    d = str(tmp_path / 'store')
    w = StoreWriter(d, st)
    keys = [hilo_to_key(5, lo) for lo in (3, 1, 2)] + [hilo_to_key(1, 0), hilo_to_key(9, 9)]
    for k in keys:
        w.append(k, b'x')
    w.close()
    merge_store(d, st)
    idx = KeyIndex(d)
    assert (idx.locate_keys(keys) >= 0).all()
    assert (idx.locate_keys([hilo_to_key(5, 4), hilo_to_key(2, 0), hilo_to_key(10, 0)]) == -1).all()


def test_lock_contention(tmp_path):
    p = str(tmp_path / 'm' / '.lock')
    with StoreLock(p, 'dir'):
        code = f'from dataset_v2.store import StoreLock\nStoreLock({p!r}, "dir").acquire()'
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        assert r.returncode != 0 and 'another cache_dataset.py is running on dir' in r.stderr
    StoreLock(p).acquire().release()


CRASH_SCRIPT = textwrap.dedent('''
    import sys, time, torch
    from dataset_v2 import records
    from dataset_v2.keys import h128
    from dataset_v2.store import StoreWriter
    w = StoreWriter(sys.argv[1], commit_interval_s=0.05, pack_size_bytes=4000)
    for i in range(100000):
        w.append(h128('k', i), records.encode({'x': torch.full((16,), float(i)), 'i': i}))
        if i == 50:
            print('started', flush=True)
        time.sleep(0.0005)
''')


def test_crash_and_resume(tmp_path):
    d = str(tmp_path / 'store')
    n = 2000
    p = subprocess.Popen([sys.executable, '-c', CRASH_SCRIPT, d], stdout=subprocess.PIPE)
    assert p.stdout.readline().strip() == b'started'
    time.sleep(0.4)
    p.send_signal(signal.SIGKILL)
    p.wait()
    st = LocalStorage()
    merge_store(d, st)
    idx = KeyIndex(d)
    keys = [h128('k', i) for i in range(n)]
    have = idx.locate_keys(keys) >= 0
    assert 0 < have.sum() < n
    # Committed records are readable and correct.
    for i in np.nonzero(have)[0][:200]:
        r = idx.locate_keys([keys[i]])[0]
        out = records.decode(read_record_bytes(st, d, idx.pack_name(idx.col('pack_id')[r]), idx.col('offset')[r], idx.col('length')[r]))
        assert out['i'] == i
    # Resume: compute only missing.
    w = StoreWriter(d, st)
    for i in np.nonzero(~have)[0]:
        w.append(keys[i], records.encode({'x': torch.full((16,), float(i)), 'i': int(i)}))
    w.close()
    merge_store(d, st)
    idx = KeyIndex(d)
    assert (idx.locate_keys(keys) >= 0).all()
    t = idx.table
    pairs = set(zip(t.column('key_hi').to_pylist(), t.column('key_lo').to_pylist()))
    assert len(pairs) == t.num_rows   # duplicate-free
    for i in range(0, n, 97):
        r = idx.locate_keys([keys[i]])[0]
        out = records.decode(read_record_bytes(st, d, idx.pack_name(idx.col('pack_id')[r]), idx.col('offset')[r], idx.col('length')[r]))
        assert out['i'] == i


def test_old_index_is_an_error(tmp_path):
    d, st = str(tmp_path / 's'), LocalStorage()
    w = StoreWriter(d, st)
    w.append(b'k' * 16, b'data', 64, 32, 1, src_size=(640, 320))
    w.close()
    merge_store(d, st)
    idx = KeyIndex(d)
    assert (idx.col('src_w')[0], idx.col('src_h')[0]) == (640, 320)
    path = os.path.join(d, 'index.arrow')
    write_arrow(st, path, read_arrow(path).drop_columns(['src_w', 'src_h']))
    for f in (lambda: merge_store(d, st), lambda: KeyIndex(d)):
        with pytest.raises(OldStoreError, match='--regenerate_cache'):
            f()
