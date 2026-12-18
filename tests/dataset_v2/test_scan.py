import os
import time

import pytest

from dataset_v2.config import parse_dataset_config
from dataset_v2.scan import (ListingError, MEDIA_IMAGE, MEDIA_VIDEO, SourceReader, ensure_manifest, listing_dir,
                             load_manifest)
from dataset_v2.storage import LocalStorage


def dcfg(base, **d):
    kw = {'resolutions': [256]}
    return parse_dataset_config({**kw, 'directory': [d]}, base_dir=str(base)).directories[0]


def by_path(m):
    return {r.path: r for r in m.rows()}


def test_folder_listing(testdata):
    d = dcfg(testdata, path='images')
    m = ensure_manifest(d, threads=4)
    rows = by_path(m)
    assert sorted(rows) == [
        'broken.jpg', 'empty_cap.jpg', 'exif_rot.jpg', 'shards/0001.tar/b.png', 'shards/0001.tar/c.webp',
        'shards/0001.tar/x/a.jpg', 'sq_512.jpg', 'sub/deeper/t_300x700.png', 'sub/pano_1024x256.jpg',
        'tall_512x768.webp', 'tiny_64x64.jpg', 'wide_768x512.png',
    ]
    assert [r.path for r in m.rows()] == sorted(rows)   # sorted by path
    assert rows['sq_512.jpg'].raw_captions == ['a square image, blue']
    assert rows['sub/deeper/t_300x700.png'].raw_captions == ['narrow tall']
    assert rows['tiny_64x64.jpg'].raw_captions == []       # no caption source
    assert rows['empty_cap.jpg'].raw_captions == ['']      # empty file
    assert rows['shards/0001.tar/x/a.jpg'].raw_captions == ['tar image a']
    assert rows['shards/0001.tar/c.webp'].raw_captions == []
    assert all(r.media_type == MEDIA_IMAGE for r in rows.values())
    assert rows['sq_512.jpg'].container_offset == -1
    assert os.path.exists(os.path.join(d.cache_dir, 'source.json'))
    assert m.meta['num_items'] == 12


def test_tar_offsets(testdata):
    d = dcfg(testdata, path='images')
    m = ensure_manifest(d, threads=4)
    reader = SourceReader(d.path, LocalStorage())
    for r in m.rows():
        if r.container_offset >= 0:
            data = reader.read_item(r)
            assert len(data) == r.container_size == r.size
            from PIL import Image
            import io
            Image.open(io.BytesIO(data)).load()
    # read_path for a member
    assert reader.read_path('shards/0001.tar/x/a.txt') == b'tar image a'


def test_trust_existing_manifest(testdata):
    d = dcfg(testdata, path='images')
    m1 = ensure_manifest(d, threads=4)
    os.remove(testdata / 'images' / 'tiny_64x64.jpg')
    m2 = ensure_manifest(d, threads=4)
    assert m2.manifest_id == m1.manifest_id and len(m2) == len(m1)
    assert load_manifest(d).manifest_id == m1.manifest_id


def test_rescan_diff(testdata, capsys):
    d = dcfg(testdata, path='images')
    m1 = ensure_manifest(d, threads=4)
    # nothing changed: same manifest id
    m2 = ensure_manifest(d, threads=4, rescan=True)
    assert m2.manifest_id == m1.manifest_id
    # add, remove, touch, edit caption
    import make_testdata
    make_testdata.save_image(str(testdata / 'images' / 'new.jpg'), 100, 100)
    os.remove(testdata / 'images' / 'tiny_64x64.jpg')
    p = testdata / 'images' / 'sq_512.jpg'
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    (testdata / 'images' / 'wide_768x512.txt').write_text('edited caption')
    logs = []
    m3 = ensure_manifest(d, threads=4, rescan=True, log=logs.append)
    assert m3.manifest_id != m1.manifest_id
    assert any('1 added, 1 removed, 2 changed' in l for l in logs), logs
    rows = by_path(m3)
    assert rows['wide_768x512.png'].raw_captions == ['edited caption']
    assert rows['sq_512.jpg'].revision != by_path(m1)['sq_512.jpg'].revision
    assert rows['tall_512x768.webp'].revision == by_path(m1)['tall_512x768.webp'].revision


def test_targz_rejected(testdata):
    d = dcfg(testdata, path='targz')
    with pytest.raises(ListingError, match='compressed tar'):
        ensure_manifest(d, threads=2)


def test_masks(testdata):
    d = dcfg(testdata, path='images', mask_path='masks')
    m = ensure_manifest(d, threads=4)
    rows = by_path(m)
    assert rows['sq_512.jpg'].mask == '../masks/sq_512.png' or rows['sq_512.jpg'].mask.endswith('masks/sq_512.png')
    assert rows['sub/deeper/t_300x700.png'].mask.endswith('masks/sub/deeper/t_300x700.png')
    assert rows['tiny_64x64.jpg'].mask is None and rows['tiny_64x64.jpg'].mask_revision is None
    assert len(rows['sq_512.jpg'].mask_revision) == 16
    assert m.meta['skipped']['missing_mask'] == 12 - 3


def test_controls(testdata):
    d = dcfg(testdata, path='edit/target', control_path=['edit/ctrl1', 'edit/ctrl2'])
    m = ensure_manifest(d, threads=4)
    rows = by_path(m)
    assert len(rows) == 2
    r = rows['e1.jpg']
    assert [os.path.basename(x) for x in r.refs] == ['e1.png', 'e1.jpg']
    assert len(r.ref_revisions) == 2 and r.ref_revisions[0] != r.ref_revisions[1]
    reader = SourceReader(d.path, LocalStorage())
    assert len(reader.read_path(r.refs[0])) > 0


def test_missing_control_is_error(testdata):
    d = dcfg(testdata, path='edit/target', control_path='edit/ctrl_missing')
    with pytest.raises(ListingError, match="e2.jpg"):
        ensure_manifest(d, threads=4)


def test_duplicate_stem_in_control_is_error(testdata):
    import make_testdata
    make_testdata.save_image(str(testdata / 'edit' / 'ctrl1' / 'e1.jpg'), 10, 10)
    d = dcfg(testdata, path='edit/target', control_path='edit/ctrl1')
    with pytest.raises(ListingError, match='same stem'):
        ensure_manifest(d, threads=4)


@pytest.mark.parametrize('fname', ['metadata.jsonl', 'metadata.parquet'])
def test_metadata(testdata, fname):
    d = dcfg(testdata, path='meta', metadata_file=fname)
    with pytest.warns(UserWarning, match='1 files listed in the metadata file are missing'):
        m = ensure_manifest(d, threads=4)
    rows = by_path(m)
    assert sorted(rows) == ['files/m0.jpg', 'files/m1.jpg', 'files/m2.jpg', 'files/t.tar/m3.jpg']
    assert rows['files/m0.jpg'].raw_captions == ['first caption', 'second caption']
    assert rows['files/m0.jpg'].weight == 2.0 and rows['files/m2.jpg'].weight == 1.0
    assert rows['files/m0.jpg'].refs == ['refs/r0.png']
    assert rows['files/m1.jpg'].refs == ['refs/r0.png', 'refs/r1.png']
    assert rows['files/m2.jpg'].raw_captions == ['sidecar caption m2']      # fallback to sidecar
    assert rows['files/m0.jpg'].hint_width == 512 and rows['files/m1.jpg'].hint_width is None
    assert rows['files/m0.jpg'].extra == {'score': 0.5, 'source': 'web'}
    assert rows['files/t.tar/m3.jpg'].container_offset >= 0
    assert m.meta['skipped']['missing_file'] == 1


def test_metadata_refs_with_control_path_is_error(testdata):
    d = dcfg(testdata, path='meta', metadata_file='metadata.jsonl', control_path='edit/ctrl1')
    with pytest.raises(ListingError, match='control_path'):
        ensure_manifest(d, threads=4)


def test_video_listing(testdata):
    d = dcfg(testdata, path='videos')
    rows = by_path(ensure_manifest(d, threads=4))
    assert rows['v24_40.mp4'].media_type == MEDIA_VIDEO
    assert rows['v_mkv.mkv'].media_type == MEDIA_VIDEO
    assert rows['still.jpg'].media_type == MEDIA_IMAGE
    assert rows['vt.tar/tv.mp4'].raw_captions == ['video in a tar']


def test_cache_root_and_listing_dir(testdata, tmp_path):
    cfg = parse_dataset_config({'resolutions': [256], 'cache_root': str(tmp_path / 'cr'),
                                'directory': [{'path': 'images'}]}, base_dir=str(testdata))
    d = cfg.directories[0]
    m = ensure_manifest(d, threads=4)
    assert listing_dir(d).startswith(str(tmp_path / 'cr'))
    assert not os.path.exists(testdata / 'images' / 'cache')
    import json
    assert json.load(open(os.path.join(d.cache_dir, 'source.json')))['path'] == d.path


def _dot_tar(path, members):
    """A tar like `tar -cf x.tar .` writes: a `./` directory entry, then names starting with `./`."""
    import tarfile
    from make_testdata import _tar_add
    with tarfile.open(path, 'w') as tf:
        ti = tarfile.TarInfo('.')
        ti.type = tarfile.DIRTYPE
        tf.addfile(ti)
        for name, data in members:
            _tar_add(tf, name, data)


def test_tar_member_names_are_normalized(tmp_path):
    from make_testdata import image_bytes
    d_path = tmp_path / 'ds'
    d_path.mkdir()
    _dot_tar(d_path / 'x.tar', [
        ('./a.jpg', image_bytes(64, 48, label='first a')),
        ('./a.txt', b'caption a'),
        ('./sub//b.png', image_bytes(32, 32, 'PNG')),
        ('../evil.jpg', image_bytes(16, 16)),
        ('./.hidden.jpg', image_bytes(16, 16)),
        ('a.jpg', image_bytes(80, 60, label='second a')),   # same name as ./a.jpg: the last entry wins
    ])
    d = dcfg(tmp_path, path='ds')
    rows = by_path(ensure_manifest(d, threads=2))
    assert sorted(rows) == ['x.tar/a.jpg', 'x.tar/sub/b.png']
    assert rows['x.tar/a.jpg'].raw_captions == ['caption a']
    reader = SourceReader(d.path, LocalStorage())
    from PIL import Image
    import io
    assert Image.open(io.BytesIO(reader.read_item(rows['x.tar/a.jpg']))).size == (80, 60)
    # Paths with ./ (as in manifests listed before names were normalized) still resolve.
    assert reader.read_path('x.tar/./a.txt') == b'caption a'
    assert reader.read_path('x.tar/a.txt') == b'caption a'


@pytest.mark.parametrize('file_a', ['x.tar/a.jpg', 'x.tar/./a.jpg'])
def test_metadata_finds_members_of_dot_tars(tmp_path, file_a):
    import json
    from make_testdata import image_bytes
    d_path = tmp_path / 'ds'
    d_path.mkdir()
    _dot_tar(d_path / 'x.tar', [('./a.jpg', image_bytes(64, 48)), ('./b.jpg', image_bytes(64, 48)),
                                ('./b.txt', b'sidecar b')])
    (d_path / 'metadata.jsonl').write_text('\n'.join(json.dumps(r) for r in [
        {'file': file_a, 'caption': 'meta a'},
        {'file': 'x.tar/b.jpg'},
    ]))
    d = dcfg(tmp_path, path='ds', metadata_file='metadata.jsonl')
    rows = by_path(ensure_manifest(d, threads=2))   # no "missing" warning: both are found
    assert sorted(rows) == ['x.tar/a.jpg', 'x.tar/b.jpg']
    assert rows['x.tar/a.jpg'].raw_captions == ['meta a']
    assert rows['x.tar/b.jpg'].raw_captions == ['sidecar b']
    assert all(r.container_offset >= 0 for r in rows.values())



def test_tar_sidecar_captions_read_by_offset(testdata, monkeypatch):
    # Captions inside a tar are read at the offsets found when listing, without walking the tar's headers again.
    def no_walk(self, container):
        raise AssertionError(f'walked {container} again')
    monkeypatch.setattr(SourceReader, '_member_map', no_walk)
    rows = by_path(ensure_manifest(dcfg(testdata, path='images'), threads=4))
    assert rows['shards/0001.tar/x/a.jpg'].raw_captions == ['tar image a']


def test_scan_threads_for(monkeypatch):
    from dataset_v2 import scan
    monkeypatch.setattr(scan, 'is_rotational', lambda p: True)
    assert scan.scan_threads_for('/x', None) == 1
    assert scan.scan_threads_for('/x', 8) == 8      # an explicit setting wins
    for v in (False, None):
        monkeypatch.setattr(scan, 'is_rotational', lambda p, v=v: v)
        assert scan.scan_threads_for('/x', None) == scan.DEFAULT_SCAN_THREADS


def test_listing_on_rotational_disk(testdata, monkeypatch):
    from dataset_v2 import scan
    monkeypatch.setattr(scan, 'is_rotational', lambda p: True)
    m = ensure_manifest(dcfg(testdata, path='images'))
    assert m.meta['num_items'] == 12
