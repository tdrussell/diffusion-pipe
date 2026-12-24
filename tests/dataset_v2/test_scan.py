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


def _caption_columns_ds(tmp_path, rows, fmt='jsonl'):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from make_testdata import image_bytes
    d_path = tmp_path / 'ds'
    d_path.mkdir(exist_ok=True)
    for name in ('a', 'b', 'c'):
        (d_path / f'{name}.jpg').write_bytes(image_bytes(64, 48))
    (d_path / 'c.txt').write_text('sidecar c')
    if fmt == 'jsonl':
        (d_path / 'metadata.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    else:
        pq.write_table(pa.Table.from_pylist(rows), d_path / 'metadata.parquet')
    return f'metadata.{fmt}'


WIDE_ROWS = [
    {'file': 'a.jpg', 'caption_short': 'a short', 'caption_long': 'a long', 'score': 1},
    {'file': 'b.jpg', 'caption_short': None, 'caption_long': 'b long', 'score': 2},
    {'file': 'c.jpg', 'caption_short': None, 'caption_long': None, 'score': 3},
]


@pytest.mark.parametrize('fmt', ['jsonl', 'parquet'])
def test_caption_columns(tmp_path, fmt):
    mf = _caption_columns_ds(tmp_path, WIDE_ROWS, fmt)
    d = dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=['caption_long', 'caption_short'])
    rows = by_path(ensure_manifest(d, threads=2))
    assert rows['a.jpg'].raw_captions == ['a long', 'a short']        # in caption_columns order
    assert rows['b.jpg'].raw_captions == ['b long']                   # nulls left out
    assert rows['c.jpg'].raw_captions == ['sidecar c']                # none: falls back like a null caption
    assert rows['a.jpg'].extra == {'score': 1}                        # caption columns aren't extra
    # Only the listed columns are captions; the others stay extra columns.
    d1 = dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=['caption_short'])
    rows = by_path(ensure_manifest(d1, threads=2))
    assert rows['a.jpg'].raw_captions == ['a short'] and rows['b.jpg'].raw_captions == []
    assert rows['a.jpg'].extra == {'score': 1, 'caption_long': 'a long'}
    # A different caption_columns is a different listing and directory id; unset keeps the old ones.
    plain = dcfg(tmp_path, path='ds', metadata_file=mf)
    assert len({listing_dir(x) for x in (d, d1, plain)}) == 3
    assert len({x.d_hash() for x in (d, d1, plain)}) == 3
    assert plain.listing_settings() == (plain.path, [], None, plain.metadata_file)


def test_caption_columns_errors(tmp_path):
    from dataset_v2.config import ConfigError
    mf = _caption_columns_ds(tmp_path, WIDE_ROWS)
    for cc, match in [([], 'non-empty list'), ('caption_long', 'non-empty list'), (['x', 'x'], 'distinct'),
                      ([''], 'non-empty list')]:
        with pytest.raises(ConfigError, match=match):
            dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=cc)
    with pytest.raises(ConfigError, match='needs a metadata_file'):
        dcfg(tmp_path, path='ds', caption_columns=['caption_long'])
    for cc, match in [(['caption_lng'], r"\['caption_lng'\] not in the metadata file"),
                      (['weight'], 'reserved')]:
        with pytest.raises(ListingError, match=match):
            ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=cc), threads=2)
    # caption_columns replaces the caption column: one that isn't listed is an error, a listed one is a column.
    mf = _caption_columns_ds(tmp_path, [dict(r, caption=f'{r["file"]} plain') for r in WIDE_ROWS])
    with pytest.raises(ListingError, match='caption_columns replaces'):
        ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=['caption_long']), threads=2)
    d = dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=['caption', 'caption_long'])
    assert by_path(ensure_manifest(d, threads=2))['b.jpg'].raw_captions == ['b.jpg plain', 'b long']
    # Non-string values.
    mf = _caption_columns_ds(tmp_path, [{'file': 'a.jpg', 'caption_long': ['x']}])
    with pytest.raises(ListingError, match='must be strings'):
        ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf, caption_columns=['caption_long']), threads=2)


def test_no_caption_but_text_columns_is_error(tmp_path):
    mf = _caption_columns_ds(tmp_path, WIDE_ROWS)
    (tmp_path / 'ds' / 'c.txt').unlink()
    with pytest.raises(ListingError, match=r"no item has a caption, but .* \['caption_long', 'caption_short'\]"):
        ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), threads=2)
    # Column names don't matter: a gmc export of kinds short and long has columns named so.
    mf = _caption_columns_ds(tmp_path, [{'file': 'a.jpg', 'short': 's', 'long': 'l'}])
    with pytest.raises(ListingError, match=r"\['long', 'short'\]"):
        ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), threads=2)
    # A caption_fn builds the captions itself, so the columns may be its input.
    rows = by_path(ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf, caption_fn='json:dumps'), threads=2))
    assert rows['a.jpg'].raw_captions == [] and rows['a.jpg'].extra == {'short': 's', 'long': 'l'}
    # That listing is shared with the config without caption_fn, which still checks it.
    with pytest.raises(ListingError, match='no item has a caption'):
        ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), threads=2)
    # Some item with a caption (a sidecar here): the other columns are ordinary extra columns.
    (tmp_path / 'ds' / 'a.txt').write_text('sidecar a')
    rows = by_path(ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), rescan=True, threads=2))
    assert rows['a.jpg'].raw_captions == ['sidecar a'] and rows['a.jpg'].extra['short'] == 's'
    (tmp_path / 'ds' / 'a.txt').unlink()
    # No captions and no string columns: allowed (e.g. a file of weights only, training without captions).
    mf = _caption_columns_ds(tmp_path, [{'file': 'a.jpg', 'weight': 2.0, 'score': 1}])
    rows = by_path(ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), threads=2))
    assert rows['a.jpg'].raw_captions == []
    # With a caption column, other string columns are ordinary extra columns.
    mf = _caption_columns_ds(tmp_path, [dict(r, caption='plain') for r in WIDE_ROWS])
    rows = by_path(ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), threads=2))
    assert rows['a.jpg'].raw_captions == ['plain'] and rows['a.jpg'].extra['caption_short'] == 'a short'


def test_manifest_uses_large_string_for_captions_and_extra(tmp_path):
    """Caption and string extra columns use 64-bit large_string offsets so multi-million-row manifests
    don't hit Arrow's 2 GiB string array limit."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = tmp_path / 'ds'
    ds.mkdir()
    (ds / 'a.jpg').write_bytes(b'x')
    mf = str(tmp_path / 'meta.parquet')
    pq.write_table(pa.table({
        'file': pa.array(['a.jpg'], pa.large_string()),
        'caption': pa.array(['hello'], pa.large_string()),
        'long_caption': pa.array(['long text'], pa.large_string()),
        'score': pa.array([42], pa.int64()),
    }), mf)
    m = ensure_manifest(dcfg(tmp_path, path='ds', metadata_file=mf), threads=2)
    assert m.table.schema.field('raw_captions').type == pa.list_(pa.large_string())
    assert m.table.schema.field('extra_long_caption').type == pa.large_string()
    assert pa.types.is_integer(m.table.schema.field('extra_score').type)


def test_tar_walk_progress(tmp_path, monkeypatch):
    # The bar must end exactly at its total, the size of the tars, and the member lists must keep the order of the files.
    import tqdm
    from dataset_v2.scan import walk_containers
    files = []
    for k, n in enumerate((250, 0, 3)):
        _dot_tar(tmp_path / f'{k}.tar', [(f'./{k}_{i}.txt', b'x' * i) for i in range(n)])
        files.append((str(tmp_path / f'{k}.tar'), os.path.getsize(tmp_path / f'{k}.tar')))
    bars = []

    class Bar(tqdm.tqdm):
        def close(self):
            if self not in bars:
                bars.append(self)
            super().close()
    monkeypatch.setattr(tqdm, 'tqdm', Bar)
    out = list(walk_containers(SourceReader(str(tmp_path)), files, 2, True))
    assert [[m.name for m in ms] for ms in out] == [[f'{k}_{i}.txt' for i in range(n)] for k, n in enumerate((250, 0, 3))]
    [bar] = bars
    assert bar.n == bar.total == sum(size for _, size in files)
    assert '3/3 tars' in bar.postfix
