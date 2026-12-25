import json
import math
import os
import shutil
import time

import numpy as np
import pytest
import torch

import make_testdata
from dataset_v2.caching import CacheOptions, CachingError, run_caching
from dataset_v2.config import BatchConfig
from dataset_v2.media import SourceMedia, preprocess_item
from dataset_v2.legacy import LegacyCacheError
from dataset_v2.plan import DatasetNotCachedError, load_plan, latent_store_dir, model_dir, te_store_dir
from dataset_v2.scan import SourceReader, load_manifest
from dataset_v2.spec import RefSizing
from dataset_v2.storage import LocalStorage
from dataset_v2.store import KeyIndex, StoreLock, StoreLockedError
from dataset_v2.training_dataset import TrainingDataset
from fake_specs import CallLog, SpecFactory, failing_spec, fake_latents, fake_te_embedding, make_spec
from helpers import cache, ds_config, make_synthetic

AR = {'resolutions': [64, 96], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}


def tds(ds, spec, tmp_path, bs=1, **kw):
    return TrainingDataset(ds, spec, BatchConfig(bs, None, 1, 1), iteration_order_dir=str(tmp_path / 'orders'), **kw)


def all_examples(t):
    return [t.load_example(g) for g in range(t.n_examples)]


@pytest.mark.parametrize('nprocs', [1, 2])
def test_end_to_end(testdata, tmp_path, nprocs):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    ds = ds_config(testdata, AR, [{'path': 'images', 'mask_path': 'masks'}])
    with pytest.raises(DatasetNotCachedError):
        load_plan(ds.directories[0], spec)
    cache(ds, spec, nprocs=nprocs, workers=0 if nprocs == 2 else 2)
    c = log.counts()
    # 12 items: broken (decode error) and wide (mask mismatch) skip; tiny + c.webp have no caption → not encoded
    assert log.items('latent') == (12 - 4) * 2
    plan = load_plan(ds.directories[0], spec)
    counts = plan.meta['counts']
    assert counts['items'] == 8 and counts['media_entries'] == 16 and counts['examples'] == 16
    assert counts['no_caption'] == 2
    assert counts['skipped_by_reason'] == {'decode_error': 2, 'mask_size_mismatch': 2}
    skipped = open(os.path.join(latent_store_dir(ds.directories[0], spec), 'skipped.jsonl')).read()
    assert 'broken.jpg' in skipped

    # Second run computes nothing.
    log.reset()
    cache(ds, spec, nprocs=nprocs)
    assert log.counts() == {}

    # Contents: latents equal the fake VAE applied to preprocess_item; TE embedding matches the caption.
    t = tds(ds, spec, tmp_path)
    reader = SourceReader(ds.directories[0].path, LocalStorage())
    man = load_manifest(ds.directories[0])
    x = t.dirs[0]
    for g in range(t.n_examples):
        ex = t.load_example(g)
        m = int(x.e_media[g])
        row = man.row(int(x.i_item_idx[int(x.m_item_row[m])]))
        mt = preprocess_item(row, (int(x.m_w[m]), int(x.m_h[m]), 1), spec, reader)
        assert torch.equal(ex['latents'], fake_latents(mt.pixels).to(torch.bfloat16))
        assert torch.equal(ex['te_emb'], fake_te_embedding(ex['caption']))
        assert ex['te_obj'] == ('caption', ex['caption'])
        assert ex['caption'] == row.raw_captions[0]
        if row.mask:
            assert torch.equal(ex['mask'], mt.mask)
        else:
            assert 'mask' not in ex
    assert torch.equal(t.get_uncond_record(0, False)['te_emb'], fake_te_embedding(''))


@pytest.mark.parametrize('te', ['padded', 'padded_left'])
def test_text_embeddings_cached_without_padding(testdata, tmp_path, te):
    # Captions of different lengths are encoded in one batch, padded to the longest; the cache keeps each caption's
    # own tokens (TextEncoderSpec.padding_masks).
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path, tes=(te,))
    ds = ds_config(testdata, AR, [{'path': 'images', 'mask_path': 'masks'}])
    cache(ds, spec)
    t = tds(ds, spec, tmp_path)
    examples = all_examples(t) + [t.get_uncond_record(0, False)]
    lengths = set()
    for ex in examples:
        emb = fake_te_embedding(ex.get('caption', ''))
        assert torch.equal(ex['padte_emb'], emb)
        assert torch.equal(ex['padte_mask'], torch.ones(len(emb), dtype=torch.int64))
        lengths.add(len(emb))
    assert len(lengths) > 1, 'the captions must differ in length for the batch to be padded'


def test_two_ranks_same_plan(testdata, tmp_path):
    import shutil
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    cache(ds, spec, nprocs=1)
    p1 = load_plan(ds.directories[0], spec)
    t1 = p1.media.select(['item_row', 'res_idx', 'w', 'h', 'frames', 'example_start', 'example_count'])
    c1 = p1.captions.column('text').to_pylist()
    shutil.rmtree(os.path.join(ds.directories[0].cache_dir, spec.model_name))
    cache(ds, spec, nprocs=2)
    p2 = load_plan(ds.directories[0], spec)
    assert p2.media.select(t1.column_names).equals(t1)
    assert p2.captions.column('text').to_pylist() == c1
    assert p2.items.select(['item_idx', 'media_start', 'media_count']).equals(
        p1.items.select(['item_idx', 'media_start', 'media_count']))


def test_failing_rank_stops_every_rank(testdata, tmp_path):
    # Rank 1 fails at its first batch while rank 0 would take minutes: caching must stop at once with rank 1's error,
    # not let rank 0 work on alone. Running again then finishes.
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    start = time.monotonic()
    with pytest.raises(CachingError, match='rank 1: RuntimeError: fake CUDA out of memory'):
        cache(ds, failing_spec(str(tmp_path / 'calls'), fail_rank=1, slow_s=600), nprocs=2)
    assert time.monotonic() - start < 120
    cache(ds, make_spec(str(tmp_path / 'calls')), nprocs=2)
    load_plan(ds.directories[0], make_spec(str(tmp_path / 'calls')))


def test_failed_run_keeps_committed_work(testdata, tmp_path):
    # Committing after every batch: what both ranks committed before rank 1 failed isn't encoded again.
    log = CallLog(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    with pytest.raises(CachingError, match='fake CUDA out of memory'):
        cache(ds, failing_spec(log.path, fail_rank=1, slow_s=0, fail_after=2), nprocs=2, commit_interval_s=0)
    before = log.items('latent')
    assert before >= 2 * 3     # rank 1's two batches of 3, at least
    log.reset()
    cache(ds, make_spec(log.path), nprocs=2)
    fresh = CallLog(str(tmp_path / 'fresh'))
    shutil.rmtree(os.path.join(ds.directories[0].cache_dir, 'fake'))
    cache(ds, make_spec(fresh.path), nprocs=2)
    assert log.items('latent') <= fresh.items('latent') - 2 * 3


def test_rank0_step_failure_reports_rank_0(testdata, tmp_path):
    # A setup step that fails on rank 0 (here: the store lock, held as by another caching run) is reported with
    # rank 0's own error, not the other rank's "rank 0 failed".
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    md = model_dir(ds.directories[0], spec)
    with StoreLock(os.path.join(md, '.lock'), md):
        with pytest.raises(CachingError, match='rank 0: StoreLockedError: another cache_dataset.py is running'):
            cache(ds, spec, nprocs=2)


def test_legacy_cache_fails_before_spawning(testdata, tmp_path):
    # This model's legacy cache: the calling process fails before starting a process per GPU. With a spec factory,
    # one short-lived process builds the spec to get the model's name; the caller never does.
    log = str(tmp_path / 'calls')
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    _make_legacy_cache(testdata / 'images' / 'cache', 'fake')
    with pytest.raises(LegacyCacheError, match='regenerate_cache'):
        cache(ds, SpecFactory(log), nprocs=2)
    pids = open(log + '.pids').read().split()
    assert len(pids) == 1 and str(os.getpid()) not in pids


def test_other_models_legacy_cache_doesnt_block(testdata, tmp_path):
    log = str(tmp_path / 'calls')
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    _make_legacy_cache(testdata / 'images' / 'cache', 'other_model')
    cache(ds, SpecFactory(log), nprocs=2)
    load_plan(ds.directories[0], make_spec(log))


def test_spec_factory_called_in_each_rank(testdata, tmp_path):
    # With a spec factory, each caching process builds the spec itself (after selecting its GPU), never the caller.
    log = str(tmp_path / 'calls')
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    cache(ds, SpecFactory(log), nprocs=2)
    pids = open(log + '.pids').read().split()
    assert len(set(pids)) == 2 and str(os.getpid()) not in pids
    load_plan(ds.directories[0], make_spec(log))


def test_incremental(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    cache(ds, spec)
    n_te = log.items('te')
    plan_fp = load_plan(ds.directories[0], spec).plan_fp

    # Adding one image: only its entries are computed (needs --rescan).
    make_testdata.save_image(str(testdata / 'images' / 'added.jpg'), 128, 128)
    (testdata / 'images' / 'added.txt').write_text('a newly added image')
    log.reset()
    cache(ds, spec)
    assert log.counts() == {}          # listing is trusted without --rescan
    assert load_plan(ds.directories[0], spec).plan_fp == plan_fp
    cache(ds, spec, rescan=True)
    assert log.items('latent') == 2 and log.items('te') == 1
    p = load_plan(ds.directories[0], spec)
    assert p.plan_fp != plan_fp and p.meta['counts']['items'] == 10

    # Changing caption_prefix recomputes only text embeddings.
    log.reset()
    ds2 = ds_config(testdata, {**AR, 'caption_prefix': 'pfx '}, [{'path': 'images'}])
    with pytest.raises(DatasetNotCachedError):
        load_plan(ds2.directories[0], spec)
    cache(ds2, spec)
    assert log.items('latent') == 0 and log.items('te') == 10   # every caption changes; the generic '' record does not
    t = tds(ds2, spec, tmp_path)
    assert all(ex['caption'].startswith('pfx ') for ex in all_examples(t))

    # Adding a resolution computes only the new latents.
    log.reset()
    ds3 = ds_config(testdata, {**AR, 'resolutions': [64, 96, 128]}, [{'path': 'images'}])
    cache(ds3, spec)
    assert log.items('latent') == 10 and log.items('te') == 0
    # The old config is still valid (stores only grow).
    load_plan(ds.directories[0], spec)


def test_stale_after_rescan(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    cache(ds, spec)
    tds(ds, spec, tmp_path)
    (testdata / 'images' / 'sq_512.txt').write_text('changed')
    cache(ds, spec, rescan=True, regenerate_cache=False)
    # A stale plan for an old manifest is not used: the current one is loaded and shows the change.
    t = tds(ds, spec, tmp_path)
    assert 'changed' in [ex['caption'] for ex in all_examples(t)]
    # Simulate a rescan done by someone else without re-planning: delete the current plan.
    import shutil
    shutil.rmtree(load_plan(ds.directories[0], spec).dir)
    with pytest.raises(DatasetNotCachedError):
        tds(ds, spec, tmp_path)


def test_regenerate(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    cache(ds, spec)
    n = log.items('latent')
    log.reset()
    cache(ds, spec, regenerate_cache=True)
    assert log.items('latent') == n


def test_lock_contention(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    md = os.path.join(ds.directories[0].cache_dir, spec.model_name)
    with StoreLock(os.path.join(md, '.lock')):
        with pytest.raises(StoreLockedError, match='another cache_dataset.py is running'):
            cache(ds, spec)


def test_regenerate_respects_lock(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    cache(ds, spec)
    d = ds.directories[0]
    md = os.path.join(d.cache_dir, spec.model_name)
    before = sorted(os.listdir(md)), sorted(os.listdir(d.cache_dir))
    with StoreLock(os.path.join(md, '.lock')):
        with pytest.raises(StoreLockedError):
            cache(ds, spec, regenerate_cache=True)
    assert (sorted(os.listdir(md)), sorted(os.listdir(d.cache_dir))) == before
    load_plan(d, spec)


def test_edit_dataset_ref_and_res_te(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path, tes=('basic', 'ref', 'res', 'ref_match', 'uncached'))
    ds = ds_config(testdata, {**AR, 'caption_dropout': 0.5},
                   [{'path': 'edit/target', 'control_path': ['edit/ctrl1', 'edit/ctrl2']}])
    cache(ds, spec)
    plan = load_plan(ds.directories[0], spec)
    assert plan.meta['counts']['examples'] == 4
    assert set(plan.te_records) == {0, 1, 2, 3}     # uncached TE 4 has no records
    assert set(plan.meta['uncond']) == {'te0', 'te1'}  # resolution-dependent TEs have no generic empty record
    t = tds(ds, spec, tmp_path)
    x = t.dirs[0]
    for g in range(t.n_examples):
        ex = t.load_example(g)
        assert len(ex['ref_latents']) == 2
        # own_ar(64*64) refs for refte: areas match 64*64 rounded
        assert ex['refte_refsig'][0] == 2
        # res TE got the target size of this media entry
        m = int(x.e_media[g])
        assert ex['reste_size'].tolist() == [int(x.m_w[m]), int(x.m_h[m]), 1]
        # match-target ref TE: refs sized like the target
        assert ex['refmte_refsig'][3].item() == x.m_w[m] * x.m_h[m]
        # uncond-with-refs records exist and differ per item
        e = g
        for i in (1, 2, 3):
            assert int(x.e_te_u[i][e]) != int(x.e_te[i][e])
    # uncond records with refs: '' caption + the item's refs
    s_dropped = None
    for s in range(200):
        if t.dropout_draw(s, 0, 0.5):
            s_dropped = s
            break
    ex = t.load_example(0, s_dropped, 0)
    assert ex['caption'] == '' and torch.equal(ex['refte_emb'], fake_te_embedding(''))
    assert ex['refte_refsig'][0] == 2
    assert torch.equal(ex['reste_size'], t.load_example(0)['reste_size'])
    # second run computes nothing
    log.reset()
    cache(ds, spec)
    assert log.counts() == {}


def test_ref_sizing_setting(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path, ref_sizing_configurable=True)

    def config(**settings):     # top-level settings, for a directory with references and one without
        return ds_config(testdata, {**AR, **settings}, [
            {'path': 'edit/target', 'control_path': ['edit/ctrl1', 'edit/ctrl2']}, {'path': 'images'}])

    def refs(ds):
        """{(item, target size): (latents, reference latents)}"""
        t = tds(ds, spec, tmp_path)
        out = {}
        for g in range(t.n_examples):
            x, e = t.locate(g)
            m = int(x.e_media[e])
            if x.d.control_paths:
                ex = t.load_example(g)
                row = x.manifest.row(int(x.i_item_idx[int(x.m_item_row[m])]))
                out[row.path, (int(x.m_w[m]), int(x.m_h[m]))] = (row, ex['latents'], ex['ref_latents'])
        return out, SourceReader(ds.directories[0].path, LocalStorage())

    cache(config(), spec)
    n = log.items('latent')
    default, _ = refs(config())
    assert len(default) == 4
    for settings, sizing in [({'ref_sizing': 'own_ar'}, RefSizing('own_ar')),
                             ({'ref_sizing': 'own_ar', 'ref_resolution': 48}, RefSizing('own_ar', 48 * 48))]:
        # Only the items with references are encoded again.
        log.reset()
        cache(config(**settings), spec)
        assert log.items('latent') == len(default) < n
        out, reader = refs(config(**settings))
        assert out.keys() == default.keys()
        for (path, size), (row, latents, ref_latents) in out.items():
            assert torch.equal(latents, default[path, size][1])
            expected = SourceMedia(row, reader).refs(sizing, size, 16, 16)
            assert len(ref_latents) == len(expected) == 2
            for a, b in zip(ref_latents, expected):
                assert torch.equal(a, fake_latents(b))
        # ctrl1/e2 is portrait and ctrl2/e2 square, whatever the target.
        shapes = {tuple(r.shape) for (path, _), (_, _, rs) in out.items() if path == 'e2.jpg' for r in rs}
        assert len(shapes) > 1
    # Every setting's latents stay cached.
    log.reset()
    cache(config(), spec)
    cache(config(ref_sizing='own_ar'), spec)
    assert log.counts() == {}


def test_metadata_dataset(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'meta', 'metadata_file': 'metadata.jsonl'}])
    with pytest.warns(UserWarning):
        cache(ds, spec)
    t = tds(ds, spec, tmp_path)
    exs = all_examples(t)
    caps = sorted(e['caption'] for e in exs)
    assert caps == sorted(['first caption', 'second caption', 'single caption', 'sidecar caption m2', 'in a tar'] * 2)
    assert {e['extra']['source'] for e in exs} == {'web', 'cam', 'tar'}


def test_pixel_space(testdata, tmp_path):
    vlog = CallLog(str(tmp_path / 'vae_calls'))
    plog = CallLog(str(tmp_path / 'px_calls'))
    vspec = make_spec(vlog.path, model_name='vae_model')
    pspec = make_spec(plog.path, kind='pixel', model_name='px_model')
    from PIL import Image
    (testdata / 'edit' / 'masks').mkdir()
    m = np.zeros((384, 640, 3), np.uint8)
    m[:, :300, 0] = 255
    Image.fromarray(m).save(testdata / 'edit' / 'masks' / 'e2.png')   # e1 has no mask
    ds = ds_config(testdata, AR, [{'path': 'edit/target', 'control_path': 'edit/ctrl1', 'mask_path': 'edit/masks'}])
    cache(ds, vspec)
    cache(ds, pspec)
    assert plog.items('latent') == 0 and plog.items('te') > 0
    pp = load_plan(ds.directories[0], pspec)
    assert (pp.media.column('length').to_numpy() == 0).all()
    tv, tp = tds(ds, vspec, tmp_path), tds(ds, pspec, tmp_path)
    assert tp.n_examples == tv.n_examples
    for g in range(tp.n_examples):
        ev, ep = tv.load_example(g), tp.load_example(g)
        assert ep['pixels'].dtype == torch.uint8
        # Same pixels the VAE model encoded.
        assert torch.equal(fake_latents(ep['pixels']).to(torch.bfloat16), ev['latents'])
        assert len(ep['ref_pixels']) == 1
        assert torch.equal(fake_latents(ep['ref_pixels'][0]), ev['ref_latents'][0])
        assert ('mask' in ep) == ('mask' in ev)
        if 'mask' in ep:
            assert torch.equal(ep['mask'], ev['mask'])
    [b] = tp[0]
    assert b['pixels'].dtype == torch.uint8 and b['pixels'].dim() == 5


def test_pixel_space_uses_hints(testdata, tmp_path):
    lines = [json.loads(l) for l in open(testdata / 'meta' / 'metadata.jsonl')]
    for l in lines:
        l['width'], l['height'] = 1000, 500      # deliberately wrong: a wide bucket proves the hints were used
    with open(testdata / 'meta' / 'hints.jsonl', 'w') as f:
        for l in lines:
            f.write(json.dumps(l) + '\n')
    spec = make_spec(str(tmp_path / 'calls'), kind='pixel')
    ds = ds_config(testdata, AR, [{'path': 'meta', 'metadata_file': 'hints.jsonl'}])
    with pytest.warns(UserWarning):
        cache(ds, spec)
    p = load_plan(ds.directories[0], spec)
    w, h = p.media.column('w').to_numpy(), p.media.column('h').to_numpy()
    assert (w > h).all()


def test_eval_and_train_share_work(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    train = ds_config(testdata, {**AR, 'caption_dropout': 0.2}, [{'path': 'images'}])
    ev = ds_config(testdata, AR, [{'path': 'images'}])
    cache([train, ev], spec)
    n = log.items('latent')
    assert n == 9 * 2       # encoded once
    load_plan(train.directories[0], spec)
    load_plan(ev.directories[0], spec)
    t = tds(ev, spec, tmp_path, is_eval=True)
    assert t.dirs[0].d.caption_dropout == 0


def test_free_mode_and_sized_mode(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, {'resolutions': [64]}, [{'path': 'images'}])
    cache(ds, spec)
    p = load_plan(ds.directories[0], spec)
    assert set(p.media.column('bucket_kind').to_pylist()) == {1}
    t = tds(ds, spec, tmp_path, bs=2)
    [b] = t[0]
    assert isinstance(b['latents'], (list, torch.Tensor))
    assert b['bucket'][0] == 'free'
    ds = ds_config(testdata, {'size_buckets': [[64, 64, 1], [96, 48, 1]]}, [{'path': 'images'}])
    cache(ds, spec)
    p = load_plan(ds.directories[0], spec)
    assert set(zip(p.media.column('w').to_pylist(), p.media.column('h').to_pylist())) <= {(64, 64), (96, 48)}


@pytest.mark.parametrize('kind', ['vae', 'pixel'])
@pytest.mark.parametrize('mode', ['free', 'ar', 'sized'])
def test_skip_ar_above(tmp_path, mode, kind):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path, kind=kind)
    # Ratios 1, 3 and 6.25. In the AR and sized modes, 3 and 6.25 both end up in a 2:1 or 1:2 bucket.
    make_synthetic(str(tmp_path), 'A', 6, sizes=((64, 64), (64, 192), (400, 64)))
    buckets = {'free': {'resolutions': [64]}, 'ar': {'resolutions': [64], 'ar_buckets': [0.5, 1.0, 2.0]},
               'sized': {'size_buckets': [[64, 64, 1], [96, 48, 1], [48, 96, 1]]}}[mode]

    def plan(**top):
        ds = ds_config(tmp_path, {**buckets, **top}, [{'path': 'A'}])
        cache(ds, spec)
        return load_plan(ds.directories[0], spec).meta['counts']
    c = plan()     # default limit: 4
    assert c['items'] == 4 and c['skipped_by_reason'] == {'extreme_ar': 2} and c['skipped_entries'] == 2
    log.reset()
    # Changing the limit only rebuilds the plan: no latents are encoded again.
    for limit, skipped in ((4, 2), (3, 2), (2.9, 4), (math.inf, 0)):
        c = plan(skip_ar_above=limit)
        assert c['items'] == 6 - skipped, limit
        assert c['skipped_by_reason'] == ({'extreme_ar': skipped} if skipped else {}), limit
    assert not log.items('latent')


@pytest.mark.video
def test_video_caching(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path, video=True, audio=True)
    ds = ds_config(testdata, {'resolutions': [64], 'frame_buckets': [9, 17, 33]}, [{'path': 'videos'}])
    cache(ds, spec, workers=2)
    p = load_plan(ds.directories[0], spec)
    c = p.meta['counts']
    reasons = c['skipped_by_reason']
    assert reasons.get('decode_error', 0) >= 1           # truncated mp4
    t = tds(ds, spec, tmp_path)
    frames = {}
    for g in range(t.n_examples):
        ex = t.load_example(g)
        frames[ex['caption']] = (ex['latents'].shape, ex['is_video'], ex.get('audio_latents'))
    assert frames['video 24fps 40 frames with audio'][0][1] == (33 - 1) // 4 + 1
    assert frames['video 24fps 40 frames with audio'][2] is not None
    assert frames['short video'][0][1] == (9 - 1) // 4 + 1
    assert frames['an image among videos'][0][1] == 1 and frames['an image among videos'][1] is False
    assert frames['mkv video'][0][1] == (33 - 1) // 4 + 1
    assert frames['video in a tar'][1] is True
    # uncond records for both image and video
    assert set(p.meta['uncond']['te0']) == {'image', 'video'}
    # a model without video support skips videos
    spec2 = make_spec(str(tmp_path / 'calls2'), model_name='imgonly')
    cache(ds, spec2)
    p2 = load_plan(ds.directories[0], spec2)
    assert p2.meta['counts']['skipped_by_reason'].get('video_unsupported', 0) >= 5


def _make_legacy_cache(cache, model_name):
    """Write a legacy cache for one model (layout of utils/dataset.py and utils/cache.py). Returns the files."""
    rels = [f'{model_name}/metadata/metadata.arrow', f'{model_name}/cache_64x64x1/latents/metadata.db',
            f'{model_name}/cache_64x64x1/latents/shard_0.bin', f'{model_name}/ar_frames_1.000_1/latents/shard_0.bin',
            f'{model_name}/uncond_text_embeddings_0/shard_0.bin']
    for rel in rels:
        p = cache / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'legacy')
    return [cache / r for r in rels]


def _tree(root):
    return sorted(str(p) for p in root.rglob('*'))


@pytest.mark.parametrize('use_cache_root', [False, True])
def test_legacy_cache_same_model_requires_regenerate(testdata, tmp_path, use_cache_root):
    from dataset_v2.legacy import LegacyCacheError, find_legacy_cache
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    top = {**AR, 'cache_root': str(tmp_path / 'cache_root')} if use_cache_root else AR
    ds = ds_config(testdata, top, [{'path': 'images'}])
    d = ds.directories[0]
    legacy_root = testdata / 'images' / 'cache'
    _make_legacy_cache(legacy_root, spec.model_name)
    other = _make_legacy_cache(legacy_root, 'other_model')
    before = _tree(legacy_root)

    with pytest.raises(LegacyCacheError, match='--regenerate_cache') as e:
        cache(ds, spec)
    assert str(legacy_root / spec.model_name) in str(e.value)
    assert 'other_model' not in str(e.value)
    assert log.counts() == {}
    # Nothing was created or deleted.
    assert _tree(legacy_root) == before
    assert not os.path.exists(os.path.join(d.cache_dir, 'listing'))

    cache(ds, spec, regenerate_cache=True)
    assert find_legacy_cache(d.path, spec.model_name) == []
    load_plan(d, spec)
    # The other model's legacy cache is untouched.
    assert all(p.read_bytes() == b'legacy' for p in other)
    assert find_legacy_cache(d.path, 'other_model')
    expected = ['other_model'] if use_cache_root else ['listing', 'other_model', spec.model_name, 'source.json']
    assert sorted(p.name for p in legacy_root.iterdir()) == sorted(expected)
    if not use_cache_root:
        tes = [f'te_{i}_{te.name}' for i, te in spec.cached_text_encoders()]
        assert sorted(os.listdir(legacy_root / spec.model_name)) == sorted(['.lock', 'latents', 'plans'] + tes)

    # The next run (no flags) is a no-op.
    log.reset()
    cache(ds, spec)
    assert log.counts() == {}


def test_legacy_cache_other_model_coexists(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    legacy_root = testdata / 'images' / 'cache'
    other = _make_legacy_cache(legacy_root, 'other_model')
    (legacy_root / 'latents_0123abcd.arrow').write_bytes(b'legacy')     # pre-2024-11 layout: no model, ignored
    cache(ds, spec)
    load_plan(ds.directories[0], spec)
    cache(ds, spec, regenerate_cache=True)
    load_plan(ds.directories[0], spec)
    assert all(p.read_bytes() == b'legacy' for p in other)
    assert (legacy_root / 'latents_0123abcd.arrow').exists()


def test_legacy_cache_two_ranks(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds = ds_config(testdata, AR, [{'path': 'images'}])
    _make_legacy_cache(testdata / 'images' / 'cache', spec.model_name)
    with pytest.raises(Exception, match='regenerate_cache'):
        cache(ds, spec, nprocs=2)
    cache(ds, spec, nprocs=2, regenerate_cache=True)
    load_plan(ds.directories[0], spec)


@pytest.mark.parametrize('te', ['basic', 'ref'])
def test_queued_items_hold_no_file_descriptors(tmp_path, te):
    """Items from the workers wait in the main process for a full batch (by shape: with many shapes, thousands can
    wait at once). A tensor in the shared memory it arrived in holds a file descriptor, so they must be copied out."""
    import resource
    limit, n = 1024, 1100       # the usual default limit, and more items than that
    make_synthetic(str(tmp_path), 'd', n, sizes=[(64, 64)])
    d = {'path': 'd', 'resolutions': [64]}
    if te == 'ref':
        make_synthetic(str(tmp_path), 'refs', n, sizes=[(64, 64)])
        d['control_path'] = 'refs'
    log = CallLog(str(tmp_path / 'calls'))
    # Batches larger than the dataset: every item is queued at once, for the VAE and for the text encoder.
    opts = CacheOptions(caching_num_workers=4, progress=False, caching_batch_size=2 * n,
                        text_encoder_caching_batch_size=2 * n)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    try:
        run_caching([ds_config(tmp_path, {}, [d])], make_spec(log.path, tes=(te,)), opts, num_procs=1,
                    device_type='cpu')
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert log.counts()['latent'] == [1, n]
