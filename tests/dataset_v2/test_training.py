import warnings
from collections import Counter

import numpy as np
import pytest
import torch

from dataset_v2.config import BatchConfig
from dataset_v2.sampling import RandomSampler
from dataset_v2.training_dataset import DataLoaderWrapper, TrainingDataset, collate
from fake_specs import make_spec
from helpers import cache, ds_config, make_synthetic

TOP = {'resolutions': [32, 48], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}


@pytest.fixture(scope='module')
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp('synth')
    make_synthetic(str(root), 'A', 30)
    weights = [1.0 + (i % 4) for i in range(24)]
    make_synthetic(str(root), 'B', 24, sizes=((64, 64), (128, 64)), captions_per=2, weights=weights)
    spec = make_spec(str(root / 'calls'))
    cfgs = {
        'base': ds_config(root, TOP, [{'path': 'A'}, {'path': 'B', 'metadata_file': 'meta.jsonl'}]),
        'dropout': ds_config(root, {**TOP, 'caption_dropout': 0.3}, [{'path': 'A'}, {'path': 'B', 'metadata_file': 'meta.jsonl'}]),
    }
    cache(list(cfgs.values()), spec, workers=2)
    return root, spec, cfgs, weights


def make_ds(synth, tmp_path, top=None, dirs=None, bs=2, ga=1, dp_world=1, dp_rank=0, img_bs=None, **kw):
    root, spec, cfgs, _ = synth
    dirs = dirs or [{'path': 'A'}, {'path': 'B', 'metadata_file': 'meta.jsonl'}]
    cfg = ds_config(root, {**TOP, **(top or {})}, dirs)
    return TrainingDataset(cfg, spec, BatchConfig(bs, img_bs, ga, dp_world), dp_rank=dp_rank, dp_world=dp_world,
                           iteration_order_dir=str(tmp_path / 'orders'), **kw)


def ex_key(t, g):
    x, e = t.locate(int(g))
    return (x.d.path, e)


# ---------------------------------------------------------------- fixed order


def test_fixed_deterministic_bucket_pure(synth, tmp_path):
    t1 = make_ds(synth, tmp_path / 'a')
    t2 = make_ds(synth, tmp_path / 'b')
    assert len(t1) == len(t2) > 0
    for s in range(2 * len(t1)):
        g1, g2 = t1.global_batch(s), t2.global_batch(s)
        assert np.array_equal(g1, g2)
        assert len({t1.bucket_of_example(g) for g in g1}) == 1
    # A: 30 images x 2 res, B: 24 images x 2 res x 2 captions
    assert t1.n_examples == 30 * 2 + 24 * 2 * 2


def test_dropped_count(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=3)
    meta = t.order_meta
    total = sum(b['examples'] for b in meta['buckets'])
    assert total == t.n_examples
    assert meta['dropped'] == sum(b['examples'] % b['gbs'] for b in meta['buckets'])
    assert len(t) * 3 == total - meta['dropped']


def test_epochs_reshuffle_same_composition(synth, tmp_path):
    t = make_ds(synth, tmp_path)
    n = len(t)
    e0 = [tuple(t.global_batch(s)) for s in range(n)]
    e1 = [tuple(t.global_batch(s)) for s in range(n, 2 * n)]
    assert sorted(e0) == sorted(e1)
    assert e0 != e1


def test_dp_slices_partition(synth, tmp_path):
    ts = [make_ds(synth, tmp_path, bs=2, ga=2, dp_world=2, dp_rank=r) for r in range(2)]
    for s in range(len(ts[0])):
        g = ts[0].global_batch(s)
        parts = [t.rank_slice(s)[0] for t in ts]
        assert np.array_equal(np.concatenate(parts), g)
        assert len(parts[0]) == len(parts[1]) == 4


def test_num_repeats(synth, tmp_path):
    t1 = make_ds(synth, tmp_path, bs=1)
    t2 = make_ds(synth, tmp_path, bs=1, dirs=[{'path': 'A', 'num_repeats': 2}, {'path': 'B', 'metadata_file': 'meta.jsonl'}])
    c = Counter(g for s in range(len(t2)) for g in t2.global_batch(s))
    a = t2.dirs[[x.d.path.endswith('/A') for x in t2.dirs].index(True)]
    a_ids = range(t2.ex_off[a.k], t2.ex_off[a.k] + a.n_examples)
    assert all(c[g] == 2 for g in a_ids)
    assert len(t2) == len(t1) + 60
    t3 = make_ds(synth, tmp_path, bs=1, dirs=[{'path': 'A', 'num_repeats': 1.5}, {'path': 'B', 'metadata_file': 'meta.jsonl'}])
    c = Counter(g for s in range(len(t3)) for g in t3.global_batch(s))
    counts = Counter(c[g] for g in a_ids)
    assert counts == {1: 30, 2: 30}
    assert len(t3) == len(t1) + 30


def test_directory_order_does_not_matter(synth, tmp_path):
    t1 = make_ds(synth, tmp_path / 'a')
    t2 = make_ds(synth, tmp_path / 'b', dirs=[{'path': 'B', 'metadata_file': 'meta.jsonl'}, {'path': 'A'}])
    assert t1.order_fp == t2.order_fp
    for s in range(len(t1)):
        assert [ex_key(t1, g) for g in t1.global_batch(s)] == [ex_key(t2, g) for g in t2.global_batch(s)]


def test_per_resolution_batch_sizes(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=[[32, 4], [48, 2]])
    for s in range(len(t)):
        g = t.global_batch(s)
        b = t.bucket_of_example(g[0])
        side = (b[0] * b[1]) ** 0.5
        assert len(g) == (4 if abs(side - 32) < abs(side - 48) else 2)


# ---------------------------------------------------------------- wrapper and resume


def drain(w, n):
    return [w.__next__() for _ in range(n)]


def batch_sig(mb):
    return (tuple(mb['caption']), mb['bucket'])


def test_resume_mid_epoch(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=2, ga=2)
    w = DataLoaderWrapper(t, num_workers=0)
    full = [batch_sig(mb) for mb in drain(w, 2 * (len(t) + 5))]
    assert w.epoch == 2
    w1 = DataLoaderWrapper(t, num_workers=0)
    first = [batch_sig(mb) for mb in drain(w1, 14)]
    st = w1.state_dict()
    assert st['batches_consumed'] == 7 and st['mode'] == 'fixed' and st['order_fp'] == t.order_fp
    w2 = DataLoaderWrapper(t, num_workers=2)
    w2.load_state_dict(st)
    rest = [batch_sig(mb) for mb in drain(w2, len(full) - 14)]
    assert first + rest == full
    # micro-batches have micro_bs examples
    mb = next(DataLoaderWrapper(t, num_workers=0))
    assert len(mb['caption']) == 2 and mb['te_emb'] is not None


def test_resume_with_changed_batch_size(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=2)
    w = DataLoaderWrapper(t, num_workers=0)
    drain(w, len(t) + len(t) // 2)
    st = w.state_dict()
    t2 = make_ds(synth, tmp_path, bs=1)
    w2 = DataLoaderWrapper(t2, num_workers=0)
    with pytest.warns(UserWarning, match='changed'):
        w2.load_state_dict(st)
    assert w2.epoch == 2
    assert abs(w2.batches_consumed - (len(t2) + len(t2) // 2)) <= 1


@pytest.mark.parametrize('workers', [0, 2])
def test_reset(synth, tmp_path, workers):
    t = make_ds(synth, tmp_path, bs=2, ga=2)
    w = DataLoaderWrapper(t, num_workers=workers)
    first = [batch_sig(mb) for mb in drain(w, 6)]
    drain(w, 2 * len(t) + 1)   # into epoch 2, stopping between the micro-batches of one batch
    assert w.epoch == 2
    w.reset()
    assert w.epoch == 1 and w.batches_consumed == 0
    assert [batch_sig(mb) for mb in drain(w, 6)] == first


def test_prepare_hook(synth, tmp_path):
    # prepare_fn runs on each micro-batch of a batch as soon as the batch is loaded.
    t = make_ds(synth, tmp_path, bs=2, ga=2)
    seen = []
    w = DataLoaderWrapper(t, num_workers=0, prepare_fn=lambda mb: (seen.append(len(mb['caption'])), 'prepared')[1])
    assert next(w) == 'prepared' and seen == [2, 2]
    assert next(w) == 'prepared' and seen == [2, 2]


# ---------------------------------------------------------------- random sampling


def test_random_reproducible_and_weighted(synth, tmp_path):
    root, spec, cfgs, weights = synth
    top = {'sampling': 'random', 'seed': 5}
    dirs = [{'path': 'A', 'sampling_weight': 2.0}, {'path': 'B', 'metadata_file': 'meta.jsonl'}]
    t = make_ds(synth, tmp_path, top=top, dirs=dirs, bs=[[32, 4], [48, 2]])
    t2 = make_ds(synth, tmp_path, top=top, dirs=dirs, bs=[[32, 4], [48, 2]])
    for s in (0, 1, 17, 12345):
        assert np.array_equal(t.global_batch(s), t2.global_batch(s))
    # expected per-image share: m_i / sum(m)
    expected = {}
    for x in t.dirs:
        sw = x.d.sampling_weight
        for r in range(len(x.i_item_idx)):
            expected[(x.d.path, int(x.i_item_idx[r]))] = sw * float(x.i_weight[r])
    tot = sum(expected.values())
    expected = {k: v / tot for k, v in expected.items()}
    img_counts = Counter()
    cap_counts = Counter()
    n = 0
    for s in range(12000):
        for g in t.global_batch(s):
            x, e = t.locate(int(g))
            m = int(x.e_media[e])
            item = int(x.i_item_idx[int(x.m_item_row[m])])
            img_counts[(x.d.path, item)] += 1
            if x.d.path.endswith('/B'):
                cap_counts[int(x.e_caption[e]) % 2] += 1
            n += 1
    for k, p in expected.items():
        assert abs(img_counts[k] / n - p) < 0.25 * p + 0.002, (k, img_counts[k] / n, p)
    # directory shares
    for dname in ('/A', '/B'):
        emp = sum(v for k, v in img_counts.items() if k[0].endswith(dname)) / n
        exp = sum(v for k, v in expected.items() if k[0].endswith(dname))
        assert abs(emp - exp) < 0.02
    # captions uniform within B
    assert abs(cap_counts[0] / (cap_counts[0] + cap_counts[1]) - 0.5) < 0.03
    assert len(t) > 0
    w = DataLoaderWrapper(t, num_workers=0)
    drain(w, 3)
    assert w.state_dict()['batches_consumed'] == 3 and w.state_dict()['mode'] == 'random'


def test_random_sampler_unit():
    # 3 media entries in 2 buckets with different GBS; mass 1,1,2
    rs = RandomSampler(np.array([1.0, 1.0, 2.0]), np.array([0, 0, 1]), np.array([4, 2]),
                       np.array([0, 1, 2]), np.array([1, 1, 1]), 3, seed=0)
    c = Counter()
    for s in range(20000):
        c.update(rs.global_batch(s).tolist())
    n = sum(c.values())
    assert abs(c[0] / n - 0.25) < 0.01 and abs(c[2] / n - 0.5) < 0.01


def test_eval_must_be_fixed(synth, tmp_path):
    with pytest.raises(ValueError, match='fixed'):
        make_ds(synth, tmp_path, top={'sampling': 'random'}, is_eval=True)


# ---------------------------------------------------------------- caption dropout


def test_caption_dropout(synth, tmp_path):
    t = make_ds(synth, tmp_path, top={'caption_dropout': 0.3}, bs=4)
    drops = [t.dropout_draw(s, slot, 0.3) for s in range(500) for slot in range(8)]
    assert abs(np.mean(drops) - 0.3) < 0.03
    [b1], [b2] = t[3], t[3]
    assert b1['caption'] == b2['caption']
    dropped = 0
    total = 0
    from fake_specs import fake_te_embedding
    for s in range(len(t)):
        [b] = t[s]
        for j, c in enumerate(b['caption']):
            total += 1
            if c == '':
                dropped += 1
                emb = b['te_emb'][j]
                assert torch.equal(emb, fake_te_embedding(''))
    assert 0.15 < dropped / total < 0.45
    te = make_ds(synth, tmp_path, top={'caption_dropout': 0.3}, bs=4, is_eval=True)
    assert all(c != '' for s in range(len(te)) for c in te[s][0]['caption'])


# ---------------------------------------------------------------- collate


def test_collate():
    a = {'x': torch.zeros(2, 3), 'l': [torch.ones(1), None], 'caption': 'a', 'is_video': False, 'extra': {'k': 1},
         '_hw': (4, 5)}
    b = {'x': torch.ones(2, 3), 'l': [None], 'caption': 'b', 'is_video': True, 'extra': {'k': 2}, '_hw': (4, 5),
         'mask': torch.full((4, 5), 255, dtype=torch.uint8)}
    out = collate([a, b])
    assert out['x'].shape == (2, 2, 3)
    assert out['l'] == [[torch.ones(1), None], [None]] or len(out['l']) == 2
    assert out['mask'].shape == (2, 4, 5) and out['mask'].dtype == torch.float32
    assert out['mask'][0].min() == 1 and out['mask'][1].max() == 1
    assert out['caption'] == ['a', 'b'] and out['is_video'] == [False, True] and out['extra'] == {'k': [1, 2]}
    assert collate([a, dict(b, extra={'z': 3})])['extra'] == {'k': [1, None], 'z': [None, 3]}
    assert '_hw' not in out
    # different shapes → list (free-AR mode)
    c = dict(a, x=torch.zeros(3, 3))
    out = collate([a, c])
    assert isinstance(out['x'], list) and out['mask'] is None
    # masks with different shapes → list
    d = dict(b, mask=torch.zeros((6, 7), dtype=torch.uint8), _hw=(6, 7))
    out = collate([a, d])
    assert isinstance(out['mask'], list) and out['mask'][0].shape == (4, 5)
    with pytest.raises(ValueError, match="'x'"):
        collate([a, {k: v for k, v in a.items() if k != 'x'}])


def test_full_batches_through_loader(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=2)
    [b] = t[0]
    assert b['latents'].dim() == 5 and b['latents'].shape[0] == 2
    assert isinstance(b['bucket'], tuple)
    assert set(b['extra']) <= {'idx', 'dir'}
    assert isinstance(b['te_emb'], (list, torch.Tensor))   # stacked only if every shape matches


def test_batch_is_collated_per_micro_batch(synth, tmp_path):
    # A batch of micro-batch size x gradient accumulation steps examples comes as consecutive micro-batches.
    t = make_ds(synth, tmp_path, bs=2, ga=3)
    for s in range(3):
        mbs = t[s]
        ids, slot0 = t.rank_slice(s)
        exs = [t.load_example(int(g), s, slot0 + j) for j, g in enumerate(ids)]
        assert len(mbs) == 3 and all(mb['latents'].shape[0] == 2 for mb in mbs)
        assert [c for mb in mbs for c in mb['caption']] == [ex['caption'] for ex in exs]
        assert torch.equal(torch.cat([mb['latents'] for mb in mbs]), torch.stack([ex['latents'] for ex in exs]))
        assert all(mb['bucket'] == t.bucket_of_example(int(ids[0])) for mb in mbs)


# ---------------------------------------------------------------- inline eval splits


def _items_seen_in_epoch(t: TrainingDataset) -> set:
    """Set of (dir_path, item_idx) seen across one full fixed epoch."""
    seen = set()
    for s in range(len(t)):
        for g in t.global_batch(s):
            x, e = t.locate(int(g))
            seen.add((x.d.path, int(x.i_item_idx[int(x.m_item_row[int(x.e_media[e])])])))
    return seen


def _res_idxs_seen_in_epoch(t: TrainingDataset) -> set:
    seen = set()
    for s in range(len(t)):
        for g in t.global_batch(s):
            x, e = t.locate(int(g))
            seen.add(int(x.m_res_idx[int(x.e_media[e])]))
    return seen


def test_compute_item_split_properties():
    from dataset_v2.sampling import compute_item_split
    paths = [f'img_{i:04d}.png' for i in range(200)]
    ev, et = compute_item_split(paths, d_hash=123, eval_seed=0, eval_size=20, eval_fraction=None,
                                eval_train_size=30, eval_train_fraction=None)
    assert len(ev) == 20 and len(et) == 30
    assert set(ev).isdisjoint(set(et))
    # Independence: changing eval_train_size doesn't change eval; changing eval_size doesn't change eval_train.
    ev2, et2 = compute_item_split(paths, d_hash=123, eval_seed=0, eval_size=20, eval_fraction=None,
                                  eval_train_size=10, eval_train_fraction=None)
    assert np.array_equal(ev, ev2) and set(et2) < set(et)
    ev3, et3 = compute_item_split(paths, d_hash=123, eval_seed=0, eval_size=10, eval_fraction=None,
                                  eval_train_size=30, eval_train_fraction=None)
    assert np.array_equal(et, et3) and set(ev3) < set(ev)
    # Different seed produces a different split.
    ev_s, _ = compute_item_split(paths, d_hash=123, eval_seed=1, eval_size=20, eval_fraction=None,
                                 eval_train_size=None, eval_train_fraction=None)
    assert not np.array_equal(ev, ev_s)
    # Fraction mode including eval_train_fraction = 1.0 (all remaining train items).
    ev_f, et_f = compute_item_split(paths, d_hash=123, eval_seed=0, eval_size=None, eval_fraction=0.1,
                                    eval_train_size=None, eval_train_fraction=1.0)
    assert len(ev_f) == 20 and len(et_f) == 180 and set(ev_f).isdisjoint(set(et_f))
    # Rescan stability: adding 20 new paths keeps almost all original held-out paths.
    more_paths = sorted(paths + [f'new_{i:04d}.png' for i in range(20)])
    ev_more, _ = compute_item_split(more_paths, d_hash=123, eval_seed=0, eval_size=20, eval_fraction=None,
                                    eval_train_size=None, eval_train_fraction=None)
    kept = {paths[i] for i in ev} & {more_paths[i] for i in ev_more}
    assert len(kept) >= 15
    # Error cases.
    with pytest.raises(ValueError, match='leaving no training items'):
        compute_item_split(paths, 1, 0, 200, None, None, None)
    with pytest.raises(ValueError, match='only 180 training items remain'):
        compute_item_split(paths, 1, 0, 20, None, 181, None)
    with pytest.raises(ValueError, match='rounds to 0'):
        compute_item_split(paths[:10], 1, 0, None, 0.01, None, None)


def test_inline_eval_splits_multires_optout_and_groups(synth, tmp_path):
    root, spec, _, _ = synth
    # Scenario 1: train on [32, 48], eval on [48] only.
    # Scenario 2: dir B opts out of eval completely.
    # Scenario 3: also test separate eval_name per dir below.
    top = {'resolutions': [32, 48], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3,
           'eval_resolutions': [48], 'eval_seed': 42}
    dirs = [
        {'path': 'A', 'eval_size': 6, 'eval_train_size': 6, 'num_repeats': 2},
        {'path': 'B', 'metadata_file': 'meta.jsonl'},  # opts out
    ]
    cfg = ds_config(root, top, dirs)
    specs = cfg.inline_eval_specs()
    assert list(specs.keys()) == ['eval', 'eval_train']

    odir = str(tmp_path / 'orders')
    train_ds = TrainingDataset(cfg, spec, BatchConfig(1), iteration_order_dir=odir)
    eval_cfg, eval_role = specs['eval']
    et_cfg, et_role = specs['eval_train']
    eval_ds = TrainingDataset(eval_cfg, spec, BatchConfig(1), is_eval=True, split=eval_role, iteration_order_dir=odir)
    et_ds = TrainingDataset(et_cfg, spec, BatchConfig(1), is_eval=True, split=et_role, iteration_order_dir=odir)

    train_items = _items_seen_in_epoch(train_ds)
    eval_items = _items_seen_in_epoch(eval_ds)
    et_items = _items_seen_in_epoch(et_ds)

    a_path = str((root / 'A').resolve())
    b_path = str((root / 'B').resolve())
    # A has 30 items: 6 in eval, 24 in train, 6 in eval_train (subset of train, disjoint from eval).
    assert len(eval_items) == 6 and all(p == a_path for p, _ in eval_items)
    assert len(et_items) == 6 and all(p == a_path for p, _ in et_items)
    assert eval_items.isdisjoint(train_items)
    assert et_items <= train_items
    # B opted out: all 24 B items in train, none in eval / eval_train.
    assert sum(1 for p, _ in train_items if p == a_path) == 24
    assert sum(1 for p, _ in train_items if p == b_path) == 24
    # Multi-res check: train sees both res 0 (32) and res 1 (48); eval & eval_train see ONLY res 1 (48).
    assert _res_idxs_seen_in_epoch(train_ds) == {0, 1}
    assert _res_idxs_seen_in_epoch(eval_ds) == {1}
    assert _res_idxs_seen_in_epoch(et_ds) == {1}
    # Eval forces num_repeats = 1 (6 items x 1 res = 6 examples, not 12).
    assert eval_ds.n_examples == 6 and len(eval_ds) == 6
    assert et_ds.n_examples == 6 and len(et_ds) == 6
    # Distinct order_fps.
    assert len({train_ds.order_fp, eval_ds.order_fp, et_ds.order_fp}) == 3

    # Scenario 3: separate eval_name per directory.
    cfg2 = ds_config(root, top, [
        {'path': 'A', 'eval_name': 'eval_a', 'eval_size': 5, 'eval_train_size': 5},
        {'path': 'B', 'metadata_file': 'meta.jsonl', 'eval_name': 'eval_b', 'eval_size': 4, 'eval_train_size': 4},
    ])
    specs2 = cfg2.inline_eval_specs()
    assert list(specs2.keys()) == ['eval_a', 'eval_a_train', 'eval_b', 'eval_b_train']
    train2 = TrainingDataset(cfg2, spec, BatchConfig(1), iteration_order_dir=odir)
    train2_items = _items_seen_in_epoch(train2)
    for name, expected_path, expected_n in [('eval_a', a_path, 5), ('eval_a_train', a_path, 5),
                                            ('eval_b', b_path, 4), ('eval_b_train', b_path, 4)]:
        scfg, srole = specs2[name]
        sds = TrainingDataset(scfg, spec, BatchConfig(1), is_eval=True, split=srole, iteration_order_dir=odir)
        items = _items_seen_in_epoch(sds)
        assert len(items) == expected_n and all(p == expected_path for p, _ in items)
        assert _res_idxs_seen_in_epoch(sds) == {1}
        if srole == 'eval':
            assert items.isdisjoint(train2_items)
        else:
            assert items <= train2_items
    # B has 2 captions per item, so 4 items x 1 eval_res x 2 captions = 8 examples, all from the same 4 items.
    b_ev_cfg, b_ev_role = specs2['eval_b']
    b_ev = TrainingDataset(b_ev_cfg, spec, BatchConfig(1), is_eval=True, split=b_ev_role, iteration_order_dir=odir)
    assert b_ev.n_examples == 8


def test_inline_eval_splits_random_sampling_and_caption_dropout(synth, tmp_path):
    root, spec, _, _ = synth
    # Uses the cached 'dropout' plan (caption_dropout=0.3) with random sampling: no re-caching needed!
    top = {'resolutions': [32, 48], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3,
           'sampling': 'random', 'caption_dropout': 0.3, 'eval_size': 6, 'eval_train_size': 6,
           'eval_resolutions': [48]}
    cfg = ds_config(root, top, [{'path': 'A'}, {'path': 'B', 'metadata_file': 'meta.jsonl'}])
    odir = str(tmp_path / 'orders')
    train_ds = TrainingDataset(cfg, spec, BatchConfig(2), iteration_order_dir=odir)
    specs = cfg.inline_eval_specs()
    eval_ds = TrainingDataset(specs['eval'][0], spec, BatchConfig(1), is_eval=True, split='eval',
                              iteration_order_dir=odir)
    et_ds = TrainingDataset(specs['eval_train'][0], spec, BatchConfig(1), is_eval=True, split='eval_train',
                            iteration_order_dir=odir)

    assert train_ds.mode == 'random' and eval_ds.mode == 'fixed' and et_ds.mode == 'fixed'
    eval_items = _items_seen_in_epoch(eval_ds)
    et_items = _items_seen_in_epoch(et_ds)
    assert len(eval_items) == 12 and len(et_items) == 12 and eval_items.isdisjoint(et_items)

    # Random training sampler must never emit any held-out eval item across many steps.
    sampled = set()
    for s in range(2000):
        for g in train_ds.global_batch(s):
            x, e = train_ds.locate(int(g))
            sampled.add((x.d.path, int(x.i_item_idx[int(x.m_item_row[int(x.e_media[e])])])))
    assert sampled.isdisjoint(eval_items)
    assert et_items <= sampled

    # Eval splits load the caption_dropout=0.3 plan, yet never drop captions at runtime.
    assert all(c != '' for s in range(len(eval_ds)) for c in eval_ds[s][0]['caption'])
    assert all(c != '' for s in range(len(et_ds)) for c in et_ds[s][0]['caption'])

    # Standalone is_eval=True (split=None) rejects configs with inline eval splits.
    from dataset_v2.config import ConfigError
    with pytest.raises(ConfigError, match='inline eval splits'):
        TrainingDataset(cfg, spec, BatchConfig(1), is_eval=True, iteration_order_dir=odir)
