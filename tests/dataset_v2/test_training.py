import warnings
from collections import Counter

import numpy as np
import pytest
import torch

from dataset_v2.config import BatchConfig
from dataset_v2.sampling import RandomSampler
from dataset_v2.training_dataset import DataLoaderWrapper, TrainingDataset, collate, split_batch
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
    w = DataLoaderWrapper(t, gradient_accumulation_steps=2, num_workers=0)
    full = [batch_sig(mb) for mb in drain(w, 2 * (len(t) + 5))]
    assert w.epoch == 2
    w1 = DataLoaderWrapper(t, gradient_accumulation_steps=2, num_workers=0)
    first = [batch_sig(mb) for mb in drain(w1, 14)]
    st = w1.state_dict()
    assert st['batches_consumed'] == 7 and st['mode'] == 'fixed' and st['order_fp'] == t.order_fp
    w2 = DataLoaderWrapper(t, gradient_accumulation_steps=2, num_workers=2)
    w2.load_state_dict(st)
    rest = [batch_sig(mb) for mb in drain(w2, len(full) - 14)]
    assert first + rest == full
    # micro-batches have micro_bs examples
    mb = next(DataLoaderWrapper(t, 2, 0))
    assert len(mb['caption']) == 2 and mb['te_emb'] is not None


def test_resume_with_changed_batch_size(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=2)
    w = DataLoaderWrapper(t, 1, 0)
    drain(w, len(t) + len(t) // 2)
    st = w.state_dict()
    t2 = make_ds(synth, tmp_path, bs=1)
    w2 = DataLoaderWrapper(t2, 1, 0)
    with pytest.warns(UserWarning, match='changed'):
        w2.load_state_dict(st)
    assert w2.epoch == 2
    assert abs(w2.batches_consumed - (len(t2) + len(t2) // 2)) <= 1


@pytest.mark.parametrize('workers', [0, 2])
def test_reset(synth, tmp_path, workers):
    t = make_ds(synth, tmp_path, bs=2, ga=2)
    w = DataLoaderWrapper(t, 2, workers)
    first = [batch_sig(mb) for mb in drain(w, 6)]
    drain(w, 2 * len(t) + 1)   # into epoch 2, stopping between the micro-batches of one batch
    assert w.epoch == 2
    w.reset()
    assert w.epoch == 1 and w.batches_consumed == 0
    assert [batch_sig(mb) for mb in drain(w, 6)] == first


def test_prepare_and_split_hooks(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=2, ga=2)
    seen = []
    w = DataLoaderWrapper(t, 2, 0, prepare_fn=lambda b: (seen.append(len(b['caption'])), b)[1],
                          split_fn=lambda b, n: [b] * n)
    mb = next(w)
    assert seen == [4] and len(mb['caption']) == 4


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
    w = DataLoaderWrapper(t, 1, 0)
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
    b1 = t[3]
    b2 = t[3]
    assert b1['caption'] == b2['caption']
    dropped = 0
    total = 0
    from fake_specs import fake_te_embedding
    for s in range(len(t)):
        b = t[s]
        for j, c in enumerate(b['caption']):
            total += 1
            if c == '':
                dropped += 1
                emb = b['te_emb'][j]
                assert torch.equal(emb, fake_te_embedding(''))
    assert 0.15 < dropped / total < 0.45
    te = make_ds(synth, tmp_path, top={'caption_dropout': 0.3}, bs=4, is_eval=True)
    assert all(c != '' for s in range(len(te)) for c in te[s]['caption'])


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


def test_split_batch():
    b = {'x': torch.arange(4), 'l': [1, 2, 3, 4], 'mask': None, 'extra': {'k': [1, 2, 3, 4]}, 'bucket': (1, 2, 3)}
    parts = split_batch(b, 2)
    assert parts[1]['x'].tolist() == [2, 3] and parts[1]['l'] == [3, 4] and parts[1]['mask'] is None
    assert parts[0]['extra'] == {'k': [1, 2]} and parts[0]['bucket'] == (1, 2, 3)


def test_split_batch_restacks_same_shaped_items():
    a, b = torch.zeros(2, 3), torch.ones(3, 2)
    batch = {'x': [a, b, a, a], 'mask': [a, b, a, a], 'n': [1, 2, 3, 4], 'none': [a, None, a, a],
             'audio_pixels': [a, a, a, a], 'caption': ['p', 'q', 'r', 's']}
    mixed, same = split_batch(batch, 2)
    assert isinstance(mixed['x'], list) and isinstance(mixed['mask'], list)
    assert same['x'].shape == (2, 2, 3) and same['mask'].shape == (2, 2, 3)
    assert same['n'] == [3, 4]   # not tensors: stays a list
    assert mixed['none'][1] is None and same['none'].shape == (2, 2, 3)
    assert isinstance(same['audio_pixels'], list)   # collate keeps these as lists
    assert same['caption'] == ['r', 's']


def test_full_batches_through_loader(synth, tmp_path):
    t = make_ds(synth, tmp_path, bs=2)
    b = t[0]
    assert b['latents'].dim() == 5 and b['latents'].shape[0] == 2
    assert isinstance(b['bucket'], tuple)
    assert set(b['extra']) <= {'idx', 'dir'}
    assert isinstance(b['te_emb'], (list, torch.Tensor))   # stacked only if every shape matches
