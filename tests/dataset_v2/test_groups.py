"""The per-directory `group` option: a global batch never mixes groups."""
from collections import Counter

import numpy as np
import pytest

from dataset_v2.caching import print_summary
from dataset_v2.config import BatchConfig, ConfigError
from dataset_v2.sampling import RandomSampler
from dataset_v2.training_dataset import DataLoaderWrapper, TrainingDataset
from fake_specs import make_spec
from helpers import cache, ds_config, make_synthetic

TOP = {'resolutions': [32, 48], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}
FREE_TOP = {'resolutions': [64]}


@pytest.fixture(scope='module')
def synth(tmp_path_factory):
    """Three directories of the same shapes, cached without groups: setting them must not need re-caching."""
    root = tmp_path_factory.mktemp('groups')
    for name in 'ABC':
        make_synthetic(str(root), name, 30)
    spec = make_spec(str(root / 'calls'))
    cache([ds_config(root, top, [{'path': p} for p in 'ABC']) for top in (TOP, FREE_TOP)], spec)
    return root, spec


def make_cfg(synth, groups, top=None, base=TOP):
    dirs = [{'path': p, **({} if g is None else {'group': g})} for p, g in zip('ABC', groups)]
    return ds_config(synth[0], {**base, **(top or {})}, dirs)


def make_ds(synth, tmp_path, groups, top=None, base=TOP, bs=4, ga=1, dp_world=1, group_bs=None,
            **kw):
    return TrainingDataset(make_cfg(synth, groups, top, base), synth[1], BatchConfig(bs, None, ga, dp_world, group_bs or {}),
                           dp_world=dp_world, iteration_order_dir=str(tmp_path / 'orders'), **kw)


def dirs_in_batch(t, s):
    return {t.locate(int(g))[0].d for g in t.global_batch(s)}


def check_pure(t, n):
    for s in range(n):
        assert len({d.group for d in dirs_in_batch(t, s)}) == 1


@pytest.mark.parametrize('base', [TOP, FREE_TOP], ids=['ar', 'free'])
@pytest.mark.parametrize('sampling', ['fixed', 'random'])
def test_batches_are_group_pure(synth, tmp_path, sampling, base):
    # Global batches: 2 ranks x 2 gradient accumulation steps.
    t = make_ds(synth, tmp_path, [None, 'refs', 'refs'], {'sampling': sampling}, base, bs=1, ga=2, dp_world=2)
    n = 200 if sampling == 'random' else len(t)
    check_pure(t, n)
    seen = [{d.path[-1] for d in dirs_in_batch(t, s)} for s in range(n)]
    assert set().union(*seen) == {'A', 'B', 'C'}
    assert {'B', 'C'} in seen      # directories in one group are still pooled


def test_default_group_has_plain_bucket_keys(synth, tmp_path):
    # Iteration orders built before groups existed stay valid, and so do the batches of runs that don't use them.
    t = make_ds(synth, tmp_path, [None] * 3)
    assert all(len(k) == 3 for k in t.bucket_keys)
    mixed = make_ds(synth, tmp_path, [None, None, 'refs'])
    n = len(t.bucket_keys)
    assert mixed.bucket_keys == t.bucket_keys + [k + ('refs',) for k in t.bucket_keys]
    assert mixed.media_bucket.max() == 2 * n - 1


def test_moving_a_directory_builds_a_new_order(synth, tmp_path):
    # Both configs have the same groups with the same shapes, so only the directory entries tell them apart.
    t1 = make_ds(synth, tmp_path, ['x', 'x', 'y'])
    t2 = make_ds(synth, tmp_path, ['x', 'y', 'y'])
    assert t1.bucket_keys == t2.bucket_keys and t1.order_fp != t2.order_fp
    check_pure(t2, len(t2))


def test_group_shares_follow_the_weights():
    # 3 groups of one shape each, with uneven weights and batch sizes: the share of every example is its weight.
    rng = np.random.default_rng(0)
    group = np.repeat([0, 1, 2], [12, 6, 3])
    n = len(group)
    w = rng.uniform(0.5, 4, n)
    rs = RandomSampler(w, group, np.array([8, 4, 1]), np.arange(n), np.ones(n, np.int64), n, seed=0)
    c = Counter()
    for s in range(30000):
        c.update(rs.global_batch(s).tolist())
    share = np.array([c[i] for i in range(n)]) / sum(c.values())
    assert np.abs(share / (w / w.sum()) - 1).max() < 0.1


def test_inline_eval_split_keeps_groups(synth, tmp_path):
    cfg = make_cfg(synth, [None, 'refs', 'refs'], {'eval_fraction': 0.5})
    ds_cfg, role = cfg.inline_eval_specs()['eval']
    t = TrainingDataset(ds_cfg, synth[1], BatchConfig(2), split=role, iteration_order_dir=str(tmp_path / 'orders'))
    check_pure(t, len(t))
    assert {d.group for s in range(len(t)) for d in dirs_in_batch(t, s)} == {None, 'refs'}


def test_cache_summary_lists_groups_separately(synth, tmp_path, capsys):
    cfg = make_cfg(synth, [None, 'refs', 'refs'])
    print_summary([cfg], synth[1], BatchConfig(4, group_micro_batch_size_per_gpu={'refs': 7}))
    out = capsys.readouterr().out
    t = make_ds(synth, tmp_path, [None, 'refs', 'refs'], group_bs={'refs': 7})
    rows = {b: line.split() for b in t.bucket_keys for line in out.splitlines() if line.strip().startswith(f'{b} ')}
    assert set(rows) == set(t.bucket_keys)
    dropped = {tuple(b['bucket']): b['dropped'] for b in t.order_meta['buckets']}
    assert {b: int(r[-1]) for b, r in rows.items()} == dropped


@pytest.mark.parametrize('sampling', ['fixed', 'random'])
def test_group_batch_sizes(synth, tmp_path, sampling):
    t = make_ds(synth, tmp_path, [None, 'refs', 'refs'], {'sampling': sampling}, bs=2, ga=2, dp_world=2,
                group_bs={'refs': [[32, 3], [48, 1]]})
    gbs = {(False, 32): 8, (False, 48): 8, (True, 32): 12, (True, 48): 4}
    n = 3000 if sampling == 'random' else len(t)
    sizes = []
    for s in range(n):
        g = t.global_batch(s)
        k = t.bucket_of_example(int(g[0]))
        side = min((32, 48), key=lambda r: abs(r - (k[0] * k[1]) ** 0.5))
        assert len(g) == gbs[k[3:] == ('refs',), side]
        sizes.append(len(g))
    assert set(sizes) == {4, 8, 12}
    assert t.mean_global_batch_size == pytest.approx(np.mean(sizes), rel=0.05 if sampling == 'random' else 1e-9)
    w = DataLoaderWrapper(t, num_workers=0)
    for s in range(5):
        for _ in range(t.grad_accum):
            next(w)
            assert w.last_global_batch_size == sizes[s]


def test_mean_batch_size_is_exact_for_one_size(synth, tmp_path):
    for sampling in ('fixed', 'random'):
        assert make_ds(synth, tmp_path, ['a', 'b', 'c'], {'sampling': sampling}, bs=3).mean_global_batch_size == 3


def test_config(synth):
    assert [d.group for d in make_cfg(synth, [None, 'refs', None]).directories] == [None, 'refs', None]
    with pytest.raises(ConfigError, match=r'inside a \[\[directory\]\]'):
        make_cfg(synth, [None] * 3, {'group': 'refs'})
    for bad in ('', 3):
        with pytest.raises(ConfigError, match='group must be'):
            make_cfg(synth, [bad, None, None])
