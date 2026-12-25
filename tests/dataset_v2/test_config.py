import warnings

import pytest

from dataset_v2.config import (BatchConfig, ConfigError, parse_dataset_config, parse_training_config,
                               cache_dir_for, warn_unknown_groups, with_eval_overrides)
from dataset_v2.spec import RefSizing


@pytest.fixture
def dirs(tmp_path):
    for n in ('a', 'b', 'ctrl', 'mask'):
        (tmp_path / n).mkdir()
    return tmp_path


def parse(cfg, base):
    return parse_dataset_config(cfg, base_dir=str(base))


def test_defaults(dirs):
    ds = parse({'resolutions': [512], 'directory': [{'path': 'a'}]}, dirs)
    d = ds.directories[0]
    assert ds.sampling == 'fixed' and ds.seed == 0 and ds.cache_root is None
    assert d.mode == 'free' and d.skip_ar_above == 4.0
    assert d.resolutions == ((512, 512),)
    assert d.frame_buckets == (1,)
    assert d.video_clip_mode == 'single_beginning'
    assert d.caption_prefix == '' and d.tag_shuffle_variants == 0 and d.tag_shuffle_delimiter == ', '
    assert d.skip_empty_caption is True and d.caption_dropout == 0.0
    assert d.num_repeats == 1 and d.sampling_weight == 1.0
    assert d.cache_dir == str(dirs / 'a' / 'cache')


def test_overrides_and_ar(dirs):
    ds = parse({
        'resolutions': [512, [768, 512], 512], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3,
        'frame_buckets': [33, 17], 'caption_prefix': 'p ',
        'directory': [{'path': 'a'}, {'path': 'b', 'resolutions': [1024], 'num_ar_buckets': 5, 'caption_prefix': 'q'}],
    }, dirs)
    a, b = ds.directories
    assert a.mode == b.mode == 'ar'
    assert a.resolutions == ((768, 512), (512, 512)) or a.resolutions == ((512, 512), (768, 512))
    assert [w * h for w, h in a.resolutions] == sorted(w * h for w, h in a.resolutions)
    assert a.ars == (0.5, 1.0, 2.0)
    assert len(b.ars) == 5 and b.resolutions == ((1024, 1024),)
    assert a.frame_buckets == (1, 17, 33)
    assert a.caption_prefix == 'p ' and b.caption_prefix == 'q'


def test_skip_ar_above(dirs):
    ds = parse({'resolutions': [512], 'ar_buckets': [1.0], 'directory': [
        {'path': 'a'}, {'path': 'b', 'skip_ar_above': 3}, {'path': 'ctrl', 'size_buckets': [[512, 512, 1]]}]}, dirs)
    assert [d.skip_ar_above for d in ds.directories] == [4.0, 3.0, 4.0]


def test_explicit_ar_buckets(dirs):
    ds = parse({'resolutions': [512], 'ar_buckets': [1.0, 1.5, [832, 1216]], 'directory': [{'path': 'a'}]}, dirs)
    assert ds.directories[0].ars == (round(832 / 1216, 3), 1.0, 1.5)


def test_ref_sizing(dirs):
    ds = parse({'resolutions': [512], 'directory': [
        {'path': 'a'}, {'path': 'b', 'ref_sizing': 'own_ar'},
        {'path': 'ctrl', 'ref_sizing': 'own_ar', 'ref_resolution': 768}, {'path': 'mask', 'ref_sizing': 'match_target'}]}, dirs)
    assert [d.ref_sizing for d in ds.directories] == \
        [None, RefSizing('own_ar'), RefSizing('own_ar', 768 ** 2), RefSizing('match_target')]
    # Inherited from the top level. A directory that goes back to match_target drops the inherited ref_resolution.
    ds = parse({'resolutions': [512], 'ref_sizing': 'own_ar', 'ref_resolution': [512, 1024], 'directory': [
        {'path': 'a'}, {'path': 'b', 'ref_resolution': 256}, {'path': 'mask', 'ref_sizing': 'match_target'}]}, dirs)
    assert [d.ref_sizing for d in ds.directories] == \
        [RefSizing('own_ar', 512 * 1024), RefSizing('own_ar', 256 ** 2), RefSizing('match_target')]


@pytest.mark.parametrize('cfg,msg', [
    ({'resolutions': [512], 'ref_sizing': 'x', 'directory': [{'path': 'a'}]}, 'ref_sizing'),
    ({'resolutions': [512], 'directory': [{'path': 'a', 'ref_resolution': 512}]}, 'ref_resolution needs'),
    ({'resolutions': [512], 'ref_sizing': 'match_target', 'ref_resolution': 512, 'directory': [{'path': 'a'}]}, 'ref_resolution needs'),
    ({'resolutions': [512], 'ref_sizing': 'own_ar', 'directory': [{'path': 'a', 'ref_resolution': 0}]}, 'ref_resolution'),
    ({'resolutions': [512], 'size_buckets': [[512, 512, 1]], 'directory': [{'path': 'a'}]}, 'size_buckets'),
    ({'resolutions': [512], 'directory': [{'path': 'a', 'size_buckets': [[512, 512, 1]], 'resolutions': [256]}]}, 'size_buckets'),
    ({'resolutions': [512], 'directory': [{'path': 'a', 'min_ar': 0.5}]}, 'per directory'),
    ({'resolutions': [512], 'min_ar': 0.5, 'directory': [{'path': 'a'}]}, 'missing'),
    ({'resolutions': [512], 'ar_buckets': [1.0], 'min_ar': 0.5, 'directory': [{'path': 'a'}]}, 'ar_buckets'),
    ({'resolutions': [512], 'num_repeats': 0, 'directory': [{'path': 'a'}]}, 'num_repeats'),
    ({'resolutions': [512], 'sampling_weight': -1, 'directory': [{'path': 'a'}]}, 'sampling_weight'),
    ({'resolutions': [512], 'caption_dropout': 1.0, 'directory': [{'path': 'a'}]}, 'caption_dropout'),
    ({'resolutions': [512], 'caption_dropout': -0.1, 'directory': [{'path': 'a'}]}, 'caption_dropout'),
    ({'resolutions': [512], 'bogus': 1, 'directory': [{'path': 'a'}]}, 'unknown key'),
    ({'resolutions': [512], 'directory': [{'path': 'nope'}]}, 'does not exist'),
    ({'resolutions': [512], 'directory': [{'path': 'a'}, {'path': 'a'}]}, 'num_repeats instead'),
    ({'resolutions': [512], 'directory': [{'path': 'a', 'control_path': 'zzz'}]}, 'control_path'),
    ({'resolutions': [512], 'directory': []}, 'at least one'),
    ({'directory': [{'path': 'a'}]}, 'resolutions'),
    ({'resolutions': [512], 'video_clip_mode': 'x', 'directory': [{'path': 'a'}]}, 'video_clip_mode'),
    ({'resolutions': [512], 'sampling': 'x', 'directory': [{'path': 'a'}]}, 'sampling'),
    ({'resolutions': [512], 'skip_ar_above': 0.5, 'directory': [{'path': 'a'}]}, 'skip_ar_above'),
    ({'size_buckets': [[512, 512, 1]], 'skip_ar_above': True, 'directory': [{'path': 'a'}]}, 'skip_ar_above'),
    # free mode mixed with sized
    ({'resolutions': [512], 'directory': [{'path': 'a'}, {'path': 'b', 'size_buckets': [[512, 512, 1]]}]}, 'free mode'),
])
def test_validation_errors(dirs, cfg, msg):
    with pytest.raises(ConfigError, match=msg):
        parse(cfg, dirs)


def test_error_names_directory(dirs):
    with pytest.raises(ConfigError, match=r'#1 .*b'):
        parse({'resolutions': [512], 'directory': [{'path': 'a'}, {'path': 'b', 'num_repeats': -1}]}, dirs)


def test_legacy_key_hint(dirs):
    with pytest.raises(ConfigError, match='tag_shuffle_variants'):
        parse({'resolutions': [512], 'cache_shuffle_num': 3, 'directory': [{'path': 'a'}]}, dirs)
    with pytest.raises(ConfigError, match='caption_dropout'):
        parse({'resolutions': [512], 'directory': [{'path': 'a', 'uncond_fraction': 0.1}]}, dirs)


def test_sized_and_ar_mix_allowed(dirs):
    ds = parse({'resolutions': [512], 'min_ar': 0.5, 'max_ar': 2, 'num_ar_buckets': 3,
                'directory': [{'path': 'a'}, {'path': 'b', 'size_buckets': [[512, 512, 1], [640, 384, 1]]}]}, dirs)
    assert [d.mode for d in ds.directories] == ['ar', 'sized']
    assert ds.directories[1].size_buckets == ((512, 512, 1), (640, 384, 1))


def test_sized_top_level(dirs):
    ds = parse({'size_buckets': [[512, 512, 1]], 'directory': [{'path': 'a'}]}, dirs)
    assert ds.directories[0].mode == 'sized'


def test_sampling_warnings(dirs):
    with pytest.warns(UserWarning, match='num_repeats is ignored'):
        ds = parse({'resolutions': [512], 'sampling': 'random', 'directory': [{'path': 'a', 'num_repeats': 2}]}, dirs)
    assert ds.directories[0].num_repeats == 1
    with pytest.warns(UserWarning, match='sampling_weight is ignored'):
        ds = parse({'resolutions': [512], 'directory': [{'path': 'a', 'sampling_weight': 2}]}, dirs)
    assert ds.directories[0].sampling_weight == 1
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        parse({'resolutions': [512], 'sampling': 'random', 'directory': [{'path': 'a', 'sampling_weight': 2}]}, dirs)


def test_cache_root(dirs):
    ds = parse({'resolutions': [512], 'cache_root': 'cr', 'directory': [{'path': 'a'}]}, dirs)
    d = ds.directories[0]
    assert d.cache_dir.startswith(str(dirs / 'cr' / 'a-'))
    assert d.cache_dir == cache_dir_for(d.path, str(dirs / 'cr'))
    assert len(d.cache_dir.rsplit('-', 1)[1]) == 12


def test_same_path_different_listing_ok(dirs):
    ds = parse({'resolutions': [512], 'directory': [{'path': 'a'}, {'path': 'a', 'mask_path': 'mask'}]}, dirs)
    assert len(ds.directories) == 2
    assert ds.directories[0].d_hash() != ds.directories[1].d_hash()


def test_eval_overrides(dirs):
    ds = parse({'resolutions': [512], 'caption_dropout': 0.2, 'directory': [{'path': 'a'}]}, dirs)
    assert with_eval_overrides(ds).directories[0].caption_dropout == 0


def test_training_config_and_batch_config(tmp_path):
    t = parse_training_config({'dataset': '/x.toml', 'micro_batch_size_per_gpu': [[512, 4], [1024, 1]],
                               'image_micro_batch_size_per_gpu': 8, 'gradient_accumulation_steps': 2,
                               'caching_batch_size': 3})
    assert t.text_encoder_caching_batch_size == 3
    bc = BatchConfig.from_training_config(t, dp_world=2)
    assert bc.micro_bs(600, 33) == 4
    assert bc.micro_bs(900, 33) == 1
    assert bc.micro_bs(900, 1) == 8
    assert bc.gbs(512, 33) == 4 * 2 * 2


def test_eval_batch_config_defaults():
    base = {'dataset': '/x.toml', 'micro_batch_size_per_gpu': 2, 'image_micro_batch_size_per_gpu': 8,
            'gradient_accumulation_steps': 4}
    ev = BatchConfig.for_eval(parse_training_config(base), dp_world=1)
    assert (ev.micro_bs(512, 33), ev.micro_bs(512, 1), ev.grad_accum) == (2, 8, 1)
    ev = BatchConfig.for_eval(parse_training_config({**base, 'eval_micro_batch_size_per_gpu': 3,
                                                     'eval_gradient_accumulation_steps': 2}), dp_world=1)
    assert (ev.micro_bs(512, 33), ev.micro_bs(512, 1), ev.grad_accum) == (3, 3, 2)
    ev = BatchConfig.for_eval(parse_training_config({**base, 'eval_image_micro_batch_size_per_gpu': [[512, 5]]}),
                              dp_world=1)
    assert (ev.micro_bs(512, 33), ev.micro_bs(512, 1)) == (2, 5)


def test_group_batch_sizes(dirs):
    base = {'dataset': '/x.toml', 'micro_batch_size_per_gpu': 8, 'image_micro_batch_size_per_gpu': 6,
            'group_micro_batch_size_per_gpu': {'r1': 4, 'r3': [[512, 2], [1024, 1]]}, 'gradient_accumulation_steps': 2}
    t = parse_training_config(base)
    bc = BatchConfig.from_training_config(t, dp_world=3)
    assert (bc.micro_bs(512, 33), bc.micro_bs(512, 1), bc.micro_bs(512, 1, 'other')) == (8, 6, 6)
    assert (bc.micro_bs(512, 33, 'r1'), bc.micro_bs(512, 1, 'r1')) == (4, 4)
    assert (bc.micro_bs(500, 1, 'r3'), bc.micro_bs(1000, 1, 'r3')) == (2, 1)
    assert (bc.per_rank(512, 1, 'r1'), bc.gbs(512, 1, 'r1')) == (8, 24)

    # Gradient scale: relative to the default group at the same resolution and frame count, so 1 without a group size.
    assert bc.grad_scale(512, 33, None) == bc.grad_scale(512, 33, 'other') == 1
    assert (bc.grad_scale(512, 33, 'r1'), bc.grad_scale(512, 1, 'r1')) == (4 / 8, 4 / 6)
    by_res = BatchConfig([[512, 8], [1024, 4]], group_micro_batch_size_per_gpu={'r3': [[512, 2], [1024, 1]]})
    assert by_res.grad_scale(512, 1, 'r3') == by_res.grad_scale(1024, 1, 'r3') == 0.25
    assert by_res.grad_scale(1024, 1, None) == 1

    def eval_sizes(**kw):
        ev = BatchConfig.for_eval(parse_training_config({**base, **kw}), dp_world=1)
        return ev.micro_bs(512, 1), ev.micro_bs(512, 1, 'r1')
    # Like the image batch size: the training sizes, unless an eval size is set.
    assert eval_sizes() == (6, 4)
    assert eval_sizes(eval_micro_batch_size_per_gpu=3) == (3, 3)
    assert eval_sizes(eval_micro_batch_size_per_gpu=3, eval_group_micro_batch_size_per_gpu={'r1': 2}) == (3, 2)
    assert eval_sizes(eval_group_micro_batch_size_per_gpu={'r1': 2}) == (6, 2)

    for bad in (4, {'r1': 0}, {'r1': 'x'}):
        with pytest.raises(ConfigError, match='group_micro_batch_size_per_gpu'):
            parse_training_config({**base, 'group_micro_batch_size_per_gpu': bad})
    ds = [parse({'resolutions': [512], 'directory': [{'path': 'a', 'group': g}]}, dirs) for g in ('r1', 'r3')]
    with pytest.warns(UserWarning, match=r"\['r3'\]"):
        warn_unknown_groups(t, ds[:1])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warn_unknown_groups(t, ds)


@pytest.mark.parametrize('key', ['uncond_fraction', 'map_num_proc', 'video_clip_mode'])
def test_training_config_legacy_keys(key):
    with pytest.raises(ConfigError, match=key):
        parse_training_config({'dataset': '/x.toml', key: 1})


def test_eval_split_config_and_grouping(dirs):
    from dataset_v2.plan import dir_plan_settings
    base_ds = parse({
        'resolutions': [512, 1024], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3,
        'directory': [{'path': 'a'}, {'path': 'b'}],
    }, dirs)
    assert not base_ds.has_eval_splits
    assert base_ds.inline_eval_specs() == {}

    # Top-level defaults, per-dir overrides, opt-out dir with different resolutions, and separate eval_name.
    (dirs / 'c').mkdir()
    ds = parse({
        'resolutions': [512, 1024], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3,
        'seed': 7, 'eval_fraction': 0.05, 'eval_train_fraction': 0.05, 'eval_resolutions': [1024],
        'directory': [
            {'path': 'a', 'eval_name': 'eval_a', 'eval_size': 100},
            {'path': 'b', 'eval_name': 'eval_b', 'eval_train_size': 50, 'eval_seed': 99},
            {'path': 'c', 'resolutions': [256], 'eval_size': 0, 'eval_train_size': 0},
        ],
    }, dirs)
    assert ds.has_eval_splits
    a, b, c = ds.directories
    assert a.eval_size == 100 and a.eval_fraction is None
    assert a.eval_train_fraction == 0.05 and a.eval_train_size is None
    assert a.eval_name == 'eval_a' and a.eval_train_name == 'eval_a_train'
    assert a.eval_resolutions == ((1024, 1024),) and a.eval_seed == 7
    assert b.eval_fraction == 0.05 and b.eval_train_size == 50 and b.eval_seed == 99
    assert b.eval_name == 'eval_b' and b.eval_train_name == 'eval_b_train'
    assert not c.has_eval_split and c.eval_resolutions == ()

    # Eval split settings must not invalidate directory hash or plan settings.
    assert a.d_hash() == base_ds.directories[0].d_hash()
    assert dir_plan_settings(a) == dir_plan_settings(base_ds.directories[0])

    specs = ds.inline_eval_specs()
    assert list(specs.keys()) == ['eval_a', 'eval_a_train', 'eval_b', 'eval_b_train']
    assert [d.path for d in specs['eval_a'][0].directories] == [a.path] and specs['eval_a'][1] == 'eval'
    assert [d.path for d in specs['eval_a_train'][0].directories] == [a.path] and specs['eval_a_train'][1] == 'eval_train'
    assert [d.path for d in specs['eval_b'][0].directories] == [b.path] and specs['eval_b'][1] == 'eval'
    assert [d.path for d in specs['eval_b_train'][0].directories] == [b.path] and specs['eval_b_train'][1] == 'eval_train'

    # Shared eval_name merges directories into one eval dataset.
    merged = parse({
        'resolutions': [512], 'eval_size': 10, 'eval_train_size': 10,
        'directory': [{'path': 'a'}, {'path': 'b'}],
    }, dirs).inline_eval_specs()
    assert list(merged.keys()) == ['eval', 'eval_train']
    assert len(merged['eval'][0].directories) == 2
    assert len(merged['eval_train'][0].directories) == 2


@pytest.mark.parametrize('cfg,msg', [
    ({'resolutions': [512], 'eval_size': 10, 'eval_fraction': 0.1, 'directory': [{'path': 'a'}]}, 'cannot both be set'),
    ({'resolutions': [512], 'eval_train_size': 10, 'eval_train_fraction': 0.1, 'directory': [{'path': 'a'}]}, 'cannot both be set'),
    ({'resolutions': [512], 'directory': [{'path': 'a', 'eval_size': 5, 'eval_fraction': 0.1}]}, 'cannot both be set'),
    ({'resolutions': [512], 'eval_size': -1, 'directory': [{'path': 'a'}]}, 'eval_size'),
    ({'resolutions': [512], 'eval_size': True, 'directory': [{'path': 'a'}]}, 'eval_size'),
    ({'resolutions': [512], 'eval_fraction': 1.0, 'directory': [{'path': 'a'}]}, 'eval_fraction'),
    ({'resolutions': [512], 'eval_fraction': -0.1, 'directory': [{'path': 'a'}]}, 'eval_fraction'),
    ({'resolutions': [512], 'eval_train_fraction': 1.1, 'directory': [{'path': 'a'}]}, 'eval_train_fraction'),
    ({'resolutions': [512], 'eval_size': 5, 'eval_resolutions': [1024], 'directory': [{'path': 'a'}]}, 'subset'),
    ({'size_buckets': [[512, 512, 1]], 'eval_size': 5, 'eval_resolutions': [512], 'directory': [{'path': 'a'}]}, 'size_buckets'),
    ({'resolutions': [512], 'eval_size': 5, 'eval_train_size': 5, 'eval_name': 'x', 'eval_train_name': 'x',
      'directory': [{'path': 'a'}]}, 'collide'),
    ({'resolutions': [512], 'directory': [
        {'path': 'a', 'eval_size': 5, 'eval_name': 'foo'},
        {'path': 'b', 'eval_train_size': 5, 'eval_train_name': 'foo'},
    ]}, 'collide'),
    ({'resolutions': [512], 'eval_size': 5, 'eval_name': '  ', 'directory': [{'path': 'a'}]}, 'eval_name'),
    ({'resolutions': [512], 'eval_seed': True, 'directory': [{'path': 'a'}]}, 'eval_seed'),
])
def test_eval_split_validation_errors(dirs, cfg, msg):
    with pytest.raises(ConfigError, match=msg):
        parse(cfg, dirs)
