import warnings

import pytest

from dataset_v2.config import (BatchConfig, ConfigError, parse_dataset_config, parse_training_config,
                               cache_dir_for, with_eval_overrides)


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
    assert d.mode == 'free'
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


def test_explicit_ar_buckets(dirs):
    ds = parse({'resolutions': [512], 'ar_buckets': [1.0, 1.5, [832, 1216]], 'directory': [{'path': 'a'}]}, dirs)
    assert ds.directories[0].ars == (round(832 / 1216, 3), 1.0, 1.5)


@pytest.mark.parametrize('cfg,msg', [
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


@pytest.mark.parametrize('key', ['uncond_fraction', 'map_num_proc', 'video_clip_mode'])
def test_training_config_legacy_keys(key):
    with pytest.raises(ConfigError, match=key):
        parse_training_config({'dataset': '/x.toml', key: 1})
