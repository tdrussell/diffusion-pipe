"""caption_fn: captions built at training time by a user function (dataset_v2/caption_fn.py)."""
import pytest

from dataset_v2.config import BatchConfig, ConfigError
from dataset_v2.training_dataset import DataLoaderWrapper, TrainingDataset
from fake_specs import make_spec
from helpers import cache, ds_config, make_synthetic

TOP = {'resolutions': [32], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}

FN_FILE = '''
import json

def build(caption, extra, rng, sep=' | ', tag='x'):
    return sep.join([caption, f"dir={extra.get('dir')}", f"idx={extra.get('idx')}", tag, str(int(rng.integers(1 << 30)))])

def not_a_string(caption, extra, rng):
    return 1
'''


@pytest.fixture(scope='module')
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp('capfn')
    # Metadata file with extra columns idx and dir (written when captions_per > 1).
    make_synthetic(str(root), 'A', 12, sizes=((64, 64),), captions_per=2)
    (root / 'fns.py').write_text(FN_FILE)
    spec = make_spec(str(root / 'calls'), tes=('uncached',))
    cfgs = [ds_config(root, {**TOP, **top}, [{'path': 'A', 'metadata_file': 'meta.jsonl'}])
            for top in ({}, {'caption_dropout': 0.5})]     # dropout changes the plan
    cache(cfgs, spec)
    return root, spec


def make_ds(synth, tmp_path, top=None, spec=None, bs=2, **kw):
    root, spec0 = synth
    cfg = ds_config(root, {**TOP, **(top or {})}, [{'path': 'A', 'metadata_file': 'meta.jsonl'}])
    return TrainingDataset(cfg, spec or spec0, BatchConfig(bs, None, 1, 1), iteration_order_dir=str(tmp_path / 'o'), **kw)


def test_config_resolves_and_validates(synth):
    root, _ = synth
    cfg = ds_config(root, {**TOP, 'caption_fn': 'fns.py:build', 'caption_fn_args': {'tag': 'y'}}, [{'path': 'A'}])
    d = cfg.directories[0]
    assert d.caption_fn == f'{root / "fns.py"}:build' and d.caption_fn_args == {'tag': 'y'}
    d = ds_config(root, {**TOP, 'caption_fn': 'some.module:fn'}, [{'path': 'A'}]).directories[0]
    assert d.caption_fn == 'some.module:fn'
    # Per-directory override.
    d = ds_config(root, TOP, [{'path': 'A', 'caption_fn': 'fns.py:build'}]).directories[0]
    assert d.caption_fn.endswith('fns.py:build')
    for bad, match in [({'caption_fn': 'nocolon'}, 'module:function'), ({'caption_fn': 'mod:not-an-id'}, 'module:function'),
                       ({'caption_fn': 'missing.py:build'}, 'does not exist'),
                       ({'caption_fn_args': {'a': 1}}, 'caption_fn is not'),
                       ({'caption_fn': 'fns.py:build', 'caption_fn_args': 3}, 'must be a table')]:
        with pytest.raises(ConfigError, match=match):
            ds_config(root, {**TOP, **bad}, [{'path': 'A'}])


def test_captions_built_per_draw(synth, tmp_path):
    plain = make_ds(synth, tmp_path)
    t = make_ds(synth, tmp_path, top={'caption_fn': 'fns.py:build', 'caption_fn_args': {'tag': 'y'}})
    assert len(t) == len(plain)
    seen = {}
    for s in range(len(t)):
        [b], [b0] = t[s], plain[s]
        assert t[s][0]['caption'] == b['caption']                     # deterministic
        for c, c0, extra_dir, extra_idx in zip(b['caption'], b0['caption'], b['extra']['dir'], b['extra']['idx']):
            cap, d, i, tag, r = c.split(' | ')
            assert cap == c0 and d == f'dir={extra_dir}' and i == f'idx={extra_idx}' and tag == 'y'
            seen.setdefault(cap, set()).add(r)
    assert len(seen) == 24                                            # 12 images x 2 captions, one example each
    # The same example gets a fresh draw when it comes up again (later epochs).
    n = len(t)
    for s in range(n, 3 * n):
        for c in t[s][0]['caption']:
            cap, *_, r = c.split(' | ')
            seen[cap].add(r)
    assert all(len(v) == 3 for v in seen.values())


def test_dropout_skips_fn(synth, tmp_path):
    t = make_ds(synth, tmp_path, top={'caption_fn': 'fns.py:build', 'caption_dropout': 0.5})
    caps = [c for s in range(4 * len(t)) for c in t[s][0]['caption']]
    assert '' in caps and all(c == '' or ' | ' in c for c in caps)


def test_module_form_and_workers(synth, tmp_path, monkeypatch):
    root, _ = synth
    monkeypatch.syspath_prepend(str(root))
    t = make_ds(synth, tmp_path, top={'caption_fn': 'fns:build'})
    w = DataLoaderWrapper(t, num_workers=2)
    got = [next(w)['caption'] for _ in range(len(t))]
    assert got == [t[s][0]['caption'] for s in range(len(t))]        # workers build the same captions


def test_errors(synth, tmp_path):
    root, _ = synth
    with pytest.raises(ValueError, match='caches the embeddings'):
        make_ds(synth, tmp_path, top={'caption_fn': 'fns.py:build'}, spec=make_spec(str(root / 'calls2')))
    with pytest.raises(ValueError, match='no_such_module'):
        make_ds(synth, tmp_path, top={'caption_fn': 'no_such_module:build'})
    with pytest.raises(ValueError, match='no function'):
        make_ds(synth, tmp_path, top={'caption_fn': 'fns.py:nope'})
    t = make_ds(synth, tmp_path, top={'caption_fn': 'fns.py:not_a_string'})
    with pytest.raises(TypeError, match='not str'):
        t[0]
