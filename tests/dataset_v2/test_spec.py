import dataclasses

import pytest
import torch

from dataset_v2.spec import RefSizing, SpecError, validate_spec
from fake_specs import FakeVAE, make_spec
from helpers import cache, ds_config


def test_validate_spec(tmp_path):
    spec = make_spec(str(tmp_path / 'l'), tes=('basic', 'ref', 'res', 'ref_match', 'uncached'))
    validate_spec(spec)
    bad = make_spec(str(tmp_path / 'l'), tes=('ref_match',))
    bad.text_encoders[0].depends_on_resolution = False
    with pytest.raises(SpecError, match='match_target'):
        validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'), tes=('ref',))
    bad.text_encoders[0].ref_sizing = None
    with pytest.raises(SpecError, match='ref_sizing'):
        validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'))
    bad.supports_video = True
    with pytest.raises(SpecError, match='framerate'):
        validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'))
    bad.load_vae = None
    with pytest.raises(SpecError, match='load_vae'):
        validate_spec(bad)
    for name in ('', '.', '..', 'a/b', '.hidden'):
        bad = make_spec(str(tmp_path / 'l'), model_name=name)
        with pytest.raises(SpecError, match='model_name'):
            validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'))
    bad.text_encoders[0] = dataclasses.replace(bad.text_encoders[0], name='../x')
    with pytest.raises(SpecError, match='invalid name'):
        validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'), tes=('basic', 'basic'))
    with pytest.raises(SpecError, match='duplicate'):
        validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'), ref_sizing=RefSizing('match_target', round=8))
    with pytest.raises(SpecError, match='round'):
        validate_spec(bad)
    bad = make_spec(str(tmp_path / 'l'), tes=('ref',))
    bad.text_encoders[0].ref_sizing = RefSizing('own_ar', 64 * 64, round=0)
    with pytest.raises(SpecError, match='round'):
        validate_spec(bad)


def test_ref_sizing_setting(testdata, tmp_path):
    # Directories can only set ref_sizing for a model that supports it. Caching checks this before it does anything.
    ds = ds_config(testdata, {'resolutions': [64]}, [{'path': 'edit/target', 'ref_sizing': 'own_ar'}])
    validate_spec(make_spec(str(tmp_path / 'l'), ref_sizing_configurable=True), [ds])
    with pytest.raises(SpecError, match='ref_sizing'):
        validate_spec(make_spec(str(tmp_path / 'l')), [ds])
    with pytest.raises(SpecError, match='ref_sizing'):
        cache(ds, make_spec(str(tmp_path / 'l')))
    # A model can also have it as its default.
    validate_spec(make_spec(str(tmp_path / 'l'), ref_sizing=RefSizing('own_ar')))


def test_ref_sizing_at_target_resolution():
    from dataset_v2.media import ref_target_size
    sizing = RefSizing('own_ar')    # own aspect ratio, the target's area
    assert ref_target_size(832, 1216, sizing, (1216, 832), 16, 16) == (832, 1216)
    assert ref_target_size(500, 500, sizing, (1216, 832), 16, 16) == (1008, 1008)
    assert ref_target_size(1216, 832, sizing, (608, 416), 16, 16) == (608, 416)


def test_ref_sizing_round():
    from dataset_v2.media import ref_target_size
    # Own aspect ratio at the area, each side rounded to the spec's multiples, or to round if set.
    assert ref_target_size(300, 200, RefSizing('own_ar', 1024 * 1024), None, 16, 16) == (1248, 832)
    assert ref_target_size(300, 200, RefSizing('own_ar', 1024 * 1024, round=1), None, 16, 16) == (1254, 836)
    assert ref_target_size(300, 200, RefSizing('own_ar', 1024 * 1024, round=8), None, 16, 16) == (1256, 840)
    # The key (part of cache keys) is unchanged without round.
    assert RefSizing('own_ar', 64).key() == ('own_ar', 64)
    assert RefSizing('own_ar', 64, round=8).key() == ('own_ar', 64, 8)


class MaskVAE(FakeVAE):
    def encode(self, batch):
        out = super().encode(batch)
        out['mask'] = out['latents']
        return out


def test_reserved_key_in_model_output(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'l'))
    vae = MaskVAE(str(tmp_path / 'l'))
    spec.encode_latents = vae.encode
    ds = ds_config(testdata, {'resolutions': [64]}, [{'path': 'edit/target'}])
    with pytest.raises(ValueError, match="reserved key 'mask'"):
        cache(ds, spec)


def test_te_key_collision(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'l'))
    spec2 = make_spec(str(tmp_path / 'l'), te_salt='x')
    te = spec2.text_encoders[0]
    spec.text_encoders.append(dataclasses.replace(te, name='te2'))   # same output keys as te0
    ds = ds_config(testdata, {'resolutions': [64]}, [{'path': 'edit/target'}])
    with pytest.raises(ValueError, match='collides'):
        cache(ds, spec)


class _Unpicklable:
    """Stands in for a model pipeline that can't (or shouldn't) be pickled into dataset workers."""
    def __reduce__(self):
        raise AssertionError('the model object was pickled')

    def encode(self, batch):
        return {}

    def load(self, device):
        pass

    def unload(self):
        pass


def test_without_callables_pickles_no_model(tmp_path):
    import pickle
    from dataset_v2.spec import te_without_callables, without_callables
    m = _Unpicklable()
    spec = make_spec(str(tmp_path / 'l'), tes=('basic', 'ref'))
    spec = dataclasses.replace(spec, encode_latents=m.encode, load_vae=m.load, unload_vae=m.unload,
                               text_encoders=[dataclasses.replace(te, encode=m.encode, load=m.load, unload=m.unload)
                                              for te in spec.text_encoders])
    with pytest.raises(AssertionError, match='pickled'):
        pickle.dumps(spec)
    w = pickle.loads(pickle.dumps(without_callables(spec)))
    assert not w.is_pixel_space and w.rounding == spec.rounding and w.ref_sizing == spec.ref_sizing
    assert [(te.name, te.fingerprint, te.ref_sizing) for te in w.text_encoders] == \
        [(te.name, te.fingerprint, te.ref_sizing) for te in spec.text_encoders]
    with pytest.raises(RuntimeError, match='worker'):
        w.encode_latents(None)
    pickle.dumps(te_without_callables(spec.text_encoders[1]))
    assert without_callables(dataclasses.replace(spec, encode_latents=None, load_vae=None, unload_vae=None)).is_pixel_space
