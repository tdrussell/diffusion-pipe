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
