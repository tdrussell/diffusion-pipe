"""Flux 2 (Dev and Klein): the shared tests for ComfyUI models (comfy_image_model_tests.py), plus text as ComfyUI gives
it to the DiT and reference images (edit training). Tiny random models.

The variant is detected from the diffusion model file's hidden size (in the pipeline's constructor, which never loads
weights), so each variant gets a stub file with just that tensor's shape; init_random_diffusion_model builds a tiny
model with random weights.
"""

import atexit
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

import safetensors.torch  # noqa: E402

from dataset_v2.media import SourceMedia  # noqa: E402
from dataset_v2.spec import LatentEncodeBatch  # noqa: E402
from models import flux2  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from tests.models.dataset_path import cache_and_load, write_image_dataset  # noqa: E402
from tests.models.legacy_differential import _FileReader  # noqa: E402
from tests.models.test_ernie_image import byte_level_tekken_vocab  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    check_pipeline_stage_boundaries, run_forward, run_micro_batch, run_training_step,
)

pytestmark = pytest.mark.gpu

TEXT_DIM = 64
# Head size hidden_size / num_heads = sum(axes_dim). Flux2 stacks three of the text encoder's layers.
TINY_UNET = dict(hidden_size=128, num_heads=2, axes_dim=[16, 16, 16, 16], depth=2, depth_single_blocks=2,
                 context_in_dim=3 * TEXT_DIM)

_STUB_DIR = Path(tempfile.mkdtemp(prefix='flux2_test_'))
atexit.register(shutil.rmtree, _STUB_DIR, ignore_errors=True)


def weights_stub(model_dim):
    """A diffusion model file with only img_in.weight, of the variant's hidden size: what variant detection reads."""
    path = _STUB_DIR / f'{model_dim}.safetensors'
    if not path.exists():
        safetensors.torch.save_file({'img_in.weight': torch.zeros(model_dim, 1)}, path)
    return str(path)


class Flux2Tests(ComfyImageModelTests):
    pipeline_class = flux2.Flux2Pipeline
    model_type = 'flux2'
    text_encoder_type = 'flux2'
    model_dim = None
    latent_channels = 128   # Flux2 VAE: 32 channels, patchified 2x2
    spatial_compression = 16
    latent_h, latent_w = 4, 3
    text_dim = 3 * TEXT_DIM   # cached embeddings: three of the text encoder's layers, stacked
    # bfloat16 rounding with a different sequence length: up to ~0.025 (outputs ~4).
    padding_atol = 4e-2

    def model_config(self):
        return {**super().model_config(), 'diffusion_model': weights_stub(self.model_dim)}

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**TINY_UNET)

    def init_random_text_encoder(self, model):
        raise NotImplementedError()

    def init_random_encoders(self, model):
        model.init_random_vae(decoder_ch=32)
        self.init_random_text_encoder(model)

    # ---------------------------------------------------------------- text

    def test_text_longer_than_512_tokens(self):
        # Captions of more than 512 tokens: ComfyUI keeps them whole. In a micro-batch, a shorter one is padded to the
        # longest at the end, masked: its prediction is the one it gets alone.
        torch.manual_seed(0)
        model = self.make_model('lora')
        padded = self.make_batch(with_mask=False, lengths=(520, 600))
        n = 520
        unpadded = {**padded, 'text_embeds_0': [t[:n] for t in padded['text_embeds_0']],
                    'attention_mask_0': [m[:n] for m in padded['attention_mask_0']]}
        (_, _, txt, _, key_mask), _ = model.prepare_inputs(padded)
        assert txt.shape[1] == 600 and key_mask[0].sum() == key_mask.shape[1] - 80
        outputs = []
        for batch in (padded, unpadded):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)
        check_pipeline_stage_boundaries(model, padded)

    def test_short_text_padded_to_512_in_front(self):
        # As ComfyUI's Flux2.extra_conds: zeros before the caption's tokens, up to 512.
        model = self.make_model('lora')
        batch = self.make_batch(with_mask=False, lengths=(5, 40))
        (_, _, txt, _, key_mask), _ = model.prepare_inputs(batch)
        assert txt.shape[1] == 512 and key_mask.shape[1] == 0
        assert (txt[0, :507] == 0).all() and torch.equal(txt[0, 507:], batch['text_embeds_0'][0])

    # ---------------------------------------------------------------- reference images (edit training)

    def make_batch_with_refs(self, num_refs, with_mask=True):
        """A cached batch whose items have num_refs reference latents each (control_path; resized to the target)."""
        batch = self.make_batch(with_mask)
        shape = (self.latent_channels, self.latent_h, self.latent_w)
        batch['ref_latents'] = [[torch.randn(shape) for _ in range(num_refs)] for _ in batch['caption']]
        return batch

    @pytest.mark.parametrize('num_refs', [1, 2])
    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step_with_references(self, adapter, num_refs):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        loss = run_training_step(model, self.make_batch_with_refs(num_refs))
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)

    def test_pipeline_stage_boundaries_with_references(self):
        torch.manual_seed(0)
        check_pipeline_stage_boundaries(self.make_model('lora'), self.make_batch_with_refs(2))

    def test_legacy_control_latents(self):
        # The legacy dataset code caches one reference per item as control_latents, stacked: the same inputs.
        model = self.make_model('lora')
        batch = self.make_batch_with_refs(1)
        legacy = {k: v for k, v in batch.items() if k != 'ref_latents'}
        legacy['control_latents'] = torch.stack([refs[0] for refs in batch['ref_latents']])
        outputs = []
        for b in (batch, legacy):
            torch.manual_seed(1)
            features, label = model.prepare_inputs(b)
            outputs.append([t for t in (*features, *label) if t is not None])
        for a, b in zip(*outputs, strict=True):
            assert torch.equal(a.cpu(), b.cpu())

    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step_with_different_reference_counts(self, adapter):
        # Directories with and without control_path share buckets, so a micro-batch can mix them.
        torch.manual_seed(0)
        model = self.make_model(adapter)
        batch = self.make_batch_with_refs(2)
        batch['ref_latents'][1] = batch['ref_latents'][1][:1]
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)
        check_pipeline_stage_boundaries(model, batch)

    @torch.no_grad()
    @pytest.mark.parametrize('other_refs', [1, 2])
    def test_missing_references_are_invisible(self, other_refs):
        # An item without references gives the same prediction whether or not another item of its micro-batch has
        # references (padded for it, and masked), as it does alone at inference.
        torch.manual_seed(0)
        model = self.make_model('lora')
        without = self.make_batch_with_refs(0)
        mixed = self.make_batch_with_refs(other_refs)
        mixed = {**without, 'ref_latents': [[], mixed['ref_latents'][1]]}
        outputs = []
        for batch in (without, mixed):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    @torch.no_grad()
    def test_v2_reference_encoding_matches_legacy(self, tmp_path):
        # The legacy code preprocessed a control image like the target (to the target size) and passed it to the VAE
        # function as a second tensor; dataset_v2 resizes it with RefSizing('match_target') and the spec encodes it.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        target = (self.latent_w * self.spatial_compression, self.latent_h * self.spatial_compression, 1)
        rng = np.random.default_rng(0)
        images, controls = [], []
        for i, ((w, h), (cw, ch)) in enumerate([((100, 70), (50, 90)), ((60, 90), (64, 48))]):
            images.append(tmp_path / f'img{i}.png')
            controls.append(tmp_path / f'ctrl{i}.png')
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(images[-1])
            Image.fromarray(rng.integers(0, 256, (ch, cw, 3), dtype=np.uint8)).save(controls[-1])

        preprocess = model.get_preprocess_media_file_fn()
        legacy_pixels, legacy_controls = [
            torch.stack([preprocess((None, str(path)), None, size_bucket=target)[0][0] for path in paths])
            for paths in (images, controls)]
        spec = model.get_dataset_spec()
        v2_pixels, v2_refs = [], []
        for image, control in zip(images, controls):
            media = SourceMedia(SimpleNamespace(path=str(image), media_type=0, mask=None, refs=[str(control)]),
                                _FileReader())
            v2_pixels.append(media.render(target)[0])
            v2_refs.append([r.cuda() for r in media.refs(spec.ref_sizing, target[:2], spec.round_w, spec.round_h)])
        assert torch.equal(torch.stack([refs[0] for refs in v2_refs]).float().squeeze(2).cpu() / 255, legacy_controls)

        spec.load_vae('cuda')
        legacy = model.get_call_vae_fn(model.get_vae())(legacy_pixels, legacy_controls)
        v2 = spec.encode_latents(LatentEncodeBatch(torch.stack(v2_pixels).cuda(), [None, None], v2_refs, [False] * 2))
        assert torch.equal(v2['latents'], legacy['latents'])
        assert all(len(refs) == 1 for refs in v2['ref_latents'])
        assert torch.equal(torch.stack([refs[0] for refs in v2['ref_latents']]), legacy['control_latents'])

    def test_dataset_path_with_references(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], ['a cat', 'a dog'])
        controls = tmp_path / 'data' / 'controls'
        controls.mkdir()
        rng = np.random.default_rng(1)
        for i, (w, h) in enumerate([(50, 70), (64, 64)]):   # other sizes and aspect ratios than the targets
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(controls / f'img{i}.png')
        directory['control_path'] = str(controls)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}

        loader = cache_and_load(model, tmp_path, top, directory, micro_batch_size=2, gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (x, _, _, _, _, *refs), _ = micro_batch
        assert len(refs) == 1 and refs[0].shape == x.shape   # one reference, resized to the target
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_full_model_loads_in_comfyui(self, tmp_path):
        # The saved full model (ComfyUI's parameter names, no prefix) loads strictly into ComfyUI's model of the same
        # size.
        import comfy.ldm.flux.model
        import comfy.ops
        from tests.models.saving import save_full_model
        torch.manual_seed(0)
        model = self.make_model('full')
        _, state_dict, _ = save_full_model(model, tmp_path)
        params = {'in_channels': 128, 'out_channels': 128, 'vec_in_dim': None, 'mlp_ratio': 3.0, 'theta': 2000,
                  'patch_size': 1, 'qkv_bias': False, 'guidance_embed': model.is_32b, 'txt_ids_dims': [3],
                  'global_modulation': True, 'mlp_silu_act': True, 'ops_bias': False, **TINY_UNET}
        comfy_model = comfy.ldm.flux.model.Flux(**params, operations=comfy.ops.disable_weight_init)
        comfy_model.load_state_dict(state_dict, strict=True)


class TestFlux2Klein4B(Flux2Tests):
    model_dim = 3072

    def init_random_text_encoder(self, model):
        # Qwen3-4B; Flux2 stacks its layers 9, 18 and 27. head_dim (128) is fixed.
        model.init_random_text_encoder(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=28,
                                       num_attention_heads=2, num_key_value_heads=1)

    def captions_lengths_known(self):
        # Every short caption is 512 tokens (see test_klein_text_is_512_tokens), so they look the same length.
        return False

    def test_variant(self):
        model = self.pipeline_class(self.make_config('lora'))
        assert (model.name, model.text_encoder_name, model.is_32b) == ('flux2_klein_4b', 'qwen3_4b', False)

    @torch.no_grad()
    def test_klein_text_is_512_tokens(self):
        # ComfyUI's Klein tokenizer pads prompts to 512 tokens, and the DiT sees those: they are the caption's tokens.
        model = self.make_model('lora', with_encoders=True)
        out = model.get_call_text_encoder_fn(model.get_text_encoders()[0])(['a cat'], [False])
        assert out['text_embeds_0'].shape[1] == 512 and out['attention_mask_0'].all()


class TestFlux2Dev(Flux2Tests):
    model_dim = 6144

    def init_random_text_encoder(self, model):
        # Mistral-3-Small-24B; Flux2 stacks its layers 10, 20 and 30. head_dim (128) is fixed.
        model.init_random_text_encoder(byte_level_tekken_vocab(), hidden_size=TEXT_DIM, intermediate_size=128,
                                       num_hidden_layers=31, num_attention_heads=2, num_key_value_heads=1)

    def test_variant(self):
        model = self.pipeline_class(self.make_config('lora'))
        assert (model.name, model.text_encoder_name, model.is_32b) == ('flux2', 'mistral3_24b', True)


def test_klein_9b_variant():
    config = {'model': {'type': 'flux2', 'dtype': torch.bfloat16, 'diffusion_model': weights_stub(4096),
                        'vae': '/x', 'text_encoders': [{'path': '/x', 'type': 'flux2'}]}}
    model = flux2.Flux2Pipeline(config)
    assert (model.name, model.text_encoder_name) == ('flux2_klein_9b', 'qwen3_8b')
