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

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

import safetensors.torch  # noqa: E402

from models import flux2  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests, ComfyModelHooks  # noqa: E402
from tests.models.image_model_tests import DiffusionModelTests, EncoderTests, ReferenceTests  # noqa: E402
from tests.models.test_ernie_image import byte_level_tekken_vocab  # noqa: E402
from tests.models.training_step import check_pipeline_stage_boundaries, run_forward, run_micro_batch  # noqa: E402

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


class Flux2Hooks(ComfyModelHooks):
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

    def check_full_model(self, model, saved):
        # Loads strictly into ComfyUI's model of the same size.
        import comfy.ldm.flux.model
        import comfy.ops
        params = {'in_channels': 128, 'out_channels': 128, 'vec_in_dim': None, 'mlp_ratio': 3.0, 'theta': 2000,
                  'patch_size': 1, 'qkv_bias': False, 'guidance_embed': model.is_32b, 'txt_ids_dims': [3],
                  'global_modulation': True, 'mlp_silu_act': True, 'ops_bias': False, **TINY_UNET}
        comfy_model = comfy.ldm.flux.model.Flux(**params, operations=comfy.ops.disable_weight_init)
        comfy_model.load_state_dict(saved, strict=True)


class TestFlux2Dev(Flux2Hooks, ComfyImageModelTests, ReferenceTests):
    model_dim = 6144

    def init_random_text_encoder(self, model):
        # Mistral-3-Small-24B; Flux2 stacks its layers 10, 20 and 30. head_dim (128) is fixed.
        model.init_random_text_encoder(byte_level_tekken_vocab(), hidden_size=TEXT_DIM, intermediate_size=128,
                                       num_hidden_layers=31, num_attention_heads=2, num_key_value_heads=1)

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

    @pytest.mark.parametrize('ref_sizing', [None, 'own_ar'])
    def test_dataset_path_with_references(self, tmp_path, ref_sizing):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        micro_batch = self.load_reference_dataset(model, tmp_path, **({'ref_sizing': ref_sizing} if ref_sizing else {}))
        (x, _, _, _, key_mask, *refs), _ = micro_batch
        assert len(refs) == 1
        if ref_sizing is None:
            assert refs[0].shape == x.shape     # resized to the target
        else:
            # Their own aspect ratios at the area of the target (96x48): 64x80 and 64x64 pixels, 16x16 per token, the
            # smaller padded.
            assert refs[0].shape[-2:] == (5, 4)
            assert sorted(key_mask[:, -20:].sum(1).tolist()) == [16, 20]
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'


class TestFlux2Klein4B(Flux2Hooks, DiffusionModelTests, EncoderTests):
    """Another text encoder, and no guidance embedding."""
    model_dim = 3072
    matrix_optimizer_exclude_optional = ('guidance_in',)

    def init_random_text_encoder(self, model):
        # Qwen3-4B; Flux2 stacks its layers 9, 18 and 27. head_dim (128) is fixed.
        model.init_random_text_encoder(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=28,
                                       num_attention_heads=2, num_key_value_heads=1)

    @torch.no_grad()
    def test_klein_text_is_512_tokens(self):
        # ComfyUI's Klein tokenizer pads prompts to 512 tokens, and the DiT sees those: they are the caption's tokens.
        model = self.make_model('lora', with_encoders=True)
        out = model.get_call_text_encoder_fn(model.get_text_encoders()[0])(['a cat'], [False])
        assert out['text_embeds_0'].shape[1] == 512 and out['attention_mask_0'].all()


@pytest.mark.parametrize('model_dim, expected', [
    (6144, ('flux2', 'mistral3_24b', True)),
    (3072, ('flux2_klein_4b', 'qwen3_4b', False)),
    (4096, ('flux2_klein_9b', 'qwen3_8b', False)),
])
def test_variant(model_dim, expected):
    model = flux2.Flux2Pipeline({'model': {
        'type': 'flux2', 'dtype': torch.bfloat16, 'diffusion_model': weights_stub(model_dim), 'vae': '/x',
        'text_encoders': [{'path': '/x', 'type': 'flux2'}],
    }})
    assert (model.name, model.text_encoder_name, model.is_32b) == expected
