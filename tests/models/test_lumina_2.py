"""Lumina 2: the shared image model tests (image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)
# The Lumina 2 code imports it (README: optional dependency).
pytest.importorskip('flash_attn', reason='Lumina 2 needs flash-attn')

from models import lumina_2  # noqa: E402
from tests.models.image_model_tests import NOT_LOADED, ImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


class TestLumina2(ImageModelTests):
    pipeline_class = lumina_2.Lumina2Pipeline
    model_type = 'lumina_2'
    latent_channels = 16
    spatial_compression = 8
    text_dim = TEXT_DIM
    text_embeds_key, text_mask_key = 'prompt_embeds', 'prompt_masks'
    float32_vae = True   # loaded without a dtype, like the legacy code
    text_seq_len = 256   # the text encoder pads every caption to 256 tokens
    # FinalLayer keeps it only so saved models have the key ComfyUI expects; NextDiT never uses it.
    unused_params = {'norm_final.weight'}

    def model_config(self):
        return {'transformer_path': NOT_LOADED, 'vae_path': NOT_LOADED, 'llm_path': NOT_LOADED}

    def init_random_diffusion_model(self, model):
        # Head size dim / n_heads = sum(axes_dims).
        model.init_random_diffusion_model(dim=96, n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=1,
                                          axes_dims=[16, 16, 16], cap_feat_dim=TEXT_DIM, multiple_of=32)

    def init_random_encoders(self, model):
        model.init_random_vae(block_out_channels=[32, 32, 32, 32])
        # Gemma 2 2B. Uses the second-to-last hidden state.
        model.init_random_text_encoder(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=3,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=32)

    def encoders_loaded(self, model):
        return model._vae is not None or model._text_encoder is not None

    def encoder_modules(self, model):
        return [model.vae, model.text_encoder]
