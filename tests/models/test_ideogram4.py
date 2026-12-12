"""Ideogram 4: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import ideogram4  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TE_HIDDEN = 64
TEXT_DIM = 13 * TE_HIDDEN   # the text encoder concatenates 13 layers' hidden states


class TestIdeogram4(ComfyImageModelTests):
    pipeline_class = ideogram4.Ideogram4Pipeline
    model_type = 'ideogram4'
    text_encoder_type = 'ideogram4'
    latent_channels = 128   # Flux2 VAE: 32 channels, patchified 2x2
    spatial_compression = 16
    latent_h, latent_w = 4, 3
    text_dim = TEXT_DIM

    def init_random_diffusion_model(self, model):
        # Head size 128 = 2 * sum(mrope_section) (24 + 20 + 20).
        model.init_random_diffusion_model(num_layers=2, num_attention_heads=2, attention_head_dim=128,
                                          intermediate_size=128, adaln_dim=64, llm_features_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(decoder_ch=32)
        # Qwen3-8B. Taps 13 layers up to the 36th, so all 36 layers. head_dim (128) is fixed.
        model.init_random_text_encoder(hidden_size=TE_HIDDEN, intermediate_size=128, num_hidden_layers=36,
                                       num_attention_heads=2, num_key_value_heads=1)
