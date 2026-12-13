"""MOSS-Image: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import moss_image  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


class TestMossImage(ComfyImageModelTests):
    pipeline_class = moss_image.MossImagePipeline
    model_type = 'moss_image'
    text_encoder_type = 'moss_image'
    latent_channels = 128   # Flux2 VAE: 32 channels, patchified 2x2
    spatial_compression = 16
    latent_h, latent_w = 4, 3
    text_dim = TEXT_DIM
    # bfloat16 rounding differs between sequence lengths: one element of 1536 differs by ~0.027.
    padding_atol = 4e-2

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(dim=128, ffn_dim=128, num_heads=2, num_layers=2, text_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(decoder_ch=32)
        # Qwen3.5-9B: every 4th layer full attention, the others linear attention (DeltaNet). The full attention
        # head_dim (256) is fixed: its rotary part must match mrope_section.
        model.init_random_text_encoder(
            vision_config={'hidden_size': 32, 'num_heads': 2, 'intermediate_size': 64, 'depth': 1},
            hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=4,
            layer_types=['linear_attention'] * 3 + ['full_attention'],
            num_attention_heads=2, num_key_value_heads=1,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
        )
