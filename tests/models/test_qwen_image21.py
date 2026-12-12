"""Qwen-Image 2.1: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import qwen_image21  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


class TestQwenImage21(ComfyImageModelTests):
    pipeline_class = qwen_image21.QwenImage21Pipeline
    model_type = 'qwen_image21'
    text_encoder_type = 'qwen_image'
    latent_channels = 64
    spatial_compression = 16
    latent_h, latent_w = 4, 3
    text_dim = TEXT_DIM

    def init_random_diffusion_model(self, model):
        # Head size 128 = sum(axes_dims_rope) (16 + 56 + 56).
        model.init_random_diffusion_model(num_layers=2, num_attention_heads=2, attention_head_dim=128,
                                          context_in_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(dim=16, dec_dim=16)
        # Qwen3-VL-8B. head_dim (128) is fixed: its rotary part must match rope_dims.
        model.init_random_text_encoder(
            vision_config={'hidden_size': 32, 'intermediate_size': 64, 'depth': 1, 'deepstack_visual_indexes': [0]},
            hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1,
        )
