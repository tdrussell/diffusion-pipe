"""Krea 2: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models. An image
model with a video VAE: latents have a frame axis of size 1."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import krea2  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TE_HIDDEN = 64
TEXT_DIM = 12 * TE_HIDDEN   # the text encoder stacks 12 layers' hidden states


class TestKrea2(ComfyImageModelTests):
    pipeline_class = krea2.Krea2Pipeline
    model_type = 'krea2'
    text_encoder_type = 'krea2'
    latent_channels = 16
    spatial_compression = 8
    latent_frames = 1
    text_dim = TEXT_DIM
    # Its tiny random text fusion has large activations (outputs ~7): the largest difference is ~0.13 with the padding
    # masked, ~1.4 without.
    padding_atol = 0.3

    def init_random_diffusion_model(self, model):
        # Head size features / heads = 128.
        model.init_random_diffusion_model(features=256, heads=2, kvheads=1, layers=2, txtdim=TE_HIDDEN, txtheads=2,
                                          txtkvheads=2)

    def init_random_encoders(self, model):
        model.init_random_vae(dim=16)
        # Qwen3-VL-4B. Taps 12 layers up to the 35th, so all 36 layers. head_dim (128) is fixed: its rotary part must
        # match rope_dims.
        model.init_random_text_encoder(
            vision_config={'hidden_size': 32, 'intermediate_size': 64, 'depth': 1, 'deepstack_visual_indexes': [0]},
            hidden_size=TE_HIDDEN, intermediate_size=128, num_hidden_layers=36, num_attention_heads=2,
            num_key_value_heads=1,
        )
