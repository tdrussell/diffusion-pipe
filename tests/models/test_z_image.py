"""Z-Image: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import z_image  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


class TestZImage(ComfyImageModelTests):
    pipeline_class = z_image.ZImagePipeline
    model_type = 'z_image'
    text_encoder_type = 'lumina2'
    latent_channels = 16
    spatial_compression = 8
    text_dim = TEXT_DIM
    # Pads captions to a multiple of 32 tokens, which ZImagePipeline disables (shapes must not vary between
    # micro-batches for pipeline parallelism).
    unused_params = {'cap_pad_token'}
    # Image positions start after the padded caption length (DATASET_V2_MIGRATION.md, Z-Image).
    known_text_padding_deviation = 'image positions start after the longest caption of the micro-batch'

    def init_random_diffusion_model(self, model):
        # ComfyUI's Z-Image final layer needs dim >= 256. Head size dim / n_heads = sum(axes_dims) = 128.
        model.init_random_diffusion_model(dim=256, n_layers=2, n_heads=2, n_kv_heads=2, cap_feat_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(decoder_ch=32)
        # Qwen3-4B. Z-Image uses the second-to-last hidden state, and ComfyUI wants more than 2 layers for that.
        # head_dim (128) is fixed.
        model.init_random_text_encoder(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=3,
                                       num_attention_heads=2, num_key_value_heads=1)
