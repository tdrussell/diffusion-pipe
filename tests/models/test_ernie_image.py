"""Ernie-Image: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import base64
import json

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import ernie_image  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


def byte_level_tekken_vocab():
    """A Mistral tekken tokenizer vocabulary with just the 256 single bytes (no merges), in place of the one the real
    text encoder file contains. Same layout as the real one: 1000 special token ids first."""
    num_special = 1000
    special = {0: '<unk>', 1: '<s>', 2: '</s>', 11: '<pad>'}
    return json.dumps({
        'config': {'default_num_special_tokens': num_special, 'default_vocab_size': num_special + 256},
        'vocab': [{'rank': b, 'token_bytes': base64.b64encode(bytes([b])).decode()} for b in range(256)],
        'special_tokens': [{'rank': r, 'token_str': special.get(r, f'<SPECIAL_{r}>')} for r in range(num_special)],
    })


class TestErnieImage(ComfyImageModelTests):
    pipeline_class = ernie_image.ErnieImagePipeline
    model_type = 'ernie_image'
    text_encoder_type = 'flux2'
    latent_channels = 128   # Flux2 VAE: 32 channels, patchified 2x2
    spatial_compression = 16
    latent_h, latent_w = 4, 3
    text_dim = TEXT_DIM

    def init_random_diffusion_model(self, model):
        # Head size hidden_size / num_attention_heads = sum(rope_axes_dim) = 128.
        model.init_random_diffusion_model(hidden_size=256, num_attention_heads=2, num_layers=2, ffn_hidden_size=128,
                                          text_in_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(decoder_ch=32)
        # Ministral-3-3B. Uses the second-to-last hidden state, and ComfyUI wants more than 2 layers for that.
        # head_dim (128) is fixed.
        model.init_random_text_encoder(byte_level_tekken_vocab(), hidden_size=TEXT_DIM, intermediate_size=128,
                                       num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1)
