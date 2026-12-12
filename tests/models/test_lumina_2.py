"""Lumina 2: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import lumina_2  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64
# A SentencePiece model in the repo, in place of Gemma's (stored in its weight file).
SPIECE_MODEL = 'configs/auraflow/tokenizer/tokenizer.model'


class TestLumina2(ComfyImageModelTests):
    pipeline_class = lumina_2.Lumina2Pipeline
    model_type = 'lumina_2'
    text_encoder_type = 'lumina2'
    latent_channels = 16
    spatial_compression = 8
    text_dim = TEXT_DIM

    def init_random_diffusion_model(self, model):
        # Head size dim / n_heads = sum(axes_dims).
        model.init_random_diffusion_model(dim=96, n_layers=2, n_refiner_layers=1, n_heads=2, n_kv_heads=1,
                                          axes_dims=[16, 16, 16], cap_feat_dim=TEXT_DIM, multiple_of=32)

    def init_random_encoders(self, model):
        model.init_random_vae(decoder_ch=32)
        # Gemma 2 2B. Uses the second-to-last hidden state, and ComfyUI wants more than 2 layers for that. head_dim
        # (256) is fixed.
        model.init_random_text_encoder(SPIECE_MODEL, vocab_size=32128, hidden_size=TEXT_DIM, intermediate_size=128,
                                       num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1)

    def test_removed_config_keys_rejected(self):
        config = self.make_config('lora')
        config['model'].update(transformer_path='/x.safetensors', llm_path='/y.safetensors')
        with pytest.raises(ValueError, match='transformer_path with diffusion_model; llm_path with text_encoders'):
            self.pipeline_class(config)
