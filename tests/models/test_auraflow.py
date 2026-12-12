"""AuraFlow: the shared image model tests (image_model_tests.py), with tiny random models."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import auraflow  # noqa: E402
from tests.models.image_model_tests import NOT_LOADED, ImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64
MAX_SEQUENCE_LENGTH = 64


class TestAuraFlow(ImageModelTests):
    pipeline_class = auraflow.AuraFlowPipeline
    model_type = 'auraflow'
    latent_channels = 4
    spatial_compression = 8
    text_dim = TEXT_DIM
    # Every caption is padded to max_sequence_length with zeroed embeddings, and the model has no text mask: the
    # padding is part of the input, as in ComfyUI inference.
    text_embeds_key, text_mask_key = 'prompt_embeds', None
    text_seq_len = MAX_SEQUENCE_LENGTH
    text_padding_zeroed = True
    adapter_key_prefix = 'transformer.'   # Diffusers format (save_lora_weights), without PEFT's adapter_config.json
    adapter_peft_config = False
    supports_full_fine_tune_saving = False

    def model_config(self):
        return {'transformer_path': NOT_LOADED, 'vae_path': NOT_LOADED, 'text_encoder_path': NOT_LOADED,
                'max_sequence_length': MAX_SEQUENCE_LENGTH}

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(num_mmdit_layers=1, num_single_dit_layers=2, num_attention_heads=2,
                                          attention_head_dim=32, caption_projection_dim=64,
                                          joint_attention_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(block_out_channels=[32, 32, 32, 32])
        model.init_random_text_encoder(d_model=TEXT_DIM, d_ff=128, d_kv=32, num_heads=2, num_layers=2)

    def encoders_loaded(self, model):
        return model.diffusers_pipeline.vae is not None or model.diffusers_pipeline.text_encoder is not None

    def encoder_modules(self, model):
        return [model.vae, model.text_encoder]
