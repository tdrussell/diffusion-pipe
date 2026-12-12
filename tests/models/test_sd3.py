"""SD3: the shared image model tests (image_model_tests.py), with tiny random models. Three text encoders: CLIP-L,
CLIP-G and T5; the shared text tests look at CLIP-L, the legacy differential test at all three."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import sd3  # noqa: E402
from tests.models.image_model_tests import NOT_LOADED, ImageModelTests  # noqa: E402

pytestmark = pytest.mark.gpu

CLIP_L_DIM, CLIP_G_DIM, T5_DIM = 32, 32, 64     # hidden sizes (CLIP projection dims are the same)
CLIP_SEQ_LEN, T5_SEQ_LEN = 77, 256               # the Diffusers pipeline pads to these


def clip_config(dim):
    return dict(hidden_size=dim, intermediate_size=2 * dim, projection_dim=dim, num_hidden_layers=3,
                num_attention_heads=2, max_position_embeddings=CLIP_SEQ_LEN)


class TestSD3(ImageModelTests):
    pipeline_class = sd3.SD3Pipeline
    model_type = 'sd3'
    latent_channels = 16
    spatial_compression = 8
    text_dim = CLIP_L_DIM
    # Every caption is padded to a fixed length (CLIP-L and T5 with their pad tokens, CLIP-G with "!"), and the
    # model has no text mask: the padding is part of the input, as at inference.
    text_embeds_key, text_mask_key = 'prompt_embed', None
    text_seq_len = CLIP_SEQ_LEN
    adapter_key_prefix = 'transformer.'   # Diffusers format (save_lora_weights), without PEFT's adapter_config.json
    adapter_peft_config = False
    supports_full_fine_tune_saving = False

    def model_config(self):
        return {'diffusers_path': NOT_LOADED}

    def make_text(self, lengths):
        batch_size = len(lengths)

        def embeds(seq_len, dim):
            return torch.randn(batch_size, seq_len, dim, dtype=torch.bfloat16)

        return {
            'prompt_embed': embeds(CLIP_SEQ_LEN, CLIP_L_DIM),
            'pooled_prompt_embed': torch.randn(batch_size, CLIP_L_DIM, dtype=torch.bfloat16),
            'prompt_2_embed': embeds(CLIP_SEQ_LEN, CLIP_G_DIM),
            'pooled_prompt_2_embed': torch.randn(batch_size, CLIP_G_DIM, dtype=torch.bfloat16),
            't5_prompt_embed': embeds(T5_SEQ_LEN, T5_DIM),
        }

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(
            sample_size=32, patch_size=2, in_channels=16, out_channels=16, num_layers=2, attention_head_dim=32,
            num_attention_heads=2, joint_attention_dim=T5_DIM, caption_projection_dim=64,
            pooled_projection_dim=CLIP_L_DIM + CLIP_G_DIM, pos_embed_max_size=32,
        )

    def init_random_encoders(self, model):
        model.init_random_vae(block_out_channels=[32, 32, 32, 32])
        model.init_random_text_encoder(0, **clip_config(CLIP_L_DIM))
        model.init_random_text_encoder(1, **clip_config(CLIP_G_DIM))
        model.init_random_text_encoder(2, d_model=T5_DIM, d_ff=128, d_kv=32, num_heads=2, num_layers=2,
                                       feed_forward_proj='gated-gelu')

    def encoders_loaded(self, model):
        p = model.diffusers_pipeline
        return any(m is not None for m in (p.vae, p.text_encoder, p.text_encoder_2, p.text_encoder_3))

    def encoder_modules(self, model):
        return [model.vae, model.text_encoder, model.text_encoder_2, model.text_encoder_3]
