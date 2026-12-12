"""Lumina Image 2.0. The same ComfyUI model (NextDiT) as Z-Image, without its pad tokens, so it shares Z-Image's
implementation: ComfyUI's model code, and its Gemma 2 2B text encoder, exactly as ComfyUI runs them at inference."""
from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch

from models.z_image import ZImagePipeline
import comfy.supported_models
import comfy.text_encoders.lumina2


# The diffusion model config ComfyUI's model detection returns for Lumina 2 (comfy/model_detection.py).
# init_random_diffusion_model overrides the sizes.
UNET_CONFIG = {
    'image_model': 'lumina2',
    'patch_size': 2,
    'in_channels': 16,
    'dim': 2304,
    'cap_feat_dim': 2304,
    'n_layers': 26,
    'qk_norm': True,
    'n_heads': 24,
    'n_kv_heads': 8,
    'axes_dims': [32, 32, 32],
    'axes_lens': [300, 512, 512],
    'rope_theta': 10000.0,
    'ffn_dim_multiplier': 4.0,
}

# [model] keys of the implementation before it moved to ComfyUI (2026-12-12), and what replaced them.
REMOVED_CONFIG_KEYS = {
    'transformer_path': 'diffusion_model',
    'vae_path': 'vae',
    'llm_path': "text_encoders = [{path = '<the Gemma 2 2B file>', type = 'lumina2'}]",
}


class Lumina2Pipeline(ZImagePipeline):
    name = 'lumina_2'
    keep_in_high_precision = ['x_embedder', 't_embedder', 'cap_embedder', 'final_layer']
    resolution_shift_option = 'lumina_shift'
    # float32, as ComfyUI (and the previous Lumina 2 code): then the training forward matches ComfyUI's exactly.
    rope_in_activation_dtype = False

    def __init__(self, config):
        removed = [k for k in REMOVED_CONFIG_KEYS if k in config['model']]
        if removed:
            raise ValueError(
                'Lumina 2 now loads its weights the way ComfyUI does, with the same files but new [model] keys. '
                'Replace ' + '; '.join(f'{k} with {REMOVED_CONFIG_KEYS[k]}' for k in removed) +
                '. See docs/supported_models.md.'
            )
        super().__init__(config)

    # Randomly initialized components for tests (see ComfyPipeline._init_random_diffusion_model).

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides change UNET_CONFIG, e.g. dim, n_layers, n_heads, n_kv_heads, axes_dims
        (sum = dim / n_heads), cap_feat_dim (= the text encoder's hidden size)."""
        self._init_random_diffusion_model(comfy.supported_models.Lumina2({**UNET_CONFIG, **unet_config_overrides}))

    def init_random_text_encoder(self, spiece_model, **config_overrides):
        """Gemma 2 2B; config_overrides change its config (comfy.text_encoders.llama.Gemma2_2B_Config), e.g.
        hidden_size, num_hidden_layers. spiece_model: a SentencePiece model file, which load_clip takes from the
        weight file."""
        # dtype_llama: what comfy.sd.load_clip detects from the (bf16) weight file.
        with open(spiece_model, 'rb') as f:
            tokenizer_data = {'spiece_model': f.read()}
        self._init_random_text_encoder(
            0, comfy.text_encoders.lumina2.te(dtype_llama=torch.bfloat16), comfy.text_encoders.lumina2.LuminaTokenizer,
            {'gemma2_2b_model_config': config_overrides}, tokenizer_data=tokenizer_data,
        )
