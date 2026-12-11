"""Tiny Cosmos-Predict2 / Anima architecture sizes, shared by the model tests and the train.py end-to-end tests.

Kept free of heavy imports so it can be used from a test process that never imports the model.
"""

TEXT_DIM = 64
TINY_DIT = dict(model_channels=128, num_blocks=2, num_heads=2, crossattn_emb_channels=TEXT_DIM)
# Anima only. target_dim must equal crossattn_emb_channels.
TINY_LLM_ADAPTER = dict(source_dim=TEXT_DIM, target_dim=TEXT_DIM, model_dim=TEXT_DIM, num_layers=1, num_heads=2)
# Text encoder output dims must be TEXT_DIM.
TINY_T5 = dict(d_model=TEXT_DIM, d_kv=32, d_ff=128, num_layers=1, num_heads=2)
TINY_QWEN3 = dict(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=32)
TINY_VAE = dict(dim=32)


def random_init_config(variant, seed=0):
    """The [model.random_init] table for a tiny random model of this variant."""
    anima = variant == 'anima'
    diffusion_model = dict(TINY_DIT)
    if anima:
        diffusion_model['llm_adapter_config'] = dict(TINY_LLM_ADAPTER)
    return {
        'seed': seed,
        'diffusion_model': diffusion_model,
        'vae': dict(TINY_VAE),
        'text_encoder': dict(TINY_QWEN3 if anima else TINY_T5),
    }
