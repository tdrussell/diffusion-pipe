"""Tiny Z-Image architecture sizes for the model tests."""

TEXT_DIM = 64
# Qwen3-4B text encoder. Z-Image uses the second-to-last hidden state, and ComfyUI wants more than 2 layers for that.
# head_dim (128) is fixed.
TINY_QWEN3 = dict(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=3, num_attention_heads=2,
                  num_key_value_heads=1)
# ComfyUI's Z-Image final layer needs dim >= 256. sum(axes_dims) = dim / n_heads, so the real axes_dims stay.
TINY_DIT = dict(dim=256, n_layers=2, n_heads=2, n_kv_heads=2, cap_feat_dim=TEXT_DIM)
TINY_VAE = dict(decoder_ch=32)
