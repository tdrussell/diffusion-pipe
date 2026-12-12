# Future work

Known issues and ideas not acted on yet. Each entry says what is known and how it was found, so it can be picked up
without the original context.

## Z-Image: training forward differs from ComfyUI's

Found 2026-12-12 while moving Lumina 2 onto Z-Image's implementation (`b7028cf`). Measured with a throwaway check
(not a committed test): a tiny random model, one sample without caption padding, our `to_layers()` output against
`model.diffusion_model(...)` (ComfyUI's `NextDiT.forward`, whose output is negated relative to ours). With the same
check, Lumina 2 matches exactly (difference 0.0). Z-Image has two separate differences:

### 1. RoPE frequencies cast to bfloat16

`InitialLayer.forward` in `models/z_image.py` casts `freqs_cis` to the activations' dtype (bfloat16) when
`rope_in_activation_dtype` is True (Z-Image; Lumina 2 sets it False). ComfyUI keeps them in float32. The cast gives
output differences of about 0.4% (0.018 on outputs of ~4 for the tiny model).

The cast came with `82a4688` ("[Z-Image] Fix pipeline parallelism for real this time", 2026-01-06), with the comment
"freqs_cis must be same dtype as x, or training hangs but only when pipeline_stages>=3. (???)". The likely cause was
found later: `27eab43` (2026-09-14) patched DeepSpeed's `_allocate_or_extend_buffers` in `utils/patches.py`, which
reused recv buffers without checking dtype and deadlocked with `pipeline_stages > 2`. If that was the cause, the cast
can go (set `rope_in_activation_dtype = False`, or remove the attribute).

To do: train Z-Image with `pipeline_stages >= 3` without the cast (needs 3+ GPUs) and check that it doesn't hang.

### 2. A remaining ~0.016 difference

With the cast removed, Z-Image's output still differs from ComfyUI's by about 0.016 (on outputs of ~3.5), where
Lumina 2, which runs the same layers, matches exactly. So the cause is in what only Z-Image uses: most likely the pad
tokens (`cap_pad_token`, `x_pad_token`, `pad_tokens_multiple`) or `z_image_modulation` in our `InitialLayer` /
`patchify_and_embed` / `FinalLayer`, compared with ComfyUI's `embed_cap` / `embed_all` / `patchify_and_embed`. Not
investigated.
