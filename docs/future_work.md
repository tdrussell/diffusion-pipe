# Future work

Known issues and ideas not acted on yet. Each entry says what is known and how it was found, so it can be picked up
without the original context.

## Z-Image: training forward differs from ComfyUI's

Found 2026-12-12 while moving Lumina 2 onto Z-Image's implementation (`b7028cf`). Measured with a throwaway check
(not a committed test): a tiny random model, one sample without caption padding, our `to_layers()` output against
`model.diffusion_model(...)` (ComfyUI's `NextDiT.forward`, whose output is negated relative to ours). Lumina 2, which
runs the same layers, matches exactly (difference 0.0). Z-Image differs by about 0.016 (on outputs of ~3.5).

So the cause is in what only Z-Image uses: most likely the pad tokens (`cap_pad_token`, `x_pad_token`,
`pad_tokens_multiple`) or `z_image_modulation` in our `InitialLayer` / `patchify_and_embed` / `FinalLayer`, compared
with ComfyUI's `embed_cap` / `embed_all` / `patchify_and_embed`. Not investigated.

(A second difference found at the same time, the RoPE frequencies cast to bfloat16, was removed on 2026-12-12; see
the commit "Z-Image: keep RoPE frequencies in float32, as ComfyUI".)
