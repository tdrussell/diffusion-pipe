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

## Restore the epoch loss when resuming from a checkpoint

`train.py` accumulates `epoch_loss` and `num_steps` for the `train/epoch_loss` log (TensorBoard, wandb), with a TODO:
they aren't saved in checkpoints, so after `--resume_from_checkpoint` the first epoch's logged loss averages only the
steps after the resume. Logging only; training is unaffected. They could go into the `client_state` that
`utils/saver.py:save_checkpoint` already writes (`step`, `examples`, `custom_loader`) and be read back where
`train.py` loads it. `tests/train/` (resume tests) could check the logged value.

## Audit utils/patches.py: which patches are still needed

`apply_patches()` (called at the start of `train.py`) patches PEFT, DeepSpeed, torch inductor and
Chroma's training code. For each, check whether the library versions we use now still need it, and drop or upstream
what doesn't. Known so far:
- DeepSpeed `PipelineEngine._allocate_or_extend_buffers` (recv buffers ignoring dtype): still needed. Without it,
  pipeline parallelism with 3+ stages hangs before the first step (checked on Z-Image, 2026-12-12).
- Others to check: PEFT `_move_adapter_to_device_of_base_layer` (its comment suggests a PEFT PR),
  DeepSpeed `TrainSchedule.steps`, `DeepSpeedEngine._broadcast_model` and
  `clip_fp32_gradients`, inductor `copy_args_to_cpu_if_needed`, and the Chroma
  `DoubleStreamBlock` / `SingleStreamBlock` forwards (older copies of ComfyUI's, without in-place additions; they
  replace ComfyUI's for every model on its flux layers, HunyuanVideo and 1.5 included: for HunyuanVideo the output is
  the same, checked 2026-12-12).

## Audit monkeypatching across the codebase

Beyond `utils/patches.py`, library code is replaced at import or at run time in several places, e.g.:
- `train.py`: DeepSpeed `PipelineModule._count_layer_params`, `PipelineModule.to`, `DeepSpeedEngine._report_progress`.
- `models/base.py`: ComfyUI's `ClipTokenWeightEncoder.encode_token_weights`, comfy-kitchen's RoPE kernels
  (`_differentiable_comfy_kitchen_rope`).
- Model files: ComfyUI internals in `ltx2.py`, `minimax_h3.py`, `moss_image.py`, `qwen_image21.py`, `qwen_image.py`
  (its attention function, to take a key mask); Flux's guidance bypass replaces a module's `forward`.
Patches apply process-wide, break silently when the patched library changes (see the ComfyUI-bump gotcha in
AGENTS.md), and are hard to find. For each: is it still needed, can it be avoided (a subclass, a wrapper layer of our
own, a parameter the library already has, an upstream fix), and if it stays, is it in one findable place with a
comment saying why, and does a test fail when it stops working.

## Replace DeepSpeed with native PyTorch; FSDP as an alternative to pipeline parallelism

Drop DeepSpeed entirely: pipeline parallelism with `torch.distributed.pipelining`, and FSDP (FSDP2, `fully_shard`) as
an option instead of pipeline parallelism. DeepSpeed is used for the pipeline engine and schedules, data parallelism,
checkpointing, and the launcher (`deepspeed train.py`); much of the patching above exists to work around its pipeline
engine (e.g. the recv-buffer dtype bug, the training schedule order, broadcasting, the `buffer.grad is not None` rule
that forces every model's `to_layers()` to pass only float tensors that get a gradient). Affects `train.py`,
`utils/pipeline.py`, `utils/saver.py` (checkpoint format: resuming DeepSpeed checkpoints), `utils/dataloader.py`,
the launch command and docs, and `tests/train/`. Every model's `to_layers()` contract may change.

## ComfyPipeline: keep_in_high_precision matches only a parameter's immediate module

`ComfyPipeline.dequantize` (`models/base.py`), which casts weights to `diffusion_model_dtype` (e.g. fp8), skips a
parameter when a `keep_in_high_precision` keyword is in `f'{mod_name}.{p_name}'`, where `mod_name` is only the name of
the module that directly holds it (the function recurses child by child), not its full path. So a keyword naming a
module with submodules doesn't protect their weights. Found 2026-12-12 with Wan (tiny random model, `float8_e4m3fn`):
`patch_embedding`, the blocks' and head's `modulation` and `head.head` stay high precision, but `text_embedding.0/2`,
`time_embedding.0/2` and `time_projection.1` weights go to fp8, although all three are in Wan's list. The earlier Wan
code (substring of the full name) kept them in bfloat16. Every ComfyPipeline model's list is affected the same way
(e.g. HunyuanVideo 1.5's `txt_in`, Krea 2's `txtfusion`). Fixing it (match the full name) changes which weights stay
high precision for every ComfyPipeline model under `diffusion_model_dtype`, so more VRAM for some (HunyuanVideo
1.5's `txt_in` is a whole refiner): decide per model whether the lists are what was meant. HunyuanVideo (on
ComfyPipeline since 2026-12-12) is affected too: its earlier code kept `time_in`, `vector_in`, `guidance_in`, `txt_in`
and `img_in` in bfloat16 by substring of the full name.
LTX-2 (on dataset_v2 since 2026-12-12) keeps its own full-name matching, so it is not affected.

## MiniMax H3: videos without audio, and images, train without audio tokens

ComfyUI's MiniMax H3 video model always has an audio stream: its forward needs one, and an empty latent for F frames
gets round(F * 5 / 3) audio latent frames, also for a single frame. Training packs a video without an audio track, and
every image, without audio tokens (as the legacy code did), a sequence the model never sees at inference. The
alternative is silent audio (the encoded zero waveform), which teaches the model that such videos are silent. Which
is better for videos that merely lack a track is open. Found 2026-12-12, not acted on.

## dataset_v2: cached latents don't depend on a version of the media preprocessing

Found 2026-12-13 while updating AGENTS.md for the removal of the legacy dataset code. A latent record's key
(`dataset_v2/plan.py:latent_key`) hashes the spec's `latent_fingerprint` (the model's config values and
`cache_version`), the source file's revision and the bucket, but nothing about `dataset_v2/media.py` itself. A change to
decoding, resizing or cropping that alters pixels therefore leaves existing caches valid, and training silently uses
latents of the old preprocessing. Today the only way to invalidate them is to bump every model's `cache_version`. A
`MEDIA_VERSION` constant in the latent key (like `PLAN_VERSION` in the plan fingerprint) would fix it. Hashing it in changes
every existing key (all latents recomputed once), unless the first version is left out of the hash, as `RefSizing.key()`
leaves out an unset `round`.

## tests/models: one unidentified failure in a full run

Found 2026-12-13, right after `randomize_parameters` (`models/base.py`) moved to drawing on the GPU (new random weights)
and five tests' tolerances were refitted to them (MOSS-Image and MiniMax-H3-Image `padding_atol`, LTX-2's 1024-token
caption test, Chroma's one-padding-token test). One full `python -m pytest tests/models` run reported `1 failed, 701
passed`; the output wasn't kept (piped into `tail -1`, and run with `-p no:cacheprovider`, so `--lf` can't recover it
either), so which test failed is unknown. It didn't recur in 4 more full runs or in 10 runs of the 111
tolerance-sensitive tests (`-k "padding or alone or attends or 1024 or 512 or references or invisible"`). Most likely
GPU nondeterminism (attention kernels) taking a near-tolerance comparison over its limit, but that's unconfirmed. If a
`tests/models` test fails without an obvious cause, save the output and rerun it alone before suspecting the change.

## train.py: every rank may hold a CUDA context on GPU 0

Seen 2026-12-19 in a 4-GPU data-parallel run (full fine-tune of Anima, which ran out of memory on GPU 0 while creating
the optimizer state). The OOM message listed, besides rank 0's process (22.33 GiB), three other processes with 386 MiB
each on GPU 0, which looks like ranks 1-3 each holding a CUDA context there: about 1.2 GiB lost on GPU 0. Not
confirmed which processes they were (`nvidia-smi` shows no process list inside a container), and not checked whether
dataloader workers do the same. A likely cause is something initializing CUDA before `torch.cuda.set_device`, the same
class of bug that `cache_dataset.py` avoids (AGENTS.md, Gotchas). To check: run outside a container and read
`nvidia-smi`'s process list (`torch.cuda.memory_allocated` doesn't show contexts).
