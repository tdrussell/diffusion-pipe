# Plan: switching training over to dataset_v2

Working document for the migration from the legacy dataset code (`utils/dataset.py`) to `dataset_v2/`. It is
written for an agent starting with no context.

Written 2026-12-11, at commit `91c24dd` on `dev`. Check `git log` for what has happened since.

## How to use this document

1. Read `AGENTS.md` first (repo conventions, gotchas, how to run tests).
2. Then the parts of `docs/design_docs/dataset_v2_design_doc.md` this plan relies on: §3 (config and CLI), §8.1 (pixel
   tensor convention), §10 (model interface, `DatasetSpec`), §12 (training-time dataset), §15 (trainer
   integration), §16 (legacy feature mapping), §17 (decisions already made). User docs: `docs/dataset_v2.md`.
3. Work phase by phase. Each phase ends with the test suite green and the user reviewing before moving to the next phase.
4. Items marked **[decide]** need the user's answer. Ask before building on them. D1-D5 are decided; D3 is to be
   revisited before phase 2.

## Current state

**Done (2026-12-13).** Phases 1 to 3 are complete: every model implements `get_dataset_spec()`, `train.py` only uses
dataset_v2 (cached beforehand with `cache_dataset.py`, fed to `prepare_inputs` by `utils/dataloader.py`), and the legacy
dataset code is gone. Partial ports, by the user: LTX-2 trains video only (no audio, no image conditioning), MiniMax H3
text-to-video with audio and text-to-image (no frame or reference conditioning). Per-model notes are in the phase 2
sections below; what phase 3 removed, and where it differed from its plan, is in the phase 3 section.

This document is now a record of how the migration went. Later work on the dataset code doesn't need to update it.

**Tests:**
- `tests/models/test_<model>.py` for every model (20 files): training steps, checkpointing modes, pipeline stage
  boundaries, the spec contract, spec pickling, the in-process dataset path, saving. Tiny random models built with
  `init_random_*`.
- `tests/train/test_train_cosmos_predict2.py`: `cache_dataset.py` and `deepspeed train.py` end to end (Cosmos-Predict2 /
  Anima only); 2-GPU data- and pipeline-parallel variants (`slow`).
- `tests/dataset_v2/`: the package and `utils/dataloader.py`, CPU only.

## Decisions

These are settled (from the design doc or the user). Don't reopen them without a reason.
- Caching is a separate step: `python cache_dataset.py --config <training config>`. `train.py` doesn't cache. It
  fails with an actionable error if plans are missing or stale (design §3.3).
- Cache namespaces are per model; no sharing between models (design §17.1).
- Cosmos-Predict2 and Anima are image-only models: latents always have 1 frame, even though they use the Wan
  (video) VAE and the legacy code set `support_video=True` (user, 2026-12-11).
- Single-node training only; multi-node is out of scope (user, 2026-12-11). For example, the fixed iteration order is
  written to `iteration_order_dir`, by default under the home directory, and read there by every rank.

Decided by the user on 2026-12-11:

**D1. Run both paths side by side while porting.** `train.py` takes the v2 path when the model class has
`get_dataset_spec`, and the legacy path otherwise. Models are ported one at a time while every other model keeps
working. Legacy code is deleted only in phase 3.

**D2. Resuming legacy checkpoints: not supported.** If `client_state['custom_loader']` is in the legacy format
(`{'epoch', 'num_batches_pulled'}`, `utils/saver.py:124`, no `batches_consumed`), the v2 path raises a clear error
saying a run started on the legacy dataset code can't be resumed on v2 and must be restarted. This applies with
`--reset_dataloader` too. No compatibility mapping.

**D3. How models provide a spec: a generic one, overridden where needed** (user, 2026-12-12). Cosmos-Predict2 keeps
its native `get_dataset_spec()` from phase 1. Every other model uses `CommonPipeline.default_dataset_spec()`, which
wraps the existing `get_call_vae_fn` / `get_call_text_encoder_fn` (uint8 pixels converted to float in [0, 1]), and
overrides only what it needs more of (edit/refs, audio, uncached TEs, video). A model opts in with
`def get_dataset_spec(self): return self.default_dataset_spec()`: train.py and cache_dataset.py switch a model to v2
when it has `get_dataset_spec`, so the generic code can't be named that until phase 3. Fingerprint config values come
from `cache_fingerprint_options(component)` per family (D4); `ComfyPipeline` implements it.

**D4. Fingerprints.** `latent_fingerprint` and each `TextEncoderSpec.fingerprint` list the relevant config keys
explicitly per model (or per family), plus a `cache_version` constant per model to bump on code changes. They change
whenever cached outputs would change (VAE/TE weight path, dtype, model options that affect encoding, rounding,
framerate), and not otherwise (`transformer_path`, LoRA settings, learning rates). Don't hash the whole `[model]`
table.

**D5. Legacy `train.py` flags in the v2 path.**
- `--regenerate_cache`, `--trust_cache`, `--cache_only`, and the `regenerate_cache` config key: error with a message
  pointing at `cache_dataset.py` (`--regenerate_cache` / `--rescan` there).
- `--dump_dataset`: error in the v2 path; delete in phase 3.
- `--i_know_what_i_am_doing`: accepted and ignored with a warning in the v2 path; delete in phase 3.
- `--test_sample`: keep it working.

## Phase 1: Cosmos-Predict2 / Anima end to end on v2

The goal is to train Cosmos-Predict2 and Anima on v2 with the legacy path still working for every other model (D1).

### 1.1 Shared config normalization (prerequisite)

`cache_dataset.py` passes the raw TOML dict to the model constructor, while `train.py` first runs
`set_config_defaults()` (`train.py:93`), which among other things turns `model.dtype` from a string into a
`torch.dtype`. `CosmosPredict2Pipeline` uses `model_config['dtype']` as a dtype (VAE and text encoder loading,
`init_random_*`), so building it from `cache_dataset.py` fails today.

Move `set_config_defaults()` (and the JSON round trip at `train.py:285`) into a shared module, e.g.
`utils/config.py`, and call it from both `train.py` and `cache_dataset.py`. Keep the model imports lazy (see the
AGENTS.md `AUTOCAST_DTYPE` gotcha). `cache_dataset.py` should also set `common.AUTOCAST_DTYPE` the way `train.py`
does, so the model modules import with the same value in both.

Also consolidate the model dispatch: `cache_dataset.py:MODEL_CLASSES` duplicates `train.py`'s `if/elif` chain. Use
one registry (e.g. `models/registry.py`, mapping type to `(module, class)` with lazy `importlib`) from both.

### 1.2 `CosmosPredict2Pipeline.get_dataset_spec()` (`models/cosmos_predict2.py`)

Build a `dataset_v2.spec.DatasetSpec` (definition in `dataset_v2/spec.py`, worked examples in
`tests/dataset_v2/fake_specs.py`):
- `model_name=self.name`: `cosmos_predict2` or `anima`, plus `_random_init` under `random_init`, so that suffix
  carries over for free.
- `encode_latents(batch: LatentEncodeBatch)`: `batch.pixels` is uint8 `[B, 3, 1, H, W]` on the device. Convert with
  `.float() / 255` and call the existing `vae_encode` (which does `* 2 - 1` and the Wan scaling). Return
  `{'latents': ...}` with the same shape and dtype the legacy cache stored, `[B, 16, 1, H/8, W/8]`.
- `load_vae(device)` / `unload_vae()`: `self.vae.model.to(device)` (the property loads lazily or via `random_init`)
  and back to CPU/meta. Keep `vae.mean` / `vae.std` on the device the VAE runs on.
- `round_w = round_h = 16` (legacy `pixels_round_to_multiple`), `supports_video=False` (image-only, see Decisions),
  no framerate or audio.
- One `TextEncoderSpec` (`name='t5'` or `'llm'`; `llm_path` can also be a generic Transformers LLM). `encode(batch: TextEncodeBatch)` returns the same four keys as
  `get_call_text_encoder_fn` today: `prompt_embeds`, `attn_mask`, `t5_input_ids`, `t5_attn_mask`. Set
  `cached=self.cache_text_embeddings`. With `cached=False`, v2 delivers raw captions in `batch['caption']`, which
  `prepare_inputs` already handles.
- Fingerprints per D4: VAE path, text encoder path and type, dtype, `text_encoder_nf4` / `text_encoder_fp8`, the
  rounding, `cache_version`.

The spec is pickled into spawned caching processes, so the model object must hold no loaded weights at that point.
The lazy `vae` / `text_encoder` properties already ensure that. `load_*` runs inside each process. With
`random_init`, every process rebuilds identical seeded weights.

Done. What came up, relevant to every model in phase 2:
- The pipeline must pickle: `CosmosPredict2Pipeline.__getstate__` leaves out the dummy `ModelOffloader` (it holds a
  queue). Most models create one in `__init__`, so this may move to `CommonPipeline` with D3.
- Spawned processes hit a name clash between our `utils` and ComfyUI's. Fixed for good by making `utils` / `models`
  regular packages and adding submodule paths with `utils.submodules.add_submodule_path` (AGENTS.md gotchas). Dataset
  workers get `dataset_v2.spec.without_callables(spec)`, so they don't import the model module (that had cost a CUDA
  context, 386 MiB, per media worker).
- Checked by hand on random weights: cached records from `cache_dataset.py` on 1 and 2 GPUs match the legacy
  encoding fns (text embeddings exactly, latents within GPU noise). The automated version is the 1.5 differential
  test.

### 1.3 `prepare_inputs` on the v2 batch

The v2 collated batch (design §12.4, `dataset_v2/training_dataset.py:collate`) has the record keys (the ones above),
`mask` (float32 `[B, H, W]` or `None`), `caption`, `is_video`, `extra`, `bucket`. That is close to what
`prepare_inputs` reads now, so expect small changes. In free-AR mode (AR bucketing off) differently shaped items
come as lists, which Cosmos can't batch. Raise a clear error naming the setting, unless micro-batch size 1 makes it
moot (a single item stacks fine).

Remove `model_specific_dataset_config_validation` use from the v2 path. If a model needs validation, it belongs in
the spec or the model, not in the dataset code.

Done. `prepare_inputs` needed no change for v2 batches (same keys; the mask is float32 instead of float16, same
values) apart from a clear error when one micro-batch mixes shapes. Checked with a throwaway test on batches from
`TrainingDataset` (both variants, cached and uncached TE, masks); the 1.5 contract test makes it permanent.

### 1.4 `train.py` v2 path

Branch on `hasattr(model, 'get_dataset_spec')` (D1). In the v2 branch:
- Don't build `DatasetManager` / `dataset_util.Dataset` and don't cache. Parse dataset configs with
  `dataset_v2.config.load_dataset_config` and the training-config dataset keys with `load_training_config` /
  `parse_training_config` (`dataset_v2/config.py`). That also rejects legacy keys like `uncond_fraction` and
  `map_num_proc` with hints. Don't set `dataset_util.UNCOND_FRACTION` / `NUM_PROC` in this branch.
- After `deepspeed.initialize` (where `post_init` is called today, about `train.py:832`), build
  `TrainingDataset(dataset_cfg, spec, BatchConfig.from_training_config(tcfg, dp_world), dp_rank=..., dp_world=...,
  barrier_fn=dist.barrier)` using `model_engine.grid.get_data_parallel_rank()` / `_world_size()`, and the same for
  each eval dataset with `is_eval=True`.
- Wrap in `DataLoaderWrapper(ds, gradient_accumulation_steps, num_workers=config num_dataloader_workers,
  prepare_fn=..., split_fn=...)`. **Split before preparing** (found in 1.3): the loader's batch holds a whole step
  (micro-batch × grad accum), so in free-AR mode it mixes shapes even with micro-batch size 1, and `prepare_inputs`
  can't stack it. So `prepare_fn` stays unset (or only moves data), and `split_fn` splits the raw batch dict with
  `dataset_v2.training_dataset.split_batch`, then runs `prepare_inputs`, the target broadcast and the tuple
  conversion on each micro-batch. Legacy prepared the whole batch at once; per micro-batch is statistically the same.
  - `prepare_fn(batch)`: `model.prepare_inputs(batch, timestep_quantile=<current eval quantile or None>)`, then
    the pipeline-parallel target broadcast. Port `PipelineDataLoader._broadcast_target`
    (`utils/dataset.py:1387`): with `pipeline_stages > 1` the noise and timesteps are sampled independently on the
    first and last stage, so the last stage must receive the first stage's target. This needs `model_engine`.
  - `split_fn`: the legacy `split_batch` semantics on the prepared `(features, label)` tuple (None becomes an empty
    tensor; DeepSpeed needs tuples of tensors). Move `split_batch` out of `utils/dataset.py` (e.g. into
    `utils/pipeline.py`) so it survives phase 3, and update `tests/models/training_step.py`, which imports it.
- Keep `get_data_iterator_for_step` as is: only the first and last pipeline stages pull batches. Every rank must
  still call `sync_epoch()`. v2's `sync_epoch` all-gathers over the default group, which matches the legacy behaviour.
  The first and last stage of one pipeline share a DP rank, so they read the same batch for the same step; caption
  dropout is derived from `(seed, s, slot)`, so it matches too.
- **Eval.** `train.py:evaluate_single` relies on `set_eval_quantile()`, `epoch == 2` meaning one full pass, and
  `reset()`. `DataLoaderWrapper` has no `reset()` or quantile support. Add `reset()` (back to
  `batches_consumed = 0`, fresh iterator, `epoch = 1`) with a unit test in `tests/dataset_v2/test_training.py`, and
  have the eval `prepare_fn` read the quantile from a mutable holder that `set_eval_quantile` sets. Legacy eval used
  `num_dataloader_workers=0`; keep that, because a `reset()` that recreates worker processes for every one of the
  9 quantiles would be slow.
- **Checkpoints.** `utils/saver.py` stores `train_dataloader.state_dict()`; v2's works unchanged. On resume, call
  `load_state_dict` before the first iteration (v2 raises otherwise). Reject legacy state per D2. `--reset_dataloader`
  sets `.epoch` directly today; in v2 the epoch is derived from `batches_consumed`, so set
  `batches_consumed = (epoch - 1) * n_batches` instead.
- **Eval micro-batch size.** Legacy reads `eval_micro_batch_size_per_gpu` / `eval_image_micro_batch_size_per_gpu`
  (default: the training values); `BatchConfig` has no eval variants. Build the eval `BatchConfig` from those keys in
  train.py, or add them to `dataset_v2.config`.
- `steps_per_epoch = len(train_dataloader) // gradient_accumulation_steps` keeps its meaning (v2 `__len__` is
  `n_batches * grad_accum`, like legacy).
- When plans are missing or stale, `TrainingDataset` raises `DatasetNotCachedError`. Let it propagate with its
  message. The e2e harness must run `cache_dataset.py` first.
- CLI flags per D5.
- `model.uncond_dict` (legacy, set by `Dataset.cache_text_embeddings`) is only used by MiniMax H3. Not needed for
  Cosmos; v2 has `TrainingDataset.get_uncond_record(te_index, is_video)` for phase 2.

Done. Where it differs from the plan above:
- The trainer side lives in `utils/dataloader.py:TrainerDataLoader`, a `DataLoaderWrapper` subclass with
  `set_eval_quantile`, the split-then-prepare `split_fn`, and `load_checkpoint_state` (D2 rejection,
  `--reset_dataloader`). `prepare_fn` is unused. `train.py` builds the loaders in `build_v2_dataloaders`.
- `dataset_v2.training_dataset.split_batch` now restacks, per micro-batch, list values whose items all have the same
  shape (what `collate` would have built from those items). Without that, free-AR mode with micro-batch size 1 still
  gave `prepare_inputs` a list of one tensor.
- The legacy tuple split moved to `utils/pipeline.py` as `split_pipeline_batch` (renamed: it differs from
  dataset_v2's `split_batch`), with the target broadcast as `broadcast_target`. The legacy loader uses both.
- `parse_training_config` didn't reject the legacy training-config keys, as assumed above. It now rejects
  `uncond_fraction`, `map_num_proc` and `video_clip_mode` with hints (also in `cache_dataset.py`).
- Eval batch sizes: `TrainingDataConfig` has `eval_micro_batch_size_per_gpu`, `eval_image_micro_batch_size_per_gpu`,
  `eval_gradient_accumulation_steps`, and `BatchConfig.for_eval`. One deliberate difference from legacy: without
  any eval keys, eval image batches use `image_micro_batch_size_per_gpu` (legacy used `micro_batch_size_per_gpu`).
  An explicit `eval_micro_batch_size_per_gpu` applies to images too unless the eval image key is set.
- Before loading the diffusion model, `train.py` calls `load_plan` for every directory, so a missing or stale cache
  fails in seconds (skipped with `--test_sample`, which needs no dataset).
- Checked with a scratch copy of the e2e flow on v2 (cache, train to step 3, resume to step 5, same assertions):
  Anima LoRA, Cosmos-Predict2 full fine-tune, and Anima LoRA on 2 GPUs with DP and with PP all pass.
- The existing e2e tests failed after this (Cosmos took the v2 path with a legacy dataset TOML). Fixed by the
  `legacy_dataset` key (see 1.5).

### 1.5 Tests for phase 1

- **Contract test** (`tests/models/test_cosmos_predict2.py`): replace `encode_like_dataset_manager` with the v2 path.
  Call `spec.encode_latents(LatentEncodeBatch(uint8 pixels, ...))` and each cached TE's `encode(TextEncodeBatch(...))`,
  round-trip each record through `dataset_v2.records` encode/decode, collate with `dataset_v2.training_dataset.collate`,
  then `run_training_step` and the existing assertions. Keep the uncached-TE variant (`cached=False`).
- **Differential test** (temporary, delete in phase 3): with the same random weights and the same image, compare
  legacy `PreprocessMediaFile` + `get_call_vae_fn` against v2 media preprocessing (`dataset_v2/media.py`) +
  `spec.encode_latents`, and the legacy TE fn against the spec's `encode`. Expect exact or near-exact equality
  (`ToTensor()` of a uint8 image is exactly `x / 255`). Avoid EXIF-rotated images: v2 fixes EXIF handling on
  purpose (design §8.3).
- **End-to-end** (`tests/train/`): add a `run_cache(config_path, num_gpus)` helper to `harness.py`
  (`python cache_dataset.py --config ...` from the repo root). Parametrize `test_train_cosmos_predict2.py` over the
  dataset implementation while both exist: legacy (as now) and v2 (v2 dataset TOML, caching step first), with the
  same assertions. Differences to expect in the v2 dataset TOML: no `enable_ar_bucket` (AR bucketing is implied by
  the AR keys at the top level), and `skip_empty_caption` defaults to true and is applied at plan time. The test
  data includes an empty caption and depends on 2 images per bucket, so either set `skip_empty_caption = false` or
  change that caption. Keep the 2-GPU variants for v2: DP and PP are where dataloader and DeepSpeed interact.
- Run everything: `python -m pytest` (about 5 min with the e2e tests; `-m "not e2e"` for the quick loop).
- The legacy e2e variant sets the test-only top-level config key `legacy_dataset = true`, which makes `train.py` take
  the legacy path for a model that has `get_dataset_spec()` (decided by the user, 2026-12-11; added after 1.4). The
  existing e2e tests set it already, so they run as before. Delete the key in phase 3.

Done. What came up:
- Contract test: `test_training_step_from_encoders` now builds its batch with `encode_like_dataset_v2` (spec encoders,
  `records` round trip, `collate`), with a mask on one item so collate's fill-in is covered.
- Differential test (`test_v2_encoding_matches_legacy`, delete in phase 3): pixels, masks and text embeddings match
  legacy; latents within 1e-3, not bit-exact. Caching divides by 255 on the GPU, which computes x / 255 via the
  reciprocal, so some float32 pixel values differ in the last bit, and the Wan VAE runs in float32. Differences are
  around 1e-4, so v2 caches differ from legacy caches by that much. Harmless.
- E2E: the single-GPU tests run on both implementations (`legacy_dataset = true` for legacy); the 2-GPU DP and PP tests
  run on v2 only (they mostly cover DeepSpeed wiring both paths share). `test_v2_fails_without_cache` checks that
  `train.py` stops with the caching command before loading the diffusion model. A resume-from-legacy-checkpoint e2e
  test was left out on purpose (user): only `test_trainer_dataloader.py` covers D2.
- Full suite: 177 tests, about 8.5 min with 2 GPUs.

Done when: Cosmos-Predict2 and Anima train, evaluate, save and resume on v2 on 1 and 2 GPUs, the legacy path
still passes its tests, and the user has reviewed.

## Phase 2: port the remaining models

Per model: implement the spec (per D3), adapt `prepare_inputs`, add `init_random_*` methods (diffusion model, VAE,
text encoders, each tiny and randomly initialized), and add `tests/models/test_<model>.py` with the fast GPU tests
below. Follow the Cosmos-Predict2 implementation; `tests/models/training_step.py` is model-agnostic.

**Test strategy (decided by the user, 2026-12-11).** Only Cosmos-Predict2 / Anima have e2e tests (`tests/train/`).
They cover the model-agnostic flow: config, caching, the dataloader, DeepSpeed (DP and PP), eval, checkpoints and
resume. Other models get no e2e tests: at about 40 s each they would make the suite far too slow, and the
model-specific code is covered by fast per-model tests (seconds each). So models don't need the `[model.random_init]`
config key, only the `init_random_*` methods. Per model, `tests/models/test_<model>.py` has:
- **Training step** on a hand-built batch in the cached format, LoRA and full fine-tune; with and without a mask.
- **Activation checkpointing:** the training step with each mode train.py offers (`run_training_step(...,
  checkpoint_func=get_activation_checkpoint_func(config))`). Also checks that `checkpointable_layers` names at least
  one layer class.
- **Pipeline stage boundaries** (`check_pipeline_stage_boundaries`).
- **Spec contract:** a batch built with the spec's encoders, through `records` serialization and `collate`.
- **Differential** (temporary, delete in phase 3): v2 preprocessing and encoding against the legacy code.
- **Spec pickles:** `pickle.dumps(model.get_dataset_spec())` on a freshly built model. `cache_dataset.py` sends the
  spec to one spawned process per GPU (the offloader's queue broke this for Cosmos in 1.2).
- **Dataset path in-process:** `run_caching` with one process on a two-image temp dataset, then `TrainingDataset`,
  `TrainerDataLoader` (a stub engine without pipeline parallelism) and a training step. Everything but DeepSpeed.
- **Saving:** configure a LoRA, call the model's save method and check key names (ComfyUI `diffusion_model.` prefix
  for `ComfyPipeline` models, PEFT renaming) and `save_dtype`; load it back with `load_adapter_weights`. The same for
  the full fine-tune save path. The e2e tests check this for Cosmos only.
- SDXL also: a training step with its text encoders trainable, the one thing that differs in its training and saving.

Before the first phase 2 model, add the spec-pickles, in-process dataset path and saving tests to
`test_cosmos_predict2.py` first, with shared helpers in `tests/models/` like `training_step.py`, so later models only
call them.

Done (2026-12-12): `test_spec_pickles`, `test_dataset_path`, `test_adapter_saving`, `test_full_model_saving` in
`test_cosmos_predict2.py`, with helpers in `tests/models/dataset_path.py` (`check_spec_pickles`, `write_image_dataset`,
`cache_and_load`), `tests/models/saving.py` (`check_adapter_saving`, `check_full_model_saving`, both through
`utils.saver.Saver`) and `training_step.run_micro_batch` (a micro-batch as `TrainerDataLoader` yields it). What came up:
- A step is collated before it is split into micro-batches, so with micro-batch size 1 an item without a mask still
  gets an all-ones mask when another item in the step has one.
- A saved full Cosmos model can't be loaded back through `load_diffusion_model` in the test: it infers the head count
  and text embedding width from a table of the real model sizes. The test checks the keys and values instead.
  Other models may have the same limit; the helper returns the saved state dict for a model-specific reload where it
  works.

Not covered by any test: loading real weight files (paths, key names in real checkpoints), and block swapping. Real
weights need a real training run.

### Z-Image (2026-12-12)

Done, as the first `ComfyPipeline` model: `get_dataset_spec()` returns `default_dataset_spec()`, and
`tests/models/test_z_image.py` has the full set of tests above. What it took, and what came up:
- `ComfyPipeline` (`models/base.py`):
  - The VAE and text encoder loaders were closures, which don't pickle; now `functools.partial`s of module-level
    functions. `ModelWrapper.__getattr__` no longer forwards private names: unpickling looked one up before
    `__dict__` was restored and recursed forever. Pickling now works for every `ComfyPipeline` model. The old
    text encoder closures also all loaded the last text encoder in the list (late binding); no model in the docs has
    more than one.
  - Random components for tests: ComfyUI detects the architecture from the sizes in a weight file and only knows the
    real sizes, so `_init_random_diffusion_model(model_config)`, `_init_random_vae(state_dict)` and
    `_init_random_text_encoder(i, clip_class, tokenizer_class, model_options)` build the ComfyUI objects directly
    (the same classes and code paths after detection) and `randomize_parameters` fills them (ComfyUI's layers skip
    initialization). Each model supplies its ComfyUI classes and a tiny config. `load_diffusion_model` was split so
    the random diffusion model goes through the same setup (`_setup_diffusion_model`).
  - Size limits of the ComfyUI code: Z-Image needs `dim >= 256`, Qwen3's `head_dim` is fixed at 128, the text
    encoder needs at least 3 layers (it uses the second-to-last), and the Flux VAE encoder width is fixed (the decoder
    can be narrow).
- `tests/models/training_step.py` didn't do what DeepSpeed does with activation checkpointing on: make the first
  stage's float inputs require grad. Cosmos never noticed (its first layer isn't checkpointable); Z-Image's is.
- Bug fixed: with pipeline parallelism, a stage boundary right before `FinalLayer` would crash DeepSpeed:
  `freqs_cis` requires grad and `FinalLayer` ignores it. The last `TransformerLayer` now passes only what
  `FinalLayer` uses.
- `cap_pad_token` never got a gradient in a full fine-tune, because Z-Image's caption padding was disabled. That
  padding is back now (see the padding bullet below), so it does.
- Latents match the legacy code exactly (the VAE function casts pixels to bfloat16 first).
- A saved full Z-Image model can't be loaded back in the test (ComfyUI recognizes Z-Image by its real width).
- Not verified with real weights: needs a real caching and training run.
- **Fixed (found with the Ernie port's padding test; the user's rule: train as ComfyUI inference runs): Z-Image's
  caption padding.** ComfyUI inference pads each caption with the learned `cap_pad_token` to a multiple of 32,
  attends to it, and starts the image positions after it (L32 + 1). Training had that padding disabled (`82a4688`,
  2026-01: shapes differing between micro-batches broke pipeline parallelism) and started every sample's image
  positions after the micro-batch's longest caption. The reason is gone: `train.py` has built the pipeline with
  `dynamic_shape=True` since `1912d5e` (2026-08). `patchify_and_embed` now does what inference does per caption,
  then pads to the micro-batch's longest with masked zeros, and starts each image at its own L32 + 1. Changes
  training for existing Z-Image users (also on the legacy path); no cache change. The test captions are 5 and 40
  tokens, so the padding test sees the image offset (5 and 9 round to the same 32), and the full fine-tune tests
  fail if the learned tokens go unused.

### Ernie-Image (2026-12-12)

Done, the second `ComfyPipeline` model. The tests of `test_z_image.py` moved into a shared class,
`tests/models/comfy_image_model_tests.py` (since Lumina 2: `image_model_tests.py`); a ComfyUI image model on the generic spec now needs only a small subclass
(`test_ernie_image.py`: classes, latent shape, tiny sizes). The model file gets `get_dataset_spec`, three short
`init_random_*` methods, and the mixed-size error. What came up:
- **Bug fixed: Ernie training crashed at the first backward pass.** ComfyUI's Ernie attention calls
  `comfy_kitchen.apply_rope_split_half` also when `in_training`, and comfy-kitchen's RoPE ops (0.2.43, the version
  `requirements.txt` gets, unpinned; ComfyUI pins 0.2.41) have no autograd formula. `models/base.py` now points
  comfy-kitchen's non-inplace RoPE functions at its pure PyTorch backend (same signatures and math). That also covers
  MiniMax's training branch (`rms_rope_split_half`), untested until `minimax_h3` is ported.
- **Bug fixed: `ComfyPipeline` with the Flux2 latent format didn't pickle** (it holds lambdas). `ComfyPipeline`
  pickles the latent format's class and rebuilds it.
- **Bug fixed:** the same pipeline-parallel stage boundary problem as Z-Image (`FinalLayer` ignores `rotary_pos_emb`
  and the adaLN tensors).
- **Bug fixed: caption padding changed Ernie's training inputs** (batches of more than one caption, of different
  lengths; ComfyUI inference never pads). The reference pipeline (Diffusers' `ErnieImagePipeline`) encodes each
  caption alone, then the DiT zero-pads the text on the right, masks the padding, and starts each sample's image
  positions after its own caption length. Here, `ComfyPipeline`'s text encoder function padded on the left with
  the Mistral tokenizer's pad token (11), but ComfyUI's Ministral encoder masks token 0. So the padding was never
  masked (text encoder and DiT attended to it), it shifted the real tokens' positions, and the DiT started all
  image positions after the longest caption. Now Ernie pads on the right with the token the encoder masks
  (`_pad_captions_right`, as Flux2's 32B variant has done since it was added). The encoder is causal, so each
  caption's embeddings are those of the caption alone, and the mask marks the padding. `InitialLayer` takes each
  sample's offset from the mask. Ernie only: references differ (Flux2's DiT attends to all 512 padded tokens on
  purpose, `833fc99`). No `cache_version` bump: there are no dataset_v2 Ernie caches yet, and Ernie no longer
  uses the legacy cache.
- New generic tests in `comfy_image_model_tests.py`, which every ComfyUI image model now gets:
  - `test_text_padding_is_invisible_to_text_encoder`: a caption encoded in a batch gets the same embeddings as
    encoded alone, and the mask covers exactly the padding.
  - `test_text_padding_is_invisible_to_diffusion_model`: a sample's prediction doesn't change when other samples
    pad its caption.

  Both fail without the Ernie fixes. Z-Image failed the second until its padding was fixed too (see Z-Image).
- For the Flux2 port: its 32B padding fix replaces the text encoder loader with a closure, which doesn't pickle.
- The Ministral tokenizer's vocabulary lives in the text encoder weight file; the test builds a byte-level one.
- Random Flux and Flux2 VAEs (`random_flux_vae_state_dict`, `random_flux2_vae_state_dict`) are in `models/base.py`
  for the other models that use them.

Legacy hooks per model, from a survey of the code at the commit above. "inherits" means the model relies on the
base-class implementation in `models/base.py`:

| Group | Models | What needs care |
|---|---|---|
| ComfyPipeline image models | `z_image`, `ernie_image`, `ideogram4`, `qwen_image21`, `moss_image`, `krea2` | Inherit VAE and TE fns from `ComfyPipeline`/`CommonPipeline`; one shared implementation should cover most. `krea2` overrides preprocessing and supports video. |
| BasePipeline image models | `auraflow`, `chroma`, `sd3` (`lumina_2` moved to ComfyPipeline, `hunyuan_image` removed; both 2026-12-12) | Own VAE and TE fns, no special dataset features. |
| Video models | `hunyuan_video`, `hunyuan_video_15`, `wan` (`wan` and `hunyuan_video` moved to ComfyPipeline, 2026-12-12) | `framerate`, `round_frames` (legacy `PreprocessMediaFile(round_frames=...)`), `video_clip_mode` (now per directory in the dataset config). `wan` has `cache_text_embeddings` (uncached TE). |
| Edit / reference-image models | `flux` (Kontext), `qwen_image` (edit), `flux2` | Legacy passes `control_file` to the TE fn and a control tensor to the VAE fn. Map to `LatentEncodeBatch.refs`, `TextEncoderSpec(uses_refs=True, ref_sizing=...)` (design §10 has a Qwen-Image-Edit example). |
| Audio/video models | `ltx2`, `minimax_h3` | `audio_sample_rate`, `LatentEncodeBatch.audio`. `minimax_h3` also reads `model.uncond_dict`: switch to `TrainingDataset.get_uncond_record`. |
| SDXL | `sdxl` | Trains its text encoders (`text_encoder_1_lr` etc.), so its TEs are `cached=False` when trained. Legacy `DatasetManager` keeps the SDXL VAE on CPU after caching because full fine-tune saving needs it (`utils/dataset.py:1209`); keep that behaviour. |

Order: Cosmos-Predict2 (phase 1), then one model per group, starting with the simplest groups, then the rest.

**Which tests to run (decided by the user, 2026-12-12).** After each model, run the quick suite
(`python -m pytest -m "not e2e"`, under a minute). Run the full suite (with e2e, about 9 min) only when the commit
touches shared code: `models/base.py`, `train.py`, `cache_dataset.py`, or anything under `utils/` or `dataset_v2/`.
The e2e tests only run Cosmos-Predict2 / Anima, so a commit that only adds a model file and its tests can't change
what they cover.

**Status per model** (`model.type` in `models/registry.py`). Done = implements `get_dataset_spec()` and has
`tests/models/test_<model>.py`.

| `model.type` | Group | Phase 2 |
|---|---|---|
| `cosmos_predict2`, `anima` | (phase 1) | done |
| `z_image` | ComfyPipeline image | done |
| `ernie_image` | ComfyPipeline image | done |
| `ideogram4` | ComfyPipeline image | done |
| `qwen_image21` | ComfyPipeline image | done |
| `moss_image` | ComfyPipeline image | done |
| `krea2` | ComfyPipeline image | done |
| `auraflow` | BasePipeline image | done |
| `chroma` | BasePipeline image | done |
| `hunyuan_image` | BasePipeline image | removed (2026-12-12, by the user: unused) |
| `lumina_2` | ComfyPipeline image (was BasePipeline) | done |
| `sd3` | BasePipeline image | done |
| `hunyuan-video` | Video (ComfyPipeline, was BasePipeline) | done |
| `hunyuan_video_15` | Video | done |
| `wan` | Video (ComfyPipeline, was BasePipeline) | done |
| `flux` | Edit / reference images | done |
| `qwen_image` | Edit / reference images (ComfyPipeline, was BasePipeline) | done |
| `flux2` | Edit / reference images | done |
| `ltx2` | Audio/video | done (video only; no audio, no image conditioning, by the user) |
| `minimax_h3`, `minimax_h3_image` | Audio/video | done (text-to-video with audio, text-to-image; no frame or reference conditioning, by the user) |
| `sdxl` | SDXL | done |

### Ideogram 4 (2026-12-12)

Done, on the generic spec; `test_ideogram4.py` is the shared class with sizes. What came up:
- **Bug fixed: Ideogram 4 training crashed at the first step, since `3d39e62` (2026-08-03).** That commit bumped
  ComfyUI past `f966a2b38` (2026-07-25), after which ComfyUI's Ideogram 4 attention takes RoPE as a matrix
  (`_split_half_rope_matrix`); `InitialLayer` still passed the `(cos, sin, neg_sin)` tuple.
- **Bug fixed: pipeline parallelism would crash** at every stage boundary: the float attention mask and the RoPE
  tensors didn't require grad, and the last block sent them to `FinalLayer`, which ignores them. The mask now
  travels as bool (each block converts it), `freqs_cis` requires grad, and the last block sends only what
  `FinalLayer` uses.
- Matches ComfyUI inference for caption padding without changes: text positions start at 0, image positions at a
  fixed offset, and padding is its own attention segment. Both padding tests pass.
- Random init: `Ideogram4.unet_extra_config` (the real sizes) overrides the config the class is constructed
  with, so `init_random_diffusion_model` updates `unet_config` afterwards. The text encoder taps 13 layers up to the
  36th, so the tiny one has all 36 layers (text dim 13 x hidden).
- Tested with the text-only Qwen3-8B text encoder. The full Qwen3-VL-8B variant (`te_qwen3vl`, picked by the weight
  file) isn't covered.
- `CommonPipeline.check_same_size_latents(inputs)`: the mixed-size error, now shared by Z-Image, Ernie and Ideogram 4.

### MOSS-Image (2026-12-12)

Done, on the generic spec; `test_moss_image.py`. What came up:
- **Bug fixed: image positions depended on the other captions of the micro-batch** (the Z-Image / Ernie
  problem). The image sits after the text on RoPE's f axis, at the padded text length; ComfyUI inference, which
  never pads, puts it at the caption's own length. `InitialLayer` now builds the image part of the RoPE tensor per
  sample (it was shared across the batch). Caught by the padding test.
- **Bug fixed: pipeline parallelism would crash** at the boundary before `FinalLayer` (it ignores the RoPE and
  modulation tensors). The last block sends only what `FinalLayer` uses.
- Caption padding in the text encoder is right: Qwen3.5's tokenizer and encoder agree on the pad token.
- Random init: Qwen3.5's vision tower sizes come from a module-level table (`QWEN35_MODELS`), not the config, so
  `init_random_text_encoder(vision_config, ...)` swaps the table entry while it builds; with the real sizes, every
  test would build a ~400M-parameter vision tower. Overriding `num_hidden_layers` needs a matching `layer_types`
  (linear / full attention), and the full-attention `head_dim` (256) stays: its rotary part must match
  `mrope_section`. Qwen-Image-2.1's text encoder (Qwen3-VL, `QWEN3VL_VISION`) has the same vision table.
- Timestep and output convention checked against ComfyUI's model (flow, timestep in [0, 1], no sign flip).

### Qwen-Image 2.1 (2026-12-12)

Done, on the generic spec; `test_qwen_image21.py`. What came up:
- **Bug fixed: the target image's position depended on the other captions of the micro-batch** (as MOSS): its
  frame position was the padded text length. Now each sample's own text length, as in ComfyUI inference; the RoPE
  tensor is built per sample. Diffusers' `QwenImage21Pipeline` does what we did before for a batch of prompts
  (one position table for the batch, image after the padded text), so ComfyUI and Diffusers only agree at batch
  size 1; we follow ComfyUI (the rule: train as ComfyUI inference runs).
- **Bug fixed: pipeline parallelism would crash** at every stage boundary: the RoPE tensor didn't require grad,
  `mod_zeros` (a constant) can never get a gradient, and the last block sent `FinalLayer` tensors it ignores. RoPE
  requires grad, each block builds the zeros itself, and the last block sends only what `FinalLayer` uses.
- Text encoder: ComfyUI's Qwen3-VL pads on the right with the token the encoder masks, so real tokens come out as
  encoded alone; Diffusers pads on the left with position ids from the mask, the same result. ComfyUI drops the
  system turn by the first caption's tokens for the whole batch, which is right only because padding is on the
  right (same template prefix for every caption).
- Random init: Qwen3-VL's vision tower sizes come from a table (`QWEN3VL_VISION`), swapped while building, as for
  MOSS; its DeepStack layer indexes must be below the tiny depth. The VAE is a Wan 2.2-layout VAE with RGBA
  channels (ComfyUI pads RGB with an opaque alpha); its widths come from the weights, so it can be narrow.
- Timestep and output convention checked against ComfyUI's model.

### Krea 2 (2026-12-12)

Done, on the generic spec; `test_krea2.py`. An image model with a video VAE (the Qwen-Image VAE, Wan 2.1 layout):
latents are `[C, 1, H, W]`. What came up:
- **Bug fixed (would have hit any video-VAE image model): `_spec_encode_latents` squeezed the frame axis.**
  ComfyUI's video VAEs read a 4D batch as the frames of one video, so a caching batch of several images would have
  been encoded as one video (temporally compressed). It now keeps the frame axis for `is_video_vae` models, as the
  legacy preprocessing (`support_video=True`) did. (Superseded 2026-12-12: decided from the loaded VAE, see
  HunyuanVideo 1.5.) dataset_v2 skips video files for Krea 2 (`supports_video` is
  off; the legacy path would have tried them).
- **Bug fixed: the text fusion transformer attended to the padding** of a micro-batch's shorter captions (ComfyUI
  passes `mask=None`, never padding). The text mask now goes to its refiner blocks, as in Diffusers' Krea 2. Image
  positions don't depend on text length (text at 0, image at (0, h, w)), so nothing else to fix there.
- **Bug fixed: pipeline parallelism would crash** at the boundary before `FinalLayer` (it ignores `tvec` and the
  RoPE tensor). The last block sends only what `FinalLayer` uses.
- Text encoder: ComfyUI's Krea 2 encoder strips the template prefix from the hidden states and the attention mask
  together, and pads on the right, so captions come out as encoded alone. (Diffusers pads in the middle,
  `[prefix | prompt | PAD | suffix]`, masked with positions counting real tokens only: the same result.)
- Test harness: `latent_frames = 1` in the shared class for latents with a frame axis; `padding_atol` per model,
  because Krea 2's tiny random text fusion has large activations (largest difference 0.13 masked vs 1.4 unmasked;
  the default 0.02 stays for the others, where it catches the reverted position fixes and a relative-norm check
  didn't).
- Random init: Qwen3-VL-4B's vision table swapped while building (as Qwen-Image 2.1), 36 layers (taps up to the
  35th); the VAE's width comes from the weights.
- Timestep and output convention checked against ComfyUI's model.

### Lumina 2 (2026-12-12)

Done, on the generic spec; `test_lumina_2.py`. The first BasePipeline model. What came up:
- **Bug fixed (dataset_v2 only): constructing the pipeline loaded the transformer, VAE and text encoder.**
  `cache_dataset.py` builds the pipeline just for its spec and pickles it into one process per GPU, so every caching
  process would have received the 2B transformer and Gemma 2 2B. The VAE and text encoder now load lazily (properties,
  as in Cosmos-Predict2), the transformer in `load_diffusion_model()`. Caching drops each encoder after use.
  `CommonPipeline.num_text_encoders()` (default `len(get_text_encoders())`) lets `default_dataset_spec()` count
  them without loading.
- Text: the legacy format, every caption padded to 256 tokens (`prompt_embeds`, `prompt_masks`), so micro-batches
  stack. Padding is already invisible: right padding with the mask, per-sample text and image positions from the
  mask, and the attention masks cover the padding. Both padding tests pass, and they fail with positions from the
  padded length. Matches ComfyUI inference otherwise too: ComfyUI's text and image positions are shifted by +1
  (RoPE is relative, so the same attention), the model gets 1 - t, and the output sign agrees.
- Pipeline parallelism: `FinalLayer` ignored the mask (bool) and the complex RoPE tensor. Neither needs a gradient,
  so it didn't crash, but the last block now sends only what `FinalLayer` uses.
- Test harness: the shared tests moved to `image_model_tests.ImageModelTests`, with hooks for non-ComfyUI pipelines
  (`model_config`, `diffusion_model`, `encoders_loaded`, `encoder_modules`, the text output keys, and a fixed
  `text_seq_len`). `ComfyImageModelTests` is now a small subclass. The diffusion padding test now cuts the unpadded
  batch to the caption's length: with fixed-length text, the old version compared two batches padded the same way,
  so it couldn't catch positions taken from the padded length. The legacy differential test seeds both VAE calls
  (Lumina's VAE function samples the latent distribution), runs the legacy text encoder on the GPU, and allows 1e-3
  for float32 VAEs (`float32_vae`), as the Cosmos test does.
- Random init: NextDiT zero-initializes its output layers, which leaves every gradient zero, so the tiny model goes
  through `randomize_parameters`. `norm_final` is unused (kept only so saved models have the key ComfyUI expects).
- **Needs flash-attn**: the vendored Lumina 2 code imports it. `test_lumina_2.py` skips without it. The venv here
  doesn't have it; the tests ran with a build in a scratch directory on `PYTHONPATH`. (Superseded: see below.)

**Moved to ComfyPipeline (2026-12-12, decided by the user)**, to drop the flash-attn requirement. ComfyUI's NextDiT is
the same model Z-Image trains (identical parameter names and shapes, except the unused `norm_final`), so
`Lumina2Pipeline` subclasses `ZImagePipeline`: ComfyUI's model, VAE and Gemma 2 2B text encoder (`lumina2` type),
SDPA attention, and quantized-weight training (`diffusion_model_dtype`). The `Lumina_2` submodule and
`configs/gemma_2_2b` are gone. What came up:
- **Config break (decided by the user: error, no mapping):** `transformer_path` / `llm_path` / `vae_path` became
  `diffusion_model` / `text_encoders` / `vae`; the old keys raise an error naming the new ones. The weight files are
  the same ComfyUI files. `lumina_shift` is kept (`resolution_shift_option`; Z-Image's is `flux_shift`). Saved LoRAs
  have the same keys; full saves no longer contain `norm_final.weight`, which ComfyUI doesn't have.
- Text: ComfyUI's encoder, as at inference: captions unpadded (variable length in the cache, like Z-Image), no
  truncation at 256 tokens any more. Z-Image's input code strips each caption's padding, and Lumina 2 has no pad tokens.
- **Matches ComfyUI's forward exactly** (one sample, a throwaway comparison: difference 0.0) with the RoPE frequencies
  in float32, as ComfyUI and the previous Lumina code have them. Z-Image's `InitialLayer` casts them to bfloat16
  (0.4% output differences vs ComfyUI); that cast came with "Fix pipeline parallelism for real this time" (82a4688)
  for a hang with `pipeline_stages >= 3`, most likely the DeepSpeed recv-buffer dtype bug fixed later in
  `utils/patches.py` (27eab43). Lumina 2 kept float32. (Later the same day the cast was removed for Z-Image too, after
  training it with 3 and 4 pipeline stages on 4 GPUs: see `docs/future_work.md`.) Z-Image also differs from
  ComfyUI's forward by ~0.016 without the cast: not investigated.
- Tests on `ComfyImageModelTests`. The tiny Gemma's tokenizer is AuraFlow's SentencePiece model (ComfyUI takes Gemma's
  from the weight file; T5's has no BOS, which Gemma's tokenizer adds).

### AuraFlow (2026-12-12)

Done, on the generic spec; `test_auraflow.py`. What came up:
- **Lazy VAE and text encoder**, as for Lumina 2: the constructor loaded both. They now load on first access of
  `self.vae` / `self.text_encoder` (properties that fill the Diffusers pipeline's slots), and caching drops them after
  use. The transformer already loaded in `load_diffusion_model()`.
- **Bug fixed (dataset_v2 only): the spec couldn't be unpickled.** `__getattr__` forwards to `self.diffusers_pipeline`;
  on an empty instance (pickle looks up `__setstate__` before restoring `__dict__`) that recursed forever, so
  `cache_dataset.py` would have crashed. It now raises `AttributeError` for dunders and before `diffusers_pipeline`
  is set. `test_spec_pickles` fails without it. (`sd3` has the same `__getattr__`.)
- Text: matches ComfyUI inference for base AuraFlow. Every caption is padded to `max_sequence_length` with zeroed
  embeddings and the model has no text mask, so the padding is part of the input; ComfyUI also pads to at least 256
  tokens and zeroes the padding. Token IDs are the same as ComfyUI's tokenizer (EOS 2, pad 1), except a leading
  double space. No micro-batch padding to get wrong (fixed length), so the diffusion padding test is skipped.
- **Open question (not changed): Pony V7 with `max_sequence_length = 768`** (as the docs suggest) trains on 768
  tokens of padding, but ComfyUI inference pads to 256 (or the caption length if longer), and the model attends to
  the padding. Captions over `max_sequence_length` are truncated in training; ComfyUI doesn't truncate.
- Timestep (t in [0, 1], times 1000, cos first) and output (noise - x0, no sign flip) match ComfyUI.
- The fingerprint of the text embeddings includes `max_sequence_length`.
- Test harness: `text_mask_key = None` for text without a mask (the padding tests derive it from the nonzero rows,
  the diffusion one is skipped); `supports_full_fine_tune_saving = False` (AuraFlow has no `save_model`);
  `adapter_peft_config = False` (Diffusers' `save_lora_weights` writes no `adapter_config.json`); the saving helpers
  skip plain functions in `to_layers()`.

### SD3 (2026-12-12)

Done, on the generic spec; `test_sd3.py`. Three text encoders (CLIP-L, CLIP-G, T5). What came up:
- **Lazy components**, as for AuraFlow, and the same `__getattr__` unpickling fix (`test_spec_pickles` fails
  without it). The constructor loaded the whole Diffusers pipeline from `diffusers_path` except the transformer. Now
  the Diffusers pipeline starts empty, and the VAE and each text encoder (with its tokenizer) load from their
  `diffusers_path` subfolders on first access, one at a time: caching loads and drops each text encoder on its own,
  where the legacy code held all three (T5-XXL included) at once.
- **The text encoding is ours now, not Diffusers'.** Diffusers' `_get_clip_prompt_embeds` (for CLIP-G) and
  `_get_t5_prompt_embeds` read `self.text_encoder.dtype` (CLIP-L's), so they fail once CLIP-L is unloaded.
  `_encode_clip` / `_encode_t5` do the same tokenization and encoding; checked bit-identical to Diffusers' functions
  with all three loaded (a truncated caption included).
- **`default_dataset_spec()` with several text encoders**: it named every one `text_encoder`, which the spec
  rejects. The others are now `text_encoder_2`, `text_encoder_3` (store folders `te_<i>_<name>`); the first keeps its
  name, so existing caches stay valid.
- Text: every caption is padded to a fixed length (CLIP 77, T5 256) and the model has no text mask, so there is no
  micro-batch padding to get wrong (the diffusion padding test is skipped). CLIP matches ComfyUI (penultimate layer,
  CLIP-L padded with EOS, CLIP-G with `!`). **Not changed: T5 is padded to 256 tokens (Diffusers' default) but to 77
  in ComfyUI** (`T5XXLTokenizer(min_length=77)`, no mask), the same kind of difference as Pony V7. Also not checked:
  ComfyUI uses CLIP-L's unprojected pooled output for SD3 (`return_projected_pooled=False`), Diffusers the projected
  one; that only differs if SD3's CLIP-L projection isn't the identity (needs the real weights to check).
- Test harness: a model can override `make_text` (SD3 builds all five text fields); `text_padding_zeroed` for
  maskless text whose padding is zero (AuraFlow) vs not (SD3's CLIP); the legacy differential test checks every
  text encoder.

### Chroma (2026-12-12)

Done, on the generic spec; `test_chroma.py`. What came up:
- **Lazy components**, as for SD3: the constructor loaded the Flux pipeline from `diffusers_path` (VAE, CLIP-L, T5);
  now the VAE and T5 (with its tokenizer) load on first access. CLIP-L, which Chroma never uses, isn't loaded at all.
  The same `__getattr__` unpickling fix, and `__getstate__` drops both offloaders (`offloader_double`,
  `offloader_single`; the base class only drops `offloader`). `test_spec_pickles` fails without either.
- **Bug fixed: the text mask was shared across the micro-batch.** The mask was built as
  `mask.float().T @ mask.float()` on the `(B, L)` mask, one `(L, L)` mask for the batch (the union): with a
  micro-batch size above 1, a short caption attended to positions that are text in another sample. It is now per
  sample, `(B, 1, L, L)`, broadcast over heads instead of repeated. `test_text_padding_of_other_samples_is_invisible`
  (Chroma-only) fails with the old mask. The code came from Chroma's training code (`submodules/flow`, unchanged
  upstream), whose T5 has the same construction; its example config trains one sample per micro-batch
  (`train_minibatch: 1`), where it is correct.
- **Bug fixed: pipeline parallelism would crash.** After the double blocks, `txt` was passed along only for its
  length, and `FinalLayer` ignored `pe`: both got no gradient. A length tensor replaces `txt`, and the last single
  block sends only what `FinalLayer` uses.
- **Text padding (decided by the user, 2026-12-12): kept as Chroma was trained.** T5 runs with the attention mask,
  and the DiT attends to the caption, EOS and one padding token (`modify_mask_to_attend_padding(..., 1)`), as in
  Chroma's training code (`attn_padding=1`) and Diffusers since PR #12508. ComfyUI native can't reproduce training
  exactly: its Chroma T5 has no mask and the DiT gets none, so with `T5TokenizerOptions` `min_padding=0` (the
  default, and the official workflow's setting) the DiT lacks the padding token, and with `min_padding=1` (which the
  workflow's note calls "the official way") real tokens attend to the unmasked padding token inside T5. One more
  small difference from training: flow's T5 fully masks the padding token's row, which in effect makes it attend
  uniformly to all 512 positions; HF T5 (ours, Diffusers) attends to the real tokens. The generic diffusion padding
  test was a strict xfail for this (`padding_atol = 0.2`: rounding ~0.06, the padding token ~1, the old mask ~3).
  Replaced 2026-12-13 by direct tests: a caption cut to itself plus one padding token predicts as padded to 512 (0.06),
  and cut to itself alone it doesn't (1.05). Each fails with 0 or 8 attended padding tokens (checked).
- Full fine-tuning never trains `distilled_guidance_layer`: it runs under `no_grad` on purpose, as in the training
  code. Listed as unused in the test.
- Random init: the modulation layout is fixed (344 rows for 19 double and 38 single blocks), so a tiny model works
  with at most that many blocks.
- Test harness: `test_dataset_path` checks only the batch size of the first model input (Chroma packs latents).

### Flux / Flux Kontext (2026-12-12)

Done, on the generic spec with its own `_spec_encode_latents` for references; `test_flux.py`. What came up:
- **Lazy components**, as for Chroma: the constructor loaded the transformer and the whole Diffusers pipeline. Now
  the VAE, CLIP-L and T5 (each with its tokenizer) load on first access, and the transformer (with
  `bypass_guidance_embedding`, `fuse_adapters` and the dtype casts) in `load_diffusion_model()`. The same
  `__getattr__` unpickling guard and `__getstate__` without the offloaders. `get_call_text_encoder_fn` compares with
  the Diffusers pipeline's attributes (`self.text_encoder` would load CLIP), and T5 gets its dtype passed: Diffusers'
  `_get_t5_prompt_embeds` otherwise reads CLIP's dtype, and CLIP is unloaded while T5 caches (crashed caching).
- **References (control_path)**: `RefSizing('match_target')`, as the legacy code resized the control image to the
  target. The latent record always has `ref_latents`, a list per item (`[]` without references), so directories with
  and without `control_path` collate together. `prepare_inputs` still accepts the legacy `control_latents` (stacked,
  one per item) while the legacy path exists. The differential test checks reference preprocessing and encoding
  against the legacy code.
- **New: several references per item** (`control_path` as a list in dataset_v2). Positions as ComfyUI's default
  ("offset") method, which chained ReferenceLatent nodes use: index 1, side by side along the shorter side. One
  reference gets the same positions as before (index 1, no offset).
- **New: mixed reference counts in a micro-batch.** The legacy code built every batch from one directory; dataset_v2
  batches are bucket-pure but mix directories, so the documented setup (an edit directory next to a t2i directory)
  can put items with and without a reference in one micro-batch. Missing references are zero latents masked out as
  attention keys (`key_mask`, a bool tensor through the layers; zero-width when nothing is masked, so the common case
  runs attention without a mask). `test_missing_references_are_invisible`: differences ~0.05 with the mask (bfloat16
  rounding; outputs ~5), ~0.6-1 without. Not verified with real pipeline parallelism over DeepSpeed (the stage
  boundary test passes; NCCL sends a zero-width bool tensor fine).
- **Bug fixed: pipeline parallelism would crash.** The last single block sent the text states and RoPE tensors, which
  `OutputWrapper` ignores. It now sends only what `OutputWrapper` uses.
- `load_adapter_weights` accepts a `Path`. It creates the LoRA itself (Diffusers' `load_lora_weights`, which
  `configure_adapter` skips for `init_from_existing`), so the saving test loads the adapter into a fresh model
  (`check_adapter_saving(load_back=...)`). Full models are saved in the BFL format: the test loads the saved state dict
  strictly into ComfyUI's Flux module of the same size (after ComfyUI's key renaming; built, never run).
- **Text vs ComfyUI (noted, not changed):** T5 is padded and truncated to 512 tokens (Diffusers' default) and the DiT
  has no text mask, so it attends to the padding. ComfyUI pads T5 to at least 256 and doesn't truncate. As for SD3.

### Wan (2026-12-12)

Done, on the generic spec (now also for video models: `default_dataset_spec()` caches videos when the model has a
`framerate`, with `round_frames` and both in the latent fingerprint); `test_wan.py`. The first video model on v2.

**Moved to ComfyPipeline, decided by the user**, to drop the flash-attn requirement (the vendored Wan code called
flash-attn directly). Considered: patching the vendored attention to SDPA (small, but keeps ~4,500 lines of vendored
model, T5, CLIP, VAE code and the original checkpoint folder), or ComfyUI's transformer only. ComfyUI's Wan has the
same parameter names for every supported variant (checked: Wan 2.1 t2v 1.3B / 14B, i2v, flf2v, Wan 2.2 5B), so saved
LoRAs and models are unchanged. `models/wan/` is gone except the Wan 2.1 VAE, now `models/wan_vae.py`, which
Cosmos-Predict2 / Anima use and which stays Apache 2.0 (AGENTS.md).
- **Config break (the user: old configs error).** `ckpt_path`, `transformer_path`, `llm_path`, `transformer_dtype`,
  `text_encoder_fp8` and `cache_text_embeddings` raise an error naming the replacement: `diffusion_model`, `vae`,
  `text_encoders` (type `wan`), `clip_vision` (Wan 2.1 i2v / flf2v), `diffusion_model_dtype`.
  `cache_text_embeddings = false` (T5 at train time) is dropped (the user).
- **Variant detection** from the diffusion model file's header (names and shapes, as ComfyUI's model detection), in
  the constructor, so caching knows whether to encode the i2v conditioning without loading the model. Unsupported
  variants (VACE, camera, S2V, ...) error. Cache names as before (`wan`, `wan_i2v`, `wan_flf2v`, `wan2.2_i2v`,
  `wan2.2_5b`), except SkyReels V2: its 24 fps was detected from the checkpoint folder name; now a `framerate` key
  (the user), which is in the latent fingerprint.
- **Text as ComfyUI:** UMT5 pads to 512 tokens and zeroes the padding's embeddings. The cache keeps the tokens (padded
  to the batch's longest, with the mask); `prepare_inputs` pads to 512 with zeros. Checked: equal to ComfyUI's
  512-token encode (~3e-6). The tests need a tokenizer with UMT5's pad / end tokens (0 / 1): T5's
  (`configs/t5_old/spiece.model`); with AuraFlow's (end 2) ComfyUI masks nothing.
- **i2v / flf2v conditioning as ComfyUI's WanImageToVideo / WanFirstLastFrameToVideo nodes**: the given frames, gray
  (0.5) elsewhere, through the VAE; CLIP vision of the frame(s) as CLIPVisionEncode (center crop; the original code
  resized without cropping). **Bug fixed:** the flf2v mask marked all 4 channels of the last latent frame; ComfyUI
  (and the original Wan code) mark only the last (the 4 channels are the 4 video frames in a latent frame).
- **vs ComfyUI's forward** (throwaway check, tiny random models, t2v / i2v / flf2v / Wan 2.2 i2v): the first layer
  matches exactly; outputs differ by one bfloat16 step at most (0.03 on ~4, mean 0.004), because our layers run under
  autocast: ComfyUI's own forward under autocast differs from itself without by the same amount.
- **`deepspeed train.py`** on tiny random models and videos (throwaway harness): t2v on 1 GPU and on 4 pipeline
  stages (same loss), i2v on 2 stages and on 2 stages x 2 data parallel.
- Not tested: real weight files, the 5B with its VAE (ComfyUI builds the Wan 2.2 VAE at full width, too big for the
  tests; its diffusion model is tested).

### HunyuanVideo (2026-12-12)

Done, on the generic spec (`framerate` 24); `test_hunyuan_video.py`. HunyuanVideo 1.5 is a separate model type (below).

**Moved to ComfyPipeline, decided by the user** (kept for its historical value), to drop flash-attn (the original
model code, `submodules/HunyuanVideo`, called flash-attn's varlen attention). The submodule, its text encoder patch
in `utils/patches.py`, `loguru` (only it used it) and `tools/hunyuan_video_vae_test.py` are gone.
- **Config break (old configs error):** `ckpt_path`, `transformer_path`, `vae_path`, `llm_path`, `clip_path` and
  `transformer_dtype` raise an error naming the replacement: `diffusion_model`, `vae`,
  `text_encoders = [{paths = [clip_l, llava_llama3], type = 'hunyuan_video'}]`, `diffusion_model_dtype`. Only the
  t2v model; I2V / SkyReels I2V files error at load.
- **Saving in ComfyUI's format (the user).** ComfyUI renames some of the original parameters (`img_attn_qkv` ->
  `img_attn.qkv`, `mlp.fc1` -> `mlp.0`, `_mod.linear` -> `_mod.lin`, ...). LoRAs are now `diffusion_model.` + ComfyUI's
  names (were `transformer.` + the original names); full fine-tuning, not supported before, saves a ComfyUI file
  (checked: loads strictly into ComfyUI's model). LoRAs of earlier versions still load with `init_from_existing`:
  `ComfyPipeline.convert_adapter_state_dict` (new hook) applies ComfyUI's own renaming
  (`supported_models.HunyuanVideo.process_unet_state_dict`).
- **Text as ComfyUI:** CLIP-L pooled plus LLaVA-LLaMA-3's third-to-last hidden state, with ComfyUI's prompt template
  cropped off. Captions are encoded one at a time: ComfyUI finds the crop positions in the batch's first caption only.
  Images now get the video template too (ComfyUI has only that one; the original code had an image template).
  `models/base.py`'s patched `encode_token_weights` (one prompt per section) asserted there was no pooled output; it
  now returns one per prompt.
- **Text refiner mean:** ComfyUI's `TokenRefiner` averages over all text tokens, which is the caption's tokens when
  it encodes one prompt unpadded. Training batches pad captions, so the layer averages over the caption's tokens only
  (as the original model did with its mask). Without that, padding changed the output by ~0.26.
- **Guidance:** `guidance` (default 1.0, as before) goes to the guidance embedder on ComfyUI's scale (ComfyUI's default
  is 6.0); the original code's `guidance * 1000` was the same value on the original's scale.
- **vs ComfyUI's forward** (throwaway check, tiny random model, 3 latent frames): one bfloat16 step at most (0.03 on
  ~4.8, mean 0.006), as Wan, autocast. The same with ComfyUI's own (unpatched) `DoubleStreamBlock` /
  `SingleStreamBlock` forwards, which `utils/patches.py` replaces for Chroma (in-place additions break autograd).
- **`deepspeed train.py`** on tiny random models, videos and one image (throwaway harness): LoRA on 1 GPU and on 4
  pipeline stages (same loss), full fine-tuning on 2 stages x 2 data parallel.
- Not tested: real weight files. The tests' VAE is full width (ComfyUI builds the HunyuanVideo VAE at its real size),
  built once per module.

### HunyuanVideo 1.5 (2026-12-12)

Done, on the generic spec (`framerate` 24); `test_hunyuan_video_15.py`. Already on ComfyPipeline. Text-to-video only,
as before (image-to-video files train as text-to-video, with ComfyUI's empty image conditioning).
- **Token order bug, fixed before the port** (`cbed878`): positions and text mask were built image-first, ComfyUI's
  blocks are text-first (since its refactor of 2026-02-13; our submodule has had it since `518ba04`, 2026-04-12).
- **Text refiner: two bugs with padded batches, fixed** (as in HunyuanVideo's port): it got the boolean text mask,
  which ComfyUI's `IndividualTokenRefiner` ORs into a pairwise mask, so caption tokens attended to the padding; and
  ComfyUI's mean over all tokens included the padding. Now `token_refiner` (shared with `hunyuan_video.py`): additive
  mask, mean over the caption's tokens. Throwaway check, tiny random model: a caption padded in its batch matches
  ComfyUI's forward on it alone to one bfloat16 step (0.03 on ~4); the old refiner call was 0.09 off. Without padding,
  no change.
- **ByT5 (quoted text) bug, fixed:** the caching function took the ByT5 lengths after padding (its tokenizer's
  `min_length` set to the batch's longest), so the padding counted as caption tokens. It also left the tokenizers'
  `min_length` at the last batch's longest, so later batches padded at least that much. Now lengths come from the
  unpadded tokens and `min_length` is restored. Captions without quotes get no ByT5 tokens (as ComfyUI).
- **Cache keys:** `text_embeds_0`, `attention_mask_0`, `byt5_embeds_0`, `byt5_attention_mask_0` (were without `_0`);
  `prepare_inputs` cuts each to its caption and pads to the micro-batch's longest (`repad_text`, shared).
- **VAE batch shape, now automatic for every ComfyPipeline model.** The legacy preprocessing made pixels 5D for
  models with `support_video` (images as one frame) and `patch_comfy_vae` lets ComfyUI's VAE take them. dataset_v2's
  pixels are always 5D, and `_spec_encode_latents` squeezed the frame axis unless `is_video_vae` was set: a flag for
  `--test_sample` (Krea 2, MiniMax H3), not the same as `support_video` (HunyuanVideo 1.5 and Qwen-Image had
  `support_video` without it; Wan and HunyuanVideo had it added in their ports). For this VAE a 4D batch is one
  video's frames. Now `ComfyPipeline.vae_takes_frames()` decides from the loaded VAE: 5D when its `latent_dim` is 3
  (video VAEs), 4D otherwise; `is_video_vae` is back to only sampling (removed from Wan and both HunyuanVideos, which
  don't sample). BasePipeline models still use `is_video_vae` (none sets it). The tests' random VAE is
  the HunyuanVideo 1.5 one (`decoder.conv_in.conv.weight`, causal, handles videos), full width, built once per module;
  the Qwen2.5-VL vision tower is full size too (ComfyUI fixes it).
- **Pipeline parallelism:** the last block now passes on only what the final layer uses. Its text branch
  (`txt_attn.proj`, `txt_mlp`) never reaches the output (no single blocks follow), so LoRA leaves it out
  (`get_target_modules`); full fine-tuning has it without gradients, as `vision_in` (kept in the first layer so saved
  models have it: checked, the saved model loads strictly into ComfyUI's).
- **`deepspeed train.py`** on tiny random models, videos (some captions with quoted text) and one image (throwaway
  harness): LoRA on 1 GPU and on 4 pipeline stages (same loss), full fine-tuning on 2 stages x 2 data parallel.
- Not tested: real weight files.

### Flux 2 (2026-12-12)

Done, on the generic spec plus references, as Flux Kontext (`_spec_encode_latents` adds `ref_latents`, one list per
item; `RefSizing('match_target')`, as the legacy code resized control images); `test_flux2.py`, Klein 4B and Dev.
Already on ComfyPipeline.
- **Bug fixed: the 32B (Dev) model trained on other text than ComfyUI gives it.** ComfyUI's `Flux2.extra_conds` pads
  text shorter than 512 tokens with zeros in front, and the DiT attends to everything (no text mask). The legacy
  code gave the DiT each caption's tokens first (text positions from 0), then its caching batch's padding (pad
  token outputs, not zeros), cut to 512, and no zeros in front. Now `prepare_inputs` builds what ComfyUI builds:
  each caption cut to its own tokens (`attention_mask_0`), zeros in front up to 512. Klein's tokenizer pads every
  prompt to 512 pad tokens, whose outputs the DiT sees: the caching function keeps those as caption tokens (the
  mask covers them), so Klein's input didn't change, except for captions longer than 512 tokens, which were cut and
  now aren't (as ComfyUI). Longer captions in a micro-batch pad the others at the end, masked as attention keys.
- **Bug fixed: the pipeline didn't pickle.** The 32B text encoder fix (tokenizer `pad_left`, the LLM's pad token)
  wrapped the loader in a closure; now set in the caching function.
- **References:** ComfyUI's default for Flux 2 ("index"): reference j at position index 10 (j + 1), each on its own
  grid, after the image tokens (the legacy code had the single reference at 10, the same). Items with fewer
  references (directories with and without `control_path` share buckets) get zero latents, masked as attention keys
  (one mask over text, image and references, empty when nothing is masked). `control_latents` (legacy caches) still
  works. Throwaway check, tiny random Klein and Dev models: our layers vs ComfyUI's forward on each item alone, with
  short and over-512 captions and 0 to 2 references, masked or not: within 0.04 (Klein) and 0.08 (Dev) on outputs of
  ~4; ComfyUI's own forward with vs without autocast differs by 0.047 on the worst case. Same with patched and
  unpatched flux blocks.
- **Pipeline parallelism:** the last double block no longer passes its modulation tensors (the single blocks have
  their own), the last single block only what the final layer uses. Only global modulation is kept (every Flux 2
  file has it).
- **Variant detection** reads only `img_in.weight`'s shape from the file header, so tests use a stub file with that
  one tensor. Names (cache directories) unchanged: `flux2`, `flux2_klein_4b`, `flux2_klein_9b`.
- Guidance stays 1.0 in training, as before (ComfyUI's default for Dev is 3.5; Klein has no guidance embedding).
- **`deepspeed train.py`** on a tiny random Klein 4B, one directory with control images and one without, sharing
  buckets (throwaway harness): LoRA on 1 GPU and on 4 pipeline stages (same loss), full fine-tuning on 2 stages x 2
  data parallel. Saved LoRA keys have the `diffusion_model.` prefix; the full model loads strictly into ComfyUI's.
- Not tested: real weight files, Klein 9B beyond variant detection.

### Qwen-Image and Qwen-Image-Edit (2026-12-12)

Done, and moved from Diffusers to ComfyPipeline (by the user: ComfyUI files, old config keys error, inputs as ComfyUI
builds them); `test_qwen_image.py` (text-to-image, Edit, Edit-2511). The Diffusers code couldn't load ComfyUI's VAE
or fp8_scaled files, and didn't support Edit-2509 / 2511. `configs/qwen_image/` (Diffusers configs, tokenizer and
processor) is removed. Saved LoRA keys don't change (ComfyUI's and Diffusers' parameter names are the same), so
earlier LoRAs load. What changed in training, by the user's choices (all ComfyUI's behavior):
- **Edit modes** (`edit_mode` in `[model]`, required when the dataset has references): `edit` encodes as
  `TextEncodeQwenImageEdit` (one reference, the original Edit template), `edit_plus` as
  `TextEncodeQwenImageEditPlus` (2509 and 2511: several references, "Picture N:" before the caption, its template).
  2509 and the original Edit files can't be told apart, so it's a config key. 2511's reference method
  (`index_timestep_zero`: reference tokens modulated as at timestep 0) comes from the file's marker buffer, as in
  ComfyUI; full fine-tunes save the marker back (the saver only saves parameters).
- **Reference sizing as ComfyUI's nodes:** references keep their own aspect ratio at about 1024x1024 pixels for the
  latent (`edit`: rounded to whole pixels, then the VAE crops to multiples of 8; `edit_plus`: multiples of 8), and at
  1024x1024 (`edit`) or 384x384 (`edit_plus`) for the vision-language model. The legacy code resized the reference
  latent to the target's bucket. New in dataset_v2: `RefSizing.round`, a rounding multiple other than the spec's
  (key unchanged when unset, so existing caches keep their keys). Only the resampling filter differs from ComfyUI.
- **References of different sizes and counts in a micro-batch:** prepare_inputs patchifies them per item (ComfyUI's
  `process_img`, reference j at index j + 1, each grid centered), pads to the longest and masks the padding as
  attention keys. ComfyUI's Qwen-Image attention only takes a text mask, so a wrapper of its attention function
  (module global in `comfy.ldm.qwen_image.model`) takes a full key mask from `transformer_options`.
- **Text with images is encoded one caption at a time:** ComfyUI's Qwen2.5-VL computes the image's position ids for
  one prompt (no batch index). Captions without references are batched (end padding, masked; the LLM is causal).
- **Positions as ComfyUI:** text positions start after half the image's longest side; image grids centered with
  ComfyUI's rounding (Diffusers' differed by one for odd patch counts). Inputs and RoPE frequencies cast to the model
  dtype first, as ComfyUI does.
- **Bug fixed (`models/base.py`): our 5D crop patch of ComfyUI's VAE cropped the frame axis.**
  `_vae_encode_crop_pixels` narrowed dims 1 and 2, which for [B, F, H, W, C] are frames and height. Only images
  that aren't multiples of the VAE's factor need cropping, which dataset sizes never are; `edit` references are the
  first. Now it narrows height and width.
- **Pipeline parallelism:** the last block passes on only what the final layer uses; its text output is unused, so
  LoRA leaves out `attn.to_add_out` and `txt_mlp` of the last block (full fine-tuning: no gradients there).
- Throwaway check, tiny random models: our layers vs ComfyUI's forward on each item alone, text-to-image with padded
  text, Edit with references of different sizes and items without, 2511 with 1 and 2 references: within one bfloat16
  step (0.06 on outputs ~8). ComfyUI with the plain `index` method on the 2511 cases: 0.3 to 0.57 off.
- **`deepspeed train.py`** on tiny random models, a directory with control images of three aspect ratios and one
  without, sharing buckets (throwaway harness): `edit` LoRA on 1 GPU and on 4 pipeline stages (same loss), `edit_plus`
  2511 full fine-tuning on 2 stages x 2 data parallel (the saved model has the 2511 marker).
- The legacy dataset path (`legacy_dataset = true`, test-only) still works for text-to-image, not for edit datasets.
- Not tested: real weight files; the vision-language model's image tokens against Diffusers.

### `cache_dataset.py`: GPU 0 memory and failing ranks (2026-12-13)

Found caching 3000 images of 1-5 MP with the real Anima weights on 4 GPUs (looking for a hang the user saw, which
didn't reproduce):
- **Every process held a CUDA context on GPU 0.** Importing a model imports ComfyUI's `model_management`, which
  initializes CUDA on the current device. The main process built the model to get the spec, and each rank imported
  the model while unpickling its arguments, before selecting its GPU: 4 x 386 MiB on GPU 0, and rank 0 ran out of
  memory encoding 1024px batches. Now `run_caching` sends the spec as bytes and each rank unpickles it after
  `set_device`; `cache_dataset.py` passes a spec factory (`functools.partial(spec_from_training_config, config)`),
  which each rank calls, so the main process never imports the model. One context per GPU, checked with
  `nvidia-smi`.
- **A failed rank let the others work on.** After rank 0's out-of-memory error its process took 66 s to exit, shutting
  down DataLoader workers (which abort on exit) while ranks 1-3 kept caching; `mp.spawn` stops the others only once
  the failed process is gone, and a rank whose exit hung would have left the rest to block at the next barrier. Now
  a spawned rank that raises prints its traceback and exits at once (`_fail_fast`, `os._exit`), before any cleanup
  (the DataLoader iterators are named locals, so unwinding doesn't shut their workers down first); the store
  writers' commits on the way out still run. `run_caching` raises `CachingError` with the first failure recorded
  (not a knock-on error such as gloo's "Connection closed by peer" in a rank at a barrier), and `cache_dataset.py`
  prints it. Checked with a real out-of-memory error on one of 4 GPUs (another process filling GPU 2): every rank
  stopped within a second. CPU tests in `tests/dataset_v2/test_caching.py`.

### MiniMax H3 and MiniMax-H3-Image (2026-12-12)

Done, text-to-video (with audio) and text-to-image only (by the user: no first/last-frame or reference conditioning).
`test_minimax_h3.py`: the shared ComfyUI model tests for three variants (the video model, its curve-form adaLN as in
the pruned checkpoints, and MiniMax-H3-Image with stacked PDD heads), plus video with and without audio, batches
mixing caption lengths and audio, CFG-augmented training under each checkpointing mode, the dataset path with videos
with and without an audio track, and a saved full model loading into ComfyUI's. What came up:
- **Batching rewritten.** ComfyUI's model runs one sample (a packed [text | audio | video] sequence). The legacy code
  padded every caption to the batch's longest inside the text segment, which moved the audio and video RoPE positions
  (they start after the text) and let the token refiner attend to the padding (no mask there). Now each sample is
  packed as ComfyUI packs it alone, at its own positions, padded at the end, the padding masked as keys (the refiner
  too); the adaLN modulation is per sample. No more monkeypatching of ComfyUI's classes: the layers run ComfyUI's
  modules through batched functions in `models/minimax_h3.py`. A batch mixing videos with and without audio crashed
  before (it asserted equal segments); now each sample has its own. Tests compare each sample's prediction in a mixed
  batch with its prediction alone; removing the key mask or the refiner's mask makes them fail.
- **Frame counts: 5 + a multiple of 17 (new `DatasetSpec.frames_remainder`).** Checked on the VAE with random
  weights: it encodes 17-frame clips into 5 latent frames each, drops the last 3 latent frames of the video, and is
  causal within a clip, so 17k frames gave 5k - 3 latent frames from only the first 17k - 12 frames (the "17-frame"
  bucket trained on 5 frames), while the audio was cut to all 17k frames: 0.5 s more audio than video, every video.
  17k + 5 frames give 5k + 2 latent frames from every frame, the lengths ComfyUI generates. dataset_v2 aligns frame
  buckets to `frames_remainder + k * round_frames` (default remainder 1, as before; counts below the remainder become
  1). `examples/minimax_h3_dataset.toml`: buckets `[1, 22, 56, 90, 124]`, the same latent sizes as the old
  `[1, 34, 68, 102, 136]`. The legacy preprocessing rounds the same way.
- **Audio length as ComfyUI generates it.** A clip of F frames gets round(F * 5 / 3) audio latent frames (40 per
  second): the audio is padded or cut to the nearest whole latent frame (800 samples) before encoding. ComfyUI's VAE
  wrapper crops to whole frames, which gave 36 latent frames for 22 video frames where ComfyUI generates 37.
- **Bug fixed: CFG-augmented training (`cfg > 1`) crashed** (the unconditional branch unpacked the first layer's 7
  outputs into 6 names, and its final layer call missed two arguments). The empty caption's embeddings now come from
  the dataset_v2 cache: `utils/dataloader.py` adds the empty caption's record (`TrainingDataset.get_uncond_record`) to
  each micro-batch as `uncond_text` for models that set `uses_uncond_text`. The legacy path still reads
  `model.uncond_dict`.
- **PDD heads on the video model.** A PDD video checkpoint (`pdd_steps > 1`) would have crashed (no grid passed); the
  heads now follow the video's sigma grid as in ComfyUI. For a training sigma, head 0 plus the offset head of the grid
  interval containing it (the legacy rule, from ostris' trainer; kept, by the user: training adapters were trained
  with it). ComfyUI picks the heads between the grid points nearest a step's start and end sigma. With the turbo
  schedule the two agree in effect: ComfyUI's steps start a hair above the grid points (0.8002 for 0.8, from its
  1000-entry sigma table), where the interval rule takes the previous head, but training covers each grid point from
  below with ComfyUI's head. They differ for sigmas far from the grid (for the grid [1, 0.8, 0.5, 0], a quarter of
  uniform sigmas), which ComfyUI reaches only with other schedules. The throwaway comparison with ComfyUI below
  used on-grid sigmas.
- **Float32 layers in float32.** The patch projections, time embedder, output heads (and the curve-form adaLN) are
  float32 in the checkpoint and ComfyUI computes them in float32; the legacy layers ran them under bfloat16 autocast.
  Pixels go to the VAE as float32 (it works in float16 or float32) instead of rounded to bfloat16 first.
- Text: ComfyUI's text encoder returns no attention mask. It pads at the end and its language model is causal, so the
  pipeline marks each caption's tokens itself, without patching ComfyUI's text encoder class (the legacy code did).
- Unchanged: a video without an audio track, and every image, trains without audio tokens, although ComfyUI's video
  model always generates audio (its forward needs an audio stream); see `docs/future_work.md`.
- `tests/models/training_step.py` now checks that layer outputs are on the GPU (NCCL sends only those): the first
  4-stage run crashed on an empty CPU tensor standing for "no mask". The check found the same bug in Qwen-Image 2.1
  (fixed in the previous commit; a 2-stage run crashed before).
- Throwaway check, tiny random models: our layers vs ComfyUI's `MiniMaxH3Model.forward` / `MiniMaxH3ImageModel` per
  sample (text through `preprocess_text_embeds`), on batches mixing caption lengths and audio: 0.4-0.5% relative error
  (bfloat16) for video, audio and images (at sigmas on the PDD grid); 0.7-1% for the curve form.
- **`deepspeed train.py`** on tiny random models, images and videos with and without audio (throwaway harness, after
  `cache_dataset.py`): LoRA on 1 GPU and on 4 pipeline stages (same loss), full fine-tuning on 2 stages x 2 data
  parallel, CFG-augmented LoRA with unsloth checkpointing, MiniMax-H3-Image on 2 stages, and the legacy dataset path.
  ComfyUI's LoRA loader takes every saved key.
- Not tested: real weight files.

### LTX-2 (2026-12-12)

Done, text-to-image and text-to-video only (by the user: no first/last frame or reference conditioning, no audio);
`test_ltx2.py` (the shared ComfyUI model tests, plus video, batch-cached text, captions over 1024 tokens, and a strict
load of the saved full model into ComfyUI's model). What came up:
- **Bug fixed: captions cached in a batch with a longer one were read wrong.** The Gemma tokenizer pads on the left,
  so a shorter caption's tokens are at the end of its cached embeddings; `prepare_inputs` padded at the end and the
  connector took the first `length` tokens, mostly padding, and dropped the end of the caption. Now `select_text`
  takes each caption's tokens by its mask. `test_text_cached_in_a_batch_is_the_caption_alone` compares the text
  conditioning (the connector's output): the old handling is 2.7 off; the model's predictions are not a usable
  check here (the tiny random model barely depends on the text: 0.043 off with the old handling).
- **Cached text no longer padded to 1024 tokens.** ComfyUI's Gemma tokenizer has `min_length = 1024`, and the shared
  text encoder function measured caption lengths with it, so every caption was cached at 1024 tokens (about 12 MB
  each at full size). Now padded to the batch's longest; the caption's tokens are the same (masked padding, RoPE is
  relative).
- **Video-only layers.** The layers pass only the video stream's tensors (the audio ones were computed and passed
  along unused, which pipeline parallelism can't do: they get no gradient), and the last block only what the final
  layer uses. LoRA leaves out the blocks' audio-only modules (`audio_attn1/2`, `audio_ff`, `audio_to_video_attn`,
  `video_to_audio_attn`): never trained here, they were saved as zeros.
- **Bug fixed: full fine-tuning didn't train or save the top-level `scale_shift_table`** (the output modulation) and
  `audio_scale_shift_table`: no layer held them. Every parameter is now in a layer (`test_layers_hold_every_parameter`),
  and the saved model loads strictly into ComfyUI's.
- **Text as ComfyUI gives it:** each caption's tokens, then the connector's learnable registers up to 1024 tokens, all
  attended, no mask (as before, now per caption whatever the batch). A caption over 1024 tokens next to a shorter one:
  the shorter one's extra registers are masked, so it gets what it gets alone.
- Nothing loads at construction (the pipeline pickles); loading with `disable_dynamic=True`, as `ComfyPipeline` does.
  `keep_in_high_precision` still matches full parameter names (not `ComfyPipeline.dequantize`, see `docs/future_work.md`).
- Random-init helpers: the transformer and VAE from LTX-2.3's configs (copied from the checkpoint's metadata) with
  overrides; Gemma 3 with the LTX-2.3 text projection. ComfyUI's Gemma model reads config overrides from the key
  `_model_config` (no model name); with the wrong key every test built a full-size random Gemma 3 12B (22 GB).
  Its vision tower stays full size (0.8 GB), as ComfyUI fixes it.
- Throwaway check, tiny random models: our layers vs ComfyUI's `LTXAVModel.forward` with each caption alone (text
  through ComfyUI's `preprocess_text_embeds`), on a batch cached together: 0.55% relative error (bfloat16), images and
  3-frame videos.
- **`deepspeed train.py`** on tiny random models, images and videos (throwaway harness, after `cache_dataset.py`):
  LoRA on 1 GPU and on 4 pipeline stages (same loss), full fine-tuning on 2 stages x 2 data parallel, and the legacy
  dataset path. The LoRA has only video modules, `diffusion_model.` prefix.
- Not tested: real weight files.

### SDXL (2026-12-12)

Done, still on Diffusers (it trains its text encoders, and saves Kohya LoRAs and original-format checkpoints);
`test_sdxl.py` (its own tests, not `ImageModelTests`, which assume cached text). What came up:
- **Nothing loads at construction any more**, so the pipeline pickles: `load_diffusion_model()` loads the UNet and
  both text encoders, `get_vae()` the VAE (float32, lazily: caching, and full fine-tune saving, which writes it into
  the checkpoint). The spec caches latents only (no text encoders, as `get_text_encoders()` was already empty);
  captions reach the first layer through `batch['caption']`, so caption dropout works as before.
- **Text as ComfyUI gives it to the UNet** (by the user's rule; Diffusers' inference pads the same way, but truncates
  at 77). The legacy code padded every caption to the batch's longest plus one, with the end token for both text
  encoders (`tokenizer_2` was replaced by `tokenizer`), so the UNet saw a varying number of padding positions, and
  CLIP-G padding that inference never gives it. Now ComfyUI's own SDXL tokenizers: chunks of 75 tokens with start and
  end tokens, padded to 77 (CLIP-L with the end token, CLIP-G with 0), each chunk encoded alone, pooled output of
  CLIP-G's first chunk. A caption with fewer chunks than the batch's most gets empty chunks, masked in
  cross-attention, so its prediction is what it is alone. Parentheses are text: the caption is tokenized as ComfyUI
  tokenizes it with escaped parentheses (the escapes also move ComfyUI's chunk boundaries, so this matters for
  captions over 75 tokens).
- **Bug fixed: the mid block ran in the wrong order, since `be404ce` (2025-02-17).** It ran resnet, resnet,
  attention; Diffusers and ComfyUI run resnet, attention, resnet. `test_layers_match_diffusers_unet` checks the layers
  against Diffusers' UNet (equal; the wrong order is 3% off on the tiny model).
- **Bug fixed: transformers 5's `CLIPTextModel` has no `text_model` submodule** (`CLIPTextModelWithProjection` still
  does), so CLIP-L's parameter names lost the `text_model.` prefix: Kohya LoRA keys (`lora_te1_encoder_...`) and full
  checkpoints would have had CLIP-L keys nothing loads. Parameters are named as before (`_key_prefixes`).
- **Bug fixed: full fine-tunes saved a VAE rounded to the training dtype.** `from_single_file(torch_dtype=bfloat16)`
  loaded the VAE in bfloat16 before `upcast_vae()`, and the legacy code also cached with it. Now the float32 VAE from
  `get_vae()` is passed in; the saved VAE equals the original.
- LoRA leaves out CLIP-L's last layer (unused: SDXL takes the penultimate hidden states); full fine-tuning lists it as
  unused in the gradient check.
- Size conditioning unchanged: the latent's pixel size, crop 0, as ComfyUI's sampling does by default.
- Pipeline parallelism: the text and the time embedding stop after the last layer that uses them.
- `tests/models/training_step.py`: the final layer may return a tuple starting with the prediction (SDXL returns the
  timesteps too, for SNR weighting).
- Throwaway checks on the real SDXL base checkpoint against ComfyUI: text conditioning 0.4% off for a short prompt
  (bfloat16), 0.3% (CLIP-L) / 2% (CLIP-G) for a 3-chunk prompt with parentheses, same token ids; the UNet 0.2% off.
- **`deepspeed train.py` with the real checkpoint** (throwaway harness, after `cache_dataset.py`): LoRA on 1 GPU and
  on 2 pipeline stages x 2 data parallel, full fine-tuning on 4 stages, and the legacy dataset path. ComfyUI loads all
  keys of the saved LoRA (UNet, CLIP-L, CLIP-G); ComfyUI and `from_single_file` load the saved checkpoint, which has
  the original's keys except `position_ids` and `logit_scale` (buffers; never saved).

## Phase 3: remove the legacy path

The plan, as written before phase 3 (the outcome follows it):
- Delete `utils/dataset.py`, `utils/cache.py`, `utils/reduction.py` (check nothing else imports it), and
  `PreprocessMediaFile` and `convert_crop_and_resize` from `models/base.py` (v2 has its own in `dataset_v2/media.py`).
- Delete the legacy model hooks: `get_call_vae_fn`, `get_call_text_encoder_fn`, `get_preprocess_media_file_fn`,
  `model_specific_dataset_config_validation`, `uncond_dict`, and the `framerate` / `pixels_round_to_multiple` class
  attributes once nothing reads them.
- `train.py`: remove the legacy branch, the test-only `legacy_dataset` key (and its use in `tests/train/`), the
  `multiprocess` import and authkey line, the `UNCOND_FRACTION` / `NUM_PROC` globals, the legacy flags (D5), and the
  commented-out dataset debugging blocks.
- `utils/patches.py`: remove `reduction.init_reductions()`.
- `requirements.txt`: remove `datasets` and `multiprocess` if nothing else needs them (check `pip show` reverse
  deps). Add `pyarrow` explicitly: v2 uses it, and today it only arrives as a dependency of `datasets`.
- Tests: delete the differential tests and the legacy e2e variants (the e2e suite then takes about 5 min).
- Docs:
  - Rewrite `examples/dataset.toml` for v2 keys and update `examples/main_example.toml` (`caching_num_workers`,
    `num_dataloader_workers`, no `uncond_fraction` / `map_num_proc` / `video_clip_mode` in the training config).
  - README: user will update the recent changes section. Edit anything else that needs changing.
  - `docs/dataset_v2.md`: drop the "not yet wired into train.py" status line.
  - AGENTS.md: architecture section (`utils/dataset.py`, `utils/cache.py`), the `UNCOND_FRACTION` / `NUM_PROC`
    gotcha, and the cache-affecting-changes gotcha (now: bump the model's `cache_version`).
  - Design doc §15: remove the TODO about Wan / Cosmos-Predict2 latent sharing.

Done (2026-12-13), in three commits (`train.py` and `utils/`; the models; the docs). Where it differed from the plan,
all agreed with the user beforehand:
- **`get_call_vae_fn` / `get_call_text_encoder_fn` stay.** They were not legacy-only: the generic spec (D3), several
  models' spec overrides, `prepare_sample_test` (`--test_sample`) and the text padding tests call them. Only their
  legacy-only parts went: Flux / Flux 2's second (control image) argument, and Cosmos-Predict2's thin wrappers and
  Flux's VAE function, which no spec reached. `framerate`, `round_frames` and `pixels_round_to_multiple` stay too (the
  spec reads them); Cosmos-Predict2's `framerate` went (image-only, its spec never read it).
- **`CommonPipeline.default_dataset_spec()` became `get_dataset_spec()`**, so the 16 one-line opt-ins are gone; MiniMax
  H3 and Qwen-Image extend it with `super()`. `cache_dataset.py` no longer checks for a model without a spec.
- **`--regenerate_cache`, `--trust_cache`, `--cache_only` and the `regenerate_cache` config key stay in `train.py`**,
  hidden from `--help`, only to fail with a message pointing at `cache_dataset.py` (an old script would otherwise get
  argparse's "unrecognized arguments"; e2e test `test_caching_flags_point_to_cache_dataset`). `--dump_dataset` and
  `--i_know_what_i_am_doing` are gone.
- **`dataset_v2/legacy.py` stays**: `cache_dataset.py` uses it to find caches the legacy code left on disk, which
  users upgrading still have. It imports nothing of the legacy code.
- Also removed: MiniMax H3's `PreprocessMediaFileMinimax` and `uncond_dict` fallback, Flux / Flux 2's `control_latents`
  input, the `PreprocessMediaFile` overrides of 9 models, `VIDEO_EXTENSIONS` and the rounding helpers in
  `utils/common.py`, and `imageio[ffmpeg]` from `requirements.txt` (nothing imports `imageio` any more).
  `requirements.txt` checked in the venv: nothing else needs `datasets` or `multiprocess`; `pyarrow` added.
- `train.py` gives DeepSpeed the first micro-batch size from `parse_training_config` instead of parsing
  `micro_batch_size_per_gpu` itself.
- Tests: the differential tests and `tests/models/legacy_differential.py` are gone (its `_FileReader`, which a Qwen-Image
  test uses, is now `tests/models/dataset_path.FileReader`), as are the legacy e2e variants and Flux / Flux 2's
  `test_legacy_control_latents`. Full suite after the model commit: 860 quick tests pass (5 skipped, and Chroma's strict
  xfail, since replaced by direct tests), and the 7 e2e tests (2-GPU DP and PP included); the 8th e2e test was added after.
- Docs, beyond the plan's list: README's dataset preparation and pre-caching sections (they described the legacy
  caching and its `train.py` flags), the example dataset configs that set `enable_ar_bucket`, the wrong
  `image_eval_micro_batch_size_per_gpu` key name in `main_example.toml` (it is `eval_image_micro_batch_size_per_gpu`),
  and mixed `ar_buckets` lists in `docs/dataset_v2.md` and the design doc, which the `toml` library rejects.
- Found while updating AGENTS.md: latent cache keys don't include a version of dataset_v2's media preprocessing
  (`docs/future_work.md`).

## Risks and things to watch

- **Pipeline parallelism.** The first and last stage must see identical batches (same DP rank, same `s`) and the
  target broadcast must stay. The 2-GPU PP e2e test covers this; run it after any change to dataloader wiring.
- **Resume.** v2's resume is exact in fixed mode (unit-tested in `tests/dataset_v2/test_training.py`). The e2e
  test checks the trainer side: the resume message must say `epoch: 2, step: 4` for its dataset.
- **Cache format vs `prepare_inputs`.** Records go through serialization in v2. The contract test catches key,
  shape and dtype mismatches; the differential test catches encoding changes.
- **Eval.** The legacy eval loop depends on dataloader details (quantile, `epoch == 2`, `reset`). The e2e test
  checks eval loss is logged at steps 0, 2, 4.
- **Import order.** Model modules capture `AUTOCAST_DTYPE` at import. Any new entry point that imports models
  (`cache_dataset.py`, a registry) must set it first, or import lazily.
- **Known legacy quirk, unchanged:** `train/epoch_loss` for the epoch a run resumes in only averages steps after the
  resume (TODO in `train.py`). The e2e test only checks it is finite.
