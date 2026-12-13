# AGENTS.md

Notes for AI agents working in diffusion-pipe: a DeepSpeed pipeline-parallel trainer for diffusion models (LoRA and full fine-tuning). The README covers user-facing setup and usage; this file covers what you need to change the code safely.

## Verifying changes

- There is no linter or CI. Tests are in `tests/` (pytest, `pip install -r requirements-dev.txt`), run from the repo root with `python -m pytest`:
  - `tests/dataset_v2/`: the new dataset code, and its trainer side (`utils/dataloader.py`). CPU only.
  - `tests/models/`: per-model smoke tests that one training forward + backward pass runs, using tiny randomly initialized models. One test feeds hand-built inputs in the cached format; another builds the batch with the encoders of the model's `get_dataset_spec()` on a random VAE and text encoder, through dataset_v2 record serialization and `collate`, so the cache format and `prepare_inputs` must agree. A temporary differential test checks that dataset_v2 preprocessing and encoding match the legacy code. Others run the step under each activation checkpointing mode (`run_training_step(..., checkpoint_func=...)`), and simulate a pipeline stage boundary between every pair of layers on one GPU (`check_pipeline_stage_boundaries`). More check that the spec pickles (`cache_dataset.py` sends it to spawned processes), run caching, `TrainingDataset` and `TrainerDataLoader` in-process into a training step (`dataset_path.py`), and save an adapter and a full model through `utils.saver.Saver` (`saving.py`). No weight files needed, but they need a GPU (marker `gpu`; they skip without one). So far Cosmos-Predict2 / Anima, Z-Image, Ernie-Image, Ideogram 4, MOSS-Image, Qwen-Image 2.1, Krea 2, Lumina 2, AuraFlow, SD3, Chroma, Flux, Wan, HunyuanVideo, HunyuanVideo 1.5, Flux 2, Qwen-Image, SDXL, LTX-2 and MiniMax H3. They don't check numerical correctness, and don't cover DeepSpeed or loading real weight files. To cover another model, follow `test_cosmos_predict2.py`; an image model on the generic spec only subclasses `image_model_tests.ImageModelTests` and fills in its hooks (see `test_auraflow.py`), or for a `ComfyPipeline` model `comfy_image_model_tests.ComfyImageModelTests` (see `test_z_image.py`). The pipeline must be constructible without loading the diffusion model, VAE and text encoders (the VAE and text encoders load lazily, the diffusion model in `load_diffusion_model()`), and needs ways to build each component randomly initialized at a small size (`init_random_diffusion_model`, `init_random_vae`, `init_random_text_encoder`; `ComfyPipeline` has `_init_random_*` helpers that build the ComfyUI objects from a config, since ComfyUI detects architectures from the sizes in weight files). The helpers in `tests/models/` (`training_step.py`, `dataset_path.py`, `saving.py`, `legacy_differential.py`) are model-agnostic.
  - `tests/train/`: end-to-end tests (marker `e2e`) that launch `deepspeed train.py` as a user would (after `cache_dataset.py` for dataset_v2; each single-GPU test runs on both dataset implementations): caching, the dataloader, eval, saving, and `--resume_from_checkpoint`, on a tiny dataset generated in a temp dir. Only Cosmos-Predict2 / Anima, on purpose: this flow is model-agnostic, and other models get fast `tests/models/` tests instead (strategy in `DATASET_V2_MIGRATION.md` phase 2). They check outputs (TensorBoard scalars, saved files and their key prefixes, checkpoints, the resume position), not numbers. About 40 s per test. The 2-GPU data-parallel and pipeline-parallel variants are also marked `slow` and skip with fewer than 2 GPUs. `test_train_and_resume_pipeline_parallel` failed once in a full-suite run (2026-12-12; output not kept) and passed on every rerun, so it may be flaky: if it fails, rerun it alone and save the output before suspecting the change. `tests/train/harness.py` is model-agnostic. For a quick loop, run `python -m pytest -m "not e2e"`.
- **`[model.random_init]` is a test-only config key**, used by `tests/train/`. Don't add it to the example configs. Its sub-tables (`diffusion_model`, `vae`, `text_encoder`) are passed to the model's `init_random_*` methods in place of loading weight files. Each component is built under a fixed seed (`seed`, default 0), so every rank gets identical frozen weights. That matters because `utils/patches.py` skips broadcasting parameters that don't require grad. The model appends `_random_init` to its cache directory name so random-weight caches never mix with real ones.
- **`legacy_dataset = true` (top level) is a test-only config key**: it makes `train.py` use the legacy dataset code for a model that implements `get_dataset_spec()`, so `tests/train/` can cover both paths. It goes away with the legacy code (`DATASET_V2_MIGRATION.md` phase 3).
- `tools/` holds one-off VAE/model check scripts, and `examples/` holds configs.
- `docs/future_work.md` lists known issues and ideas not acted on yet, with what is known about each. Check it before working on a model it mentions, and add to it when you find something you won't fix now.
- Almost nothing imports without an NVIDIA GPU: `utils/dataset.py` and every model import `comfy.model_management`, which initializes CUDA at import time. On a machine without a GPU, the only available check is:
  ```
  python -m compileall -q models utils optimizers train.py
  ```
  Real verification is a training run on a GPU. If you can't run one, say so rather than claiming the change works. The model smoke tests are a quick check, not a substitute.
- Python 3.12+ is required (`utils/cache.py` uses `sqlite3.connect(autocommit=...)`).
- Run everything from the repo root. Code relies on relative paths and inserts `submodules/ComfyUI` into `sys.path`. Launch command:
  ```
  deepspeed --num_gpus=1 train.py --deepspeed --config examples/<config>.toml
  ```

## Architecture

- `train.py` loads the TOML config and fills defaults (`utils/config.py`, shared with `cache_dataset.py`), picks the model class from `models/registry.py` by `config['model']['type']`, builds and caches datasets, then wraps `model.to_layers()` in a DeepSpeed `PipelineModule` (`utils/pipeline.py`) and runs the training loop.
- Datasets: migrating from `utils/dataset.py` to `dataset_v2/` (plan: `DATASET_V2_MIGRATION.md`). `train.py` uses `dataset_v2` for models that implement `get_dataset_spec()` (so far Cosmos-Predict2 / Anima, Z-Image, Ernie-Image, Ideogram 4, MOSS-Image, Qwen-Image 2.1, Krea 2, Lumina 2, AuraFlow, SD3, Chroma, Flux, Wan, HunyuanVideo, HunyuanVideo 1.5, Flux 2, Qwen-Image, SDXL, LTX-2 and MiniMax H3; most return the generic `CommonPipeline.default_dataset_spec()`): the dataset is cached beforehand with `python cache_dataset.py --config <training config>`, and `utils/dataloader.py` connects the loader to `prepare_inputs` and the pipeline engine. Every other model uses the legacy code, which caches inside `train.py`.
- `utils/dataset.py`: legacy dataset loading, aspect-ratio/size bucketing, multi-process caching of latents and text embeddings, and the pipeline-aware dataloader. `utils/cache.py` is the on-disk cache (sqlite metadata + sharded `.bin` files, keyed by a fingerprint).
- `utils/saver.py`: model/adapter saving and DeepSpeed checkpointing. `utils/offloading.py`: block swapping (`ModelOffloader`). `optimizers/`: custom optimizers.
- `models/`: one file per model family. Two base classes in `models/base.py`:
  - `BasePipeline`: older models built on Diffusers or the original code vendored in `submodules/`.
  - `ComfyPipeline`: Z-Image and every later model, Lumina 2 (since 2026-12-12; it shares Z-Image's code), Wan, HunyuanVideo and Qwen-Image (all since 2026-12-12). Loads VAE, text encoders, and diffusion model through the ComfyUI submodule, supports training adapters on quantized weights, and saves LoRAs in ComfyUI format (`diffusion_model.` prefix). **New models should use `ComfyPipeline`**; `models/z_image.py` and `models/krea2.py` are compact examples.

### Model class contract

- `name`: also the cache directory name (`<dataset_dir>/cache/<name>`). Renaming it silently invalidates users' caches.
- `adapter_target_modules`, `checkpointable_layers`, `keep_in_high_precision`: class attributes used by LoRA targeting, activation checkpointing, and dtype casting.
- `prepare_inputs(inputs, timestep_quantile=None)` returns `(model_inputs_tuple, (target, mask))`. `timestep_quantile` is used by eval to get deterministic timesteps.
- `to_layers()` returns a list of `nn.Module`s that each take and return a **tuple of tensors** (wrap outputs in `make_contiguous`). These tuples are sent between GPUs by pipeline parallelism, so:
  - only tensors, no Python objects (convert sizes etc. to tensors and back, as `z_image.py` does);
  - shapes may differ between micro-batches: `train.py` builds the `PipelineModule` with `dynamic_shape=True` (since `1912d5e`), and dataset_v2 relies on it (`prepare_inputs` runs per micro-batch, so e.g. caption lengths differ). Some models still disable dynamic padding from before that; Z-Image no longer does;
  - floating-point inputs to the first layer get `requires_grad_(True)` so activation checkpointing works;
  - with `pipeline_stages > 1`, every floating-point tensor in a layer's output must require grad and must get a gradient from the layers after it. A float that later layers only pass along, or that the next layer ignores, crashes DeepSpeed (`assert buffer.grad is not None` in `_exec_send_grads`). So pass only what later layers use. `tests/models/training_step.py:check_pipeline_stage_boundaries` checks this on one GPU.
- Block swapping: implement `enable_block_swap`, `prepare_block_swap_training`, `prepare_block_swap_inference` using `ModelOffloader`.

## Gotchas

- **Cosmos-Predict2 / Anima stay Apache 2.0.** The repo is GPL 3, but `models/cosmos_predict2.py`, `models/cosmos_predict2_modeling.py` and `models/wan_vae.py` (the original Wan 2.1 VAE) are the reference implementation of Anima, which others port: keep them free of ComfyUI or other GPL code, even though new models use `ComfyPipeline`. Don't move Cosmos-Predict2 / Anima onto ComfyUI's model code.
- **Keep model imports lazy in `train.py` and `cache_dataset.py`.** Modules do `from utils.common import AUTOCAST_DTYPE`, which captures the value at import time, and both entry points set `common.AUTOCAST_DTYPE` only after reading the config. Import models through `models.registry.get_model_class`, which refuses to import one before `AUTOCAST_DTYPE` is set. `dataset_util.UNCOND_FRACTION` and `NUM_PROC` are module globals set the same way. Moving model imports to the top of `train.py` breaks this.
- **Submodule imports: use `utils.submodules.add_submodule_path('<name>')`, never `sys.path.insert(0, ...)`.** Submodules have top-level packages with the same names as ours (ComfyUI has its own `utils` and `tests`). The helper puts them after the repo root, so ours always win, also in spawned processes, which inherit `sys.path`. `utils/` and `models/` must stay regular packages (keep their `__init__.py`): a namespace package loses to a regular package of the same name anywhere on the path.
- **The pipeline object must pickle** (without weights): `dataset_v2.caching.run_caching` pickles a dataset spec it is given, whose callables are the pipeline's methods, into one spawned process per GPU. (`cache_dataset.py` passes a spec factory instead, so each process builds the pipeline itself; see the next point.) So no closures or lambdas in its attributes (`ModelWrapper` load functions are `functools.partial`s of module-level functions), and `CommonPipeline.__getstate__` leaves out the offloader. `tests/models/` checks this per model.
- **Importing a model initializes CUDA on the current device** (ComfyUI's `model_management` queries the GPU at import), which leaves a CUDA context (~400 MiB) there for the life of the process. A process meant for another GPU must call `torch.cuda.set_device` before anything imports a model, unpickling a spec included; and a process that only coordinates others shouldn't import one. `cache_dataset.py` and `run_caching` do both: once, the main process and every rank held a context on GPU 0, and rank 0 ran out of memory on real data.
- **Dataset worker processes never import the model module.** They get the spec via `dataset_v2.spec.without_callables`; importing a model (ComfyUI) in each worker would initialize CUDA there.
- **Heavy monkeypatching** of DeepSpeed, PEFT, and ComfyUI lives in `utils/patches.py`, `models/base.py`, and `train.py`. Check these before assuming library code behaves as documented.
- **comfy-kitchen's RoPE kernels have no backward**, and some ComfyUI models call them in training too. `models/base.py` replaces them with comfy-kitchen's pure PyTorch versions at import (`_differentiable_comfy_kitchen_rope`). A model that crashes with "no autograd formula was registered" for another `comfy_kitchen` op needs the same.
- **ComfyUI submodule bumps frequently break models** (see the many "fix X for newest ComfyUI" commits). After bumping, review the models that reach into `comfy.*` internals.
- **Cache-affecting changes**: if you change what gets cached (latent scaling, text embedding format, preprocessing), users must re-run with `--regenerate_cache`. Add a note to the README "Recent changes" section.
- **Config conventions**: `alpha` in the adapter config is rejected on purpose (alpha is forced to equal rank). One of `save_every_n_epochs`/`save_every_n_steps`/`save_every_n_examples` is required. The commented example files are the config documentation; new options should be documented in `examples/main_example.toml` or `examples/dataset.toml`.
- Model weights are not in the repo. `configs/` only contains bundled tokenizer/config JSONs some models need.

## Adding a new model

Recent model commits (e.g. MOSS-Image, Qwen-Image-2.1) touch:

1. `models/<name>.py`: the pipeline class.
2. `models/registry.py`: a new `MODEL_CLASSES` entry.
3. `docs/supported_models.md`: a section with example config and saved LoRA format.
4. `README.md`: the supported models list and a dated "Recent changes" entry.
5. `submodules/ComfyUI`: bumped if the model needs newer ComfyUI code.
6. Optionally an example TOML in `examples/`.
