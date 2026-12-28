# AGENTS.md

Notes for AI agents working in diffusion-pipe: a PyTorch pipeline-parallel and data-parallel trainer for diffusion models (LoRA and full fine-tuning). The README covers user-facing setup and usage; this file covers what you need to change the code safely.

## Running things

- Run everything from the repo root, with the environment activated: the README's setup puts it in `.venv` (`source .venv/bin/activate`), and there may be no system `python`. Python 3.12 is what the README sets up and what the tests run on. Code relies on relative paths (`configs/`, `submodules/`).
- Training is two steps, as a user runs it:
  ```
  python cache_dataset.py --config examples/<config>.toml
  python train.py --config examples/<config>.toml                        # 1 GPU
  torchrun --nproc_per_node=2 train.py --config examples/<config>.toml  # multi-GPU
  ```

## Verifying changes

- There is no linter or CI. Tests are in `tests/` (pytest, `pip install -r requirements-dev.txt`), run with `python -m pytest`. The full suite takes about 12 minutes with 4 GPUs. For a quick loop, `python -m pytest -m "not e2e"` (about 6 minutes).
  - `tests/dataset_v2/`: the dataset code, and its trainer side (`utils/dataloader.py`). CPU only, about a minute.
  - `tests/test_pipeline_engine.py`: multi-rank CPU/Gloo tests for `utils/distributed.py` and `utils/pipeline.py` (2D DP×PP `ProcessGrid`, layer partitioning, dynamic-shape 1F1B across 2–3 stages, DP and hybrid 2×2 equivalence, checkpoint save/resume), and some of the same over NCCL with 2–4 GPUs.
  - `tests/test_generic_optim.py`: `optimizers/generic_optim.py` (every method, bfloat16, CPU offload, resume). Runs on the GPU if there is one, otherwise on the CPU without the offload tests. About 15 s on a GPU.
  - `tests/models/`: per-model smoke tests on tiny randomly initialized models, one `test_<model>.py` per model in `models/registry.py`. Need a GPU (marker `gpu`; they skip without one), no weight files. For each model they check that:
    - a training forward + backward pass runs on hand-built inputs in the cached format;
    - it runs under each activation checkpointing mode (`training_step.py:run_training_step(..., checkpoint_func=...)`), and with a simulated pipeline stage boundary between every pair of layers (`check_pipeline_stage_boundaries`);
    - the spec pickles, and caching with the model's own `get_dataset_spec()` encoders (random VAE and text encoder), `TrainingDataset` and `TrainerDataLoader` run in-process into a training step (`dataset_path.py`), so the cache format and `prepare_inputs` must agree;
    - an adapter and a full model save through `utils.saver.Saver` (`saving.py`).

    They don't check numerical correctness, and don't cover multi-GPU NCCL or loading real weight files.
  - `tests/train/`: end-to-end tests (marker `e2e`) that run `cache_dataset.py` and then `train.py` (plain `python` for 1 GPU, `torchrun` for multi-GPU) as a user would, on a tiny dataset generated in a temp dir: caching, the dataloader, eval, saving, and `--resume_from_checkpoint`. They check outputs (TensorBoard scalars, saved files and their key prefixes, checkpoints, the resume position), not numbers. 20–45 s per test. Only Cosmos-Predict2 / Anima, on purpose: this flow is model-agnostic, and other models get the fast `tests/models/` tests instead. The multi-GPU variants (2–4 GPUs) are also marked `slow` and skip with too few GPUs; the only one with `torch.compile` takes about 2 minutes.
- **Which tests to write.** A test should exist if it could plausibly catch a bug introduced while adding or changing code that no other test would have caught. Before adding one, check whether an existing test already runs that path, and extend it if so. Don't cross every parameter with every other: pick the few combinations that take different code paths. Don't run the same code again for each variant of a model.
- Tests for a new model: an image model on the generic spec only subclasses `tests/models/image_model_tests.ImageModelTests` and fills in its hooks (see `test_auraflow.py`), or `comfy_image_model_tests.ComfyImageModelTests` for a `ComfyPipeline` model (see `test_z_image.py`); otherwise follow `test_cosmos_predict2.py`. Further variants of a model only run the parts that differ (`DiffusionModelTests`, `EncoderTests`, `ReferenceTests` in `image_model_tests.py`; see `test_flux2.py`). The pipeline must be constructible without loading the diffusion model, VAE and text encoders (the VAE and text encoders load lazily, the diffusion model in `load_diffusion_model()`), and needs `init_random_diffusion_model`, `init_random_vae` and `init_random_text_encoder` to build each component randomly initialized at a small size. `ComfyPipeline` has `_init_random_*` helpers that build the ComfyUI objects from a config, since ComfyUI detects architectures from the sizes in weight files. ComfyUI builds modules with uninitialized (`torch.empty`) parameters and buffers, so a random init must set every one, buffers included; `tests/models/conftest.py` runs all `init_random_*` methods with uninitialized memory filled with NaN, so one that is missed fails every time instead of depending on leftover memory.
- **`[model.random_init]` is a test-only config key**, used by `tests/train/` and implemented only by Cosmos-Predict2 / Anima. Don't add it to the example configs. Its sub-tables (`diffusion_model`, `vae`, `text_encoder`) are passed to the `init_random_*` methods in place of loading weight files. Each component is built under a fixed seed (`seed`, default 0), so every rank gets identical frozen weights. That matters because `utils/distributed.py:broadcast_trainable_params` skips broadcasting parameters that don't require grad. The model appends `_random_init` to its `name` so random-weight caches never mix with real ones.
- Almost nothing imports without an NVIDIA GPU: every model imports `comfy.model_management`, which initializes CUDA at import time. On a machine without a GPU, the checks available are `tests/dataset_v2/` and:
  ```
  python -m compileall -q models utils optimizers dataset_v2 train.py cache_dataset.py
  ```
- Real verification is a training run on a GPU with real weights. If you can't run one, say so rather than claiming the change works. The tests are a quick check, not a substitute.

## Architecture

- `cache_dataset.py` caches the dataset beforehand (one process per GPU); `train.py` doesn't cache, and stops with an error if the cache is missing or stale. Both load the TOML config and fill defaults with `utils/config.py`, and pick the model class from `models/registry.py` by `config['model']['type']`.
- `train.py` then builds the training-time datasets from the cache, partitions `model.to_layers()` into a `StageModule` (`utils/pipeline.py`) over a 2D DP×PP `ProcessGrid` (`utils/distributed.py`), and runs the training loop via `TrainEngine`.
- `dataset_v2/`: listing, bucketing, caching, the on-disk cache, and the training-time dataset. Code map: `dataset_v2/README.md`; design: `docs/design_docs/dataset_v2_design_doc.md`; user docs: `docs/dataset_v2.md`. `utils/dataloader.py` connects the loader to `prepare_inputs` and the pipeline process grid. `docs/working_docs/DATASET_V2_MIGRATION.md` is a finished record of how dataset_v2 replaced the previous dataset code, with per-model notes; it doesn't need updating.
- `utils/saver.py`: model/adapter saving and training checkpoint triggers (checkpoints themselves are written by `TrainEngine`). `utils/offloading.py`: block swapping (`ModelOffloader`). `optimizers/`: custom optimizers (`param_groups.py` decides which parameters get weight decay and Muon-like updates. `generic_optim.py` has Adam, Muon, Dion and others. It updates parameters in batches, with fused elementwise kernels in `elementwise.py` (each both in Triton, for CUDA, and in PyTorch: change them together), batched matrix functions in `matrix_transforms.py`, and `state_offload.py` for `cpu_offload`).
- `models/`: one file per model family. Two base classes in `models/base.py`, both on `CommonPipeline` (dataset spec, adapter config, pickling):
  - `BasePipeline`: the older models, built on Diffusers or the original code vendored in `submodules/`: SDXL, SD3, Flux, Chroma, AuraFlow, Cosmos-Predict2 / Anima.
  - `ComfyPipeline`: every other model. Loads VAE, text encoders, and diffusion model through the ComfyUI submodule, supports training adapters on quantized weights, and saves LoRAs in ComfyUI format (`diffusion_model.` prefix). **New models should use `ComfyPipeline`**; `models/z_image.py` and `models/krea2.py` are compact examples.
- `docs/supported_models.md`: per-model user docs. `docs/future_work.md`: known issues and ideas not acted on yet, with what is known about each; check it before working on a model it mentions, and add to it when you find something you won't fix now.
- `examples/`: configs. `configs/`: bundled tokenizer/config JSONs some models need (model weights are never in the repo).

### Model class contract

- `name`: also the cache directory name (`<dataset dir>/cache/<name>/`, or under `cache_root`). Renaming it orphans users' caches: they have to cache again.
- `adapter_target_modules`, `checkpointable_layers`, `keep_in_high_precision`: class attributes used by LoRA targeting, activation checkpointing, and dtype casting.
- `matrix_optimizer_exclude`: dot-separated parameter name prefixes (in `p.original_name`) that `GenericOptim`'s matrix methods (Muon, Dion etc.) must not update; they use Adam instead (input/output projections, timestep/guidance embedders, output-head / shared modulations, bare parameter tables). `nn.Embedding` parameters are excluded automatically and get zero weight decay. Every model must set this (`[]` if none); leaving it `None` fails when a matrix method is enabled. `test_matrix_optimizer_exclude` in `tests/models/` checks it per model.
- `fused_matrices`: the matrices inside those blocks that are several in one (fused QKV, gated MLPs), for `GenericOptim`'s `split_fused_matrices`. Only equal parts of the rows are supported. The model must split the Linear's output in the same way (`chunk`), which nothing checks: read its forward pass.
- `get_dataset_spec()` returns the `DatasetSpec` describing what to cache. Most models use the generic `CommonPipeline.get_dataset_spec()`, built on the model's `get_call_vae_fn` / `get_call_text_encoder_fn`. Its fingerprints decide when a cache is stale: `cache_version` (see Gotchas), and `cache_fingerprint_options(component)`, which must return every config value that changes what the VAE or a text encoder outputs (`ComfyPipeline` covers weight paths and text encoder type).
- `prepare_inputs(inputs, timestep_quantile=None)` returns `(model_inputs_tuple, (target, mask))`. `timestep_quantile` is used by eval to get deterministic timesteps.
- `to_layers()` returns a list of `nn.Module`s that each take and return a **tuple of tensors** (wrap outputs in `make_contiguous`). These tuples are sent between GPUs by pipeline parallelism, so:
  - only tensors, no Python objects (convert sizes etc. to tensors and back, as `z_image.py` does);
  - shapes may differ between micro-batches (e.g. caption lengths, free-AR mode): `TrainEngine` exchanges dynamic tensor metadata headers per micro-batch;
  - floating-point inputs to the first layer get `requires_grad_(True)` when activation checkpointing is enabled so checkpoint backward hooks fire;
  - `check_pipeline_stage_boundaries` in `tests/models/` checks on one GPU that a stage boundary between any two layers leaves the parameters' gradients unchanged. A tensor that later layers only pass along may get no gradient (`TrainEngine` sends none back for it), so the last block needs no special case to drop what the final layer doesn't use.
- Block swapping: implement `enable_block_swap`, `prepare_block_swap_training`, `prepare_block_swap_inference` using `ModelOffloader`.

## Gotchas

- **Cosmos-Predict2 / Anima stay Apache 2.0.** The repo is GPL 3, but `models/cosmos_predict2.py`, `models/cosmos_predict2_modeling.py` and `models/wan_vae.py` (the original Wan 2.1 VAE) are the reference implementation of Anima, which others port: keep them free of ComfyUI or other GPL code. Don't move Cosmos-Predict2 / Anima onto `ComfyPipeline` or ComfyUI's model code.
- **Keep model imports lazy in `train.py` and `cache_dataset.py`.** Modules do `from utils.common import AUTOCAST_DTYPE`, which captures the value at import time, and both entry points set `common.AUTOCAST_DTYPE` only after reading the config. Import models through `models.registry.get_model_class`, which refuses to import one before `AUTOCAST_DTYPE` is set. Moving model imports to the top of `train.py` breaks this.
- **Submodule imports: use `utils.submodules.add_submodule_path('<name>')`, never `sys.path.insert(0, ...)`.** Submodules have top-level packages with the same names as ours (ComfyUI has its own `utils` and `tests`). The helper puts them after the repo root, so ours always win, also in spawned processes, which inherit `sys.path`. `utils/` and `models/` must stay regular packages (keep their `__init__.py`): a namespace package loses to a regular package of the same name anywhere on the path.
- **Importing a model initializes CUDA on the current device** (ComfyUI's `model_management` queries the GPU at import), which leaves a CUDA context (~400 MiB) there for the life of the process. A process meant for another GPU must call `torch.cuda.set_device` before anything imports a model, unpickling a spec included, and a process that only coordinates others shouldn't import one. So `cache_dataset.py` never builds the model in its main process: it gives `dataset_v2.caching.run_caching` a picklable spec factory, which each caching process calls after selecting its GPU. (Once, the main process and every rank held a context on GPU 0, and rank 0 ran out of memory on real data.) `train.py` likewise calls `torch.cuda.set_device` first thing, and modules it imports at the top must not import ComfyUI at module level (`utils/patches.py` imports it inside `apply_patches()`); it once left every rank with a context on GPU 0 (~1.2 GiB lost there with 4 GPUs). `nvidia-smi` lists no processes inside a container: to see which devices a process holds a context on, call the driver's `cuDevicePrimaryCtxGetState` for each device from inside it (via ctypes on `libcuda.so.1`), or compare per-GPU `nvidia-smi --query-gpu=memory.used` between ranks.
- **Dataset worker processes never import the model module.** They get the spec via `dataset_v2.spec.without_callables`; importing a model (ComfyUI) in each worker would initialize CUDA there.
- **The pipeline object should pickle** (without weights): `run_caching` also accepts a `DatasetSpec` directly, whose callables are the pipeline's methods, and pickles it into each spawned process. So no closures or lambdas in its attributes (`ModelWrapper` load functions are `functools.partial`s of module-level functions); `CommonPipeline.__getstate__` leaves out the offloader. `tests/models/` checks this per model.
- **Monkeypatching** of PEFT, TorchInductor, and ComfyUI lives in `utils/patches.py` and `models/base.py`. Check these before assuming library code behaves as documented.
- **comfy-kitchen's RoPE kernels have no backward**, and some ComfyUI models call them in training too. `models/base.py` replaces them with comfy-kitchen's pure PyTorch versions at import (`_differentiable_comfy_kitchen_rope`). A model that crashes with "no autograd formula was registered" for another `comfy_kitchen` op needs the same.
- **ComfyUI submodule bumps frequently break models** (see the many "fix X for newest ComfyUI" commits). After bumping, review the models that reach into `comfy.*` internals, and run `tests/models/`.
- **Cache-affecting changes**: if you change what a model caches (latent scaling, text embedding format, preprocessing), bump the model's `cache_version`: it is part of the cache fingerprints, so `cache_dataset.py` recomputes what changed and `train.py` refuses the stale cache until then. `dataset_v2`'s own media preprocessing (`dataset_v2/media.py`: decoding, resizing, cropping) has no version in the cache keys (`plan.latent_key`), so a change there that alters pixels invalidates nothing by itself: bump every model's `cache_version`, or add a version to the latent key. Users have to re-cache, so tell the user it needs a README "Recent changes" entry (see below).
- **Config conventions**: `alpha` in the adapter config is rejected on purpose (alpha is forced to equal rank). One of `save_every_n_epochs`/`save_every_n_steps`/`save_every_n_examples` is required. The commented example files are the config documentation; new options should be documented in `examples/main_example.toml` or `examples/dataset.toml`.
- **The user writes the README "Recent changes" section.** Don't add entries yourself.

## Adding a new model

1. `models/<name>.py`: the pipeline class, on `ComfyPipeline` (see the model class contract).
2. `models/registry.py`: a new `MODEL_CLASSES` entry.
3. `tests/models/test_<name>.py` (see "Tests for a new model" above).
4. `docs/supported_models.md`: a section with example config and saved LoRA format.
5. `README.md`: the supported models list.
6. `submodules/ComfyUI`: bumped if the model needs newer ComfyUI code.
7. Optionally an example TOML in `examples/`.
