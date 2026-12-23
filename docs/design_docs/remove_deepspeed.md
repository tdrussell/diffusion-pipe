# Removing DeepSpeed: Design Document

Status: Implemented · 2026-12-23<br>
Branch: `dev`

This document specifies how to remove the `deepspeed` dependency from `diffusion-pipe` and replace it with a pure-PyTorch distributed runtime (`torchrun` + `torch.distributed`). It covers the audit of current DeepSpeed usage, alternatives considered, the replacement architecture, file-by-file changes, and the verification plan.

---

## 1. Motivation & Goals

DeepSpeed is currently a hard dependency only because `train.py` uses `PipelineModule` and `PipelineEngine`. None of DeepSpeed's heavy features (ZeRO, DeepSpeed FP16/BF16 master-weight engine, CPU offload, or fused CUDA kernels) are enabled. Meanwhile, DeepSpeed brings significant friction:

- Requires `nvcc` and a matching CUDA toolkit to install/build, and blocks native Windows support.
- Requires 8 monkeypatches across `utils/patches.py` and `train.py` to work around its pipeline engine (schedule reordering to avoid deadlocks with `broadcast_target`, skipping frozen parameter broadcasts, stages with zero trainable parameters in grad-norm clipping, recv-buffer dtype corruption on `pipeline_stages > 2`, layer parameter counting, block-swap `.to()` bypass, etc.).
- Enforces an awkward `assert buffer.grad is not None` invariant at pipeline stage boundaries that forces every model's `to_layers()` to carefully drop unused float tensors between blocks.

### 1.1 Goals

- Remove `deepspeed` from `requirements.txt` and all code paths.
- Keep full feature parity for existing training features:
  - Hybrid data parallelism (DP) and pipeline parallelism (PP, `pipeline_stages >= 1`).
  - Layer partitioning modes: `parameters` (counting all parameters, trainable + frozen), `uniform`, and `manual` (`partition_split`).
  - Dynamic tensor shapes across steps (aspect-ratio buckets, multi-resolution, mixed image/video, per-group batch sizes) and across micro-batches within a step (stripped text-padding lengths, free-AR mode).
  - All activation checkpointing modes (`true`, `'selective'`, `'unsloth'`, reentrant and non-reentrant).
  - `torch.compile(dynamic=True)` per layer.
  - Block swapping (`blocks_to_swap`), `eval_datasets` and inline eval splits, per-group `grad_scale`, `--test_sample`, and all supported optimizers (`torch.optim`, `optimi`, `bitsandbytes`, `torchao` `CPUOffloadOptimizer`, `pytorch_optimizer`, `AdamW8bitKahan`, `Automagic`, `GenericOptim`).
  - Checkpointing and `--resume_from_checkpoint` (`--reset_optimizer`, `--reset_optimizer_params`, `--reset_dataloader`).
- Launch with `torchrun --nproc_per_node=N train.py --config ...` for multi-GPU runs and plain `python train.py --config ...` for single-GPU runs. Drop the `--deepspeed` CLI flag.
- Remove `optimizer.gradient_release` (and `optimizers/gradient_release.py`).
- Delete all DeepSpeed monkeypatches.
- Establish a clean foundation for adding FSDP2 (`torch.distributed.fsdp.fully_shard`) as an optional alternative to pipeline parallelism in a follow-up.

### 1.2 Non-goals

- Backwards compatibility with existing DeepSpeed `global_step*` checkpoints. Runs started after this change use the new native PyTorch checkpoint format.
- FSDP2 implementation (deferred to a follow-up).
- Changing the `model.to_layers()` contract across the 20+ models. Every existing model continues to work without modification (the new PP engine is strictly more permissive than DeepSpeed at stage boundaries).

---

## 2. Alternatives Considered

### Option 1: Pure PyTorch (`torchrun` + `torch.distributed` + lightweight engine) — **Selected**

Replace DeepSpeed with a small, self-contained engine (~350–450 lines across `utils/distributed.py` and `utils/pipeline.py`) built directly on `torch.distributed`. Zero external dependencies, zero monkeypatching, full control over dynamic shapes, block swapping, custom optimizers, and checkpointing, and a clean path to FSDP2 later.

### Why other options were rejected

- **PyTorch `torch.distributed.pipelining` (`PipelineStage` / `Schedule1F1B`)**:
  Inspected in PyTorch 2.13: `_initialize_stage()` runs shape/metadata inference once on the first micro-batch (`arg_mbs[0]`) and pre-allocates fixed-shape `args_recv_info[chunk_id]` buffers reused across every micro-batch and every step. `diffusion-pipe` requires shapes to vary both *across steps* (AR buckets, multi-res, groups) and *across micro-batches within a step* (variable stripped caption lengths, free-AR mode). Adopting `torch.distributed.pipelining` would require fighting or patching its internals just like DeepSpeed.
- **Hugging Face `accelerate`**:
  `accelerate` has no pipeline parallelism (`pipeline_stages > 1` would still require writing a custom PP engine). For single-stage DP, `accelerate.prepare()` conflicts with `dataset_v2` (which already shards by DP rank and collates per micro-batch), custom optimizers (`GenericOptim`, `CPUOffloadOptimizer`), `blocks_to_swap`, `SelectiveCheckpointLayer`, and `scale_gradient`. It adds indirection without solving the hard parts.
- **Lightning Fabric / TorchTitan**:
  Fabric has the same limitations as `accelerate` (no dynamic-shape PP; thin wrappers over DDP/FSDP that conflict with custom loaders and optimizers). TorchTitan builds on `torch.distributed.pipelining` (same static-shape constraint) and is structured as an LLM training app rather than a drop-in library.
- **Drop pipeline parallelism entirely (DDP + FSDP2 only)**:
  Users rely on `pipeline_stages > 1` for LoRA training on quantized models across multiple consumer GPUs and for heterogeneous VRAM splits via `partition_split`, where FSDP is not a drop-in replacement. A ~200-line dynamic-shape 1F1B engine preserves full parity while leaving FSDP2 easy to add later.

---

## 3. Audit of Current DeepSpeed Usage

All 20+ model files in `models/` and the entire `dataset_v2/` package are already free of DeepSpeed (aside from two logger imports). DeepSpeed is confined to:

1. **`train.py`**:
   - CLI argument `deepspeed.add_config_arguments(parser)` (`--deepspeed`), `--local_rank`, `--master_port`.
   - `deepspeed.init_distributed()`, `deepspeed.utils.set_log_level_from_string('info')`.
   - `ds_pipe_module.PipelineModule._count_layer_params` patch (count all params, not only trainable).
   - `deepspeed.pipe.PipelineModule.to` no-op patch for `blocks_to_swap`.
   - `ManualPipelineModule`, `deepspeed.initialize(...)`, `model_engine._support_torch_style_backward = True`, `model_engine._configure_optimizer(...)`.
   - `gradient_release` patches (`DeepSpeedEngine._report_progress`, `PipelineEngine._INSTRUCTION_MAP[ReduceGrads]`, `p.add_`, beta scaling).
   - `model_engine.grid` (DP/PP ranks and world sizes), `model_engine.train_batch()`, `model_engine.eval_batch()`, `model_engine.reset_activation_shape()`, `model_engine.lr_scheduler`, `model_engine.load_checkpoint()`.
   - Console step logging (`steps_per_print`).
2. **`utils/pipeline.py`**:
   - `ManualPipelineModule(deepspeed.pipe.PipelineModule)`, `LayerSpec`, `deepspeed.comm`, `broadcast_target(model_engine, target)`.
3. **`utils/patches.py`**:
   - **4 patches to remove**: `TrainSchedule.steps`, `DeepSpeedEngine._broadcast_model`, `DeepSpeedEngine.clip_fp32_gradients` / `clip_grad_norm_`, `PipelineEngine._allocate_or_extend_buffers`.
   - **3 non-DeepSpeed patches to keep**: PEFT `_move_adapter_to_device_of_base_layer`, Inductor `CachingAutotuner.copy_args_to_cpu_if_needed`, ComfyUI Flux `DoubleStreamBlock.forward` / `SingleStreamBlock.forward`.
4. **`utils/saver.py`**:
   - `deepspeed.comm` and `deepspeed.utils.logging.logger`.
   - `model_engine.grid.get_data_parallel_rank()` / `get_pipe_parallel_rank()` in `save_adapter` / `save_full_model`.
   - `model_engine.save_checkpoint(..., exclude_frozen_parameters=True)` in `save_checkpoint`.
5. **`utils/dataloader.py`**:
   - Passes `model_engine` to `broadcast_target`.
6. **`utils/common.py`**:
   - `import deepspeed.comm.comm as dist`.
   - `one_at_a_time()` reads `os.environ['LOCAL_SIZE']` (DeepSpeed-specific; `torchrun` sets `LOCAL_WORLD_SIZE`).
7. **`optimizers/generic_optim.py`**:
   - `from deepspeed import comm as dist`, `from deepspeed.accelerator import get_accelerator`.
   - Uses `self.mpu.get_model_parallel_group()` for a single `dist.all_reduce` on `total_norm_cuda`.
8. **`optimizers/gradient_release.py`**:
   - Only used by `optimizer.gradient_release`; deleted.
9. **`models/sdxl.py` and `models/flux.py`**:
   - `from deepspeed.utils.logging import logger` → standard `logging.getLogger(__name__)`.
10. **Tests, packaging, docs**:
    - `requirements.txt` (`deepspeed==0.19.9`).
    - `tests/models/conftest.py` (`deepspeed.init_distributed()`).
    - `tests/models/saving.py` (dummy `_ENGINE.grid`).
    - `tests/train/harness.py` (launches `deepspeed` binary).
    - `tests/train/test_train_cosmos_predict2.py`, `tests/dataset_v2/test_trainer_dataloader.py`.
    - `README.md`, `AGENTS.md`, `examples/main_example.toml`, `docs/supported_models.md`, `docs/minimax_h3_notes.md`, `docs/future_work.md`.

---

## 4. Architecture of the Pure-PyTorch Replacement

### 4.1 Process Launch & Distributed Initialization (`utils/distributed.py`, `utils/common.py`)

**Launch commands:**
- Multi-GPU:
  ```bash
  torchrun --nproc_per_node=N train.py --config examples/<config>.toml
  ```
- Single-GPU (either works):
  ```bash
  python train.py --config examples/<config>.toml
  torchrun --nproc_per_node=1 train.py --config examples/<config>.toml
  ```

**CLI changes in `train.py`:**
- Drop `deepspeed.add_config_arguments(parser)` (drops `--deepspeed`, `--deepspeed_config`, etc.), `--local_rank`, and `--master_port`. `torchrun` supplies `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT` via environment variables (previously, `train.py`'s `--master_port` default of 29500 overwrote the launcher's `MASTER_PORT`).

**CUDA device selection ordering (critical):**
- At the very start of `train.py`, before `apply_patches()` or any ComfyUI/model import:
  ```python
  local_rank = int(os.environ.get('LOCAL_RANK', 0))
  torch.cuda.set_device(local_rank)
  ```
  This preserves the fix preventing non-zero ranks from creating an extra ~400 MiB CUDA context on GPU 0.

**Process group initialization (`init_distributed` in `utils/distributed.py`):**
- Read `world_size = int(os.environ.get('WORLD_SIZE', 1))`, `rank = int(os.environ.get('RANK', 0))`, `local_rank = int(os.environ.get('LOCAL_RANK', 0))`.
- When `world_size > 1`: call `torch.distributed.init_process_group(backend='nccl', device_id=torch.device('cuda', local_rank))` (or fallback without `device_id` if backend is `'gloo'` in CPU tests). Register clean teardown (`destroy_process_group`) on exit.
- When `world_size == 1`: **do not require `init_process_group`**. All helpers in `utils/common.py` and `utils/distributed.py` short-circuit cleanly when `not dist.is_initialized()`. This avoids NCCL startup overhead and port collisions on single-GPU runs and simplifies single-GPU tests (`tests/models/conftest.py` no longer needs to initialize a process group).
- Update `utils/common.py`:
  - Replace `deepspeed.comm.comm` with `torch.distributed as dist`.
  - `get_rank()` returns `dist.get_rank() if dist.is_initialized() else 0`.
  - `barrier()` calls `dist.barrier()` only when `dist.is_initialized()`.
  - `broadcast_object(obj, src=0)` wraps `dist.broadcast_object_list` and returns `obj` directly when `not dist.is_initialized()`.
  - `one_at_a_time()` reads `int(os.environ.get('LOCAL_WORLD_SIZE', os.environ.get('LOCAL_SIZE', 1)))` and `int(os.environ.get('LOCAL_RANK', 0))`.

### 4.2 2D DP × PP Process Grid (`ProcessGrid` in `utils/distributed.py`)

Replaces DeepSpeed's `model_engine.grid` and `mpu`.

Given `world_size`, `rank`, and `num_stages = config['pipeline_stages']`:
- Assert `world_size % num_stages == 0`; `dp_size = world_size // num_stages`.
- Topology layout matches DeepSpeed's `(pipe, data)` ordering (DP is the inner axis, PP is the outer axis):
  - `dp_rank = rank % dp_size`
  - `stage_id = rank // dp_size`
  - `stage_to_global(stage) = stage * dp_size + dp_rank`
  - Rank 0 is always `(dp_rank=0, stage_id=0)` (`is_main_process()`).
- Process groups (created only when `dist.is_initialized()`):
  - `dp_group`: ranks `[stage_id * dp_size + d for d in range(dp_size)]` (created across all stages in deterministic order so `dist.new_group` is collective on all ranks).
  - `pp_group`: ranks `[s * dp_size + dp_rank for s in range(num_stages)]` (collective across all DP replicas).
- Properties & methods:
  - `rank`, `world_size`, `dp_rank`, `dp_size`, `stage_id`, `num_stages`
  - `is_first_stage` (`stage_id == 0`), `is_last_stage` (`stage_id == num_stages - 1`), `is_pipe_parallel` (`num_stages > 1`)
  - `prev_rank` (`stage_to_global(stage_id - 1)` if not first else `None`)
  - `next_rank` (`stage_to_global(stage_id + 1)` if not last else `None`)
  - `dp_group`, `pp_group`, `pp_ranks`, `dp_ranks`
  - `stage_to_global(stage)`

`GenericOptim` takes `pp_group=grid.pp_group` instead of `mpu=pipeline_model.mpu()` and runs `dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=self.pp_group)` when `self.pp_group is not None`.

### 4.3 Layer Partitioning & `StageModule` (`utils/pipeline.py`)

**Normalizing `model.to_layers()`:**
- A few models (`models/chroma.py`, `models/auraflow.py`) include a plain function in `to_layers()`. Wrap any non-`nn.Module` callable in a tiny `_FunctionLayer(nn.Module)` whose `forward` calls the function, preserving its class/function name for logging and checkpointable-layer checks.

**Partitioning (`partition_layers(layers, num_stages, method, manual_split=None)`):**
Returns a list of `num_stages + 1` boundary indices `[0, b_1, ..., len(layers)]`:
- `num_stages == 1`: `[0, len(layers)]`.
- `method == 'manual'`: validates `len(manual_split) == num_stages - 1`, monotonically increasing within `(0, len(layers))`, returns `[0, *manual_split, len(layers)]`.
- `method == 'uniform'`: divides `len(layers)` as evenly as possible across `num_stages`.
- `method == 'parameters'` (default): counts **all** parameters in each layer (`sum(p.numel() for p in layer.parameters())`, trainable + frozen, replacing `train.py`'s `_count_all_layer_params` patch) and partitions layers into `num_stages` non-empty contiguous groups minimizing maximum stage parameter count (exact DP or greedy prefix-sum balanced partition, matching DeepSpeed's `partition_balanced`).
- Prints per-stage layer assignments on rank 0 when `num_stages > 1` (just like `ManualPipelineModule`).

**`StageModule(nn.Module)`:**
- Stores this rank's slice of layers in `self.layers = nn.ModuleList(stage_layers)`.
- Activation checkpointing:
  - `activation_checkpointing == False`: calls each layer directly.
  - `activation_checkpointing == 'selective'`: wraps checkpointable layers in `SelectiveCheckpointLayer` *before* `compile()`, identical to current behavior.
  - `activation_checkpointing == True` or `'unsloth'`: stores `checkpoint_func = get_activation_checkpoint_func(config)` and a boolean mask `self._is_checkpointable` (checking `type(layer).__name__ in checkpointable_layers`), calling `checkpoint_func(_range_call(layer), *x)` during `forward()` when `torch.is_grad_enabled()`.
- Single-tensor tuple unwrapping: mirrors DeepSpeed's `exec_range_func` (if `x` is a 1-element tuple, unwrap `x[0]` when passing to a layer; wrap output as a tuple between layers if needed).
- Compilation: `stage_module.compile(dynamic=True)` compiles **each layer individually** (`layer.compile(dynamic=True)`), matching DeepSpeed's `PipelineModule.compile()`. This avoids compiling all transformer blocks into one massive graph, keeps activation-checkpointing boundaries intact, and keeps `SelectiveCheckpointLayer` inside each compiled block.
- Device placement: if `blocks_to_swap == 0`, move `stage_module.to(device)`. If `blocks_to_swap > 0`, skip `.to(device)` (replacing the `PipelineModule.to` monkeypatch).
- `model.pipeline_model = stage_module`: keeps `--test_sample` (`models/base.py:sample()`) working unchanged.

### 4.4 Training & Evaluation Engine (`TrainEngine` in `utils/pipeline.py` or `utils/engine.py`)

`TrainEngine` replaces `DeepSpeedEngine` / `PipelineEngine` with a single clean interface:

- Attributes: `grid`, `stage_module`, `loss_fn`, `optimizer`, `lr_scheduler`, `gradient_accumulation_steps`, `gradient_clipping`, `device`, `activation_checkpointing`.
- Methods:
  - `sync_initial_params()`: if `dp_size > 1`, broadcasts every parameter with `p.requires_grad` from `dp_rank == 0` over `dp_group` (temporarily moving a CPU param to GPU if needed, then back). Frozen parameters are skipped, matching current `_broadcast_model`.
  - `train_batch(micro_batches) -> float`: executes one training step (all micro-batches, DP grad reduction, grad clipping, optimizer step, scheduler step, zero_grad) and returns the step loss as a Python `float` (identical on all ranks).
  - `eval_batch(micro_batches) -> float`: runs forward-only under `torch.no_grad()` over the given list of micro-batches and returns the mean loss as a Python `float` (identical on all ranks).
  - `save_checkpoint(save_root, step, client_state)` / `load_checkpoint(save_root, ...)`.

#### Micro-batch loading
- Stage 0 and Stage `S-1` preload `num_micro_batches` from `TrainerDataLoader` before the step starts, just as `get_data_iterator_for_step()` does today.
- During preloading (`TrainerDataLoader._prepare`), when `grid.is_pipe_parallel`, stage 0 sends `targets` to stage `S-1` via `broadcast_target(grid, t)`. Because preloading finishes *before* the 1F1B schedule begins, target sends never interleave with activation/grad P2P ops (no schedule patching required).
- For each micro-batch, `_load_micro_batch(features, label, device, require_input_grad)` moves tensors to `device`, detaches, and sets `requires_grad_(True)` on floating-point features on stage 0 when activation checkpointing is enabled (required so `torch.utils.checkpoint` backward hooks fire).

#### Single-stage execution (`pipeline_stages == 1`)
- `train_batch(micro_batches)`:
  ```python
  gas = len(micro_batches)
  total_loss = 0.0
  for features, label in micro_batches:
      x, label = _load_micro_batch(features, label, self.device, require_input_grad=self.needs_input_grad)
      output = self.stage_module(x)
      loss = self.loss_fn(output, label)
      total_loss += loss.detach().float()
      (loss / gas).backward()
  ```
- `eval_batch(micro_batches)`: same loop under `torch.no_grad()`, no `.backward()`.

#### Multi-stage dynamic-shape 1F1B execution (`pipeline_stages > 1`)

**Dynamic-shape tensor tuple wire protocol:**
Every inter-stage activation is normalized to a `tuple[Tensor, ...]`. Because shapes and dtypes can change on every micro-batch:
1. Encode metadata into a small fixed-size 1D `int64` tensor on `device` (e.g. `HEADER_SIZE = 128` int64s = 1 KB, supporting up to ~15 tensors of up to 6 dims each; if more ints are needed, slot 0 flags overflow and a second header of exact length is sent):
   - `[num_tensors, (dtype_id, requires_grad_int, ndim, *shape) for each tensor]`
   - `dtype_id` maps via a fixed table covering all PyTorch dtypes used (`float32`, `float16`, `bfloat16`, `int64`, `int32`, `int16`, `int8`, `uint8`, `bool`, `float8_e4m3fn`, `float8_e5m2`).
2. Because the header tensor has a fixed shape (`(128,)`, `int64`), simultaneous peer exchanges (e.g. stage `s` sending activation header to `s+1` while receiving grad header from `s+1`) execute cleanly in a single `dist.batch_isend_irecv`.
3. Once headers are unpacked on both sides (one tiny `.tolist()` of the 1 KB header), the receiver allocates fresh tensors of the exact `(shape, dtype)` for each item (no shared dtype-corrupting recv pool!) and both sides execute a single `dist.batch_isend_irecv` for all payload `isend` + `irecv` ops together.
4. Received tensors with `requires_grad_int == 1` get `.requires_grad_(True)` as leaf tensors for the local stage's autograd graph.

**Backward gradient exchange (removes DeepSpeed's `buffer.grad is not None` trap):**
- On backward, after running `torch.autograd.backward(...)` on the local stage:
  - Inspect each saved `received_input` tensor that had `requires_grad == True`.
  - Build a small `int64` present-mask (fixed-size 1 KB header encoding which of those tensors have `t.grad is not None`, plus their count) and collect the contiguous present `t.grad` tensors.
  - Exchange grad header + payload with `prev_rank` via `batch_isend_irecv`.
  - On the sending stage, unpack the present-mask, match received grads to the corresponding saved `output` tensors, and call `torch.autograd.backward(present_outputs, present_grads)`.
  - If a float tensor passed across a stage boundary receives no gradient downstream, its mask bit is 0, no gradient is sent for it, and nothing crashes. (Note: `check_pipeline_stage_boundaries` in `tests/models/training_step.py` can either be kept strict or relaxed; keeping it working is harmless and catches accidental graph breaks.)

**Deadlock-free 1F1B schedule (handles all `num_stages >= 2` and all `gas >= 1`, including `gas < num_stages`):**
Let `S = num_stages`, `s = stage_id`, `M = num_micro_batches`.
Define `warmup_chunks(k) = min(M, S - k)` for any stage `k`:
- **Warmup phase** (`for i in range(warmup_chunks(s))`):
  1. If `not is_first_stage`: receive activation tuple `x` from `prev_rank`.
  2. Run `out = stage_module(x)` and enqueue `(x, out)` in an in-flight FIFO queue.
  3. If `is_last_stage`: compute `loss = loss_fn(out, label)`, accumulate `total_loss += loss.detach().float()`, and enqueue `loss / M` for backward.
  4. Else (has `next_rank`):
     - If `i < warmup_chunks(s + 1)`: stage `s + 1` consumes micro-batch `i` during its own warmup → send `out` to `next_rank` immediately.
     - Else (`i == warmup_chunks(s + 1)`, which happens only when `M > S - s - 1`): stage `s + 1` consumes micro-batch `i` in its fused 1B1F step → hold `out` as `pending_fwd_send` to fuse with the first `recv_grad` below.
- **1B1F steady-state phase** (`fwd_idx = warmup_chunks(s)`, `bwd_idx = 0`):
  Loop while `bwd_idx < M`:
  1. **Fuse `pending_fwd_send(next)` + `recv_grad(next)`** (skipped on `is_last_stage`):
     - If `pending_fwd_send is not None`: exchange `(send_act → next, recv_grad ← next)` in one fused header `batch_isend_irecv` + one fused payload `batch_isend_irecv`; clear `pending_fwd_send`.
     - Else: receive `grad` from `next_rank`.
  2. **Backward** on FIFO head `(x_b, out_b)` (or `loss_b.backward()` on `is_last_stage`). Collect `bwd_grads` from `x_b` (if `not is_first_stage`). Increment `bwd_idx`.
  3. If `fwd_idx < M`:
     - **Fuse `send_grad(prev)` + `recv_act(prev)`** (on `is_first_stage`, neither applies; just load micro-batch `fwd_idx`):
       - Exchange `(send_grad → prev, recv_act ← prev)` in one fused header `batch_isend_irecv` + one fused payload `batch_isend_irecv`.
     - **Forward** on micro-batch `fwd_idx`: enqueue `(x_f, out_f)` (and `loss / M` on `is_last_stage`), set `pending_fwd_send = out_f` (if `not is_last_stage`). Increment `fwd_idx`.
  4. Else (`fwd_idx == M`, entering cooldown):
     - If `not is_first_stage`: send `bwd_grads` to `prev_rank` (standalone send; `prev_rank` has `pending_fwd_send = None` in cooldown and is doing a standalone `recv_grad`).

Every peer send in warmup, 1B1F, and cooldown matches its neighbor's recv 1-to-1 for every combination of `S >= 2` and `M >= 1` (including `M == 1` and `M < S`).

**Eval schedule (`eval_batch` for `pipeline_stages > 1`):**
Under `torch.no_grad()`, for each micro-batch: `recv_act(prev)` → `stage_module(x)` → `send_act(next)` (last stage computes `loss_fn(out, label)` and averages over `M`).

#### Data-parallel gradient reduction & loss reduction
- **Gradient reduction (`dp_size > 1`)**:
  - After all micro-batches finish backward, reduce trainable gradients across `dp_group` using bucketed coalesced `all_reduce` (`torch._utils._flatten_dense_tensors` / `_unflatten_dense_tensors`, grouped by dtype into ~25 MiB buckets, `dist.all_reduce(buf, op=dist.ReduceOp.AVG, group=dp_group)`).
  - Why unified coalesced `all_reduce` rather than wrapping `StageModule` in `DDP`:
    - `DDP.__init__` rejects modules whose parameters span CPU and CUDA (`blocks_to_swap > 0`), inspects all parameters including ComfyUI `QuantizedTensor`s, and hangs if a trainable parameter is unused on a step unless `find_unused_parameters=True`.
    - DeepSpeed's `PipelineEngine` already does non-overlapped post-accumulation `ReduceGrads`, so bucketed coalesced `all_reduce` is at least as fast as DeepSpeed today and works identically for `pp == 1` and `pp > 1`, `blocks_to_swap`, `QuantizedTensor`, and `torch.compile`.
    - (If profiling multi-GPU full fine-tuning with `gas == 1` later shows `all_reduce` overhead matters, overlapping communication on the final micro-batch via `register_post_accumulate_grad_hook` or opting into `DDP` when `pp == 1 and blocks_to_swap == 0` is a localized optimization.)
  - Handle parameters with `p.grad is None` consistently across DP ranks: if any trainable parameter might get `None` grad on one DP rank and a tensor on another, zero-fill `None` grads only if needed — wait: for parameters that legitimately never get grads on any rank, skipping `p.grad is None` avoids allocating memory (and for standard training every active trainable param gets a grad on every rank; if mixed-branch models ever differ per rank, we can check a cheap all-reduce or document it).
- **Step loss reporting**:
  - On `is_last_stage`, average `total_loss / M`, then `dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG, group=dp_group)` if `dp_size > 1`.
  - If `is_pipe_parallel`, broadcast the scalar loss tensor from `stage_to_global(num_stages - 1)` across `pp_group` so rank 0 (and all ranks) receive the exact mean global loss.

#### Cross-PP gradient norm clipping
- Replaces `utils/patches.py:clip_grad_norm_`:
  ```python
  def clip_grad_norm_(parameters, max_norm, grid: ProcessGrid) -> float:
  ```
  - Computes local squared L2 norm over `[p.grad for p in parameters if p.grad is not None]` in `float32` (returns `0.0` if this stage has no trainable parameters).
  - If `grid.is_pipe_parallel`: `dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM, group=grid.pp_group)`.
  - `total_norm = sq_norm.sqrt()`.
  - If `max_norm > 0`: `clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)` and scales local grads in place (`torch._foreach_mul_` when non-empty).
  - Returns `total_norm.item()`.

#### Optimizer & LR scheduler step + console logging
- Inside `train_batch()`:
  1. Forward + backward over all `gas` micro-batches.
  2. DP gradient all-reduce (`dp_size > 1`).
  3. Global grad norm clipping (if `gradient_clipping > 0`).
  4. `optimizer.step()`
  5. `lr_scheduler.step()`
  6. `optimizer.zero_grad(set_to_none=True)`
- Console logging in `train.py`: on `is_main_process()` every `steps_per_print` steps, print a concise line with step, loss, lr, and step time (replacing DeepSpeed's progress logger).

### 4.5 Native PyTorch Checkpoint Format

No backwards compatibility with DeepSpeed `global_step*` checkpoints is required.

**Layout inside `run_dir`:**
```
<run_dir>/
├── latest                        # text file containing "global_step<step>"
└── global_step<step>/
    ├── client_state.pt           # written by rank 0: format_version, step, examples, num_stages, custom_loader
    ├── stage_<id>_model.pt       # written by dp_rank==0 for each stage: trainable params {name: cpu tensor}
    └── stage_<id>_optim.pt       # written by dp_rank==0 for each stage: optimizer & lr_scheduler state dicts
```

**Design choices:**
- Splitting `stage_<id>_model.pt` from `stage_<id>_optim.pt` allows loading model weights with `weights_only=True`, while loading optimizer state with `weights_only=False` (required because `GenericOptim`'s SVD projector stores a Python object in `optimizer.state`).
- Only parameters with `p.requires_grad` are saved in `stage_<id>_model.pt` (equivalent to DeepSpeed's `exclude_frozen_parameters=True`), so LoRA checkpoints remain small and quantized frozen base weights are never touched.
- `latest` is written by rank 0 via write-to-temp + `os.replace` *after* a `dist.barrier()`, so an interrupted save never corrupts the pointer to the last complete checkpoint.
- On `load_checkpoint`:
  - Reads `latest` to locate `global_step<step>/`.
  - Validates `client_state['num_stages'] == grid.num_stages` (fails clearly instead of silently misloading if `pipeline_stages` changed).
  - Every rank loads `stage_<stage_id>_model.pt` and copies tensors into the stage's live trainable parameters (preserving parameter device and dtype, compatible with `blocks_to_swap`).
  - Unless `reset_optimizer`: loads `stage_<stage_id>_optim.pt` into `optimizer` (saving/restoring `optimizer.param_groups` if `reset_optimizer_params`).
  - Unless `force_constant_lr`, `reset_optimizer`, or `reset_optimizer_params`: loads `lr_scheduler` state.
  - Returns `(ckpt_dir, client_state)` so `train.py` restores `step`, `examples`, and `train_dataloader` identically to before.

### 4.6 Removing `optimizer.gradient_release`

- Delete `optimizers/gradient_release.py`.
- Remove all `gradient_release` code from `train.py`.
- If a config contains `optimizer.gradient_release = true`, raise a clear `ValueError('optimizer.gradient_release has been removed')` in `train.py` / `utils/config.py` rather than silently passing it as an unexpected kwarg to the optimizer class.
- Remove the `gradient_release` snippet from `docs/supported_models.md`.

---

## 5. File-by-File Change List

| File | Changes |
|---|---|
| `utils/distributed.py` *(new)* | `init_distributed()`, `destroy_distributed()`, `ProcessGrid`, `broadcast_trainable_params()`, `all_reduce_grads()`, `clip_grad_norm_()`. |
| `utils/pipeline.py` | Replace `ManualPipelineModule(PipelineModule)` with `_FunctionLayer`, `partition_layers()`, `StageModule`, dynamic-shape P2P wire helpers (`send_tensors`/`recv_tensors`/fused exchanges), `TrainEngine` (single-stage + 1F1B pipeline + eval + native checkpoint save/load). Keep `SelectiveCheckpointLayer`, `get_activation_checkpoint_func`, `split_pipeline_batch`, `scale_gradient`, and update `broadcast_target(grid, target)`. |
| `train.py` | Drop `deepspeed` imports, `--deepspeed`/`--local_rank`/`--master_port`, `gradient_release`, and all 4 DeepSpeed monkeypatches. Use `init_distributed()`, `ProcessGrid`, `StageModule`, `TrainEngine`. Add concise `steps_per_print` logging. |
| `utils/patches.py` | Remove `deepspeed` imports and the 4 DeepSpeed patches (`TrainSchedule.steps`, `_broadcast_model`, `clip_fp32_gradients` / `clip_grad_norm_`, `_allocate_or_extend_buffers`). Keep the PEFT, Inductor, and Flux/ComfyUI patches. |
| `utils/saver.py` | Replace `deepspeed.comm` and `deepspeed.utils.logging.logger` with `utils.common` / `torch.distributed` / `logging`. Use `grid.dp_rank` and `grid.stage_id`. Call `engine.save_checkpoint(...)`. |
| `utils/dataloader.py` | Accept `grid` (or `engine`) and pass `grid` to `broadcast_target`. |
| `utils/common.py` | Replace `deepspeed.comm.comm` with `torch.distributed`; guard calls with `dist.is_initialized()`; fix `one_at_a_time()` to check `LOCAL_WORLD_SIZE` before `LOCAL_SIZE`. |
| `optimizers/generic_optim.py` | Replace `deepspeed.comm` and `get_accelerator` with `torch.distributed` and `torch.tensor(..., device='cuda')`; take `pp_group` instead of `mpu`. |
| `optimizers/gradient_release.py` | Delete. |
| `models/sdxl.py`, `models/flux.py` | Replace `from deepspeed.utils.logging import logger` with `logging.getLogger(__name__)`. |
| `requirements.txt` | Remove `deepspeed==0.19.9`. |
| `tests/models/conftest.py` | Remove `deepspeed.init_distributed()` and single-rank process-group setup (no longer needed when `world_size == 1`). |
| `tests/models/saving.py` | Update dummy `_ENGINE` to match `grid` (`dp_rank`, `stage_id`). |
| `tests/dataset_v2/test_trainer_dataloader.py` | Update dummy `ENGINE` (`is_pipe_parallel=False`) if signature changes. |
| `tests/train/harness.py` | Launch `torchrun` for `num_gpus > 1` (and `sys.executable` or `torchrun --nproc_per_node=1` for `num_gpus == 1`), passing `--master_port` to `torchrun` and dropping `--deepspeed`. |
| `tests/train/test_train_cosmos_predict2.py` | Update docstrings/comments referencing `deepspeed`. |
| `tests/test_pipeline_engine.py` *(new)* | Multi-rank CPU/Gloo unit tests covering `ProcessGrid`, `partition_layers`, 2-stage and 3-stage 1F1B with `gas` `<`, `=`, `>` `num_stages`, per-microbatch dynamic shapes, mixed float/int64/bool tuples, float outputs receiving no grad, DP gradient averaging matching single-rank grads numerically, cross-PP grad norm clipping, and checkpoint save/resume. |
| `README.md`, `AGENTS.md`, `examples/main_example.toml`, `docs/supported_models.md`, `docs/minimax_h3_notes.md`, `docs/future_work.md` | Update install/launch instructions (`torchrun` / `python train.py`, no `nvcc` requirement), remove `gradient_release` docs, update `future_work.md` to reflect DeepSpeed removal with FSDP2 remaining as follow-up. |

---

## 6. Verification Plan

### Phase 1: Single-GPU machine (immediate)
1. **Multi-rank engine unit tests (CPU/Gloo, 2–4 spawned processes)**:
   - `ProcessGrid` topologies: `(dp=2, pp=1)`, `(dp=1, pp=2)`, `(dp=1, pp=3)`, `(dp=2, pp=2)`.
   - 1F1B dynamic-shape pipeline correctness: numerical equivalence of loss and parameter gradients against single-rank reference across `(S=2, gas=1,2,3,4)` and `(S=3, gas=1,2,3,4)` with varying tensor shapes per micro-batch, `int64`/`bool` pass-through tensors, and float tensors that receive no downstream grad.
   - DP gradient averaging & hybrid DP×PP (`2×2`) numerical equivalence against single-rank reference.
   - Cross-PP global gradient norm clipping matching single-rank `clip_grad_norm_`.
   - Native checkpoint save/resume round-trip (weights, optimizer state, scheduler state, `--reset_optimizer`, `--reset_optimizer_params`, `client_state`) across stages.
2. **Existing test suites on 1 GPU**:
   - `python -m pytest tests/dataset_v2/`
   - `python -m pytest tests/models/` (all models' forward+backward, activation checkpointing modes, stage boundary checks, saving).
   - `python -m pytest tests/train/` (single-GPU e2e tests: LoRA & full FT train + resume, `caption_fn`, inline eval splits, group batch sizes, plus verifying both `python train.py` and `torchrun --nproc_per_node=1 train.py`).
3. **Verify zero DeepSpeed imports**: confirm `train.py` and tests pass even if `deepspeed` is not importable.

### Phase 2: Multi-GPU machine (fast-follow)
1. Run the multi-GPU e2e tests under NCCL:
   - `test_train_and_resume_data_parallel` (`num_gpus=2, pipeline_stages=1`).
   - `test_train_and_resume_pipeline_parallel` (`num_gpus=2, pipeline_stages=2`).
   - Add and run a 3-stage or 4-GPU hybrid (`dp=2, pp=2`) smoke test if ≥3–4 GPUs are available.
2. Run a short training + checkpoint-resume smoke test with real weights on multiple GPUs (with `torch.compile`, `activation_checkpointing = true` and `'selective'`).
