# Model optimization passes

Tracks which models have had a dedicated AI optimization pass over their training forward + backward (speed, memory,
`torch.compile` graph breaks and recompiles), and what was learned that may apply to other models. Smaller speedups
made as part of other work don't count as a pass.

After a pass: update the table, add a section under "Per-model notes", and move anything that applies more widely into
"Lessons".

| Model            | File                 | Optimization pass |
|------------------|----------------------|-------------------|
| SDXL             | `sdxl.py`            | ❌                |
| Flux             | `flux.py`            | ❌                |
| HunyuanVideo     | `hunyuan_video.py`   | ❌                |
| Lumina Image 2.0 | `lumina_2.py`        | ❌                |
| Wan2.1           | `wan.py`             | ❌                |
| Chroma           | `chroma.py`          | ❌                |
| SD3              | `sd3.py`             | ❌                |
| Cosmos-Predict2  | `cosmos_predict2.py` | ✅ 2026-12-28     |
| Flux Kontext     | `flux.py`            | ❌                |
| Wan2.2           | `wan.py`             | ❌                |
| Qwen-Image       | `qwen_image.py`      | ❌                |
| Qwen-Image-Edit  | `qwen_image.py`      | ❌                |
| AuraFlow         | `auraflow.py`        | ❌                |
| Z-Image          | `z_image.py`         | ❌                |
| HunyuanVideo-1.5 | `hunyuan_video_15.py`| ❌                |
| Flux 2           | `flux2.py`           | ❌                |
| Anima            | `cosmos_predict2.py` | ✅ 2026-12-28     |
| Ernie-Image      | `ernie_image.py`     | ❌                |
| LTX 2.3          | `ltx2.py`            | ❌                |
| Ideogram4        | `ideogram4.py`       | ❌                |
| Krea 2           | `krea2.py`           | ❌                |
| MiniMax H3       | `minimax_h3.py`      | ❌                |
| Qwen-Image-2.1   | `qwen_image21.py`    | ✅ 2026-12-27     |
| MOSS-Image       | `moss_image.py`      | ❌                |
| MiniMax-H3-Image | `minimax_h3.py`      | ❌                |

## Lessons

Measured on Qwen-Image-2.1 and Cosmos-Predict2 / Anima with torch 2.13. No other model has been checked for these
problems.

### What to look for

- **Quantized layers that don't run quantized.** If a ComfyUI quantized Linear's input dtype differs from its weight's
  (`orig_dtype`, usually bf16), `comfy.ops.cast_bias_weight` dequantizes the whole weight on every forward pass and a
  bf16 matmul runs instead of the int8 kernel. It is silent. The usual cause is that autocast runs LayerNorm in float32
  and the modulated result goes straight into a Linear. Fix: cast back to the hidden states' dtype after the norm and
  modulation. It costs time without `compile` too.
  To detect it, profile an uncompiled step and count `comfy_kitchen::int8_linear`: expect one call per quantized layer
  per forward pass, and with activation checkpointing there are two forward passes per step. One weight dequantization
  per layer in the backward pass is normal.
- **Hitting the recompile limit.** After 8 variants of a function (`torch._dynamo.config.recompile_limit`), dynamo runs
  any new variant uncompiled, with only a warning. Python values that differ per block (such as `block_idx`) become
  guards, so each block can use up a variant. With `block_idx`, blocks 8 and up all ran uncompiled.
- **Reading GPU tensor values in a block** (`.item()`, `.tolist()`, unpacking a `sizes` tensor). Each read is a GPU sync
  and a graph break. If a length is already some tensor's dimension, take it from the shape. Otherwise, read it once in
  the initial or final layer, both with `@torch.compiler.disable`.
- **Attention masks that mask nothing.** At batch size 1, or with equal caption lengths, there is no padding, so pass no
  mask: flash attention doesn't support masks. The model can signal "no mask" between layers with an empty tensor.
  Causal text with right padding needs only `is_causal=True`.
- **The attention backend when a mask is needed.** PyTorch's default choice was the memory-efficient backend. cuDNN was
  faster: 3.46 -> 2.90 s/step at batch size 2. `comfy.ops.scaled_dot_product_attention` prefers cuDNN.
- **Gradients nothing uses.** RoPE tables sent between layers with `requires_grad` get a gradient in every block.
  Qwen-Image-2.1 sends their bits as int32 (`pe.view(torch.int32)`, viewed back in the block), because the stage
  boundary test then required a gradient for every float tensor sent. It no longer does: a float tensor without
  `requires_grad` should work.
- **Blocks that differ from the others**, such as a last block that drops the tensors the final layer doesn't use. The
  flag doubles the compiled variants, and nothing needs it: a stage may ignore tensors it is sent. Removing it stopped
  Cosmos-Predict2 / Anima hitting the recompile limit (`67533b7`). Only HunyuanVideo's double blocks still have one
  (`is_last`): the last joins text and image into one sequence. A separate layer for that would shift the later layers'
  indices, which are part of the parameter names in training checkpoints, so existing ones couldn't be resumed.
- **Backpropagating through frozen layers.** If the initial layer calls `requires_grad_()` on everything it returns, frozen
  layers after it that aren't part of the blocks (Anima's LLM adapter) get a useless backward pass. For reentrant
  checkpointing it's enough that one input of each block requires grad: the hidden states. With activation checkpointing
  the first layer's inputs require grad too, so the others also need a `detach()`.
- **A kernel that takes forever to compile.** At batch size 1, Anima's first step hung for over 10 minutes: Inductor fused
  the sinusoidal timestep embedding with the RMSNorm after it, and Triton got stuck on that one kernel. Batch size 2 was
  fine, so benchmark batch size 1 as well. `faulthandler.dump_traceback_later` shows the main thread in
  `async_compile.wait`, in a generated file under `/tmp/torchinductor_*`, which lists the kernels. Precomputing the
  frequencies as a buffer avoided it.

### Structuring a block for torch.compile

- Compile only the computation all blocks share. Qwen-Image-2.1's `TransformerLayer` overrides `compile()` for this, and
  leaves `block_idx` and the offloader calls in the uncompiled `forward()`. Result: 1 graph for 32 blocks.
  This doesn't apply to `activation_checkpointing = 'selective'`: `SelectiveCheckpointLayer` compiles the whole layer.
  Without block swapping, `block_idx` may be harmless (Anima's early return in the offloader never reads it), so also
  count graphs with `blocks_to_swap`.
- Other stacks of identical blocks (text adapters, refiners) should be compiled per block too. Compiling a layer that loops
  over them inlines them all into one large graph: 74 s for the 6 blocks of Anima's LLM adapter, 20 s with one graph
  per block.
- **Call the block through its `__call__`**, not a function that takes the block. Block swapping relies on the block's
  backward hooks, which otherwise never fire. See `_forward` in `qwen_image21.py` and `_dit_block_forward` in
  `minimax_h3.py`.
- Inductor's attention lowering also adds guards on lengths being multiples of 8: the mask's length, and with flash
  attention the number of queries. Padding masked sequences to a multiple of 8, and using the memory-efficient backend
  for the short text attention, removed two of these.

### Measuring and verifying

- Use real weights and real cached batches, and forward + backward with activation checkpointing on. Also time varying
  shapes and batch size 2 with different caption lengths: fixed shapes hide recompiles and masked attention.
- Count graphs with `torch._dynamo.utils.counters['stats']['unique_graphs']`, and see why they recompile with
  `TORCH_LOGS=recompiles`. Tests can compile with `fullgraph=True` to fail on any graph break.
- Inductor caches compiled code on disk, so first-step times are only comparable with
  `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`.
- **Compare old and new code in float32, not bf16.** In bf16, rounding alone changed the gradients by 40-80% (relative
  norm) with a trained LoRA, which hides real bugs. With autocast forced to float32 (`autocast_to_float32` in
  `tests/models/training_step.py`), quantized weights are dequantized to float32, so old and new should agree almost
  exactly. Then check that both are about equally far from that reference in bf16.
- Test block swapping separately. Uncompiled, its output should be identical to a run without swapping.

## Per-model notes

### Qwen-Image-2.1 (2026-12-27, commit `3b50c59`)

RTX 4090, `qwen_image_2.1_int8_convrot`, rank 32 LoRA, about 1024x1024, `activation_checkpointing = true` unless noted.
A real `train.py` run at batch size 1 with `compile = true` went from about 2.59 to 1.32 s/step. Forward + backward only:

| Setup                                | Before | After  |
|--------------------------------------|--------|--------|
| Batch 1, compiled                    | 2.05 s | 1.29 s |
| Batch 1, not compiled                | 2.53 s | 1.76 s |
| Batch 2, varying shapes, compiled    | 6.93 s | 2.85 s |
| `blocks_to_swap = 16`, compiled      | 3.03 s | 2.08 s |
| `'unsloth'` checkpointing, compiled  | 2.56 s | 1.41 s |
| `'selective'` checkpointing, compiled| OOM    | 1.08 s (21.6 GiB peak) |

Found: 4 of the 6 quantized layers per block were dequantized on every forward pass (`to_q`, `to_k`, `to_v`, `gate_up`);
24 of 32 blocks ran uncompiled; a graph break and GPU syncs in every block; attention masks that masked nothing; unused
RoPE gradients. The speedup wasn't broken down by fix. In float32 the output is identical to the old code's, and the
gradients agree to about 1e-4.

Not done:
- With LoRA the shared modulation is frozen, but blocks still compute gradients for it. Detaching it gained only 1.8%.
- The backward pass dequantizes every weight: about 2% of GPU time. For these rotated (convrot) weights, rotating the
  gradient instead of the weight should be cheaper. Not tried.
- Mixing batch sizes, shapes and eval in one process used all 8 variants, and went over the limit with `'selective'`.
  Raising `recompile_limit` in `train.py` would avoid that for every model, but wasn't tried.
- Not run on multiple GPUs. The single-GPU stage boundary tests pass.

### Cosmos-Predict2 / Anima (2026-12-28)

An earlier pass (`c2d7d28`, `67533b7`) had already optimized the blocks. This one fixed what it missed, mostly compile time.

RTX 4090, `anima-base-v1.0` (bf16), rank 32 LoRA, frozen LLM adapter, about 1024x1024, `activation_checkpointing = true`.
Forward + backward only:

| Setup                                       | Before                 | After  |
|---------------------------------------------|------------------------|--------|
| Batch 1, compiled: first step, cold cache   | stuck for over 10 min  | 43 s   |
| Batch 2, compiled: first step, cold cache   | 141 s                  | 53 s   |
| Batch 1, varying shapes, compiled           | 0.52 s (*)             | 0.52 s |
| Batch 2, varying shapes, compiled           | 1.07 s                 | 1.07 s |
| Batch 1, not compiled                       | 0.71 s                 | 0.70 s |
| `blocks_to_swap = 14`, compiled             | 1.24 s (*)             | 1.12 s |
| `blocks_to_swap = 14`, not compiled         | not measured           | 1.15 s |

(*) With the stuck kernel worked around. Without that, batch size 1 doesn't get past the first step.

After only: `'unsloth'` 0.58 s, `'selective'` 0.41 s (10.8 GiB peak), full fine-tuning 0.54 s, two images of different sizes
1.21 s. A real `train.py` run at batch size 1 with `compile = true` takes 0.61 s/step.

Found: a Triton kernel that got stuck compiling at batch size 1; the LLM adapter's blocks compiled as one graph; a backward
pass through the frozen LLM adapter; with block swapping, a recompile per block up to the limit, and graph breaks from the
backward hooks. In float32 the output is identical to the old code's and the gradients agree to 2e-6, except that the
timestep frequencies are now computed on the CPU, which rounds differently (output 8e-7, gradients 6e-4).

Not done:
- When compiled, 80% of GPU time is matmuls and flash attention, so little is left to gain in the step itself.
- Block swapping is limited by the transfers in `utils/offloading.py`, which all models share: about 0.6 s/step here.
- The multi-GPU end-to-end tests pass (tiny models), but speed wasn't measured on multiple GPUs.
- Token counts below and above 4096 (1024x1024) compile separately: about 14 s, once.
