# Optimizers

Optimizers are configured in the `[optimizer]` table of the training TOML config. All keys other than `type` (and
`beta2_half_life`, if set) are passed through as keyword arguments to the optimizer class.

- Built-in `type` names are matched case-insensitively.
- 1D parameters (biases, norms) and `nn.Embedding` weights automatically receive zero weight decay.
- `beta2_half_life`: optional helper (in examples) that overrides `betas[1]` with `0.5 ** (global_batch_size / beta2_half_life)`.

## `adamw_optimi` (default)

AdamW from the `optimi` library. Good default because it automatically uses Kahan summation when training `bfloat16` weights.

```toml
[optimizer]
type = 'adamw_optimi'
lr = 2e-5
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-8
```

## `AdamW8bitKahan`

8-bit AdamW with Kahan summation for lower VRAM usage.

```toml
[optimizer]
type = 'AdamW8bitKahan'
lr = 2e-5
betas = [0.9, 0.99]
weight_decay = 0.01
stabilize = false
```

## `GenericOptim`

Custom optimizer supporting Adam, Muon, and several matrix-oriented methods, with Kahan summation when training
`bfloat16` weights. Set at most one of: `muon`, `adamuon`, `normuon`, `sinkhorn`, `dion2`, `dion3`, `anvil`.

Matrix methods apply to the hidden weight matrices (and conv kernels, viewed with one row per output channel) with both
dimensions at least 32. Everything else (biases, norms, embeddings, input/output projections, timestep embedders) uses
Adam with the same `lr` and `betas`. See `optimizers/generic_optim.py` for the full option list.

```toml
[optimizer]
type = 'GenericOptim'
dion3 = true
# Dion2 and Dion3 are Muon and NorMuon on only this fraction of each matrix's rows per step, which is several times faster.
# The default is 0.25.
dion_fraction = 0.25
# A more accurate orthogonalization than the default, Newton-Schulz. Recommended with Dion.
polar_express = true
lr = 2e-5
# Don't use a large second value (like 0.999) with NorMuon, Dion3, or ANVIL.
betas = [0.9, 0.95]
weight_decay = 0.01
eps = 1e-8
# How updates of Muon-like methods scale with the size of a matrix. The default, 'rms', suits Adam-like learning rates.
# 'spectral' (sqrt(out / in), as in Microsoft's Dion code) needs a much larger lr, about 10 times for matrices of size 2048.
# Then use adam_lr_multiplier to lower it again for everything that uses Adam.
#matrix_lr_scaling = 'spectral'
#adam_lr_multiplier = 0.1
# Treat matrices that are several in one (like Q, K and V, or the two halves of a gated MLP) as separate ones. Only for full
# fine-tuning, and only for models that declare fused_matrices.
#split_fused_matrices = true
# Keeps the optimizer state of >=2D parameters in RAM (or use kahan_buffer_offload = true for only the Kahan buffer).
#cpu_offload = true
```

### ANVIL (`anvil = true`)

ANVIL (from modded-nanogpt PR #360) is NorMuon with twin-rail Nesterov momentum (fast + slow EMAs blended into a
Nesterov lookahead controlled by `betas[0]`), a 6-step quintic orthogonalization cascade, and cautious weight decay
gated on the slow rail's sign. `betas[1]` is the per-lane energy EMA decay (use around `0.9`–`0.95`, not `0.999`).
Compared to NorMuon it stores one extra full-size momentum buffer (`exp_avg_slow`) per matrix, which is covered by
`cpu_offload = true`.

```toml
[optimizer]
type = 'GenericOptim'
anvil = true
lr = 2e-5
betas = [0.9, 0.9]
weight_decay = 0.01
eps = 1e-8
# Optional ANVIL tuning (defaults shown):
#anvil_fast_beta = 0.85     # fast-rail EMA decay after anvil_engage_step (before it, betas[0] is used)
#anvil_slow_beta = 0.98     # slow-rail EMA decay (accumulates from step 1 and gates cautious weight decay)
#anvil_fast_weight = 0.45   # fast-rail weight in the blend: w * fast + (1 - w) * slow
#anvil_engage_step = 0      # initial steps using only the fast rail before blending in the slow rail
```

## `automagic`

Automagic optimizer from AI-Toolkit. In practice this tends to give slightly worse results than AdamW with a properly
tuned learning rate, but it can be useful if you want to avoid tuning `lr`.

```toml
[optimizer]
type = 'automagic'
weight_decay = 0.01
```

## Other built-in types

Defined in `train.py`:

- `adamw`: `torch.optim.AdamW`
- `adamw8bit`: `bitsandbytes.optim.AdamW8bit`
- `stableadamw`: `optimi.StableAdamW`
- `sgd`: `torch.optim.SGD`
- `offload`: `torchao.prototype.low_bit_optim.CPUOffloadOptimizer` wrapping fused `torch.optim.AdamW`

## `pytorch-optimizer`

Any `type` not listed above is dynamically loaded by exact class name from the `pytorch-optimizer` library.

```toml
[optimizer]
type = 'Prodigy'
lr = 1
betas = [0.9, 0.99]
weight_decay = 0.01
```
