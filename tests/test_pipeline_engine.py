"""Multi-rank CPU/Gloo tests for utils/distributed.py and utils/pipeline.py.

Verifies the pure-PyTorch distributed engine without needing multiple GPUs:
- ProcessGrid 2D DP×PP topology;
- partition_layers (parameters including frozen params, uniform, manual);
- dynamic-shape 1F1B pipeline execution across S=2,3 and gas=1..4 (including gas < S), with varying tensor shapes per
  micro-batch, non-float (int64, bool, empty) inter-stage tensors, float tensors that get no downstream grad, and
  activation checkpointing;
- exact numerical equivalence of loss, gradients, global grad norm, and updated weights vs a single-rank reference
  for PP, DP, and hybrid 2×2 DP×PP;
- stages with zero trainable parameters;
- native checkpoint save and resume across pipeline stages.
"""

from collections import defaultdict
import os
from pathlib import Path
import socket

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp

from utils.distributed import ProcessGrid, all_reduce_grads, broadcast_trainable_params, clip_grad_norm_
from utils.pipeline import (
    StageModule,
    TrainEngine,
    broadcast_target,
    get_activation_checkpoint_func,
    partition_layers,
    scale_gradient,
)


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# Toy multi-layer model exercising dynamic shapes, non-float pass-throughs,
# unused float tensors (grad=None), and plain function layers.
# ---------------------------------------------------------------------------

class InitLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, inputs):
        x, extra_float, idx_int, flag_bool, empty_t = inputs
        h = self.proj(x)
        # Pass along extra_float (never used by later layers -> gets no grad), idx_int (int64), flag_bool, empty_t.
        return h, extra_float, idx_int, flag_bool, empty_t


class BlockLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, inputs):
        h, extra_float, idx_int, flag_bool, empty_t = inputs
        # Use idx_int and flag_bool so they must arrive with exact int64/bool dtypes.
        assert idx_int.dtype == torch.int64
        assert flag_bool.dtype == torch.bool
        assert empty_t.numel() == 0
        scale = idx_int.float().mean() * 0.01 + (1.0 if flag_bool.any() else 0.5)
        h = h + self.fc2(torch.relu(self.fc1(h))) * scale
        return h, extra_float, idx_int, flag_bool, empty_t


def _passthrough_fn(inputs):
    """Plain function layer (like chroma/auraflow) to verify _FunctionLayer wrapping."""
    return inputs


class OutLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.head = nn.Linear(d, d)

    def forward(self, inputs):
        h, _unused_float, _idx_int, _flag_bool, _empty_t = inputs
        return self.head(h)


def _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=()):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = [InitLayer(d)]
        for i in range(num_blocks):
            blk = BlockLayer(d)
            if i in freeze_blocks:
                for p in blk.parameters():
                    p.requires_grad_(False)
            layers.append(blk)
            if i == 1:
                layers.append(_passthrough_fn)
        layers.append(OutLayer(d))
    return layers


def _loss_fn(output, label):
    target, mask = label
    loss = ((output - target) ** 2)
    if mask.numel() > 0:
        loss = loss * mask
    return loss.mean()


def _make_dynamic_micro_batches(num_mbs, d=8, seed=0):
    """Build micro-batches where every micro-batch has a distinct sequence length (dynamic shape per micro-batch)."""
    g = torch.Generator().manual_seed(seed)
    mbs = []
    for i in range(num_mbs):
        seq_len = 3 + ((i * 2 + seed) % 5)  # varies across micro-batches: 3, 5, 7, 4, ...
        bs = 2
        x = torch.randn(bs, seq_len, d, generator=g)
        extra_float = torch.randn(bs, 2, d, generator=g)
        idx_int = torch.randint(1, 10, (bs, seq_len), dtype=torch.int64, generator=g)
        flag_bool = torch.tensor([i % 2 == 0, True], dtype=torch.bool)
        empty_t = torch.tensor([])
        target = torch.randn(bs, seq_len, d, generator=g)
        mask = torch.tensor([]) if i % 2 == 0 else torch.ones(bs, seq_len, 1)
        grad_scale = torch.tensor([1.0 if i % 2 == 0 else 0.5])
        mbs.append(((x, extra_float, idx_int, flag_bool, empty_t), (target, mask, grad_scale)))
    return mbs


class _DummyOptim(torch.optim.Optimizer):
    def __init__(self):
        self.state = defaultdict(dict)
        self.param_groups = []

    def step(self, closure=None):
        pass

    def zero_grad(self, set_to_none=True):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, sd):
        pass


def _run_reference_steps(layers_fn, steps_mbs, lr=1e-2, max_norm=1.0, ckpt_mode=False):
    """Single-process reference training loop returning per-step losses and final full parameter state."""
    layers = layers_fn()
    grid = ProcessGrid(num_stages=1, world_size=1, rank=0)
    ckpt_func = get_activation_checkpoint_func({'activation_checkpointing': True, 'reentrant_activation_checkpointing': False}) if ckpt_mode else None
    stage = StageModule(
        layers, grid,
        activation_checkpointing=ckpt_mode,
        checkpointable_layers=['BlockLayer'],
        checkpoint_func=ckpt_func,
    )
    trainable = [p for p in stage.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr) if trainable else _DummyOptim()
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.5, total_iters=10)
    engine = TrainEngine(
        stage_module=stage,
        grid=grid,
        loss_fn=scale_gradient(_loss_fn),
        gradient_accumulation_steps=len(steps_mbs[0]),
        gradient_clipping=max_norm,
        device=torch.device('cpu'),
        optimizer=opt,
        lr_scheduler=sched,
        activation_checkpointing=ckpt_mode,
    )
    losses = []
    grad_norms = []
    for mbs in steps_mbs:
        losses.append(engine.train_batch(mbs, num_micro_batches=len(mbs)))
        grad_norms.append(engine._last_grad_norm)
    eval_loss = engine.eval_batch(steps_mbs[0], num_micro_batches=len(steps_mbs[0]))
    flat_params = [p.detach().clone() for p in stage.parameters()]
    return losses, grad_norms, eval_loss, flat_params


def _spawn(world_size, fn, *args):
    port = _free_port()
    mp.spawn(_worker_entry, args=(world_size, port, fn, args), nprocs=world_size, join=True)


def _worker_entry(rank, world_size, port, fn, args):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group('gloo', rank=rank, world_size=world_size)
    try:
        fn(rank, world_size, *args)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Unit tests: partition_layers & ProcessGrid
# ---------------------------------------------------------------------------

def test_partition_layers_methods():
    layers = _build_layers(d=8, num_blocks=4, freeze_blocks=(0, 1, 2, 3))
    # All params are counted even when blocks are frozen.
    bounds = partition_layers(layers, num_stages=2, method='parameters')
    assert bounds[0] == 0 and bounds[-1] == len(layers) and len(bounds) == 3
    assert 1 <= bounds[1] <= len(layers) - 1

    # Uniform split across 3 stages.
    u_bounds = partition_layers(layers, num_stages=3, method='uniform')
    assert u_bounds[0] == 0 and u_bounds[-1] == len(layers) and len(u_bounds) == 4
    sizes = [b - a for a, b in zip(u_bounds, u_bounds[1:])]
    assert max(sizes) - min(sizes) <= 1

    # Manual split.
    m_bounds = partition_layers(layers, num_stages=3, method='manual', manual_split=[2, 5])
    assert m_bounds == [0, 2, 5, len(layers)]

    with pytest.raises(AssertionError):
        partition_layers(layers, num_stages=3, method='manual', manual_split=[2])
    with pytest.raises(ValueError):
        partition_layers(layers, num_stages=2, method='manual', manual_split=[0])
    with pytest.raises(ValueError):
        partition_layers(layers, num_stages=2, method='bogus')


def _check_grid_worker(rank, world_size, num_stages):
    grid = ProcessGrid(num_stages=num_stages)
    dp_size = world_size // num_stages
    assert grid.dp_size == dp_size
    assert grid.dp_rank == rank % dp_size
    assert grid.stage_id == rank // dp_size
    assert grid.stage_to_global(grid.stage_id) == rank
    assert grid.is_first_stage == (grid.stage_id == 0)
    assert grid.is_last_stage == (grid.stage_id == num_stages - 1)
    assert grid.is_pipe_parallel == (num_stages > 1)
    if grid.dp_group is not None:
        t = torch.tensor([rank], dtype=torch.int64)
        dist.all_reduce(t, group=grid.dp_group)
        assert t.item() == sum(grid.dp_ranks)
    if grid.pp_group is not None:
        t = torch.tensor([rank], dtype=torch.int64)
        dist.all_reduce(t, group=grid.pp_group)
        assert t.item() == sum(grid.pp_ranks)


@pytest.mark.parametrize('world_size,num_stages', [(2, 1), (2, 2), (3, 3), (4, 2)])
def test_process_grid_topologies(world_size, num_stages):
    _spawn(world_size, _check_grid_worker, num_stages)


# ---------------------------------------------------------------------------
# Multi-rank 1F1B pipeline equivalence (S=2,3; gas=1..4; dynamic shapes; ckpt)
# ---------------------------------------------------------------------------

def _pipeline_equiv_worker(rank, world_size, num_stages, gas, ckpt_mode, freeze_middle, ref_losses, ref_norms, ref_eval, ref_params):
    grid = ProcessGrid(num_stages=num_stages)
    freeze_blocks = (1, 2) if freeze_middle else ()
    layers = _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=freeze_blocks)
    ckpt_func = get_activation_checkpoint_func({'activation_checkpointing': True, 'reentrant_activation_checkpointing': False}) if ckpt_mode else None
    stage = StageModule(
        layers, grid,
        partition_method='uniform',
        activation_checkpointing=ckpt_mode,
        checkpointable_layers=['BlockLayer'],
        checkpoint_func=ckpt_func,
    )
    trainable = [p for p in stage.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2) if trainable else _DummyOptim()
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.5, total_iters=10)
    engine = TrainEngine(
        stage_module=stage,
        grid=grid,
        loss_fn=scale_gradient(_loss_fn),
        gradient_accumulation_steps=gas,
        gradient_clipping=1.0,
        device=torch.device('cpu'),
        optimizer=opt,
        lr_scheduler=sched,
        activation_checkpointing=ckpt_mode,
    )

    steps_mbs = [_make_dynamic_micro_batches(gas, d=8, seed=step) for step in range(2)]
    for step_idx, mbs in enumerate(steps_mbs):
        local_mbs = mbs if (grid.is_first_stage or grid.is_last_stage) else None
        loss = engine.train_batch(local_mbs, num_micro_batches=gas)
        assert loss == pytest.approx(ref_losses[step_idx], rel=1e-5, abs=1e-5)
        assert engine._last_grad_norm == pytest.approx(ref_norms[step_idx], rel=1e-5, abs=1e-5)

    eval_mbs = steps_mbs[0] if (grid.is_first_stage or grid.is_last_stage) else None
    eval_loss = engine.eval_batch(eval_mbs, num_micro_batches=gas)
    assert eval_loss == pytest.approx(ref_eval, rel=1e-5, abs=1e-5)

    # Compare this stage's updated parameters against the exact slice of ref_params.
    all_layers = _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=freeze_blocks)
    start, stop = stage.parts[grid.stage_id], stage.parts[grid.stage_id + 1]
    offset = sum(len(list(l.parameters())) for l in all_layers[:start] if isinstance(l, nn.Module))
    local_params = [p.detach() for p in stage.parameters()]
    for lp, rp in zip(local_params, ref_params[offset : offset + len(local_params)]):
        torch.testing.assert_close(lp, rp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('num_stages,gas', [(2, 1), (2, 2), (2, 4), (3, 1), (3, 2), (3, 4)])
def test_pipeline_1f1b_dynamic_shapes(num_stages, gas):
    steps_mbs = [_make_dynamic_micro_batches(gas, d=8, seed=step) for step in range(2)]
    ref_losses, ref_norms, ref_eval, ref_params = _run_reference_steps(
        lambda: _build_layers(d=8, num_blocks=4, seed=123), steps_mbs, ckpt_mode=False,
    )
    _spawn(num_stages, _pipeline_equiv_worker, num_stages, gas, False, False, ref_losses, ref_norms, ref_eval, ref_params)


def test_pipeline_1f1b_with_checkpointing_and_frozen_middle_stage():
    # Stage 1 (middle of 3 stages) has only frozen blocks -> 0 trainable params, DummyOptimizer, cross-PP clip.
    gas = 3
    steps_mbs = [_make_dynamic_micro_batches(gas, d=8, seed=step) for step in range(2)]
    ref_losses, ref_norms, ref_eval, ref_params = _run_reference_steps(
        lambda: _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=(1, 2)), steps_mbs, ckpt_mode=True,
    )
    _spawn(3, _pipeline_equiv_worker, 3, gas, True, True, ref_losses, ref_norms, ref_eval, ref_params)


# ---------------------------------------------------------------------------
# Data parallelism & hybrid 2×2 DP×PP equivalence
# ---------------------------------------------------------------------------

def _dp_hybrid_worker(rank, world_size, num_stages, gas_per_rank, ref_losses, ref_norms, ref_params):
    grid = ProcessGrid(num_stages=num_stages)
    # Give dp_rank != 0 deliberately different initial weights to verify sync_initial_params() broadcasts from dp_rank=0.
    seed = 123 if grid.dp_rank == 0 else 999
    layers = _build_layers(d=8, num_blocks=4, seed=seed)
    # Keep frozen weights identical (only trainable params are broadcast).
    stage = StageModule(layers, grid, partition_method='uniform')
    opt = torch.optim.AdamW([p for p in stage.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.5, total_iters=10)
    engine = TrainEngine(
        stage_module=stage,
        grid=grid,
        loss_fn=scale_gradient(_loss_fn),
        gradient_accumulation_steps=gas_per_rank,
        gradient_clipping=1.0,
        device=torch.device('cpu'),
        optimizer=opt,
        lr_scheduler=sched,
    )
    engine.sync_initial_params()

    # Global step has dp_size * gas_per_rank micro-batches; shard across DP ranks.
    dp_size = grid.dp_size
    for step_idx in range(2):
        all_mbs = _make_dynamic_micro_batches(dp_size * gas_per_rank, d=8, seed=step_idx)
        my_mbs = all_mbs[grid.dp_rank * gas_per_rank : (grid.dp_rank + 1) * gas_per_rank]
        if grid.is_pipe_parallel and (grid.is_first_stage or grid.is_last_stage):
            # Also exercise broadcast_target from stage 0 -> last stage.
            new_mbs = []
            for feats, (tgt, mask, gs) in my_mbs:
                # Corrupt stage last's local target before broadcast so test proves stage 0's target is used.
                t_in = tgt if grid.is_first_stage else torch.zeros_like(tgt)
                t_synced = broadcast_target(grid, t_in)
                new_mbs.append((feats, (t_synced, mask, gs)))
            my_mbs = new_mbs
        local_mbs = my_mbs if (grid.is_first_stage or grid.is_last_stage) else None
        loss = engine.train_batch(local_mbs, num_micro_batches=gas_per_rank)
        assert loss == pytest.approx(ref_losses[step_idx], rel=1e-5, abs=1e-5)
        assert engine._last_grad_norm == pytest.approx(ref_norms[step_idx], rel=1e-5, abs=1e-5)

    all_layers = _build_layers(d=8, num_blocks=4, seed=123)
    start, stop = stage.parts[grid.stage_id], stage.parts[grid.stage_id + 1]
    offset = sum(len(list(l.parameters())) for l in all_layers[:start] if isinstance(l, nn.Module))
    for lp, rp in zip(stage.parameters(), ref_params[offset:]):
        torch.testing.assert_close(lp.detach(), rp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('world_size,num_stages,gas_per_rank', [(2, 1, 2), (4, 2, 2)])
def test_dp_and_hybrid_dp_pp_equivalence(world_size, num_stages, gas_per_rank):
    dp_size = world_size // num_stages
    # Single-rank reference runs all dp_size * gas_per_rank micro-batches in one step -> identical averaged grad.
    steps_mbs = [_make_dynamic_micro_batches(dp_size * gas_per_rank, d=8, seed=step) for step in range(2)]
    ref_losses, ref_norms, _, ref_params = _run_reference_steps(
        lambda: _build_layers(d=8, num_blocks=4, seed=123), steps_mbs,
    )
    _spawn(world_size, _dp_hybrid_worker, num_stages, gas_per_rank, ref_losses, ref_norms, ref_params)


# ---------------------------------------------------------------------------
# Checkpoint save & resume across 2 pipeline stages
# ---------------------------------------------------------------------------

def _checkpoint_resume_worker(rank, world_size, ckpt_root, ref_step3_loss, ref_params):
    grid = ProcessGrid(num_stages=2)
    gas = 2
    steps_mbs = [_make_dynamic_micro_batches(gas, d=8, seed=step) for step in range(3)]

    def make_engine(seed):
        layers = _build_layers(d=8, num_blocks=4, seed=seed)
        stage = StageModule(layers, grid, partition_method='uniform')
        opt = torch.optim.AdamW([p for p in stage.parameters() if p.requires_grad], lr=1e-2)
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.5, total_iters=10)
        return stage, opt, sched, TrainEngine(
            stage_module=stage, grid=grid, loss_fn=scale_gradient(_loss_fn),
            gradient_accumulation_steps=gas, gradient_clipping=1.0,
            device=torch.device('cpu'), optimizer=opt, lr_scheduler=sched,
        )

    # Run 2 steps and save checkpoint.
    stage1, _, _, eng1 = make_engine(seed=123)
    for mbs in steps_mbs[:2]:
        eng1.train_batch(mbs, num_micro_batches=gas)
    eng1.save_checkpoint(ckpt_root, step=2, client_state={'step': 2, 'examples': 8, 'custom_loader': {'batches_consumed': 2}})

    # Build fresh engine with different random weights (999) and resume from checkpoint.
    stage2, opt2, sched2, eng2 = make_engine(seed=999)
    load_path, client_state = eng2.load_checkpoint(ckpt_root)
    assert load_path is not None
    assert client_state['step'] == 2 and client_state['examples'] == 8

    # Run step 3 and verify exact numerical match with uninterrupted 3-step reference!
    step3_loss = eng2.train_batch(steps_mbs[2], num_micro_batches=gas)
    assert step3_loss == pytest.approx(ref_step3_loss, rel=1e-5, abs=1e-5)

    all_layers = _build_layers(d=8, num_blocks=4, seed=123)
    start = stage2.parts[grid.stage_id]
    offset = sum(len(list(l.parameters())) for l in all_layers[:start] if isinstance(l, nn.Module))
    for lp, rp in zip(stage2.parameters(), ref_params[offset:]):
        torch.testing.assert_close(lp.detach(), rp, rtol=1e-5, atol=1e-5)

    # Verify loading with a mismatched num_stages raises a clear ValueError.
    if rank == 0:
        bad_grid = ProcessGrid(num_stages=1, world_size=1, rank=0)
        bad_stage = StageModule(_build_layers(d=8, num_blocks=4, seed=999), bad_grid)
        bad_opt = torch.optim.AdamW([p for p in bad_stage.parameters() if p.requires_grad], lr=1e-2)
        bad_eng = TrainEngine(bad_stage, bad_grid, scale_gradient(_loss_fn), gas, 1.0, torch.device('cpu'), optimizer=bad_opt)
        with pytest.raises(ValueError, match='pipeline_stages=2'):
            bad_eng.load_checkpoint(ckpt_root)


def test_pipeline_checkpoint_save_and_resume(tmp_path):
    gas = 2
    steps_mbs = [_make_dynamic_micro_batches(gas, d=8, seed=step) for step in range(3)]
    ref_losses, _, _, ref_params = _run_reference_steps(
        lambda: _build_layers(d=8, num_blocks=4, seed=123), steps_mbs,
    )
    _spawn(2, _checkpoint_resume_worker, str(tmp_path), ref_losses[2], ref_params)


# ---------------------------------------------------------------------------
# Multi-GPU CUDA/NCCL tests (skipped when fewer than the required GPUs exist)
# ---------------------------------------------------------------------------

def _nccl_worker_entry(rank, world_size, port, fn, args):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', rank=rank, world_size=world_size, device_id=device)
    try:
        fn(rank, world_size, device, *args)
    finally:
        dist.destroy_process_group()


def _spawn_nccl(world_size, fn, *args):
    port = _free_port()
    mp.spawn(_nccl_worker_entry, args=(world_size, port, fn, args), nprocs=world_size, join=True)


def _nccl_dp_pp_worker(rank, world_size, device, num_stages, gas_per_rank, ckpt_mode, freeze_middle, ref_losses, ref_norms, ref_eval, ref_params_cpu):
    grid = ProcessGrid(num_stages=num_stages)
    freeze_blocks = (1, 2) if freeze_middle else ()
    seed = 123 if grid.dp_rank == 0 else 999
    layers = _build_layers(d=8, num_blocks=4, seed=seed, freeze_blocks=freeze_blocks)
    if freeze_middle and grid.dp_rank != 0:
        # Frozen params are not broadcast (assumed loaded identically from disk on every rank).
        ref_layers = _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=freeze_blocks)
        for l, rl in zip(layers, ref_layers):
            if isinstance(l, nn.Module):
                for p, rp in zip(l.parameters(), rl.parameters()):
                    if not p.requires_grad:
                        p.data.copy_(rp.data)

    ckpt_func = (
        get_activation_checkpoint_func({'activation_checkpointing': True, 'reentrant_activation_checkpointing': False})
        if ckpt_mode
        else None
    )
    stage = StageModule(
        layers, grid,
        partition_method='uniform',
        activation_checkpointing=ckpt_mode,
        checkpointable_layers=['BlockLayer'],
        checkpoint_func=ckpt_func,
    ).to(device)
    trainable = [p for p in stage.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2) if trainable else _DummyOptim()
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.5, total_iters=10)
    engine = TrainEngine(
        stage_module=stage,
        grid=grid,
        loss_fn=scale_gradient(_loss_fn),
        gradient_accumulation_steps=gas_per_rank,
        gradient_clipping=1.0,
        device=device,
        optimizer=opt,
        lr_scheduler=sched,
        activation_checkpointing=ckpt_mode,
    )
    engine.sync_initial_params()

    dp_size = grid.dp_size
    for step_idx in range(2):
        all_mbs = _make_dynamic_micro_batches(dp_size * gas_per_rank, d=8, seed=step_idx)
        my_mbs = all_mbs[grid.dp_rank * gas_per_rank : (grid.dp_rank + 1) * gas_per_rank]
        if grid.is_pipe_parallel and (grid.is_first_stage or grid.is_last_stage):
            new_mbs = []
            for feats, (tgt, mask, gs) in my_mbs:
                t_in = tgt if grid.is_first_stage else torch.zeros_like(tgt)
                t_synced = broadcast_target(grid, t_in)
                new_mbs.append((feats, (t_synced, mask, gs)))
            my_mbs = new_mbs
        local_mbs = my_mbs if (grid.is_first_stage or grid.is_last_stage) else None
        loss = engine.train_batch(local_mbs, num_micro_batches=gas_per_rank)
        assert loss == pytest.approx(ref_losses[step_idx], rel=1e-4, abs=1e-4)
        assert engine._last_grad_norm == pytest.approx(ref_norms[step_idx], rel=1e-4, abs=1e-4)

    all_eval = _make_dynamic_micro_batches(dp_size * gas_per_rank, d=8, seed=0)
    my_eval = all_eval[grid.dp_rank * gas_per_rank : (grid.dp_rank + 1) * gas_per_rank]
    eval_mbs = my_eval if (grid.is_first_stage or grid.is_last_stage) else None
    eval_loss = engine.eval_batch(eval_mbs, num_micro_batches=gas_per_rank)
    assert eval_loss == pytest.approx(ref_eval, rel=1e-4, abs=1e-4)

    all_layers = _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=freeze_blocks)
    start = stage.parts[grid.stage_id]
    offset = sum(len(list(l.parameters())) for l in all_layers[:start] if isinstance(l, nn.Module))
    for lp, rp in zip(stage.parameters(), ref_params_cpu[offset:]):
        torch.testing.assert_close(lp.detach().cpu(), rp, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize(
    'world_size,num_stages,gas_per_rank,ckpt_mode,freeze_middle',
    [
        (2, 1, 2, False, False),  # 2-GPU DP
        (2, 2, 1, False, False),  # 2-GPU PP, gas < S
        (3, 3, 2, True, True),    # 3-GPU PP, gas < S, middle stage frozen + checkpointing
        (4, 2, 2, True, False),   # 4-GPU hybrid DP=2 x PP=2 with checkpointing
        (4, 4, 2, False, False),  # 4-GPU PP with 2 middle stages, gas < S
    ],
)
def test_nccl_dp_pp_equivalence(world_size, num_stages, gas_per_rank, ckpt_mode, freeze_middle):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f'needs {world_size} GPUs')
    dp_size = world_size // num_stages
    steps_mbs = [_make_dynamic_micro_batches(dp_size * gas_per_rank, d=8, seed=step) for step in range(2)]
    freeze_blocks = (1, 2) if freeze_middle else ()
    ref_losses, ref_norms, ref_eval, ref_params = _run_reference_steps(
        lambda: _build_layers(d=8, num_blocks=4, seed=123, freeze_blocks=freeze_blocks),
        steps_mbs,
        ckpt_mode=ckpt_mode,
    )
    _spawn_nccl(
        world_size, _nccl_dp_pp_worker, num_stages, gas_per_rank, ckpt_mode, freeze_middle,
        ref_losses, ref_norms, ref_eval, ref_params,
    )


def _nccl_mixed_device_dp_worker(rank, world_size, device):
    """Verify broadcast_trainable_params, all_reduce_grads, and clip_grad_norm_ when params/grads span CPU + CUDA."""
    grid = ProcessGrid(num_stages=1)
    p_gpu = nn.Parameter(torch.full((4, 4), float(rank + 1), device=device))
    p_cpu = nn.Parameter(torch.full((4, 4), float((rank + 1) * 10), device='cpu'))
    mod = nn.Module()
    mod.p_gpu = p_gpu
    mod.p_cpu = p_cpu

    broadcast_trainable_params(mod, grid, device)
    assert p_gpu.device == device and p_cpu.device.type == 'cpu'
    torch.testing.assert_close(p_gpu, torch.ones((4, 4), device=device))
    torch.testing.assert_close(p_cpu, torch.full((4, 4), 10.0))

    p_gpu.grad = torch.full((4, 4), float(rank + 1), device=device)      # avg across 2 ranks -> 1.5
    p_cpu.grad = torch.full((4, 4), float((rank + 1) * 2), device='cpu') # avg across 2 ranks -> 3.0
    all_reduce_grads([p_gpu, p_cpu], grid, device=device)
    assert p_gpu.grad.device == device and p_cpu.grad.device.type == 'cpu'
    torch.testing.assert_close(p_gpu.grad, torch.full((4, 4), 1.5, device=device))
    torch.testing.assert_close(p_cpu.grad, torch.full((4, 4), 3.0))

    expected_norm = (16 * 1.5**2 + 16 * 3.0**2) ** 0.5
    norm = clip_grad_norm_([p_gpu, p_cpu], max_norm=1.0, grid=grid, device=device)
    assert norm == pytest.approx(expected_norm, rel=1e-5, abs=1e-5)
    post_norm = (p_gpu.grad.float().pow(2).sum().item() + p_cpu.grad.float().pow(2).sum().item()) ** 0.5
    assert post_norm == pytest.approx(1.0, rel=1e-4, abs=1e-4)


@pytest.mark.gpu
def test_nccl_mixed_cpu_cuda_grads():
    if torch.cuda.device_count() < 2:
        pytest.skip('needs 2 GPUs')
    _spawn_nccl(2, _nccl_mixed_device_dp_worker)


def _nccl_generic_optim_pp_worker(rank, world_size, device, ckpt_root):
    from optimizers.generic_optim import GenericOptim

    grid = ProcessGrid(num_stages=2)
    gas = 2
    steps_mbs = [_make_dynamic_micro_batches(gas, d=8, seed=step) for step in range(3)]

    def make_engine(seed):
        layers = _build_layers(d=8, num_blocks=4, seed=seed)
        stage = StageModule(layers, grid, partition_method='uniform').to(device)
        trainable = [p for p in stage.parameters() if p.requires_grad]
        opt = GenericOptim(trainable, lr=1e-2, betas=(0.9, 0.99), weight_decay=0.0, pp_group=grid.pp_group)
        return stage, opt, TrainEngine(
            stage_module=stage, grid=grid, loss_fn=scale_gradient(_loss_fn),
            gradient_accumulation_steps=gas, gradient_clipping=1.0,
            device=device, optimizer=opt,
        )

    _, opt1, eng1 = make_engine(seed=123)
    for mbs in steps_mbs[:2]:
        loss = eng1.train_batch(mbs, num_micro_batches=gas)
        assert torch.isfinite(torch.tensor(loss))
        assert opt1._grad_norm >= 0.0
    eng1.save_checkpoint(ckpt_root, step=2, client_state={'step': 2})

    _, opt2, eng2 = make_engine(seed=999)
    load_path, state = eng2.load_checkpoint(ckpt_root)
    assert load_path is not None and state['step'] == 2
    loss3 = eng2.train_batch(steps_mbs[2], num_micro_batches=gas)
    assert torch.isfinite(torch.tensor(loss3))


@pytest.mark.gpu
def test_nccl_generic_optim_pp_and_resume(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip('needs 2 GPUs')
    _spawn_nccl(2, _nccl_generic_optim_pp_worker, str(tmp_path))
