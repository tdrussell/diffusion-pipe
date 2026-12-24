"""Pure-PyTorch distributed runtime: process-group setup, 2D DP×PP topology, gradient reduction, and norm clipping."""

import atexit
import os
from collections import defaultdict

import torch
import torch.distributed as dist


def get_local_rank() -> int:
    return int(os.environ.get('LOCAL_RANK', '0'))


def init_distributed(backend: str | None = None):
    """Initialize torch.distributed when WORLD_SIZE > 1 (e.g. launched via torchrun).

    Single-process runs (WORLD_SIZE == 1 or unset) do not initialize a process group, avoiding NCCL startup overhead
    and port collisions. Returns (world_size, rank, local_rank).
    """
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = get_local_rank()

    if world_size > 1 and not dist.is_initialized():
        if backend is None:
            backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        kwargs = {}
        if backend == 'nccl':
            kwargs['device_id'] = torch.device('cuda', local_rank)
        dist.init_process_group(backend=backend, **kwargs)
        atexit.register(destroy_distributed)

    return world_size, rank, local_rank


def destroy_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


class ProcessGrid:
    """2D (pipeline, data) process topology over torch.distributed.

    Matches the standard (pipe, data) layout where data-parallel ranks are adjacent (inner axis) and pipeline stages
    are strided by dp_size (outer axis). Global rank 0 is always (dp_rank=0, stage_id=0).
    """

    def __init__(self, num_stages: int, world_size: int | None = None, rank: int | None = None):
        if world_size is None:
            world_size = dist.get_world_size() if dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_initialized() else 0

        if num_stages < 1:
            raise ValueError(f'pipeline_stages must be >= 1, got {num_stages}')
        if world_size % num_stages != 0:
            raise ValueError(
                f'world_size ({world_size}) must be divisible by pipeline_stages ({num_stages})'
            )

        self.world_size = world_size
        self.rank = rank
        self.num_stages = num_stages
        self.dp_size = world_size // num_stages
        self.dp_rank = rank % self.dp_size
        self.stage_id = rank // self.dp_size

        self.dp_ranks = [self.stage_id * self.dp_size + d for d in range(self.dp_size)]
        self.pp_ranks = [s * self.dp_size + self.dp_rank for s in range(self.num_stages)]

        self.dp_group = None
        self.pp_group = None
        if dist.is_initialized() and world_size > 1:
            # Create all groups in deterministic order across all ranks (dist.new_group is collective on world).
            if self.dp_size > 1:
                for s in range(self.num_stages):
                    ranks = [s * self.dp_size + d for d in range(self.dp_size)]
                    group = dist.new_group(ranks=ranks)
                    if s == self.stage_id:
                        self.dp_group = group
            if self.num_stages > 1:
                for d in range(self.dp_size):
                    ranks = [s * self.dp_size + d for s in range(self.num_stages)]
                    group = dist.new_group(ranks=ranks)
                    if d == self.dp_rank:
                        self.pp_group = group

    @property
    def is_first_stage(self) -> bool:
        return self.stage_id == 0

    @property
    def is_last_stage(self) -> bool:
        return self.stage_id == self.num_stages - 1

    @property
    def is_pipe_parallel(self) -> bool:
        return self.num_stages > 1

    @property
    def prev_rank(self) -> int | None:
        return self.stage_to_global(self.stage_id - 1) if self.stage_id > 0 else None

    @property
    def next_rank(self) -> int | None:
        return self.stage_to_global(self.stage_id + 1) if self.stage_id < self.num_stages - 1 else None

    def stage_to_global(self, stage_id: int) -> int:
        return stage_id * self.dp_size + self.dp_rank

    def get_data_parallel_rank(self) -> int:
        return self.dp_rank

    def get_data_parallel_world_size(self) -> int:
        return self.dp_size

    def get_pipe_parallel_rank(self) -> int:
        return self.stage_id


def broadcast_trainable_params(module: torch.nn.Module, grid: ProcessGrid, device: torch.device):
    """Broadcast trainable parameters from dp_rank=0 across this stage's DP group.

    Frozen parameters are skipped (loaded identically from disk on every rank). Parameters temporarily residing on CPU
    (e.g. under block swapping) are moved to `device` for the collective and restored afterward.
    """
    if grid.dp_size <= 1 or grid.dp_group is None:
        return
    src = grid.dp_ranks[0]
    with torch.no_grad():
        for p in module.parameters():
            if not p.requires_grad:
                continue
            orig_device = p.device
            if orig_device != device:
                tmp = p.data.to(device)
                dist.broadcast(tmp, src=src, group=grid.dp_group)
                p.data.copy_(tmp.to(orig_device))
            else:
                dist.broadcast(p.data, src=src, group=grid.dp_group)


def all_reduce_grads(
    parameters,
    grid: ProcessGrid,
    device: torch.device | None = None,
    bucket_bytes: int = 25 * 1024 * 1024,
):
    """Average trainable gradients across this stage's DP group using coalesced buckets per (device, dtype).

    Uses SUM + div_(dp_size) so the same code works on both NCCL and Gloo (Gloo does not support ReduceOp.AVG).
    When `device` is given and a gradient lives on another device (e.g. CPU under block swapping), the coalesced
    bucket is staged onto `device` for the collective and copied back.
    """
    if grid.dp_size <= 1 or grid.dp_group is None:
        return

    grads_by_key = defaultdict(list)
    for p in parameters:
        if p.requires_grad and p.grad is not None:
            grads_by_key[(p.grad.device, p.grad.dtype)].append(p.grad)

    inv_dp = 1.0 / grid.dp_size
    for (grad_device, _dtype), grads in grads_by_key.items():
        elem_size = grads[0].element_size()
        comm_device = device if device is not None else grad_device
        bucket = []
        bucket_nbytes = 0

        def flush():
            if not bucket:
                return
            flat = torch._utils._flatten_dense_tensors(bucket)
            if comm_device != grad_device:
                tmp = flat.to(comm_device)
                dist.all_reduce(tmp, op=dist.ReduceOp.SUM, group=grid.dp_group)
                tmp.mul_(inv_dp)
                flat = tmp.to(grad_device)
            else:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=grid.dp_group)
                flat.mul_(inv_dp)
            for orig, reduced in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
                orig.copy_(reduced)

        for g in grads:
            nbytes = g.numel() * elem_size
            if bucket and bucket_nbytes + nbytes > bucket_bytes:
                flush()
                bucket = []
                bucket_nbytes = 0
            bucket.append(g)
            bucket_nbytes += nbytes
        flush()


def _foreach_norm(tensors):
    """The L2 norm of each tensor, in one float32 tensor. They must be on the same device."""
    return torch.stack(torch._foreach_norm([t.detach() for t in tensors], 2, dtype=torch.float32))


def get_grad_norms(grads) -> list[float]:
    """The L2 norm of each gradient. Not finite if the gradient contains Inf or NaN."""
    by_device = defaultdict(list)
    for i, g in enumerate(grads):
        by_device[g.device].append((i, g))
    norms = [0.0] * len(grads)
    for dev_grads in by_device.values():
        for (i, _), norm in zip(dev_grads, _foreach_norm([g for _, g in dev_grads]).tolist()):
            norms[i] = norm
    return norms


def clip_grad_norm_(
    parameters, max_norm: float, grid: ProcessGrid, device: torch.device, ignore_invalid: bool = False,
) -> float:
    """Compute global L2 gradient norm across all pipeline stages and clip gradients in place (if max_norm > 0).

    Safe when a pipeline stage owns zero trainable parameters (contributes 0 to the PP all-reduce) or when
    gradients span multiple devices (e.g. CPU + CUDA under block swapping).
    With `ignore_invalid`, gradients containing Inf or NaN don't count toward the norm and are left as they are, for an
    optimizer that skips them. Otherwise a single one makes the norm invalid, and clipping then ruins every gradient.
    Returns the pre-clip global L2 norm as a Python float.
    """
    grads = [p.grad for p in parameters if p.requires_grad and p.grad is not None]
    by_device = defaultdict(list)
    for g in grads:
        by_device[g.device].append(g)

    sq_norm = torch.zeros((), dtype=torch.float32, device=device)
    for dev, dev_grads in by_device.items():
        norms = _foreach_norm(dev_grads)
        if ignore_invalid:
            valid = torch.isfinite(norms)
            by_device[dev] = [g for g, v in zip(dev_grads, valid.tolist()) if v]
            norms = norms.where(valid, 0.0)
        sq_norm.add_(norms.square().sum().to(device))

    if grid.is_pipe_parallel and grid.pp_group is not None:
        dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM, group=grid.pp_group)

    total_norm = sq_norm.sqrt()
    if max_norm > 0 and grads:
        clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
        for dev, dev_grads in by_device.items():
            if dev_grads:
                torch._foreach_mul_(dev_grads, clip_coef.to(dev))

    return total_norm.item()
