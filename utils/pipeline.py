"""Activation checkpointing, layer partitioning, StageModule, dynamic-shape 1F1B pipeline engine, and checkpointing."""

from collections import deque
from functools import partial, wraps
import os
from pathlib import Path

import torch
from torch import nn
import torch.distributed as dist
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from utils.common import barrier, is_main_process
from utils.distributed import ProcessGrid, all_reduce_grads, broadcast_trainable_params, clip_grad_norm_
from utils.unsloth_utils import unsloth_checkpoint


_SELECTIVE_SAVE_ATTN_OPS = {
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.higher_order.flex_attention,
}

# Fixed dtype table for inter-stage tensor metadata headers (no pickle / CPU serialization on the hot path).
_DTYPE_LIST = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float64,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)
_DTYPE_TO_ID = {dt: i for i, dt in enumerate(_DTYPE_LIST)}
_HEADER_SIZE = 128  # 128 int64s = 1 KB fixed header; overflows seamlessly to a second exchange if >127 ints needed.
_TAG_ACT_HDR = 10
_TAG_ACT_OVF = 11
_TAG_ACT_DATA = 12
_TAG_GRAD_HDR = 20
_TAG_GRAD_OVF = 21
_TAG_GRAD_DATA = 22
_TAG_TARGET = 30


def _selective_checkpoint_policy(ctx, op, *args, **kwargs):
    """Save expensive matmuls and attention; recompute elementwise ops, norms, and small projections (e.g. LoRA)."""
    if op in _SELECTIVE_SAVE_ATTN_OPS:
        return CheckpointPolicy.MUST_SAVE
    if op == torch.ops.aten.mm.default:
        if len(args) >= 2 and args[0].shape[1] >= 128 and args[1].shape[1] >= 128:
            return CheckpointPolicy.MUST_SAVE
    elif op == torch.ops.aten.addmm.default:
        if len(args) >= 3 and args[1].shape[1] >= 128 and args[2].shape[1] >= 128:
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _selective_checkpoint_context_fn():
    return create_selective_checkpoint_contexts(_selective_checkpoint_policy)


class SelectiveCheckpointLayer(nn.Module):
    """Wrap a pipeline layer so selective activation checkpointing runs inside torch.compile."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def _call_layer(self, *inputs):
        return self.layer(inputs[0] if len(inputs) == 1 else inputs)

    def forward(self, inputs):
        if not torch.is_grad_enabled():
            return self.layer(inputs)
        if not isinstance(inputs, tuple):
            inputs = (inputs,)
        return torch.utils.checkpoint.checkpoint(
            self._call_layer,
            *inputs,
            use_reentrant=False,
            context_fn=_selective_checkpoint_context_fn,
        )


class _FunctionLayer(nn.Module):
    """Wraps a plain callable from model.to_layers() as an nn.Module."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self._fn_name = getattr(fn, '__name__', type(fn).__name__)

    def forward(self, inputs):
        return self.fn(inputs)


def get_activation_checkpoint_func(config):
    """The activation checkpoint function for config['activation_checkpointing'] (true, 'selective', or 'unsloth').
    The config must have its defaults filled in (utils.config)."""
    activation_checkpointing = config['activation_checkpointing']
    if activation_checkpointing is True:
        return partial(torch.utils.checkpoint.checkpoint, use_reentrant=config['reentrant_activation_checkpointing'])
    elif activation_checkpointing == 'selective':
        return partial(
            torch.utils.checkpoint.checkpoint,
            use_reentrant=False,
            context_fn=_selective_checkpoint_context_fn,
        )
    elif activation_checkpointing == 'unsloth':
        return unsloth_checkpoint
    else:
        raise NotImplementedError(f'activation_checkpointing={activation_checkpointing} is not implemented')


def split_pipeline_batch(batch, pieces):
    """Split a prepared `(features, label)` batch (each a tuple of tensors, from `prepare_inputs`) into `pieces`
    micro-batches along dim 0. Pipeline stages exchange tuples of tensors only, so None (e.g. no mask, or optional
    conditioning) becomes an empty tensor."""
    features, label = batch
    split_size = features[0].size(0) // pieces
    split_features = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])] * pieces for tensor in features))
    split_label = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])] * pieces for tensor in label))
    return list(zip(split_features, split_label))


def scale_gradient(loss_fn):
    """Wrap a model's loss function for the labels of utils.dataloader.TrainerDataLoader, which end with the gradient
    scale of the batch (dataset_v2.config.BatchConfig.grad_scale). Scales only the gradient, not the loss value, so
    logged losses stay comparable."""
    @wraps(loss_fn)
    def scaled_loss_fn(output, label):
        *label, scale = label
        loss = loss_fn(output, tuple(label))
        scale = scale.to(loss.device, loss.dtype).squeeze()
        return loss * scale + (loss * (1 - scale)).detach()
    return scaled_loss_fn


def broadcast_target(grid, target):
    """With pipeline parallelism, send the first stage's target to the last stage.

    The target depends on the noise and timesteps, which `prepare_inputs` samples independently on the first and last
    stage, so the loss must use the first stage's. Only the first and last stage call this, during micro-batch
    preloading before the 1F1B schedule begins.
    """
    if not grid.is_pipe_parallel:
        return target

    assert grid.is_first_stage or grid.is_last_stage
    src_rank = grid.stage_to_global(0)
    dest_rank = grid.stage_to_global(grid.num_stages - 1)
    use_cuda = dist.is_initialized() and dist.get_backend() == 'nccl'
    device = torch.device('cuda', torch.cuda.current_device()) if use_cuda else torch.device('cpu')
    target = target.to(device).contiguous()

    if grid.is_first_stage:
        dist.send(target, dst=dest_rank, tag=_TAG_TARGET)
    else:
        dist.recv(target, src=src_rank, tag=_TAG_TARGET)
    return target


def _layer_name(layer) -> str:
    if isinstance(layer, _FunctionLayer):
        return layer._fn_name
    if isinstance(layer, SelectiveCheckpointLayer):
        return type(layer.layer).__name__
    if isinstance(layer, nn.Module):
        return type(layer).__name__
    return getattr(layer, '__name__', str(layer))


def _partition_balanced(weights: list[int], num_parts: int) -> list[int]:
    """Partition `len(weights)` items into `num_parts` non-empty contiguous ranges minimizing max range sum."""
    n = len(weights)
    assert num_parts >= 1
    assert n >= num_parts, f'Cannot partition {n} layers across {num_parts} pipeline stages'
    if num_parts == 1:
        return [0, n]

    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)

    # Exact DP: dp[k][i] = min possible max-part weight splitting layers[:i] into k non-empty parts.
    # n is at most ~100 layers and num_parts <= ~16, so O(k * n^2) takes < 0.1 ms.
    inf = 1 << 62
    dp = [[inf] * (n + 1) for _ in range(num_parts + 1)]
    split = [[0] * (n + 1) for _ in range(num_parts + 1)]
    dp[0][0] = 0
    for k in range(1, num_parts + 1):
        for i in range(k, n - (num_parts - k) + 1):
            best_val = inf
            best_j = k - 1
            for j in range(k - 1, i):
                part_sum = prefix[i] - prefix[j]
                val = dp[k - 1][j] if dp[k - 1][j] >= part_sum else part_sum
                if val < best_val:
                    best_val = val
                    best_j = j
            dp[k][i] = best_val
            split[k][i] = best_j

    bounds = [n]
    cur = n
    for k in range(num_parts, 0, -1):
        cur = split[k][cur]
        bounds.append(cur)
    bounds.reverse()
    return bounds


def partition_layers(layers: list, num_stages: int, method: str = 'parameters', manual_split=None) -> list[int]:
    """Return boundary indices [0, b_1, ..., len(layers)] dividing `layers` into `num_stages` stages."""
    total = len(layers)
    if num_stages == 1:
        return [0, total]
    if total < num_stages:
        raise ValueError(f'Model has {total} layers, fewer than pipeline_stages={num_stages}')

    method_lower = method.lower()
    if method_lower == 'manual':
        if manual_split is None:
            raise ValueError("partition_method='manual' requires partition_split to be set")
        if len(manual_split) != num_stages - 1:
            raise AssertionError(
                f'partition_split must be length {num_stages - 1} (pipeline_stages-1), was actually {len(manual_split)}'
            )
        bounds = [0] + [int(x) for x in manual_split] + [total]
        for a, b in zip(bounds, bounds[1:]):
            if not (0 <= a < b <= total):
                raise ValueError(f'Invalid partition_split {manual_split} for {total} layers')
        return bounds
    elif method_lower == 'uniform':
        return _partition_balanced([1] * total, num_stages)
    elif method_lower == 'parameters':
        # Count ALL parameters (including frozen base weights), so LoRA runs still balance VRAM across stages.
        weights = [
            sum(p.numel() for p in layer.parameters()) if isinstance(layer, nn.Module) else 0
            for layer in layers
        ]
        # Give zero-param layers weight 1 if all layers are zero-param (e.g. toy tests).
        if sum(weights) == 0:
            weights = [1] * total
        return _partition_balanced(weights, num_stages)
    else:
        raise ValueError(f'Unknown partition_method: {method!r} (expected parameters, uniform, or manual)')


def _range_call(layer):
    def call(*inputs):
        return layer(inputs[0] if len(inputs) == 1 else inputs)
    return call


class StageModule(nn.Module):
    """Sequential module holding the layers assigned to one pipeline stage."""

    def __init__(
        self,
        layers: list,
        grid: ProcessGrid,
        partition_method: str = 'parameters',
        manual_partition_split=None,
        activation_checkpointing=False,
        checkpointable_layers=(),
        checkpoint_func=None,
    ):
        super().__init__()
        normalized = [layer if isinstance(layer, nn.Module) else _FunctionLayer(layer) for layer in layers]
        self.parts = partition_layers(normalized, grid.num_stages, partition_method, manual_partition_split)

        if grid.is_pipe_parallel and is_main_process():
            for stage in range(grid.num_stages):
                start, stop = self.parts[stage], self.parts[stage + 1]
                stage_params = sum(p.numel() for l in normalized[start:stop] for p in l.parameters())
                print(f'stage={stage} layers={stop - start} params={stage_params:,}')
                for idx, layer in enumerate(normalized[start:stop]):
                    print(f'    {idx + start:2d}: {_layer_name(layer)}')

        start = self.parts[grid.stage_id]
        stop = self.parts[grid.stage_id + 1]
        stage_layers = normalized[start:stop]

        checkpointable = set(checkpointable_layers or ())
        self.activation_checkpointing = activation_checkpointing
        self._checkpoint_func = None
        self._is_checkpointable = [False] * len(stage_layers)

        if activation_checkpointing == 'selective':
            # Wrap layers before compile() so selective checkpointing runs inside each compiled layer.
            stage_layers = [
                SelectiveCheckpointLayer(layer) if _layer_name(layer) in checkpointable else layer
                for layer in stage_layers
            ]
        elif activation_checkpointing:
            assert checkpoint_func is not None
            self._checkpoint_func = checkpoint_func
            self._is_checkpointable = [_layer_name(layer) in checkpointable for layer in stage_layers]

        self.layers = nn.ModuleList(stage_layers)

    def compile(self, *args, **kwargs):
        """Compile each layer individually, matching the previous per-layer compilation behavior."""
        for layer in self.layers:
            layer.compile(*args, **kwargs)

    def forward(self, inputs):
        x = inputs
        use_ckpt = self._checkpoint_func is not None and torch.is_grad_enabled()
        for layer, is_ckpt in zip(self.layers, self._is_checkpointable):
            if use_ckpt and is_ckpt:
                if not isinstance(x, tuple):
                    x = (x,)
                x = self._checkpoint_func(_range_call(layer), *x)
            else:
                if isinstance(x, tuple) and len(x) == 1:
                    x = x[0]
                x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Dynamic-shape inter-stage P2P wire helpers
# ---------------------------------------------------------------------------

def _as_tensor_tuple(x) -> tuple[torch.Tensor, ...]:
    if isinstance(x, tuple):
        return x
    if isinstance(x, list):
        return tuple(x)
    return (x,)


def _encode_tensor_header(tensors: tuple[torch.Tensor, ...], device: torch.device):
    """Pack tensor metadata into a fixed-size 1D int64 header (plus optional overflow tensor).

    Format of the logical int64 array `body`:
        [num_tensors, dtype_id_0, req_grad_0, ndim_0, *shape_0, dtype_id_1, ...]
    Header tensor `hdr` has length `_HEADER_SIZE`:
        hdr[0] = len(body)
        if len(body) <= _HEADER_SIZE - 1: hdr[1:1+len(body)] = body, overflow = None
        else: overflow = torch.tensor(body, dtype=torch.int64, device=device)
    """
    body = [len(tensors)]
    for t in tensors:
        dtype_id = _DTYPE_TO_ID.get(t.dtype)
        if dtype_id is None:
            raise ValueError(f'Unsupported tensor dtype for pipeline transfer: {t.dtype}')
        body.append(dtype_id)
        body.append(1 if t.requires_grad else 0)
        body.append(t.ndim)
        body.extend(t.shape)

    hdr = torch.zeros(_HEADER_SIZE, dtype=torch.int64, device=device)
    hdr[0] = len(body)
    if len(body) <= _HEADER_SIZE - 1:
        hdr[1 : 1 + len(body)] = torch.tensor(body, dtype=torch.int64, device=device)
        return hdr, None
    return hdr, torch.tensor(body, dtype=torch.int64, device=device)


def _decode_tensor_header(body: list[int]) -> list[tuple[torch.dtype, bool, tuple[int, ...]]]:
    num_tensors = body[0]
    pos = 1
    specs = []
    for _ in range(num_tensors):
        dtype = _DTYPE_LIST[body[pos]]
        req_grad = bool(body[pos + 1])
        ndim = body[pos + 2]
        pos += 3
        shape = tuple(body[pos : pos + ndim])
        pos += ndim
        specs.append((dtype, req_grad, shape))
    return specs


def _encode_grad_header(req_grad_inputs: list[torch.Tensor], device: torch.device):
    """Encode which inputs with requires_grad=True actually got a non-None gradient, plus their contiguous grads."""
    present_mask = []
    present_grads = []
    for t in req_grad_inputs:
        if t.grad is not None:
            present_mask.append(1)
            present_grads.append(t.grad.detach().contiguous())
        else:
            present_mask.append(0)

    # body: [len(mask), *mask, (dtype_id, ndim, *shape) for each present grad]
    body = [len(present_mask), *present_mask]
    for g in present_grads:
        dtype_id = _DTYPE_TO_ID.get(g.dtype)
        if dtype_id is None:
            raise ValueError(f'Unsupported grad dtype for pipeline transfer: {g.dtype}')
        body.append(dtype_id)
        body.append(g.ndim)
        body.extend(g.shape)

    hdr = torch.zeros(_HEADER_SIZE, dtype=torch.int64, device=device)
    hdr[0] = len(body)
    if len(body) <= _HEADER_SIZE - 1:
        hdr[1 : 1 + len(body)] = torch.tensor(body, dtype=torch.int64, device=device)
        return hdr, None, present_grads
    return hdr, torch.tensor(body, dtype=torch.int64, device=device), present_grads


def _decode_grad_header(body: list[int]):
    mask_len = body[0]
    mask = body[1 : 1 + mask_len]
    pos = 1 + mask_len
    specs = []
    for present in mask:
        if present:
            dtype = _DTYPE_LIST[body[pos]]
            ndim = body[pos + 1]
            pos += 2
            shape = tuple(body[pos : pos + ndim])
            pos += ndim
            specs.append((dtype, shape))
    return mask, specs


def _run_p2p(ops: list[dist.P2POp]):
    if not ops:
        return
    for work in dist.batch_isend_irecv(ops):
        work.wait()


def _send_activations(tensors: tuple[torch.Tensor, ...], dst: int, device: torch.device):
    contig = tuple(t.to(device).contiguous() for t in tensors)
    hdr, ovf = _encode_tensor_header(contig, device)
    _run_p2p([dist.P2POp(dist.isend, hdr, dst, tag=_TAG_ACT_HDR)])
    if ovf is not None:
        _run_p2p([dist.P2POp(dist.isend, ovf, dst, tag=_TAG_ACT_OVF)])
    ops = [dist.P2POp(dist.isend, t, dst, tag=_TAG_ACT_DATA) for t in contig if t.numel() > 0]
    _run_p2p(ops)


def _recv_activations(src: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    hdr = torch.empty(_HEADER_SIZE, dtype=torch.int64, device=device)
    _run_p2p([dist.P2POp(dist.irecv, hdr, src, tag=_TAG_ACT_HDR)])
    hdr_list = hdr.tolist()
    body_len = hdr_list[0]
    if body_len <= _HEADER_SIZE - 1:
        body = hdr_list[1 : 1 + body_len]
    else:
        ovf = torch.empty(body_len, dtype=torch.int64, device=device)
        _run_p2p([dist.P2POp(dist.irecv, ovf, src, tag=_TAG_ACT_OVF)])
        body = ovf.tolist()

    specs = _decode_tensor_header(body)
    bufs = [torch.empty(shape, dtype=dtype, device=device) for dtype, _, shape in specs]
    ops = [dist.P2POp(dist.irecv, buf, src, tag=_TAG_ACT_DATA) for buf in bufs if buf.numel() > 0]
    _run_p2p(ops)
    for buf, (_, req_grad, _) in zip(bufs, specs):
        if req_grad:
            buf.requires_grad_(True)
    return tuple(bufs)


def _send_grads(req_grad_inputs: list[torch.Tensor], dst: int, device: torch.device):
    hdr, ovf, grads = _encode_grad_header(req_grad_inputs, device)
    _run_p2p([dist.P2POp(dist.isend, hdr, dst, tag=_TAG_GRAD_HDR)])
    if ovf is not None:
        _run_p2p([dist.P2POp(dist.isend, ovf, dst, tag=_TAG_GRAD_OVF)])
    ops = [dist.P2POp(dist.isend, g, dst, tag=_TAG_GRAD_DATA) for g in grads if g.numel() > 0]
    _run_p2p(ops)


def _recv_grads(src: int, device: torch.device):
    hdr = torch.empty(_HEADER_SIZE, dtype=torch.int64, device=device)
    _run_p2p([dist.P2POp(dist.irecv, hdr, src, tag=_TAG_GRAD_HDR)])
    hdr_list = hdr.tolist()
    body_len = hdr_list[0]
    if body_len <= _HEADER_SIZE - 1:
        body = hdr_list[1 : 1 + body_len]
    else:
        ovf = torch.empty(body_len, dtype=torch.int64, device=device)
        _run_p2p([dist.P2POp(dist.irecv, ovf, src, tag=_TAG_GRAD_OVF)])
        body = ovf.tolist()

    mask, specs = _decode_grad_header(body)
    bufs = [torch.empty(shape, dtype=dtype, device=device) for dtype, shape in specs]
    ops = [dist.P2POp(dist.irecv, buf, src, tag=_TAG_GRAD_DATA) for buf in bufs if buf.numel() > 0]
    _run_p2p(ops)
    return mask, bufs


def _exchange_send_act_recv_grad(act_tensors: tuple[torch.Tensor, ...], peer: int, device: torch.device):
    """Fused pairwise exchange with next_rank: send activations while receiving gradients."""
    contig = tuple(t.to(device).contiguous() for t in act_tensors)
    s_hdr, s_ovf = _encode_tensor_header(contig, device)
    r_hdr = torch.empty(_HEADER_SIZE, dtype=torch.int64, device=device)
    _run_p2p([
        dist.P2POp(dist.isend, s_hdr, peer, tag=_TAG_ACT_HDR),
        dist.P2POp(dist.irecv, r_hdr, peer, tag=_TAG_GRAD_HDR),
    ])

    r_hdr_list = r_hdr.tolist()
    r_len = r_hdr_list[0]
    ovf_ops = []
    if s_ovf is not None:
        ovf_ops.append(dist.P2POp(dist.isend, s_ovf, peer, tag=_TAG_ACT_OVF))
    r_ovf = None
    if r_len > _HEADER_SIZE - 1:
        r_ovf = torch.empty(r_len, dtype=torch.int64, device=device)
        ovf_ops.append(dist.P2POp(dist.irecv, r_ovf, peer, tag=_TAG_GRAD_OVF))
    _run_p2p(ovf_ops)

    r_body = r_ovf.tolist() if r_ovf is not None else r_hdr_list[1 : 1 + r_len]
    mask, specs = _decode_grad_header(r_body)
    grad_bufs = [torch.empty(shape, dtype=dtype, device=device) for dtype, shape in specs]

    data_ops = [dist.P2POp(dist.isend, t, peer, tag=_TAG_ACT_DATA) for t in contig if t.numel() > 0]
    data_ops.extend(dist.P2POp(dist.irecv, g, peer, tag=_TAG_GRAD_DATA) for g in grad_bufs if g.numel() > 0)
    _run_p2p(data_ops)
    return mask, grad_bufs


def _exchange_send_grad_recv_act(req_grad_inputs: list[torch.Tensor], peer: int, device: torch.device):
    """Fused pairwise exchange with prev_rank: send gradients while receiving activations."""
    s_hdr, s_ovf, grads = _encode_grad_header(req_grad_inputs, device)
    r_hdr = torch.empty(_HEADER_SIZE, dtype=torch.int64, device=device)
    _run_p2p([
        dist.P2POp(dist.isend, s_hdr, peer, tag=_TAG_GRAD_HDR),
        dist.P2POp(dist.irecv, r_hdr, peer, tag=_TAG_ACT_HDR),
    ])

    r_hdr_list = r_hdr.tolist()
    r_len = r_hdr_list[0]
    ovf_ops = []
    if s_ovf is not None:
        ovf_ops.append(dist.P2POp(dist.isend, s_ovf, peer, tag=_TAG_GRAD_OVF))
    r_ovf = None
    if r_len > _HEADER_SIZE - 1:
        r_ovf = torch.empty(r_len, dtype=torch.int64, device=device)
        ovf_ops.append(dist.P2POp(dist.irecv, r_ovf, peer, tag=_TAG_ACT_OVF))
    _run_p2p(ovf_ops)

    r_body = r_ovf.tolist() if r_ovf is not None else r_hdr_list[1 : 1 + r_len]
    specs = _decode_tensor_header(r_body)
    act_bufs = [torch.empty(shape, dtype=dtype, device=device) for dtype, _, shape in specs]

    data_ops = [dist.P2POp(dist.isend, g, peer, tag=_TAG_GRAD_DATA) for g in grads if g.numel() > 0]
    data_ops.extend(dist.P2POp(dist.irecv, a, peer, tag=_TAG_ACT_DATA) for a in act_bufs if a.numel() > 0)
    _run_p2p(data_ops)

    for buf, (_, req_grad, _) in zip(act_bufs, specs):
        if req_grad:
            buf.requires_grad_(True)
    return tuple(act_bufs)


def _load_micro_batch(micro_batch, device: torch.device, require_input_grad: bool):
    features, label = micro_batch
    x = tuple(
        t.detach().clone().to(device).requires_grad_(require_input_grad and t.is_floating_point())
        for t in features
    )
    label = tuple(t.detach().to(device) for t in label)
    return x, label


def _backward_with_received_grads(output_tuple: tuple[torch.Tensor, ...], mask: list[int], grad_bufs: list[torch.Tensor]):
    req_outputs = [t for t in output_tuple if t.requires_grad]
    assert len(req_outputs) == len(mask), (
        f'Gradient mask length {len(mask)} does not match requires_grad outputs {len(req_outputs)}'
    )
    present_outputs = [t for t, present in zip(req_outputs, mask) if present]
    assert len(present_outputs) == len(grad_bufs)
    if present_outputs:
        torch.autograd.backward(present_outputs, grad_bufs)


# ---------------------------------------------------------------------------
# TrainEngine
# ---------------------------------------------------------------------------

class TrainEngine:
    """Pure-PyTorch training and evaluation engine supporting DP and dynamic-shape 1F1B PP."""

    CHECKPOINT_FORMAT_VERSION = 1

    def __init__(
        self,
        stage_module: StageModule,
        grid: ProcessGrid,
        loss_fn,
        gradient_accumulation_steps: int,
        gradient_clipping: float,
        device: torch.device,
        optimizer=None,
        lr_scheduler=None,
        activation_checkpointing=False,
    ):
        self.stage_module = stage_module
        self.grid = grid
        self.loss_fn = loss_fn
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clipping = float(gradient_clipping)
        self.device = device
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.activation_checkpointing = activation_checkpointing
        self.last_grad_norm = None  # global gradient norm of the last step, before clipping

    @property
    def is_pipe_parallel(self) -> bool:
        return self.grid.is_pipe_parallel

    def is_first_stage(self) -> bool:
        return self.grid.is_first_stage

    def is_last_stage(self) -> bool:
        return self.grid.is_last_stage

    def sync_initial_params(self):
        broadcast_trainable_params(self.stage_module, self.grid, self.device)

    def _needs_input_grad(self) -> bool:
        # Activation checkpointing needs floating-point inputs to the first layer to require grad so backward hooks run.
        return bool(self.activation_checkpointing) and self.grid.is_first_stage

    def _reduce_and_broadcast_loss(self, total_loss: torch.Tensor, num_micro_batches: int) -> float:
        if self.grid.is_last_stage:
            mean_loss = (total_loss / num_micro_batches).to(self.device, dtype=torch.float32)
            if self.grid.dp_size > 1 and self.grid.dp_group is not None:
                dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM, group=self.grid.dp_group)
                mean_loss.div_(self.grid.dp_size)
        else:
            mean_loss = torch.zeros((), dtype=torch.float32, device=self.device)

        if self.grid.is_pipe_parallel and self.grid.pp_group is not None:
            src = self.grid.stage_to_global(self.grid.num_stages - 1)
            dist.broadcast(mean_loss, src=src, group=self.grid.pp_group)

        return mean_loss.item()

    def _train_single_stage(self, micro_batches: list) -> float:
        gas = len(micro_batches)
        req_grad = self._needs_input_grad()
        total_loss = torch.zeros((), dtype=torch.float32, device=self.device)

        for mb in micro_batches:
            x, label = _load_micro_batch(mb, self.device, require_input_grad=req_grad)
            output = self.stage_module(x)
            loss = self.loss_fn(output, label)
            total_loss += loss.detach().float()
            (loss / gas).backward()

        return self._reduce_and_broadcast_loss(total_loss, gas)

    def _train_pipeline_1f1b(self, micro_batches: list | None, num_micro_batches: int) -> float:
        """Deadlock-free dynamic-shape 1F1B schedule for any num_stages >= 2 and num_micro_batches >= 1."""
        S = self.grid.num_stages
        s = self.grid.stage_id
        M = num_micro_batches
        req_grad = self._needs_input_grad()

        warmup_self = min(M, S - s)
        warmup_next = min(M, S - (s + 1)) if not self.grid.is_last_stage else 0

        # Saved per in-flight micro-batch: (received_req_grad_inputs, output_tuple_or_loss)
        in_flight: deque = deque()
        total_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        pending_fwd_send: tuple[torch.Tensor, ...] | None = None

        def run_forward(mb_idx: int, x_in):
            if self.grid.is_first_stage:
                x, _ = _load_micro_batch(micro_batches[mb_idx], self.device, require_input_grad=req_grad)
                recv_req = []
            else:
                x = x_in
                recv_req = [t for t in x if t.requires_grad]

            out = self.stage_module(x)
            if self.grid.is_last_stage:
                _, label = _load_micro_batch(micro_batches[mb_idx], self.device, require_input_grad=False)
                loss = self.loss_fn(out, label)
                total_loss.add_(loss.detach().float())
                in_flight.append((recv_req, loss / M))
                return None
            else:
                out_tuple = _as_tensor_tuple(out)
                in_flight.append((recv_req, out_tuple))
                return out_tuple

        # --- Warmup phase ---
        for i in range(warmup_self):
            x_in = None if self.grid.is_first_stage else _recv_activations(self.grid.prev_rank, self.device)
            out_tuple = run_forward(i, x_in)
            if not self.grid.is_last_stage:
                if i < warmup_next:
                    _send_activations(out_tuple, self.grid.next_rank, self.device)
                else:
                    # Next stage consumes this activation in its fused 1B1F step.
                    pending_fwd_send = out_tuple

        # --- 1B1F steady state + cooldown ---
        fwd_idx = warmup_self
        bwd_idx = 0
        while bwd_idx < M:
            # 1. Receive grad from next stage (fused with deferred activation send if present).
            if self.grid.is_last_stage:
                mask, grad_bufs = None, None
            elif pending_fwd_send is not None:
                mask, grad_bufs = _exchange_send_act_recv_grad(pending_fwd_send, self.grid.next_rank, self.device)
                pending_fwd_send = None
            else:
                mask, grad_bufs = _recv_grads(self.grid.next_rank, self.device)

            # 2. Backward for oldest in-flight micro-batch.
            recv_req, saved = in_flight.popleft()
            if self.grid.is_last_stage:
                saved.backward()
            else:
                _backward_with_received_grads(saved, mask, grad_bufs)
            bwd_idx += 1

            # 3. Either fuse send_grad(prev) + recv_act(prev) and run next forward, or enter cooldown.
            if fwd_idx < M:
                if self.grid.is_first_stage:
                    x_in = None
                else:
                    x_in = _exchange_send_grad_recv_act(recv_req, self.grid.prev_rank, self.device)
                out_tuple = run_forward(fwd_idx, x_in)
                if not self.grid.is_last_stage:
                    pending_fwd_send = out_tuple
                fwd_idx += 1
            else:
                if not self.grid.is_first_stage:
                    _send_grads(recv_req, self.grid.prev_rank, self.device)

        assert pending_fwd_send is None and len(in_flight) == 0
        return self._reduce_and_broadcast_loss(total_loss, M)

    def train_batch(self, micro_batches: list | None, num_micro_batches: int | None = None) -> float:
        """Run one optimizer step over `num_micro_batches` micro-batches.

        `micro_batches` is a list of length `num_micro_batches` on stage 0 and the last stage (and may be None on
        middle stages). Returns the mean global loss across DP ranks as a Python float on all ranks.
        """
        if num_micro_batches is None:
            num_micro_batches = self.gradient_accumulation_steps

        self.stage_module.train()
        if not self.grid.is_pipe_parallel:
            loss_val = self._train_single_stage(micro_batches)
        else:
            loss_val = self._train_pipeline_1f1b(micro_batches, num_micro_batches)

        params = list(self.stage_module.parameters())
        all_reduce_grads(params, self.grid, device=self.device)

        # Also computes the norm (for logging) when clipping is off.
        self.last_grad_norm = clip_grad_norm_(
            params, self.gradient_clipping, self.grid, self.device,
            ignore_invalid=getattr(self.optimizer, 'skip_invalid_grads', False),
        )

        self.optimizer.step()
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return loss_val

    @torch.no_grad()
    def eval_batch(self, micro_batches: list | None, num_micro_batches: int) -> float:
        """Run forward-only evaluation over `num_micro_batches` micro-batches."""
        total_loss = torch.zeros((), dtype=torch.float32, device=self.device)

        if not self.grid.is_pipe_parallel:
            for mb in micro_batches:
                x, label = _load_micro_batch(mb, self.device, require_input_grad=False)
                output = self.stage_module(x)
                loss = self.loss_fn(output, label)
                total_loss += loss.detach().float()
        else:
            for i in range(num_micro_batches):
                if self.grid.is_first_stage:
                    x, _ = _load_micro_batch(micro_batches[i], self.device, require_input_grad=False)
                else:
                    x = _recv_activations(self.grid.prev_rank, self.device)
                out = self.stage_module(x)
                if self.grid.is_last_stage:
                    _, label = _load_micro_batch(micro_batches[i], self.device, require_input_grad=False)
                    loss = self.loss_fn(out, label)
                    total_loss += loss.detach().float()
                else:
                    _send_activations(_as_tensor_tuple(out), self.grid.next_rank, self.device)

        return self._reduce_and_broadcast_loss(total_loss, num_micro_batches)

    # ------------------------------------------------------------------
    # Native PyTorch checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, save_root, step: int, client_state: dict):
        save_root = Path(save_root)
        tag = f'global_step{step}'
        ckpt_dir = save_root / tag

        if is_main_process():
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        barrier()

        if self.grid.dp_rank == 0:
            trainable_sd = {
                name: p.detach().cpu()
                for name, p in self.stage_module.named_parameters()
                if p.requires_grad
            }
            torch.save(trainable_sd, ckpt_dir / f'stage_{self.grid.stage_id}_model.pt')
            optim_payload = {
                'optimizer': self.optimizer.state_dict(),
                'lr_scheduler': self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
            }
            torch.save(optim_payload, ckpt_dir / f'stage_{self.grid.stage_id}_optim.pt')

        if is_main_process():
            state = {
                'format_version': self.CHECKPOINT_FORMAT_VERSION,
                'num_stages': self.grid.num_stages,
                **client_state,
            }
            torch.save(state, ckpt_dir / 'client_state.pt')

        barrier()
        if is_main_process():
            tmp_latest = save_root / 'latest.tmp'
            tmp_latest.write_text(tag)
            os.replace(tmp_latest, save_root / 'latest')
        barrier()

    def load_checkpoint(
        self,
        save_root,
        load_optimizer_states: bool = True,
        load_lr_scheduler_states: bool = True,
    ):
        save_root = Path(save_root)
        latest_file = save_root / 'latest'
        if not latest_file.exists():
            return None, None

        tag = latest_file.read_text().strip()
        ckpt_dir = save_root / tag
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f'Checkpoint directory referenced by latest does not exist: {ckpt_dir}')

        client_state = torch.load(ckpt_dir / 'client_state.pt', map_location='cpu', weights_only=False)
        saved_stages = client_state.get('num_stages')
        if saved_stages is not None and saved_stages != self.grid.num_stages:
            raise ValueError(
                f'Checkpoint was saved with pipeline_stages={saved_stages}, '
                f'but current run has pipeline_stages={self.grid.num_stages}'
            )

        # Load trainable parameters only (leaves frozen / quantized / block-swapped base weights untouched).
        model_path = ckpt_dir / f'stage_{self.grid.stage_id}_model.pt'
        trainable_sd = torch.load(model_path, map_location='cpu', weights_only=True)
        live_params = dict(self.stage_module.named_parameters())
        missing = [k for k in trainable_sd if k not in live_params]
        if missing:
            raise KeyError(f'Checkpoint trainable parameters missing from stage {self.grid.stage_id}: {missing[:5]}')
        with torch.no_grad():
            for name, saved_tensor in trainable_sd.items():
                p = live_params[name]
                p.data.copy_(saved_tensor.to(device=p.device, dtype=p.dtype))

        if load_optimizer_states or load_lr_scheduler_states:
            optim_path = ckpt_dir / f'stage_{self.grid.stage_id}_optim.pt'
            optim_payload = torch.load(optim_path, map_location='cpu', weights_only=False)
            if load_optimizer_states and optim_payload.get('optimizer') is not None:
                self.optimizer.load_state_dict(optim_payload['optimizer'])
            if load_lr_scheduler_states and self.lr_scheduler is not None and optim_payload.get('lr_scheduler') is not None:
                self.lr_scheduler.load_state_dict(optim_payload['lr_scheduler'])

        return str(ckpt_dir), client_state
