"""One optimizer class that can run Adam and several other methods I've wanted to try.

Originally based on https://github.com/timmytonga/sn-sm (its subset-norm and subspace-momentum are gone).
bfloat16 parameters are automatically updated with Kahan summation.
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Tuple
import math

import torch
from torch.optim import Optimizer

from optimizers.elementwise import (
    Hyperparams, adam_step_, anvil_momentum_step_, apply_direction_, momentum_step_, normalize_by_second_moment_,
)
from optimizers.matrix_transforms import (
    anvil_orthogonalize, normuon_scale, polar_express, sr_sinkhorn, zeropower_via_newtonschulz5,
)
from optimizers.state_offload import StateOffloader, to_pinned_cpu
from utils.common import is_main_process
from utils.distributed import get_grad_norms


MATRIX_METHODS = ('muon', 'adamuon', 'normuon', 'sinkhorn', 'dion2', 'dion3', 'anvil')
DION_METHODS = ('dion2', 'dion3')
# Matrices with a side smaller than this use Adam instead of the matrix methods.
MIN_MATRIX_DIM = 32
# With matrix_lr_scaling = 'rms', the matrix methods scale their directions to about this RMS, so that they work with Adam-like
# learning rates.
MATRIX_UPDATE_RMS = 0.2

# State with the parameter's shape and dtype. cpu_offload moves it to the CPU. (See elementwise.py for how the second moment
# and the learning rates work in bfloat16.)
FULL_SIZE_STATE = {'exp_avg', 'exp_avg_slow', 'exp_avg_sq', 'automagic_lr', 'shift'}
# The rest of the tensors are small. They are always float32 and on the parameter's device.

# Parameters are updated in batches of at most this many elements in total (or a single parameter). More is faster with many
# small matrices, but uses more temporary memory: up to about 16 bytes per element.
MAX_BATCH_NUMEL = 16 * 2**20


def get_num_fused(group, p):
    """How many separate matrices, one below the other, the matrix methods see a parameter as (see param_groups.py)."""
    return getattr(p, 'num_fused_matrices', 1) if group['split_fused_matrices'] else 1


def get_matrix_shape(group, p):
    """The (*stack, rows, cols) that the matrix methods see a parameter with at least 2 dimensions as."""
    if (num_fused := get_num_fused(group, p)) > 1:
        rows, cols = p.shape
        return num_fused, rows // num_fused, cols
    if p.ndim >= 4:  # conv kernel (out, in, height, width): one row per output channel
        return p.shape[0], p.shape[1:].numel()
    return tuple(p.shape)


def get_matrix_update_rms(group, rows, cols):
    """The RMS that the matrix methods scale their directions to."""
    if group['matrix_lr_scaling'] == 'rms':
        return MATRIX_UPDATE_RMS
    # The RMS of an orthogonal matrix, 1 / sqrt(longer side), times sqrt(rows / cols).
    return math.sqrt(rows / cols / max(rows, cols))


def accumulate_second_moment_(second_moment, value, beta2):
    if beta2 < 1:
        second_moment.mul_(beta2).add_(value, alpha=1.0 - beta2)
    else:  # AdaGrad
        second_moment.add_(value)


@dataclass
class Batch:
    """Parameters to update together. For methods other than 'adam', they have the same shape."""
    group: dict
    method: str  # 'adam', 'factored', or one of MATRIX_METHODS
    params: list  # also with the same number of fused matrices
    seeds: list  # for stochastic rounding, one per parameter


class GenericOptim(Optimizer):
    """
    Each parameter is updated in three stages:
        1. momentum: the EMA of the gradient, or the gradient itself without momentum.
        2. direction: Adam's m / sqrt(v), or a matrix method (Muon etc.) applied to the momentum.
        3. apply: learning rate, weight decay, and Kahan summation for bfloat16 parameters.
    Plain Adam is elementwise, so it does all three at once (elementwise.py).

    Parameters:
        params (`Iterable[Any]`):
            Iterable of parameters to optimize or dictionaries defining parameter groups. Every option that is not
            marked "whole optimizer" can be set per group.
        lr (`float`, defaults to 0.001):
            The learning rate. Not used with automagic.
        betas (`Tuple[float,float]`, defaults to `(0.9, 0.999)`):
            Momentum and second moment averaging parameters (b1, b2). b1=0 disables momentum. b2=0 disables the second
            moment, b2=1 accumulates it without decay (AdaGrad).
        eps (`float`, defaults to 1e-06):
            Added to the root of the (bias corrected) second moment for numerical stability.
        weight_decay (`float`, defaults to 0.0):
            Decoupled weight decay to apply.
        correct_bias (`bool`, defaults to `True`):
            Whether or not to correct bias in Adam.
        momentum_type (`Literal["ema", "none"]`, defaults to "ema"):
            Whole optimizer. "none" is the same as b1=0.
        second_moment_type (`Literal["ema", "factored", "none"]`, defaults to "ema"):
            Whole optimizer. "ema" is the standard Adam/RMSprop second moment. "factored" stores only its row and column
            means, like Adafactor. "none" is the same as b2=0.
        muon, adamuon, normuon, sinkhorn, dion2, dion3, anvil (`bool`, defaults to `False`):
            At most one can be enabled: the method for matrices (or 3D stacks of them) with both sides at least 32. Conv
            kernels count as matrices with a row per output channel. Other parameters use Adam.
            Dion2 and Dion3 (https://arxiv.org/abs/2608.11612, https://github.com/microsoft/dion) are Muon and NorMuon on
            only the dion_fraction of rows with the largest momentum. The others keep accumulating gradients until it's
            their turn. b1 is the decay of the momentum of rows that were just used, and b2 is Dion3's second moment decay,
            per time that a row is used. Microsoft's code has b2 = 0.95 there. Rows that weren't used often yet get larger
            updates than others (there is no bias correction), for longer with a larger b2.
            ANVIL (from modded-nanogpt PR #360) is NorMuon with twin-rail Nesterov momentum (fast + slow EMAs blended
            into a Nesterov lookahead controlled by b1), a 6-step quintic orthogonalization cascade, and cautious weight
            decay gated on the slow rail's sign. b2 is the per-lane energy EMA decay (0.9 in modded-nanogpt; don't use
            0.999). Uses one extra full-size momentum buffer (exp_avg_slow) per matrix compared to NorMuon.
        anvil_fast_beta (`float`, defaults to 0.85):
            Decay of ANVIL's fast momentum rail after anvil_engage_step (before it, b1 is used).
        anvil_slow_beta (`float`, defaults to 0.98):
            Decay of ANVIL's slow momentum rail (accumulates from step 1 and gates cautious weight decay).
        anvil_fast_weight (`float`, defaults to 0.45):
            Weight of the fast rail in the twin-rail blend after anvil_engage_step: w * fast + (1 - w) * slow.
        anvil_engage_step (`int`, defaults to 0):
            Number of initial steps that use only the fast rail before blending in the slow rail.
        dion_fraction (`float`, defaults to 0.25):
            The fraction of rows that Dion2 and Dion3 update in each step. Dion2 uses columns if there are fewer of them. The
            updates are scaled by about 1 / sqrt(dion_fraction), so the learning rate doesn't have to change with it.
            Microsoft's code doesn't do that.
        matrix_lr_scaling (`Literal["rms", "spectral"]`, defaults to "rms"):
            How the size of the matrix methods' updates depends on the matrix. For an orthogonalized matrix of shape (out, in):
            "rms" multiplies it by 0.2 * sqrt(max(out, in)), for the same RMS as a typical Adam update. "spectral" multiplies
            it by sqrt(out / in), the default in Microsoft's code, so that a learning rate suits models of different widths.
            That needs much larger learning rates: 0.2 * sqrt(n) times as large for an n x n matrix. Methods whose directions
            aren't orthogonal get the same RMS as the ones whose are. Weight decay uses the learning rate without this factor.
        adam_lr_multiplier (`float`, defaults to 1.0):
            Multiplies the learning rate of the parameters that don't use a matrix method. Meant for "spectral". Not used with
            automagic.
        split_fused_matrices (`bool`, defaults to `False`):
            Treat a matrix that is several in one, such as Q, K and V, as separate matrices in the matrix methods. These are
            the parameters with an attribute num_fused_matrices (see optimizers/param_groups.py). It must be a divisor of
            their number of rows.
        use_matrix_method (`bool`, defaults to `True`):
            False: use Adam for all parameters. To be set per group, for matrices that the methods above aren't meant for, such
            as embeddings.
        polar_express (`bool`, defaults to `False`):
            Whole optimizer. Orthogonalize with Polar Express instead of Newton-Schulz in the Muon variants.
        automagic (`bool`, defaults to `False`):
            Use a learning rate per element, raised by lr_bump whenever the gradient has the same sign as the momentum,
            and lowered by lr_bump * lr_decrease_factor when it doesn't. Stays between min_lr and max_lr.
        cpu_offload (`bool`, defaults to `False`):
            Whole optimizer. Keep the optimizer state of parameters with at least 2 dimensions on the CPU.
        kahan_buffer_offload (`bool`, defaults to `False`):
            Whole optimizer. Like cpu_offload, but only for the Kahan summation buffer.
        skip_invalid_grads (`bool`, defaults to `False`):
            Whole optimizer. Don't update parameters whose gradient contains Inf or NaN. TrainEngine also reads this, to
            leave these gradients out of gradient clipping.
    """

    def __init__(
            self,
            params: Iterable,
            lr: float = 1e-3,
            betas: Tuple[float, float] = (0.9, 0.999),
            eps: float = 1e-6,
            weight_decay: float = 0.0,
            correct_bias: bool = True,
            momentum_type: str = "ema",
            second_moment_type: str = "ema",
            cpu_offload=False,
            kahan_buffer_offload=False,
            muon=False,
            adamuon=False,
            normuon=False,
            sinkhorn=False,
            dion2=False,
            dion3=False,
            dion_fraction=0.25,
            anvil=False,
            anvil_fast_beta=0.85,
            anvil_slow_beta=0.98,
            anvil_fast_weight=0.45,
            anvil_engage_step=0,
            matrix_lr_scaling='rms',
            adam_lr_multiplier=1.0,
            split_fused_matrices=False,
            use_matrix_method=True,
            polar_express=False,
            automagic=False,
            min_lr=1e-7,
            max_lr=1e-3,
            lr_bump=1e-6, # amount to bump the lr when adjusting
            lr_decrease_factor=1.0, # how much more to decrease the LR vs increase
            skip_invalid_grads=False,
    ):
        if momentum_type not in ('ema', 'none'):
            raise ValueError(f"Invalid momentum_type: {momentum_type!r} - should be 'ema' or 'none'")
        if second_moment_type not in ('ema', 'factored', 'none'):
            raise ValueError(f"Invalid second_moment_type: {second_moment_type!r} - should be 'ema', 'factored' or 'none'")
        self.momentum_type = momentum_type
        self.second_moment_type = second_moment_type
        self.cpu_offload = cpu_offload
        self.kahan_buffer_offload = kahan_buffer_offload
        self.polar_express = polar_express
        self.skip_invalid_grads = skip_invalid_grads
        self._offloaders = {}  # by device

        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, correct_bias=correct_bias,
            muon=muon, adamuon=adamuon, normuon=normuon, sinkhorn=sinkhorn, dion2=dion2, dion3=dion3,
            dion_fraction=dion_fraction, anvil=anvil, anvil_fast_beta=anvil_fast_beta, anvil_slow_beta=anvil_slow_beta,
            anvil_fast_weight=anvil_fast_weight, anvil_engage_step=anvil_engage_step,
            matrix_lr_scaling=matrix_lr_scaling, adam_lr_multiplier=adam_lr_multiplier,
            split_fused_matrices=split_fused_matrices, use_matrix_method=use_matrix_method,
            automagic=automagic, min_lr=min_lr, max_lr=max_lr, lr_bump=lr_bump, lr_decrease_factor=lr_decrease_factor,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            self._check_group(group)

        if is_main_process():
            options = defaults | dict(
                momentum_type=momentum_type, second_moment_type=second_moment_type, polar_express=polar_express,
                cpu_offload=cpu_offload, kahan_buffer_offload=kahan_buffer_offload, skip_invalid_grads=skip_invalid_grads,
            )
            print('GenericOptim Configuration: ' + ', '.join(f'{k}={v}' for k, v in options.items()))

    def _check_group(self, group):
        lr, (beta1, beta2), eps = group['lr'], group['betas'], group['eps']
        if lr is not None and lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta parameter: {beta1} - should be in [0.0, 1.0)")
        if not 0.0 <= beta2 <= 1.0:
            raise ValueError(f"Invalid beta parameter: {beta2} - should be in [0.0, 1.0]")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        enabled = [name for name in MATRIX_METHODS if group[name]]
        if len(enabled) > 1:
            raise ValueError(f"Only one of {', '.join(MATRIX_METHODS)} can be enabled, but got {', '.join(enabled)}")
        if group['adamuon'] and not self._uses_second_moment(group):
            raise ValueError('adamuon needs a second moment: second_moment_type must not be none, and beta2 must not be 0')
        if not 0.0 < group['dion_fraction'] <= 1.0:
            raise ValueError(f"Invalid dion_fraction: {group['dion_fraction']} - should be in (0.0, 1.0]")
        if group['matrix_lr_scaling'] not in ('rms', 'spectral'):
            raise ValueError(f"Invalid matrix_lr_scaling: {group['matrix_lr_scaling']!r} - should be 'rms' or 'spectral'")
        if not 0.0 <= group['adam_lr_multiplier']:
            raise ValueError(f"Invalid adam_lr_multiplier: {group['adam_lr_multiplier']} - should be >= 0.0")
        if any(group[name] for name in DION_METHODS) and not self._uses_momentum(group):
            raise ValueError('dion2 and dion3 need momentum: momentum_type must not be none, and beta1 must not be 0')
        if not 0.0 <= group['anvil_fast_beta'] < 1.0:
            raise ValueError(f"Invalid anvil_fast_beta: {group['anvil_fast_beta']} - should be in [0.0, 1.0)")
        if not 0.0 <= group['anvil_slow_beta'] < 1.0:
            raise ValueError(f"Invalid anvil_slow_beta: {group['anvil_slow_beta']} - should be in [0.0, 1.0)")
        if not 0.0 <= group['anvil_fast_weight'] <= 1.0:
            raise ValueError(f"Invalid anvil_fast_weight: {group['anvil_fast_weight']} - should be in [0.0, 1.0]")
        if group['anvil_engage_step'] < 0:
            raise ValueError(f"Invalid anvil_engage_step: {group['anvil_engage_step']} - should be >= 0")
        if group['anvil'] and not self._uses_momentum(group):
            raise ValueError('anvil needs momentum: momentum_type must not be none, and beta1 must not be 0')

    @torch.no_grad()
    def step(self, closure: Callable = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        batches = self._make_batches()
        loads = {}

        def start_load(i):
            if i < len(batches):
                loads[i] = self._start_load(batches[i])

        start_load(0)
        for i, batch in enumerate(batches):
            # Load the state of the next batch while the GPU works on this one.
            start_load(i + 1)
            state = self._finish_load(batch, loads.pop(i))
            self._update_batch(batch, state)
            self._store_state(batch, state)
        for offloader in self._offloaders.values():
            offloader.synchronize()

        return loss

    def _make_batches(self):
        params = [
            (group, param_index, p)
            for param_index, (group, p) in enumerate((group, p) for group in self.param_groups for p in group['params'])
            if p.grad is not None
        ]
        if any(p.grad.is_sparse for _, _, p in params):
            raise RuntimeError("Currently does not support sparse gradients.")

        if self.skip_invalid_grads:
            # The same test as in utils.distributed.clip_grad_norm_, so both agree about which gradients to skip.
            valid = [math.isfinite(norm) for norm in get_grad_norms([p.grad for _, _, p in params])]
            if not all(valid):
                print(f'WARNING: {len(valid) - sum(valid)} parameter updates were skipped due to Inf or NaN.')
            params = [x for x, v in zip(params, valid) if v]

        batches = []
        open_batches = {}
        numels = defaultdict(int)
        for group, param_index, p in params:
            state = self.state[p]
            step = state['step'] = state.get('step', 0) + 1
            # Rounding depends only on the step and the parameter: data parallel ranks must round the same way, or their
            # weights would drift apart, and resuming from a checkpoint must continue the same way.
            seed = (step * 0x9e3779b1 + param_index * 0x27d4eb2f) & 0xffffffff

            method = self._get_method(group, p)
            key = (id(group), method, p.device, p.dtype, *(() if method == 'adam' else (p.shape, get_num_fused(group, p))))
            if key not in open_batches or numels[key] + p.numel() > MAX_BATCH_NUMEL:
                open_batches[key] = Batch(group, method, [], [])
                batches.append(open_batches[key])
                numels[key] = 0
            open_batches[key].params.append(p)
            open_batches[key].seeds.append(seed)
            numels[key] += p.numel()
        return batches

    def _get_method(self, group, p):
        if group['use_matrix_method'] and p.ndim >= 2 and min(get_matrix_shape(group, p)[-2:]) >= MIN_MATRIX_DIM:
            for method in MATRIX_METHODS:
                if group[method]:
                    return method
        if self.second_moment_type == 'factored' and p.ndim >= 2 and self._uses_second_moment(group):
            return 'factored'
        return 'adam'

    def _uses_momentum(self, group):
        return self.momentum_type != 'none' and group['betas'][0] > 0

    def _uses_second_moment(self, group):
        return self.second_moment_type != 'none' and group['betas'][1] > 0

    # Optimizer state

    def _is_offloaded(self, p, key):
        return (self.cpu_offload or (self.kahan_buffer_offload and key == 'shift')) and (
            p.device.type == 'cuda' and p.ndim >= 2 and key in FULL_SIZE_STATE
        )

    def _get_state_shapes(self, batch):
        """The state tensors that each parameter in the batch needs."""
        group, method, p = batch.group, batch.method, batch.params[0]
        if method in MATRIX_METHODS:
            *stack, rows, cols = get_matrix_shape(group, p)
        else:
            *stack, rows, cols = p.shape if p.ndim >= 2 else (1, 1)
        shapes = {}  # None: the parameter's shape
        if self._uses_momentum(group):
            shapes['exp_avg'] = None
        if method == 'anvil':
            shapes['exp_avg_slow'] = None
        if group['automagic']:
            shapes['automagic_lr'] = None
        if p.dtype == torch.bfloat16:
            shapes['shift'] = None
        if method == 'adamuon' and self.second_moment_type == 'factored' or method == 'factored':
            shapes['exp_avg_sq_row'] = (*stack, rows)
            shapes['exp_avg_sq_col'] = (*stack, cols)
        elif method in ('adam', 'adamuon') and self._uses_second_moment(group):
            shapes['exp_avg_sq'] = None
        elif method in ('normuon', 'anvil'):
            shapes['second_momentum_buffer'] = (*stack, rows, 1) if rows >= cols else (*stack, 1, cols)
        elif method == 'dion3':
            shapes['second_momentum_buffer'] = (*stack, rows, 1)
        return shapes

    def _start_load(self, batch):
        """Create state that doesn't exist, and start copying offloaded state to the GPU."""
        for key, shape in self._get_state_shapes(batch).items():
            for p in batch.params:
                state = self.state[p]
                if key not in state or shape is not None and state[key].shape != shape:  # split_fused_matrices was changed
                    dtype = p.dtype if key in FULL_SIZE_STATE else torch.float32
                    fill = batch.group['lr_bump'] if key == 'automagic_lr' else 0.0
                    if self._is_offloaded(p, key):
                        state[key] = torch.full(p.shape, fill, dtype=dtype, device='cpu', pin_memory=True)
                    else:
                        state[key] = torch.full(p.shape if shape is None else shape, fill, dtype=dtype, device=p.device)
                elif state[key].device != p.device and not self._is_offloaded(p, key):
                    state[key] = state[key].to(p.device)

        cpu_tensors = [self.state[p][key] for key, p in self._iterate_offloaded(batch)]
        if not cpu_tensors:
            return None
        device = batch.params[0].device
        if device not in self._offloaders:
            self._offloaders[device] = StateOffloader(device)
        return self._offloaders[device].start_load(cpu_tensors)

    def _iterate_offloaded(self, batch):
        for key in self._get_state_shapes(batch):
            for p in batch.params:
                if self._is_offloaded(p, key):
                    yield key, p

    def _finish_load(self, batch, load):
        """The state on the parameters' device, to be modified in place: a list with one tensor per parameter for each key."""
        loaded = {}
        if load is not None:
            tensors = self._offloaders[batch.params[0].device].finish_load(load)
            loaded = {(key, p): t for (key, p), t in zip(self._iterate_offloaded(batch), tensors, strict=True)}
        return {
            key: [loaded[key, p] if (key, p) in loaded else self.state[p][key] for p in batch.params]
            for key in self._get_state_shapes(batch)
        }

    def _store_state(self, batch, state):
        """Start copying offloaded state back."""
        gpu_tensors, cpu_tensors = [], []
        for key, tensors in state.items():
            for p, t in zip(batch.params, tensors):
                if self._is_offloaded(p, key):
                    gpu_tensors.append(t)
                    cpu_tensors.append(self.state[p][key])
        if gpu_tensors:
            self._offloaders[batch.params[0].device].start_store(gpu_tensors, cpu_tensors)

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict would cast all state to the parameter's dtype and move it to the parameter's device.
        # Let it restore only the param groups, and place the state ourselves.
        super().load_state_dict({**state_dict, 'state': {}})
        for saved_group, group in zip(state_dict['param_groups'], self.param_groups):
            # Checkpoints from before an option existed don't have it.
            for name, default in self.defaults.items():
                group.setdefault(name, default)
            for param_id, p in zip(saved_group['params'], group['params']):
                for key, value in state_dict['state'].get(param_id, {}).items():
                    if torch.is_tensor(value):
                        value = value.to(p.dtype if key in FULL_SIZE_STATE else torch.float32)
                        # Never the state_dict's own tensor, because the state is updated in place.
                        value = to_pinned_cpu(value) if self._is_offloaded(p, key) else value.to(p.device, copy=True)
                    self.state[p][key] = value

    # Update

    def _get_hyperparams(self, group, method, p):
        beta1, beta2 = group['betas']
        lr = group['lr']
        if method not in MATRIX_METHODS and not group['automagic']:
            lr = lr * group['adam_lr_multiplier']
        step = self.state[p]['step']
        # Automagic compares the gradient's sign with the previous steps, so all learning rates stay the same in the first.
        lr_bump = group['lr_bump'] if step > 1 else 0.0
        hp = Hyperparams(
            lr=0.0 if group['automagic'] else lr, weight_decay=group['weight_decay'], eps=group['eps'],
            beta1=beta1, beta1_weight=1.0 - beta1, beta2=beta2, beta2_weight=1.0 - beta2 if beta2 < 1 else 1.0,
            lr_bump=lr_bump, lr_decrease=group['lr_decrease_factor'] * lr_bump,
            min_lr=group['min_lr'], max_lr=group['max_lr'],
            polarity_from_exp_avg=self._uses_momentum(group),
        )
        if group['correct_bias']:
            if self._uses_momentum(group):
                hp.exp_avg_correction = 1.0 / (1.0 - beta1 ** step)
            if self._uses_second_moment(group) and beta2 < 1:  # AdaGrad's sum has no bias
                hp.denominator_correction = 1.0 / math.sqrt(1.0 - beta2 ** step)
        return hp

    def _update_batch(self, batch, state):
        params = batch.params
        nones = [None] * len(params)
        hyperparams = [self._get_hyperparams(batch.group, batch.method, p) for p in params]
        exp_avgs = state.get('exp_avg', nones)
        automagic_lrs = state.get('automagic_lr', nones)
        shifts = state.get('shift', nones)

        if batch.method == 'adam':
            exp_avg_sqs = state.get('exp_avg_sq', nones)
            for p, exp_avg, exp_avg_sq, automagic_lr, shift, hp, seed in zip(
                params, exp_avgs, exp_avg_sqs, automagic_lrs, shifts, hyperparams, batch.seeds
            ):
                adam_step_(p, p.grad, exp_avg, exp_avg_sq, automagic_lr, shift, hp, seed)
        elif batch.method == 'anvil':
            group = batch.group
            exp_avg_slows = state['exp_avg_slow']
            momentum = torch.empty((len(params), *params[0].shape), dtype=params[0].dtype, device=params[0].device)
            for i, (p, exp_avg, exp_avg_slow, automagic_lr, hp, seed) in enumerate(zip(
                params, exp_avgs, exp_avg_slows, automagic_lrs, hyperparams, batch.seeds
            )):
                engaged = self.state[p]['step'] > group['anvil_engage_step']
                fast_beta = group['anvil_fast_beta'] if engaged else hp.beta1
                fast_weight = group['anvil_fast_weight'] if engaged else 1.0
                anvil_momentum_step_(
                    p.grad, exp_avg, exp_avg_slow, momentum[i], automagic_lr, hp,
                    fast_beta, group['anvil_slow_beta'], fast_weight, seed,
                )
            directions, scale = self._get_directions(batch, state, momentum, hyperparams)
            directions = directions.view(len(params), *params[0].shape)
            for p, direction, exp_avg_slow, automagic_lr, shift, hp in zip(
                params, directions, exp_avg_slows, automagic_lrs, shifts, hyperparams
            ):
                apply_direction_(p, direction, automagic_lr, shift, hp, scale, wd_gate=exp_avg_slow)
        else:
            for p, exp_avg, automagic_lr, hp, seed in zip(params, exp_avgs, automagic_lrs, hyperparams, batch.seeds):
                if batch.method in DION_METHODS:
                    # A sum, not an average. _get_dion_directions decays it.
                    hp = replace(hp, beta1=1.0, beta1_weight=1.0)
                momentum_step_(p.grad, exp_avg, automagic_lr, hp, seed)
            momentum = torch.stack([p.grad for p in params] if exp_avgs is nones else exp_avgs)
            directions, scale = self._get_directions(batch, state, momentum, hyperparams)
            directions = directions.view(len(params), *params[0].shape)
            for p, direction, automagic_lr, shift, hp in zip(params, directions, automagic_lrs, shifts, hyperparams):
                apply_direction_(p, direction, automagic_lr, shift, hp, scale)

        if automagic_lrs is not nones:
            # For logging. The L1 norm, because the sign bit stores something else.
            means = torch._foreach_norm(automagic_lrs, 1, dtype=torch.float32)
            torch._foreach_div_(means, [float(p.numel()) for p in params])
            for p, mean in zip(params, means):
                self.state[p]['avg_lr'] = mean

    def _get_directions(self, batch, state, momentum, hyperparams):
        """momentum is a stack with one tensor per parameter. Returns a stack of directions, and a factor for all of them."""
        method = batch.method
        if method == 'factored':
            grads = torch.stack([p.grad for p in batch.params])
            momentum = momentum.float().mul_(self._per_param([hp.exp_avg_correction for hp in hyperparams], momentum))
            return momentum.div_(self._factored_denominator(batch, state, grads, hyperparams)), 1.0

        momentum = momentum.reshape(len(batch.params), *get_matrix_shape(batch.group, batch.params[0]))
        rows, cols = momentum.shape[-2:]
        num_fused = get_num_fused(batch.group, batch.params[0])
        update_rms = get_matrix_update_rms(batch.group, rows, cols)
        if method == 'sinkhorn':
            # A 3D parameter counts as one matrix, with its last dimensions flattened.
            matrices = momentum.flatten(0, 1) if num_fused > 1 else momentum.flatten(2)
            return sr_sinkhorn(matrices).view(momentum.shape), update_rms

        if method in DION_METHODS:
            return self._get_dion_directions(batch, state, momentum, update_rms)

        directions = self._orthogonalize(momentum, method)
        if method == 'adamuon':
            directions = directions.float()
            if self.second_moment_type == 'factored':
                directions.div_(self._factored_denominator(batch, state, directions, hyperparams))
            else:
                for direction, exp_avg_sq, hp, seed in zip(directions, state['exp_avg_sq'], hyperparams, batch.seeds):
                    normalize_by_second_moment_(direction.view(exp_avg_sq.shape), exp_avg_sq, hp, seed)
            # Of the whole parameter, unless it is several matrices.
            dims = (-2, -1) if num_fused > 1 else tuple(range(1, directions.ndim))
            norm = torch.linalg.vector_norm(directions, dim=dims, keepdim=True)
            rms = norm / math.sqrt(directions.numel() / norm.numel())
            return directions.div_(rms + batch.group['eps']), update_rms
        if method in ('normuon', 'anvil'):
            directions = directions.float()
            second_moments = torch.stack(state['second_momentum_buffer'])
            mean_sq = self._mean_sq(directions, -1 if rows >= cols else -2, keepdim=True)
            accumulate_second_moment_(second_moments, mean_sq, batch.group['betas'][1])
            torch._foreach_copy_(state['second_momentum_buffer'], second_moments.unbind())
            directions = normuon_scale(directions, second_moments)
        # The RMS of an orthogonal matrix is 1 / sqrt(longer side).
        return directions, update_rms * math.sqrt(max(rows, cols))

    def _orthogonalize(self, x, method=None):
        if method == 'anvil':
            transform = anvil_orthogonalize
        else:
            transform = polar_express if self.polar_express else zeropower_via_newtonschulz5
        return transform(x.reshape(-1, *x.shape[-2:])).view(x.shape)

    def _get_dion_directions(self, batch, state, momentum, update_rms):
        rows, cols = momentum.shape[-2:]
        # Dion3's second moment is per row, so it always selects rows.
        select_rows = batch.method == 'dion3' or rows <= cols
        select_dim, other_dim = (-2, -1) if select_rows else (-1, -2)
        size = momentum.shape[select_dim]
        num_selected = math.ceil(batch.group['dion_fraction'] * size)
        l1_norms = torch.linalg.vector_norm(momentum, ord=1, dim=other_dim, dtype=torch.float32)
        selected = l1_norms.topk(num_selected, dim=-1, sorted=False).indices

        index = selected.unsqueeze(other_dim)
        full_index = index.expand(*momentum.shape[:-2], *((num_selected, cols) if select_rows else (rows, num_selected)))
        directions = self._orthogonalize(momentum.gather(select_dim, full_index))
        # Its Frobenius norm is sqrt(shorter side). Without the selection, this would be the same scale as in Muon.
        scale = update_rms * math.sqrt(rows * cols / min(directions.shape[-2:]))

        if batch.method == 'dion3':
            directions = directions.float()
            all_second_moments = torch.stack(state['second_momentum_buffer'])
            second_moments = all_second_moments.gather(-2, index)
            accumulate_second_moment_(second_moments, self._mean_sq(directions, -1, keepdim=True), batch.group['betas'][1])
            all_second_moments.scatter_(-2, index, second_moments)
            torch._foreach_copy_(state['second_momentum_buffer'], all_second_moments.unbind())
            directions = normuon_scale(directions, second_moments)

        # Error feedback: only what was used of the momentum decays.
        decay = torch.ones_like(l1_norms).scatter_(-1, selected, batch.group['betas'][0]).unsqueeze(other_dim)
        for exp_avg, d in zip(state['exp_avg'], decay):
            exp_avg.view(momentum.shape[1:]).mul_(d)

        # Weight decay is for all rows, so the parameters are updated as a whole.
        all_directions = torch.zeros(momentum.shape, dtype=directions.dtype, device=directions.device)
        return all_directions.scatter_(select_dim, full_index, directions), scale

    def _factored_denominator(self, batch, state, x, hyperparams):
        """Update the row and column means of the second moment with x, and return sqrt(second moment) + eps."""
        row, col = torch.stack(state['exp_avg_sq_row']), torch.stack(state['exp_avg_sq_col'])
        accumulate_second_moment_(row, self._mean_sq(x, -1), batch.group['betas'][1])
        accumulate_second_moment_(col, self._mean_sq(x, -2), batch.group['betas'][1])
        torch._foreach_copy_(state['exp_avg_sq_row'], row.unbind())
        torch._foreach_copy_(state['exp_avg_sq_col'], col.unbind())
        # The mean is 0 if all gradients so far were 0, e.g. for lora_A on the first step, because lora_B starts at 0.
        row_mean = row.mean(dim=-1, keepdim=True).clamp_min(torch.finfo(row.dtype).tiny)
        denominator = (row / row_mean).sqrt_().unsqueeze(-1) * col.sqrt().unsqueeze(-2)
        corrections = [hp.denominator_correction for hp in hyperparams]
        return denominator.mul_(self._per_param(corrections, denominator)).add_(batch.group['eps'])

    @staticmethod
    def _mean_sq(x, dim, keepdim=False):
        """x.float().square().mean(dim), without the large temporary tensors."""
        norm = torch.linalg.vector_norm(x, dim=dim, keepdim=keepdim, dtype=torch.float32)
        return norm.square_().div_(x.shape[dim])

    @staticmethod
    def _per_param(values, stack):
        """One value per parameter, as something that broadcasts to a stack of tensors."""
        if isinstance(values, list):
            if len(set(values)) == 1:  # almost always. Copying a list to the GPU would wait for all work so far to finish.
                return values[0]
            values = torch.tensor(values, dtype=torch.float32, device=stack.device)
        return values.view(-1, *[1] * (stack.ndim - 1))
