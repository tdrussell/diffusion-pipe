"""One optimizer class that can run Adam and several other methods I've wanted to try.

Originally based on https://github.com/timmytonga/sn-sm (its subset-norm and subspace-momentum are gone).
bfloat16 parameters are automatically updated with Kahan summation.
"""

from typing import Callable, Iterable, Tuple
import math

import torch
from torch.optim import Optimizer

from optimizers.matrix_transforms import normuon_scale, polar_express, sr_sinkhorn, zeropower_via_newtonschulz5
from utils.common import is_main_process


MATRIX_METHODS = ('muon', 'adamuon', 'normuon', 'sinkhorn')
# Matrices with a side smaller than this use Adam instead of the matrix methods.
MIN_MATRIX_DIM = 32
# The matrix methods scale their directions to about this RMS, so that they work with Adam-like learning rates.
MATRIX_UPDATE_RMS = 0.2

# State that is computed in float32 whatever the parameter's dtype. It changes by a tiny fraction of its value per step,
# which rounding to the nearest bfloat16 undoes: with beta2 = 0.999, x * beta2 rounds back to x, so the average could
# never decrease. The small tensors are also stored in float32. The ones as large as the parameter are stored in bfloat16
# for bfloat16 parameters, with stochastic rounding, which is right on average.
FLOAT32_STATE = {'exp_avg_sq_row', 'exp_avg_sq_col', 'second_momentum_buffer', 'avg_lr'}
STOCHASTIC_STATE = {'exp_avg_sq', 'automagic_lr'}
# State as large as the parameter, which cpu_offload moves to the CPU. The rest is too small to be worth moving.
OFFLOADED_STATE = {'exp_avg', 'exp_avg_sq', 'automagic_lr', 'shift'}


def is_invalid_grad(grad):
    # The same test as in utils.distributed.clip_grad_norm_, so both agree about which gradients to skip.
    return not torch.isfinite(grad.float().pow(2).sum())


def accumulate_second_moment_(second_moment, value, beta2):
    if beta2 < 1:
        second_moment.mul_(beta2).add_(value, alpha=1.0 - beta2)
    else:  # AdaGrad
        second_moment.add_(value)


def stochastic_round_to_bfloat16(x, generator):
    """Round float32 x up or down to a bfloat16 number, with probabilities that make the expected result equal x."""
    # bfloat16 is the upper 16 bits of float32: add a random number to the lower 16 bits, which may carry, and drop them.
    bits = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32, device=x.device, generator=generator)
    bits.add_(x.view(torch.int32)).bitwise_and_(-1 << 16)
    return bits.view(torch.float32).bfloat16()


class GenericOptim(Optimizer):
    """
    Each parameter is updated in three stages:
        1. momentum: the EMA of the gradient, or the gradient itself without momentum.
        2. direction: Adam's m / sqrt(v), or a matrix method (Muon etc.) applied to the momentum.
        3. apply: learning rate, weight decay, and Kahan summation for bfloat16 parameters.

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
        muon, adamuon, normuon, sinkhorn (`bool`, defaults to `False`):
            At most one can be enabled: the method for matrices (or 3D stacks of them) with both sides at least 32.
            Other parameters, including conv kernels, use Adam.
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
        self._rounding_generators = {}  # by device

        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, correct_bias=correct_bias,
            muon=muon, adamuon=adamuon, normuon=normuon, sinkhorn=sinkhorn,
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

    @torch.no_grad()
    def step(self, closure: Callable = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        num_skipped = 0
        param_index = -1
        for group in self.param_groups:
            for p in group["params"]:
                param_index += 1
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Currently does not support sparse gradients.")
                if self.skip_invalid_grads and is_invalid_grad(p.grad):
                    num_skipped += 1
                    continue

                state = self.state[p]
                state['step'] = state.get('step', 0) + 1
                self._seed_rounding(p, state['step'], param_index)

                # Must come before the momentum update: it compares the gradient with the momentum so far.
                lr = self._update_automagic_lr(group, p) if group['automagic'] else group['lr']
                momentum = self._update_momentum(group, p)
                direction = self._get_direction(group, p, momentum)
                self._apply_update(group, p, direction, lr)

        if num_skipped > 0:
            print(f'WARNING: {num_skipped} parameter updates were skipped due to Inf or NaN.')

        return loss

    # Optimizer state

    def _seed_rounding(self, p, step, param_index):
        """Make stochastic rounding depend only on the step and the parameter: data parallel ranks must round the same way,
        or their weights would drift apart, and resuming from a checkpoint must continue the same way."""
        if p.dtype != torch.bfloat16:
            return
        if p.device not in self._rounding_generators:
            self._rounding_generators[p.device] = torch.Generator(p.device)
        # Differs in the lower 32 bits, because CPU generators ignore the rest.
        self._rounding_generators[p.device].manual_seed(step * 1_000_003 + param_index)

    def _state_placement(self, p, key):
        """The device and dtype to store a state tensor with."""
        offload = p.ndim >= 2 and key in OFFLOADED_STATE and (
            self.cpu_offload or (self.kahan_buffer_offload and key == 'shift')
        )
        if key in FLOAT32_STATE or (key in STOCHASTIC_STATE and p.dtype != torch.bfloat16):
            dtype = torch.float32
        else:
            dtype = p.dtype
        return torch.device('cpu') if offload else p.device, dtype

    def _load_state(self, p, key, shape=None):
        """Get a state tensor on the parameter's device, in the dtype to compute it in, initialized to zeros if it doesn't
        exist. It may or may not be the stored tensor itself, so after modifying it, call _store_state."""
        state = self.state[p]
        dtype = torch.float32 if key in FLOAT32_STATE | STOCHASTIC_STATE else p.dtype
        if key not in state:
            if shape is None:
                return torch.zeros_like(p, dtype=dtype)
            return torch.zeros(shape, dtype=dtype, device=p.device)
        return state[key].to(p.device, dtype, non_blocking=True)

    def _store_state(self, p, key, value):
        # TODO: non_blocking=True here causes CUDA error on first step after checkpoint save.
        device, dtype = self._state_placement(p, key)
        if key in STOCHASTIC_STATE and dtype == torch.bfloat16:
            value = stochastic_round_to_bfloat16(value, self._rounding_generators[p.device])
        self.state[p][key] = value.to(device, dtype)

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
                        value = value.to(*self._state_placement(p, key))
                    self.state[p][key] = value

    # Stage 1: momentum

    def _uses_momentum(self, group):
        return self.momentum_type != 'none' and group['betas'][0] > 0

    def _update_momentum(self, group, p):
        """Returns the gradient or the momentum buffer itself, which must not be modified."""
        if not self._uses_momentum(group):
            return p.grad
        beta1 = group['betas'][0]
        exp_avg = self._load_state(p, 'exp_avg')
        exp_avg.mul_(beta1).add_(p.grad, alpha=1.0 - beta1)
        self._store_state(p, 'exp_avg', exp_avg)
        return exp_avg

    # Stage 2: direction

    def _get_direction(self, group, p, momentum):
        method = next((name for name in MATRIX_METHODS if group[name]), None)
        if method is None or p.ndim not in (2, 3) or min(p.shape[-2:]) < MIN_MATRIX_DIM:
            return self._adam_direction(group, p, momentum)
        if method == 'sinkhorn':
            return sr_sinkhorn(momentum).mul_(MATRIX_UPDATE_RMS)

        orthogonalize = polar_express if self.polar_express else zeropower_via_newtonschulz5
        direction = orthogonalize(momentum).float()
        if method == 'adamuon':
            direction = direction / self._second_moment_denominator(group, p, direction)
            rms = direction.square().mean().sqrt()
            return direction.mul_(MATRIX_UPDATE_RMS / (rms + group['eps']))
        if method == 'normuon':
            direction = self._normuon_direction(group, p, direction)
        # The RMS of an orthogonal matrix is 1 / sqrt(longer side).
        return direction * (MATRIX_UPDATE_RMS * math.sqrt(max(p.shape[-2:])))

    def _adam_direction(self, group, p, momentum):
        direction = momentum
        if self._uses_momentum(group) and group['correct_bias']:
            direction = direction.float() / (1.0 - group['betas'][0] ** self.state[p]['step'])
        if self._uses_second_moment(group):
            direction = direction / self._second_moment_denominator(group, p, p.grad)
        return direction

    def _normuon_direction(self, group, p, direction):
        red_dim = -1 if direction.shape[-2] >= direction.shape[-1] else -2
        mean_sq = direction.square().mean(dim=red_dim, keepdim=True)
        second_moment = self._load_state(p, 'second_momentum_buffer', mean_sq.shape)
        accumulate_second_moment_(second_moment, mean_sq, group['betas'][1])
        self._store_state(p, 'second_momentum_buffer', second_moment)
        return normuon_scale(direction, second_moment, red_dim)

    def _uses_second_moment(self, group):
        return self.second_moment_type != 'none' and group['betas'][1] > 0

    def _second_moment_denominator(self, group, p, x):
        """Update the second moment with x, and return sqrt(second moment) + eps."""
        beta2 = group['betas'][1]
        x_sq = x.float().square()

        if self.second_moment_type == 'factored' and x.ndim >= 2:
            row = self._load_state(p, 'exp_avg_sq_row', x.shape[:-1])
            col = self._load_state(p, 'exp_avg_sq_col', x.shape[:-2] + x.shape[-1:])
            accumulate_second_moment_(row, x_sq.mean(dim=-1), beta2)
            accumulate_second_moment_(col, x_sq.mean(dim=-2), beta2)
            self._store_state(p, 'exp_avg_sq_row', row)
            self._store_state(p, 'exp_avg_sq_col', col)
            # The mean is 0 if all gradients so far were 0, e.g. for lora_A on the first step, because lora_B starts at 0.
            row_mean = row.mean(dim=-1, keepdim=True).clamp_min(torch.finfo(row.dtype).tiny)
            denominator = ((row / row_mean).unsqueeze(-1) * col.unsqueeze(-2)).sqrt_()
        else:
            exp_avg_sq = self._load_state(p, 'exp_avg_sq')
            accumulate_second_moment_(exp_avg_sq, x_sq, beta2)
            self._store_state(p, 'exp_avg_sq', exp_avg_sq)
            denominator = exp_avg_sq.sqrt()

        if group['correct_bias'] and beta2 < 1:  # AdaGrad's sum has no bias
            denominator.div_(math.sqrt(1.0 - beta2 ** self.state[p]['step']))
        return denominator.add_(group['eps'])

    # Stage 3: apply

    def _apply_update(self, group, p, direction, lr):
        """lr is a number, or a tensor with a learning rate per element."""
        # add() is out of place: direction can be the gradient or the momentum buffer.
        update = direction.float().add(p, alpha=group['weight_decay']).mul_(lr).neg_()

        if p.dtype == torch.bfloat16:
            # Kahan summation for bfloat16
            shift = self._load_state(p, 'shift')
            shift.add_(update)
            # Use grad as temp buffer
            p.grad.copy_(p)
            p.add_(shift)
            shift.add_(p.grad.sub_(p))
            self._store_state(p, 'shift', shift)
        else:
            p.add_(update)

    def _update_automagic_lr(self, group, p):
        state = self.state[p]
        if 'automagic_lr' in state:
            automagic_lr = self._load_state(p, 'automagic_lr')
        else:
            automagic_lr = torch.full_like(p, group['lr_bump'], dtype=torch.float32)

        if 'exp_avg' in state:
            # Use momentum for last_polarity.
            exp_avg = self._load_state(p, 'exp_avg')
            state['exp_avg'] = exp_avg  # if it was offloaded, saves _update_momentum from loading it again
            last_polarity = exp_avg > 0
        else:
            # We use the sign bit as the last polarity because lr must be positive.
            last_polarity = automagic_lr > 0
        current_polarity = p.grad > 0

        automagic_lr = automagic_lr.abs()
        lr_bump = group['lr_bump']
        new_lr = torch.where(
            last_polarity == current_polarity,
            automagic_lr + lr_bump,  # Increase lr
            automagic_lr - group['lr_decrease_factor']*lr_bump  # Decrease lr
        ).clamp_(min=group['min_lr'], max=group['max_lr'])

        self._store_state(p, 'avg_lr', new_lr.mean())
        # Store polarity in sign bit.
        self._store_state(p, 'automagic_lr', torch.where(current_polarity, new_lr, -new_lr))
        return new_lr
