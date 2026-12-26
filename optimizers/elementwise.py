"""The elementwise parts of GenericOptim's update, each fused into one pass over the tensors.

Every function exists twice: as a Triton kernel for CUDA, and in plain PyTorch. The PyTorch version is the readable one, and
runs everywhere else. Change both together; tests/test_generic_optim.py compares them.

Why Triton: with separate PyTorch ops, an Adam step on a model with hundreds of tensors spends most of its time launching
about 20 kernels per tensor. torch.compile fuses them too, but calling a compiled function costs ~100 us, which is more
than the kernel itself takes. It also removes dtype conversions like x.bfloat16().float(), which rounding relies on.

The functions modify their tensors in place. Parameters are float32 or bfloat16. For bfloat16 ones:
- the parameter is updated with Kahan summation, using the `shift` buffer;
- exp_avg_sq and automagic_lr are bfloat16 and are rounded stochastically. They change by a tiny fraction of their value per
  step, which rounding to nearest undoes: with beta2 = 0.999, x * beta2 rounds back to x, so it could never decrease.
"""

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@dataclass
class Hyperparams:
    """Everything is the same for all elements of a tensor. The defaults make each part a no-op."""
    lr: float = 0.0  # not used with automagic
    weight_decay: float = 0.0
    eps: float = 0.0
    # avg = avg * decay + new * weight
    beta1: float = 0.0
    beta1_weight: float = 1.0
    beta2: float = 0.0
    beta2_weight: float = 1.0
    # Factors that correct the bias of exp_avg and sqrt(exp_avg_sq).
    exp_avg_correction: float = 1.0
    denominator_correction: float = 1.0
    # Automagic
    lr_bump: float = 0.0
    lr_decrease: float = 0.0
    min_lr: float = 0.0
    max_lr: float = 0.0
    # Whether automagic compares the gradient's sign with exp_avg, or with the previous gradient (automagic_lr's sign).
    polarity_from_exp_avg: bool = False


def adam_step_(p, grad, exp_avg, exp_avg_sq, automagic_lr, shift, hp: Hyperparams, seed: int):
    """A whole Adam step. exp_avg, exp_avg_sq and automagic_lr can each be None, to do without it."""
    if _use_triton(p, grad, exp_avg, exp_avg_sq, automagic_lr, shift):
        _launch(
            _adam_kernel, p.numel(), p, grad, _or(exp_avg, p), _or(exp_avg_sq, p), _or(automagic_lr, p), _or(shift, p),
            p.numel(), hp.lr, hp.weight_decay, hp.eps, hp.beta1, hp.beta1_weight, hp.beta2, hp.beta2_weight,
            hp.exp_avg_correction, hp.denominator_correction, hp.lr_bump, hp.lr_decrease, hp.min_lr, hp.max_lr, seed,
            HAS_EXP_AVG=exp_avg is not None, HAS_EXP_AVG_SQ=exp_avg_sq is not None, HAS_AUTOMAGIC=automagic_lr is not None,
            POLARITY_FROM_EXP_AVG=hp.polarity_from_exp_avg, KAHAN=shift is not None,
        )
        return
    # Automagic compares the gradient with the momentum so far, so it must come first.
    if automagic_lr is not None:
        _update_automagic_lr_(grad, exp_avg, automagic_lr, hp, seed)
    direction = grad.float()
    if exp_avg is not None:
        exp_avg.copy_(exp_avg.float() * hp.beta1 + direction * hp.beta1_weight)
        direction = exp_avg.float() * hp.exp_avg_correction
    if exp_avg_sq is not None:
        direction = direction / _update_second_moment_(grad, exp_avg_sq, hp, seed)
    apply_direction_(p, direction, automagic_lr, shift, hp)


def momentum_step_(grad, exp_avg, automagic_lr, hp: Hyperparams, seed: int):
    """Update exp_avg and automagic_lr, for methods that need the momentum of the whole matrix to get the direction."""
    if _use_triton(grad, exp_avg, automagic_lr):
        _launch(
            _momentum_kernel, grad.numel(), grad, _or(exp_avg, grad), _or(automagic_lr, grad), grad.numel(),
            hp.beta1, hp.beta1_weight, hp.lr_bump, hp.lr_decrease, hp.min_lr, hp.max_lr, seed,
            HAS_EXP_AVG=exp_avg is not None, HAS_AUTOMAGIC=automagic_lr is not None,
            POLARITY_FROM_EXP_AVG=hp.polarity_from_exp_avg,
        )
        return
    if automagic_lr is not None:
        _update_automagic_lr_(grad, exp_avg, automagic_lr, hp, seed)
    if exp_avg is not None:
        exp_avg.copy_(exp_avg.float() * hp.beta1 + grad.float() * hp.beta1_weight)


def anvil_momentum_step_(grad, exp_avg, exp_avg_slow, out, automagic_lr, hp: Hyperparams,
                         fast_beta: float, slow_beta: float, fast_weight: float, seed: int):
    """Update ANVIL's fast and slow momentum rails and write their Nesterov blend to out."""
    if _use_triton(grad, exp_avg, exp_avg_slow, out, automagic_lr):
        _launch(
            _anvil_momentum_kernel, grad.numel(), grad, exp_avg, exp_avg_slow, out, _or(automagic_lr, grad),
            grad.numel(), fast_beta, 1.0 - fast_beta, slow_beta, 1.0 - slow_beta, fast_weight, hp.beta1,
            hp.lr_bump, hp.lr_decrease, hp.min_lr, hp.max_lr, seed,
            HAS_AUTOMAGIC=automagic_lr is not None, POLARITY_FROM_EXP_AVG=hp.polarity_from_exp_avg,
        )
        return
    if automagic_lr is not None:
        _update_automagic_lr_(grad, exp_avg, automagic_lr, hp, seed)
    g = grad.float()
    fast = exp_avg.float() * fast_beta + g * (1.0 - fast_beta)
    exp_avg.copy_(fast)
    slow = exp_avg_slow.float() * slow_beta + g * (1.0 - slow_beta)
    store_(exp_avg_slow, slow, seed ^ ANVIL_SLOW_SEED)
    blend = fast * fast_weight + slow * (1.0 - fast_weight)
    out.copy_(g * (1.0 - hp.beta1) + blend * hp.beta1)


def normalize_by_second_moment_(direction, exp_avg_sq, hp: Hyperparams, seed: int):
    """Update exp_avg_sq with the direction, and divide the direction (float32) by its root."""
    if _use_triton(direction, exp_avg_sq):
        _launch(
            _normalize_kernel, direction.numel(), direction, exp_avg_sq, direction.numel(),
            hp.eps, hp.beta2, hp.beta2_weight, hp.denominator_correction, seed,
        )
        return
    direction.div_(_update_second_moment_(direction, exp_avg_sq, hp, seed))


def apply_direction_(p, direction, automagic_lr, shift, hp: Hyperparams, scale: float = 1.0, wd_gate=None):
    """p -= lr * (scale * direction + weight_decay * p). The learning rate is automagic_lr if given, otherwise hp.lr.
    If wd_gate is given, weight decay is applied only where wd_gate and p agree in sign (cautious weight decay)."""
    if _use_triton(p, direction, automagic_lr, shift, wd_gate):
        _launch(
            _apply_kernel, p.numel(), p, direction, _or(automagic_lr, p), _or(shift, p), _or(wd_gate, p), p.numel(),
            scale, hp.lr, hp.weight_decay, HAS_AUTOMAGIC=automagic_lr is not None, KAHAN=shift is not None,
            HAS_WD_GATE=wd_gate is not None,
        )
        return
    lr = hp.lr if automagic_lr is None else automagic_lr.float().abs()
    update = direction.float() * scale
    if wd_gate is None:
        update.add_(p, alpha=hp.weight_decay)
    elif hp.weight_decay != 0.0:
        p_float = p.float()
        update.add_(torch.where((wd_gate.float() * p_float) >= 0, p_float, 0.0), alpha=hp.weight_decay)
    update.mul_(lr).neg_()
    if shift is None:
        p.add_(update)
        return
    # Kahan summation: shift is the part of the updates so far that was lost when rounding p.
    shift.add_(update)
    old_p = p.clone()
    p.add_(shift)
    shift.add_(old_p.sub_(p))


# PyTorch implementation

def _random_uint16(numel, seed, device):
    """A hash of the seed and the element's index. Unlike a random number generator, it is the same on every device."""
    mask = 0xffffffff
    x = (torch.arange(numel, device=device) + seed) & mask
    x = (x * 0x9e3779b1) & mask
    x ^= x >> 15
    x = (x * 0x85ebca77) & mask
    x ^= x >> 13
    x = (x * 0xc2b2ae3d) & mask
    return x >> 16


def store_(target, value, seed):
    """Copy float32 value to target. If that is bfloat16, round up or down at random, so that it is right on average."""
    if target.dtype != torch.bfloat16:
        target.copy_(value)
        return
    # bfloat16 is the upper 16 bits of float32: add a random number to the lower 16 bits, which may carry, and drop them.
    noise = _random_uint16(value.numel(), seed, value.device).to(torch.int32).view(value.shape)
    bits = (value.contiguous().view(torch.int32) + noise) & (-1 << 16)
    target.copy_(bits.view(torch.float32))


def _update_second_moment_(x, exp_avg_sq, hp, seed):
    second_moment = exp_avg_sq.float() * hp.beta2 + x.float().square() * hp.beta2_weight
    store_(exp_avg_sq, second_moment, seed)
    return second_moment.sqrt_().mul_(hp.denominator_correction).add_(hp.eps)


def _update_automagic_lr_(grad, exp_avg, automagic_lr, hp, seed):
    last_polarity = (exp_avg if hp.polarity_from_exp_avg else automagic_lr) > 0
    polarity = grad > 0
    lr = automagic_lr.float().abs()
    lr = torch.where(last_polarity == polarity, lr + hp.lr_bump, lr - hp.lr_decrease).clamp_(hp.min_lr, hp.max_lr)
    # The learning rate is positive, so its sign bit is free to store the gradient's sign.
    store_(automagic_lr, torch.where(polarity, lr, -lr), seed ^ AUTOMAGIC_SEED)


AUTOMAGIC_SEED = 0x5bd1e995  # so that it isn't rounded in the same direction as exp_avg_sq
ANVIL_SLOW_SEED = 0x3c6ef372  # distinct seed for ANVIL's slow momentum rail


# Triton implementation

def _use_triton(*tensors):
    tensors = [t for t in tensors if t is not None]
    return triton is not None and all(
        # The kernels walk through memory, so the elements must be in the same order in all tensors.
        t.device.type == 'cuda' and t.dtype in (torch.float32, torch.bfloat16) and t.is_contiguous() for t in tensors
    )


def _or(tensor, placeholder):
    # Triton needs a tensor for each pointer argument, also for the ones the kernel won't use.
    return placeholder if tensor is None else tensor


BLOCK = 1024


def _launch(kernel, numel, *args, **constants):
    if numel > 0:
        kernel[((numel + BLOCK - 1) // BLOCK,)](*args, BLOCK=BLOCK, **constants)


if triton is not None:
    @triton.jit
    def _stochastic_bfloat16(value, index, seed):
        x = (index.to(tl.uint32) + seed) * 0x9e3779b1
        x = x ^ (x >> 15)
        x = x * 0x85ebca77
        x = x ^ (x >> 13)
        x = x * 0xc2b2ae3d
        bits = value.to(tl.uint32, bitcast=True) + (x >> 16)
        return (bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _store(ptr, value, index, mask, seed):
        if ptr.dtype.element_ty == tl.bfloat16:
            tl.store(ptr + index, _stochastic_bfloat16(value, index, seed), mask)
        else:
            tl.store(ptr + index, value, mask)

    @triton.jit
    def _load(ptr, index, mask):
        return tl.load(ptr + index, mask, other=0.0).to(tl.float32)

    @triton.jit
    def _automagic(grad, exp_avg, lr_ptr, index, mask, lr_bump, lr_decrease, min_lr, max_lr, seed,
                   POLARITY_FROM_EXP_AVG: tl.constexpr):
        signed_lr = _load(lr_ptr, index, mask)
        if POLARITY_FROM_EXP_AVG:
            last_polarity = exp_avg > 0
        else:
            last_polarity = signed_lr > 0
        polarity = grad > 0
        lr = tl.abs(signed_lr)
        lr = tl.where(last_polarity == polarity, lr + lr_bump, lr - lr_decrease)
        lr = tl.minimum(tl.maximum(lr, min_lr), max_lr)
        _store(lr_ptr, tl.where(polarity, lr, -lr), index, mask, seed ^ 0x5bd1e995)

    @triton.jit
    def _apply(p_ptr, p, direction, lr_ptr, shift_ptr, wd_gate_ptr, index, mask, lr, weight_decay,
               HAS_AUTOMAGIC: tl.constexpr, KAHAN: tl.constexpr, HAS_WD_GATE: tl.constexpr):
        decay_p = p
        if HAS_WD_GATE:
            decay_p = tl.where(_load(wd_gate_ptr, index, mask) * p >= 0.0, p, 0.0)
        if HAS_AUTOMAGIC:
            update = -(direction + weight_decay * decay_p) * tl.abs(_load(lr_ptr, index, mask))
        else:
            update = -(direction + weight_decay * decay_p) * lr
        if KAHAN:
            shift = (_load(shift_ptr, index, mask) + update).to(tl.bfloat16).to(tl.float32)
            new_p = (p + shift).to(tl.bfloat16)
            shift = shift + (p - new_p.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            tl.store(p_ptr + index, new_p, mask)
            tl.store(shift_ptr + index, shift.to(tl.bfloat16), mask)
        else:
            tl.store(p_ptr + index, (p + update).to(p_ptr.dtype.element_ty), mask)

    @triton.jit
    def _adam_kernel(
        p_ptr, grad_ptr, exp_avg_ptr, exp_avg_sq_ptr, lr_ptr, shift_ptr, numel,
        lr, weight_decay, eps, beta1, beta1_weight, beta2, beta2_weight, exp_avg_correction, denominator_correction,
        lr_bump, lr_decrease, min_lr, max_lr, seed: tl.uint32,
        HAS_EXP_AVG: tl.constexpr, HAS_EXP_AVG_SQ: tl.constexpr, HAS_AUTOMAGIC: tl.constexpr,
        POLARITY_FROM_EXP_AVG: tl.constexpr, KAHAN: tl.constexpr, BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = index < numel
        p = _load(p_ptr, index, mask)
        grad = _load(grad_ptr, index, mask)
        exp_avg = grad
        if HAS_EXP_AVG:
            exp_avg = _load(exp_avg_ptr, index, mask)
        if HAS_AUTOMAGIC:
            _automagic(grad, exp_avg, lr_ptr, index, mask, lr_bump, lr_decrease, min_lr, max_lr, seed, POLARITY_FROM_EXP_AVG)
        direction = grad
        if HAS_EXP_AVG:
            new_exp_avg = (exp_avg * beta1 + grad * beta1_weight).to(exp_avg_ptr.dtype.element_ty)
            tl.store(exp_avg_ptr + index, new_exp_avg, mask)
            direction = new_exp_avg.to(tl.float32) * exp_avg_correction
        if HAS_EXP_AVG_SQ:
            exp_avg_sq = _load(exp_avg_sq_ptr, index, mask) * beta2 + grad * grad * beta2_weight
            _store(exp_avg_sq_ptr, exp_avg_sq, index, mask, seed)
            # The elements past the end are 0 / 0 without eps, but they aren't stored.
            direction = direction / (tl.sqrt(exp_avg_sq) * denominator_correction + eps)
        _apply(p_ptr, p, direction, lr_ptr, shift_ptr, p_ptr, index, mask, lr, weight_decay, HAS_AUTOMAGIC, KAHAN, False)

    @triton.jit
    def _momentum_kernel(
        grad_ptr, exp_avg_ptr, lr_ptr, numel, beta1, beta1_weight, lr_bump, lr_decrease, min_lr, max_lr, seed: tl.uint32,
        HAS_EXP_AVG: tl.constexpr, HAS_AUTOMAGIC: tl.constexpr, POLARITY_FROM_EXP_AVG: tl.constexpr, BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = index < numel
        grad = _load(grad_ptr, index, mask)
        exp_avg = grad
        if HAS_EXP_AVG:
            exp_avg = _load(exp_avg_ptr, index, mask)
        if HAS_AUTOMAGIC:
            _automagic(grad, exp_avg, lr_ptr, index, mask, lr_bump, lr_decrease, min_lr, max_lr, seed, POLARITY_FROM_EXP_AVG)
        if HAS_EXP_AVG:
            exp_avg = exp_avg * beta1 + grad * beta1_weight
            tl.store(exp_avg_ptr + index, exp_avg.to(exp_avg_ptr.dtype.element_ty), mask)

    @triton.jit
    def _anvil_momentum_kernel(
        grad_ptr, exp_avg_ptr, exp_avg_slow_ptr, out_ptr, lr_ptr, numel,
        fast_beta, fast_weight_g, slow_beta, slow_weight_g, fast_weight, nesterov,
        lr_bump, lr_decrease, min_lr, max_lr, seed: tl.uint32,
        HAS_AUTOMAGIC: tl.constexpr, POLARITY_FROM_EXP_AVG: tl.constexpr, BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = index < numel
        grad = _load(grad_ptr, index, mask)
        fast = _load(exp_avg_ptr, index, mask)
        if HAS_AUTOMAGIC:
            _automagic(grad, fast, lr_ptr, index, mask, lr_bump, lr_decrease, min_lr, max_lr, seed, POLARITY_FROM_EXP_AVG)
        fast = fast * fast_beta + grad * fast_weight_g
        tl.store(exp_avg_ptr + index, fast.to(exp_avg_ptr.dtype.element_ty), mask)
        slow = _load(exp_avg_slow_ptr, index, mask) * slow_beta + grad * slow_weight_g
        _store(exp_avg_slow_ptr, slow, index, mask, seed ^ 0x3c6ef372)
        blend = fast * fast_weight + slow * (1.0 - fast_weight)
        out = grad * (1.0 - nesterov) + blend * nesterov
        tl.store(out_ptr + index, out.to(out_ptr.dtype.element_ty), mask)

    @triton.jit
    def _normalize_kernel(
        direction_ptr, exp_avg_sq_ptr, numel, eps, beta2, beta2_weight, denominator_correction, seed: tl.uint32,
        BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = index < numel
        direction = _load(direction_ptr, index, mask)
        exp_avg_sq = _load(exp_avg_sq_ptr, index, mask) * beta2 + direction * direction * beta2_weight
        _store(exp_avg_sq_ptr, exp_avg_sq, index, mask, seed)
        tl.store(direction_ptr + index, direction / (tl.sqrt(exp_avg_sq) * denominator_correction + eps), mask)

    @triton.jit
    def _apply_kernel(
        p_ptr, direction_ptr, lr_ptr, shift_ptr, wd_gate_ptr, numel, scale, lr, weight_decay,
        HAS_AUTOMAGIC: tl.constexpr, KAHAN: tl.constexpr, HAS_WD_GATE: tl.constexpr, BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = index < numel
        p = _load(p_ptr, index, mask)
        direction = _load(direction_ptr, index, mask) * scale
        _apply(p_ptr, p, direction, lr_ptr, shift_ptr, wd_gate_ptr, index, mask, lr, weight_decay,
               HAS_AUTOMAGIC, KAHAN, HAS_WD_GATE)
