"""Tests for optimizers/generic_optim.py and the modules it uses, on small random matrices.

They run on the GPU if there is one, otherwise on the CPU. The offloading tests need a GPU.
"""

import copy
import math

import pytest
import torch

from optimizers import elementwise, generic_optim
from optimizers.elementwise import Hyperparams
from optimizers.generic_optim import DION_METHODS, MATRIX_METHODS, GenericOptim
from optimizers.matrix_transforms import anvil_orthogonalize, polar_express, sr_sinkhorn, zeropower_via_newtonschulz5
from optimizers.param_groups import (
    get_embedding_params, get_excluded_matrix_params, mark_fused_matrices, split_param_groups,
)
from utils.distributed import clip_grad_norm_


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DTYPES = [torch.float32, torch.bfloat16]
# Every method, by the options that enable it.
METHODS = {
    'adam': {},
    'adagrad': {'betas': (0.9, 1.0)},
    'factored': {'second_moment_type': 'factored'},
    'sgd_momentum': {'second_moment_type': 'none'},
    'rmsprop': {'momentum_type': 'none'},
    'muon': {'muon': True},
    'muon_polar': {'muon': True, 'polar_express': True},
    'adamuon': {'adamuon': True},
    'normuon': {'normuon': True},
    'sinkhorn': {'sinkhorn': True},
    'dion2': {'dion2': True},
    'dion3': {'dion3': True},
    'dion3_polar': {'dion3': True, 'polar_express': True, 'dion_fraction': 0.5},
    'anvil': {'anvil': True},
    'anvil_engaged': {'anvil': True, 'anvil_engage_step': 2},
    'automagic': {'automagic': True},
    'automagic_no_momentum': {'automagic': True, 'betas': (0.0, 0.999)},
    'automagic_muon': {'automagic': True, 'muon': True},
    'automagic_dion2': {'automagic': True, 'dion2': True},
    'automagic_anvil': {'automagic': True, 'anvil': True},
}
all_methods = pytest.mark.parametrize('kwargs', METHODS.values(), ids=METHODS.keys())
all_dtypes = pytest.mark.parametrize('dtype', DTYPES, ids=['float32', 'bfloat16'])


def make_param(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.Parameter(torch.randn(*shape, generator=generator).to(DEVICE, dtype))


def make_grads(p, n, seed=1, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    return [(torch.randn(*p.shape, generator=generator) * scale).to(p.device, p.dtype) for _ in range(n)]


def run_steps(optimizer, p, grads):
    for grad in grads:
        p.grad = grad.clone()
        optimizer.step()


def rms(x):
    return x.float().pow(2).mean().sqrt().item()


@all_methods
@all_dtypes
@pytest.mark.parametrize('shape', [(48, 64), (64, 48), (3, 40, 64), (8, 64), (64,), (16, 8, 3, 3), (40, 8, 3, 3)], ids=str)
def test_every_method_updates_every_shape(kwargs, dtype, shape):
    p = make_param(*shape, dtype=dtype)
    before = p.detach().clone()
    run_steps(GenericOptim([p], lr=1e-2, max_lr=1e-2, lr_bump=1e-3, **kwargs), p, make_grads(p, 3))
    assert p.isfinite().all()
    assert not torch.equal(p, before)


@pytest.mark.parametrize('eps', [1e-8, 1e-6])
@pytest.mark.parametrize('grad_scale', [1.0, 1e-5])
def test_matches_torch_adamw(eps, grad_scale):
    p, ref = make_param(64, 64), make_param(64, 64)
    before = p.detach().clone()
    kwargs = dict(lr=1e-3, betas=(0.9, 0.999), eps=eps, weight_decay=0.01)
    grads = make_grads(p, 20, scale=grad_scale)
    run_steps(GenericOptim([p], **kwargs), p, grads)
    run_steps(torch.optim.AdamW([ref], **kwargs), ref, grads)
    assert (p - ref).norm() < 1e-3 * (ref - before).norm()


def test_adagrad_matches_reference():
    p = make_param(16, 16)
    expected = p.detach().clone()
    grads = make_grads(p, 5)
    run_steps(GenericOptim([p], lr=1e-2, betas=(0.0, 1.0), eps=1e-8), p, grads)
    total = torch.zeros_like(expected)
    for grad in grads:
        total += grad**2
        expected -= 1e-2 * grad / (total.sqrt() + 1e-8)
    torch.testing.assert_close(p.detach(), expected)


@pytest.mark.parametrize('kwargs, expected_direction', [
    ({'second_moment_type': 'none'}, lambda g: g),
    ({'betas': (0.9, 0.0)}, lambda g: g),
    ({'momentum_type': 'none', 'eps': 0.0}, torch.sign),
])
def test_bias_correction_only_for_moments_in_use(kwargs, expected_direction):
    p = make_param(16, 16)
    before = p.detach().clone()
    grad, = make_grads(p, 1)
    run_steps(GenericOptim([p], lr=1.0, **kwargs), p, [grad])
    torch.testing.assert_close(before - p.detach(), expected_direction(grad), rtol=1e-4, atol=1e-5)


@all_methods
@all_dtypes
def test_zero_gradient(kwargs, dtype):
    """As lora_A gets on the first step, because lora_B starts at zero."""
    p = make_param(48, 64, dtype=dtype)
    before = p.detach().clone()
    optimizer = GenericOptim([p], **kwargs)
    run_steps(optimizer, p, [torch.zeros_like(p)])
    assert torch.equal(p, before)
    run_steps(optimizer, p, make_grads(p, 2))
    assert p.isfinite().all()


@all_methods
@all_dtypes
def test_momentum_is_the_ema_of_the_gradient(kwargs, dtype):
    """Nothing after the momentum update may modify the buffer."""
    p = make_param(48, 64, dtype=dtype)
    optimizer = GenericOptim([p], **kwargs)
    grads = make_grads(p, 5)
    run_steps(optimizer, p, grads)
    if kwargs.get('momentum_type') == 'none' or kwargs.get('betas', (0.9,))[0] == 0:
        assert 'exp_avg' not in optimizer.state[p]
        return
    if any(method in kwargs for method in DION_METHODS):
        return  # a sum with its own decay: test_dion_matches_reference
    if kwargs.get('anvil'):
        engage = kwargs.get('anvil_engage_step', 0)
        fast_beta = kwargs.get('anvil_fast_beta', 0.85)
        expected = torch.zeros_like(p)
        for step, grad in enumerate(grads, 1):
            beta = fast_beta if step > engage else 0.9
            expected.copy_(expected.float() * beta + grad.float() * (1 - beta))
        torch.testing.assert_close(optimizer.state[p]['exp_avg'], expected, rtol=0.0, atol=0.02 if dtype == torch.bfloat16 else 1e-6)
        return
    expected = torch.zeros_like(p)
    for grad in grads:
        expected.copy_(expected.float() * 0.9 + grad.float() * 0.1)
    # Not equal: the kernels use fused multiply-add, which can round differently.
    torch.testing.assert_close(optimizer.state[p]['exp_avg'], expected, rtol=0.0, atol=0.02 if dtype == torch.bfloat16 else 1e-6)


@pytest.mark.parametrize('transform', [zeropower_via_newtonschulz5, polar_express, anvil_orthogonalize, sr_sinkhorn])
@all_dtypes
def test_matrix_transforms_keep_their_input(transform, dtype):
    x = make_param(2, 48, 64, dtype=dtype).detach()
    before = x.clone()
    transform(x)
    assert torch.equal(x, before)


@pytest.mark.parametrize('transform', [zeropower_via_newtonschulz5, polar_express, anvil_orthogonalize])
@pytest.mark.parametrize('shape', [(32, 256), (256, 32)], ids=str)
def test_orthogonalization(transform, shape):
    x = make_param(3, *shape).detach()
    result = transform(x).float()
    singular_values = torch.linalg.svdvals(result)
    assert singular_values.min() > 0.6 and singular_values.max() < 1.3
    # The same singular vectors: for an orthogonal Q close to the polar factor of x, Q^T x is close to symmetric.
    u, _, vh = torch.linalg.svd(x, full_matrices=False)
    cosine = torch.nn.functional.cosine_similarity(result.flatten(1), (u @ vh).flatten(1))
    assert cosine.min() > 0.98


def test_sinkhorn_normalizes_rows_and_columns():
    x = sr_sinkhorn(make_param(3, 48, 64).detach() * 0.01)
    torch.testing.assert_close(x.pow(2).mean(dim=1), torch.ones(3, 64, device=DEVICE), rtol=0.02, atol=0)
    torch.testing.assert_close(x.pow(2).mean(dim=2), torch.ones(3, 48, device=DEVICE), rtol=0.02, atol=0)


def test_sinkhorn_matches_rescaling_the_matrix():
    for shape in [(48, 64), (64, 48)]:
        for scale in (1.0, 1e-6, 1e-25):
            x = make_param(1, *shape).detach() * scale
            x[0, 7] *= 1e-6
            x[0, 3] = 0.0
            x[0, :, 5] = 0.0
            expected = x[0].double()
            first = 0 if shape[0] > shape[1] else 1
            for dim in (first, 1 - first) * 5:
                size = shape[dim]
                expected *= size**0.5 / expected.norm(dim=dim, keepdim=True).clamp_min(1e-100)
            torch.testing.assert_close(sr_sinkhorn(x)[0], expected.float(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('kwargs, state_key', [
    ({}, 'exp_avg_sq'),
    ({'second_moment_type': 'factored'}, 'exp_avg_sq_row'),
    ({'second_moment_type': 'factored'}, 'exp_avg_sq_col'),
    ({'adamuon': True}, 'exp_avg_sq'),
    ({'normuon': True}, 'second_momentum_buffer'),
    ({'anvil': True}, 'second_momentum_buffer'),
])
def test_second_moment_with_bfloat16_params(kwargs, state_key):
    """It must follow the float32 one, although rounding x * 0.999 to the nearest bfloat16 gives x again."""
    means = []
    for dtype in DTYPES:
        p = make_param(48, 64, dtype=dtype)
        optimizer = GenericOptim([p], betas=(0.9, 0.999), **kwargs)
        grads = [grad.bfloat16().to(dtype) for grad in make_grads(make_param(48, 64), 10)]
        run_steps(optimizer, p, grads * 60)
        large = optimizer.state[p][state_key].float().mean().item()
        run_steps(optimizer, p, [grad * 0.125 for grad in grads] * 60)
        means.append((large, optimizer.state[p][state_key].float().mean().item()))
    assert means[1] == pytest.approx(means[0], rel=0.01)


def test_stochastic_rounding():
    # A quarter of the way between two neighboring bfloat16 numbers.
    low, high = 1.0, 1.0 + 2**-7
    x = torch.full((100_000,), low + 2**-9, device=DEVICE)
    for sign in (1, -1):
        for seed in (0, 123456789, 2**32 - 1):
            rounded = torch.empty_like(x, dtype=torch.bfloat16)
            elementwise.store_(rounded, sign * x, seed)
            assert set((sign * rounded).tolist()) == {low, high}
            assert ((sign * rounded) == high).float().mean().item() == pytest.approx(0.25, abs=0.01)
    exact = make_param(100, 100, dtype=torch.bfloat16).detach()
    exact[0, 0] = 0.0
    rounded = torch.empty_like(exact)
    elementwise.store_(rounded, exact.float(), 1)
    assert torch.equal(rounded, exact)


@pytest.mark.gpu
@pytest.mark.skipif(DEVICE.type != 'cuda' or elementwise.triton is None, reason='needs a GPU and Triton')
@all_dtypes
@pytest.mark.parametrize('has_exp_avg', [True, False])
@pytest.mark.parametrize('has_exp_avg_sq', [True, False])
@pytest.mark.parametrize('has_automagic', [True, False])
def test_triton_kernels_match_pytorch(monkeypatch, dtype, has_exp_avg, has_exp_avg_sq, has_automagic):
    hp = Hyperparams(
        lr=1e-2, weight_decay=0.1, eps=1e-3, beta1=0.9, beta1_weight=0.1, beta2=0.99, beta2_weight=0.01,
        exp_avg_correction=1.5, denominator_correction=1.2, lr_bump=1e-3, lr_decrease=2e-3, min_lr=1e-3, max_lr=1e-2,
        polarity_from_exp_avg=has_exp_avg,
    )

    def run():
        # The last block of elements isn't full.
        shape = (3, 1000)
        p, grad, exp_avg, shift, direction = (make_param(*shape, dtype=dtype, seed=i).detach() for i in range(5))
        exp_avg_sq = make_param(*shape, dtype=dtype, seed=5).detach().abs()
        automagic_lr = make_param(*shape, dtype=dtype, seed=6).detach() * 5e-3
        exp_avg_slow = make_param(*shape, dtype=dtype, seed=7).detach()
        anvil_out = torch.empty_like(grad)
        direction32 = direction.float()
        shift = shift * 1e-3 if dtype == torch.bfloat16 else None
        exp_avg = exp_avg if has_exp_avg else None
        automagic_lr = automagic_lr if has_automagic else None
        seed = 2**32 - 5
        elementwise.adam_step_(p, grad, exp_avg, exp_avg_sq if has_exp_avg_sq else None, automagic_lr, shift, hp, seed)
        elementwise.momentum_step_(grad, exp_avg, automagic_lr, hp, seed + 1)
        if exp_avg is not None:
            elementwise.anvil_momentum_step_(grad, exp_avg, exp_avg_slow, anvil_out, automagic_lr, hp, 0.85, 0.98, 0.45, seed + 3)
        elementwise.normalize_by_second_moment_(direction32, exp_avg_sq, hp, seed + 2)
        elementwise.apply_direction_(p, direction, automagic_lr, shift, hp, 0.5)
        elementwise.apply_direction_(p, direction32, automagic_lr, shift, hp, 0.5, wd_gate=exp_avg_slow)
        total = p.float() if shift is None else p.float() + shift.float()
        extra = (exp_avg_slow, anvil_out) if exp_avg is not None else ()
        return [t for t in (total, exp_avg, exp_avg_sq, automagic_lr, direction32, *extra) if t is not None]

    results = run()
    monkeypatch.setattr(elementwise, '_use_triton', lambda *tensors: False)
    for result, expected in zip(results, run(), strict=True):
        # The same up to float32 precision, but that can change which way a few elements are rounded to bfloat16.
        difference = (result.float() - expected.float()).abs()
        tolerance = 1e-5 * expected.float().abs() + 1e-6
        if dtype == torch.float32:
            assert (difference <= tolerance).all()
        else:
            assert (difference <= tolerance).float().mean() > 0.95
            assert (difference <= 0.02 * expected.float().abs() + 1e-3).all()


@all_methods
@all_dtypes
@pytest.mark.parametrize('max_batch_numel', [1, 48 * 64 * 3, 2**30], ids=['single', 'some', 'all'])
def test_batches_do_not_mix_parameters(monkeypatch, kwargs, dtype, max_batch_numel):
    """Each parameter is updated as if it were the only one."""
    monkeypatch.setattr(generic_optim, 'MAX_BATCH_NUMEL', max_batch_numel)
    shapes = [(48, 64), (64, 48), (48, 64), (64,), (48, 64), (2, 48, 64), (48, 64), (8, 64), (48, 64), (2, 48, 64),
              (48, 8, 3, 3), (48, 8, 3, 3)]
    params = [make_param(*shape, dtype=dtype, seed=i) for i, shape in enumerate(shapes)]
    before = [p.detach().float().clone() for p in params]
    grads = [make_grads(p, 3, seed=100 + i, scale=0.5**i) for i, p in enumerate(params)]
    options = dict(lr=1e-2, eps=1e-15, lr_bump=1e-3, max_lr=1e-2) | kwargs
    optimizer = GenericOptim(params, **options)
    for step in range(3):
        for p, g in zip(params, grads):
            p.grad = g[step].clone()
        optimizer.step()

    def total_update(optimizer, p, before):
        shift = optimizer.state[p].get('shift')
        return p.detach().float() - before + (0 if shift is None else shift.float())

    for i, (p, shape) in enumerate(zip(params, shapes)):
        single = make_param(*shape, dtype=dtype, seed=i)
        single_optimizer = GenericOptim([single], **options)
        run_steps(single_optimizer, single, grads[i])
        expected = total_update(single_optimizer, single, before[i])
        # Orthogonalization in bfloat16 and stochastic rounding differ a bit. In its first steps, AdaMuon divides elements by
        # about their own size, so it amplifies that for the ones near 0.
        tolerance = 0.15 if kwargs.get('adamuon') else 0.03
        assert (total_update(optimizer, p, before[i]) - expected).norm() < tolerance * expected.norm()


@pytest.mark.parametrize('kwargs', [{}, {'adamuon': True}, {'automagic': True}, {'anvil': True}], ids=str)
def test_stochastic_rounding_is_the_same_on_every_rank(kwargs):
    """Data parallel ranks have different global random states, which the optimizer must neither use nor change."""
    results = []
    for rank in range(2):
        torch.manual_seed(rank)
        params = [make_param(48, 64, dtype=torch.bfloat16, seed=i) for i in range(2)]
        optimizer = GenericOptim(params, **kwargs)
        rng_state = torch.cuda.get_rng_state() if DEVICE.type == 'cuda' else torch.get_rng_state()
        for grads in zip(*(make_grads(p, 5, seed=i) for i, p in enumerate(params))):
            for p, grad in zip(params, grads):
                p.grad = grad
            optimizer.step()
        assert torch.equal(rng_state, torch.cuda.get_rng_state() if DEVICE.type == 'cuda' else torch.get_rng_state())
        results.append(params)
    for a, b in zip(*results):
        assert torch.equal(a, b)


@pytest.mark.parametrize('method', MATRIX_METHODS)
def test_matrix_methods_have_the_same_update_scale(method):
    p = make_param(256, 512)
    before = p.detach().clone()
    # Newton-Schulz makes the singular values of the very wide matrices that Dion orthogonalizes about 0.8 instead of 1.
    run_steps(GenericOptim([p], lr=1.0, polar_express=method in DION_METHODS, **{method: True}), p, make_grads(p, 1))
    assert rms(p - before) == pytest.approx(0.2, rel=0.2)


@pytest.mark.parametrize('method', MATRIX_METHODS)
@pytest.mark.parametrize('shape', [(128, 256), (256, 128), (128, 32, 3, 3)], ids=str)
def test_spectral_scaling(method, shape):
    """The same updates, but as large as sqrt(out / in) times an orthogonal matrix."""
    rows, cols = shape[0], math.prod(shape[1:])
    updates = {}
    for scaling in ('rms', 'spectral'):
        p = make_param(*shape)
        before = p.detach().clone()
        options = {'polar_express': True, 'matrix_lr_scaling': scaling, method: True}
        run_steps(GenericOptim([p], lr=1.0, **options), p, make_grads(p, 1))
        updates[scaling] = before - p.detach()
    torch.testing.assert_close(updates['spectral'], updates['rms'] * (rows / cols / max(rows, cols))**0.5 / 0.2, rtol=1e-3, atol=1e-5)
    if method == 'muon':
        singular_values = torch.linalg.svdvals(updates['spectral'].flatten(1))
        assert singular_values.mean().item() == pytest.approx((rows / cols)**0.5, rel=0.1)


def test_adam_lr_multiplier():
    """For everything that uses Adam: also for small matrices in a group with a matrix method."""
    shapes = {'matrix': (48, 64), 'small': (8, 64), 'bias': (64,), 'excluded': (48, 64)}

    def run(multiplier):
        params = {name: make_param(*shape) for name, shape in shapes.items()}
        before = {name: p.detach().clone() for name, p in params.items()}
        excluded = params['excluded']
        groups = [{'params': [p for p in params.values() if p is not excluded]}, {'params': [excluded], 'use_matrix_method': False}]
        for p in params.values():
            p.grad = make_grads(p, 1)[0]
        GenericOptim(groups, lr=0.5, muon=True, adam_lr_multiplier=multiplier).step()
        return {name: p.detach() - before[name] for name, p in params.items()}

    full, scaled = run(1.0), run(0.125)
    for name in shapes:
        torch.testing.assert_close(scaled[name], full[name] * (1.0 if name == 'matrix' else 0.125), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize('method', MATRIX_METHODS)
@pytest.mark.parametrize('second_moment_type', ['ema', 'factored'])
@all_dtypes
def test_conv_kernels_are_matrices(method, second_moment_type, dtype):
    """With one row per output channel."""
    conv = make_param(48, 8, 3, 3, dtype=dtype)
    matrix = torch.nn.Parameter(conv.detach().clone().flatten(1))
    before = matrix.detach().clone()
    grads = make_grads(conv, 3)
    options = {'lr': 1e-2, 'second_moment_type': second_moment_type, method: True}
    run_steps(GenericOptim([conv], **options), conv, grads)
    run_steps(GenericOptim([matrix], **options), matrix, [grad.flatten(1) for grad in grads])
    assert not torch.equal(matrix, before)
    assert torch.equal(conv.flatten(1), matrix)


@pytest.mark.parametrize('beta1', [0.0, 0.9])
@all_dtypes
def test_automagic_starts_the_same_for_both_signs(beta1, dtype):
    p = make_param(8, 8, dtype=dtype)
    grad = torch.ones_like(p)
    grad[:, ::2] = -1
    optimizer = GenericOptim([p], betas=(beta1, 0.99), automagic=True, lr_bump=2**-20)
    for step in range(1, 4):
        run_steps(optimizer, p, [grad])
        torch.testing.assert_close(optimizer.state[p]['automagic_lr'], (grad * step * 2**-20))


@all_dtypes
def test_automagic_lr_range(dtype):
    """Rounded to the nearest bfloat16, the bumps would have no effect before the learning rate reached max_lr."""
    p = make_param(8, 8, dtype=dtype)
    optimizer = GenericOptim([p], automagic=True, max_lr=1e-3, lr_bump=1e-6)
    run_steps(optimizer, p, [torch.ones_like(p)] * 1500)
    assert optimizer.state[p]['avg_lr'].item() == pytest.approx(1e-3, rel=0.01)


def test_automagic_weight_decay_uses_its_own_lr():
    p = make_param(64, 64)
    before = p.detach().clone()
    optimizer = GenericOptim([p], lr=1.0, automagic=True, weight_decay=0.1, lr_bump=1e-3, max_lr=1e-2)
    run_steps(optimizer, p, [torch.zeros_like(p)])
    lr = optimizer.state[p]['automagic_lr'].abs()
    torch.testing.assert_close(p.detach(), before * (1 - 0.1 * lr))


def test_kahan_summation():
    """Without it, 1 - 1e-5 rounds back to 1 in bfloat16 and the parameter would never change."""
    p = torch.nn.Parameter(torch.ones(8, 8, device=DEVICE, dtype=torch.bfloat16))
    run_steps(GenericOptim([p], lr=1e-5), p, [torch.ones_like(p)] * 1000)
    assert p.float().mean().item() == pytest.approx(0.99, abs=0.004)


def dion_reference_step(p, grad, momentum, second_moment, *, fraction, lr, weight_decay, decay, beta2, per_row):
    """Algorithm 4 of https://arxiv.org/abs/2608.11612 for one matrix, with this optimizer's learning rate scale."""
    rows, cols = p.shape
    if not per_row and rows > cols:
        return dion_reference_step(
            p.T, grad.T, momentum.T, None, fraction=fraction, lr=lr, weight_decay=weight_decay, decay=decay, beta2=beta2,
            per_row=False,
        )
    momentum += grad
    selected = momentum.float().abs().sum(dim=1).topk(math.ceil(fraction * rows), sorted=False).indices
    direction = polar_express(momentum[selected][None])[0].float()
    if per_row:
        norm = direction.norm()
        second_moment[selected] = beta2 * second_moment[selected] + (1 - beta2) * direction.square().mean(dim=1)
        direction = direction / second_moment[selected].sqrt()[:, None]
        direction *= norm / direction.norm()
    p *= 1 - lr * weight_decay
    p[selected] -= lr * 0.2 * (rows * cols / min(len(selected), cols))**0.5 * direction
    momentum[selected] *= decay


@pytest.mark.parametrize('method', DION_METHODS)
@pytest.mark.parametrize('fraction', [0.125, 0.5, 1.0])
@pytest.mark.parametrize('shape', [(48, 64), (96, 48), (200, 40), (3, 48, 64), (48, 8, 3, 3)], ids=str)
@all_dtypes
def test_dion_matches_reference(method, fraction, shape, dtype):
    p = make_param(*shape, dtype=dtype)
    before = p.detach().float().clone()
    # Rows with very different gradients, so that some are selected more often than others.
    grads = [g * torch.linspace(0.3, 1, shape[-2], device=DEVICE, dtype=dtype)[:, None] for g in make_grads(p, 12)]
    options = dict(lr=1e-2, weight_decay=0.1)
    optimizer = GenericOptim(
        [p], betas=(0.9, 0.95), dion_fraction=fraction, polar_express=True, **{method: True}, **options)
    run_steps(optimizer, p, grads)

    def matrices(x):
        return x.flatten(1)[None] if x.ndim == 4 else x.reshape(-1, *x.shape[-2:])

    expected = before.clone()
    # In the parameter's dtype, because a rounding difference could change which rows are selected.
    momentum = torch.zeros_like(p.detach())
    second_moment = torch.zeros(matrices(expected).shape[:2], device=DEVICE)
    for grad in grads:
        for args in zip(matrices(expected), matrices(grad), matrices(momentum), second_moment):
            dion_reference_step(*args, fraction=fraction, decay=0.9, beta2=0.95, per_row=method == 'dion3', **options)

    state = optimizer.state[p]
    total = p.detach().float() + (state['shift'].float() if dtype == torch.bfloat16 else 0)
    assert (total - expected).norm() < 0.02 * (expected - before).norm()
    assert (state['exp_avg'].float() - momentum.float()).norm() < 1e-3 * momentum.float().norm()
    if method == 'dion3':
        torch.testing.assert_close(state['second_momentum_buffer'].view(second_moment.shape), second_moment, rtol=0.05, atol=0)


@pytest.mark.parametrize('method, reference', [('dion2', 'muon'), ('dion3', 'normuon')])
def test_dion_with_all_rows_is_muon(method, reference):
    results = []
    for name in (method, reference):
        # At least as many rows as columns, because NorMuon normalizes the columns of other matrices.
        p = make_param(64, 48)
        before = p.detach().clone()
        run_steps(GenericOptim([p], lr=1e-2, dion_fraction=1.0, **{name: True}), p, make_grads(p, 10))
        results.append(p.detach() - before)
    assert (results[0] - results[1]).norm() < 0.02 * results[1].norm()


@pytest.mark.parametrize('method', DION_METHODS)
def test_dion_updates_every_row_eventually(method):
    p = make_param(64, 96)
    optimizer = GenericOptim([p], dion_fraction=0.125, **{method: True})
    grad = make_grads(p, 1)[0] * torch.linspace(0.3, 1, 64, device=DEVICE)[:, None]
    updated = torch.zeros(64, dtype=torch.bool, device=DEVICE)
    for _ in range(400):
        before = p.detach().clone()
        run_steps(optimizer, p, [grad])
        rows = (p != before).any(dim=1)
        assert rows.sum() == 8
        updated |= rows
    assert updated.all()


def anvil_reference_step(p, grad, fast, slow, second_moment, *, step, lr, weight_decay, beta1, beta2,
                         fast_beta, slow_beta, fast_weight, engage_step):
    rows, cols = p.shape
    engaged = step > engage_step
    fb = fast_beta if engaged else beta1
    fw = fast_weight if engaged else 1.0
    fast.mul_(fb).add_(grad, alpha=1.0 - fb)
    slow.mul_(slow_beta).add_(grad, alpha=1.0 - slow_beta)
    blend = fw * fast + (1.0 - fw) * slow
    nesterov = (1.0 - beta1) * grad + beta1 * blend
    direction = anvil_orthogonalize(nesterov[None])[0].float()
    red_dim = 1 if rows >= cols else 0
    norm = direction.norm()
    second_moment.mul_(beta2).add_(direction.square().mean(dim=red_dim, keepdim=True), alpha=1.0 - beta2)
    direction = direction * second_moment.clamp_min(1e-10).rsqrt()
    direction *= norm / direction.norm().clamp_min(1e-10)
    scale = 0.2 * math.sqrt(max(rows, cols))
    aligned = (slow * p) >= 0
    p.sub_(lr * (scale * direction + weight_decay * torch.where(aligned, p, 0.0)))


@pytest.mark.parametrize('engage_step', [0, 3])
@pytest.mark.parametrize('shape', [(48, 64), (64, 48), (3, 48, 64), (48, 8, 3, 3)], ids=str)
@all_dtypes
def test_anvil_matches_reference(engage_step, shape, dtype):
    p = make_param(*shape, dtype=dtype)
    before = p.detach().float().clone()
    grads = make_grads(p, 8)
    options = dict(lr=1e-2, weight_decay=0.1, betas=(0.93, 0.9), anvil=True,
                   anvil_fast_beta=0.85, anvil_slow_beta=0.98, anvil_fast_weight=0.45, anvil_engage_step=engage_step)
    optimizer = GenericOptim([p], **options)
    run_steps(optimizer, p, grads)

    def matrices(x):
        return x.flatten(1)[None] if x.ndim == 4 else x.reshape(-1, *x.shape[-2:])

    expected = before.clone()
    m_exp = matrices(expected)
    rows, cols = m_exp.shape[-2:]
    fast = torch.zeros_like(m_exp)
    slow = torch.zeros_like(m_exp)
    second_moment = torch.zeros((m_exp.shape[0], rows, 1) if rows >= cols else (m_exp.shape[0], 1, cols), device=DEVICE)
    for step, grad in enumerate(grads, 1):
        for args in zip(m_exp, matrices(grad.float()), fast, slow, second_moment):
            anvil_reference_step(
                *args, step=step, lr=1e-2, weight_decay=0.1, beta1=0.93, beta2=0.9,
                fast_beta=0.85, slow_beta=0.98, fast_weight=0.45, engage_step=engage_step,
            )

    state = optimizer.state[p]
    total = p.detach().float() + (state['shift'].float() if dtype == torch.bfloat16 else 0)
    assert (total - expected).norm() < 0.02 * (expected - before).norm()
    assert (state['exp_avg'].float().reshape(fast.shape) - fast).norm() < 0.02 * fast.norm()
    assert (state['exp_avg_slow'].float().reshape(slow.shape) - slow).norm() < 0.02 * slow.norm()
    torch.testing.assert_close(state['second_momentum_buffer'].view(second_moment.shape), second_moment, rtol=0.05, atol=0)


def test_anvil_cautious_weight_decay():
    """Weight decay applies only where exp_avg_slow and p agree in sign."""
    p = torch.nn.Parameter(torch.ones(48, 48, device=DEVICE))
    p.data[:24] = -1.0  # opposite sign to positive gradient / slow rail -> no decay
    grad = torch.ones_like(p)
    p_no_wd = torch.nn.Parameter(p.detach().clone())
    run_steps(GenericOptim([p], lr=0.1, weight_decay=0.5, betas=(0.9, 0.9), anvil=True), p, [grad] * 3)
    run_steps(GenericOptim([p_no_wd], lr=0.1, weight_decay=0.0, betas=(0.9, 0.9), anvil=True), p_no_wd, [grad] * 3)
    # Top half had opposite sign to slow rail: identical to zero weight decay.
    torch.testing.assert_close(p[:24], p_no_wd[:24])
    # Bottom half agreed in sign with slow rail: decayed further downward.
    assert (p[24:] < p_no_wd[24:] - 0.01).all()


def test_anvil_slow_rail_bfloat16_tracks_float32():
    """Stochastic rounding keeps exp_avg_slow accurate in bfloat16 even with beta=0.999."""
    means = []
    for dtype in DTYPES:
        p = make_param(48, 64, dtype=dtype)
        optimizer = GenericOptim([p], betas=(0.9, 0.9), anvil=True, anvil_slow_beta=0.999)
        grads = [grad.abs().bfloat16().to(dtype) for grad in make_grads(make_param(48, 64), 10)]
        run_steps(optimizer, p, grads * 60)
        large = optimizer.state[p]['exp_avg_slow'].float().mean().item()
        run_steps(optimizer, p, [grad * 0.125 for grad in grads] * 60)
        means.append((large, optimizer.state[p]['exp_avg_slow'].float().mean().item()))
    assert means[1] == pytest.approx(means[0], rel=0.01)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(48, 48)
        self.table = torch.nn.Embedding(48, 48)


def test_matrix_optimizer_exclude_and_embeddings():
    model = torch.nn.ModuleDict({
        'x_embedder': torch.nn.Linear(48, 48),
        'blocks': torch.nn.ModuleList([Block(), Block()]),
        'out': torch.nn.Linear(48, 48),
        # Shares prefix text with 'out', but not at a dot boundary: must NOT be excluded.
        'output_proj': torch.nn.Linear(48, 48),
    }).to(DEVICE)
    params = dict(model.named_parameters())
    for name, p in params.items():
        p.original_name = name
        p.grad = torch.ones_like(p)

    with pytest.raises(ValueError, match='matrix_optimizer_exclude'):
        get_excluded_matrix_params(list(params.values()), None)

    embeddings = get_embedding_params(model)
    assert {p.original_name for p in embeddings} == {'blocks.0.table.weight', 'blocks.1.table.weight'}

    excluded = get_excluded_matrix_params(list(params.values()), ['x_embedder', 'out'], embeddings)
    groups = split_param_groups([{'params': list(params.values()), 'lr': 0.5}], embeddings, excluded)
    # 3 hidden matrices (blocks.0.proj, blocks.1.proj, output_proj), 2 excluded matrices (x_embedder, out),
    # 7 no-decay params (5 biases + 2 nn.Embedding weights).
    assert [len(group['params']) for group in groups] == [3, 2, 7]
    assert [group.get('weight_decay') for group in groups] == [None, None, 0]
    assert [group.get('use_matrix_method') for group in groups] == [None, False, False]
    assert all(group['lr'] == 0.5 for group in groups)

    optimizer = GenericOptim(groups, dion3=True, weight_decay=0.1)
    optimizer.step()
    uses_matrix_method = [name for name, p in params.items() if 'second_momentum_buffer' in optimizer.state[p]]
    assert uses_matrix_method == ['blocks.0.proj.weight', 'blocks.1.proj.weight', 'output_proj.weight']
    assert all('exp_avg_sq' in optimizer.state[p] for name, p in params.items() if name not in uses_matrix_method)

    # Without matrix methods: split only by weight decay (nn.Embedding still gets weight_decay=0), and without
    # GenericOptim-only options that other optimizers don't accept.
    groups = split_param_groups([{'params': list(params.values())}], embeddings)
    assert [len(group['params']) for group in groups] == [5, 7]
    assert [set(group) for group in groups] == [{'params'}, {'params', 'weight_decay'}]


@pytest.mark.parametrize('method', MATRIX_METHODS)
@pytest.mark.parametrize('second_moment_type', ['ema', 'factored'])
@pytest.mark.parametrize('shape', [(48, 64), (64, 48)], ids=str)
@pytest.mark.parametrize('scaling', ['rms', 'spectral'])
def test_split_fused_matrices(method, second_moment_type, shape, scaling):
    """The same as separate parameters."""
    n = 3
    options = {
        'lr': 1e-2, 'weight_decay': 0.1, 'betas': (0.9, 0.95), 'matrix_lr_scaling': scaling, method: True,
        'second_moment_type': second_moment_type,
    }
    parts = [make_param(*shape, seed=i) for i in range(n)]
    fused = torch.nn.Parameter(torch.cat([p.detach() for p in parts]))
    fused.num_fused_matrices = n
    # The same shape, but not fused: it must not be updated together with the other one.
    other = torch.nn.Parameter(fused.detach().clone())
    before = fused.detach().clone()
    # Of very different sizes, which would change the update if they were treated as one matrix.
    grads = [make_grads(p, 5, seed=10 + i, scale=4.0**i) for i, p in enumerate(parts)]
    optimizers = [GenericOptim(parts, **options), GenericOptim([fused, other], split_fused_matrices=True, **options)]
    for step in range(5):
        for p, g in zip(parts, grads):
            p.grad = g[step].clone()
        fused.grad = torch.cat([g[step] for g in grads])
        other.grad = fused.grad.clone()
        for optimizer in optimizers:
            optimizer.step()
    update = fused.detach() - before
    assert (torch.cat([p.detach() for p in parts]) - fused).norm() < 0.01 * update.norm()
    # Splitting changes little for sinkhorn, which normalizes each row anyway.
    assert (other - fused).norm() > (0.03 if method == 'sinkhorn' else 0.1) * update.norm()


@pytest.mark.parametrize('method', MATRIX_METHODS)
@all_dtypes
def test_fused_matrices_resume(method, dtype):
    """Also with split_fused_matrices changed, which changes the shape of some of the state."""
    def make(split, source):
        p = torch.nn.Parameter(source.detach().clone())
        p.num_fused_matrices = 2
        return p, GenericOptim([p], split_fused_matrices=split, **{method: True})

    p, optimizer = make(True, make_param(96, 64, dtype=dtype))
    grads = make_grads(p, 6)
    run_steps(optimizer, p, grads[:3])
    checkpoint, saved_p = copy.deepcopy(optimizer.state_dict()), p.detach().clone()
    run_steps(optimizer, p, grads[3:])

    resumed_p, resumed = make(True, saved_p)
    resumed.load_state_dict(checkpoint)
    run_steps(resumed, resumed_p, grads[3:])
    assert torch.equal(p, resumed_p)

    changed_p, changed = make(True, saved_p)
    changed.load_state_dict(checkpoint)
    changed.param_groups[0]['split_fused_matrices'] = False  # as train.py --reset_optimizer_params does
    run_steps(changed, changed_p, grads[3:])
    assert changed_p.isfinite().all() and not torch.equal(p, changed_p)


def test_mark_fused_matrices():
    model = torch.nn.ModuleList([Block(), torch.nn.Linear(48, 48)])
    assert mark_fused_matrices(model, {'Block': {'proj.weight': 3}}) == [model[0].proj.weight]
    assert model[0].proj.weight.num_fused_matrices == 3
    assert not hasattr(model[0].table.weight, 'num_fused_matrices') and not hasattr(model[1].weight, 'num_fused_matrices')


def test_param_group_options():
    a, b = make_param(48, 48), make_param(48, 48)
    optimizer = GenericOptim([{'params': [a]}, {'params': [b], 'muon': False}], muon=True)
    a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
    optimizer.step()
    assert 'exp_avg_sq' not in optimizer.state[a]
    assert 'exp_avg_sq' in optimizer.state[b]


@pytest.mark.parametrize('kwargs', [
    {'muon': True, 'sinkhorn': True},
    {'muon': True, 'normuon': True},
    {'adamuon': True, 'second_moment_type': 'none'},
    {'momentum_type': 'sm'},
    {'second_moment_type': 'sn'},
    {'betas': (1.0, 0.999)},
    {'dion2': True, 'dion3': True},
    {'muon': True, 'matrix_lr_scaling': 'spectral_norm'},
    {'muon': True, 'adam_lr_multiplier': -1.0},
    {'dion2': True, 'dion_fraction': 0.0},
    {'dion3': True, 'dion_fraction': 1.5},
    {'dion2': True, 'betas': (0.0, 0.999)},
    {'dion3': True, 'momentum_type': 'none'},
    {'muon': True, 'anvil': True},
    {'anvil': True, 'betas': (0.0, 0.95)},
    {'anvil': True, 'momentum_type': 'none'},
    {'anvil': True, 'anvil_fast_beta': 1.0},
    {'anvil': True, 'anvil_slow_beta': -0.1},
    {'anvil': True, 'anvil_fast_weight': 1.5},
    {'anvil': True, 'anvil_engage_step': -1},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        GenericOptim([make_param(4, 4)], **kwargs)


offload_options = pytest.mark.parametrize('offload', [
    {},
    pytest.param({'cpu_offload': True}, marks=pytest.mark.gpu),
    pytest.param({'kahan_buffer_offload': True}, marks=pytest.mark.gpu),
], ids=['no_offload', 'cpu_offload', 'kahan_buffer_offload'])


def skip_without_gpu(offload):
    if offload and DEVICE.type != 'cuda':
        pytest.skip('needs a GPU')


@all_methods
@all_dtypes
@offload_options
def test_resume(kwargs, dtype, offload):
    """Continuing from a checkpoint gives the same result, with the state placed the same."""
    skip_without_gpu(offload)
    p = make_param(48, 64, dtype=dtype)
    optimizer = GenericOptim([p], **kwargs, **offload)
    grads = make_grads(p, 6)
    run_steps(optimizer, p, grads[:3])

    resumed_p = torch.nn.Parameter(p.detach().clone())
    resumed = GenericOptim([resumed_p], **kwargs, **offload)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))

    def placement(state):
        return {k: (v.device, v.dtype) for k, v in state.items() if torch.is_tensor(v)}

    assert placement(resumed.state[resumed_p]) == placement(optimizer.state[p])
    run_steps(optimizer, p, grads[3:])
    run_steps(resumed, resumed_p, grads[3:])
    assert torch.equal(p, resumed_p)


@all_methods
@all_dtypes
@offload_options
def test_offload_does_not_change_the_result(kwargs, dtype, offload):
    skip_without_gpu(offload)
    p, offloaded_p = make_param(48, 64, dtype=dtype), make_param(48, 64, dtype=dtype)
    optimizer = GenericOptim([offloaded_p], **kwargs, **offload)
    grads = make_grads(p, 3)
    run_steps(GenericOptim([p], **kwargs), p, grads)
    run_steps(optimizer, offloaded_p, grads)
    assert torch.equal(p, offloaded_p)
    state = optimizer.state[offloaded_p]
    if offload.get('cpu_offload') and 'exp_avg' in state:
        assert state['exp_avg'].device.type == 'cpu'
    if offload.get('cpu_offload') and 'exp_avg_slow' in state:
        assert state['exp_avg_slow'].device.type == 'cpu'
    if offload and dtype == torch.bfloat16:
        assert state['shift'].device.type == 'cpu'


def test_resume_from_checkpoint_without_newer_options():
    p = make_param(48, 64)
    optimizer = GenericOptim([p])
    run_steps(optimizer, p, make_grads(p, 1))
    state_dict = copy.deepcopy(optimizer.state_dict())
    del state_dict['param_groups'][0]['sinkhorn']
    state_dict['param_groups'][0]['correct_dim'] = False  # an option that was removed
    optimizer.load_state_dict(state_dict)
    run_steps(optimizer, p, make_grads(p, 1))


class SingleRankGrid:
    is_pipe_parallel = False
    pp_group = None


@pytest.mark.parametrize('bad_value', [float('inf'), float('-inf'), float('nan')])
@pytest.mark.parametrize('max_norm', [0.0, 1.0])
def test_invalid_gradient_skips_only_its_parameter(bad_value, max_norm):
    params = [make_param(8, 8, seed=i) for i in range(3)]
    before = [p.detach().clone() for p in params]
    optimizer = GenericOptim(params, skip_invalid_grads=True)
    for p in params:
        p.grad = torch.ones_like(p)
    params[0].grad[0, 0] = bad_value

    norm = clip_grad_norm_(params, max_norm, SingleRankGrid(), DEVICE, ignore_invalid=True)
    assert norm == pytest.approx(128**0.5)  # of the two valid gradients
    if max_norm > 0:
        clipped = torch.stack([p.grad for p in params[1:]]).norm().item()
        assert clipped == pytest.approx(max_norm, rel=1e-4)

    optimizer.step()
    assert torch.equal(params[0], before[0])
    assert not torch.equal(params[1], before[1]) and not torch.equal(params[2], before[2])
