"""Tests for optimizers/generic_optim.py and optimizers/matrix_transforms.py, on small random matrices.

They run on the GPU if there is one, otherwise on the CPU. The offloading tests need a GPU.
"""

import copy

import pytest
import torch

from optimizers.generic_optim import MATRIX_METHODS, GenericOptim, stochastic_round_to_bfloat16
from optimizers.matrix_transforms import polar_express, sr_sinkhorn, zeropower_via_newtonschulz5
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
    'automagic': {'automagic': True},
    'automagic_no_momentum': {'automagic': True, 'betas': (0.0, 0.999)},
    'automagic_muon': {'automagic': True, 'muon': True},
}
all_methods = pytest.mark.parametrize('kwargs', METHODS.values(), ids=METHODS.keys())
all_dtypes = pytest.mark.parametrize('dtype', DTYPES, ids=['float32', 'bfloat16'])


@pytest.fixture(autouse=True)
def allow_recompiles():
    # The matrix transforms are compiled, and the tests call them with many more kinds of input than one training run.
    with torch._dynamo.config.patch(recompile_limit=100):
        yield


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
@pytest.mark.parametrize('shape', [(48, 64), (64, 48), (3, 40, 64), (8, 64), (64,), (16, 8, 3, 3), (4, 4, 32, 40)], ids=str)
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
    expected = torch.zeros_like(p)
    for grad in grads:
        expected.mul_(0.9).add_(grad, alpha=1.0 - 0.9)
    assert torch.equal(optimizer.state[p]['exp_avg'], expected)


@pytest.mark.parametrize('transform', [zeropower_via_newtonschulz5, polar_express, sr_sinkhorn])
@all_dtypes
def test_matrix_transforms_keep_their_input(transform, dtype):
    x = make_param(48, 64, dtype=dtype).detach()
    before = x.clone()
    transform(x)
    assert torch.equal(x, before)


@pytest.mark.parametrize('transform', [zeropower_via_newtonschulz5, polar_express])
@pytest.mark.parametrize('shape', [(32, 256), (256, 32)], ids=str)
def test_orthogonalization(transform, shape):
    singular_values = torch.linalg.svdvals(transform(make_param(*shape).detach()).float())
    assert singular_values.min() > 0.6 and singular_values.max() < 1.3


def test_sinkhorn_normalizes_rows_and_columns():
    x = sr_sinkhorn(make_param(48, 64).detach() * 0.01)
    torch.testing.assert_close(x.pow(2).mean(dim=0), torch.ones(64, device=DEVICE), rtol=0.02, atol=0)
    torch.testing.assert_close(x.pow(2).mean(dim=1), torch.ones(48, device=DEVICE), rtol=0.02, atol=0)


@pytest.mark.parametrize('kwargs, state_key', [
    ({}, 'exp_avg_sq'),
    ({'second_moment_type': 'factored'}, 'exp_avg_sq_row'),
    ({'second_moment_type': 'factored'}, 'exp_avg_sq_col'),
    ({'adamuon': True}, 'exp_avg_sq'),
    ({'normuon': True}, 'second_momentum_buffer'),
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
    generator = torch.Generator(DEVICE).manual_seed(0)
    # A quarter of the way between two neighboring bfloat16 numbers.
    low, high = 1.0, 1.0 + 2**-7
    x = torch.full((100_000,), low + 2**-9, device=DEVICE)
    for sign in (1, -1):
        rounded = stochastic_round_to_bfloat16(sign * x, generator)
        assert rounded.dtype == torch.bfloat16
        assert set((sign * rounded).tolist()) == {low, high}
        assert ((sign * rounded) == high).float().mean().item() == pytest.approx(0.25, abs=0.01)
    exact = make_param(100, 100, dtype=torch.bfloat16).detach()
    exact[0, 0] = 0.0
    assert torch.equal(stochastic_round_to_bfloat16(exact.float(), generator), exact)


@pytest.mark.parametrize('kwargs', [{}, {'adamuon': True}, {'automagic': True}], ids=str)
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
    run_steps(GenericOptim([p], lr=1.0, **{method: True}), p, make_grads(p, 1))
    assert rms(p - before) == pytest.approx(0.2, rel=0.2)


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
