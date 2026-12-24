"""Matrix transforms that GenericOptim turns momentum into an update direction with.

None of these modify their inputs: the input is often the optimizer's momentum buffer itself.
"""

import math

import torch


NS_STEPS = 5
SINKHORN_ITERATIONS = 5

# Computed for num_iters=5, safety_factor=2e-2, cushion=2
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)
]


# Taken from https://github.com/KellerJordan/Muon
@torch.compile(dynamic=True, fullgraph=True)
def zeropower_via_newtonschulz5(G: torch.Tensor) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2 # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(NS_STEPS):
        A = X @ X.mT
        B = b * A + c * A @ A # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


@torch.compile(dynamic=True, fullgraph=True)
def polar_express(G: torch.Tensor) -> torch.Tensor:
    """
    Polar Express Sign Method: https://arxiv.org/pdf/2505.16932
    by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.
    """
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * (1 + 2e-2) + 1e-6)

    # Allocate buffers
    X = X.contiguous()
    C = torch.empty_like(X)

    aX_plus_BX = torch.baddbmm if X.ndim > 2 else torch.addmm
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = X @ X.mT
        B = b * A + c * A @ A
        aX_plus_BX(X, B, X, beta=a, out=C)  # C = a * X + B @ X
        X, C = C, X  # Swap references to avoid unnecessary copies

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def normuon_scale(update: torch.Tensor, second_moment: torch.Tensor, red_dim: int) -> torch.Tensor:
    """NorMuon variance reduction: divide each row (or column) of the orthogonalized update by the root of its second
    moment, then rescale so that the norm of the whole matrix doesn't change.

    `second_moment` holds the running mean of update**2 along red_dim, already including this update.
    """
    scaled = update * second_moment.clamp_min(1e-10).rsqrt()
    norm = update.norm(dim=(-2, -1), keepdim=True)
    scaled_norm = scaled.norm(dim=(-2, -1), keepdim=True)
    return scaled.mul_(norm / scaled_norm.clamp_min(1e-10))


# SinkGD, adapted from https://github.com/Koratahiu/Advanced_Optimizers
@torch.compile(dynamic=True, fullgraph=True)
def sr_sinkhorn(update: torch.Tensor) -> torch.Tensor:
    """
    Applies Square-Root Sinkhorn (SR-Sinkhorn) multi-normalization.
    As described in 'Gradient Multi-Normalization for Efficient LLM Training'.

    This technique normalizes a 2D matrix alternatively by its row-wise L2 norm
    and column-wise L2 norm, driving it toward a fixed point that uniformly
    distributes update magnitudes. Dimensions after the first are flattened. The result is float32, with an RMS of 1.
    """
    # copy=True: the steps below are in-place, and .float() returns a float32 input itself.
    X = update.to(torch.float32, copy=True).reshape(update.shape[0], -1)
    m, n = X.shape

    # Dynamically determine the order of normalization based on aspect ratio
    # Normalizing the longer dimension first aids stability.
    dim = 0 if m > n else 1

    for _ in range(SINKHORN_ITERATIONS):
        for d in (dim, 1 - dim):
            size = X.shape[d]
            # Stability floor: equivalent to a single-element vector norm lower bound
            norm = X.norm(p=2, dim=d, keepdim=True).clamp_min(1 / math.sqrt(size))
            X.mul_(math.sqrt(size) / norm)

    return X.view(update.shape)
