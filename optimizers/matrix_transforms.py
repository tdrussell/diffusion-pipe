"""Matrix transforms that GenericOptim turns momentum into an update direction with.

They all work on batches of matrices, (batch, rows, cols): with many small matrices of the same shape (LoRAs), that is many
times faster than one by one. None of them modify their input.
"""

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

# Six quintic spectral maps from ANVIL (modded-nanogpt PR #360).
ANVIL_COEFFS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
]


def zeropower_via_newtonschulz5(G: torch.Tensor) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.

    Taken from https://github.com/KellerJordan/Muon
    """
    return _odd_polynomial_iteration(G, 1.0, 1e-7, [(3.4445, -4.7750, 2.0315)] * NS_STEPS)


def polar_express(G: torch.Tensor) -> torch.Tensor:
    """
    Polar Express Sign Method: https://arxiv.org/pdf/2505.16932
    by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.
    """
    return _odd_polynomial_iteration(G, 1 + 2e-2, 1e-6, POLAR_EXPRESS_COEFFS)


def anvil_orthogonalize(G: torch.Tensor) -> torch.Tensor:
    """Six-step quintic orthogonalization from ANVIL (modded-nanogpt PR #360)."""
    # ANVIL_COEFFS diverges just above 1 / 1.05 (~0.9524), so 1.07 adds margin for bfloat16 rounding on rank-1 matrices.
    return _odd_polynomial_iteration(G, 1.07, 1e-6, ANVIL_COEFFS)


def _odd_polynomial_iteration(G, safety_factor, eps, coeffs):
    """Apply X = a X + b (X X^T) X + c (X X^T)^2 X for each (a, b, c), in bfloat16."""
    # Ensure spectral norm is at most 1
    norm = torch.linalg.vector_norm(G, dim=(-2, -1), keepdim=True, dtype=torch.float32)
    X = G.bfloat16() / (norm * safety_factor + eps).bfloat16()
    tall = X.size(-2) > X.size(-1)
    out = torch.empty_like(X)
    for a, b, c in coeffs:
        # The same polynomial with X^T X on the right, if that is the smaller one.
        A = torch.bmm(X.mT, X) if tall else torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)  # b A + c A^2
        torch.baddbmm(X, *((X, B) if tall else (B, X)), beta=a, out=out)
        X, out = out, X
    return X


def normuon_scale(update: torch.Tensor, second_moment: torch.Tensor) -> torch.Tensor:
    """NorMuon variance reduction: divide each row (or column) of the orthogonalized update by the root of its second
    moment, then rescale so that the norm of the whole matrix doesn't change.

    `second_moment` holds the running mean of update**2 of each row or column, already including this update.
    """
    scaled = update * second_moment.clamp_min(1e-10).rsqrt()
    norm = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
    scaled_norm = torch.linalg.vector_norm(scaled, dim=(-2, -1), keepdim=True)
    return scaled.mul_(norm / scaled_norm.clamp_min(1e-10))


def sr_sinkhorn(update: torch.Tensor) -> torch.Tensor:
    """
    Applies Square-Root Sinkhorn (SR-Sinkhorn) multi-normalization.
    As described in 'Gradient Multi-Normalization for Efficient LLM Training'.

    This technique normalizes a 2D matrix alternatively by its row-wise L2 norm
    and column-wise L2 norm, driving it toward a fixed point that uniformly
    distributes update magnitudes. The result is float32, with an RMS of 1.

    The first version was adapted from https://github.com/Koratahiu/Advanced_Optimizers. This one doesn't have its lower bound
    on the norms, which left matrices with tiny gradients less normalized. And instead of rescaling the matrix in each
    iteration, it keeps track of one (squared) scale per row and column: the squared norms of the rescaled matrix are
    matrix-vector products with the squared matrix.
    """
    m, n = update.shape[-2:]
    # Gradients can be so small that their squares underflow, so make the largest element 1. The result doesn't depend on it.
    largest = torch.linalg.vector_norm(update, ord=float('inf'), dim=(-2, -1), keepdim=True, dtype=torch.float32)
    X = update / largest.clamp_min_(torch.finfo(torch.float32).tiny)
    X_sq = X.square()
    row_scale_sq = X.new_ones(X.shape[0], m, 1)
    col_scale_sq = X.new_ones(X.shape[0], n, 1)

    def rescale_(scale_sq, X_sq, other_scale_sq, size):
        # Bring norms to sqrt(size). The upper limit is for rows and columns of zeros, whose scale would be infinite.
        torch.bmm(X_sq, other_scale_sq, out=scale_sq)
        scale_sq.reciprocal_().mul_(size).clamp_max_(1e36)

    for _ in range(SINKHORN_ITERATIONS):
        # Normalizing the longer dimension first aids stability.
        for rows in ((False, True) if m > n else (True, False)):
            if rows:
                rescale_(row_scale_sq, X_sq, col_scale_sq, n)
            else:
                rescale_(col_scale_sq, X_sq.mT, row_scale_sq, m)

    return X.mul_(row_scale_sq.sqrt_()).mul_(col_scale_sq.sqrt_().mT)
