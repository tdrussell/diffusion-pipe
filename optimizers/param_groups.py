"""Splits a model's param groups by weight decay and, for GenericOptim, by whether to use its matrix methods (Muon etc.)."""

from torch import nn


def get_embedding_params(root):
    """Parameters directly owned by nn.Embedding modules in root.

    They always get zero weight decay and never use GenericOptim's matrix methods (Muon, Dion etc.).
    """
    params = set()
    for module in root.modules():
        if isinstance(module, nn.Embedding):
            params.update(module.parameters(recurse=False))
    return params


def matches_prefix(name, prefixes):
    """Whether dot-separated parameter name equals one of prefixes or is inside it."""
    return any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes)


def get_excluded_matrix_params(parameters, exclude_prefixes, embedding_params=()):
    """Parameters that GenericOptim's matrix methods (Muon, Dion etc.) must not update; they use Adam instead.

    Matrix methods aren't for matrices that map from or to something with a fixed meaning instead of hidden features:
    embeddings, input / output projections, timestep / guidance embedders, and output-head / shared modulations.
    Every model must specify exclude_prefixes (dot-separated prefixes in p.original_name; [] if there are none);
    nn.Embedding parameters (embedding_params) are always excluded too.
    """
    if exclude_prefixes is None:
        raise ValueError('Model must define matrix_optimizer_exclude to use a matrix optimizer method')
    excluded = set(embedding_params)
    for p in parameters:
        if matches_prefix(p.original_name, exclude_prefixes):
            excluded.add(p)
    return excluded


def mark_fused_matrices(root, fused_matrices):
    """Set num_fused_matrices, which GenericOptim's split_fused_matrices uses, on the parameters of root that are several
    matrices in one, and return them.

    Such a matrix is the weight of a Linear whose output is split into parts with different roles, like Q, K and V, to do it
    with one matrix multiplication. Orthogonalized as a whole, the parts affect each other's updates.

    fused_matrices: {module class name: {parameter name in the module: number of equal parts of the output}}
    """
    marked = []
    for module in root.modules():
        for name, p in module.named_parameters():
            if num_fused := fused_matrices.get(module.__class__.__name__, {}).get(name):
                assert p.ndim == 2 and p.shape[0] % num_fused == 0, (name, p.shape, num_fused)
                p.num_fused_matrices = num_fused
                marked.append(p)
    return marked


def split_param_groups(param_groups, no_decay_params=(), no_matrix_params=None):
    """Split each group into up to three, leaving out empty ones: with weight decay, with weight decay but without matrix
    methods, and without either.

    no_decay_params: parameters that get weight_decay=0 (in addition to all 1D parameters), e.g. nn.Embedding weights.
    no_matrix_params: parameters that must not use GenericOptim's matrix methods. None: no such method is enabled, so split
    only by weight decay.
    """
    result = []
    for group in param_groups:
        options = {k: v for k, v in group.items() if k != 'params'}
        decay, decay_no_matrix, no_decay = [], [], []
        for p in group['params']:
            if p.ndim == 1 or p in no_decay_params:
                no_decay.append(p)
            elif no_matrix_params is not None and p in no_matrix_params:
                decay_no_matrix.append(p)
            else:
                decay.append(p)
        no_matrix = {} if no_matrix_params is None else {'use_matrix_method': False}
        for params, extra in [(decay, {}), (decay_no_matrix, no_matrix), (no_decay, {'weight_decay': 0} | no_matrix)]:
            if params:
                result.append(options | {'params': params} | extra)
    return result
