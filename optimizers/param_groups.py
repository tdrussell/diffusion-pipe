"""Splits a model's param groups by weight decay and, for GenericOptim, by whether to use its matrix methods (Muon etc.)."""

from torch import nn


def get_block_params(root, block_classes):
    """The parameters inside root's modules of these classes (by name), except those of embeddings.

    These are the ones that Muon and similar methods are for. They aren't for matrices that map from or to something with a
    fixed meaning instead of hidden features: embeddings, and the projections of the latents, text embeddings and timestep
    into the model, and of its output. Those have the same shape as any other matrix, but are outside of the blocks. So this
    selects what is inside, instead of listing the exceptions, where a forgotten one would go unnoticed.
    """
    params = set()
    for module in root.modules():
        if module.__class__.__name__ in block_classes:
            for submodule in module.modules():
                if not isinstance(submodule, nn.Embedding):
                    params.update(submodule.parameters(recurse=False))
    return params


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


def split_param_groups(param_groups, matrix_method_params=None):
    """Split each group into up to three, leaving out empty ones: with weight decay, with weight decay but without matrix
    methods, and without either.

    matrix_method_params: the parameters that may use GenericOptim's matrix methods. None: no such method is enabled, so split
    only by weight decay.
    """
    result = []
    for group in param_groups:
        options = {k: v for k, v in group.items() if k != 'params'}
        decay, decay_no_matrix, no_decay = [], [], []
        for p in group['params']:
            if p.ndim == 1 or p.original_name.startswith('llm_adapter.embed'):
                no_decay.append(p)
            elif matrix_method_params is None or p in matrix_method_params:
                decay.append(p)
            else:
                decay_no_matrix.append(p)
        no_matrix = {} if matrix_method_params is None else {'use_matrix_method': False}
        for params, extra in [(decay, {}), (decay_no_matrix, no_matrix), (no_decay, {'weight_decay': 0} | no_matrix)]:
            if params:
                result.append(options | {'params': params} | extra)
    return result
