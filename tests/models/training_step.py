"""Model-agnostic helper: one training forward + backward pass without a TrainEngine."""

import contextlib

import torch

from optimizers.param_groups import get_embedding_params, get_excluded_matrix_params, matches_prefix
from utils.pipeline import (
    _backward_with_received_grads, _encode_tensor_header, scale_gradient, split_pipeline_batch,
)

# The activation checkpointing modes train.py offers: activation_checkpointing = true (optionally with
# reentrant_activation_checkpointing = true) and 'unsloth'. For utils.pipeline.get_activation_checkpoint_func.
CHECKPOINT_CONFIGS = {
    'non_reentrant': {'activation_checkpointing': True, 'reentrant_activation_checkpointing': False},
    'reentrant': {'activation_checkpointing': True, 'reentrant_activation_checkpointing': True},
    'unsloth': {'activation_checkpointing': 'unsloth', 'reentrant_activation_checkpointing': True},
}
# (adapter, mode) to test. The reentrant ones (unsloth is too) give a layer gradients only if an input of it requires
# grad, which is least likely with a LoRA: most parameters are frozen.
CHECKPOINTING_CASES = [('full', 'non_reentrant'), ('lora', 'reentrant'), ('lora', 'unsloth')]


def _check_layer_output(i, layer, output):
    # Pipeline parallelism sends these tuples between GPUs, so they may only contain tensors.
    assert isinstance(output, tuple), f'layer {i} ({type(layer).__name__}) returned {type(output).__name__}, expected a tuple of tensors'
    for j, x in enumerate(output):
        assert torch.is_tensor(x), f'layer {i} ({type(layer).__name__}) output[{j}] is {type(x).__name__}, expected a tensor'
        # NCCL sends only GPU tensors.
        assert x.device.type == 'cuda', f'layer {i} ({type(layer).__name__}) output[{j}] is on {x.device}, expected the GPU'


def _prepare_micro_batch(model, batch):
    # model.prepare_inputs(), then utils.pipeline.split_pipeline_batch() (which turns None into empty tensors), and
    # a gradient scale at the end of the label, as utils.dataloader.TrainerDataLoader does.
    features, label = split_pipeline_batch(model.prepare_inputs(batch), 1)[0]
    return features, (*label, torch.ones(1))


def _load_micro_batch(micro_batch, device, checkpointing=False):
    # As utils.pipeline._load_micro_batch does. With activation checkpointing, it also makes the first stage's
    # floating-point inputs require grad.
    features, label = micro_batch
    x = tuple(t.clone().detach().to(device).requires_grad_(checkpointing and t.is_floating_point()) for t in features)
    label = tuple(t.to(device).detach() for t in label)
    return x, label


def _range_call(layer):
    # How StageModule.forward calls a layer when activation checkpointing is on:
    # with the tuple unpacked into arguments and a single argument unwrapped.
    def call(*inputs):
        return layer(inputs[0] if len(inputs) == 1 else inputs)
    return call


def run_training_step(model, batch, device='cuda', checkpoint_func=None):
    """Run one forward and backward pass the way a single-stage TrainEngine does.

    batch is a collated batch dict, as the dataset produces it (the same thing prepare_inputs gets during
    training). The model's diffusion model must already be built and on `device`.

    Follows the real path: prepare_inputs and micro-batch loading, then each layer of model.to_layers() in order,
    then model.get_loss_fn(), then backward(). Every intermediate layer output is checked to be a tuple of tensors,
    and the final output must have the target's shape. Returns the loss.

    See run_micro_batch for checkpoint_func.
    """
    return run_micro_batch(model, _prepare_micro_batch(model, batch), device=device, checkpoint_func=checkpoint_func)


@torch.no_grad()
def run_forward(model, batch, device='cuda'):
    """The forward pass of run_training_step, without loss or backward. Returns (output, label)."""
    x, label = _load_micro_batch(_prepare_micro_batch(model, batch), device)
    for layer in model.to_layers():
        x = layer(x)
    return x, label


@contextlib.contextmanager
def autocast_to_float32():
    """Make every torch.autocast on the GPU cast to float32. Layers' forward() methods are decorated with
    torch.autocast(dtype=AUTOCAST_DTYPE), which captured bfloat16 at import, so their autocast dtype can only be changed
    as they enter it. For tests that compare two predictions: convert the diffusion model and the inputs to float32 too,
    so that rounding, which depends on the GPU (it selects different kernels), is far below any real difference."""
    enter = torch.autocast.__enter__

    def enter_float32(self):
        result = enter(self)
        # torch.autocast.__exit__ restores the dtype from before __enter__.
        torch.set_autocast_dtype('cuda', torch.float32)
        return result

    torch.autocast.__enter__ = enter_float32
    try:
        yield
    finally:
        torch.autocast.__enter__ = enter


def run_micro_batch(model, micro_batch, device='cuda', checkpoint_func=None):
    """run_training_step on a micro-batch that has been through prepare_inputs already: a (features, label) pair of
    tuples of tensors, as utils.dataloader.TrainerDataLoader yields them.

    With checkpoint_func (utils.pipeline.get_activation_checkpoint_func(config)), layers run the way StageModule
    runs them with activation checkpointing: those whose class name is in model.checkpointable_layers under
    checkpoint_func, the others directly. At least one layer must be checkpointed; otherwise checkpointable_layers
    names no layer class and checkpointing silently does nothing.
    """
    x, label = _load_micro_batch(micro_batch, device, checkpointing=checkpoint_func is not None)

    layers = model.to_layers()
    num_checkpointed = 0
    for i, layer in enumerate(layers):
        if checkpoint_func is None:
            x = layer(x)
        else:
            if not isinstance(x, tuple):
                x = (x,)
            if type(layer).__name__ in model.checkpointable_layers:
                x = checkpoint_func(_range_call(layer), *x)
                num_checkpointed += 1
            else:
                x = _range_call(layer)(*x)
        if i < len(layers) - 1:
            _check_layer_output(i, layer, x)
    if checkpoint_func is not None:
        layer_classes = sorted({type(layer).__name__ for layer in layers})
        assert num_checkpointed > 0, (
            f'checkpointable_layers {model.checkpointable_layers} matches none of the layer classes {layer_classes}')

    output = x
    target = label[0]
    # The prediction, or a tuple starting with it, with more for the loss function (SDXL: the timesteps).
    prediction = output[0] if isinstance(output, tuple) else output
    assert torch.is_tensor(prediction), f'final layer returned {type(prediction).__name__}, expected a tensor'
    assert prediction.shape == target.shape, f'model output shape {tuple(prediction.shape)} != target shape {tuple(target.shape)}'

    loss = scale_gradient(model.get_loss_fn())(output, label)
    loss.backward()
    return loss


def _take_gradients(params):
    grads = [p.grad for p in params]
    for p in params:
        p.grad = None
    return grads


def check_pipeline_stage_boundaries(model, batch, device='cuda'):
    """Check that training works with a pipeline stage boundary between any two layers of model.to_layers().

    Needs only one GPU. For each possible boundary, does what utils.pipeline.TrainEngine does with a stage on each side
    of it: the layers before it run, the layers after it run on fresh copies of the tensors sent (which require grad if
    the sent ones do), then loss and backward, and then backward through the first layers with the gradients that come
    back. The parameters' gradients must be the same as without a boundary.

    A tensor sent may get no gradient, e.g. because the later layers only pass it along: TrainEngine then sends none
    back for it. Leaves no gradients on the model's parameters.
    """
    x, label = _load_micro_batch(_prepare_micro_batch(model, batch), device)
    layers = model.to_layers()
    loss_fn = scale_gradient(model.get_loss_fn())
    modules = torch.nn.ModuleList(layer for layer in layers if isinstance(layer, torch.nn.Module))
    params = [p for p in modules.parameters() if p.requires_grad]

    def run(layers, x):
        for layer in layers:
            x = layer(x)
        return x

    _take_gradients(params)
    loss_fn(run(layers, x), label).backward()
    expected = _take_gradients(params)
    global_norm = torch.stack([g.float().norm() for g in expected if g is not None]).norm().item()
    assert global_norm > 0, 'all grads are zero'

    for k in range(1, len(layers)):
        where = f'boundary between layer {k - 1} ({type(layers[k - 1]).__name__}) and layer {k} ({type(layers[k]).__name__})'
        sent = run(layers[:k], x)
        _check_layer_output(k - 1, layers[k - 1], sent)
        _encode_tensor_header(sent, device)  # raises for a dtype that can't be sent

        received = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in sent)
        loss_fn(run(layers[k:], received), label).backward()
        returned = [t.grad for t in received if t.requires_grad]
        assert any(g is not None for g in returned), f'{where}: no gradient to send back'
        _backward_with_received_grads(sent, [int(g is not None) for g in returned], [g for g in returned if g is not None])

        for i, (g, e) in enumerate(zip(_take_gradients(params), expected, strict=True)):
            assert (g is None) == (e is None), f'{where}: parameter {i} has a gradient only {"without" if g is None else "with"} the boundary'
            if g is not None:
                # Not exactly equal: some kernels' backward isn't deterministic, and bfloat16 gradients are summed in
                # another order. Gradients that nearly cancel out (SDXL has some) are all rounding error, even between
                # two runs without a boundary, so the tolerance can't only be relative to each gradient's own norm.
                error, norm = (g.float() - e.float()).norm().item(), e.float().norm().item()
                assert error <= 0.05 * norm + 0.01 * global_norm, f'{where}: parameter {i} has another gradient, off by {error:.2e} (norm {norm:.2e})'


def check_matrix_optimizer_params(model, roots, allow_unmatched=()):
    """Check which matrices Muon and similar optimizers exclude (optimizers/param_groups.py).

    roots: the diffusion model (or a sequence of trained top-level modules, e.g. UNet + text encoders).
    allow_unmatched: prefixes in model.matrix_optimizer_exclude that only exist in other variants of this model class.
    """
    assert model.matrix_optimizer_exclude is not None, f'{type(model).__name__} must define matrix_optimizer_exclude'
    roots = (roots,) if isinstance(roots, torch.nn.Module) else tuple(roots)
    params = [p for root in roots for p in root.parameters()]
    assert all(hasattr(p, 'original_name') for p in params)

    embeddings = set().union(*(get_embedding_params(root) for root in roots))
    # train.py looks for nn.Embedding in the pipeline's layers instead.
    layers = torch.nn.ModuleList(layer for layer in model.to_layers() if isinstance(layer, torch.nn.Module))
    assert get_embedding_params(layers) >= embeddings

    names = [p.original_name for p in params]
    unmatched = [
        prefix for prefix in model.matrix_optimizer_exclude
        if prefix not in allow_unmatched and not any(matches_prefix(name, (prefix,)) for name in names)
    ]
    assert not unmatched, f'matrix_optimizer_exclude entries matched no parameters: {unmatched}'

    excluded = get_excluded_matrix_params(params, model.matrix_optimizer_exclude, embeddings)
    included_names = [p.original_name for p in params if p.ndim >= 2 and p not in excluded]
    assert len(included_names) > 0
    excluded_names = [p.original_name for p in params if p.ndim >= 2 and p in excluded]
    # The projections of the latents and of the output, at least.
    assert len(excluded_names) >= 2
    return excluded_names


def check_gradients(params, unused=()):
    """Check that a backward pass reached every trainable parameter.

    A missing grad means part of the graph was detached, or the parameter isn't actually used. Individual grads
    may legitimately be all zero on the first step (zero-initialized adaLN gates, LoRA B matrices), so only
    require that some grad is nonzero. unused: names of parameters the model knowingly never uses in training;
    these must get no grad.
    """
    trainable = [(name, p) for name, p in params if p.requires_grad]
    assert len(trainable) > 0, 'no trainable parameters'
    used_now = [name for name, p in trainable if name in unused and p.grad is not None]
    assert not used_now, f'parameters listed as unused got a grad: {used_now}'
    trainable = [(name, p) for name, p in trainable if name not in unused]
    missing = [name for name, p in trainable if p.grad is None]
    assert not missing, f'{len(missing)}/{len(trainable)} trainable params got no grad, e.g. {missing[:5]}'
    nonfinite = [name for name, p in trainable if not torch.isfinite(p.grad).all()]
    assert not nonfinite, f'non-finite grads in {nonfinite[:5]}'
    assert any(p.grad.count_nonzero() > 0 for _, p in trainable), 'all grads are zero'
