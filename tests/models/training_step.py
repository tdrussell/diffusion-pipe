"""Model-agnostic helper: one training forward + backward pass without DeepSpeed."""

import torch

from utils.pipeline import split_pipeline_batch


def _check_layer_output(i, layer, output):
    # Pipeline parallelism sends these tuples between GPUs, so they may only contain tensors.
    assert isinstance(output, tuple), f'layer {i} ({type(layer).__name__}) returned {type(output).__name__}, expected a tuple of tensors'
    for j, x in enumerate(output):
        assert torch.is_tensor(x), f'layer {i} ({type(layer).__name__}) output[{j}] is {type(x).__name__}, expected a tensor'


def _load_micro_batch(model, batch, device):
    # model.prepare_inputs(), then utils.pipeline.split_pipeline_batch() (which turns None into empty tensors), then the
    # clone/detach/move PipelineEngine._exec_load_micro_batch does.
    features, label = split_pipeline_batch(model.prepare_inputs(batch), 1)[0]
    x = tuple(t.clone().detach().to(device) for t in features)
    label = tuple(t.to(device).detach() for t in label)
    return x, label


def run_training_step(model, batch, device='cuda'):
    """Run one forward and backward pass the way a single-stage DeepSpeed pipeline does.

    batch is a collated batch dict, as produced by utils.dataset.Dataset (the same thing prepare_inputs gets
    during training). The model's diffusion model must already be built and on `device`.

    Follows the real path: prepare_inputs and micro-batch loading, then each layer of model.to_layers() in order,
    then model.get_loss_fn(), then backward(). Every intermediate layer output is checked to be a tuple of tensors,
    and the final output must have the target's shape. Returns the loss.
    """
    x, label = _load_micro_batch(model, batch, device)

    layers = model.to_layers()
    for i, layer in enumerate(layers):
        x = layer(x)
        if i < len(layers) - 1:
            _check_layer_output(i, layer, x)

    output = x
    target = label[0]
    assert torch.is_tensor(output), f'final layer returned {type(output).__name__}, expected a tensor'
    assert output.shape == target.shape, f'model output shape {tuple(output.shape)} != target shape {tuple(target.shape)}'

    loss = model.get_loss_fn()(output, label)
    loss.backward()
    return loss


def check_pipeline_stage_boundaries(model, batch, device='cuda'):
    """Check that training works with a pipeline stage boundary between any two layers of model.to_layers().

    Needs only one GPU. For each possible boundary, runs the layers before it, hands their output to the layers
    after it the way DeepSpeed's pipeline engine does between stages (as fresh tensors, floating-point ones
    requiring grad), then runs the loss and backward. DeepSpeed needs, at every boundary:
    - every floating-point tensor sent requires grad: the sending stage calls autograd.backward() on them with
      the gradients it gets back;
    - every floating-point tensor received gets a gradient: _exec_send_grads asserts this. A tensor that later
      layers pass along but never use fails this.
    Leaves gradients on the model's parameters.
    """
    x, label = _load_micro_batch(model, batch, device)
    layers = model.to_layers()
    loss_fn = model.get_loss_fn()
    problems = []
    for k in range(1, len(layers)):
        sent = x
        for layer in layers[:k]:
            sent = layer(sent)
        _check_layer_output(k - 1, layers[k - 1], sent)
        where = f'between layer {k - 1} ({type(layers[k - 1]).__name__}) and layer {k} ({type(layers[k]).__name__})'

        not_requiring_grad = [j for j, t in enumerate(sent) if t.is_floating_point() and not t.requires_grad]
        if not_requiring_grad:
            problems.append(f'{where}: sent floating-point tensors {not_requiring_grad} do not require grad')

        received = tuple(t.detach().clone().requires_grad_(t.is_floating_point()) for t in sent)
        output = received
        for layer in layers[k:]:
            output = layer(output)
        loss_fn(output, label).backward()
        without_grad = [j for j, t in enumerate(received) if t.is_floating_point() and t.grad is None]
        if without_grad:
            problems.append(f'{where}: received floating-point tensors {without_grad} get no gradient')

    assert not problems, 'pipeline parallelism would fail:\n' + '\n'.join(problems)


def check_gradients(params):
    """Check that a backward pass reached every trainable parameter.

    A missing grad means part of the graph was detached, or the parameter isn't actually used. Individual grads
    may legitimately be all zero on the first step (zero-initialized adaLN gates, LoRA B matrices), so only
    require that some grad is nonzero.
    """
    trainable = [(name, p) for name, p in params if p.requires_grad]
    assert len(trainable) > 0, 'no trainable parameters'
    missing = [name for name, p in trainable if p.grad is None]
    assert not missing, f'{len(missing)}/{len(trainable)} trainable params got no grad, e.g. {missing[:5]}'
    nonfinite = [name for name, p in trainable if not torch.isfinite(p.grad).all()]
    assert not nonfinite, f'non-finite grads in {nonfinite[:5]}'
    assert any(p.grad.count_nonzero() > 0 for _, p in trainable), 'all grads are zero'
