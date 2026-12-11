"""Model-agnostic helper: one training forward + backward pass without DeepSpeed."""

import torch

from utils.dataset import split_batch


def _check_layer_output(i, layer, output):
    # Pipeline parallelism sends these tuples between GPUs, so they may only contain tensors.
    assert isinstance(output, tuple), f'layer {i} ({type(layer).__name__}) returned {type(output).__name__}, expected a tuple of tensors'
    for j, x in enumerate(output):
        assert torch.is_tensor(x), f'layer {i} ({type(layer).__name__}) output[{j}] is {type(x).__name__}, expected a tensor'


def run_training_step(model, batch, device='cuda'):
    """Run one forward and backward pass the way a single-stage DeepSpeed pipeline does.

    batch is a collated batch dict, as produced by utils.dataset.Dataset (the same thing prepare_inputs gets
    during training). The model's diffusion model must already be built and on `device`.

    Follows the real path: model.prepare_inputs(), then utils.dataset.split_batch() (which turns None into empty
    tensors), then each layer of model.to_layers() in order, then model.get_loss_fn(), then backward().
    Every intermediate layer output is checked to be a tuple of tensors, and the final output must have the
    target's shape. Returns the loss.
    """
    features, label = split_batch(model.prepare_inputs(batch), 1)[0]
    # PipelineEngine._exec_load_micro_batch does the same clone/detach/move.
    x = tuple(t.clone().detach().to(device) for t in features)
    label = tuple(t.to(device).detach() for t in label)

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
