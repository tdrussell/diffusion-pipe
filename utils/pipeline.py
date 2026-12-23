from functools import partial, wraps

import torch
from torch import nn
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from deepspeed import comm as dist
from deepspeed.pipe import PipelineModule
from deepspeed.runtime.pipe import LayerSpec

from utils.unsloth_utils import unsloth_checkpoint


_SELECTIVE_SAVE_ATTN_OPS = {
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.higher_order.flex_attention,
}


def _selective_checkpoint_policy(ctx, op, *args, **kwargs):
    """Save expensive matmuls and attention; recompute elementwise ops, norms, and small projections (e.g. LoRA)."""
    if op in _SELECTIVE_SAVE_ATTN_OPS:
        return CheckpointPolicy.MUST_SAVE
    if op == torch.ops.aten.mm.default:
        if len(args) >= 2 and args[0].shape[1] >= 128 and args[1].shape[1] >= 128:
            return CheckpointPolicy.MUST_SAVE
    elif op == torch.ops.aten.addmm.default:
        if len(args) >= 3 and args[1].shape[1] >= 128 and args[2].shape[1] >= 128:
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _selective_checkpoint_context_fn():
    return create_selective_checkpoint_contexts(_selective_checkpoint_policy)


class SelectiveCheckpointLayer(nn.Module):
    """Wrap a pipeline layer so selective activation checkpointing runs inside torch.compile."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def _call_layer(self, *inputs):
        return self.layer(inputs[0] if len(inputs) == 1 else inputs)

    def forward(self, inputs):
        if not torch.is_grad_enabled():
            return self.layer(inputs)
        if not isinstance(inputs, tuple):
            inputs = (inputs,)
        return torch.utils.checkpoint.checkpoint(
            self._call_layer,
            *inputs,
            use_reentrant=False,
            context_fn=_selective_checkpoint_context_fn,
        )


def get_activation_checkpoint_func(config):
    """The activation checkpoint function for config['activation_checkpointing'] (true, 'selective', or 'unsloth'),
    as passed to the PipelineModule. The config must have its defaults filled in (utils.config)."""
    activation_checkpointing = config['activation_checkpointing']
    if activation_checkpointing == True:
        # TODO: block swapping doesn't work with Deepspeed non-reentrant checkpoint, but PyTorch native one is fine. Some
        # weights end up on CPU where they shouldn't. Why? Are we giving anything up by not using the Deepspeed implementation?
        #checkpoint_func = deepspeed.checkpointing.non_reentrant_checkpoint
        return partial(torch.utils.checkpoint.checkpoint, use_reentrant=config['reentrant_activation_checkpointing'])
    elif activation_checkpointing == 'selective':
        return partial(
            torch.utils.checkpoint.checkpoint,
            use_reentrant=False,
            context_fn=_selective_checkpoint_context_fn,
        )
    elif activation_checkpointing == 'unsloth':
        return unsloth_checkpoint
    else:
        raise NotImplementedError(f'activation_checkpointing={activation_checkpointing} is not implemented')


def split_pipeline_batch(batch, pieces):
    """Split a prepared `(features, label)` batch (each a tuple of tensors, from `prepare_inputs`) into `pieces`
    micro-batches along dim 0. DeepSpeed needs tuples of tensors only, so None (e.g. no mask, or optional
    conditioning) becomes an empty tensor."""
    features, label = batch
    split_size = features[0].size(0) // pieces
    split_features = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in features))
    split_label = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in label))
    return list(zip(split_features, split_label))


def scale_gradient(loss_fn):
    """Wrap a model's loss function for the labels of utils.dataloader.TrainerDataLoader, which end with the gradient
    scale of the batch (dataset_v2.config.BatchConfig.grad_scale). Scales only the gradient, not the loss value, so
    logged losses stay comparable."""
    @wraps(loss_fn)
    def scaled_loss_fn(output, label):
        *label, scale = label
        loss = loss_fn(output, tuple(label))
        scale = scale.to(loss.device, loss.dtype).squeeze()
        return loss * scale + (loss * (1 - scale)).detach()
    return scaled_loss_fn


def broadcast_target(model_engine, target):
    """With pipeline parallelism, send the first stage's target to the last stage.

    The target depends on the noise and timesteps, which `prepare_inputs` samples independently on the first and last
    stage, so the loss must use the first stage's. Only the first and last stage call this, for the same batches in
    the same order. NOTE: the pipeline TrainSchedule is patched so the LoadMicroBatch commands line up on the first and
    last stage, so that this doesn't deadlock.
    """
    if not model_engine.is_pipe_parallel:
        return target

    assert model_engine.is_first_stage() or model_engine.is_last_stage()
    grid = model_engine.grid

    src_rank = grid.stage_to_global(0)
    dest_rank = grid.stage_to_global(model_engine.num_stages - 1)
    assert src_rank in grid.pp_group
    assert dest_rank in grid.pp_group
    target = target.to('cuda')  # must be on GPU to broadcast

    if model_engine.is_first_stage():
        dist.send(target, dest_rank)
    else:
        dist.recv(target, src_rank)
    return target


# PipelineModule partition_method doesn't support uneven partitioning
# This allow for loading more layers into selected GPU
# For example if you have 2 gpus - one with 16GB and other with 24GB normal partitioning would throw OOM
# With this implementation you can set partition_split in config so that less layers is loaded onto 16GB GPU
class ManualPipelineModule(PipelineModule):
    def __init__(self, *args, manual_partition_split=None, **kwargs):
        self.manual_partition_split = manual_partition_split
        super().__init__(*args, **kwargs)

    def _partition_layers(self, method='uniform'):
        if method.lower() == 'manual' and self.manual_partition_split is not None:
            num_stages = self._topo.get_dim('pipe')
            stage_id = self._topo.get_coord(self.global_rank).pipe
            num_partitions = len(self.manual_partition_split)
            assert num_partitions == num_stages - 1, f'partition_split must be length {num_stages-1} (pipeline_stages-1), was actually {num_partitions}'

            total_layers = len(self._layer_specs)
            boundaries = [0] + self.manual_partition_split + [total_layers]
            self.parts = boundaries

            # Print some information on the partitioning.
            if self.global_rank == 0:
                for stage in range(num_stages):
                    start = self.parts[stage]
                    stop = self.parts[stage + 1]
                    print(f'stage={stage} layers={stop - start}')
                    for idx, layer in enumerate(self._layer_specs[start:stop]):
                        name = str(layer)
                        if isinstance(layer, LayerSpec):
                            name = layer.typename.__name__
                        if isinstance(layer, nn.Module):
                            name = layer.__class__.__name__
                        else:
                            try:
                                name = layer.__name__
                            except AttributeError:
                                pass
                        print(f'    {idx+start:2d}: {name}')
                if self.loss_fn:
                    try:
                        print(f'  loss: {self.loss_fn.__name__}')
                    except AttributeError:
                        print(f'  loss: {self.loss_fn.__class__.__name__}')

            self._set_bounds(start=self.parts[stage_id], stop=self.parts[stage_id+1])
        else:
            super()._partition_layers(method)
