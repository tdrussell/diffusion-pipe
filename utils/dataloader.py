"""Trainer side of the dataset_v2 dataloader: model-specific input preparation and pipeline-parallel plumbing.

dataset_v2 stays model- and DeepSpeed-agnostic; this module connects its `DataLoaderWrapper` to the model's
`prepare_inputs` and to the pipeline engine.
"""
import torch

from dataset_v2.training_dataset import DataLoaderWrapper
from utils.pipeline import broadcast_target, split_pipeline_batch


class LegacyLoaderStateError(RuntimeError):
    pass


class TrainerDataLoader(DataLoaderWrapper):
    """A `DataLoaderWrapper` that yields micro-batches ready for the DeepSpeed pipeline engine.

    Each item the wrapper loads is a whole step for this data-parallel rank, already collated per micro-batch by the
    dataset (gradient accumulation steps come from its `BatchConfig`). Each micro-batch is batched on its own, which
    free-AR mode needs: one step mixes shapes even when the micro-batch size is 1. Then, per micro-batch:
    `prepare_inputs`, the pipeline-parallel target broadcast, and the conversion to tuples of tensors. The label tuple is
    what `prepare_inputs` returned plus the batch's gradient scale, which `utils.pipeline.scale_gradient` takes off again.
    """

    def __init__(self, dataset, model, model_engine, num_workers=0):
        self.model = model
        self.model_engine = model_engine
        self.eval_quantile = None
        self._uncond_cache = {}
        super().__init__(dataset, num_workers=num_workers, prepare_fn=self._prepare)

    def set_eval_quantile(self, quantile):
        self.eval_quantile = quantile

    def _uncond_text(self, is_video):
        """The empty caption's cached text encoder outputs (all cached encoders' keys), for models that set
        `uses_uncond_text` (e.g. CFG-augmented training)."""
        key = bool(is_video)
        if key not in self._uncond_cache:
            record = {}
            for i, _ in self.dataset.spec.cached_text_encoders():
                record.update(self.dataset.get_uncond_record(i, key))
            self._uncond_cache[key] = record
        return self._uncond_cache[key]

    def _prepare(self, micro_batch):
        if getattr(self.model, 'uses_uncond_text', False):
            micro_batch['uncond_text'] = self._uncond_text(micro_batch['is_video'][0])
        features, label = self.model.prepare_inputs(micro_batch, timestep_quantile=self.eval_quantile)
        *targets, mask = label
        label = (*(broadcast_target(self.model_engine, t) for t in targets), mask)
        features, label = split_pipeline_batch((features, label), 1)[0]
        return features, (*label, torch.tensor([micro_batch['grad_scale']]))   # see utils.pipeline.scale_gradient

    def load_checkpoint_state(self, state: dict, reset_dataloader: bool = False):
        """Restore the position saved in a checkpoint's `custom_loader` client state.

        With `reset_dataloader`, keep only the epoch and start from its first batch.
        """
        if 'batches_consumed' not in state:
            raise LegacyLoaderStateError(
                'This checkpoint was saved by a run that used the legacy dataset code. Runs started before the switch '
                'to the new dataset code cannot be resumed, also not with --reset_dataloader. Start a new run '
                '(optionally from the saved weights, e.g. with init_from_existing for a LoRA).')
        if reset_dataloader:
            epoch = int(state['batches_consumed']) // int(state['n_batches']) + 1
            state = {**self.state_dict(), 'batches_consumed': (epoch - 1) * self.n_batches}
        self.load_state_dict(state)
