"""utils.dataloader.TrainerDataLoader: the trainer side of the v2 loader (prepare_inputs per micro-batch, tuples of
tensors for DeepSpeed, checkpoint state). CPU only, with a fake model and no pipeline parallelism."""
from types import SimpleNamespace

import pytest
import torch

from dataset_v2.config import BatchConfig
from dataset_v2.training_dataset import TrainingDataset
from fake_specs import make_spec
from helpers import cache, ds_config, make_synthetic
from utils.dataloader import LegacyLoaderStateError, TrainerDataLoader

AR_TOP = {'resolutions': [32], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}
FREE_TOP = {'resolutions': [64]}   # no AR keys: free-AR mode, one bucket mixes aspect ratios


class FakeModel:
    def __init__(self):
        self.quantiles = []

    def prepare_inputs(self, batch, timestep_quantile=None):
        latents = batch['latents']
        if isinstance(latents, list):
            raise ValueError('mixed shapes in a micro-batch')
        self.quantiles.append(timestep_quantile)
        t = torch.full((latents.shape[0],), 0.5 if timestep_quantile is None else timestep_quantile)
        return (latents, t), (latents * 2, batch['mask'])


ENGINE = SimpleNamespace(is_pipe_parallel=False)


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp('trainer_dl')
    make_synthetic(str(root), 'A', 12)   # sizes cycle through 1:1, 3:2, 2:3
    spec = make_spec(str(root / 'calls'))
    cfgs = {name: ds_config(root, top, [{'path': 'A'}]) for name, top in (('ar', AR_TOP), ('free', FREE_TOP))}
    cache(list(cfgs.values()), spec)
    return spec, cfgs


def make_loader(data, tmp_path, mode='ar', bs=2, ga=2):
    spec, cfgs = data
    ds = TrainingDataset(cfgs[mode], spec, BatchConfig(bs, None, ga, 1), iteration_order_dir=str(tmp_path / 'orders'))
    model = FakeModel()
    return TrainerDataLoader(ds, model, ENGINE, num_workers=0), model


def test_micro_batches_are_tuples_of_tensors(data, tmp_path):
    loader, model = make_loader(data, tmp_path)
    loader.set_eval_quantile(0.3)
    (latents, t), (target, mask) = next(loader)
    assert latents.shape[0] == 2 and torch.equal(target, latents * 2)
    assert torch.all(t == 0.3)
    assert mask.numel() == 0   # no mask: None becomes an empty tensor
    assert model.quantiles == [0.3, 0.3]   # one prepare_inputs call per micro-batch


def test_free_ar_steps_are_collated_per_micro_batch(data, tmp_path):
    # Micro-batch size 1, 2 accumulation steps: a step's 2 items often differ in shape, which prepare_inputs can't
    # batch. Collating per micro-batch gives each micro-batch a single stacked item.
    loader, _ = make_loader(data, tmp_path, mode='free', bs=1, ga=2)
    steps = [loader.dataset[s] for s in range(len(loader.dataset))]
    assert any(a['latents'].shape != b['latents'].shape for a, b in steps)
    for _ in range(len(loader)):
        (latents, _), _ = next(loader)
        assert latents.shape[0] == 1


@pytest.mark.parametrize('reset_dataloader', [False, True])
def test_legacy_checkpoint_state_is_rejected(data, tmp_path, reset_dataloader):
    loader, _ = make_loader(data, tmp_path)
    with pytest.raises(LegacyLoaderStateError, match='legacy dataset code'):
        loader.load_checkpoint_state({'epoch': 2, 'num_batches_pulled': 3}, reset_dataloader=reset_dataloader)


def test_checkpoint_state_and_reset_dataloader(data, tmp_path):
    loader, _ = make_loader(data, tmp_path)
    n = loader.n_batches
    for _ in range(2 * (n + 1)):   # one batch into epoch 2
        next(loader)
    state = loader.state_dict()
    assert loader.epoch == 2 and state['batches_consumed'] == n + 1

    resumed, _ = make_loader(data, tmp_path)
    resumed.load_checkpoint_state(state)
    assert resumed.batches_consumed == n + 1 and resumed.epoch == 2

    reset, _ = make_loader(data, tmp_path)
    reset.load_checkpoint_state(state, reset_dataloader=True)
    assert reset.batches_consumed == n and reset.epoch == 2
