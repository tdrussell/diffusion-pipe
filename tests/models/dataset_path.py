"""Model-agnostic helpers: the model's DatasetSpec through dataset_v2 caching and loading, without a TrainEngine."""

import pickle
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from dataset_v2.caching import CacheOptions, run_caching
from dataset_v2.config import BatchConfig, parse_dataset_config
from dataset_v2.spec import without_callables
from dataset_v2.training_dataset import TrainingDataset
from utils.dataloader import TrainerDataLoader

# What TrainerDataLoader needs of the ProcessGrid: without pipeline parallelism, no target broadcast.
NO_PIPELINE_ENGINE = SimpleNamespace(is_pipe_parallel=False)


class FileReader:
    """The part of dataset_v2.scan.SourceReader that dataset_v2.media.SourceMedia uses, for plain files."""

    def read_item(self, row):
        return open(row.path, 'rb').read()

    def read_path(self, path):
        return open(path, 'rb').read()


def check_spec_pickles(model):
    """cache_dataset.py sends the whole spec, callables included, to one spawned caching process per GPU, so it must
    pickle. model should be freshly constructed, as cache_dataset.py builds it (no diffusion model loaded)."""
    spec = model.get_dataset_spec()
    restored = pickle.loads(pickle.dumps(spec))
    assert restored.model_name == spec.model_name
    assert restored.latent_fingerprint == spec.latent_fingerprint
    assert [(te.name, te.fingerprint, te.cached) for te in restored.text_encoders] == \
        [(te.name, te.fingerprint, te.cached) for te in spec.text_encoders]


def write_image_dataset(root, sizes, captions, with_mask_on_first=True):
    """Random RGB images of the given (width, height) sizes with caption files, in root/images, and optionally a mask
    for the first one in root/masks (left half ignored). Returns the dataset config's [[directory]] table."""
    rng = np.random.default_rng(0)
    images, masks = root / 'images', root / 'masks'
    images.mkdir(parents=True)
    for i, ((w, h), caption) in enumerate(zip(sizes, captions, strict=True)):
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(images / f'img{i}.png')
        (images / f'img{i}.txt').write_text(caption)
    directory = {'path': str(images)}
    if with_mask_on_first:
        masks.mkdir()
        w, h = sizes[0]
        mask = np.full((h, w), 255, dtype=np.uint8)
        mask[:, : w // 2] = 0
        Image.fromarray(mask, mode='L').save(masks / 'img0.png')
        directory['mask_path'] = str(masks)
    return directory


def cache_and_load(model, root, dataset_top, directory, micro_batch_size, gradient_accumulation_steps):
    """Cache a dataset with the model's spec in this process (as `cache_dataset.py` does with one GPU, minus the
    spawn), then build the training dataset and loader the way train.py does. Returns the TrainerDataLoader; each
    next() is one micro-batch, ready for the pipeline (see training_step.run_micro_batch).

    The model's VAE and text encoders must be loadable (randomly initialized); caching unloads them afterwards.
    """
    ds_cfg = parse_dataset_config({**dataset_top, 'directory': [directory]}, base_dir=str(root))
    spec = model.get_dataset_spec()
    opts = CacheOptions(caching_num_workers=0, progress=False)
    run_caching([ds_cfg], spec, opts, num_procs=1, device_type='cuda')
    batch_cfg = BatchConfig(micro_batch_size, None, gradient_accumulation_steps, 1)
    dataset = TrainingDataset(ds_cfg, without_callables(spec), batch_cfg, iteration_order_dir=str(root / 'orders'))
    check_no_cached_text_padding(dataset, spec)
    return TrainerDataLoader(dataset, model, NO_PIPELINE_ENGINE)


def check_no_cached_text_padding(dataset, spec):
    """The text embeddings the spec declares with a mask (TextEncoderSpec.padding_masks) are cached without padding,
    though captions are encoded in batches padded to the longest. Leaves the RNG state as it was, so that the test's
    loading and training draw what they would without this check."""
    pairs = [pair for te in spec.text_encoders for pair in te.padding_masks]
    with torch.random.fork_rng(devices=[]):
        for g in range(dataset.n_examples):
            example = dataset.load_example(g)
            for emb_key, mask_key in pairs:
                emb, mask = example[emb_key], example[mask_key]
                assert mask.dim() == 1 and len(emb) == len(mask) and bool(mask.all()), (emb_key, emb.shape, mask)
