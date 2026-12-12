"""Cosmos-Predict2 / Anima: a training forward + backward pass runs, with tiny randomly initialized models.

No weight files are needed. Both are image models, so latents always have 1 frame.

- test_training_step: the batch is hand-built in the cached format; the VAE and text encoder are never loaded.
- test_training_step_activation_checkpointing: the same, with each activation checkpointing mode train.py offers.
- test_pipeline_stage_boundaries: training would also work with a pipeline stage boundary between any two layers.
- test_training_step_from_encoders: the batch comes from the model's DatasetSpec encoders, run on a random VAE and
  text encoder, stored and loaded as dataset_v2 records and collated as dataset_v2 does, so what caching produces
  and what prepare_inputs consumes must agree.
- test_v2_encoding_matches_legacy: dataset_v2 preprocessing and the spec's encoders give the same pixels, latents,
  masks and text embeddings as the legacy dataset code. Temporary: delete with the legacy code
  (DATASET_V2_MIGRATION.md phase 3).
- test_spec_pickles: the spec of a freshly built model pickles, as cache_dataset.py needs.
- test_dataset_path: a two-image dataset cached with the spec, loaded by TrainingDataset and TrainerDataLoader as
  train.py does, then a training step on each micro-batch. Everything but DeepSpeed and the spawned processes.
- test_adapter_saving / test_full_model_saving: saving through utils.saver.Saver gives the expected keys, values and
  dtype; a saved adapter loads back with load_adapter_weights.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from dataset_v2 import records
from dataset_v2.media import SourceMedia
from dataset_v2.spec import LatentEncodeBatch, TextEncodeBatch
from dataset_v2.training_dataset import collate

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import cosmos_predict2  # noqa: E402
from tests.models.cosmos_predict2_tiny import (  # noqa: E402
    TEXT_DIM, TINY_DIT, TINY_LLM_ADAPTER, TINY_QWEN3, TINY_T5, TINY_VAE,
)
from tests.models.dataset_path import cache_and_load, check_spec_pickles, write_image_dataset  # noqa: E402
from tests.models.saving import check_adapter_saving, check_full_model_saving  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    check_gradients, check_pipeline_stage_boundaries, run_micro_batch, run_training_step,
)
from utils.pipeline import get_activation_checkpoint_func  # noqa: E402

pytestmark = pytest.mark.gpu

# Path config values only select the variant. Nothing should ever open them.
NOT_LOADED = '/nonexistent/weights-are-not-loaded-in-tests'

CAPTIONS = ['a photo of a cat', 'a long caption about a dog sitting on a red couch in the afternoon sun']
BATCH_SIZE = len(CAPTIONS)
# Non-square, to catch height/width mix-ups. Must be a multiple of patch_spatial (2).
LATENT_H, LATENT_W = 8, 6
SPATIAL_COMPRESSION = 8
LATENT_CHANNELS = 16
TEXT_SEQ_LEN = 512  # _tokenize pads to this


def make_config(variant, adapter, cache_text_embeddings=True):
    # The config as it looks after train.py's set_config_defaults().
    model_config = {
        'type': variant,
        'dtype': torch.bfloat16,
        'vae_path': NOT_LOADED,
        'transformer_path': NOT_LOADED,
        'cache_text_embeddings': cache_text_embeddings,
    }
    if variant == 'anima':
        model_config['llm_path'] = NOT_LOADED
    else:
        model_config['t5_path'] = NOT_LOADED
    config = {'model': model_config, 'optimizer': {'type': 'adamw', 'lr': 1e-4}}
    if adapter == 'lora':
        config['adapter'] = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.bfloat16}
    return config


def make_model(variant, adapter, **config_kwargs):
    """Pipeline with a tiny random diffusion model (plus adapter), set up the way train.py does it, on the GPU."""
    assert cosmos_predict2.AUTOCAST_DTYPE is torch.bfloat16, (
        'models.cosmos_predict2 was imported before tests/models/conftest.py set AUTOCAST_DTYPE'
    )
    config = make_config(variant, adapter, **config_kwargs)
    model = cosmos_predict2.CosmosPredict2Pipeline(config)
    assert model.name == ('anima' if variant == 'anima' else 'cosmos_predict2')
    model.init_random_diffusion_model(
        **TINY_DIT,
        llm_adapter_config=TINY_LLM_ADAPTER if variant == 'anima' else None,
    )
    assert model.use_llm_adapter == (variant == 'anima')
    if 'adapter' in config:
        model.configure_adapter(config['adapter'])
    model.transformer.to('cuda')
    return model


def check_trainable(model, adapter):
    params = list(model.transformer.named_parameters())
    check_gradients(params)
    trainable = [name for name, p in params if p.requires_grad]
    if adapter == 'lora':
        assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
    else:
        assert len(trainable) == len(params)


def make_batch(model, with_mask):
    """A hand-built collated batch in the format the dataset produces from cache (cache_text_embeddings=true)."""
    batch_encoding = cosmos_predict2._tokenize(model.tokenizer, CAPTIONS)
    t5_batch_encoding = cosmos_predict2._tokenize(model.t5_tokenizer, CAPTIONS)
    attn_mask = batch_encoding.attention_mask
    prompt_embeds = torch.randn(BATCH_SIZE, attn_mask.shape[1], TEXT_DIM, dtype=torch.bfloat16)
    prompt_embeds[~attn_mask.bool()] = 0  # as _compute_text_embeddings does

    if with_mask:
        # Masks are in pixel space; prepare_inputs resizes them to the latent size.
        mask = torch.ones(BATCH_SIZE, LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION)
        mask[:, :, : mask.shape[2] // 2] = 0
    else:
        mask = None

    return {
        'latents': torch.randn(BATCH_SIZE, LATENT_CHANNELS, 1, LATENT_H, LATENT_W, dtype=torch.bfloat16),
        'mask': mask,
        'prompt_embeds': prompt_embeds,
        'attn_mask': attn_mask,
        't5_input_ids': t5_batch_encoding.input_ids,
        't5_attn_mask': t5_batch_encoding.attention_mask,
        'caption': CAPTIONS,
    }


@torch.no_grad()
def encode_like_dataset_v2(model, pixels, captions, masks):
    """Build a training batch the way dataset_v2 does: encode with the spec's encoders (as caching does), store and
    load each record (records.encode / decode), and collate. pixels: uint8 (B, 3, 1, H, W), as media preprocessing
    produces them; masks: per item uint8 (H, W) or None.
    """
    spec = model.get_dataset_spec()
    batch_size = len(captions)
    is_video = [False] * batch_size
    spec.load_vae('cuda')
    out = spec.encode_latents(LatentEncodeBatch(pixels.to('cuda'), [None] * batch_size, [[] for _ in captions], is_video))
    latent_records = records.unbatch(out, batch_size)
    for rec, mask in zip(latent_records, masks):
        if mask is not None:
            rec['mask'] = mask  # caching stores the mask in the latent record
    examples = [records.decode(records.encode(rec)) for rec in latent_records]
    for _, te in spec.cached_text_encoders():
        te.load('cuda')
        out = te.encode(TextEncodeBatch(captions, is_video))
        for example, rec in zip(examples, records.unbatch(out, batch_size)):
            example.update(records.decode(records.encode(rec)))
    # The fields TrainingDataset.load_example adds.
    for example, caption in zip(examples, captions):
        example.update(_hw=tuple(pixels.shape[-2:]), caption=caption, is_video=False, extra={})
    return collate(examples)


@pytest.mark.parametrize('with_mask', [False, True], ids=['no_mask', 'mask'])
@pytest.mark.parametrize('adapter', ['lora', 'full'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_training_step(variant, adapter, with_mask):
    torch.manual_seed(0)
    model = make_model(variant, adapter)

    loss = run_training_step(model, make_batch(model, with_mask))

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, adapter)
    # Training from cached inputs must not load the VAE or text encoder.
    assert model._vae is None
    assert model._text_encoder is None


# The activation checkpointing modes train.py offers: activation_checkpointing = true (optionally with
# reentrant_activation_checkpointing = true) and 'unsloth'.
CHECKPOINT_CONFIGS = {
    'non_reentrant': {'activation_checkpointing': True, 'reentrant_activation_checkpointing': False},
    'reentrant': {'activation_checkpointing': True, 'reentrant_activation_checkpointing': True},
    'unsloth': {'activation_checkpointing': 'unsloth', 'reentrant_activation_checkpointing': True},
}


@pytest.mark.parametrize('checkpointing', list(CHECKPOINT_CONFIGS))
@pytest.mark.parametrize('adapter', ['lora', 'full'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_training_step_activation_checkpointing(variant, adapter, checkpointing):
    torch.manual_seed(0)
    model = make_model(variant, adapter)
    checkpoint_func = get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing])

    loss = run_training_step(model, make_batch(model, with_mask=True), checkpoint_func=checkpoint_func)

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, adapter)


@pytest.mark.parametrize('adapter', ['lora', 'full'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_pipeline_stage_boundaries(variant, adapter):
    # pipeline_stages > 1 can put a stage boundary between any two layers; simulate each one on a single GPU.
    torch.manual_seed(0)
    model = make_model(variant, adapter)
    check_pipeline_stage_boundaries(model, make_batch(model, with_mask=True))


@pytest.mark.parametrize('cache_text_embeddings', [True, False], ids=['cached_te', 'uncached_te'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_training_step_from_encoders(variant, cache_text_embeddings):
    torch.manual_seed(0)
    model = make_model(variant, 'lora', cache_text_embeddings=cache_text_embeddings)
    model.init_random_vae(**TINY_VAE)
    model.init_random_text_encoder(**(TINY_QWEN3 if variant == 'anima' else TINY_T5))

    pixel_h, pixel_w = LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION
    pixels = torch.randint(0, 256, (BATCH_SIZE, 3, 1, pixel_h, pixel_w), dtype=torch.uint8)
    # A mask on the first item only: collate fills in ones for the other.
    mask = torch.full((pixel_h, pixel_w), 255, dtype=torch.uint8)
    mask[:, : pixel_w // 2] = 0
    batch = encode_like_dataset_v2(model, pixels, CAPTIONS, [mask] + [None] * (BATCH_SIZE - 1))

    assert batch['latents'].shape == (BATCH_SIZE, LATENT_CHANNELS, 1, LATENT_H, LATENT_W)
    assert torch.isfinite(batch['latents']).all()
    assert batch['mask'].shape == (BATCH_SIZE, pixel_h, pixel_w) and batch['mask'].dtype == torch.float32
    assert batch['mask'][0].min() == 0 and (batch['mask'][1] == 1).all()
    if cache_text_embeddings:
        prompt_embeds, attn_mask = batch['prompt_embeds'], batch['attn_mask']
        assert prompt_embeds.shape == (BATCH_SIZE, TEXT_SEQ_LEN, TEXT_DIM)
        assert attn_mask.shape == (BATCH_SIZE, TEXT_SEQ_LEN)
        assert batch['t5_input_ids'].shape == batch['t5_attn_mask'].shape == (BATCH_SIZE, TEXT_SEQ_LEN)
        # Padding positions are zeroed; real tokens aren't.
        assert (prompt_embeds[~attn_mask.bool()] == 0).all()
        assert (prompt_embeds[attn_mask.bool()].abs().sum(-1) > 0).all()
    else:
        assert model.get_text_encoders() == []
        assert 'prompt_embeds' not in batch
        # The text encoder runs inside the first pipeline layer. DeepSpeed moves it to the GPU with the rest of
        # the PipelineModule; here we do it ourselves.
        model.text_encoder.to('cuda')

    loss = run_training_step(model, batch)

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, 'lora')
    assert not any(p.requires_grad or p.grad is not None for p in model.text_encoder.parameters()), 'text encoder must stay frozen'
    assert not any(p.requires_grad for p in model.get_vae().parameters()), 'VAE must stay frozen'


class _FileReader:
    """The part of dataset_v2.scan.SourceReader that SourceMedia uses, for plain files."""

    def read_item(self, row):
        return open(row.path, 'rb').read()

    def read_path(self, path):
        return open(path, 'rb').read()


def _write_test_images(tmp_path):
    """Two images whose aspect ratios differ from the target (so they are cropped and resized), one RGBA (composited
    on white), and a mask for the first. No EXIF rotation: dataset_v2 handles it differently on purpose."""
    rng = np.random.default_rng(0)
    rgb = tmp_path / 'rgb.png'
    Image.fromarray(rng.integers(0, 256, (70, 100, 3), dtype=np.uint8)).save(rgb)
    rgba = tmp_path / 'rgba.png'
    Image.fromarray(rng.integers(0, 256, (90, 60, 4), dtype=np.uint8), mode='RGBA').save(rgba)
    mask = tmp_path / 'rgb_mask.png'
    mask_pixels = np.full((70, 100), 255, dtype=np.uint8)
    mask_pixels[:, :37] = 0
    mask_pixels[:10] = 128
    Image.fromarray(mask_pixels, mode='L').save(mask)
    return [(rgb, mask), (rgba, None)]


@torch.no_grad()
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_v2_encoding_matches_legacy(tmp_path, variant):
    torch.manual_seed(0)
    model = make_model(variant, 'lora')
    model.init_random_vae(**TINY_VAE)
    model.init_random_text_encoder(**(TINY_QWEN3 if variant == 'anima' else TINY_T5))
    target = (LATENT_W * SPATIAL_COMPRESSION, LATENT_H * SPATIAL_COMPRESSION, 1)
    images = _write_test_images(tmp_path)

    # Legacy: PreprocessMediaFile (float pixels in [0, 1], float16 mask), then the legacy VAE function.
    preprocess = model.get_preprocess_media_file_fn()
    legacy_items = [preprocess((None, str(path)), mask_path and str(mask_path), size_bucket=target)[0] for path, mask_path in images]
    legacy_pixels = torch.stack([pixels for pixels, _, _ in legacy_items])
    legacy_latents = model.get_call_vae_fn(model.get_vae().to('cuda'))(legacy_pixels)['latents'].cpu()

    # dataset_v2: media preprocessing (uint8 pixels and mask), then the spec's encoder.
    v2_pixels, v2_masks = [], []
    for path, mask_path in images:
        row = SimpleNamespace(path=str(path), media_type=0, mask=mask_path and str(mask_path), refs=[])
        media = SourceMedia(row, _FileReader())
        v2_pixels.append(media.render(target)[0])
        v2_masks.append(media.mask(target[:2]))
    v2_pixels = torch.stack(v2_pixels)
    spec = model.get_dataset_spec()
    spec.load_vae('cuda')
    batch = LatentEncodeBatch(v2_pixels.to('cuda'), [None, None], [[], []], [False, False])
    v2_latents = spec.encode_latents(batch)['latents'].cpu()

    # ToTensor() of a uint8 image is exactly x / 255.
    assert torch.equal(v2_pixels.float() / 255, legacy_pixels)
    # Not bit-exact: caching divides by 255 on the GPU, via the reciprocal, so some float32 pixel values differ in the
    # last bit, and the VAE runs in float32. That gives differences around 1e-4; encoding bugs (scaling, range,
    # crop) give differences orders of magnitude larger.
    torch.testing.assert_close(v2_latents, legacy_latents, atol=1e-3, rtol=0)
    legacy_mask = legacy_items[0][2]
    assert torch.allclose(v2_masks[0].float() / 255, legacy_mask.float(), atol=1e-3)   # legacy stored float16
    assert v2_masks[1] is None and legacy_items[1][2] is None

    captions = CAPTIONS
    legacy_te = model.get_call_text_encoder_fn(model.text_encoder.to('cuda'))(captions, [False] * len(captions))
    (te,) = spec.text_encoders
    te.load('cuda')
    v2_te = te.encode(TextEncodeBatch(captions, [False] * len(captions)))
    assert set(v2_te) == set(legacy_te)
    for key in legacy_te:
        assert torch.equal(v2_te[key].cpu(), legacy_te[key].cpu()), key


@pytest.mark.parametrize('cache_text_embeddings', [True, False], ids=['cached_te', 'uncached_te'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_spec_pickles(variant, cache_text_embeddings):
    # Built as cache_dataset.py builds it: no diffusion model, VAE or text encoder loaded.
    model = cosmos_predict2.CosmosPredict2Pipeline(make_config(variant, 'lora', cache_text_embeddings=cache_text_embeddings))
    check_spec_pickles(model)


@pytest.mark.parametrize('cache_text_embeddings', [True, False], ids=['cached_te', 'uncached_te'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_dataset_path(tmp_path, variant, cache_text_embeddings):
    torch.manual_seed(0)
    model = make_model(variant, 'lora', cache_text_embeddings=cache_text_embeddings)
    model.init_random_vae(**TINY_VAE)
    model.init_random_text_encoder(**(TINY_QWEN3 if variant == 'anima' else TINY_T5))
    # Both 3:2, so they share an aspect-ratio bucket; a mask on the first.
    directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], CAPTIONS)
    top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}

    # Micro-batch size 1 and 2 accumulation steps: one step holds both images, as two micro-batches.
    loader = cache_and_load(model, tmp_path, top, directory, micro_batch_size=1, gradient_accumulation_steps=2)
    assert len(loader.dataset) == 1 and len(loader) == 2   # steps, micro-batches
    # Caching unloads the VAE and the cached text encoder; training doesn't need them.
    assert model._vae is None
    assert (model._text_encoder is None) == cache_text_embeddings
    if not cache_text_embeddings:
        model.text_encoder.to('cuda')   # runs inside the first layer; DeepSpeed would move it with the PipelineModule

    masked = []
    for _ in range(2):
        micro_batch = next(loader)
        (latents, *_), (_, mask) = micro_batch
        assert latents.shape[:3] == (1, LATENT_CHANNELS, 1) and torch.isfinite(latents).all()
        # The step is collated before it is split into micro-batches, so the image without a mask gets all ones.
        masked.append(bool((mask < 1).any()))
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    assert sorted(masked) == [False, True]
    check_trainable(model, 'lora')


@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_adapter_saving(tmp_path, variant):
    torch.manual_seed(0)
    model = make_model(variant, 'lora')
    saved = check_adapter_saving(model, tmp_path, key_prefix='diffusion_model.')   # ComfyUI format
    assert any('lora_A' in k for k in saved) and any('lora_B' in k for k in saved)
    if variant == 'anima':
        assert any(k.startswith('diffusion_model.llm_adapter.') for k in saved)


@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_full_model_saving(tmp_path, variant):
    torch.manual_seed(0)
    model = make_model(variant, 'full')
    # Nvidia's checkpoint format; load_diffusion_model strips the prefix again. Loading the file back through it
    # doesn't work for the tiny model: it infers the head count and text embedding width from the real model sizes.
    _, saved = check_full_model_saving(model, tmp_path, key_prefix='net.')
    if variant == 'anima':
        assert any(k.startswith('net.llm_adapter.') for k in saved)
