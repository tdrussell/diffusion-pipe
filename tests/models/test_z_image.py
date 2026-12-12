"""Z-Image: a training forward + backward pass runs, with tiny randomly initialized ComfyUI models.

No weight files are needed. ComfyUI normally detects the architecture from the weight files; the model's
init_random_* methods build the same ComfyUI objects from a tiny config instead. The dataset spec is the generic one
(CommonPipeline.default_dataset_spec, on the legacy VAE and text encoder functions). Same tests as
test_cosmos_predict2.py, which describes each.
"""

import pytest
import torch

from dataset_v2.spec import LatentEncodeBatch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import z_image  # noqa: E402
from tests.models.dataset_path import (  # noqa: E402
    cache_and_load, check_spec_pickles, encode_like_dataset_v2, write_image_dataset,
)
from tests.models.legacy_differential import check_text_encoder_matches_legacy, preprocess_legacy_and_v2  # noqa: E402
from tests.models.saving import check_adapter_saving, check_full_model_saving  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    CHECKPOINT_CONFIGS, check_gradients, check_pipeline_stage_boundaries, run_micro_batch, run_training_step,
)
from tests.models.z_image_tiny import TEXT_DIM, TINY_DIT, TINY_QWEN3, TINY_VAE  # noqa: E402
from utils.pipeline import get_activation_checkpoint_func  # noqa: E402

pytestmark = pytest.mark.gpu

# Path config values only select the variant. Nothing should ever open them.
NOT_LOADED = '/nonexistent/weights-are-not-loaded-in-tests'

CAPTIONS = ['a photo of a cat', 'a long caption about a dog sitting on a red couch in the afternoon sun']
BATCH_SIZE = len(CAPTIONS)
# Non-square, to catch height/width mix-ups. Must be a multiple of the patch size (2).
LATENT_H, LATENT_W = 8, 6
SPATIAL_COMPRESSION = 8
LATENT_CHANNELS = 16


def make_config(adapter):
    # The config as it looks after train.py's set_config_defaults().
    config = {
        'model': {
            'type': 'z_image',
            'dtype': torch.bfloat16,
            'diffusion_model': NOT_LOADED,
            'vae': NOT_LOADED,
            'text_encoders': [{'path': NOT_LOADED, 'type': 'lumina2'}],
        },
        'optimizer': {'type': 'adamw', 'lr': 1e-4},
    }
    if adapter == 'lora':
        config['adapter'] = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.bfloat16}
    return config


def make_model(adapter, with_encoders=False):
    """Pipeline with a tiny random diffusion model (plus adapter), set up the way train.py does it, on the GPU."""
    assert z_image.AUTOCAST_DTYPE is torch.bfloat16, (
        'models.z_image was imported before tests/models/conftest.py set AUTOCAST_DTYPE'
    )
    config = make_config(adapter)
    model = z_image.ZImagePipeline(config)
    model.init_random_diffusion_model(**TINY_DIT)
    if 'adapter' in config:
        model.configure_adapter(config['adapter'])
    model.diffusion_model.to('cuda')
    if with_encoders:
        model.init_random_vae(**TINY_VAE)
        model.init_random_text_encoder(**TINY_QWEN3)
    return model


def check_trainable(model, adapter):
    params = list(model.diffusion_model.named_parameters())
    # Pads captions to a multiple of 32 tokens, which ZImagePipeline disables (shapes must not vary between
    # micro-batches for pipeline parallelism).
    check_gradients(params, unused={'cap_pad_token'})
    trainable = [name for name, p in params if p.requires_grad]
    if adapter == 'lora':
        assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
    else:
        assert len(trainable) == len(params)


def make_batch(with_mask):
    """A hand-built collated batch in the format the dataset produces from cache. Text embeddings are padded to the
    longest caption of the batch they were cached in, so their lengths differ between items."""
    lengths = [5, 9]
    if with_mask:
        # Masks are in pixel space; prepare_inputs resizes them to the latent size.
        mask = torch.ones(BATCH_SIZE, LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION)
        mask[:, :, : mask.shape[2] // 2] = 0
    else:
        mask = None
    return {
        'latents': torch.randn(BATCH_SIZE, LATENT_CHANNELS, LATENT_H, LATENT_W),
        'mask': mask,
        'text_embeds_0': [torch.randn(n, TEXT_DIM, dtype=torch.bfloat16) for n in lengths],
        'attention_mask_0': [torch.ones(n, dtype=torch.int64) for n in lengths],
        'caption': CAPTIONS,
    }


@pytest.mark.parametrize('with_mask', [False, True], ids=['no_mask', 'mask'])
@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_training_step(adapter, with_mask):
    torch.manual_seed(0)
    model = make_model(adapter)

    loss = run_training_step(model, make_batch(with_mask))

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, adapter)
    # Training from cached inputs must not load the VAE or text encoder.
    assert model.vae._model is None
    assert model.text_encoders[0]._model is None


@pytest.mark.parametrize('checkpointing', list(CHECKPOINT_CONFIGS))
@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_training_step_activation_checkpointing(adapter, checkpointing):
    torch.manual_seed(0)
    model = make_model(adapter)
    checkpoint_func = get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing])

    loss = run_training_step(model, make_batch(with_mask=True), checkpoint_func=checkpoint_func)

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, adapter)


@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_pipeline_stage_boundaries(adapter):
    torch.manual_seed(0)
    model = make_model(adapter)
    check_pipeline_stage_boundaries(model, make_batch(with_mask=True))


def test_training_step_from_encoders():
    torch.manual_seed(0)
    model = make_model('lora', with_encoders=True)

    pixel_h, pixel_w = LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION
    pixels = torch.randint(0, 256, (BATCH_SIZE, 3, 1, pixel_h, pixel_w), dtype=torch.uint8)
    # A mask on the first item only: collate fills in ones for the other.
    mask = torch.full((pixel_h, pixel_w), 255, dtype=torch.uint8)
    mask[:, : pixel_w // 2] = 0
    batch = encode_like_dataset_v2(model, pixels, CAPTIONS, [mask] + [None] * (BATCH_SIZE - 1))

    assert batch['latents'].shape == (BATCH_SIZE, LATENT_CHANNELS, LATENT_H, LATENT_W)
    assert torch.isfinite(batch['latents']).all()
    assert batch['mask'].shape == (BATCH_SIZE, pixel_h, pixel_w) and batch['mask'].dtype == torch.float32
    assert batch['mask'][0].min() == 0 and (batch['mask'][1] == 1).all()
    # Encoded together, so padded to the same length and stacked.
    text_embeds, attention_mask = batch['text_embeds_0'], batch['attention_mask_0']
    assert text_embeds.shape[0] == BATCH_SIZE and text_embeds.shape[2] == TEXT_DIM
    assert attention_mask.shape == text_embeds.shape[:2]
    lengths = attention_mask.sum(1)
    assert lengths[0] < lengths[1] == attention_mask.shape[1]   # the shorter caption is padded
    assert torch.isfinite(text_embeds).all()

    loss = run_training_step(model, batch)

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, 'lora')
    # requires_grad isn't a useful check here: ComfyUI leaves it on for the text encoder's (unused) logit_scale.
    te = model.text_encoders[0].cond_stage_model
    assert all(p.grad is None for p in te.parameters()), 'text encoder must stay frozen'
    assert all(p.grad is None for p in model.vae.first_stage_model.parameters()), 'VAE must stay frozen'


@torch.no_grad()
def test_v2_encoding_matches_legacy(tmp_path):
    torch.manual_seed(0)
    model = make_model('lora', with_encoders=True)
    target = (LATENT_W * SPATIAL_COMPRESSION, LATENT_H * SPATIAL_COMPRESSION, 1)

    legacy, v2 = preprocess_legacy_and_v2(model, tmp_path, target)
    legacy_latents = model.get_call_vae_fn(model.get_vae())(legacy.pixels)['latents'].cpu()
    spec = model.get_dataset_spec()
    spec.load_vae('cuda')
    batch = LatentEncodeBatch(v2.pixels.to('cuda'), [None, None], [[], []], [False, False])
    v2_latents = spec.encode_latents(batch)['latents'].cpu()
    # The VAE function casts pixels to bfloat16, which absorbs the last-bit differences of dividing by 255 on the GPU
    # (see the Cosmos-Predict2 test).
    assert torch.equal(v2_latents, legacy_latents)

    legacy_te = model.get_call_text_encoder_fn(model.text_encoders[0])(CAPTIONS, [False] * len(CAPTIONS))
    check_text_encoder_matches_legacy(spec.text_encoders[0], CAPTIONS, legacy_te)


def test_spec_pickles():
    # Built as cache_dataset.py builds it: no diffusion model, VAE or text encoder loaded.
    check_spec_pickles(z_image.ZImagePipeline(make_config('lora')))


def test_dataset_path(tmp_path):
    torch.manual_seed(0)
    model = make_model('lora', with_encoders=True)
    # Both 3:2, so they share an aspect-ratio bucket; a mask on the first.
    directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], CAPTIONS)
    top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}

    # Micro-batch size 1 and 2 accumulation steps: one step holds both images, as two micro-batches.
    loader = cache_and_load(model, tmp_path, top, directory, micro_batch_size=1, gradient_accumulation_steps=2)
    assert len(loader.dataset) == 1 and len(loader) == 2   # steps, micro-batches
    # Caching unloads the VAE and text encoder; training doesn't need them.
    assert model.vae._model is None
    assert model.text_encoders[0]._model is None

    masked = []
    for _ in range(2):
        micro_batch = next(loader)
        (latents, *_), (_, mask) = micro_batch
        assert latents.shape[:2] == (1, LATENT_CHANNELS) and torch.isfinite(latents).all()
        # The step is collated before it is split into micro-batches, so the image without a mask gets all ones.
        masked.append(bool((mask < 1).any()))
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    assert sorted(masked) == [False, True]
    check_trainable(model, 'lora')


def test_adapter_saving(tmp_path):
    torch.manual_seed(0)
    model = make_model('lora')
    saved = check_adapter_saving(model, tmp_path, key_prefix='diffusion_model.')   # ComfyUI format
    assert any('lora_A' in k for k in saved) and any('lora_B' in k for k in saved)


def test_full_model_saving(tmp_path):
    torch.manual_seed(0)
    model = make_model('full')
    # ComfyUI's format, unprefixed. Loading it back through load_diffusion_model doesn't work for the tiny model:
    # ComfyUI recognizes Z-Image by its real width.
    check_full_model_saving(model, tmp_path, key_prefix='')
