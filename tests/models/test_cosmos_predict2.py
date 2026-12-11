"""Cosmos-Predict2 / Anima: a training forward + backward pass runs, with tiny randomly initialized models.

No weight files are needed. Both are image models, so latents always have 1 frame.

- test_training_step: the batch is hand-built in the cached format; the VAE and text encoder are never loaded.
- test_pipeline_stage_boundaries: training would also work with a pipeline stage boundary between any two layers.
- test_training_step_from_encoders: the batch comes from the model's real caching functions (get_call_vae_fn,
  get_call_text_encoder_fn) run on a random VAE and text encoder, so what caching produces and what
  prepare_inputs consumes must agree.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import cosmos_predict2  # noqa: E402
from tests.models.cosmos_predict2_tiny import (  # noqa: E402
    TEXT_DIM, TINY_DIT, TINY_LLM_ADAPTER, TINY_QWEN3, TINY_T5, TINY_VAE,
)
from tests.models.training_step import check_gradients, check_pipeline_stage_boundaries, run_training_step  # noqa: E402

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
def encode_like_dataset_manager(model, pixels, captions):
    """Run the model's caching functions the way utils.dataset.DatasetManager does, and collate the results into
    a training batch. pixels is what PreprocessMediaFile produces for images, stacked: (B, 3, 1, H, W) in [0, 1].
    """
    # DatasetManager moves whichever submodel it is about to use to the GPU, and results back to the CPU.
    vae = model.get_vae().to('cuda')
    batch = dict(model.get_call_vae_fn(vae)(pixels))
    for text_encoder in model.get_text_encoders():
        text_encoder.to('cuda')
        batch.update(model.get_call_text_encoder_fn(text_encoder)(captions, [False] * len(captions)))
    batch = {k: v.cpu() for k, v in batch.items()}
    batch['mask'] = None
    batch['caption'] = captions
    return batch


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

    pixels = torch.rand(BATCH_SIZE, 3, 1, LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION)
    batch = encode_like_dataset_manager(model, pixels, CAPTIONS)

    assert batch['latents'].shape == (BATCH_SIZE, LATENT_CHANNELS, 1, LATENT_H, LATENT_W)
    assert torch.isfinite(batch['latents']).all()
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
