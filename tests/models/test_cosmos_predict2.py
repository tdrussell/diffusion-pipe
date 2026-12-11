"""Cosmos-Predict2 / Anima: a training forward + backward pass runs, with a tiny randomly initialized model.

No weight files are needed. The VAE and text encoder are never loaded: the batch provides latents and text
embeddings directly, as if they came from the cache. Both are image models, so latents always have 1 frame.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import cosmos_predict2  # noqa: E402
from tests.models.training_step import check_gradients, run_training_step  # noqa: E402

pytestmark = pytest.mark.gpu

# Path config values only select the variant. Nothing should ever open them.
NOT_LOADED = '/nonexistent/weights-are-not-loaded-in-tests'

TEXT_DIM = 64
TINY_DIT = dict(model_channels=128, num_blocks=2, num_heads=2, crossattn_emb_channels=TEXT_DIM)
# Anima only. target_dim must equal crossattn_emb_channels.
TINY_LLM_ADAPTER = dict(source_dim=TEXT_DIM, target_dim=TEXT_DIM, model_dim=TEXT_DIM, num_layers=1, num_heads=2)

BATCH_SIZE = 2
# Non-square, to catch height/width mix-ups. Must be a multiple of patch_spatial (2).
LATENT_H, LATENT_W = 8, 6
SPATIAL_COMPRESSION = 8
LATENT_CHANNELS = 16


def make_config(variant, adapter):
    # The config as it looks after train.py's set_config_defaults().
    model_config = {
        'type': variant,
        'dtype': torch.bfloat16,
        'vae_path': NOT_LOADED,
        'transformer_path': NOT_LOADED,
    }
    if variant == 'anima':
        model_config['llm_path'] = NOT_LOADED
    else:
        model_config['t5_path'] = NOT_LOADED
    config = {'model': model_config, 'optimizer': {'type': 'adamw', 'lr': 1e-4}}
    if adapter == 'lora':
        config['adapter'] = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.bfloat16}
    return config


def make_batch(model, with_mask):
    """A collated batch in the format the dataset produces from cache (cache_text_embeddings=true)."""
    captions = ['a photo of a cat', 'a long caption about a dog sitting on a red couch in the afternoon sun']
    assert len(captions) == BATCH_SIZE
    batch_encoding = cosmos_predict2._tokenize(model.tokenizer, captions)
    t5_batch_encoding = cosmos_predict2._tokenize(model.t5_tokenizer, captions)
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
        'caption': captions,
    }


@pytest.mark.parametrize('with_mask', [False, True], ids=['no_mask', 'mask'])
@pytest.mark.parametrize('adapter', ['lora', 'full'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_training_step(variant, adapter, with_mask):
    assert cosmos_predict2.AUTOCAST_DTYPE is torch.bfloat16, (
        'models.cosmos_predict2 was imported before tests/models/conftest.py set AUTOCAST_DTYPE'
    )
    torch.manual_seed(0)
    config = make_config(variant, adapter)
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

    loss = run_training_step(model, make_batch(model, with_mask))

    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    params = list(model.transformer.named_parameters())
    check_gradients(params)
    trainable = [name for name, p in params if p.requires_grad]
    if adapter == 'lora':
        assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
    else:
        assert len(trainable) == len(params)

    # Training from cached inputs must not load the VAE or text encoder.
    assert model._vae is None
    assert model._text_encoder is None
