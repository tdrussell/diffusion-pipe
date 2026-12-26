"""Cosmos-Predict2 / Anima: a training forward + backward pass runs, with tiny randomly initialized models.

No weight files are needed. Both are image models, so latents always have 1 frame.

- test_training_step: the batch is hand-built in the cached format; the VAE and text encoder are never loaded.
- test_training_step_activation_checkpointing: the same, with each activation checkpointing mode train.py offers.
- test_pipeline_stage_boundaries: training would also work with a pipeline stage boundary between any two layers.
- test_training_step_from_encoders: the batch comes from the model's DatasetSpec encoders, run on a random VAE and
  text encoder, stored and loaded as dataset_v2 records and collated as dataset_v2 does, so what caching produces
  and what prepare_inputs consumes must agree.
- test_spec_pickles: the spec of a freshly built model pickles, as cache_dataset.py needs.
- test_dataset_path: a two-image dataset cached with the spec, loaded by TrainingDataset and TrainerDataLoader as
  train.py does, then a training step on each micro-batch. Everything but DeepSpeed and the spawned processes.
- test_free_ar_*: micro-batches of differently sized images (aspect-ratio bucketing off). They must give the same
  predictions, loss and gradients as training on each image alone.
- test_adapter_saving / test_full_model_saving: saving through utils.saver.Saver gives the expected keys, values and
  dtype; a saved adapter loads back with load_adapter_weights.
"""

import pytest
import safetensors.torch
import torch
from einops import rearrange


if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import cosmos_predict2  # noqa: E402
from models.wan_vae import Qwen2DVAE, WanVAE_  # noqa: E402
from tests.models.cosmos_predict2_tiny import (  # noqa: E402
    TEXT_DIM, TINY_DIT, TINY_LLM_ADAPTER, TINY_QWEN3, TINY_T5, TINY_VAE,
)
from tests.models.dataset_path import (  # noqa: E402
    cache_and_load, check_spec_pickles, encode_like_dataset_v2, write_image_dataset,
)
from tests.models.saving import check_adapter_saving, check_full_model_saving  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    CHECKPOINT_CONFIGS, check_gradients, check_matrix_optimizer_params, check_pipeline_stage_boundaries,
    run_micro_batch, run_training_step,
)
from utils.pipeline import SelectiveCheckpointLayer, get_activation_checkpoint_func  # noqa: E402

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


@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_matrix_optimizer_exclude(variant):
    model = make_model(variant, 'full')
    expected = [
        'x_embedder.proj.1.weight', 't_embedder.1.linear_1.weight', 't_embedder.1.linear_2.weight',
        'final_layer.linear.weight', 'final_layer.adaln_modulation.1.weight', 'final_layer.adaln_modulation.2.weight',
    ]
    allow_unmatched = ('llm_adapter.out_proj',)
    if variant == 'anima':
        expected += ['llm_adapter.embed.weight', 'llm_adapter.out_proj.weight']
        allow_unmatched = ()
    excluded = check_matrix_optimizer_params(model, model.transformer, allow_unmatched=allow_unmatched)
    assert sorted(excluded) == sorted(expected)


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
        (latents, *_), (_, mask, _) = micro_batch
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


@pytest.mark.parametrize('vae_2d', [False, True], ids=['wan3d', 'qwen2d'])
def test_vae_autodetect_and_encode(tmp_path, vae_2d):
    torch.manual_seed(0)
    # Build a tiny random VAE (stored as fp32 on disk, like Qwen2D_VAE.safetensors), save it, and verify loading
    # through vae_path autodetects the architecture and casts it to model.dtype.
    src_vae = cosmos_predict2._video_vae(z_dim=LATENT_CHANNELS, vae_2d=vae_2d, **TINY_VAE)
    vae_path = tmp_path / ('qwen2d.safetensors' if vae_2d else 'wan3d.safetensors')
    safetensors.torch.save_file({k: v.float().contiguous() for k, v in src_vae.state_dict().items()}, vae_path)

    config = make_config('anima', 'lora')
    config['model']['vae_path'] = str(vae_path)
    model = cosmos_predict2.CosmosPredict2Pipeline(config)
    model._load_vae_to('cuda')

    expected_cls = Qwen2DVAE if vae_2d else WanVAE_
    assert isinstance(model.get_vae(), expected_cls)
    assert next(model.get_vae().parameters()).dtype == torch.bfloat16

    pixel_h, pixel_w = LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION
    pixels = torch.rand(BATCH_SIZE, 3, 1, pixel_h, pixel_w)
    out = model._vae_encode(pixels)
    latents = out['latents']
    assert latents.shape == (BATCH_SIZE, LATENT_CHANNELS, 1, LATENT_H, LATENT_W)
    assert latents.dtype == torch.bfloat16
    assert torch.isfinite(latents).all()

    decoded = model.get_vae().decode(latents, model.vae.scale)
    assert decoded.shape == (BATCH_SIZE, 3, 1, pixel_h, pixel_w)
    assert torch.isfinite(decoded).all()


def test_qwen2d_training_step_from_encoders():
    torch.manual_seed(0)
    model = make_model('anima', 'lora', cache_text_embeddings=True)
    model.init_random_vae(vae_2d=True, **TINY_VAE)
    model.init_random_text_encoder(**TINY_QWEN3)
    assert isinstance(model.get_vae(), Qwen2DVAE)

    pixel_h, pixel_w = LATENT_H * SPATIAL_COMPRESSION, LATENT_W * SPATIAL_COMPRESSION
    pixels = torch.randint(0, 256, (BATCH_SIZE, 3, 1, pixel_h, pixel_w), dtype=torch.uint8)
    batch = encode_like_dataset_v2(model, pixels, CAPTIONS, [None] * BATCH_SIZE)

    assert batch['latents'].shape == (BATCH_SIZE, LATENT_CHANNELS, 1, LATENT_H, LATENT_W)
    assert batch['latents'].dtype == torch.bfloat16
    assert torch.isfinite(batch['latents']).all()

    loss = run_training_step(model, batch)
    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, 'lora')


@pytest.mark.parametrize('compile_model', [False, True], ids=['eager', 'compiled'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_trimmed_pipeline_matches_full_dit_forward_and_grads(variant, compile_model):
    """Trimmed text tokens + precomputed 1D RoPE + flex_attention zero-pad sink match untrimmed 512-token MiniTrainDIT."""
    torch.manual_seed(0)
    model = make_model(variant, 'full')
    batch = make_batch(model, with_mask=False)

    # Full 512-token untrimmed reference through MiniTrainDIT.forward directly.
    torch.manual_seed(42)
    features_trimmed, (target, _) = model.prepare_inputs(batch)
    noisy_latents = features_trimmed[0].cuda()
    timesteps = features_trimmed[1].cuda()
    target = target.cuda()

    prompt_embeds_512 = batch['prompt_embeds'].cuda()
    attn_mask_512 = batch['attn_mask'].cuda()
    t5_ids_512 = batch['t5_input_ids'].cuda()
    t5_mask_512 = batch['t5_attn_mask'].cuda()

    with torch.autocast('cuda', dtype=torch.bfloat16):
        if variant == 'anima':
            cross_ref = model.transformer.llm_adapter(
                source_hidden_states=prompt_embeds_512,
                target_input_ids=t5_ids_512,
                target_attention_mask=t5_mask_512,
                source_attention_mask=attn_mask_512,
            )
            cross_ref = torch.where(t5_mask_512.bool().unsqueeze(-1), cross_ref, 0)
        else:
            cross_ref = prompt_embeds_512
        padding_mask = torch.zeros(
            noisy_latents.shape[0], 1, noisy_latents.shape[3], noisy_latents.shape[4],
            dtype=noisy_latents.dtype, device=noisy_latents.device,
        )
        out_ref = model.transformer(noisy_latents, timesteps, cross_ref, padding_mask=padding_mask)
    loss_ref = torch.nn.functional.mse_loss(out_ref.float(), target.float())
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in model.transformer.named_parameters()}
    for p in model.transformer.parameters():
        p.grad = None

    # Optimized pipeline layers (trimmed tokens, precomputed RoPE, flex_attention sink under compile).
    layers = model.to_layers()
    if compile_model:
        torch._dynamo.reset()
        for layer in layers:
            layer.compile(dynamic=True)

    x = tuple(t.cuda() for t in features_trimmed)
    assert x[2].shape[1] < TEXT_SEQ_LEN, 'expected short test captions to be trimmed below 512'
    for layer in layers:
        x = layer(x)
    loss_opt = torch.nn.functional.mse_loss(x.float(), target.float())
    loss_opt.backward()

    torch.testing.assert_close(x.float(), out_ref.float(), atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(loss_opt, loss_ref, atol=1e-2, rtol=1e-2)
    for n, p in model.transformer.named_parameters():
        assert p.grad is not None, f'missing grad for {n}'
        torch.testing.assert_close(p.grad.float(), grads_ref[n].float(), atol=5e-2, rtol=5e-2, msg=f'grad mismatch for {n}')


@pytest.mark.parametrize('compile_model', [False, True], ids=['eager', 'compiled'])
@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_selective_activation_checkpointing(adapter, compile_model):
    torch.manual_seed(0)
    model = make_model('anima', adapter)
    batch = make_batch(model, with_mask=False)
    features, (target, _) = model.prepare_inputs(batch)
    features = tuple(t.cuda() for t in features)
    target = target.cuda()

    layers = model.to_layers()
    checkpointable = set(model.checkpointable_layers)
    layers = [
        SelectiveCheckpointLayer(layer) if type(layer).__name__ in checkpointable else layer
        for layer in layers
    ]
    if compile_model:
        torch._dynamo.reset()
        for layer in layers:
            layer.compile(dynamic=True)

    x = features
    for layer in layers:
        x = layer(x)
    loss = torch.nn.functional.mse_loss(x.float(), target.float())
    loss.backward()
    assert torch.isfinite(loss)
    check_trainable(model, adapter)

    # Also verify no_grad eval works through SelectiveCheckpointLayer.
    with torch.no_grad():
        x_eval = features
        for layer in layers:
            x_eval = layer(x_eval)
    assert torch.isfinite(x_eval).all()


@pytest.mark.parametrize('cache_text_embeddings', [True, False], ids=['cached_te', 'uncached_te'])
def test_empty_captions_trimming(cache_text_embeddings):
    torch.manual_seed(0)
    model = make_model('anima', 'lora', cache_text_embeddings=cache_text_embeddings)
    if not cache_text_embeddings:
        model.init_random_text_encoder(**TINY_QWEN3)
        model.text_encoder.to('cuda')
    captions = ['', '']
    be = cosmos_predict2._tokenize(model.tokenizer, captions)
    t5_be = cosmos_predict2._tokenize(model.t5_tokenizer, captions)
    batch = {
        'latents': torch.randn(2, LATENT_CHANNELS, 1, LATENT_H, LATENT_W, dtype=torch.bfloat16),
        'mask': None,
        'prompt_embeds': torch.zeros(2, TEXT_SEQ_LEN, TEXT_DIM, dtype=torch.bfloat16),
        'attn_mask': be.attention_mask,
        't5_input_ids': t5_be.input_ids,
        't5_attn_mask': t5_be.attention_mask,
        'caption': captions,
    }
    loss = run_training_step(model, batch)
    assert loss.ndim == 0 and torch.isfinite(loss)


# Latent (H, W) of differently sized images. Different token counts, so that the shorter ones are padded.
FREE_AR_SIZES = [(8, 6), (4, 14)]


def make_free_ar_batch(model, with_mask, sizes=FREE_AR_SIZES):
    """make_batch with images of different sizes, which dataset_v2 collates into lists."""
    batch = make_batch(model, with_mask=False)
    batch['latents'] = [torch.randn(LATENT_CHANNELS, 1, h, w, dtype=torch.bfloat16) for h, w in sizes]
    if with_mask:
        batch['mask'] = [torch.ones(h * SPATIAL_COMPRESSION, w * SPATIAL_COMPRESSION) for h, w in sizes]
        batch['mask'][0][:, : batch['mask'][0].shape[1] // 2] = 0
    return batch


def from_strips(strips, sizes):
    """Inverse of cosmos_predict2.to_strips. sizes: [B, 2] tensor of (height, width) in patches."""
    return [
        rearrange(x[..., :h * w * 2], 'c t p (h w q) -> c t (h p) (w q)', h=h, w=w, q=2)
        for x, (h, w) in zip(strips, sizes.tolist(), strict=True)
    ]


def test_strips_round_trip():
    images = [torch.randn(3, 1, h, w) for h, w in FREE_AR_SIZES]
    sizes = torch.tensor(FREE_AR_SIZES) // 2
    strips = cosmos_predict2.to_strips(images)
    assert strips.shape == (2, 3, 1, 2, 2 * 14)
    for image, restored in zip(images, from_strips(strips, sizes), strict=True):
        assert torch.equal(image, restored)
    # Tokens are in the same order as the model's own patches: row by row.
    assert torch.equal(strips[0, :, 0, :, 2:4], images[0][:, 0, 0:2, 2:4])
    assert torch.equal(strips[0, :, 0, :, 6:8], images[0][:, 0, 2:4, 0:2])


@pytest.mark.parametrize('compile_model', [False, True], ids=['eager', 'compiled'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_free_ar_matches_single_images(variant, compile_model, monkeypatch):
    torch.manual_seed(0)
    # Low enough for the multiscale loss to apply to these tiny images.
    monkeypatch.setattr(cosmos_predict2, 'MULTISCALE_LOSS_THRESHOLD', 1)
    model = make_model(variant, 'full')
    model.multiscale_loss_weight = 0.5
    # fp32, so that rounding doesn't hide a wrong result.
    model.transformer.float()
    for cls in (cosmos_predict2.InitialLayer, cosmos_predict2.LLMAdapterLayer, cosmos_predict2.TransformerLayer, cosmos_predict2.FinalLayer):
        monkeypatch.setattr(cls, 'forward', torch.autocast('cuda', dtype=torch.float32)(cls.forward.__wrapped__))
    features, label = model.prepare_inputs(make_free_ar_batch(model, with_mask=True))
    features = tuple(x.cuda().float() if x.is_floating_point() else x.cuda() for x in features)
    label = tuple(x.cuda() for x in label)
    sizes = features[-1]
    assert (sizes * 2).tolist() == [list(x) for x in FREE_AR_SIZES]
    loss_fn = model.get_loss_fn()

    def run(layers, x, label):
        for layer in layers:
            x = layer(x)
        return x, loss_fn(x, label)

    # Reference: each image on its own, on the same-size code path.
    layers = model.to_layers()
    split = [from_strips(x, sizes) for x in (features[0], *label[::2])]
    outputs_ref, losses_ref = [], []
    for i, (latents, target, mask) in enumerate(zip(*split, strict=True)):
        x = (latents.unsqueeze(0), *(f[i:i + 1] for f in features[1:-1]))
        output, loss = run(layers, x, (target.unsqueeze(0), mask.unsqueeze(0)))
        outputs_ref.append(output)
        losses_ref.append(loss)
    loss_ref = torch.stack(losses_ref).mean()
    loss_ref.backward()
    grads_ref = {n: p.grad.clone() for n, p in model.transformer.named_parameters()}
    model.transformer.zero_grad()

    if compile_model:
        torch._dynamo.reset()
        for layer in layers:
            layer.compile(dynamic=True)
    output, loss = run(layers, features, label)
    loss.backward()

    for image, image_ref in zip(from_strips(output, sizes), outputs_ref, strict=True):
        torch.testing.assert_close(image, image_ref[0], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-4)
    for n, p in model.transformer.named_parameters():
        torch.testing.assert_close(p.grad, grads_ref[n], atol=1e-4, rtol=1e-2, msg=lambda m, n=n: f'{n}: {m}')


@pytest.mark.parametrize('loss_config', [{}, {'huber_delta': 0.5}, {'smooth_l1_beta': 0.5}], ids=['mse', 'huber', 'smooth_l1'])
@pytest.mark.parametrize('with_mask', [False, True], ids=['no_mask', 'mask'])
@pytest.mark.parametrize('multiscale_weight', [None, 0.5])
@pytest.mark.parametrize('free_ar', [False, True], ids=['same_size', 'free_ar'])
def test_loss_matches_2d_reference(free_ar, multiscale_weight, with_mask, loss_config, monkeypatch):
    # Between the side lengths of the two FREE_AR_SIZES, so that only the second image gets the multiscale loss.
    monkeypatch.setattr(cosmos_predict2, 'MULTISCALE_LOSS_THRESHOLD', 58)
    torch.manual_seed(0)
    model = cosmos_predict2.CosmosPredict2Pipeline(make_config('cosmos_predict2', 'lora'))
    model.config.update(loss_config)
    model.multiscale_loss_weight = multiscale_weight
    shapes = FREE_AR_SIZES if free_ar else [FREE_AR_SIZES[1]] * 2
    targets = [torch.randn(LATENT_CHANNELS, 1, h, w) for h, w in shapes]
    outputs = [torch.randn(LATENT_CHANNELS, 1, h, w, requires_grad=True) for h, w in shapes]
    masks = [torch.rand(1, 1, h, w) if with_mask else torch.ones(1, 1, h, w) for h, w in shapes]

    # Each image on its own in its 2D layout.
    losses = []
    for (h, w), output, target, mask in zip(shapes, outputs, targets, masks, strict=True):
        if 'huber_delta' in loss_config:
            loss = torch.nn.functional.huber_loss(output, target, reduction='none', delta=0.5)
        elif 'smooth_l1_beta' in loss_config:
            loss = torch.nn.functional.smooth_l1_loss(output, target, reduction='none', beta=0.5)
        else:
            loss = (output - target) ** 2
        loss = (loss * mask).mean()
        if multiscale_weight and (h * w) ** 0.5 * 8 >= 58:
            error = torch.nn.functional.avg_pool2d((output - target).squeeze(1), 2)
            loss = (loss + multiscale_weight * (error ** 2).mean()) / (1 + multiscale_weight)
        losses.append(loss)
    loss_ref = torch.stack(losses).mean()
    grads_ref = torch.autograd.grad(loss_ref, outputs)

    batched = cosmos_predict2.to_strips if free_ar else torch.stack
    output, target, mask = batched(outputs), batched(targets), batched(masks) if with_mask else torch.tensor([])
    if free_ar:
        # What the model predicts for padding, and the noise in its target, must not matter.
        n = shapes[0][0] * shapes[0][1] // 2
        padding = torch.zeros_like(target, dtype=torch.bool)
        padding[0, ..., n:] = True
        assert padding.any()
        output, target = output + 100 * padding, target - 100 * padding
    sizes = [torch.tensor(shapes) // 2] if free_ar else []
    loss = model.get_loss_fn()(output, (target, *sizes, mask))
    torch.testing.assert_close(loss, loss_ref)
    for grad, grad_ref in zip(torch.autograd.grad(loss, outputs), grads_ref, strict=True):
        torch.testing.assert_close(grad, grad_ref)


@pytest.mark.parametrize('checkpointing', [None, *CHECKPOINT_CONFIGS])
@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_free_ar_training_step(adapter, checkpointing):
    torch.manual_seed(0)
    model = make_model('anima', adapter)
    checkpoint_func = get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing]) if checkpointing else None
    loss = run_training_step(model, make_free_ar_batch(model, with_mask=True), checkpoint_func=checkpoint_func)
    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, adapter)


@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_free_ar_pipeline_stage_boundaries(variant):
    torch.manual_seed(0)
    model = make_model(variant, 'lora')
    check_pipeline_stage_boundaries(model, make_free_ar_batch(model, with_mask=False))


@pytest.mark.parametrize('compile_model', [False, True], ids=['eager', 'compiled'])
def test_free_ar_selective_activation_checkpointing(compile_model):
    torch.manual_seed(0)
    model = make_model('anima', 'lora')
    layers = [
        SelectiveCheckpointLayer(layer) if type(layer).__name__ in model.checkpointable_layers else layer
        for layer in model.to_layers()
    ]
    if compile_model:
        torch._dynamo.reset()
        for layer in layers:
            layer.compile(dynamic=True)
    # Every micro-batch has other lengths, and some have images of one size only.
    for sizes in (FREE_AR_SIZES, [(6, 8), (10, 6)], None, [(4, 4), (2, 18)]):
        batch = make_batch(model, with_mask=False) if sizes is None else make_free_ar_batch(model, with_mask=False, sizes=sizes)
        features, label = model.prepare_inputs(batch)
        x = tuple(t.cuda() for t in features)
        for layer in layers:
            x = layer(x)
        *targets, _ = label
        loss = model.get_loss_fn()(x, (*(t.cuda() for t in targets), torch.tensor([])))
        loss.backward()
        assert torch.isfinite(loss)
    check_trainable(model, 'lora')


def test_free_ar_very_long_images():
    # No limit on the number of patches along one side.
    torch.manual_seed(0)
    model = make_model('anima', 'lora')
    loss = run_training_step(model, make_free_ar_batch(model, with_mask=False, sizes=[(2, 1400), (1204, 2)]))
    assert torch.isfinite(loss)
    batch = make_batch(model, with_mask=False)
    batch['latents'] = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 1, 1204, 2, dtype=torch.bfloat16)
    assert torch.isfinite(run_training_step(model, batch))


def test_free_ar_flux_shift_per_image():
    # The timestep shift depends on each image's own token count.
    model = make_model('anima', 'lora')
    model.model_config['flux_shift'] = True
    sizes = [(8, 8), (64, 64)]
    (_, t, *_), _ = model.prepare_inputs(make_free_ar_batch(model, with_mask=False, sizes=sizes), timestep_quantile=0.5)
    for (h, w), t_i in zip(sizes, t, strict=True):
        batch = make_batch(model, with_mask=False)
        batch['latents'] = torch.randn(BATCH_SIZE, LATENT_CHANNELS, 1, h, w)
        (_, t_ref, *_), _ = model.prepare_inputs(batch, timestep_quantile=0.5)
        torch.testing.assert_close(t_i, t_ref[0])
    assert t[0] < t[1]


def test_free_ar_dataset_path(tmp_path):
    torch.manual_seed(0)
    model = make_model('anima', 'lora')
    model.init_random_vae(**TINY_VAE)
    model.init_random_text_encoder(**TINY_QWEN3)
    directory = write_image_dataset(tmp_path / 'data', [(96, 64), (64, 160)], CAPTIONS)
    loader = cache_and_load(model, tmp_path, {'resolutions': [64]}, directory, micro_batch_size=2, gradient_accumulation_steps=1)
    micro_batch = next(loader)
    features, (target, sizes, mask, _) = micro_batch
    assert sorted(sizes.tolist()) == [[3, 5], [6, 3]]
    assert target.shape == features[0].shape == (2, LATENT_CHANNELS, 1, 2, 2 * 18)
    assert mask.shape == (2, 1, 1, 2, 2 * 18)
    loss = run_micro_batch(model, micro_batch)
    assert torch.isfinite(loss)
    check_trainable(model, 'lora')
