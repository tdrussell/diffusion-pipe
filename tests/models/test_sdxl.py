"""SDXL: training steps with tiny random models (a UNet with SDXL's block structure, two CLIP text encoders, which
train, and a VAE), text as ComfyUI gives it to the UNet, dataset_v2 caching (latents only: captions go to the
text encoders in the first layer), and saving (Kohya LoRAs, original-format checkpoints).

Not ImageModelTests: those assume cached text embeddings."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

import safetensors.torch  # noqa: E402

from dataset_v2.spec import LatentEncodeBatch  # noqa: E402
from models import sdxl  # noqa: E402
from tests.models.dataset_path import cache_and_load, check_spec_pickles, encode_like_dataset_v2, write_image_dataset  # noqa: E402
from tests.models.image_model_tests import BATCH_SIZE, CAPTIONS, NOT_LOADED  # noqa: E402
from tests.models.legacy_differential import preprocess_legacy_and_v2  # noqa: E402
from tests.models.saving import _save, save_full_model  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    CHECKPOINT_CONFIGS, check_gradients, check_pipeline_stage_boundaries, run_forward, run_micro_batch, run_training_step,
)
from utils.pipeline import get_activation_checkpoint_func  # noqa: E402

pytestmark = pytest.mark.gpu

CLIP_L_DIM, CLIP_G_DIM, CLIP_G_PROJECTION = 32, 64, 32
TIME_EMBED_DIM = 8
# SDXL's structure (block types, 2 resnets per down block, 3 per up block, the add_embedding's text_time inputs), tiny.
UNET = dict(
    sample_size=32, in_channels=4, out_channels=4, layers_per_block=2, block_out_channels=(32, 64, 64),
    down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D', 'CrossAttnDownBlock2D'),
    up_block_types=('CrossAttnUpBlock2D', 'CrossAttnUpBlock2D', 'UpBlock2D'),
    attention_head_dim=(2, 4, 4), transformer_layers_per_block=(1, 1, 2), cross_attention_dim=CLIP_L_DIM + CLIP_G_DIM,
    addition_embed_type='text_time', addition_time_embed_dim=TIME_EMBED_DIM,
    projection_class_embeddings_input_dim=6 * TIME_EMBED_DIM + CLIP_G_PROJECTION, use_linear_projection=True,
)
CLIP_COMMON = dict(vocab_size=49408, max_position_embeddings=77, num_hidden_layers=3, num_attention_heads=2,
                   bos_token_id=49406, eos_token_id=49407, pad_token_id=49407)
CLIP_L = dict(CLIP_COMMON, hidden_size=CLIP_L_DIM, intermediate_size=64, hidden_act='quick_gelu')
CLIP_G = dict(CLIP_COMMON, hidden_size=CLIP_G_DIM, intermediate_size=128, hidden_act='gelu',
              projection_dim=CLIP_G_PROJECTION)
VAE = dict(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 32, 32, 32), layers_per_block=2,
           down_block_types=('DownEncoderBlock2D',) * 4, up_block_types=('UpDecoderBlock2D',) * 4,
           scaling_factor=0.13025)
LATENT_H, LATENT_W = 8, 6
LONG_CAPTION = ' '.join(['a photo of a red cat sitting on the grass'] * 12)   # more than 75 tokens: 2 chunks

# The last CLIP-L layer and final norm: SDXL takes its penultimate hidden states.
UNUSED_FULL = {f'text_encoder.text_model.encoder.layers.{CLIP_L["num_hidden_layers"] - 1}.{p}' for p in (
    'self_attn.k_proj.weight', 'self_attn.k_proj.bias', 'self_attn.v_proj.weight', 'self_attn.v_proj.bias',
    'self_attn.q_proj.weight', 'self_attn.q_proj.bias', 'self_attn.out_proj.weight', 'self_attn.out_proj.bias',
    'layer_norm1.weight', 'layer_norm1.bias', 'mlp.fc1.weight', 'mlp.fc1.bias', 'mlp.fc2.weight', 'mlp.fc2.bias',
    'layer_norm2.weight', 'layer_norm2.bias')} | {'text_encoder.text_model.final_layer_norm.weight',
                                                  'text_encoder.text_model.final_layer_norm.bias'}


def make_config(adapter):
    config = {
        'model': {'type': 'sdxl', 'dtype': torch.bfloat16, 'checkpoint_path': NOT_LOADED},
        'optimizer': {'type': 'adamw', 'lr': 1e-4},
    }
    if adapter == 'lora':
        config['adapter'] = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.bfloat16}
    return config


def make_model(adapter, with_vae=True):
    model = sdxl.SDXLPipeline(make_config(adapter))
    model.init_random_diffusion_model(UNET, CLIP_L, CLIP_G)
    if with_vae:
        model.init_random_vae(**VAE)
    if adapter == 'lora':
        model.configure_adapter(model.config['adapter'])
    for module in (model.unet, model.text_encoder, model.text_encoder_2):
        module.to('cuda')
    return model


def make_batch(with_mask, captions=CAPTIONS):
    pixel_h, pixel_w = LATENT_H * 8, LATENT_W * 8
    mask = None
    if with_mask:
        mask = torch.ones(len(captions), pixel_h, pixel_w)
        mask[:, :, : pixel_w // 2] = 0
    return {'latents': torch.randn(len(captions), 4, LATENT_H, LATENT_W), 'mask': mask, 'caption': list(captions)}


def trainable_params(model):
    return [(p.original_name, p) for m in (model.unet, model.text_encoder, model.text_encoder_2)
            for p in m.parameters()]


def check_trainable(model, adapter):
    params = trainable_params(model)
    check_gradients(params, unused=UNUSED_FULL if adapter == 'full' else ())
    trainable = [name for name, p in params if p.requires_grad]
    if adapter == 'lora':
        assert all('lora_' in name for name in trainable)
        # The text encoders train too.
        assert any(n.startswith('text_encoder.') for n in trainable) and any(n.startswith('text_encoder_2.') for n in trainable)
    else:
        assert len(trainable) == len(params)


@pytest.mark.parametrize('with_mask', [False, True], ids=['no_mask', 'mask'])
@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_training_step(adapter, with_mask):
    torch.manual_seed(0)
    model = make_model(adapter)
    loss = run_training_step(model, make_batch(with_mask, captions=[CAPTIONS[0], LONG_CAPTION]))
    assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
    check_trainable(model, adapter)


@pytest.mark.parametrize('checkpointing', list(CHECKPOINT_CONFIGS))
def test_training_step_activation_checkpointing(checkpointing):
    torch.manual_seed(0)
    model = make_model('lora')
    checkpoint_func = get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing])
    loss = run_training_step(model, make_batch(True), checkpoint_func=checkpoint_func)
    assert torch.isfinite(loss)
    check_trainable(model, 'lora')


@pytest.mark.parametrize('adapter', ['lora', 'full'])
def test_pipeline_stage_boundaries(adapter):
    torch.manual_seed(0)
    check_pipeline_stage_boundaries(make_model(adapter), make_batch(True, captions=[CAPTIONS[0], LONG_CAPTION]))


def test_lora_leaves_out_unused_clip_l_layer():
    model = make_model('lora')
    last = f'text_model.encoder.layers.{CLIP_L["num_hidden_layers"] - 1}.'
    names = [n for n, _ in model.text_encoder.named_parameters() if 'lora_' in n]
    assert names and not [n for n in names if last in n]
    assert any(last in n for n, _ in model.text_encoder_2.named_parameters() if 'lora_' in n)


@torch.no_grad()
def test_layers_match_diffusers_unet():
    # The pipeline layers compute what Diffusers' UNet computes, with the text and pooled conditioning the first
    # layer builds.
    torch.manual_seed(0)
    model = make_model('full')
    batch = make_batch(False, captions=[CAPTIONS[0], LONG_CAPTION])
    torch.manual_seed(1)
    (x, t, ids_l, ids_g, time_ids, text_mask), _ = model.prepare_inputs(batch, timestep_quantile=0.5)
    inputs = tuple(a.cuda() for a in (x, t, ids_l, ids_g, time_ids, text_mask))
    layers = model.to_layers()
    h = inputs
    for layer in layers:
        h = layer(h)
    ours = h[0].float()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        ehs, pooled = layers[0].get_text_conditioning(inputs[2], inputs[3])
        reference = model.unet(inputs[0], inputs[1], encoder_hidden_states=ehs, encoder_attention_mask=inputs[5],
                               added_cond_kwargs={'text_embeds': pooled, 'time_ids': inputs[4]}).sample.float()
    # Same kernels, same order: equal up to noise. The mid block in the wrong order (resnet, resnet, attention, as
    # before 2026-12-12) is 3% off.
    assert ((ours - reference).norm() / reference.norm()).item() < 1e-3


def test_tokenization_as_comfyui():
    # ComfyUI's SDXL tokenizers: chunks of 77 (start, up to 75 tokens, end, padding); CLIP-L pads with the end token,
    # CLIP-G with 0. A shorter caption gets empty chunks up to the batch's most, masked.
    import comfy.sdxl_clip
    model = sdxl.SDXLPipeline(make_config('lora'))
    ids_l, ids_g, mask = model.tokenize(['a cat', LONG_CAPTION])
    assert ids_l.shape == ids_g.shape == mask.shape == (2, 2 * 77)
    assert mask[0].tolist() == [True] * 77 + [False] * 77 and mask[1].all()
    comfy_tokens = comfy.sdxl_clip.SDXLTokenizer().tokenize_with_weights(LONG_CAPTION)
    assert ids_l[1].tolist() == [t for chunk in comfy_tokens['l'] for t, *_ in chunk]
    assert ids_g[1].tolist() == [t for chunk in comfy_tokens['g'] for t, *_ in chunk]
    # Parentheses are text, as ComfyUI reads them escaped; the escapes move ComfyUI's chunk boundaries.
    parens = ' '.join(['a red cat, (detailed:1.2) fur, by artist (name)'] * 8)
    parens_l, parens_g, _ = model.tokenize([parens])
    escaped = parens.replace('(', r'\(').replace(')', r'\)')
    comfy_tokens = comfy.sdxl_clip.SDXLTokenizer().tokenize_with_weights(escaped)
    assert len(comfy_tokens['l']) == 2
    assert parens_l[0].tolist() == [t for chunk in comfy_tokens['l'] for t, *_ in chunk]
    assert parens_g[0].tolist() == [t for chunk in comfy_tokens['g'] for t, *_ in chunk]
    n = 2 + 2   # 'a cat': start, 2 tokens, end
    assert ids_l[0, 0] == 49406 and ids_l[0, n - 1] == 49407
    assert (ids_l[0, n:77] == 49407).all() and (ids_g[0, n:77] == 0).all()
    # The empty chunk after it: start, end, padding.
    assert ids_l[0, 77:79].tolist() == [49406, 49407] and (ids_g[0, 79:] == 0).all()


@torch.no_grad()
def test_chunk_padding_is_invisible():
    # A one-chunk caption's prediction is the same alone as next to a two-chunk caption (padded with an empty,
    # masked chunk), as at inference, where each prompt is encoded alone.
    torch.manual_seed(0)
    model = make_model('lora')
    outputs = []
    for captions in ([CAPTIONS[0], CAPTIONS[0]], [CAPTIONS[0], LONG_CAPTION]):
        torch.manual_seed(1)
        batch = make_batch(False, captions=captions)
        outputs.append(run_forward(model, batch)[0][0][0].float())
    torch.testing.assert_close(outputs[0], outputs[1], atol=2e-2, rtol=2e-2)


def test_spec():
    model = sdxl.SDXLPipeline(make_config('lora'))
    spec = model.get_dataset_spec()
    assert spec.text_encoders == [] and not spec.supports_video
    check_spec_pickles(model)


@torch.no_grad()
def test_v2_latents_match_legacy(tmp_path):
    torch.manual_seed(0)
    model = make_model('lora')
    legacy, v2 = preprocess_legacy_and_v2(model, tmp_path, (LATENT_W * 8, LATENT_H * 8, 1))
    spec = model.get_dataset_spec()
    spec.load_vae('cuda')
    torch.manual_seed(0)   # the VAE function samples the latent distribution
    legacy_latents = model.get_call_vae_fn(model.get_vae())(legacy.pixels)['latents'].cpu()
    torch.manual_seed(0)
    v2_latents = spec.encode_latents(LatentEncodeBatch(v2.pixels.to('cuda'), [None, None], [[], []], [False] * 2))['latents'].cpu()
    # float32 VAE: caching divides by 255 on the GPU, a last-bit difference (see the Cosmos-Predict2 test).
    torch.testing.assert_close(v2_latents, legacy_latents, atol=1e-3, rtol=0)


def test_training_step_from_encoders():
    torch.manual_seed(0)
    model = make_model('lora')
    pixels = torch.randint(0, 256, (BATCH_SIZE, 3, 1, LATENT_H * 8, LATENT_W * 8), dtype=torch.uint8)
    batch = encode_like_dataset_v2(model, pixels, CAPTIONS, [None] * BATCH_SIZE)
    assert batch['latents'].shape == (BATCH_SIZE, 4, LATENT_H, LATENT_W) and batch['caption'] == CAPTIONS
    loss = run_training_step(model, batch)
    assert torch.isfinite(loss)
    check_trainable(model, 'lora')


def test_dataset_path(tmp_path):
    torch.manual_seed(0)
    model = make_model('lora')
    directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], CAPTIONS)
    top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}
    loader = cache_and_load(model, tmp_path, top, directory, micro_batch_size=2, gradient_accumulation_steps=1)
    micro_batch = next(loader)
    (latents, _, ids_l, ids_g, _, _), (_, mask) = micro_batch
    assert latents.shape[0] == 2 and ids_l.shape == ids_g.shape and ids_l.shape[1] == 77
    loss = run_micro_batch(model, micro_batch)
    assert torch.isfinite(loss)
    check_trainable(model, 'lora')


def test_adapter_saving_round_trip(tmp_path):
    # Kohya format (lora_unet_ / lora_te1_ / lora_te2_ keys), loaded back by load_adapter_weights into a fresh model.
    torch.manual_seed(0)
    model = make_model('lora')
    with torch.no_grad():
        for _, p in trainable_params(model):
            if p.requires_grad:
                p.normal_()
    snapshot = {name: p.detach().float().cpu() for name, p in trainable_params(model) if p.requires_grad}
    save_dir, _ = _save(model, tmp_path, is_adapter=True, save_dtype=torch.float32)
    saved = safetensors.torch.load_file(save_dir / 'lora.safetensors')
    prefixes = {k.split('_', 2)[1] for k in saved if k.startswith('lora_')}
    assert prefixes == {'unet', 'te1', 'te2'}, prefixes

    config = make_config('lora')
    config['adapter']['init_from_existing'] = str(save_dir)
    fresh = sdxl.SDXLPipeline(config)
    fresh.init_random_diffusion_model(UNET, CLIP_L, CLIP_G)
    fresh.configure_adapter(config['adapter'])   # does nothing: load_adapter_weights creates the LoRA
    fresh.load_adapter_weights(save_dir)
    loaded = {p.original_name: p.detach().float().cpu() for _, p in trainable_params(fresh) if 'lora_' in p.original_name}
    assert set(loaded) == set(snapshot)
    for name, value in snapshot.items():
        torch.testing.assert_close(loaded[name], value, msg=name)


@torch.no_grad()
def test_full_model_saving_round_trip(tmp_path):
    # The original SDXL checkpoint format; Diffusers' single-file converters (what from_single_file uses) read it back
    # into the same weights.
    from diffusers.loaders.single_file_utils import (
        convert_ldm_unet_checkpoint, convert_ldm_vae_checkpoint, convert_open_clip_checkpoint,
    )
    torch.manual_seed(0)
    model = make_model('full')
    _, saved, _ = save_full_model(model, tmp_path, save_dtype=torch.float32)
    assert {k.split('.')[0] for k in saved} == {'model', 'first_stage_model', 'conditioner'}

    unet = convert_ldm_unet_checkpoint(saved, dict(model.unet.config))
    for name, p in model.unet.state_dict().items():
        torch.testing.assert_close(unet[name].float(), p.float().cpu(), msg=name)
    vae = convert_ldm_vae_checkpoint(saved, dict(model.get_vae().config))
    for name, p in model.get_vae().state_dict().items():
        torch.testing.assert_close(vae[name].float(), p.float().cpu(), msg=name)
    te1 = {k[len('conditioner.embedders.0.transformer.'):]: v for k, v in saved.items()
           if k.startswith('conditioner.embedders.0.transformer.')}
    for name, p in model.text_encoder.state_dict().items():
        if name in te1:
            torch.testing.assert_close(te1[name].float(), p.float().cpu(), msg=name)
    te2 = convert_open_clip_checkpoint(model.text_encoder_2, saved, prefix='conditioner.embedders.1.model.')
    for name, p in model.text_encoder_2.state_dict().items():
        if name in te2:
            torch.testing.assert_close(te2[name].float(), p.float().cpu(), msg=name)
