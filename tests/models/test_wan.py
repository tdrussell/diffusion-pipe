"""Wan 2.1 / 2.2: the shared tests for ComfyUI models (comfy_image_model_tests.py) for text-to-video, which also
trains on images, plus video and image-to-video tests. Tiny random models.

The variant is detected from the diffusion model file's tensor names and shapes (in the pipeline's constructor, which
never loads weights), so each variant gets a small file with zeros in the layout of a tiny model of that variant;
init_random_diffusion_model then builds the same tiny model with random weights.
"""

import atexit
import shutil
import tempfile
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

import safetensors.torch  # noqa: E402

from models import wan  # noqa: E402
from tests.dataset_v2.make_testdata import write_video  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from tests.models.dataset_path import cache_and_load, encode_like_dataset_v2  # noqa: E402
from tests.models.image_model_tests import BATCH_SIZE, CAPTIONS, NOT_LOADED  # noqa: E402
from tests.models.training_step import check_pipeline_stage_boundaries, run_micro_batch, run_training_step  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64
# A SentencePiece model in the repo whose pad / end tokens are 0 / 1, as UMT5's (stored in its weight file): T5's.
SPIECE_MODEL = 'configs/t5_old/spiece.model'
# The tiny CLIP vision encoder: 28 x 28 images in 14 x 14 patches, so 4 patch tokens and a class token.
CLIP_IMAGE_SIZE = 28
CLIP_TOKENS = (CLIP_IMAGE_SIZE // 14) ** 2 + 1
# The tiny diffusion model. Head size 64.
TINY_UNET = dict(dim=128, ffn_dim=256, num_heads=2, num_layers=2, text_dim=TEXT_DIM)

_STUB_DIR = Path(tempfile.mkdtemp(prefix='wan_test_'))
atexit.register(shutil.rmtree, _STUB_DIR, ignore_errors=True)

# What the tiny model of each variant looks like to ComfyUI's WanModel.
STUB_CONFIGS = {
    'wan': dict(model_type='t2v', in_dim=16, out_dim=16),
    'wan_i2v': dict(model_type='i2v', in_dim=36, out_dim=16),
    'wan_flf2v': dict(model_type='i2v', in_dim=36, out_dim=16, flf_pos_embed_token_number=2 * CLIP_TOKENS),
    'wan2.2_i2v': dict(model_type='t2v', in_dim=36, out_dim=16),
    'wan2.2_5b': dict(model_type='t2v', in_dim=48, out_dim=48),
}


def weights_stub(variant):
    """A diffusion model file with the tensor names and shapes of the variant's tiny model (all zeros)."""
    path = _STUB_DIR / f'{variant}.safetensors'
    if not path.exists():
        import comfy.ldm.wan.model
        import comfy.ops
        with torch.device('meta'):
            model = comfy.ldm.wan.model.WanModel(**TINY_UNET, **STUB_CONFIGS[variant], operations=comfy.ops.disable_weight_init)
        state_dict = {k: torch.zeros(v.shape, dtype=torch.bfloat16) for k, v in model.state_dict().items()}
        safetensors.torch.save_file(state_dict, path)
    return str(path)


class WanTests(ComfyImageModelTests):
    pipeline_class = wan.WanPipeline
    model_type = 'wan'
    text_encoder_type = 'wan'
    variant = 'wan'
    latent_channels = 16
    spatial_compression = 8
    latent_frames = 1
    text_dim = TEXT_DIM
    # The full model is saved without a prefix, as ComfyUI's Wan files.
    full_model_key_prefix = ''

    def model_config(self):
        config = {**super().model_config(), 'diffusion_model': weights_stub(self.variant)}
        if STUB_CONFIGS[self.variant]['model_type'] == 'i2v':
            config['clip_vision'] = NOT_LOADED
        return config

    def init_random_diffusion_model(self, model):
        flf = STUB_CONFIGS[self.variant].get('flf_pos_embed_token_number')
        model.init_random_diffusion_model(**TINY_UNET, **({'flf_pos_embed_token_number': flf} if flf else {}))

    def init_random_encoders(self, model):
        model.init_random_vae(dim=32)
        # UMT5-XXL, narrow. ComfyUI's T5 uses the last hidden state.
        model.init_random_text_encoder(SPIECE_MODEL, vocab_size=32000, d_model=TEXT_DIM, d_ff=128, d_kv=32,
                                       num_heads=2, num_layers=2)
        if model.clip_vision is not None:
            model.init_random_clip_vision(num_hidden_layers=2, intermediate_size=128, image_size=CLIP_IMAGE_SIZE)

    def encoders_loaded(self, model):
        return super().encoders_loaded(model) or (model.clip_vision is not None and model.clip_vision._model is not None)

    def encoder_modules(self, model):
        modules = super().encoder_modules(model)
        if model.clip_vision is not None:
            modules.append(model.clip_vision.model)
        return modules

    def make_batch(self, with_mask, lengths=(5, 40)):
        batch = super().make_batch(with_mask, lengths)
        config = STUB_CONFIGS[self.variant]
        if config['in_dim'] != config['out_dim']:
            batch['y'] = torch.randn(self.latent_shape(BATCH_SIZE))
        if config['model_type'] == 'i2v':
            images = 2 if 'flf_pos_embed_token_number' in config else 1
            batch['clip_fea'] = torch.randn(BATCH_SIZE, images * CLIP_TOKENS, 1280, dtype=torch.bfloat16)
        return batch

    def video_pixels(self, frames=9):
        pixel_h, pixel_w = self.latent_h * self.spatial_compression, self.latent_w * self.spatial_compression
        return torch.randint(0, 256, (BATCH_SIZE, 3, frames, pixel_h, pixel_w), dtype=torch.uint8)


class TestWanT2V(WanTests):
    """Text-to-video (Wan 2.1 1.3B / 14B, Wan 2.2 A14B T2V), on images: the shared tests."""

    def test_removed_config_keys_rejected(self):
        config = self.make_config('lora')
        config['model'].update(ckpt_path='/x', transformer_dtype='float8')
        with pytest.raises(ValueError, match='the ckpt_path config key was removed'):
            self.pipeline_class(config)

    def test_unsupported_variant_rejected(self):
        with pytest.raises(ValueError, match='not supported'):
            wan.detect_variant({'head.modulation': (1, 2, 128), 'vace_patch_embedding.weight': (128, 96, 1, 2, 2)})

    def test_video_training_step(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        # 9 frames: 3 latent frames.
        batch = encode_like_dataset_v2(model, self.video_pixels(), CAPTIONS, [None] * BATCH_SIZE)
        assert batch['latents'].shape == (BATCH_SIZE, 16, 3, self.latent_h, self.latent_w)
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_text_padded_to_512(self):
        model = self.make_model('lora')
        embeds = [torch.randn(3, TEXT_DIM), torch.randn(7, TEXT_DIM)]
        masks = [torch.tensor([1, 1, 0]), torch.ones(7, dtype=torch.int64)]
        padded = wan.pad_text_embeds(embeds, masks)
        assert padded.shape == (2, 512, TEXT_DIM)
        assert torch.equal(padded[0, :2], embeds[0][:2]) and (padded[0, 2:] == 0).all()
        assert torch.equal(padded[1, :7], embeds[1]) and (padded[1, 7:] == 0).all()
        (_, _, text_embeds, _), _ = model.prepare_inputs(self.make_batch(with_mask=False))
        assert text_embeds.shape[1] == 512

    def test_video_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        videos = tmp_path / 'data' / 'videos'
        for i, caption in enumerate(CAPTIONS):
            write_video(str(videos / f'v{i}.mp4'), 96, 64, 16, 12)   # 12 frames at 16 fps: 9 frames, 3 latent frames
            (videos / f'v{i}.txt').write_text(caption)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3, 'frame_buckets': [1, 9]}
        loader = cache_and_load(model, tmp_path, top, {'path': str(videos)}, micro_batch_size=2,
                                gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (x, *_), _ = micro_batch
        assert x.shape[:3] == (2, 16, 3), x.shape
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'


class I2VTests(WanTests):
    """Image-to-video variants: videos only. The shared tests on hand-built batches, the encoder tests on videos."""
    latent_frames = 3

    def test_training_step_from_encoders(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        batch = encode_like_dataset_v2(model, self.video_pixels(), CAPTIONS, [None] * BATCH_SIZE)
        assert batch['latents'].shape == self.latent_shape(BATCH_SIZE)
        assert batch['y'].shape == batch['latents'].shape
        config = STUB_CONFIGS[self.variant]
        if config['model_type'] == 'i2v':
            images = 2 if 'flf_pos_embed_token_number' in config else 1
            assert batch['clip_fea'].shape == (BATCH_SIZE, images * CLIP_TOKENS, 1280)
        else:
            assert 'clip_fea' not in batch
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')
        for module in self.encoder_modules(model):
            assert all(p.grad is None for p in module.parameters()), f'{type(module).__name__} must stay frozen'

    @torch.no_grad()
    def test_conditioning_frames(self):
        # y encodes the first frame (and for first-last-frame the last), gray elsewhere, as ComfyUI's nodes.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        pixels = self.video_pixels()
        flf = 'flf_pos_embed_token_number' in STUB_CONFIGS[self.variant]
        expected = torch.full(pixels.shape, 0.5)
        expected[:, :, 0] = pixels[:, :, 0].float() / 255
        if flf:
            expected[:, :, -1] = pixels[:, :, -1].float() / 255
        model.get_dataset_spec().load_vae('cuda')
        y = model.get_call_vae_fn(model.get_vae())(pixels.float() / 255)['y']
        torch.testing.assert_close(y, model.vae_encode(expected.to('cuda', model.dtype)))
        # The 4-channel mask in front of y marks the given frames.
        (x, *_), _ = model.prepare_inputs(self.make_batch(with_mask=False))
        cond_mask = x[:, 16:20]
        assert (cond_mask[:, :, 0] == 1).all()
        assert (cond_mask[:, :, 1:-1] == 0).all()
        if flf:
            assert (cond_mask[:, :3, -1] == 0).all() and (cond_mask[:, 3, -1] == 1).all()
        else:
            assert (cond_mask[:, :, -1] == 0).all()

    def test_images_rejected(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        with pytest.raises(ValueError, match='videos only'):
            encode_like_dataset_v2(model, self.video_pixels(frames=1), CAPTIONS, [None] * BATCH_SIZE)

    def test_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        videos = tmp_path / 'data' / 'videos'
        for i, caption in enumerate(CAPTIONS):
            write_video(str(videos / f'v{i}.mp4'), 96, 64, 16, 12)
            (videos / f'v{i}.txt').write_text(caption)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3, 'frame_buckets': [9]}
        loader = cache_and_load(model, tmp_path, top, {'path': str(videos)}, micro_batch_size=2,
                                gradient_accumulation_steps=1)
        assert not self.encoders_loaded(model)
        micro_batch = next(loader)
        (x, *_), _ = micro_batch
        assert x.shape[:3] == (2, 36, 3), x.shape
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_v2_encoding_matches_legacy(self, tmp_path):
        pytest.skip('compares image preprocessing; image-to-video trains on videos only (covered by TestWanT2V)')


class TestWanI2V(I2VTests):
    """Wan 2.1 I2V: CLIP vision features of the first frame."""
    variant = 'wan_i2v'


class TestWanFLF2V(I2VTests):
    """Wan 2.1 first-last-frame: CLIP vision features of both frames."""
    variant = 'wan_flf2v'


class TestWan22I2V(I2VTests):
    """Wan 2.2 A14B I2V: no CLIP vision."""
    variant = 'wan2.2_i2v'


class TestWan22_5B:
    """Wan 2.2 TI2V 5B, text-to-video: the 48-channel latents of the Wan 2.2 VAE (16x). Only the diffusion model's
    training step: ComfyUI builds the Wan 2.2 VAE at its full width."""

    def make_model(self, adapter):
        tests = WanTests()
        tests.variant = 'wan2.2_5b'
        tests.latent_channels = 48
        tests.spatial_compression = 16
        model = tests.make_model(adapter)
        return tests, model

    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step(self, adapter):
        torch.manual_seed(0)
        tests, model = self.make_model(adapter)
        assert model.name == 'wan2.2_5b' and model.framerate == 24 and model.pixels_round_to_multiple == 32
        loss = run_training_step(model, tests.make_batch(with_mask=True))
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        tests.check_trainable(model, adapter)

    def test_pipeline_stage_boundaries(self):
        torch.manual_seed(0)
        tests, model = self.make_model('lora')
        check_pipeline_stage_boundaries(model, tests.make_batch(with_mask=True))
