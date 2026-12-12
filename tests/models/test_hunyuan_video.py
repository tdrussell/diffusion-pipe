"""HunyuanVideo: the shared tests for ComfyUI models (comfy_image_model_tests.py) on images, plus video, LoRAs of the
earlier format, and full-model saving that ComfyUI loads. Tiny random models, except the VAE: ComfyUI builds the
HunyuanVideo VAE at its real width, so it is built once per module."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

import safetensors.torch  # noqa: E402

from models import hunyuan_video  # noqa: E402
from tests.dataset_v2.make_testdata import write_video  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from tests.models.dataset_path import cache_and_load, encode_like_dataset_v2  # noqa: E402
from tests.models.image_model_tests import BATCH_SIZE, CAPTIONS  # noqa: E402
from tests.models.training_step import run_micro_batch, run_training_step  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64   # LLaVA-LLaMA-3's hidden size
CLIP_DIM = 32   # CLIP-L's
TINY_UNET = dict(hidden_size=128, num_heads=2, axes_dim=[16, 24, 24], depth=2, depth_single_blocks=2,
                 context_in_dim=TEXT_DIM, vec_in_dim=CLIP_DIM)

_vae_state_dict = None


def random_vae_state_dict():
    global _vae_state_dict
    if _vae_state_dict is None:
        import comfy.ldm.models.autoencoder
        from models.base import randomize_parameters
        ddconfig = {'double_z': True, 'z_channels': 16, 'resolution': 256, 'in_channels': 3, 'out_ch': 3, 'ch': 128,
                    'ch_mult': [1, 2, 4, 4], 'num_res_blocks': 2, 'attn_resolutions': [], 'dropout': 0.0,
                    'conv3d': True, 'time_compress': 4}
        vae = comfy.ldm.models.autoencoder.AutoencoderKL(ddconfig=ddconfig, embed_dim=16)
        randomize_parameters(vae)
        _vae_state_dict = vae.state_dict()
    return _vae_state_dict


class TestHunyuanVideo(ComfyImageModelTests):
    pipeline_class = hunyuan_video.HunyuanVideoPipeline
    model_type = 'hunyuan-video'
    text_encoder_type = 'hunyuan_video'
    latent_channels = 16
    spatial_compression = 8
    latent_frames = 1
    text_dim = TEXT_DIM
    # bfloat16 rounding: one element of 768 differs by ~0.027 (~0.26 when the text refiner averaged over the padding).
    padding_atol = 4e-2

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**TINY_UNET)

    def init_random_encoders(self, model):
        model._init_random_vae(random_vae_state_dict())
        # LLaVA-LLaMA-3: ComfyUI takes the third-to-last hidden state. head_dim (128) is fixed.
        model.init_random_text_encoder(
            dict(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
                 num_key_value_heads=1),
            dict(hidden_size=CLIP_DIM, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2),
        )

    def make_batch(self, with_mask, lengths=(5, 40)):
        return {**super().make_batch(with_mask, lengths), 'pooled_0': torch.randn(BATCH_SIZE, CLIP_DIM, dtype=torch.bfloat16)}

    def video_pixels(self, frames=9):
        pixel_h, pixel_w = self.latent_h * self.spatial_compression, self.latent_w * self.spatial_compression
        return torch.randint(0, 256, (BATCH_SIZE, 3, frames, pixel_h, pixel_w), dtype=torch.uint8)

    def test_removed_config_keys_rejected(self):
        config = self.make_config('lora')
        config['model'].update(transformer_path='/x.safetensors', llm_path='/y')
        with pytest.raises(ValueError, match='the transformer_path config key was removed'):
            self.pipeline_class(config)

    def test_video_training_step(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        # 9 frames: 3 latent frames.
        batch = encode_like_dataset_v2(model, self.video_pixels(), CAPTIONS, [None] * BATCH_SIZE)
        assert batch['latents'].shape == (BATCH_SIZE, 16, 3, self.latent_h, self.latent_w)
        assert batch['pooled_0'].shape == (BATCH_SIZE, CLIP_DIM)
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_video_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        videos = tmp_path / 'data' / 'videos'
        for i, caption in enumerate(CAPTIONS):
            write_video(str(videos / f'v{i}.mp4'), 96, 64, 24, 12)   # 12 frames at 24 fps: 9 frames
            (videos / f'v{i}.txt').write_text(caption)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3, 'frame_buckets': [1, 9]}
        loader = cache_and_load(model, tmp_path, top, {'path': str(videos)}, micro_batch_size=2,
                                gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (x, *_), _ = micro_batch
        assert x.shape[:3] == (2, 16, 3), x.shape
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_original_format_adapter_loads(self, tmp_path):
        # LoRAs of earlier versions: transformer. + the original model's parameter names. Build one from the model's
        # LoRA by renaming ComfyUI's names back to the original ones, and load it.
        torch.manual_seed(0)
        model = self.make_model('lora')
        renames = [('img_attn.qkv.', 'img_attn_qkv.'), ('txt_attn.qkv.', 'txt_attn_qkv.'),
                   ('img_attn.proj.', 'img_attn_proj.'), ('txt_attn.proj.', 'txt_attn_proj.'),
                   ('_mod.lin.', '_mod.linear.'), ('mlp.0.', 'mlp.fc1.'), ('mlp.2.', 'mlp.fc2.'),
                   ('.modulation.lin.', '.modulation.linear.')]
        expected, original = {}, {}
        for name, p in model.diffusion_model.named_parameters():
            if 'lora_' not in name:
                continue
            value = torch.randn_like(p)
            key = name.replace('.default', '')
            expected[name] = value
            for comfy_name, original_name in renames:
                key = key.replace(comfy_name, original_name)
            original['transformer.' + key] = value
        assert any('img_attn_qkv' in k for k in original) and any('_mod.linear' in k for k in original)
        (tmp_path / 'adapter').mkdir()
        safetensors.torch.save_file(original, tmp_path / 'adapter' / 'adapter_model.safetensors')
        model.load_adapter_weights(tmp_path / 'adapter')
        params = dict(model.diffusion_model.named_parameters())
        for name, value in expected.items():
            assert torch.equal(params[name], value.to(params[name].device)), name

    def test_full_model_loads_in_comfyui(self, tmp_path):
        # The saved full model (ComfyUI's parameter names, no prefix) loads strictly into ComfyUI's HunyuanVideo of
        # the same size, after ComfyUI's key processing for HunyuanVideo files.
        import comfy.ldm.hunyuan_video.model
        import comfy.ops
        import comfy.supported_models
        from tests.models.saving import save_full_model
        torch.manual_seed(0)
        model = self.make_model('full')
        _, state_dict, _ = save_full_model(model, tmp_path)
        state_dict = comfy.supported_models.HunyuanVideo.process_unet_state_dict(None, state_dict)
        params = {'image_model': 'hunyuan_video', 'in_channels': 16, 'out_channels': 16, 'mlp_ratio': 4.0,
                  'theta': 256, 'patch_size': [1, 2, 2], 'qkv_bias': True, 'guidance_embed': True, 'meanflow': False,
                  'byt5': False, 'use_cond_type_embedding': False, 'vision_in_dim': None, 'meanflow_sum': False, **TINY_UNET}
        comfy_model = comfy.ldm.hunyuan_video.model.HunyuanVideo(**params, operations=comfy.ops.disable_weight_init)
        comfy_model.load_state_dict(state_dict, strict=True)
