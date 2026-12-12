"""HunyuanVideo 1.5: the shared tests for ComfyUI models (comfy_image_model_tests.py) on images, plus video, ByT5
embeddings of quoted text, and full-model saving that ComfyUI loads. Tiny random models, except the VAE and the
Qwen2.5-VL vision tower, which ComfyUI builds at their real sizes; the VAE is built once per module."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import hunyuan_video_15  # noqa: E402
from tests.dataset_v2.make_testdata import write_video  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from tests.models.dataset_path import cache_and_load, encode_like_dataset_v2  # noqa: E402
from tests.models.image_model_tests import BATCH_SIZE, CAPTIONS  # noqa: E402
from tests.models.training_step import run_forward, run_micro_batch, run_training_step  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64   # Qwen2.5-VL's hidden size
BYT5_DIM = hunyuan_video_15.BYT5_DIM
TINY_UNET = dict(hidden_size=128, num_heads=2, axes_dim=[16, 24, 24], depth=2, context_in_dim=TEXT_DIM)
# Quoted text gets ByT5 embeddings, of different lengths; the last caption has none.
QUOTED_CAPTIONS = ['a sign that says "hi"', 'a poster with the words "hello there" and "goodbye"', 'a photo of a cat']

_vae_state_dict = None


def random_vae_state_dict():
    # Full size (see init_random_vae): built once per module.
    global _vae_state_dict
    if _vae_state_dict is None:
        _vae_state_dict = hunyuan_video_15.HunyuanVideo15Pipeline.random_vae_state_dict()
    return _vae_state_dict


class TestHunyuanVideo15(ComfyImageModelTests):
    pipeline_class = hunyuan_video_15.HunyuanVideo15Pipeline
    model_type = 'hunyuan_video_15'
    text_encoder_type = 'hunyuan_video_15'
    latent_channels = 32
    spatial_compression = 16
    latent_frames = 1
    text_dim = TEXT_DIM
    @property
    def unused_params(self):
        # vision_in: only for image-to-video, which isn't supported. The last block's text output: no block after it.
        vision_in = {f'vision_in.proj.{i}.{p}' for i in (0, 1, 3, 4) for p in ('weight', 'bias')}
        last = f'double_blocks.{TINY_UNET["depth"] - 1}.'
        last_txt = {last + m + p for m in ('txt_attn.proj.', 'txt_mlp.0.', 'txt_mlp.2.') for p in ('weight', 'bias')}
        return vision_in | last_txt

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**TINY_UNET)

    def init_random_encoders(self, model):
        model.init_random_vae(random_vae_state_dict())
        # Qwen2.5-VL: ComfyUI takes the third-to-last hidden state. head_dim (128) is fixed.
        model.init_random_text_encoder(
            dict(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2,
                 num_key_value_heads=1),
            dict(num_layers=1, num_heads=2, d_kv=16, d_ff=64),
        )

    def make_batch(self, with_mask, lengths=(5, 40), byt5_lengths=(3, 7)):
        byt5 = {'byt5_embeds_0': [torch.randn(n, BYT5_DIM, dtype=torch.bfloat16) for n in byt5_lengths],
                'byt5_attention_mask_0': [torch.ones(n, dtype=torch.int64) for n in byt5_lengths]}
        return {**super().make_batch(with_mask, lengths), **byt5}

    def video_pixels(self, frames=9):
        pixel_h, pixel_w = self.latent_h * self.spatial_compression, self.latent_w * self.spatial_compression
        return torch.randint(0, 256, (BATCH_SIZE, 3, frames, pixel_h, pixel_w), dtype=torch.uint8)

    def test_video_training_step(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        # 9 frames: 3 latent frames.
        batch = encode_like_dataset_v2(model, self.video_pixels(), CAPTIONS, [None] * BATCH_SIZE)
        assert batch['latents'].shape == (BATCH_SIZE, 32, 3, self.latent_h, self.latent_w)
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_video_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        videos = tmp_path / 'data' / 'videos'
        for i, caption in enumerate(QUOTED_CAPTIONS[:2]):
            write_video(str(videos / f'v{i}.mp4'), 96, 64, 24, 12)   # 12 frames at 24 fps: 9 frames
            (videos / f'v{i}.txt').write_text(caption)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3, 'frame_buckets': [1, 9]}
        loader = cache_and_load(model, tmp_path, top, {'path': str(videos)}, micro_batch_size=2,
                                gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (x, _, _, _, byt5, byt5_mask), _ = micro_batch
        assert x.shape[:3] == (2, 65, 3), x.shape   # noisy latents, image conditioning (zeros), mask
        assert byt5.shape[0] == 2 and byt5_mask.sum(1).min() > 0, byt5_mask
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    @torch.no_grad()
    def test_byt5_padding_is_invisible_to_text_encoder(self):
        # As test_text_padding_is_invisible_to_text_encoder, for the ByT5 embeddings: each quoted caption's are those it
        # gets alone, and a caption without quotes gets none.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        call_text_encoder = model.get_call_text_encoder_fn(model.get_text_encoders()[0])
        together = call_text_encoder(QUOTED_CAPTIONS, [False] * len(QUOTED_CAPTIONS))
        lengths = together['byt5_attention_mask_0'].sum(1).tolist()
        assert lengths[0] > 0 and lengths[1] > lengths[0] and lengths[2] == 0, lengths
        for i, caption in enumerate(QUOTED_CAPTIONS):
            alone = call_text_encoder([caption], [False])
            n = int(alone['byt5_attention_mask_0'].sum())
            assert n == lengths[i]
            torch.testing.assert_close(together['byt5_embeds_0'][i, :n], alone['byt5_embeds_0'][0, :n],
                                       atol=1e-2, rtol=1e-2)
            assert (together['byt5_embeds_0'][i, n:] == 0).all()
            m = together['attention_mask_0'][i].bool().to(together['text_embeds_0'].device)
            torch.testing.assert_close(together['text_embeds_0'][i][m], alone['text_embeds_0'][0], atol=1e-2,
                                       rtol=1e-2)

    def test_byt5_padding_is_invisible_to_diffusion_model(self):
        # Item 0's ByT5 embeddings padded to item 1's length, or not.
        torch.manual_seed(0)
        model = self.make_model('lora')
        padded = self.make_batch(with_mask=False)
        n = int(padded['byt5_attention_mask_0'][0].sum())
        unpadded = {**padded, 'byt5_embeds_0': [t[:n] for t in padded['byt5_embeds_0']],
                    'byt5_attention_mask_0': [m[:n] for m in padded['byt5_attention_mask_0']]}
        outputs = []
        for batch in (padded, unpadded):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    def test_training_step_with_quoted_captions(self):
        torch.manual_seed(0)
        model = self.make_model('full', with_encoders=True)
        pixels = torch.randint(0, 256, (3, 3, 1, self.latent_h * 16, self.latent_w * 16), dtype=torch.uint8)
        batch = encode_like_dataset_v2(model, pixels, QUOTED_CAPTIONS, [None] * 3)
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'full')   # byt5_in gets gradients

    def test_full_model_loads_in_comfyui(self, tmp_path):
        # The saved full model (ComfyUI's parameter names, no prefix) loads strictly into ComfyUI's model of the same
        # size, after ComfyUI's key processing for HunyuanVideo files.
        import comfy.ldm.hunyuan_video.model
        import comfy.ops
        import comfy.supported_models
        from tests.models.saving import save_full_model
        torch.manual_seed(0)
        model = self.make_model('full')
        _, state_dict, _ = save_full_model(model, tmp_path)
        state_dict = comfy.supported_models.HunyuanVideo15.process_unet_state_dict(None, state_dict)
        params = {'image_model': 'hunyuan_video', 'in_channels': 65, 'out_channels': 32, 'vec_in_dim': None,
                  'mlp_ratio': 4.0, 'depth_single_blocks': 0, 'theta': 256, 'patch_size': [1, 1, 1], 'qkv_bias': True,
                  'guidance_embed': False, 'byt5': True, 'meanflow': False, 'use_cond_type_embedding': True,
                  'vision_in_dim': 1152, 'meanflow_sum': True, **TINY_UNET}
        comfy_model = comfy.ldm.hunyuan_video.model.HunyuanVideo(**params, operations=comfy.ops.disable_weight_init)
        comfy_model.load_state_dict(state_dict, strict=True)
