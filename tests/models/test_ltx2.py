"""LTX-2.3: the shared tests for ComfyUI models (comfy_image_model_tests.py) on images, plus video, text cached in
batches (left-padded by the Gemma tokenizer), captions longer than the connector's 1024 tokens, and full-model saving
that ComfyUI loads. Tiny random models; the VAE keeps LTX-2.3's compression (32x spatial, 8x temporal)."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import ltx2  # noqa: E402
from tests.dataset_v2.make_testdata import write_video  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from tests.models.dataset_path import cache_and_load, encode_like_dataset_v2  # noqa: E402
from tests.models.image_model_tests import BATCH_SIZE, CAPTIONS, NOT_LOADED  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    _load_micro_batch, _prepare_micro_batch, check_gradients, run_forward, run_micro_batch, run_training_step,
)

pytestmark = pytest.mark.gpu

SPIECE_MODEL = 'configs/auraflow/tokenizer/tokenizer.model'
VIDEO_DIM, AUDIO_DIM = 64, 32   # cross-attention dims: the text projection's outputs
TINY_UNET = dict(
    num_layers=2, num_attention_heads=2, attention_head_dim=32, cross_attention_dim=VIDEO_DIM, caption_channels=VIDEO_DIM,
    audio_num_attention_heads=2, audio_attention_head_dim=16, audio_cross_attention_dim=AUDIO_DIM,
    connector_num_attention_heads=2, connector_attention_head_dim=32, audio_connector_num_attention_heads=2,
    audio_connector_attention_head_dim=16, connector_num_layers=1,
)
TINY_GEMMA = dict(vocab_size=32128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1)
TINY_VAE = dict(
    encoder_base_channels=16, decoder_base_channels=16,
    encoder_blocks=[['res_x', {'num_layers': 1}], ['compress_space_res', {'multiplier': 2}],
                    ['compress_time_res', {'multiplier': 2}], ['compress_all_res', {'multiplier': 2}],
                    ['compress_all_res', {'multiplier': 1}], ['res_x', {'num_layers': 1}]],
    decoder_blocks=[['res_x', {'num_layers': 1}], ['compress_space', {'multiplier': 2}],
                    ['compress_time', {'multiplier': 2}], ['compress_all', {'multiplier': 1}],
                    ['compress_all', {'multiplier': 2}], ['res_x', {'num_layers': 1}]],
)


def is_audio(name):
    # Parameters only the audio stream uses: training is video only.
    return any(s in name for s in ('audio', 'av_ca_', 'a2v', 'v2a'))


class TestLTX2(ComfyImageModelTests):
    pipeline_class = ltx2.LTX2Pipeline
    model_type = 'ltx2'
    latent_channels = 128
    spatial_compression = 32
    latent_frames = 1
    text_dim = VIDEO_DIM + AUDIO_DIM
    # bfloat16 rounding differs between sequence lengths: a few elements reach 0.03 (as in test_flux2.py).
    padding_atol = 4e-2

    def model_config(self):
        return {'diffusion_model': NOT_LOADED, 'text_encoder': NOT_LOADED}

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**TINY_UNET)

    def init_random_encoders(self, model):
        model.init_random_vae(**TINY_VAE)
        model.init_random_text_encoder(SPIECE_MODEL, VIDEO_DIM, AUDIO_DIM, **TINY_GEMMA)

    def check_trainable(self, model, adapter):
        params = list(self.diffusion_model(model).named_parameters())
        check_gradients(params, unused={n for n, _ in params if is_audio(n)} if adapter == 'full' else ())
        trainable = [name for name, p in params if p.requires_grad]
        if adapter == 'lora':
            assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
            assert not [n for n in trainable if is_audio(n)], 'LoRA on modules only the audio stream uses'
        else:
            assert len(trainable) == len(params)

    def test_layers_hold_every_parameter(self):
        # Full fine-tuning trains and saves the parameters of the pipeline layers: every one of the model's.
        model = self.make_model('full')
        in_layers = {p.original_name for layer in model.to_layers() for p in layer.parameters()}
        assert in_layers == {n for n, _ in model.diffusion_model.named_parameters()}

    def video_pixels(self, frames=9):
        pixel_h, pixel_w = self.latent_h * self.spatial_compression, self.latent_w * self.spatial_compression
        return torch.randint(0, 256, (BATCH_SIZE, 3, frames, pixel_h, pixel_w), dtype=torch.uint8)

    def test_video_training_step(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        # 9 frames: 2 latent frames.
        batch = encode_like_dataset_v2(model, self.video_pixels(), CAPTIONS, [None] * BATCH_SIZE)
        assert batch['latents'].shape == (BATCH_SIZE, 128, 2, self.latent_h, self.latent_w)
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')

    def test_video_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        videos = tmp_path / 'data' / 'videos'
        for i, caption in enumerate(CAPTIONS):
            write_video(str(videos / f'v{i}.mp4'), 288, 192, 24, 12)   # 12 frames at 24 fps: 9 frames
            (videos / f'v{i}.txt').write_text(caption)
        top = {'resolutions': [256], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3, 'frame_buckets': [1, 9]}
        loader = cache_and_load(model, tmp_path, top, {'path': str(videos)}, micro_batch_size=2,
                                gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (x, _, _, lengths), _ = micro_batch
        assert x.shape[:3] == (2, 128, 2), x.shape
        assert lengths[0] != lengths[1], lengths   # captions of different lengths, padded in prepare_inputs
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    @torch.no_grad()
    def text_conditioning(self, model, batch):
        """The text the blocks cross-attend to (the video connector's output) and its mask, from the first layer.
        Compared here rather than predictions: the tiny random model's prediction barely depends on the text."""
        x, _ = _load_micro_batch(_prepare_micro_batch(model, batch), 'cuda')
        _, v_context, text_mask, *_ = model.to_layers()[0](x)
        return v_context.float(), text_mask

    @torch.no_grad()
    def test_text_cached_in_a_batch_is_the_caption_alone(self):
        # The Gemma tokenizer pads on the left, so a short caption cached with a longer one has its tokens at the end.
        # It must condition the model as the caption cached alone does (as at inference).
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        call_text_encoder = model.get_call_text_encoder_fn(model.get_text_encoders()[0])
        together = call_text_encoder(CAPTIONS, [False] * BATCH_SIZE)
        assert together['attention_mask_0'][0, 0] == 0 and together['attention_mask_0'][0, -1] == 1, 'left padding'
        alone = call_text_encoder([CAPTIONS[0]], [False])
        assert alone['attention_mask_0'].all()
        latents = torch.randn(self.latent_shape(1))
        conditioning = []
        for embeds, mask in ((together['text_embeds_0'][0], together['attention_mask_0'][0]),
                             (alone['text_embeds_0'][0], alone['attention_mask_0'][0])):
            batch = {'latents': latents, 'mask': None, 'caption': CAPTIONS[:1],
                     'text_embeds_0': [embeds.cpu()], 'attention_mask_0': [mask.cpu()]}
            conditioning.append(self.text_conditioning(model, batch))
        (cached_in_batch, mask_a), (cached_alone, mask_b) = conditioning
        assert mask_a.numel() == 0 and mask_b.numel() == 0   # all attended, as at inference
        assert cached_in_batch.shape == cached_alone.shape == (1, 1024, VIDEO_DIM)   # tokens, then registers
        torch.testing.assert_close(cached_in_batch, cached_alone, atol=2e-2, rtol=2e-2)

    @torch.no_grad()
    def test_caption_over_1024_tokens(self):
        # The connector appends learnable registers up to 1024 tokens. A caption longer than that, in a batch with a
        # shorter one: the shorter one gets the conditioning it gets alone (registers up to 1024), then masked tokens.
        torch.manual_seed(0)
        model = self.make_model('lora')
        long_batch = self.make_batch(with_mask=False, lengths=(5, 1100))
        short = {**long_batch, 'latents': long_batch['latents'][:1], 'caption': CAPTIONS[:1],
                 'text_embeds_0': long_batch['text_embeds_0'][:1], 'attention_mask_0': long_batch['attention_mask_0'][:1]}
        together, mask = self.text_conditioning(model, long_batch)
        alone, alone_mask = self.text_conditioning(model, short)
        assert together.shape[1] == 1100 and alone.shape[1] == 1024 and alone_mask.numel() == 0
        assert mask[0].tolist() == [1] * 1024 + [0] * 76 and mask[1].all()
        torch.testing.assert_close(together[0, :1024], alone[0], atol=self.padding_atol, rtol=2e-2)
        # The masked tokens don't change its prediction.
        outputs = []
        for batch in (long_batch, short):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    def test_training_step_with_caption_over_1024_tokens(self):
        torch.manual_seed(0)
        model = self.make_model('lora')
        loss = run_training_step(model, self.make_batch(with_mask=True, lengths=(5, 1100)))
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')

    def test_full_model_loads_in_comfyui(self, tmp_path):
        # The saved full model (ComfyUI's parameter names, no prefix) loads strictly into ComfyUI's model of the same
        # size.
        import comfy.ldm.lightricks.av_model
        import comfy.ops
        from tests.models.saving import save_full_model
        torch.manual_seed(0)
        model = self.make_model('full')
        _, state_dict, _ = save_full_model(model, tmp_path)
        params = {**ltx2.LTX23_TRANSFORMER_CONFIG, **TINY_UNET}
        comfy_model = comfy.ldm.lightricks.av_model.LTXAVModel(**params, operations=comfy.ops.disable_weight_init)
        comfy_model.load_state_dict(state_dict, strict=True)
