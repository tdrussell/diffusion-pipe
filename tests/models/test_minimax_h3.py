"""MiniMax H3 (audio + video) and MiniMax-H3-Image: the shared tests for ComfyUI models (comfy_image_model_tests.py) on
images, plus video with audio, batches that mix captions of different lengths and samples with and without audio
(ComfyUI's model runs one sample at a time), CFG-augmented training, the curve-form adaLN of the pruned checkpoints,
and MiniMax-H3-Image's stacked (PDD) output heads. Tiny random diffusion models and text encoder; the VAEs are real
size (ComfyUI fixes their architecture) with random weights."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import minimax_h3  # noqa: E402
from tests.dataset_v2.make_testdata import write_video  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from tests.models.dataset_path import cache_and_load  # noqa: E402
from tests.models.image_model_tests import CAPTIONS, NOT_LOADED  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    CHECKPOINT_CONFIGS, _load_micro_batch, check_gradients, check_pipeline_stage_boundaries, run_micro_batch,
    run_training_step,
)
from utils.pipeline import get_activation_checkpoint_func, split_pipeline_batch  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 48   # the tiny Qwen3-VL's hidden size; not the DiT's, so the token refiner runs
TINY_QWEN = dict(hidden_size=TEXT_DIM, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                 num_key_value_heads=1)
TINY_VISION = {'hidden_size': 32, 'intermediate_size': 64, 'depth': 1, 'deepstack_visual_indexes': [0]}
# RoPE covers 6 * rope_inv_freq_len = 24 of the 32 head dims (the real model: 96 of 128).
TINY_DIT = dict(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
                ffn_hidden_size=64, text_dim=TEXT_DIM, timestep_input_dim=32, time_embed_hidden_size=64,
                time_embed_dim=32, rope_inv_freq_len=4)
AUDIO_T = 37   # audio latent frames of 22 video frames (7 latent frames) in ComfyUI


def make_batch_with_audio(latent_shape, audio, lengths=(5, 40)):
    """A collated video batch; audio: per item whether it has audio latents."""
    bs = latent_shape[0]
    return {
        'latents': torch.randn(latent_shape),
        'audio_latents': [torch.randn(32, 2, AUDIO_T) if a else None for a in audio],
        'mask': None,
        'text_embeds_0': [torch.randn(n, TEXT_DIM, dtype=torch.bfloat16) for n in lengths[:bs]],
        'attention_mask_0': [torch.ones(n, dtype=torch.int64) for n in lengths[:bs]],
        'caption': CAPTIONS[:bs],
    }


def uncond_record():
    # The empty caption: ComfyUI's tokenizer gives one pad token.
    return {'text_embeds_0': torch.randn(1, TEXT_DIM, dtype=torch.bfloat16),
            'attention_mask_0': torch.ones(1, dtype=torch.int64)}


class MinimaxTests(ComfyImageModelTests):
    pipeline_class = minimax_h3.MinimaxH3Pipeline
    model_type = 'minimax_h3'
    text_encoder_type = 'minimax'
    latent_channels = 24
    spatial_compression = 16
    latent_frames = 1
    text_dim = TEXT_DIM
    dit_overrides = {}

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**TINY_DIT, **self.dit_overrides)

    def init_random_encoders(self, model):
        model.init_random_vae()
        model.init_random_text_encoder(TINY_VISION, **TINY_QWEN)

    def encoder_modules(self, model):
        vaes = model.vae
        return [m.first_stage_model for m in (vaes.video, vaes.audio) if m is not None] + \
            [te.cond_stage_model for te in model.text_encoders]

    def make_model(self, adapter, with_encoders=False, **model_config):
        self._extra_model_config = model_config
        try:
            return super().make_model(adapter, with_encoders)
        finally:
            self._extra_model_config = {}

    def make_config(self, adapter):
        config = super().make_config(adapter)
        config['model'].update(getattr(self, '_extra_model_config', {}))
        return config

    def test_layers_hold_every_parameter(self):
        # Full fine-tuning trains and saves the parameters of the pipeline layers: every one of the model's.
        model = self.make_model('full')
        in_layers = {p.original_name for layer in model.to_layers() for p in layer.parameters()}
        assert in_layers == {n for n, _ in model.diffusion_model.named_parameters()}

    def test_lora_leaves_out_adaln(self):
        # The full and pruned checkpoints have different adaLN layers: LoRAs without them work on both.
        model = self.make_model('lora')
        lora = [n for n, _ in model.diffusion_model.named_parameters() if 'lora_' in n]
        assert lora and not [n for n in lora if 'adaln' in n]
        assert any('token_refiner' in n for n in lora) and any('blocks.0.attn' in n for n in lora)

    def test_text_cached_in_a_batch_is_the_caption_alone(self):
        # Captions are padded to the longest of the batch they are encoded in, so each prediction must be the one the
        # sample gets with its caption alone (ComfyUI encodes one prompt and runs one sample).
        torch.manual_seed(0)
        model = self.make_model('lora')
        batch = self.make_batch(with_mask=False)
        n = int(batch['attention_mask_0'][0].sum())
        batch['text_embeds_0'][0] = torch.cat([batch['text_embeds_0'][0], torch.randn(30, TEXT_DIM, dtype=torch.bfloat16)])
        batch['attention_mask_0'][0] = torch.cat([batch['attention_mask_0'][0], torch.zeros(30, dtype=torch.int64)])
        together, alone = self.predictions_together_and_alone(model, batch, n)
        torch.testing.assert_close(together[0], alone[0], atol=self.padding_atol, rtol=2e-2)

    @torch.no_grad()
    def predictions_together_and_alone(self, model, batch, n, i=0):
        """Item i's (video, audio) prediction in the batch, and alone (its first n caption tokens, no other sample),
        with the same noise and timestep."""
        features, label = model.prepare_inputs(batch)
        video, audio, audio_valid, t, text, lengths, *uncond = features
        one = slice(i, i + 1)
        alone = (video[one], audio[one], audio_valid[one], t[one], text[one, :n], torch.tensor([n]),
                 *(x[one] for x in uncond))
        outputs = []
        for f, j in ((features, i), (alone, 0)):
            x, _ = _load_micro_batch(split_pipeline_batch((f, label), 1)[0], 'cuda')
            for layer in model.to_layers():
                x = layer(x)
            outputs.append((x[0][j].float(), x[1][j].float()))
        return outputs

    def test_pdd_head_weights(self):
        grid = [1.0, 0.8, 0.5, 0.0]
        weights = minimax_h3.pdd_head_weights([0.9, 0.8, 0.6, 0.1, 1.0], grid, 3)
        # head 0 always; the offset head of the interval containing sigma (none for the first interval)
        assert weights.tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 0]]


class TestMinimaxH3(MinimaxTests):
    def model_config(self):
        return {**super().model_config(), 'audio_vae': NOT_LOADED}

    def check_trainable(self, model, adapter):
        params = list(self.diffusion_model(model).named_parameters())
        # The audio stream's parameters get no grad from image batches.
        unused = {n for n, _ in params if n.startswith(('audio_patch_proj', 'final_layer.audio_out'))}
        check_gradients(params, unused=unused if adapter == 'full' and self.images_only else ())
        trainable = [name for name, p in params if p.requires_grad]
        if adapter == 'lora':
            assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
        else:
            assert len(trainable) == len(params)

    images_only = True

    def video_shape(self, bs, latent_t=7):
        return (bs, self.latent_channels, latent_t, self.latent_h, self.latent_w)

    @pytest.mark.parametrize('audio', [(True, True), (True, False), (False, False)], ids=['audio', 'mixed', 'no_audio'])
    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_video_training_step(self, adapter, audio):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        loss = run_training_step(model, make_batch_with_audio(self.video_shape(2), audio))
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.images_only = not any(audio)
        try:
            self.check_trainable(model, adapter)
        finally:
            self.images_only = True

    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_video_pipeline_stage_boundaries(self, adapter):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        check_pipeline_stage_boundaries(model, make_batch_with_audio(self.video_shape(2), (True, False)))

    @pytest.mark.parametrize('item', [0, 1])
    def test_audio_is_a_sample_alone(self, item):
        # Item 0 has audio and a short caption; item 1 a caption long enough to make its sequence the longer one,
        # and no audio. Each item's video and audio predictions must be those it gets alone.
        torch.manual_seed(0)
        model = self.make_model('lora')
        lengths = (5, 120)
        batch = make_batch_with_audio(self.video_shape(2, latent_t=2), (True, False), lengths=lengths)
        together, alone = self.predictions_together_and_alone(model, batch, lengths[item], item)
        torch.testing.assert_close(together[0], alone[0], atol=self.padding_atol, rtol=2e-2)
        torch.testing.assert_close(together[1], alone[1], atol=self.padding_atol, rtol=2e-2)

    def test_loss_ignores_missing_audio(self):
        model = self.pipeline_class(self.make_config('lora'))
        loss_fn = model.get_loss_fn()
        video = torch.zeros(2, 24, 1, 2, 2)
        audio_pred, audio_target = torch.zeros(2, 32, 2, 3), torch.zeros(2, 32, 2, 3)
        audio_target[1] = 100   # item 1 has no audio: its "target" must not count
        loss = loss_fn((video + 1, audio_pred), (video, audio_target, torch.tensor([1.0, 0.0]), torch.tensor([])))
        assert loss.item() == pytest.approx(video.numel() / (video.numel() + 32 * 2 * 3))

    @pytest.mark.parametrize('checkpointing', [None, *CHECKPOINT_CONFIGS])
    def test_cfg_training_step(self, checkpointing):
        # CFG-augmented training: the model's own empty-caption prediction is mixed into its output.
        torch.manual_seed(0)
        model = self.make_model('lora', cfg=4.0)
        assert model.uses_uncond_text
        batch = make_batch_with_audio(self.video_shape(2, latent_t=2), (True, False))
        batch['uncond_text'] = uncond_record()
        checkpoint_func = None if checkpointing is None else get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing])
        loss = run_training_step(model, batch, checkpoint_func=checkpoint_func)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        check_gradients(list(model.diffusion_model.named_parameters()))

    def test_cfg_needs_one_pipeline_stage(self):
        config = self.make_config('lora')
        config['model']['cfg'] = 4.0
        config['pipeline_stages'] = 2
        with pytest.raises(AssertionError, match='pipeline_stages'):
            self.pipeline_class(config)

    def test_video_dataset_path(self, tmp_path):
        # Videos with and without audio, cached and loaded as training does; CFG gets the empty caption from the cache.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True, cfg=4.0)
        videos = tmp_path / 'data' / 'videos'
        for i, caption in enumerate(CAPTIONS):
            # 30 frames at 24 fps: the frame bucket 30 aligns to 22 (5 + a multiple of 17)
            write_video(str(videos / f'v{i}.mp4'), 96, 64, 24, 30, audio_rate=44100 if i == 0 else None)
            (videos / f'v{i}.txt').write_text(caption)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3, 'frame_buckets': [1, 30]}
        loader = cache_and_load(model, tmp_path, top, {'path': str(videos)}, micro_batch_size=2,
                                gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (video, audio, audio_valid, *_), (_, audio_target, audio_weight, *_) = micro_batch
        assert video.shape[:3] == (2, 24, 7), video.shape   # 22 frames: 7 latent frames
        assert sorted(audio_valid.tolist()) == [False, True] and audio_weight.sum() == 1
        assert audio.shape == (2, 32, 2, AUDIO_T), audio.shape   # as many audio latent frames as ComfyUI generates
        assert torch.isfinite(audio).all()
        assert len(micro_batch[0]) == 8   # with the empty caption's embeddings
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    def test_full_model_loads_in_comfyui(self, tmp_path):
        # The saved full model (ComfyUI's parameter names, no prefix) loads strictly into ComfyUI's model of the same
        # size.
        import comfy.ldm.minimax.model
        import comfy.ops
        from tests.models.saving import save_full_model
        torch.manual_seed(0)
        model = self.make_model('full')
        _, state_dict, _ = save_full_model(model, tmp_path)
        comfy_model = comfy.ldm.minimax.model.MiniMaxH3Model(**TINY_DIT, **self.dit_overrides,
                                                              operations=comfy.ops.disable_weight_init)
        missing, unexpected = comfy_model.load_state_dict(state_dict, strict=False)
        # Buffers (RoPE frequencies, the adaLN curve table) aren't trained or saved.
        assert not unexpected and set(missing) <= {'rope.inv_freq', 'adaln_t_table'}, (missing, unexpected)


class TestMinimaxH3Curve(TestMinimaxH3):
    """The pruned checkpoints: adaLN over a time-embedding curve table (float32), no time embedder."""
    dit_overrides = {'adaln_curve_grid': 16}
    matrix_optimizer_exclude_optional = ('time_embedder',)
    # The random curve table (no SiLU before the adaLN) makes larger activations: bfloat16 rounding differs between
    # sequence lengths by about 0.5% (relative norm), up to 0.05 in single elements of outputs up to 5.
    padding_atol = 1e-1


class TestMinimaxH3Image(MinimaxTests):
    """MiniMax-H3-Image: no audio stream, three stacked output heads on its own sigma grid."""
    dit_overrides = {'image_model': 'minimax_h3_image', 'pdd_sigmas': [1.0, 0.8, 0.5, 0.0], 'pdd_steps': 3}
    matrix_optimizer_exclude_optional = ('audio_patch_proj',)
    # bfloat16 rounding differs between sequence lengths: one element of 1152 differs by up to ~0.031.
    padding_atol = 4e-2

    @torch.no_grad()
    def test_heads_follow_sigma(self):
        # A training sigma uses head 0 plus the offset head of its grid interval.
        torch.manual_seed(0)
        model = self.make_model('lora')
        final = model.to_layers()[-1]
        assert final.head_weights(torch.tensor([0.9, 0.6, 0.2])).tolist() == [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
