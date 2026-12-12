"""The per-model tests for ComfyPipeline image models that use the generic dataset spec
(CommonPipeline.default_dataset_spec), as a class to subclass per model; see test_z_image.py.

Tiny randomly initialized ComfyUI models, no weight files. ComfyUI normally detects the architecture from the weight
files; the model's init_random_* methods build the same ComfyUI objects from a tiny config instead.
test_cosmos_predict2.py describes each test.
"""

import pytest
import torch

from dataset_v2.spec import LatentEncodeBatch
from tests.models.dataset_path import cache_and_load, check_spec_pickles, encode_like_dataset_v2, write_image_dataset
from tests.models.legacy_differential import check_text_encoder_matches_legacy, preprocess_legacy_and_v2
from tests.models.saving import check_adapter_saving, check_full_model_saving
from tests.models.training_step import (
    CHECKPOINT_CONFIGS, check_gradients, check_pipeline_stage_boundaries, run_forward, run_micro_batch,
    run_training_step,
)
from utils import common
from utils.pipeline import get_activation_checkpoint_func

# Path config values only select the variant. Nothing should ever open them.
NOT_LOADED = '/nonexistent/weights-are-not-loaded-in-tests'

CAPTIONS = ['a photo of a cat', 'a long caption about a dog sitting on a red couch in the afternoon sun']
BATCH_SIZE = len(CAPTIONS)


class ComfyImageModelTests:
    """Subclass as `class Test<Model>(ComfyImageModelTests)` and set the attributes and methods below."""

    pipeline_class = None
    model_type = None
    text_encoder_type = None          # [[model.text_encoders]] type
    latent_channels = None
    spatial_compression = None
    # Non-square, to catch height/width mix-ups. Must be a multiple of the model's patch size.
    latent_h, latent_w = 8, 6
    # 1 for an image model with a video VAE: latents [B, C, 1, H, W].
    latent_frames = None
    text_dim = None                   # the tiny text encoder's hidden size
    unused_params = set()             # diffusion model parameters the model knowingly never uses in training
    # test_text_padding_is_invisible_to_diffusion_model's tolerance. bfloat16 rounding differs between sequence
    # lengths, more so for tiny random models with large activations.
    padding_atol = 2e-2

    def init_random_diffusion_model(self, model):
        raise NotImplementedError()

    def init_random_encoders(self, model):
        """Tiny random VAE and text encoder."""
        raise NotImplementedError()

    # ---------------------------------------------------------------- helpers

    def make_config(self, adapter):
        # The config as it looks after train.py's set_config_defaults().
        config = {
            'model': {
                'type': self.model_type,
                'dtype': torch.bfloat16,
                'diffusion_model': NOT_LOADED,
                'vae': NOT_LOADED,
                'text_encoders': [{'path': NOT_LOADED, 'type': self.text_encoder_type}],
            },
            'optimizer': {'type': 'adamw', 'lr': 1e-4},
        }
        if adapter == 'lora':
            config['adapter'] = {'type': 'lora', 'rank': 4, 'alpha': 4, 'dropout': 0.0, 'dtype': torch.bfloat16}
        return config

    def make_model(self, adapter, with_encoders=False):
        """Pipeline with a tiny random diffusion model (plus adapter), set up the way train.py does it, on the GPU."""
        assert common.AUTOCAST_DTYPE is torch.bfloat16, 'tests/models/conftest.py sets AUTOCAST_DTYPE'
        config = self.make_config(adapter)
        model = self.pipeline_class(config)
        self.init_random_diffusion_model(model)
        if 'adapter' in config:
            model.configure_adapter(config['adapter'])
        model.diffusion_model.to('cuda')
        if with_encoders:
            self.init_random_encoders(model)
        return model

    def check_trainable(self, model, adapter):
        params = list(model.diffusion_model.named_parameters())
        check_gradients(params, unused=self.unused_params if adapter == 'full' else ())
        trainable = [name for name, p in params if p.requires_grad]
        if adapter == 'lora':
            assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
        else:
            assert len(trainable) == len(params)

    def latent_shape(self, batch_size):
        frames = () if self.latent_frames is None else (self.latent_frames,)
        return (batch_size, self.latent_channels, *frames, self.latent_h, self.latent_w)

    def make_batch(self, with_mask):
        """A hand-built collated batch in the format the dataset produces from cache (ComfyPipeline's text encoder
        function). Text embeddings are padded to the longest caption of the batch they were cached in, so their
        lengths differ between items."""
        lengths = [5, 40]   # not within one multiple of 32 (Z-Image pads captions to multiples of 32)
        pixel_h, pixel_w = self.latent_h * self.spatial_compression, self.latent_w * self.spatial_compression
        if with_mask:
            # Masks are in pixel space; prepare_inputs resizes them to the latent size.
            mask = torch.ones(BATCH_SIZE, pixel_h, pixel_w)
            mask[:, :, : pixel_w // 2] = 0
        else:
            mask = None
        return {
            'latents': torch.randn(self.latent_shape(BATCH_SIZE)),
            'mask': mask,
            'text_embeds_0': [torch.randn(n, self.text_dim, dtype=torch.bfloat16) for n in lengths],
            'attention_mask_0': [torch.ones(n, dtype=torch.int64) for n in lengths],
            'caption': CAPTIONS,
        }

    # ---------------------------------------------------------------- tests

    @pytest.mark.parametrize('with_mask', [False, True], ids=['no_mask', 'mask'])
    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step(self, adapter, with_mask):
        torch.manual_seed(0)
        model = self.make_model(adapter)

        loss = run_training_step(model, self.make_batch(with_mask))

        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)
        # Training from cached inputs must not load the VAE or text encoder.
        assert model.vae._model is None
        assert model.text_encoders[0]._model is None

    @pytest.mark.parametrize('checkpointing', list(CHECKPOINT_CONFIGS))
    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step_activation_checkpointing(self, adapter, checkpointing):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        checkpoint_func = get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing])

        loss = run_training_step(model, self.make_batch(with_mask=True), checkpoint_func=checkpoint_func)

        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)

    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_pipeline_stage_boundaries(self, adapter):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        check_pipeline_stage_boundaries(model, self.make_batch(with_mask=True))

    def test_training_step_from_encoders(self):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)

        pixel_h, pixel_w = self.latent_h * self.spatial_compression, self.latent_w * self.spatial_compression
        pixels = torch.randint(0, 256, (BATCH_SIZE, 3, 1, pixel_h, pixel_w), dtype=torch.uint8)
        # A mask on the first item only: collate fills in ones for the other.
        mask = torch.full((pixel_h, pixel_w), 255, dtype=torch.uint8)
        mask[:, : pixel_w // 2] = 0
        batch = encode_like_dataset_v2(model, pixels, CAPTIONS, [mask] + [None] * (BATCH_SIZE - 1))

        assert batch['latents'].shape == self.latent_shape(BATCH_SIZE)
        assert torch.isfinite(batch['latents']).all()
        assert batch['mask'].shape == (BATCH_SIZE, pixel_h, pixel_w) and batch['mask'].dtype == torch.float32
        assert batch['mask'][0].min() == 0 and (batch['mask'][1] == 1).all()
        # Encoded together, so padded to the same length and stacked.
        text_embeds, attention_mask = batch['text_embeds_0'], batch['attention_mask_0']
        assert text_embeds.shape[0] == BATCH_SIZE and text_embeds.shape[2] == self.text_dim
        assert attention_mask.shape == text_embeds.shape[:2]
        lengths = attention_mask.sum(1)
        assert lengths[0] < lengths[1] == attention_mask.shape[1]   # the shorter caption is padded
        assert torch.isfinite(text_embeds).all()

        loss = run_training_step(model, batch)

        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')
        # requires_grad isn't a useful check here: ComfyUI leaves it on for some unused text encoder parameters
        # (e.g. logit_scale).
        te = model.text_encoders[0].cond_stage_model
        assert all(p.grad is None for p in te.parameters()), 'text encoder must stay frozen'
        assert all(p.grad is None for p in model.vae.first_stage_model.parameters()), 'VAE must stay frozen'

    @torch.no_grad()
    def test_text_padding_is_invisible_to_text_encoder(self):
        # Captions are cached in batches, padded to the longest. Each caption's embeddings must be those it gets when
        # encoded alone (as at inference), and the attention mask must mark exactly the padding.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        call_text_encoder = model.get_call_text_encoder_fn(model.text_encoders[0])

        together = call_text_encoder(CAPTIONS, [False] * len(CAPTIONS))
        for i, caption in enumerate(CAPTIONS):
            alone = call_text_encoder([caption], [False])['text_embeds_0'][0]
            mask = together['attention_mask_0'][i].bool().to(alone.device)
            assert mask.sum() == len(alone), f'caption {i}: {mask.sum()} unmasked tokens, {len(alone)} alone'
            torch.testing.assert_close(together['text_embeds_0'][i].to(alone.device)[mask], alone, atol=1e-2, rtol=1e-2)

    def test_text_padding_is_invisible_to_diffusion_model(self):
        # A sample's prediction must not change when other samples of the micro-batch pad its text embeddings.
        # Batch A: item 0's caption is padded to item 1's length. Batch B: item 1 gets item 0's length, so nothing is
        # padded. Same latents and seed, so the same noise and timesteps.
        torch.manual_seed(0)
        model = self.make_model('lora')
        padded = self.make_batch(with_mask=False)
        n = len(padded['text_embeds_0'][0])
        unpadded = {**padded, 'text_embeds_0': [t[:n] for t in padded['text_embeds_0']],
                    'attention_mask_0': [m[:n] for m in padded['attention_mask_0']]}

        outputs = []
        for batch in (padded, unpadded):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    @torch.no_grad()
    def test_v2_encoding_matches_legacy(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        target = (self.latent_w * self.spatial_compression, self.latent_h * self.spatial_compression, 1)

        legacy, v2 = preprocess_legacy_and_v2(model, tmp_path, target)
        legacy_latents = model.get_call_vae_fn(model.get_vae())(legacy.pixels)['latents'].cpu()
        spec = model.get_dataset_spec()
        spec.load_vae('cuda')
        batch = LatentEncodeBatch(v2.pixels.to('cuda'), [None, None], [[], []], [False, False])
        v2_latents = spec.encode_latents(batch)['latents'].cpu()
        # ComfyPipeline's VAE function casts pixels to the model dtype (bfloat16), which absorbs the last-bit
        # differences of dividing by 255 on the GPU (see the Cosmos-Predict2 test).
        assert torch.equal(v2_latents, legacy_latents)

        legacy_te = model.get_call_text_encoder_fn(model.text_encoders[0])(CAPTIONS, [False] * len(CAPTIONS))
        check_text_encoder_matches_legacy(spec.text_encoders[0], CAPTIONS, legacy_te)

    def test_spec_pickles(self):
        # Built as cache_dataset.py builds it: no diffusion model, VAE or text encoder loaded.
        check_spec_pickles(self.pipeline_class(self.make_config('lora')))

    def test_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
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
            assert latents.shape[:2] == (1, self.latent_channels) and torch.isfinite(latents).all()
            # The step is collated before it is split into micro-batches, so the image without a mask gets all ones.
            masked.append(bool((mask < 1).any()))
            loss = run_micro_batch(model, micro_batch)
            assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        assert sorted(masked) == [False, True]
        self.check_trainable(model, 'lora')

    def test_adapter_saving(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora')
        saved = check_adapter_saving(model, tmp_path, key_prefix='diffusion_model.')   # ComfyUI format
        assert any('lora_A' in k for k in saved) and any('lora_B' in k for k in saved)

    def test_full_model_saving(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('full')
        # ComfyUI's format, unprefixed. Not loaded back: ComfyUI recognizes models by their real sizes.
        check_full_model_saving(model, tmp_path, key_prefix='')
