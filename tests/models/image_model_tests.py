"""The per-model tests for image models on the generic dataset spec (CommonPipeline.default_dataset_spec), as a
class to subclass per model: ComfyImageModelTests (comfy_image_model_tests.py) for ComfyPipeline models (see
test_z_image.py), ImageModelTests with the hooks below for BasePipeline models (see test_auraflow.py).

Tiny randomly initialized models, no weight files: the model's init_random_* methods build them from a tiny config.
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


class ImageModelTests:
    """Subclass as `class Test<Model>(ImageModelTests)` and set the attributes and methods below."""

    pipeline_class = None
    model_type = None
    latent_channels = None
    spatial_compression = None
    # Non-square, to catch height/width mix-ups. Must be a multiple of the model's patch size.
    latent_h, latent_w = 8, 6
    # 1 for an image model with a video VAE: latents [B, C, 1, H, W].
    latent_frames = None
    text_dim = None                   # the tiny text encoder's hidden size
    # The text encoder function's output keys: embeddings and attention mask. text_mask_key None: no mask, the
    # padding (zeros) is part of the input, as at inference; needs text_seq_len.
    text_embeds_key, text_mask_key = 'text_embeds_0', 'attention_mask_0'
    # None: the text encoder pads to the longest caption of the batch it encodes, so cached embeddings differ in length.
    # An int: it pads every caption to this length.
    text_seq_len = None
    # Without text_mask_key: whether the padding's embeddings are zero (so the tests can tell caption lengths).
    text_padding_zeroed = False
    text_encoder_index = 0            # the text encoder whose output has text_embeds_key
    supports_full_fine_tune_saving = True
    unused_params = set()             # diffusion model parameters the model knowingly never uses in training
    # test_text_padding_is_invisible_to_diffusion_model's tolerance. bfloat16 rounding differs between sequence
    # lengths, more so for tiny random models with large activations.
    padding_atol = 2e-2
    float32_vae = False               # the VAE runs in float32 (see test_v2_encoding_matches_legacy)
    # Saved key prefixes. The defaults are ComfyUI's format.
    adapter_key_prefix = 'diffusion_model.'
    adapter_peft_config = True        # PEFT's adapter_config.json is saved next to the adapter
    full_model_key_prefix = ''

    def init_random_diffusion_model(self, model):
        raise NotImplementedError()

    def init_random_encoders(self, model):
        """Tiny random VAE and text encoder."""
        raise NotImplementedError()

    def model_config(self):
        """The [model] table, as it looks after train.py's set_config_defaults(), without type and dtype. Weight paths
        are NOT_LOADED: they only select the variant."""
        raise NotImplementedError()

    def adapter_load_back(self):
        """None: test_adapter_saving loads the adapter back into the same model. Else a function (save_dir) -> model with
        the saved adapter loaded."""
        return None

    def diffusion_model(self, model):
        return model.transformer

    def encoders_loaded(self, model):
        """Whether the VAE or a text encoder is loaded."""
        raise NotImplementedError()

    def encoder_modules(self, model):
        """The VAE's and text encoders' nn.Modules, which must stay frozen."""
        raise NotImplementedError()

    # ---------------------------------------------------------------- helpers

    def make_config(self, adapter):
        # The config as it looks after train.py's set_config_defaults().
        config = {
            'model': {'type': self.model_type, 'dtype': torch.bfloat16, **self.model_config()},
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
        self.diffusion_model(model).to('cuda')
        if with_encoders:
            self.init_random_encoders(model)
        return model

    def check_trainable(self, model, adapter):
        params = list(self.diffusion_model(model).named_parameters())
        check_gradients(params, unused=self.unused_params if adapter == 'full' else ())
        trainable = [name for name, p in params if p.requires_grad]
        if adapter == 'lora':
            assert all('lora_' in name for name in trainable), [n for n in trainable if 'lora_' not in n][:5]
        else:
            assert len(trainable) == len(params)

    def latent_shape(self, batch_size):
        frames = () if self.latent_frames is None else (self.latent_frames,)
        return (batch_size, self.latent_channels, *frames, self.latent_h, self.latent_w)

    def make_text(self, lengths):
        """Text embeddings and attention masks for captions of these token lengths, as the dataset collates them from
        cache. With text_seq_len None, they were padded to the longest caption of the batch they were cached in, so
        their lengths differ between items (lists); otherwise every caption was padded to text_seq_len (stacked)."""
        if self.text_seq_len is None:
            embeds = [torch.randn(n, self.text_dim, dtype=torch.bfloat16) for n in lengths]
            masks = [torch.ones(n, dtype=torch.int64) for n in lengths]
            return {self.text_embeds_key: embeds, self.text_mask_key: masks}
        embeds = torch.randn(len(lengths), self.text_seq_len, self.text_dim, dtype=torch.bfloat16)
        masks = torch.zeros(len(lengths), self.text_seq_len, dtype=torch.int64)
        for i, n in enumerate(lengths):
            masks[i, :n] = 1
        if self.text_mask_key is None:
            return {self.text_embeds_key: embeds * masks[..., None]}   # zeros at the padding
        return {self.text_embeds_key: embeds, self.text_mask_key: masks}

    def text_mask(self, out):
        """The text attention mask in a text encoder output or batch. Without text_mask_key: the nonzero rows if
        text_padding_zeroed, else all ones (the tests can't tell the padding)."""
        if self.text_mask_key is None:
            embeds = out[self.text_embeds_key]
            if self.text_padding_zeroed:
                return (embeds != 0).any(-1).long()
            return torch.ones(embeds.shape[:2], dtype=torch.int64, device=embeds.device)
        return out[self.text_mask_key]

    def captions_lengths_known(self):
        return self.text_mask_key is not None or self.text_padding_zeroed

    def make_batch(self, with_mask, lengths=(5, 40)):
        """A hand-built collated batch in the format the dataset produces from cache."""
        # Caption lengths not within one multiple of 32 (Z-Image pads captions to multiples of 32).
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
            **self.make_text(lengths),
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
        assert not self.encoders_loaded(model)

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
        text_embeds, attention_mask = batch[self.text_embeds_key], self.text_mask(batch)
        assert text_embeds.shape[0] == BATCH_SIZE and text_embeds.shape[2] == self.text_dim
        assert attention_mask.shape == text_embeds.shape[:2]
        assert attention_mask.shape[1] == (attention_mask.sum(1).max() if self.text_seq_len is None else self.text_seq_len)
        if self.captions_lengths_known():
            lengths = attention_mask.sum(1)
            assert lengths[0] < lengths[1] <= attention_mask.shape[1]   # the shorter caption is padded
        assert torch.isfinite(text_embeds).all()

        loss = run_training_step(model, batch)

        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')
        # requires_grad isn't a useful check here: ComfyUI leaves it on for some unused text encoder parameters
        # (e.g. logit_scale).
        for module in self.encoder_modules(model):
            assert all(p.grad is None for p in module.parameters()), f'{type(module).__name__} must stay frozen'

    @torch.no_grad()
    def test_text_padding_is_invisible_to_text_encoder(self):
        # Captions are cached in batches, padded to the longest. Each caption's embeddings must be those it gets when
        # encoded alone (as at inference), and the attention mask must mark exactly the padding.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        call_text_encoder = model.get_call_text_encoder_fn(model.get_text_encoders()[self.text_encoder_index])
        embeds_key = self.text_embeds_key

        together = call_text_encoder(CAPTIONS, [False] * len(CAPTIONS))
        for i, caption in enumerate(CAPTIONS):
            out = call_text_encoder([caption], [False])
            alone_mask = self.text_mask(out)[0].bool()
            alone = out[embeds_key][0][alone_mask.to(out[embeds_key].device)]
            if self.text_seq_len is None:
                assert alone_mask.all(), 'a caption encoded alone has no padding'
            mask = self.text_mask(together)[i].bool().to(alone.device)
            assert mask.sum() == len(alone), f'caption {i}: {mask.sum()} unmasked tokens, {len(alone)} alone'
            torch.testing.assert_close(together[embeds_key][i].to(alone.device)[mask], alone, atol=1e-2, rtol=1e-2)

    def test_text_padding_is_invisible_to_diffusion_model(self):
        # A sample's prediction must not change when other samples of the micro-batch pad its text embeddings.
        # Batch A: item 0's caption is padded to item 1's length (or to text_seq_len). Batch B: every caption is cut to
        # item 0's length (item 1 keeps its first tokens), so item 0 has no padding, as at inference. Same latents and
        # seed, so the same noise and timesteps.
        if self.text_mask_key is None:
            pytest.skip('no text mask: the padding is part of the input, as at inference')
        torch.manual_seed(0)
        model = self.make_model('lora')
        padded = self.make_batch(with_mask=False)
        n = int(padded[self.text_mask_key][0].sum())
        if self.text_seq_len is None:
            text = {self.text_embeds_key: [t[:n] for t in padded[self.text_embeds_key]],
                    self.text_mask_key: [m[:n] for m in padded[self.text_mask_key]]}
        else:
            text = {self.text_embeds_key: padded[self.text_embeds_key][:, :n],
                    self.text_mask_key: padded[self.text_mask_key][:, :n]}
        unpadded = {**padded, **text}

        outputs = []
        for batch in (padded, unpadded):
            torch.manual_seed(1)
            output = run_forward(model, batch)[0]
            prediction = output[0] if isinstance(output, tuple) else output   # a tuple starts with the prediction
            outputs.append(prediction[0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    @torch.no_grad()
    def test_v2_encoding_matches_legacy(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        target = (self.latent_w * self.spatial_compression, self.latent_h * self.spatial_compression, 1)

        legacy, v2 = preprocess_legacy_and_v2(model, tmp_path, target)
        spec = model.get_dataset_spec()
        spec.load_vae('cuda')
        # The same seed for both: some VAE functions sample the latent distribution.
        torch.manual_seed(0)
        legacy_latents = model.get_call_vae_fn(model.get_vae())(legacy.pixels)['latents'].cpu()
        batch = LatentEncodeBatch(v2.pixels.to('cuda'), [None, None], [[], []], [False, False])
        torch.manual_seed(0)
        v2_latents = spec.encode_latents(batch)['latents'].cpu()
        if self.float32_vae:
            # Caching divides by 255 on the GPU, so some float32 pixel values differ in the last bit (see the
            # Cosmos-Predict2 test): differences around 1e-4, where encoding bugs give orders of magnitude more.
            torch.testing.assert_close(v2_latents, legacy_latents, atol=1e-3, rtol=0)
        else:
            # The VAE function casts pixels to bfloat16, which absorbs those last-bit differences.
            assert torch.equal(v2_latents, legacy_latents)

        for i, te_spec in enumerate(spec.text_encoders):
            te_spec.load('cuda')   # on the GPU for both, as caching runs it
            legacy_te = model.get_call_text_encoder_fn(model.get_text_encoders()[i])(CAPTIONS, [False] * len(CAPTIONS))
            check_text_encoder_matches_legacy(te_spec, CAPTIONS, legacy_te)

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
        assert not self.encoders_loaded(model)

        masked = []
        for _ in range(2):
            micro_batch = next(loader)
            (latents, *_), (*_, mask) = micro_batch   # the mask is the label's last element
            # The first model input; some models pack latents into patches, so only the batch size is known.
            assert latents.shape[0] == 1 and torch.isfinite(latents).all()
            # The step is collated before it is split into micro-batches, so the image without a mask gets all ones.
            masked.append(bool((mask < 1).any()))
            loss = run_micro_batch(model, micro_batch)
            assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        assert sorted(masked) == [False, True]
        self.check_trainable(model, 'lora')

    def test_adapter_saving(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora')
        saved = check_adapter_saving(model, tmp_path, key_prefix=self.adapter_key_prefix,
                                     peft_config=self.adapter_peft_config, load_back=self.adapter_load_back())
        assert any('lora_A' in k for k in saved) and any('lora_B' in k for k in saved)

    def test_full_model_saving(self, tmp_path):
        if not self.supports_full_fine_tune_saving:
            pytest.skip('the model has no save_model')
        torch.manual_seed(0)
        model = self.make_model('full')
        # Not loaded back: ComfyUI recognizes models by their real sizes.
        check_full_model_saving(model, tmp_path, key_prefix=self.full_model_key_prefix)
