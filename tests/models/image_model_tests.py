"""The per-model tests for image models on the generic dataset spec (CommonPipeline.get_dataset_spec), as a
class to subclass per model: ComfyImageModelTests (comfy_image_model_tests.py) for ComfyPipeline models (see
test_z_image.py), ImageModelTests with the hooks of ModelHooks for BasePipeline models (see test_auraflow.py).

A file that tests several variants of a model runs all of ImageModelTests for one of them. For the others, subclass
only what differs: DiffusionModelTests for another diffusion model, EncoderTests for other encoders (see
test_flux2.py). ReferenceTests are for models that take reference images.

Tiny randomly initialized models, no weight files: the model's init_random_* methods build them from a tiny config.
test_cosmos_predict2.py describes each test.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from tests.models.dataset_path import cache_and_load, check_spec_pickles, write_image_dataset
from tests.models.saving import check_adapter_saving, check_full_model_saving
from tests.models.training_step import (
    CHECKPOINTING_CASES, CHECKPOINT_CONFIGS, autocast_to_float32, check_gradients, check_matrix_optimizer_params,
    check_pipeline_stage_boundaries, run_forward, run_micro_batch, run_training_step,
)
from utils import common
from utils.pipeline import get_activation_checkpoint_func

# Path config values only select the variant. Nothing should ever open them.
NOT_LOADED = '/nonexistent/weights-are-not-loaded-in-tests'

CAPTIONS = ['a photo of a cat', 'a long caption about a dog sitting on a red couch in the afternoon sun']
BATCH_SIZE = len(CAPTIONS)


class ModelHooks:
    """What the tests need to know about a model: set the attributes and methods below. Has no tests itself."""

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
    matrix_optimizer_exclude_optional = ()  # prefixes in matrix_optimizer_exclude that only exist in other variants
    # Tolerance of the model-specific tests that compare bfloat16 predictions with different padding. bfloat16 rounding
    # differs between sequence lengths, more so for tiny random models with large activations. It also differs between
    # GPUs, so prefer comparing in float32, as test_text_padding_is_invisible_to_diffusion_model does.
    padding_atol = 2e-2
    # Saved key prefixes. The defaults are ComfyUI's format.
    adapter_key_prefix = 'diffusion_model.'
    adapter_peft_config = True        # PEFT's adapter_config.json is saved next to the adapter
    full_model_key_prefix = ''
    full_model_extra_keys = ()        # saved besides the parameters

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

    def check_full_model(self, model, saved):
        """More checks of a saved full model's state dict, e.g. that ComfyUI's model loads it."""


class DiffusionModelTests(ModelHooks):
    """The tests that depend on the diffusion model's parameters and layers."""

    @pytest.mark.parametrize('adapter, with_mask', [('lora', False), ('full', True)], ids=['lora-no_mask', 'full-mask'])
    def test_training_step(self, adapter, with_mask):
        torch.manual_seed(0)
        model = self.make_model(adapter)

        loss = run_training_step(model, self.make_batch(with_mask))

        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)
        # Training from cached inputs must not load the VAE or text encoder.
        assert not self.encoders_loaded(model)

    def test_matrix_optimizer_exclude(self):
        model = self.make_model('full')
        check_matrix_optimizer_params(
            model, self.diffusion_model(model), allow_unmatched=self.matrix_optimizer_exclude_optional)

    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_pipeline_stage_boundaries(self, adapter):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        check_pipeline_stage_boundaries(model, self.make_batch(with_mask=True))

    def test_full_model_saving(self, tmp_path):
        if not self.supports_full_fine_tune_saving:
            pytest.skip('the model has no save_model')
        torch.manual_seed(0)
        model = self.make_model('full')
        # Not loaded back: ComfyUI recognizes models by their real sizes.
        _, saved = check_full_model_saving(model, tmp_path, key_prefix=self.full_model_key_prefix,
                                           extra_keys=self.full_model_extra_keys)
        self.check_full_model(model, saved)


class EncoderTests(ModelHooks):
    """The tests that depend on the VAE and text encoders, and on the dataset spec."""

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

    def test_spec_pickles(self):
        # Built as cache_dataset.py builds it: no diffusion model, VAE or text encoder loaded.
        check_spec_pickles(self.pipeline_class(self.make_config('lora')))

    def test_dataset_path(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        # Both 3:2, so they share an aspect-ratio bucket; a mask on the first. The captions differ in length.
        directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], CAPTIONS)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}

        loader = cache_and_load(model, tmp_path, top, directory, micro_batch_size=2, gradient_accumulation_steps=1)
        assert len(loader) == 1
        # Caching unloads the VAE and text encoder; training doesn't need them.
        assert not self.encoders_loaded(model)

        micro_batch = next(loader)
        (latents, *_), (*_, mask, _) = micro_batch   # the label ends with the mask and the gradient scale
        # The first model input; some models pack latents into patches, so only the batch size is known.
        assert latents.shape[0] == BATCH_SIZE and torch.isfinite(latents).all()
        # collate fills in ones for the image without a mask.
        assert sorted(bool((m < 1).any()) for m in mask) == [False, True]
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')


class ImageModelTests(DiffusionModelTests, EncoderTests):
    """All tests. Subclass as `class Test<Model>(ImageModelTests)`."""

    @pytest.mark.parametrize('adapter, checkpointing', CHECKPOINTING_CASES)
    def test_training_step_activation_checkpointing(self, adapter, checkpointing):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        checkpoint_func = get_activation_checkpoint_func(CHECKPOINT_CONFIGS[checkpointing])

        loss = run_training_step(model, self.make_batch(with_mask=True), checkpoint_func=checkpoint_func)

        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)

    def test_text_padding_is_invisible_to_diffusion_model(self):
        # A sample's prediction must not change when other samples of the micro-batch pad its text embeddings.
        # Batch A: item 0's caption is padded to item 1's length (or to text_seq_len). Batch B: every caption is cut to
        # item 0's length (item 1 keeps its first tokens), so item 0 has no padding, as at inference. Same latents and
        # seed, so the same noise and timesteps.
        # In float32: one bfloat16 rounding step of these outputs is up to 0.03, and how many elements are off by one
        # depends on the GPU. In float32 the differences are at most ~1e-4 (Qwen-Image; ~1e-6 for most models), while
        # padding that isn't masked changes the prediction by ~1 (Ernie-Image).
        if self.text_mask_key is None:
            pytest.skip('no text mask: the padding is part of the input, as at inference')
        torch.manual_seed(0)
        model = self.make_model('lora')
        self.diffusion_model(model).to(torch.float32)
        padded = self.make_batch(with_mask=False)
        n = int(padded[self.text_mask_key][0].sum())
        if self.text_seq_len is None:
            padded[self.text_embeds_key] = [t.float() for t in padded[self.text_embeds_key]]
            text = {self.text_embeds_key: [t[:n] for t in padded[self.text_embeds_key]],
                    self.text_mask_key: [m[:n] for m in padded[self.text_mask_key]]}
        else:
            padded[self.text_embeds_key] = padded[self.text_embeds_key].float()
            text = {self.text_embeds_key: padded[self.text_embeds_key][:, :n],
                    self.text_mask_key: padded[self.text_mask_key][:, :n]}
        unpadded = {**padded, **text}

        outputs = []
        for batch in (padded, unpadded):
            torch.manual_seed(1)
            with autocast_to_float32():
                output = run_forward(model, batch)[0]
            prediction = output[0] if isinstance(output, tuple) else output   # a tuple starts with the prediction
            outputs.append(prediction[0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=1e-3, rtol=0)

    def test_adapter_saving(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora')
        saved = check_adapter_saving(model, tmp_path, key_prefix=self.adapter_key_prefix,
                                     peft_config=self.adapter_peft_config, load_back=self.adapter_load_back())
        assert any('lora_A' in k for k in saved) and any('lora_B' in k for k in saved)


class ReferenceTests(ModelHooks):
    """Reference images (edit training). The items of a micro-batch can have references of different sizes and numbers:
    directories with and without control_path share buckets, and references can keep their own aspect ratio."""
    max_refs = 3

    def ref_latents(self, sizes):
        """An item's reference latents, of the given (h, w), at most max_refs."""
        return [torch.randn(*self.latent_shape(1)[1:-2], h, w) for h, w in sizes[:self.max_refs]]

    def make_batch_with_refs(self, ref_sizes, with_mask=True):
        """ref_sizes: per item, the (h, w) of each reference latent."""
        return {**self.make_batch(with_mask), 'ref_latents': [self.ref_latents(sizes) for sizes in ref_sizes]}

    @pytest.mark.parametrize('ref_sizes', [
        [[(8, 6), (8, 6)], [(8, 6), (8, 6)]],
        [[(8, 6), (4, 10)], [(6, 8)]],
        [[(8, 6)], []],
    ], ids=['same', 'different', 'missing'])
    def test_training_step_with_references(self, ref_sizes):
        torch.manual_seed(0)
        model = self.make_model('lora')
        batch = self.make_batch_with_refs(ref_sizes)
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, 'lora')
        check_pipeline_stage_boundaries(model, batch)

    @torch.no_grad()
    def test_padded_references_are_invisible(self):
        # An item's prediction doesn't change when another item of its micro-batch has more, fewer or other references
        # (padded, and masked), as it gets alone at inference. Also if it has none itself.
        torch.manual_seed(0)
        model = self.make_model('lora')
        base = self.make_batch(with_mask=False)
        own = self.ref_latents([(8, 6), (4, 10)])
        for mine, theirs in [(own, [(6, 8)]), (own, [(4, 12), (10, 4)]), (own, [(10, 10), (4, 4), (8, 6)]), ([], [(8, 6)])]:
            outputs = []
            for refs in ([mine, mine], [mine, self.ref_latents(theirs)]):
                torch.manual_seed(1)
                outputs.append(run_forward(model, {**base, 'ref_latents': refs})[0][0].float())
            torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    def load_reference_dataset(self, model, tmp_path, **directory_settings):
        """The one micro-batch of a dataset of two 96x48 images with one reference each, of 50x70 and 64x64 pixels: other
        aspect ratios than the targets, and each other."""
        directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], ['a cat', 'a dog'])
        controls = tmp_path / 'data' / 'controls'
        controls.mkdir()
        rng = np.random.default_rng(1)
        for i, (w, h) in enumerate([(50, 70), (64, 64)]):
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(controls / f'img{i}.png')
        directory |= {'control_path': str(controls), **directory_settings}
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}
        return next(cache_and_load(model, tmp_path, top, directory, micro_batch_size=2, gradient_accumulation_steps=1))
