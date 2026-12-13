"""Chroma: the shared image model tests (image_model_tests.py), with tiny random models."""

import pytest
import torch

from tests.models.training_step import run_forward

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import chroma  # noqa: E402
from tests.models.image_model_tests import NOT_LOADED, ImageModelTests  # noqa: E402
from src.models.chroma.module.layers import Approximator  # noqa: E402  (on the path once models.chroma is imported)

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


class TestChroma(ImageModelTests):
    pipeline_class = chroma.ChromaPipeline
    model_type = 'chroma'
    latent_channels = 16
    spatial_compression = 8
    text_dim = TEXT_DIM
    text_embeds_key, text_mask_key = 't5_embed', 't5_attention_mask'
    text_seq_len = 512   # the text encoder pads every caption to 512 tokens
    # Its tiny random model has large activations (outputs ~7): bfloat16 rounding with a different text length gives
    # differences up to ~0.06; the extra padding token ~1, a batch-wide mask ~3.
    padding_atol = 0.2
    APPROXIMATOR = dict(approximator_in_dim=64, approximator_hidden_size=64, approximator_depth=2)

    @property
    def unused_params(self):
        # Computed under no_grad on purpose (as in the original Chroma training code), so full fine-tuning never
        # trains it.
        a = self.APPROXIMATOR
        approximator = Approximator(a['approximator_in_dim'], 128, a['approximator_hidden_size'], a['approximator_depth'])
        return {f'distilled_guidance_layer.{name}' for name, _ in approximator.named_parameters()}

    def model_config(self):
        return {'diffusers_path': NOT_LOADED, 'transformer_path': NOT_LOADED}

    def init_random_diffusion_model(self, model):
        # Head size hidden_size / num_heads = sum(axes_dim).
        model.init_random_diffusion_model(context_in_dim=TEXT_DIM, hidden_size=128, num_heads=2, depth=2,
                                          depth_single_blocks=2, axes_dim=[16, 24, 24], **self.APPROXIMATOR)

    def init_random_encoders(self, model):
        model.init_random_vae(block_out_channels=[32, 32, 32, 32])
        model.init_random_text_encoder(d_model=TEXT_DIM, d_ff=128, d_kv=32, num_heads=2, num_layers=2,
                                       feed_forward_proj='gated-gelu')

    def encoders_loaded(self, model):
        return model.diffusers_pipeline.vae is not None or model.diffusers_pipeline.text_encoder_2 is not None

    def encoder_modules(self, model):
        return [model.vae, model.text_encoder_2]

    # Chroma attends to one padding token after the caption, as its training code and Diffusers do (kept on purpose,
    # decided 2026-12-12, docs/working_docs/DATASET_V2_MIGRATION.md). So padding is invisible down to caption + one
    # padding token, not down to the caption alone (where ComfyUI inference without padding differs).

    def _item_0_prediction(self, model, padded, length):
        """Item 0's prediction with the text of `padded` (cached at 512 tokens) cut to `length` tokens, mask kept."""
        batch = {**padded, self.text_embeds_key: padded[self.text_embeds_key][:, :length],
                 self.text_mask_key: padded[self.text_mask_key][:, :length]}
        torch.manual_seed(1)   # the same noise and timesteps for every length
        return run_forward(model, batch)[0][0].float()

    def _model_and_batch(self):
        torch.manual_seed(0)
        model = self.make_model('lora')
        padded = self.make_batch(with_mask=False)
        return model, padded, int(padded[self.text_mask_key][0].sum())

    @torch.no_grad()
    def test_text_padding_is_invisible_to_diffusion_model(self):
        # Replaces the shared test: cut to the caption plus one padding token, item 0 gets what it gets padded to 512.
        model, padded, n = self._model_and_batch()
        torch.testing.assert_close(self._item_0_prediction(model, padded, n + 1),
                                   self._item_0_prediction(model, padded, 512), atol=self.padding_atol, rtol=2e-2)

    @torch.no_grad()
    def test_diffusion_model_attends_to_one_padding_token(self):
        # Cut to the caption alone, the padding token is missing, and the prediction changes by more than
        # test_text_padding_is_invisible_to_diffusion_model allows: so the token counts.
        model, padded, n = self._model_and_batch()
        diff = (self._item_0_prediction(model, padded, n) - self._item_0_prediction(model, padded, 512)).abs().max()
        assert diff > self.padding_atol, diff

    @torch.no_grad()
    def test_text_padding_of_other_samples_is_invisible(self):
        # Item 0's prediction must not depend on item 1's caption length (40 tokens, or its first 5). Both padded to
        # 512, as cached.
        torch.manual_seed(0)
        model = self.make_model('lora')
        long = self.make_batch(with_mask=False, lengths=(5, 40))
        short_mask = long[self.text_mask_key].clone()
        short_mask[1, 5:] = 0
        short = {**long, self.text_mask_key: short_mask}
        outputs = []
        for batch in (long, short):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)
