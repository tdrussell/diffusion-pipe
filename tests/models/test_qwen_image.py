"""Qwen-Image and Qwen-Image-Edit (original, 2509, 2511): the shared tests for ComfyUI models
(comfy_image_model_tests.py), plus reference images (edit training) as ComfyUI's edit nodes encode them. Tiny random
models, except the Qwen2.5-VL vision tower, which ComfyUI builds at its real size."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from dataset_v2.media import SourceMedia  # noqa: E402
from dataset_v2.spec import TextEncodeBatch  # noqa: E402
from models import qwen_image  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests, ComfyModelHooks  # noqa: E402
from tests.models.dataset_path import FileReader  # noqa: E402
from tests.models.image_model_tests import DiffusionModelTests, ReferenceTests  # noqa: E402
from tests.models.training_step import run_micro_batch  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64   # Qwen2.5-VL's hidden size
# Head size attention_head_dim = sum(axes_dims_rope).
TINY_UNET = dict(num_layers=2, num_attention_heads=2, attention_head_dim=64, axes_dims_rope=(16, 24, 24),
                 joint_attention_dim=TEXT_DIM)


class QwenImageHooks(ComfyModelHooks):
    pipeline_class = qwen_image.QwenImagePipeline
    model_type = 'qwen_image'
    text_encoder_type = 'qwen_image'
    latent_channels = 16
    spatial_compression = 8
    latent_frames = 1
    text_dim = TEXT_DIM
    edit_mode = None
    unet_overrides = {}
    # bfloat16 rounding with a different sequence length, tiny random model.
    padding_atol = 4e-2

    @property
    def unused_params(self):
        # The last block's text output: no block after it.
        last = f'transformer_blocks.{TINY_UNET["num_layers"] - 1}.'
        return {last + m + p for m in ('attn.to_add_out.', 'txt_mlp.net.0.proj.', 'txt_mlp.net.2.')
                for p in ('weight', 'bias')}

    def model_config(self):
        config = super().model_config()
        if self.edit_mode is not None:
            config['edit_mode'] = self.edit_mode
        return config

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**TINY_UNET, **self.unet_overrides)

    def init_random_encoders(self, model):
        model.init_random_vae(dim=32)
        # head_dim (128) is fixed.
        model.init_random_text_encoder(hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1)

    def check_full_model(self, model, saved):
        # Loads strictly into ComfyUI's model of the same size; for 2511 with the buffer ComfyUI detects it by.
        import comfy.ops
        comfy_model = comfy.ldm.qwen_image.model.QwenImageTransformer2DModel(
            in_channels=64, out_channels=16, **TINY_UNET, **self.unet_overrides, operations=comfy.ops.disable_weight_init)
        comfy_model.load_state_dict(saved, strict=True)


class TestQwenImage(QwenImageHooks, ComfyImageModelTests):
    def test_lora_leaves_out_last_text_output(self):
        model = self.make_model('lora')
        last = f'transformer_blocks.{TINY_UNET["num_layers"] - 1}.'
        targets = model.get_target_modules(model.diffusion_model)
        assert not [t for t in targets if t.startswith(last) and ('to_add_out' in t or 'txt_mlp' in t)]
        assert any(t.startswith(last) and 'add_q_proj' in t for t in targets)

    def test_removed_config_keys(self):
        config = self.make_config('lora')
        config['model']['diffusers_path'] = '/x'
        with pytest.raises(ValueError, match='diffusers_path'):
            self.pipeline_class(config)

    def test_references_need_edit_mode(self):
        model = self.make_model('lora')
        with pytest.raises(ValueError, match='edit_mode'):
            model._check_refs([[torch.zeros(3, 1, 8, 8, dtype=torch.uint8)], []])
        spec = model.get_dataset_spec()
        assert not spec.text_encoders[0].uses_refs and spec.ref_sizing.mode == 'match_target'
        assert not spec.ref_sizing_configurable     # sized as ComfyUI's edit nodes size them, so not a dataset setting


class EditTests(QwenImageHooks, ReferenceTests):
    """Reference images, which keep their own aspect ratio (as ComfyUI sizes them)."""

    @torch.no_grad()
    def test_text_encoding_with_references(self):
        # Captions with reference images are encoded one at a time, as ComfyUI's edit node encodes them; in a batch
        # with other captions, each gets the embeddings it gets alone, and the mask covers exactly those.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        spec = model.get_dataset_spec()
        te = spec.text_encoders[0]
        te.load('cuda')
        refs = [torch.randint(0, 256, (3, 1, 56, 84), dtype=torch.uint8, device='cuda') for _ in range(self.max_refs)]
        captions = ['a cat', 'make the cat a dog, with a hat and a red scarf', 'a photo']
        batch_refs = [refs, refs, []]
        together = te.encode(TextEncodeBatch(captions, [False] * 3, batch_refs))
        lengths = together['attention_mask_0'].sum(1).tolist()
        for i in range(3):
            alone = te.encode(TextEncodeBatch(captions[i:i + 1], [False], batch_refs[i:i + 1]))
            assert alone['attention_mask_0'].all() and alone['attention_mask_0'].shape[1] == lengths[i]
            torch.testing.assert_close(together['text_embeds_0'][i, :lengths[i]], alone['text_embeds_0'][0])
            assert (together['text_embeds_0'][i, lengths[i]:] == 0).all()
        # The image's tokens are in the embeddings (more tokens than the caption alone without references).
        assert lengths[0] > model.get_call_text_encoder_fn(model.get_text_encoders()[0])(['a cat'], [False])['text_embeds_0'].shape[1] + 4

    def test_dataset_path_with_references(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        micro_batch = self.load_reference_dataset(model, tmp_path)
        (x, _, _, ref_tokens, _, key_mask), _ = micro_batch
        # The references at about 1024x1024 pixels, their own aspect ratios (as ComfyUI): different token counts,
        # the shorter padded and masked.
        counts = sorted((key_mask[:, -ref_tokens.shape[1]:].sum(1)).tolist())
        sizing = qwen_image.EDIT_MODES[self.edit_mode]['latent']
        expected = []
        for w, h in [(50, 70), (64, 64)]:
            s = (sizing.area * w / h) ** 0.5
            pw, ph = (round(s / sizing.round) * sizing.round, round(sizing.area / s / sizing.round) * sizing.round)
            lw, lh = pw // 8, ph // 8   # the VAE crops to multiples of 8
            expected.append(((lh + 1) // 2) * ((lw + 1) // 2))
        assert counts == sorted(expected), (counts, expected)
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'

    @torch.no_grad()
    def test_reference_sizing_matches_comfyui(self, tmp_path):
        # The references the VLM and the VAE get have the sizes ComfyUI's edit node gives them.
        import math
        model = self.pipeline_class(self.make_config('lora'))
        spec = model.get_dataset_spec()
        path = tmp_path / 'ref.png'
        Image.fromarray(np.zeros((70, 50, 3), dtype=np.uint8)).save(path)
        media = SourceMedia(SimpleNamespace(path=str(path), media_type=0, mask=None, refs=[str(path)]), FileReader())
        latent_ref = media.refs(spec.ref_sizing, None, spec.round_w, spec.round_h)[0]
        vlm_ref = media.refs(spec.text_encoders[0].ref_sizing, None, spec.round_w, spec.round_h)[0]
        scale = math.sqrt(1024 * 1024 / (50 * 70))
        if self.edit_mode == 'edit':
            # TextEncodeQwenImageEdit: one image of round(side * scale) for both.
            expected_latent = expected_vlm = (round(70 * scale), round(50 * scale))
        else:
            # TextEncodeQwenImageEditPlus: multiples of 8 at 1024x1024 for the VAE, 384x384 for the VLM.
            expected_latent = (round(70 * scale / 8) * 8, round(50 * scale / 8) * 8)
            vlm_scale = math.sqrt(384 * 384 / (50 * 70))
            expected_vlm = (round(70 * vlm_scale), round(50 * vlm_scale))
        assert tuple(latent_ref.shape[-2:]) == expected_latent
        assert tuple(vlm_ref.shape[-2:]) == expected_vlm


class TestQwenImageEdit(EditTests):
    edit_mode = 'edit'
    max_refs = 1

    def test_reference_positions(self):
        # As ComfyUI's "index" methods: reference j at position index j + 1, on its own grid centered at 0, after the
        # image's tokens.
        model = self.make_model('lora')
        (_, _, _, ref_tokens, ref_ids, key_mask), _ = model.prepare_inputs(self.make_batch_with_refs([[(6, 10)], [(9, 7)]]))
        assert ref_tokens.shape == (2, 5 * 4, 64)    # the larger: 9x7 padded to 10x8, 2x2 patches
        ids = ref_ids[0, :15]
        assert (ids[:, 0] == 1).all()
        assert ids[:, 1].unique().tolist() == [-1, 0, 1] and ids[:, 2].unique().tolist() == [-2, -1, 0, 1, 2]
        n_img = (self.latent_h // 2) * (self.latent_w // 2)
        assert key_mask.shape[1] == 40 + n_img + 20 and key_mask[0, -5:].sum() == 0 and key_mask[1, -20:].all()

    def test_one_reference_only(self):
        model = self.make_model('lora')
        ref = torch.zeros(3, 1, 8, 8, dtype=torch.uint8)
        with pytest.raises(ValueError, match='one reference'):
            model._check_refs([[ref, ref]])

    def test_edit_mode_is_in_the_cache_fingerprints(self):
        config = self.make_config('lora')
        spec = self.pipeline_class(config).get_dataset_spec()
        config['model']['edit_mode'] = 'edit_plus'
        other_spec = self.pipeline_class(config).get_dataset_spec()
        assert other_spec.latent_fingerprint != spec.latent_fingerprint
        assert other_spec.text_encoders[0].fingerprint != spec.text_encoders[0].fingerprint


class TestQwenImageEdit2511(EditTests, DiffusionModelTests):
    # edit_plus, with 2511's reference method: reference tokens modulated as at timestep 0.
    edit_mode = 'edit_plus'
    unet_overrides = {'default_ref_method': 'index_timestep_zero'}
    full_model_extra_keys = ('__index_timestep_zero__',)     # the empty buffer by which ComfyUI detects 2511

    @torch.no_grad()
    def test_references_modulated_at_timestep_zero(self):
        # The image's prediction changes with the timestep; with 2511's method, the references' modulation doesn't,
        # so their contribution (output with minus without them, for a fixed image) isn't 2509's.
        torch.manual_seed(0)
        model = self.make_model('lora')
        batch = self.make_batch_with_refs([[(6, 10)], [(6, 10)]], with_mask=False)
        (x, t, txt, ref_tokens, ref_ids, key_mask), _ = model.prepare_inputs(batch, timestep_quantile=0.5)
        inputs = tuple(a.cuda() for a in (x, t, txt, ref_tokens, ref_ids, key_mask))

        def forward(method):
            model.diffusion_model.default_ref_method = method
            h = inputs
            for layer in model.to_layers():
                h = layer(h)
            return h.float()
        try:
            zero, plain = forward('index_timestep_zero'), forward('index')
        finally:
            model.diffusion_model.default_ref_method = 'index_timestep_zero'
        assert not torch.allclose(zero, plain)
