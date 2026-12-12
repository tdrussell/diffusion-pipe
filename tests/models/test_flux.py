"""Flux (and Flux Kontext): the shared image model tests (image_model_tests.py), with tiny random models, plus
reference images (control_path). Two text encoders: CLIP-L (pooled only) and T5; the shared text tests look at T5."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import flux  # noqa: E402
from tests.models.image_model_tests import NOT_LOADED, ImageModelTests  # noqa: E402
from dataset_v2.media import SourceMedia  # noqa: E402
from dataset_v2.spec import LatentEncodeBatch  # noqa: E402
from tests.models.dataset_path import cache_and_load, write_image_dataset  # noqa: E402
from tests.models.legacy_differential import _FileReader  # noqa: E402
from tests.models.saving import save_full_model  # noqa: E402
from tests.models.training_step import (  # noqa: E402
    check_pipeline_stage_boundaries, run_forward, run_micro_batch, run_training_step,
)

pytestmark = pytest.mark.gpu

CLIP_DIM, T5_DIM = 32, 64
T5_SEQ_LEN = 512    # the Diffusers pipeline pads T5 to this


class TestFlux(ImageModelTests):
    pipeline_class = flux.FluxPipeline
    model_type = 'flux'
    latent_channels = 16
    spatial_compression = 8
    text_dim = T5_DIM
    # T5 pads every caption to 512 tokens, and the model has no text mask: the padding is part of the input.
    text_embeds_key, text_mask_key = 't5_embed', None
    text_seq_len = T5_SEQ_LEN
    text_encoder_index = 1
    # test_missing_references_are_invisible: the tiny random model's outputs are ~5; bfloat16 rounding with another
    # sequence length gives differences up to ~0.06, attending to the padded reference ~0.6-1.
    padding_atol = 0.15
    adapter_key_prefix = 'transformer.'   # Diffusers format (save_lora_weights), without PEFT's adapter_config.json
    adapter_peft_config = False

    TRANSFORMER = dict(num_layers=2, num_single_layers=2, attention_head_dim=32, axes_dims_rope=[8, 12, 12],
                       num_attention_heads=2, joint_attention_dim=T5_DIM, pooled_projection_dim=CLIP_DIM)

    def model_config(self):
        return {'diffusers_path': NOT_LOADED, 'transformer_path': NOT_LOADED, 'guidance': 1.0}

    def make_text(self, lengths):
        return {**super().make_text(lengths), 'clip_embed': torch.randn(len(lengths), CLIP_DIM, dtype=torch.bfloat16)}

    def init_random_diffusion_model(self, model):
        model.init_random_diffusion_model(**self.TRANSFORMER)

    def init_random_encoders(self, model):
        model.init_random_vae(block_out_channels=[32, 32, 32, 32])
        model.init_random_text_encoder(0, hidden_size=CLIP_DIM, intermediate_size=2 * CLIP_DIM, projection_dim=CLIP_DIM,
                                       num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=77)
        model.init_random_text_encoder(1, d_model=T5_DIM, d_ff=128, d_kv=32, num_heads=2, num_layers=2,
                                       feed_forward_proj='gated-gelu')

    def encoders_loaded(self, model):
        p = model.diffusers_pipeline
        return any(m is not None for m in (p.vae, p.text_encoder, p.text_encoder_2))

    def encoder_modules(self, model):
        return [model.vae, model.text_encoder, model.text_encoder_2]

    def adapter_load_back(self):
        # As train.py loads adapter.init_from_existing: configure_adapter skips it, and load_adapter_weights creates
        # the LoRA (Diffusers' load_lora_weights) on a model without one.
        def load_back(save_dir):
            config = self.make_config('lora')
            config['adapter']['init_from_existing'] = str(save_dir)
            model = self.pipeline_class(config)
            self.init_random_diffusion_model(model)
            model.configure_adapter(config['adapter'])
            model.load_adapter_weights(config['adapter']['init_from_existing'])
            return model
        return load_back

    def test_full_model_saving(self, tmp_path):
        # Saved in the original (BFL) format, as ComfyUI loads it: q, k, v merged, other names. The saved state dict
        # must load strictly into ComfyUI's Flux module of the same size (built, never run). Values are checked through
        # the parameters that keep their shape.
        import comfy.ops
        import comfy.supported_models
        from comfy.ldm.flux.model import Flux
        torch.manual_seed(0)
        model = self.make_model('full')
        _, saved, _ = save_full_model(model, tmp_path)
        t = self.TRANSFORMER
        unet_config = dict(
            in_channels=self.latent_channels, out_channels=self.latent_channels, vec_in_dim=CLIP_DIM,
            context_in_dim=T5_DIM, hidden_size=t['num_attention_heads'] * t['attention_head_dim'], mlp_ratio=4.0,
            num_heads=t['num_attention_heads'], depth=t['num_layers'], depth_single_blocks=t['num_single_layers'],
            axes_dim=t['axes_dims_rope'], theta=10000, patch_size=2, qkv_bias=True, guidance_embed=True,
            txt_ids_dims=[],
        )
        # ComfyUI's key renaming on load (the norms' .scale -> .weight).
        state_dict = comfy.supported_models.Flux({**unet_config, 'image_model': 'flux'}).process_unet_state_dict(saved)
        comfy_flux = Flux(**unet_config, operations=comfy.ops.disable_weight_init, device='meta')
        comfy_flux.load_state_dict(state_dict, strict=True, assign=True)
        assert all(v.dtype == torch.bfloat16 for v in saved.values())
        transformer = model.transformer
        q, k, v = (transformer.transformer_blocks[0].attn.to_q.weight, transformer.transformer_blocks[0].attn.to_k.weight,
                   transformer.transformer_blocks[0].attn.to_v.weight)
        assert torch.equal(saved['double_blocks.0.img_attn.qkv.weight'], torch.cat([q, k, v]).detach().cpu().bfloat16())
        assert torch.equal(saved['txt_in.weight'], transformer.context_embedder.weight.detach().cpu().bfloat16())
        # Diffusers' final norm gives (scale, shift), ComfyUI's (shift, scale).
        scale, shift = transformer.norm_out.linear.weight.detach().cpu().bfloat16().chunk(2)
        assert torch.equal(saved['final_layer.adaLN_modulation.1.weight'], torch.cat([shift, scale]))

    # ---------------------------------------------------------------- reference images (Flux Kontext)

    def make_batch_with_refs(self, num_refs, with_mask=True):
        """A cached batch whose items have num_refs reference latents each (control_path; resized to the target)."""
        batch = self.make_batch(with_mask)
        shape = (self.latent_channels, self.latent_h, self.latent_w)
        batch['ref_latents'] = [[torch.randn(shape) for _ in range(num_refs)] for _ in batch['caption']]
        return batch

    @pytest.mark.parametrize('num_refs', [1, 2])
    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step_with_references(self, adapter, num_refs):
        torch.manual_seed(0)
        model = self.make_model(adapter)
        loss = run_training_step(model, self.make_batch_with_refs(num_refs))
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)

    def test_pipeline_stage_boundaries_with_references(self):
        torch.manual_seed(0)
        check_pipeline_stage_boundaries(self.make_model('lora'), self.make_batch_with_refs(2))

    def test_reference_positions(self):
        # References follow the target's tokens, at position index 1, side by side as ComfyUI's default ("offset")
        # method places them: the target (8x6 latent pixels, 4x3 patches) is taller than wide, so the second reference
        # goes to its right, 3 patches over.
        model = self.make_model('lora')
        (x, *_, img_ids, _, _, img_seq_len, _), (target, _) = model.prepare_inputs(self.make_batch_with_refs(2))
        n = (self.latent_h // 2) * (self.latent_w // 2)
        assert img_seq_len.tolist() == [n] * 2 and x.shape[1] == 3 * n and target.shape[1] == n
        rows, cols = torch.meshgrid(torch.arange(self.latent_h // 2), torch.arange(self.latent_w // 2), indexing='ij')
        rows, cols = rows.flatten().float(), cols.flatten().float()
        for j, (index, col_offset) in enumerate([(0, 0), (1, 0), (1, 3)]):
            ids = img_ids[0, j * n:(j + 1) * n].cpu()
            assert torch.equal(ids[:, 0], torch.full((n,), float(index))), j
            assert torch.equal(ids[:, 1], rows), j
            assert torch.equal(ids[:, 2], cols + col_offset), j

    def test_legacy_control_latents(self):
        # The legacy dataset code caches one reference per item as control_latents, stacked: the same inputs.
        model = self.make_model('lora')
        batch = self.make_batch_with_refs(1)
        legacy = {k: v for k, v in batch.items() if k != 'ref_latents'}
        legacy['control_latents'] = torch.stack([refs[0] for refs in batch['ref_latents']])
        outputs = []
        for b in (batch, legacy):
            torch.manual_seed(1)
            features, label = model.prepare_inputs(b)
            outputs.append([t for t in (*features, *label) if t is not None])
        for a, b in zip(*outputs, strict=True):
            assert torch.equal(a, b)

    @pytest.mark.parametrize('adapter', ['lora', 'full'])
    def test_training_step_with_different_reference_counts(self, adapter):
        # Directories with and without control_path share buckets, so a micro-batch can mix them.
        torch.manual_seed(0)
        model = self.make_model(adapter)
        batch = self.make_batch_with_refs(2)
        batch['ref_latents'][1] = batch['ref_latents'][1][:1]
        loss = run_training_step(model, batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
        self.check_trainable(model, adapter)
        check_pipeline_stage_boundaries(model, batch)

    @torch.no_grad()
    @pytest.mark.parametrize('other_refs', [1, 2])
    def test_missing_references_are_invisible(self, other_refs):
        # An item without references gives the same prediction whether or not another item of its micro-batch has
        # references (padded for it, and masked), as it does alone at inference.
        torch.manual_seed(0)
        model = self.make_model('lora')
        without = self.make_batch_with_refs(0)
        mixed = self.make_batch_with_refs(other_refs)
        mixed = {**without, 'ref_latents': [[], mixed['ref_latents'][1]]}
        outputs = []
        for batch in (without, mixed):
            torch.manual_seed(1)
            outputs.append(run_forward(model, batch)[0][0].float())
        torch.testing.assert_close(outputs[0], outputs[1], atol=self.padding_atol, rtol=2e-2)

    @torch.no_grad()
    def test_v2_reference_encoding_matches_legacy(self, tmp_path):
        # The legacy code preprocessed a control image like the target (to the target size) and passed it to the VAE
        # function as a second tensor; dataset_v2 resizes it with RefSizing('match_target') and the spec encodes it.
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        target = (self.latent_w * self.spatial_compression, self.latent_h * self.spatial_compression, 1)
        rng = np.random.default_rng(0)
        images, controls = [], []
        for i, ((w, h), (cw, ch)) in enumerate([((100, 70), (50, 90)), ((60, 90), (64, 48))]):
            images.append(tmp_path / f'img{i}.png')
            controls.append(tmp_path / f'ctrl{i}.png')
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(images[-1])
            Image.fromarray(rng.integers(0, 256, (ch, cw, 3), dtype=np.uint8)).save(controls[-1])

        preprocess = model.get_preprocess_media_file_fn()
        legacy_pixels, legacy_controls = [
            torch.stack([preprocess((None, str(path)), None, size_bucket=target)[0][0] for path in paths])
            for paths in (images, controls)]
        spec = model.get_dataset_spec()
        v2_pixels, v2_refs = [], []
        for image, control in zip(images, controls):
            media = SourceMedia(SimpleNamespace(path=str(image), media_type=0, mask=None, refs=[str(control)]),
                                _FileReader())
            v2_pixels.append(media.render(target)[0])
            v2_refs.append([r.cuda() for r in media.refs(spec.ref_sizing, target[:2], spec.round_w, spec.round_h)])
        assert torch.equal(torch.stack([refs[0] for refs in v2_refs]).float().squeeze(2).cpu() / 255, legacy_controls)

        spec.load_vae('cuda')
        torch.manual_seed(0)
        legacy = model.get_call_vae_fn(model.get_vae())(legacy_pixels, legacy_controls)
        torch.manual_seed(0)
        v2 = spec.encode_latents(LatentEncodeBatch(torch.stack(v2_pixels).cuda(), [None, None], v2_refs, [False] * 2))
        assert torch.equal(v2['latents'], legacy['latents'])
        assert all(len(refs) == 1 for refs in v2['ref_latents'])
        assert torch.equal(torch.stack([refs[0] for refs in v2['ref_latents']]), legacy['control_latents'])

    def test_dataset_path_with_references(self, tmp_path):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        directory = write_image_dataset(tmp_path / 'data', [(96, 64), (120, 80)], ['a cat', 'a dog'])
        controls = tmp_path / 'data' / 'controls'
        controls.mkdir()
        rng = np.random.default_rng(1)
        for i, (w, h) in enumerate([(50, 70), (64, 64)]):   # other sizes and aspect ratios than the targets
            Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(controls / f'img{i}.png')
        directory['control_path'] = str(controls)
        top = {'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}

        loader = cache_and_load(model, tmp_path, top, directory, micro_batch_size=2, gradient_accumulation_steps=1)
        micro_batch = next(loader)
        (x, *_, img_seq_len, _), (target, _) = micro_batch
        assert x.shape[1] == 2 * img_seq_len[0] == 2 * target.shape[1]   # the target's tokens, then the reference's
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
