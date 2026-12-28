"""Flux (and Flux Kontext): the shared image model tests (image_model_tests.py), with tiny random models, plus
reference images (control_path). Two text encoders: CLIP-L (pooled only) and T5; the shared text tests look at T5."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import flux  # noqa: E402
from tests.models.image_model_tests import NOT_LOADED, ImageModelTests, ReferenceTests  # noqa: E402
from tests.models.saving import save_full_model  # noqa: E402
from tests.models.training_step import run_micro_batch  # noqa: E402

pytestmark = pytest.mark.gpu

CLIP_DIM, T5_DIM = 32, 64
T5_SEQ_LEN = 512    # the Diffusers pipeline pads T5 to this


class TestFlux(ImageModelTests, ReferenceTests):
    pipeline_class = flux.FluxPipeline
    model_type = 'flux'
    latent_channels = 16
    spatial_compression = 8
    text_dim = T5_DIM
    # T5 pads every caption to 512 tokens, and the model has no text mask: the padding is part of the input.
    text_embeds_key, text_mask_key = 't5_embed', None
    text_seq_len = T5_SEQ_LEN
    text_encoder_index = 1
    # test_padded_references_are_invisible: the tiny random model's outputs are ~5; bfloat16 rounding with another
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

    def test_reference_positions(self):
        # References follow the target's tokens, at position index 1, side by side as ComfyUI's default ("offset")
        # method places them: the target (8x6 latent pixels, 4x3 patches) is taller than wide, so the second reference
        # goes to its right, 3 patches over.
        model = self.make_model('lora')
        (x, *_, img_ids, _, _, img_seq_len, _), (target, _) = model.prepare_inputs(self.make_batch_with_refs([[(8, 6)] * 2] * 2))
        n = (self.latent_h // 2) * (self.latent_w // 2)
        assert img_seq_len.tolist() == [n] * 2 and x.shape[1] == 3 * n and target.shape[1] == n
        rows, cols = torch.meshgrid(torch.arange(self.latent_h // 2), torch.arange(self.latent_w // 2), indexing='ij')
        rows, cols = rows.flatten().float(), cols.flatten().float()
        for j, (index, col_offset) in enumerate([(0, 0), (1, 0), (1, 3)]):
            ids = img_ids[0, j * n:(j + 1) * n].cpu()
            assert torch.equal(ids[:, 0], torch.full((n,), float(index))), j
            assert torch.equal(ids[:, 1], rows), j
            assert torch.equal(ids[:, 2], cols + col_offset), j

    def test_reference_positions_with_different_sizes(self):
        # Each item's own tokens, at the positions they have when its references are alone in a batch.
        model = self.make_model('lora')
        batch = self.make_batch(with_mask=True)
        sizes = [[(8, 6), (4, 10), (6, 6)], [(4, 12), (10, 4)]]
        ref_latents = [[torch.randn(self.latent_channels, h, w) for h, w in s] for s in sizes]

        def own_tokens(refs, i):
            """{position: token} of item i's references"""
            (x, *_, img_ids, _, _, img_seq_len, key_mask), _ = model.prepare_inputs({**batch, 'ref_latents': refs})
            n = int(img_seq_len[0])
            valid = key_mask[i, -(x.shape[1] - n):] if key_mask.shape[1] else torch.ones(x.shape[1] - n, dtype=torch.bool)
            return {tuple(p.tolist()): t for p, t, v in zip(img_ids[i, n:], x[i, n:], valid) if v}

        for i in range(2):
            alone, mixed = own_tokens([ref_latents[i]] * 2, i), own_tokens(ref_latents, i)
            assert len(alone) == sum(h * w // 4 for h, w in sizes[i])
            assert alone.keys() == mixed.keys()
            assert all(torch.equal(alone[p], mixed[p]) for p in alone)

    @pytest.mark.parametrize('ref_sizing', [None, 'own_ar'])
    def test_dataset_path_with_references(self, tmp_path, ref_sizing):
        torch.manual_seed(0)
        model = self.make_model('lora', with_encoders=True)
        micro_batch = self.load_reference_dataset(model, tmp_path, **({'ref_sizing': ref_sizing} if ref_sizing else {}))
        (x, *_, img_seq_len, key_mask), (target, *_) = micro_batch
        assert img_seq_len[0] == target.shape[1]     # the target's tokens, then the reference's
        ref_mask = key_mask[:, -(x.shape[1] - target.shape[1]):]
        if ref_sizing is None:
            assert x.shape[1] == 2 * target.shape[1] and key_mask.shape[1] == 0     # resized to the target
        else:
            # Their own aspect ratios at the area of the target (96x48): 64x80 and 64x64 pixels, 16x16 per token.
            assert sorted(ref_mask.sum(1).tolist()) == [16, 20]
        loss = run_micro_batch(model, micro_batch)
        assert loss.ndim == 0 and torch.isfinite(loss), f'bad loss: {loss}'
