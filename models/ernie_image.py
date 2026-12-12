from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, make_contiguous, random_flux2_vae_state_dict
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift
from utils.offloading import ModelOffloader
import comfy.ldm.common_dit
import comfy.supported_models
import comfy.text_encoders.ernie


def _pad_captions_right(text_encoder):
    """Make padding invisible, as in the reference pipeline, which encodes each caption alone. Captions encoded
    together are padded to equal length. ComfyUI's Mistral tokenizer pads on the left with its pad token (11), but its
    Ministral text encoder builds the attention mask from token 0, so padding went unmasked and shifted the captions'
    positions. Padding on the right with the token the encoder masks: the encoder is causal, so the real tokens'
    embeddings are those of the caption alone, and the attention mask marks the padding (Flux2 does the same)."""
    tokenizer = getattr(text_encoder.tokenizer, text_encoder.tokenizer.clip)
    tokenizer.pad_left = False
    clip = getattr(text_encoder.cond_stage_model, text_encoder.cond_stage_model.clip)
    clip.special_tokens['pad'] = tokenizer.pad_token


class ErnieImagePipeline(ComfyPipeline):
    name = 'ernie_image'
    checkpointable_layers = ['InitialLayer', 'TransformerLayer']
    adapter_target_modules = ['ErnieImageSharedAdaLNBlock']
    keep_in_high_precision = ['x_embedder', 'text_proj', 'time_proj', 'time_embedding', 'adaLN_modulation', 'final_norm', 'final_linear']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latent_format = comfy.latent_formats.Flux2()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def get_dataset_spec(self):
        return self.default_dataset_spec()

    def get_call_text_encoder_fn(self, text_encoder):
        fn = super().get_call_text_encoder_fn(text_encoder)

        def call_text_encoder(captions, is_video):
            _pad_captions_right(text_encoder)
            return fn(captions, is_video)

        return call_text_encoder

    # Randomly initialized components for tests (see ComfyPipeline._init_random_diffusion_model).

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.ernie.model.ErnieImageModel arguments, e.g. hidden_size,
        num_attention_heads (head size hidden_size / num_attention_heads = sum(rope_axes_dim) = 128), num_layers,
        ffn_hidden_size, text_in_dim (= the text encoder's hidden size). ComfyUI's model detection only sets
        image_model; the rest are ErnieImageModel's defaults, the real sizes."""
        self._init_random_diffusion_model(comfy.supported_models.ErnieImage({'image_model': 'ernie', **unet_config_overrides}))

    def init_random_vae(self, decoder_ch=128):
        """A Flux2 VAE (see random_flux2_vae_state_dict)."""
        self._init_random_vae(random_flux2_vae_state_dict(decoder_ch))

    def init_random_text_encoder(self, tekken_model, **config_overrides):
        """Ministral-3-3B; config_overrides change its config (comfy.text_encoders.llama.Ministral3_3BConfig), e.g.
        hidden_size, num_hidden_layers. tekken_model: the tokenizer vocabulary (Mistral tekken JSON), which the real
        weight file contains."""
        # dtype_llama: what comfy.sd.load_clip detects from the (bf16) weight file.
        self._init_random_text_encoder(
            0, comfy.text_encoders.ernie.te(dtype_llama=torch.bfloat16), comfy.text_encoders.ernie.ErnieTokenizer,
            {'ministral3_3b_model_config': config_overrides}, tokenizer_data={'tekken_model': tekken_model},
        )

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_blocks = len(diffusion_model.layers)
        for i, block in enumerate(diffusion_model.layers):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def prepare_inputs(self, inputs, timestep_quantile=None):
        if isinstance(inputs['latents'], list):
            # dataset_v2 collates differently shaped items into lists, which happens only with aspect-ratio bucketing off.
            raise ValueError(
                f'{self.name} needs every item in a micro-batch to have the same size, but got '
                f'{len(inputs["latents"])} items of different sizes. This happens when aspect-ratio bucketing is off '
                '(no min_ar / max_ar / num_ar_buckets / ar_buckets at the top level of the dataset config): turn it on, '
                'or set the micro-batch size to 1 (micro_batch_size_per_gpu, or image_micro_batch_size_per_gpu if set).'
            )
        latents = inputs['latents'].float()
        text_embeds = inputs['text_embeds_0']
        attention_mask = inputs['attention_mask_0']
        mask = inputs['mask']

        bs, c, h, w = latents.shape
        device = latents.device

        # text embeds are variable length
        max_seq_len = max([e.size(0) for e in text_embeds])
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in text_embeds]
        )
        attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attention_mask]
        )
        attention_mask = attention_mask.bool()
        assert text_embeds.shape[:2] == attention_mask.shape[:2]

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=device))
        else:
            t = dist.sample((bs,)).to(device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents
        t = t*1000

        return (noisy_latents, t, text_embeds, attention_mask), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.layers
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.layers = None
        diffusion_model.to('cuda')
        diffusion_model.layers = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.x_embedder = model.x_embedder
        self.text_proj = model.text_proj
        self.pos_embed = model.pos_embed
        self.time_proj = model.time_proj
        self.time_embedding = model.time_embedding
        self.adaLN_modulation = model.adaLN_modulation
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, timesteps, context, context_mask = inputs

        device, dtype = x.device, x.dtype
        B, C, H, W = x.shape
        p, Hp, Wp = self.patch_size, H // self.patch_size, W // self.patch_size
        N_img = Hp * Wp

        img_bsh = self.x_embedder(x)

        text_bth = context
        if self.text_proj is not None and text_bth.numel() > 0:
            text_bth = self.text_proj(text_bth)
        Tmax = text_bth.shape[1]

        hidden_states = torch.cat([img_bsh, text_bth], dim=1)

        text_ids = torch.zeros((B, Tmax, 3), device=device, dtype=torch.float32)
        text_ids[:, :, 0] = torch.linspace(0, Tmax - 1, steps=Tmax, device=x.device, dtype=torch.float32)

        h_len, w_len = float(Hp), float(Wp)
        h_offset, w_offset = 0.0, 0.0

        image_ids = torch.zeros((Hp, Wp, 3), device=device, dtype=torch.float32)
        image_ids[:, :, 1] = image_ids[:, :, 1] + torch.linspace(h_offset, h_len - 1 + h_offset, steps=Hp, device=device, dtype=torch.float32).unsqueeze(1)
        image_ids[:, :, 2] = image_ids[:, :, 2] + torch.linspace(w_offset, w_len - 1 + w_offset, steps=Wp, device=device, dtype=torch.float32).unsqueeze(0)

        # Each sample's image positions start after its own caption, as in the reference (Diffusers) model. Text
        # embeddings are padded on the right to the longest caption of the batch (ComfyUI, which never pads, uses
        # Tmax).
        image_ids = image_ids.view(1, N_img, 3).repeat(B, 1, 1)
        image_ids[:, :, 0] = context_mask.sum(dim=1, dtype=torch.float32).view(B, 1)

        rotary_pos_emb = self.pos_embed(torch.cat([image_ids, text_ids], dim=1)).to(x.dtype)
        del image_ids, text_ids

        sample = self.time_proj(timesteps).to(dtype)
        c = self.time_embedding(sample)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = [
            t.unsqueeze(1).contiguous() for t in self.adaLN_modulation(c).chunk(6, dim=-1)
        ]

        temb = [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]

        attention_mask = torch.cat([torch.ones((B, N_img), device=device, dtype=torch.bool), context_mask], dim=1)[
            :, None, None, :
        ]

        sizes = torch.tensor([H, W, p, Hp, Wp, N_img], device=device)

        outputs = make_contiguous(hidden_states, attention_mask, rotary_pos_emb, c, sizes, *temb)
        # Needed to make reentrant activation checkpointing work, and also compile + non-reentrant (default) checkpointing.
        for item in outputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        return outputs


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader, is_last=False):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, attention_mask, rotary_pos_emb, c, sizes, *temb = inputs

        self.offloader.wait_for_block(self.block_idx)
        hidden_states = self.layer(hidden_states, rotary_pos_emb, temb, attention_mask=attention_mask)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            # Only what FinalLayer uses. With pipeline parallelism, a float tensor the next stage ignores
            # (rotary_pos_emb, temb) gets no gradient, which crashes DeepSpeed.
            return make_contiguous(hidden_states, c, sizes)
        return make_contiguous(hidden_states, attention_mask, rotary_pos_emb, c, sizes, *temb)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_norm =model.final_norm
        self.final_linear = model.final_linear
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, c, sizes = inputs
        B = hidden_states.shape[0]
        H, W, p, Hp, Wp, N_img = sizes
        hidden_states = self.final_norm(hidden_states, c).type_as(hidden_states)
        patches = self.final_linear(hidden_states)[:, :N_img, :]
        output = (
            patches.view(B, Hp, Wp, p, p, self.out_channels)
            .permute(0, 5, 1, 3, 2, 4)
            .contiguous()
            .view(B, self.out_channels, H, W)
        )
        return output
