from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from models.base import ComfyPipeline, make_contiguous, randomize_parameters
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.ops
import comfy.supported_models
import comfy.text_encoders.qwen3vl
import comfy.text_encoders.qwen_image21
from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.qwen_image21.model import QwenImage21TransformerBlock


# The blocks' forward pass, in place of ComfyUI's QwenImage21TransformerBlock.forward. The same computation (without
# reference images), written so that torch.compile captures a block as one graph which all blocks share, and without
# in-place operations that break backward().
#
# Tokens are [text, target image]. is_text: (N, 1) bool. mod: (batch size + 1, 4, dim), the modulation shared by every
# block; the last row is for t = 0, which modulates text.

def _modulation(mod, i, is_text):
    # broadcasts to (batch size, N, dim)
    return torch.where(is_text, mod[-1:, i, None], mod[:-1, i, None])


def _modulated_norm(norm, x, scale):
    # Autocast runs the norm in float32. Cast back: given an input of another dtype than their weight's, ComfyUI's
    # quantized Linears dequantize the whole weight in every forward pass instead of using their int8 kernel.
    return (norm(x) * (1 + scale)).to(x.dtype)


def _attention(attn, x, pe, text_len, key_mask):
    B, N, _ = x.shape
    q = attn.to_q(x).view(B, N, attn.heads, -1)
    k = attn.to_k(x).view(B, N, attn.heads, -1)
    v = attn.to_v(x).view(B, N, attn.heads, -1).transpose(1, 2)
    q = apply_rope1(attn.norm_q(q), pe).to(v.dtype).transpose(1, 2)
    k = apply_rope1(attn.norm_k(k), pe).to(v.dtype).transpose(1, 2)
    # Text is causal, so it never sees its padding, which is on the right. The image attends to everything but padding.
    # Not flash attention for the (few) text tokens: with it, torch.compile compiles the block separately for text
    # lengths that are multiples of 8 and that aren't.
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        text = F.scaled_dot_product_attention(q[:, :, :text_len], k[:, :, :text_len], v[:, :, :text_len], is_causal=True)
    if key_mask is None:
        image = F.scaled_dot_product_attention(q[:, :, text_len:], k, v)
    else:
        # ComfyUI's version prefers cuDNN, which is much faster than PyTorch's default for attention with a mask.
        image = comfy.ops.scaled_dot_product_attention(q[:, :, text_len:], k, v, attn_mask=key_mask)
    out = torch.cat([text, image], dim=2).transpose(1, 2).reshape(B, N, -1)
    return attn.to_out[0](out)


def _block_forward(block, x, mod, pe, text_len, key_mask):
    is_text = (torch.arange(x.shape[1], device=x.device) < text_len).unsqueeze(1)
    scale1, gate1, scale2, gate2 = [_modulation(mod, i, is_text) for i in range(4)]
    x = torch.addcmul(x, _attention(block.attn, _modulated_norm(block.img_norm1, x, scale1), pe, text_len, key_mask), gate1)
    x = torch.addcmul(x, block.img_mlp(_modulated_norm(block.img_norm2, x, scale2)), gate2)
    return x


_comfy_block_forward = QwenImage21TransformerBlock.forward


def _forward(self, *args, block_forward=None, **kwargs):
    """block(..., block_forward=f) runs f(block, ...). Training calls blocks through their __call__ rather than calling
    _block_forward on them directly, so that module hooks fire: block swapping moves blocks back to the GPU in backward
    hooks."""
    if block_forward is not None:
        return block_forward(self, *args, **kwargs)
    return _comfy_block_forward(self, *args, **kwargs)

QwenImage21TransformerBlock.forward = _forward


class QwenImage21Pipeline(ComfyPipeline):
    name = 'qwen_image21'
    spatial_compression = 16
    channels = 64
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['QwenImage21TransformerBlock']
    matrix_optimizer_exclude = ['img_in', 'txt_in', 'time_text_embed', 'modulation', 'norm_out', 'proj_out']
    keep_in_high_precision = ['img_in', 'txt_in', 'time_text_embed', 'modulation', 'norm_out', 'proj_out']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latent_format = comfy.latent_formats.QwenImage21()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    # Randomly initialized components for tests (see ComfyPipeline._init_random_diffusion_model).

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.qwen_image21.model.QwenImage21Transformer2DModel arguments, e.g.
        num_layers, num_attention_heads, attention_head_dim (= sum(axes_dims_rope)), context_in_dim (= the text
        encoder's hidden size). The defaults are the real sizes."""
        unet_config = {'image_model': 'qwen_image21', 'in_channels': 64, 'out_channels': 64, 'num_layers': 32,
                       'attention_head_dim': 128, 'num_attention_heads': 32, 'context_in_dim': 4096, **unet_config_overrides}
        self._init_random_diffusion_model(comfy.supported_models.QwenImage21(unet_config))

    def init_random_vae(self, dim=96, dec_dim=96):
        """The Qwen-Image 2.1 VAE (Wan 2.2 layout, 64 channels, RGBA), with encoder / decoder width dim / dec_dim."""
        import comfy.ldm.wan.vae2_2
        vae = comfy.ldm.wan.vae2_2.WanVAE(
            dim=dim, dec_dim=dec_dim, z_dim=64, dim_mult=[1, 2, 4, 8, 8], num_res_blocks=2, attn_scales=[],
            temperal_downsample=[False, True, True, True], dropout=0.0, image_channels=4, patch_size=1, temporal_kernel=1,
        )
        randomize_parameters(vae)
        self._init_random_vae(vae.state_dict())

    def init_random_text_encoder(self, vision_config, **config_overrides):
        """Qwen3-VL-8B; config_overrides change its config (comfy.text_encoders.llama.Qwen3VL_8BConfig), e.g.
        hidden_size, num_hidden_layers. vision_config: the vision tower's sizes (hidden_size, intermediate_size, depth,
        deepstack_visual_indexes < depth), which ComfyUI takes from a table rather than the config; the vision tower
        is built but unused for text-to-image."""
        table = comfy.text_encoders.qwen3vl.QWEN3VL_VISION
        real_vision = table['qwen3vl_8b']
        table['qwen3vl_8b'] = vision_config
        try:
            # dtype_llama: what comfy.sd.load_clip detects from the (bf16) weight file.
            self._init_random_text_encoder(
                0, comfy.text_encoders.qwen_image21.te(dtype_llama=torch.bfloat16),
                comfy.text_encoders.qwen_image21.QwenImage21Tokenizer, {'qwen3vl_8b_model_config': config_overrides},
            )
        finally:
            table['qwen3vl_8b'] = real_vision

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_blocks = len(diffusion_model.transformer_blocks)
        for i, block in enumerate(diffusion_model.transformer_blocks):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def get_conds(self, inputs, num_image_tokens):
        text_embeds = inputs['text_embeds_0']
        attention_mask = inputs['attention_mask_0']
        # text embeds are variable length
        lengths = {e.size(0) for e in text_embeds}
        max_seq_len = max(lengths)
        if len(lengths) > 1:
            # Attention gets a mask. Make its length a multiple of 8: torch.compile compiles the block separately for
            # masks that are and aren't.
            max_seq_len += -(max_seq_len + num_image_tokens) % 8
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in text_embeds]
        )
        attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attention_mask]
        )
        assert text_embeds.shape[:2] == attention_mask.shape[:2]
        attention_mask = attention_mask.to(torch.bool)
        return text_embeds, attention_mask

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        mask = inputs['mask']

        bs, c, h, w = latents.shape
        device = latents.device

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

        return (noisy_latents, t, *self.get_conds(inputs, h * w)), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.transformer_blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.transformer_blocks = None
        diffusion_model.to('cuda')
        diffusion_model.transformer_blocks = blocks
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
        self.img_in = model.img_in
        self.txt_in = model.txt_in
        self.time_text_embed = model.time_text_embed
        self.modulation = model.modulation
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    def build_sequence(self, x, context, context_mask):
        # Text, then the target image. ComfyUI's build_sequence also splices reference images into the text.
        bs, _, h, w = x.shape
        device = x.device
        txt = self.txt_in(context)
        img = self.img_in(x.flatten(2).transpose(1, 2))
        txt_len = txt.shape[1]

        text_ids = torch.arange(txt_len, device=device, dtype=torch.float32).unsqueeze(1).expand(txt_len, 3)
        hh = torch.arange(h, device=device, dtype=torch.float32) - (h - h // 2)
        ww = torch.arange(w, device=device, dtype=torch.float32) - (w - w // 2)
        img_ids = torch.stack([torch.full((h, w), txt_len, device=device, dtype=torch.float32), hh[:, None].expand(h, w), ww[None, :].expand(h, w)], dim=-1).flatten(0, 1)

        # Different from source. Text is padded on the right to the longest caption of the micro-batch; as in
        # ComfyUI inference, which never pads, the target image's frame position is each sample's own text length
        # (text_len - n_padding), not text_len. So one pe per sample: (B, N, 1, ...).
        ids = torch.cat([text_ids, img_ids], dim=0)
        pad_lens = (txt_len - context_mask.sum(dim=1)).tolist()
        pe_by_pad = {}
        for n_pad in set(pad_lens):
            sample_ids = ids.clone()
            sample_ids[txt_len:, 0] -= n_pad
            pe_by_pad[n_pad] = self.pe_embedder(sample_ids.unsqueeze(0)).transpose(1, 2)
        pe = torch.cat([pe_by_pad[n_pad] for n_pad in pad_lens]).contiguous()

        # Different from source. Image tokens must only attend to non-padding tokens in text. Empty without padding,
        # as attention is faster without a mask.
        if any(pad_lens):
            key_mask = torch.cat([context_mask, context_mask.new_ones(bs, h * w)], dim=1)[:, None, None, :]
        else:
            key_mask = context_mask.new_empty(0)
        return torch.cat([txt, img], dim=1), pe, key_mask

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        x, timesteps, context, context_mask = inputs

        H, W = x.shape[-2:]
        dtype = x.dtype

        hidden_states, pe, key_mask = self.build_sequence(x, context, context_mask)
        sizes = torch.tensor([H, W], device=hidden_states.device)

        # pipeline rounds t*1000 and t to the compute dtype; text tokens modulate from t = 0
        t = ((timesteps * 1000).to(dtype) / 1000).to(dtype)
        temb = self.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
        scale1, gate1, scale2, gate2 = self.modulation(temb).chunk(4, dim=-1)
        mod = torch.stack([scale1, gate1.tanh(), scale2, gate2.tanh()], dim=1)

        # The RoPE is a constant, but floating-point tensors sent between pipeline stages must get a gradient. So send
        # its bits as int32, or every block would compute a gradient for it that nothing uses.
        pe = pe.view(torch.int32)

        # context_mask: the blocks take the text length from its shape. As a value in a tensor, reading it would sync
        # with the GPU and break the compiled graph.
        return make_contiguous(hidden_states, temb, mod, pe, context_mask, key_mask, sizes)


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader, is_last=False):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader
        self.is_last = is_last
        self.block_forward = _block_forward

    def compile(self, *args, **kwargs):
        # Compile only what is the same for every block, so that all blocks share one compiled graph. Compiling forward()
        # would recompile for is_last, and with block swapping for every block_idx, until the recompile limit, after
        # which the remaining blocks silently run uncompiled.
        self.block_forward = torch.compile(_block_forward, *args, **kwargs)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, temb, mod, pe, context_mask, key_mask, sizes = inputs

        self.offloader.wait_for_block(self.block_idx)
        hidden_states = self.layer(
            hidden_states, mod, pe.view(torch.float32), text_len=context_mask.shape[1],
            key_mask=key_mask if key_mask.numel() > 0 else None, block_forward=self.block_forward,
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            # Only what FinalLayer uses. A pipeline stage must use every floating-point tensor it is sent.
            return make_contiguous(hidden_states, temb, sizes)
        return make_contiguous(hidden_states, temb, mod, pe, context_mask, key_mask, sizes)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm_out = model.norm_out
        self.proj_out = model.proj_out
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        hidden_states, temb, sizes = inputs
        H, W = sizes.tolist()
        B = hidden_states.shape[0]
        hidden_states = self.norm_out(hidden_states[:, -H*W:], temb[:-1])
        hidden_states = self.proj_out(hidden_states)
        return hidden_states.transpose(1, 2).reshape(B, self.out_channels, H, W)
