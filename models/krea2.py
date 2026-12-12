from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
import peft

from models.base import ComfyPipeline, make_contiguous, PreprocessMediaFile, randomize_parameters
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift, is_main_process
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.supported_models
import comfy.text_encoders.krea2
import comfy.text_encoders.qwen3vl
from comfy.ldm.flux.layers import timestep_embedding


class Krea2Pipeline(ComfyPipeline):
    name = 'krea2'
    checkpointable_layers = ['InitialLayer', 'TransformerLayer']
    adapter_target_modules = ['SingleStreamBlock', 'TextFusionTransformer']
    keep_in_high_precision = ['first', 'last', 'tmlp', 'tproj', 'txtfusion', 'txtmlp']
    spatial_compression = 8
    channels = 16
    is_video_vae = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_video_vae = True
        self.latent_format = comfy.latent_formats.Wan21()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    # override this to target the txtmlp weights with LoRA
    def get_target_modules(self, target_model):
        target_modules = set()
        for name, module in target_model.named_modules():
            if (module.__class__.__name__ not in self.adapter_target_modules) and ('txtmlp' not in name):
                continue
            for full_submodule_name, submodule in module.named_modules(prefix=name):
                if isinstance(submodule, nn.Linear):
                    target_modules.add(full_submodule_name)
        return list(target_modules)

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(
            self.config,
            # Qwen-Image VAE, so the latents need to be 5D with 1 frame
            support_video=True,
            framerate=16,  # doesn't matter but has to be set
        )

    def get_dataset_spec(self):
        # An image model with a video VAE: latents are [C, 1, H, W] (the base class keeps the frame axis for
        # is_video_vae).
        return self.default_dataset_spec()

    # Randomly initialized components for tests (see ComfyPipeline._init_random_diffusion_model).

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.krea2.model.SingleStreamDiT arguments, e.g. features, heads, kvheads
        (head size features / heads = 128, as ComfyUI's model detection assumes), layers, txtdim (= the text encoder's
        hidden size), txtheads, txtkvheads. The defaults are the real sizes."""
        unet_config = {'image_model': 'krea2', 'features': 6144, 'channels': 16, 'patch': 2, 'layers': 28, 'heads': 48,
                       'kvheads': 12, 'txtlayers': 12, 'txtdim': 2560, **unet_config_overrides}
        self._init_random_diffusion_model(comfy.supported_models.Krea2(unet_config))

    def init_random_vae(self, dim=96):
        """The Qwen-Image VAE (Wan 2.1 layout, 16 channels), with width dim."""
        import comfy.ldm.wan.vae
        vae = comfy.ldm.wan.vae.WanVAE(dim=dim, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                                       temperal_downsample=[False, True, True], dropout=0.0)
        randomize_parameters(vae)
        self._init_random_vae(vae.state_dict())

    def init_random_text_encoder(self, vision_config, **config_overrides):
        """Qwen3-VL-4B; config_overrides change its config (comfy.text_encoders.llama.Qwen3VL_4BConfig), e.g.
        hidden_size. It taps 12 layers up to the 35th, so it needs num_hidden_layers=36. vision_config: the vision
        tower's sizes (hidden_size, intermediate_size, depth, deepstack_visual_indexes < depth), which ComfyUI takes
        from a table rather than the config; the vision tower is built but unused for text."""
        table = comfy.text_encoders.qwen3vl.QWEN3VL_VISION
        real_vision = table['qwen3vl_4b']
        table['qwen3vl_4b'] = vision_config
        try:
            # dtype_llama: what comfy.sd.load_clip detects from the (bf16) weight file.
            self._init_random_text_encoder(
                0, comfy.text_encoders.krea2.te(dtype_llama=torch.bfloat16), comfy.text_encoders.krea2.Krea2Tokenizer,
                {'qwen3vl_4b_model_config': config_overrides},
            )
        finally:
            table['qwen3vl_4b'] = real_vision

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_blocks = len(diffusion_model.blocks)
        for i, block in enumerate(diffusion_model.blocks):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    # def to_layers(self):
    #     return [Wrapper(self.diffusion_model)]

    def get_conds(self, inputs):
        text_embeds = inputs['text_embeds_0']
        attention_mask = inputs['attention_mask_0']
        # text embeds are variable length
        max_seq_len = max([e.size(0) for e in text_embeds])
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

        conds = self.get_conds(inputs)

        bs, c, f, h, w = latents.shape
        device = latents.device

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)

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
        t_expanded = t.view(-1, 1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        return (noisy_latents, t, *conds), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.blocks = None
        diffusion_model.to('cuda')
        diffusion_model.blocks = blocks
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
        self.first = model.first
        self.tmlp = model.tmlp
        self.tproj = model.tproj
        self.txtfusion = model.txtfusion
        self.txtmlp = model.txtmlp
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, timesteps, context, attention_mask = inputs
        b5, c5, t5, h5, w5 = x.shape
        x = x.reshape(b5 * t5, c5, h5, w5)
        bs, c, H_orig, W_orig = x.shape

        patch = self.patch
        # Pad the latent up to a multiple of patch (as Flux/Lumina/QwenImage do); crop back at the end.
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
        H, W = x.shape[-2], x.shape[-1]
        h_, w_ = H // patch, W // patch

        # context arrives as (B, seq, txtlayers*txtdim); reshape to (B, txtlayers, seq, txtdim).
        context = self._unpack_context(context)

        img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        img = self.first(img)

        t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
        tvec = self.tproj(t)

        # Different from ComfyUI, which never pads text: mask the padding of the micro-batch's shorter captions, as
        # Diffusers does (the layerwise blocks attend across tap layers of one token and need none).
        context = self.txtfusion(context, mask=attention_mask.view(bs, 1, 1, -1))
        context = self.txtmlp(context)

        txtlen, imglen = context.shape[1], img.shape[1]
        combined = torch.cat((context, img), dim=1)

        # combined attention_mask
        img_mask = torch.ones((bs, imglen), dtype=torch.bool, device=attention_mask.device)
        attention_mask = torch.cat((attention_mask, img_mask), dim=1).view(bs, 1, 1, -1)

        sizes = torch.tensor([txtlen, imglen, h_, w_, H_orig, W_orig, b5, t5], device=combined.device)

        # Position ids: text at 0, image at (0, h_idx, w_idx).
        device = combined.device
        txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
        imgids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
        imgids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
        imgids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
        imgpos = imgids.reshape(1, h_ * w_, 3).repeat(bs, 1, 1)
        pos = torch.cat((txtpos, imgpos), dim=1)

        freqs = self.pe_embedder(pos)

        outputs = make_contiguous(combined, t, tvec, freqs, attention_mask, sizes)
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
        combined, t, tvec, freqs, attention_mask, sizes = inputs

        self.offloader.wait_for_block(self.block_idx)
        combined = self.layer(combined, tvec, freqs, attention_mask)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            # Only what FinalLayer uses. With pipeline parallelism, a float tensor the next stage ignores (tvec,
            # freqs) gets no gradient, which crashes DeepSpeed.
            return make_contiguous(combined, t, sizes)
        return make_contiguous(combined, t, tvec, freqs, attention_mask, sizes)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.last = model.last
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        combined, t, sizes = inputs
        txtlen, imglen, h_, w_, H_orig, W_orig, b5, t5 = sizes
        final = self.last(combined, t)
        out = final[:, txtlen:txtlen + imglen, :]
        patch = self.patch
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
                        h=h_, w=w_, ph=patch, pw=patch, c=self.channels)
        out = out[:, :, :H_orig, :W_orig]  # crop padding back off
        out = out.reshape(b5, t5, self.channels, H_orig, W_orig).movedim(1, 2)
        return out


# class Wrapper(nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model

#     def forward(self, inputs):
#         x_chunk, timesteps, context, attn_mask = inputs
#         out = self.model(x_chunk, timesteps, context=context, attention_mask=None)
#         return out
