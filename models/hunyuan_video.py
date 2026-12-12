"""HunyuanVideo (the original, text-to-video) on ComfyUI's model code: diffusion model, VAE and text encoders
(LLaVA-LLaMA-3 and CLIP-L) are the ComfyUI ones, loaded from ComfyUI's single-file weights. HunyuanVideo 1.5 is
models/hunyuan_video_15.py; ComfyUI runs both with the same model class."""

import re

from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, PreprocessMediaFile, make_contiguous, randomize_parameters
from utils.common import AUTOCAST_DTYPE
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.supported_models
import comfy.text_encoders.hunyuan_video
from comfy.ldm.flux.layers import timestep_embedding


# Config keys of the earlier HunyuanVideo code (the original repository's code, as a submodule).
REMOVED_CONFIG_KEYS = {
    'ckpt_path': 'diffusion_model, vae and text_encoders (ComfyUI files)',
    'transformer_path': 'diffusion_model (a ComfyUI file)',
    'vae_path': 'vae',
    'llm_path': "text_encoders = [{paths = ['<clip_l file>', '<llava_llama3 file>'], type = 'hunyuan_video'}]",
    'clip_path': "text_encoders = [{paths = ['<clip_l file>', '<llava_llama3 file>'], type = 'hunyuan_video'}]",
    'transformer_dtype': 'diffusion_model_dtype',
}


def convert_original_adapter_keys(state_dict):
    """LoRA keys of the original model's parameter names (with a transformer. prefix, as earlier versions saved
    them) -> ComfyUI's names, with ComfyUI's own renaming. Keys already in ComfyUI's names are unchanged."""
    state_dict = {re.sub(r'^transformer\.', '', k): v for k, v in state_dict.items()}
    return comfy.supported_models.HunyuanVideo.process_unet_state_dict(None, state_dict)


class HunyuanVideoPipeline(ComfyPipeline):
    name = 'hunyuan-video'
    framerate = 24
    checkpointable_layers = ['DoubleBlock', 'SingleBlock']
    adapter_target_modules = ['DoubleStreamBlock', 'SingleStreamBlock']
    keep_in_high_precision = ['img_in', 'time_in', 'vector_in', 'guidance_in', 'txt_in']
    is_video_vae = True

    def __init__(self, config):
        for key, replacement in REMOVED_CONFIG_KEYS.items():
            if key in config['model']:
                raise ValueError(
                    f'HunyuanVideo: the {key} config key was removed. HunyuanVideo now loads the ComfyUI model files; '
                    f'use {replacement}. See docs/supported_models.md.'
                )
        super().__init__(config)
        self.latent_format = comfy.latent_formats.HunyuanVideo()
        self.offloader_double = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.offloader_single = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop('offloader_double', None)
        state.pop('offloader_single', None)
        return state

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(self.config, support_video=True, framerate=self.framerate)

    # ---------------------------------------------------------------- caching

    def get_dataset_spec(self):
        return self.default_dataset_spec()

    def num_text_encoders(self):
        return 1

    def get_call_text_encoder_fn(self, text_encoder):
        @torch.inference_mode()
        def fn(captions, is_video):
            # One caption at a time: ComfyUI crops the prompt template off the LLM's output at positions it finds in
            # the batch's first caption. ComfyUI uses its (video) template for images too.
            embeds, pooled = [], []
            for caption in captions:
                cond, extra = text_encoder.encode_from_tokens_scheduled(text_encoder.tokenize(caption))[0]
                embeds.append(cond[0])
                pooled.append(extra['pooled_output'][0])
            max_length = max(len(e) for e in embeds)
            text_embeds = torch.stack([F.pad(e, (0, 0, 0, max_length - len(e))) for e in embeds])
            attention_mask = torch.zeros(text_embeds.shape[:2], dtype=torch.int64)
            for i, e in enumerate(embeds):
                attention_mask[i, :len(e)] = 1
            return {
                'text_embeds_0': text_embeds.to(self.dtype),
                'attention_mask_0': attention_mask,
                'pooled_0': torch.stack(pooled).to(self.dtype),
            }

        return fn

    # ---------------------------------------------------------------- training

    def load_diffusion_model(self):
        super().load_diffusion_model()
        self._check_diffusion_model()

    def _check_diffusion_model(self):
        model = self.diffusion_model
        if model.in_channels != 16 or model.vector_in is None or model.byt5_in is not None:
            raise ValueError('Only the HunyuanVideo text-to-video model is supported (not I2V, SkyReels I2V, or 1.5: '
                             'use hunyuan_video_15 for that)')

    def convert_adapter_state_dict(self, state_dict):
        # Earlier versions saved LoRAs with the original model's parameter names.
        return convert_original_adapter_keys(state_dict)

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_double = len(diffusion_model.double_blocks)
        for i, block in enumerate(diffusion_model.double_blocks):
            layers.append(DoubleBlock(block, i, self.offloader_double, is_last=(i == num_double - 1)))
        num_single = len(diffusion_model.single_blocks)
        for i, block in enumerate(diffusion_model.single_blocks):
            layers.append(SingleBlock(block, i, self.offloader_single, is_last=(i == num_single - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        mask = inputs['mask']
        text_embeds, text_mask = repad_text(inputs['text_embeds_0'], inputs['attention_mask_0'])
        pooled = inputs['pooled_0']

        bs, channels, num_frames, h, w = latents.shape

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)  # make mask same number of dims as target

        # The embedded guidance strength, as ComfyUI's FluxGuidance node sets it (ComfyUI scales it by 1000).
        guidance = torch.full((bs,), float(self.model_config.get('guidance', 1.0)))

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')
        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()
        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=latents.device))
        else:
            t = dist.sample((bs,)).to(latents.device)
        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)
        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        x = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        return (x, t * 1000, text_embeds, text_mask, pooled, guidance), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        double_blocks = diffusion_model.double_blocks
        single_blocks = diffusion_model.single_blocks
        num_double_blocks = len(double_blocks)
        num_single_blocks = len(single_blocks)
        double_blocks_to_swap = blocks_to_swap // 2
        # This swaps more than blocks_to_swap total blocks. A bit odd, but the model does have twice as many
        # single blocks as double. I'm just replicating the behavior of Musubi Tuner.
        single_blocks_to_swap = (blocks_to_swap - double_blocks_to_swap) * 2 + 1

        assert double_blocks_to_swap <= num_double_blocks - 2 and single_blocks_to_swap <= num_single_blocks - 2, (
            f'Cannot swap more than {num_double_blocks - 2} double blocks and {num_single_blocks - 2} single blocks. '
            f'Requested {double_blocks_to_swap} double blocks and {single_blocks_to_swap} single blocks.'
        )

        self.offloader_double = ModelOffloader(
            'DoubleBlock', double_blocks, num_double_blocks, double_blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        self.offloader_single = ModelOffloader(
            'SingleBlock', single_blocks, num_single_blocks, single_blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.double_blocks = None
        diffusion_model.single_blocks = None
        diffusion_model.to('cuda')
        diffusion_model.double_blocks = double_blocks
        diffusion_model.single_blocks = single_blocks
        self.prepare_block_swap_training()
        print(
            f'Block swap enabled. Swapping {blocks_to_swap} blocks, double blocks: {double_blocks_to_swap}, single blocks: {single_blocks_to_swap}.'
        )

    def prepare_block_swap_training(self):
        for offloader in (self.offloader_double, self.offloader_single):
            offloader.enable_block_swap()
            offloader.set_forward_only(False)
            offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        for offloader in (self.offloader_double, self.offloader_single):
            if disable_block_swap:
                offloader.disable_block_swap()
            offloader.set_forward_only(True)
            offloader.prepare_block_devices_before_forward()

    # ---------------------------------------------------------------- random components for tests
    # (see ComfyPipeline._init_random_diffusion_model)

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.hunyuan_video.model.HunyuanVideoParams fields, e.g. hidden_size,
        num_heads (head size hidden_size / num_heads = sum(axes_dim)), axes_dim, depth, depth_single_blocks,
        context_in_dim (= the LLM's hidden size), vec_in_dim (= CLIP-L's). The defaults are the real sizes."""
        unet_config = {
            'image_model': 'hunyuan_video', 'in_channels': 16, 'out_channels': 16, 'vec_in_dim': 768,
            'context_in_dim': 4096, 'hidden_size': 3072, 'mlp_ratio': 4.0, 'num_heads': 24, 'depth': 20,
            'depth_single_blocks': 40, 'axes_dim': [16, 56, 56], 'theta': 256, 'patch_size': [1, 2, 2], 'qkv_bias': True,
            'guidance_embed': True, 'meanflow': False, 'byt5': False, 'use_cond_type_embedding': False, 'vision_in_dim': None,
            'meanflow_sum': False,
            **unet_config_overrides,
        }
        self._init_random_diffusion_model(comfy.supported_models.HunyuanVideo(unet_config))
        self._check_diffusion_model()

    @staticmethod
    def random_vae_state_dict():
        """The HunyuanVideo VAE. ComfyUI builds it at its real width from the weight file, so this is full size.
        Random weights in the layout of the VAE file."""
        import comfy.ldm.models.autoencoder
        # As comfy.sd.VAE builds it for a file with decoder.conv_in.conv.weight.
        ddconfig = {'double_z': True, 'z_channels': 16, 'resolution': 256, 'in_channels': 3, 'out_ch': 3, 'ch': 128,
                    'ch_mult': [1, 2, 4, 4], 'num_res_blocks': 2, 'attn_resolutions': [], 'dropout': 0.0,
                    'conv3d': True, 'time_compress': 4}
        vae = comfy.ldm.models.autoencoder.AutoencoderKL(ddconfig=ddconfig, embed_dim=16)
        randomize_parameters(vae)
        return vae.state_dict()

    def init_random_vae(self, state_dict=None):
        """state_dict: from random_vae_state_dict(), to build it once for several models."""
        self._init_random_vae(state_dict if state_dict is not None else self.random_vae_state_dict())

    def init_random_text_encoder(self, llama_config, clip_config):
        """LLaVA-LLaMA-3 and CLIP-L. llama_config overrides comfy.text_encoders.llama.Llama2Config (e.g.
        hidden_size, intermediate_size, num_hidden_layers >= 3: ComfyUI takes the third-to-last hidden state,
        num_attention_heads, num_key_value_heads, head_dim); clip_config overrides CLIP-L's config (e.g. hidden_size,
        intermediate_size, num_hidden_layers, num_attention_heads)."""
        self._init_random_text_encoder(
            0, comfy.text_encoders.hunyuan_video.hunyuan_video_clip(dtype_llama=torch.bfloat16),
            comfy.text_encoders.hunyuan_video.HunyuanVideoTokenizer,
            {'llama_model_config': llama_config, 'clip_l_model_config': clip_config},
        )


def repad_text(embeds, masks):
    """Text embeddings are cached padded (at the end) to the longest caption of the batch they were encoded in: cut
    each to its caption and pad to the longest of this batch. Returns embeddings [B, L, D] and mask [B, L] (int64)."""
    items = [e[:int(m.sum())] for e, m in zip(embeds, masks)]
    max_length = max(len(e) for e in items)
    padded = torch.stack([F.pad(e, (0, 0, 0, max_length - len(e))) for e in items])
    mask = torch.zeros(padded.shape[:2], dtype=torch.int64)
    for i, e in enumerate(items):
        mask[i, :len(e)] = 1
    return padded, mask


def token_refiner(txt_in, x, timesteps, mask, mask_additive):
    """ComfyUI's TokenRefiner.forward, with the mean over the caption's tokens only. ComfyUI averages over all tokens,
    as it encodes one caption at a time, without padding (so its mean is this one); training batches pad captions."""
    t = txt_in.t_embedder(timestep_embedding(timesteps, 256, time_factor=1.0).to(x.dtype))
    m = mask.to(x.dtype).unsqueeze(-1)
    c = (x * m).sum(dim=1) / m.sum(dim=1)
    c = t + txt_in.c_embedder(c.to(x.dtype))
    x = txt_in.input_embedder(x)
    return txt_in.individual_token_refiner(x, c, mask_additive)


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        if not model.params.guidance_embed:
            raise NotImplementedError('Only the guidance-distilled HunyuanVideo model is supported')
        self.img_in = model.img_in
        self.time_in = model.time_in
        self.vector_in = model.vector_in
        self.guidance_in = model.guidance_in
        self.txt_in = model.txt_in
        self.pe_embedder = model.pe_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        x, timesteps, txt, txt_mask, y, guidance = inputs

        # As ComfyUI's HunyuanVideo._forward / forward_orig. Text tokens come first in the joint sequence.
        bs = x.shape[0]
        img_ids = self.img_ids(x)
        txt_ids = torch.zeros((bs, txt.shape[1], 3), device=x.device, dtype=x.dtype)
        initial_shape = torch.tensor(x.shape, device=x.device)

        img = self.img_in(x)
        vec = self.time_in(timestep_embedding(timesteps, 256, time_factor=1.0).to(img.dtype))
        vec = vec + self.vector_in(y[:, :self.params.vec_in_dim])
        vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))

        txt_mask_additive = (txt_mask - 1).to(img.dtype) * torch.finfo(img.dtype).max
        txt = token_refiner(self.txt_in, txt, timesteps, txt_mask, txt_mask_additive)

        pe = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))
        pe.requires_grad_(True)

        # Boolean, so that pipeline parallelism doesn't need a gradient for it; the same attention weights as
        # ComfyUI's additive mask.
        attn_mask = torch.ones((bs, 1, 1, txt.shape[1] + img.shape[1]), dtype=torch.bool, device=img.device)
        attn_mask[:, 0, 0, :txt.shape[1]] = txt_mask.bool()

        return make_contiguous(img, txt, vec, pe, attn_mask, initial_shape)


class DoubleBlock(nn.Module):
    def __init__(self, block, block_idx, offloader, is_last=False):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader
        self.is_last = is_last   # joins text and image into one sequence for the single blocks

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        img, txt, vec, pe, attn_mask, initial_shape = inputs

        self.offloader.wait_for_block(self.block_idx)
        img, txt = self.block(img=img, txt=txt, vec=vec, pe=pe, attn_mask=attn_mask)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            txt_len = torch.tensor(txt.shape[1], device=img.device)
            return make_contiguous(torch.cat((txt, img), 1), vec, pe, attn_mask, txt_len, initial_shape)
        return make_contiguous(img, txt, vec, pe, attn_mask, initial_shape)


class SingleBlock(nn.Module):
    def __init__(self, block, block_idx, offloader, is_last=False):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader
        # The last block passes on only what the final layer uses: with pipeline parallelism, every float tensor sent
        # to the next stage must get a gradient back.
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, vec, pe, attn_mask, txt_len, initial_shape = inputs

        self.offloader.wait_for_block(self.block_idx)
        x = self.block(x, vec=vec, pe=pe, attn_mask=attn_mask)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(x, vec, txt_len, initial_shape)
        return make_contiguous(x, vec, pe, attn_mask, txt_len, initial_shape)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, vec, txt_len, initial_shape = inputs
        img = x[:, txt_len.item():]
        initial_shape = initial_shape.tolist()
        img = self.final_layer(img, vec, modulation_dims=None)  # (N, T, patch_size ** 2 * out_channels)

        shape = initial_shape[-len(self.patch_size):]
        for i in range(len(shape)):
            shape[i] = shape[i] // self.patch_size[i]
        img = img.reshape([img.shape[0]] + shape + [self.out_channels] + self.patch_size)
        img = img.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return img.reshape(initial_shape[0], self.out_channels, initial_shape[2], initial_shape[3], initial_shape[4])
