from collections import defaultdict

from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, make_contiguous, maybe_pad, randomize_parameters
from models.hunyuan_video import repad_text, token_refiner
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.supported_models
import comfy.text_encoders.hunyuan_image
import comfy.text_encoders.hunyuan_video
from comfy.ldm.flux.layers import timestep_embedding

BYT5_DIM = 1472


class HunyuanVideo15Pipeline(ComfyPipeline):
    name = 'hunyuan_video_1.5'
    framerate = 24
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['DoubleStreamBlock']
    # cond_type_embedding is an nn.Embedding and excluded automatically.
    matrix_optimizer_exclude = [
        'img_in', 'time_in', 'txt_in.input_embedder', 'txt_in.t_embedder', 'txt_in.c_embedder',
        'byt5_in', 'vision_in', 'final_layer',
    ]
    keep_in_high_precision = ['img_in', 'time_in', 'txt_in', 'byt5_in', 'final_layer', 'vision_in', 'cond_type_embedding']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latent_format = comfy.latent_formats.HunyuanVideo15()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def get_target_modules(self, target_model):
        # The last block's text output is unused (there are no single blocks after it), so the linear layers that only
        # compute it would never train.
        last = f'double_blocks.{len(target_model.double_blocks) - 1}.'
        return [name for name in super().get_target_modules(target_model)
                if not (last in name and ('.txt_attn.proj' in name or '.txt_mlp.' in name))]

    # ---------------------------------------------------------------- caching

    def num_text_encoders(self):
        return 1

    def text_padding_masks(self, i):
        return (*super().text_padding_masks(i), ('byt5_embeds_0', 'byt5_attention_mask_0'))

    def get_call_text_encoder_fn(self, text_encoder):
        @torch.inference_mode()
        def fn(captions: list[str], is_video: list[bool]):
            # Qwen2.5-VL for every caption; ByT5 only for captions with quoted text (ComfyUI's tokenizer adds byt5
            # tokens only then). Each is padded at the end to the batch's longest, and the padding masked, so every
            # caption gets the embeddings it gets when ComfyUI encodes it alone.
            tokenizer = text_encoder.tokenizer
            llm_key = tokenizer.clip
            tokenizers = {llm_key: getattr(tokenizer, llm_key), 'byt5': tokenizer.byt5}
            original_min_length = {k: t.min_length for k, t in tokenizers.items()}
            try:
                tokens = [text_encoder.tokenize(c) for c in captions]
                byt5_lengths = [len(t['byt5'][0]) if 'byt5' in t else 0 for t in tokens]
                max_length = {k: max((len(t[k][0]) for t in tokens if k in t), default=0) for k in tokenizers}
                for k, t in tokenizers.items():
                    t.min_length = max(max_length[k], 1)
                tokens_dict = defaultdict(list)
                for c in captions:
                    t = text_encoder.tokenize(c)
                    for k in tokenizers:
                        if k in t:
                            maybe_pad(t[k][0], max_length[k], tokenizers[k])
                            tokens_dict[k].append(t[k][0])
            finally:
                for k, t in tokenizers.items():
                    t.min_length = original_min_length[k]

            cond, extra = text_encoder.encode_from_tokens_scheduled(tokens_dict)[0]
            bs = len(captions)
            # ComfyUI drops the attention mask when it is all ones.
            attention_mask = extra.get('attention_mask', torch.ones(cond.shape[:2], dtype=torch.int64)).to(torch.int64)

            byt5_embeds = torch.zeros((bs, max_length['byt5'], BYT5_DIM), dtype=self.dtype)
            byt5_attention_mask = torch.zeros((bs, max_length['byt5']), dtype=torch.int64)
            if 'byt5' in tokens_dict:
                raw = extra['conditioning_byt5small']
                for i, j in enumerate(i for i, n in enumerate(byt5_lengths) if n > 0):
                    n = byt5_lengths[j]
                    byt5_embeds[j, :n] = raw[i, :n].to(self.dtype)
                    byt5_attention_mask[j, :n] = 1

            return {
                'text_embeds_0': cond.to(self.dtype),
                'attention_mask_0': attention_mask,
                'byt5_embeds_0': byt5_embeds,
                'byt5_attention_mask_0': byt5_attention_mask,
            }

        return fn

    # ---------------------------------------------------------------- training

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_blocks = len(diffusion_model.double_blocks)
        for i, block in enumerate(diffusion_model.double_blocks):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        mask = inputs['mask']
        text_embeds, attention_mask = repad_text(inputs['text_embeds_0'], inputs['attention_mask_0'])
        byt5_embeds, byt5_attention_mask = repad_text(inputs['byt5_embeds_0'], inputs['byt5_attention_mask_0'])

        bs, c, f, h, w = latents.shape
        dtype = latents.dtype
        device = latents.device

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)  # make mask same number of dims as target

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

        # Text-to-video: no image conditioning, as ComfyUI's concat_cond without an image (zeros, mask zero).
        cond_latents_concat = torch.zeros(bs, c, f, h, w, dtype=dtype, device=device)
        mask_concat = torch.zeros(bs, 1, f, h, w, dtype=dtype, device=device)
        latent_model_input = torch.cat([noisy_latents, cond_latents_concat, mask_concat], dim=1)

        return (latent_model_input, t*1000, text_embeds, attention_mask, byt5_embeds, byt5_attention_mask), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.double_blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.double_blocks = None
        diffusion_model.to('cuda')
        diffusion_model.double_blocks = blocks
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

    # ---------------------------------------------------------------- random components for tests
    # (see ComfyPipeline._init_random_diffusion_model)

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.hunyuan_video.model.HunyuanVideoParams fields, e.g. hidden_size,
        num_heads (head size hidden_size / num_heads = sum(axes_dim)), axes_dim, depth, context_in_dim (= the LLM's
        hidden size). The defaults are the 480p / 720p text-to-video model's sizes."""
        unet_config = {
            'image_model': 'hunyuan_video', 'in_channels': 65, 'out_channels': 32, 'vec_in_dim': None,
            'context_in_dim': 3584, 'hidden_size': 2048, 'mlp_ratio': 4.0, 'num_heads': 16, 'depth': 54,
            'depth_single_blocks': 0, 'axes_dim': [16, 56, 56], 'theta': 256, 'patch_size': [1, 1, 1], 'qkv_bias': True,
            'guidance_embed': False, 'byt5': True, 'meanflow': False, 'use_cond_type_embedding': True,
            'vision_in_dim': 1152, 'meanflow_sum': True,
            **unet_config_overrides,
        }
        self._init_random_diffusion_model(comfy.supported_models.HunyuanVideo15(unet_config))

    @staticmethod
    def random_vae_state_dict():
        """The HunyuanVideo 1.5 VAE. ComfyUI builds it at its real width from the weight file, so this is full size.
        Random weights in the layout of the VAE file."""
        import comfy.ldm.models.autoencoder
        # As comfy.sd.VAE builds it for a file with a 32-channel decoder.conv_in.conv.weight.
        ddconfig = {'block_out_channels': [128, 256, 512, 1024, 1024], 'in_channels': 3, 'out_channels': 3,
                    'num_res_blocks': 2, 'ffactor_spatial': 16, 'ffactor_temporal': 4, 'downsample_match_channel': True,
                    'upsample_match_channel': True, 'z_channels': 32}
        vae = comfy.ldm.models.autoencoder.AutoencodingEngine(
            regularizer_config={'target': 'comfy.ldm.models.autoencoder.EmptyRegularizer'},
            encoder_config={'target': 'comfy.ldm.hunyuan_video.vae_refiner.Encoder', 'params': ddconfig},
            decoder_config={'target': 'comfy.ldm.hunyuan_video.vae_refiner.Decoder', 'params': ddconfig},
        )
        randomize_parameters(vae)
        return vae.state_dict()

    def init_random_vae(self, state_dict=None):
        """state_dict: from random_vae_state_dict(), to build it once for several models."""
        self._init_random_vae(state_dict if state_dict is not None else self.random_vae_state_dict())

    def init_random_text_encoder(self, llm_config, byt5_config):
        """Qwen2.5-VL (its vision tower stays full size: ComfyUI fixes it) and ByT5. llm_config overrides
        comfy.text_encoders.llama.Qwen25_7BVLI_Config (e.g. hidden_size, intermediate_size, num_hidden_layers >= 3:
        ComfyUI takes the third-to-last hidden state, num_attention_heads, num_key_value_heads); byt5_config overrides
        ByT5's T5 config (e.g. num_layers, num_heads, d_kv, d_ff; d_model stays 1472, the size byt5_in takes)."""
        self._init_random_text_encoder(
            0, comfy.text_encoders.hunyuan_image.te(byt5=True, dtype_llama=torch.bfloat16),
            comfy.text_encoders.hunyuan_video.HunyuanVideo15Tokenizer,
            # ComfyUI's ByT5 model has no model_name, so it reads its overrides from the key with an empty name.
            {'qwen25_7b_model_config': llm_config, '_model_config': byt5_config},
        )


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        if model.params.guidance_embed:
            raise NotImplementedError('Training guidance distilled model is not supported.')
        assert model.vector_in is None
        self.img_in = model.img_in
        self.time_in = model.time_in
        self.txt_in = model.txt_in
        self.cond_type_embedding = model.cond_type_embedding
        self.byt5_in = model.byt5_in
        # Unused (image-to-video only), but held here so that saving the full model includes it.
        self.vision_in = model.vision_in
        self.pe_embedder = model.pe_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        x, timesteps, txt, txt_mask, txt_byt5, txt_byt5_mask = inputs

        # As ComfyUI's HunyuanVideo.forward_orig, for HunyuanVideo 1.5 text-to-video.
        bs = x.shape[0]
        initial_shape = torch.tensor(x.shape, device=x.device)
        img = self.img_in(x)

        txt_mask_additive = (txt_mask - 1).to(img.dtype) * torch.finfo(img.dtype).max
        txt = token_refiner(self.txt_in, txt, timesteps, txt_mask, txt_mask_additive)

        if self.cond_type_embedding is not None:
            cond_emb = self.cond_type_embedding(torch.zeros_like(txt[:, :, 0], dtype=torch.long))
            txt = txt + cond_emb.to(txt.dtype)

        vec = self.time_in(timestep_embedding(timesteps, 256, time_factor=1.0).to(img.dtype))

        txt_byt5 = self.byt5_in(txt_byt5)
        if self.cond_type_embedding is not None:
            cond_emb = self.cond_type_embedding(torch.ones_like(txt_byt5[:, :, 0], dtype=torch.long))
            txt_byt5 = txt_byt5 + cond_emb.to(txt_byt5.dtype)
            txt = torch.cat((txt_byt5, txt), dim=1)  # byt5 first for HunyuanVideo 1.5
            txt_mask = torch.cat((txt_byt5_mask, txt_mask), dim=1)
        else:
            txt = torch.cat((txt, txt_byt5), dim=1)
            txt_mask = torch.cat((txt_mask, txt_byt5_mask), dim=1)

        # Text tokens come first in the joint sequence, as ComfyUI's DoubleStreamBlock concatenates them. Text positions
        # are all zero.
        img_ids = self.img_ids(x)
        txt_ids = torch.zeros((bs, txt.shape[1], 3), device=x.device, dtype=x.dtype)
        pe = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))
        pe.requires_grad_(True)

        # Boolean, so that pipeline parallelism doesn't need a gradient for it. ComfyUI encodes one prompt, unpadded,
        # without a mask; masking the padding gives the same attention for the caption's tokens.
        attn_mask = torch.ones((bs, 1, 1, txt.shape[1] + img.shape[1]), dtype=torch.bool, device=img.device)
        attn_mask[:, 0, 0, :txt.shape[1]] = txt_mask.bool()

        return make_contiguous(img, txt, vec, pe, attn_mask, initial_shape)


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader, is_last=False):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader
        # The last block passes on only what the final layer uses: with pipeline parallelism, every float tensor sent
        # to the next stage must get a gradient back.
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        img, txt, vec, pe, attn_mask, initial_shape = inputs

        self.offloader.wait_for_block(self.block_idx)
        img, txt = self.layer(img=img, txt=txt, vec=vec, pe=pe, attn_mask=attn_mask, modulation_dims_img=None, modulation_dims_txt=None)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(img, vec, initial_shape)
        return make_contiguous(img, txt, vec, pe, attn_mask, initial_shape)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        img, vec, initial_shape = inputs
        initial_shape = initial_shape.tolist()
        img = self.final_layer(img, vec, modulation_dims=None)  # (N, T, patch_size ** 2 * out_channels)

        shape = initial_shape[-len(self.patch_size):]
        for i in range(len(shape)):
            shape[i] = shape[i] // self.patch_size[i]
        img = img.reshape([img.shape[0]] + shape + [self.out_channels] + self.patch_size)
        img = img.permute(0, 4, 1, 5, 2, 6, 3, 7)
        return img.reshape(initial_shape[0], self.out_channels, initial_shape[2], initial_shape[3], initial_shape[4])
