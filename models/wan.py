"""Wan 2.1 and 2.2 on ComfyUI's model code: diffusion model, VAE, UMT5 text encoder and CLIP vision encoder are the
ComfyUI ones, loaded from ComfyUI's single-file weights. The variant (text-to-video, image-to-video, first-last-frame,
Wan 2.2 5B) is detected from the diffusion model file's tensor names and shapes, as ComfyUI does."""

import re
from dataclasses import dataclass
from functools import partial

from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import safetensors
import torch
from torch import nn
import torch.nn.functional as F

from models.base import ComfyPipeline, ModelWrapper, PreprocessMediaFile, make_contiguous, randomize_parameters
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift, get_t_distribution, slice_t_distribution, sample_t
from utils.offloading import ModelOffloader
import comfy.clip_vision
import comfy.latent_formats
import comfy.model_management
import comfy.sd
import comfy.supported_models
import comfy.text_encoders.wan
from comfy.ldm.wan.model import sinusoidal_embedding_1d


# Config keys of the earlier Wan code (its own copy of the original Wan repository's code), which loaded from the
# original checkpoint folder.
REMOVED_CONFIG_KEYS = {
    'ckpt_path': 'diffusion_model, vae and text_encoders (ComfyUI files)',
    'transformer_path': 'diffusion_model (a ComfyUI file)',
    'llm_path': "text_encoders = [{path = '<umt5 file>', type = 'wan'}]",
    'transformer_dtype': 'diffusion_model_dtype',
    'text_encoder_fp8': 'an fp8 UMT5 file in text_encoders',
    'cache_text_embeddings': 'nothing: text embeddings are always cached',
}

# Diffusion model tensors of Wan variants that aren't supported (VACE, camera control, S2V, HuMo, Animate, ...).
UNSUPPORTED_KEYS = [
    'vace_patch_embedding.weight', 'control_adapter.conv.weight', 'casual_audio_encoder.encoder.final_linear.weight',
    'audio_proj.audio_proj_glob_1.layer.bias', 'face_adapter.fuser_blocks.0.k_norm.weight',
    'patch_embedding_mask.weight', 'patch_embedding_pose.weight', 'patch_embedding_global.weight',
    'lq_proj_in.conv1.weight', 'ref_conv.weight',
]

TEXT_LEN = 512   # ComfyUI's UMT5 tokenizer pads every caption to this length (min_length)


@dataclass(frozen=True)
class WanVariant:
    name: str                  # the cache directory name
    framerate: int             # default; the framerate config key overrides it
    image_conditioning: bool   # the first (and for first-last-frame, last) frame is encoded and concatenated
    clip_images: int           # number of frames encoded with CLIP vision: 0, 1 (first) or 2 (first and last)
    wan22_vae: bool            # the Wan 2.2 VAE (48 channels, 16x): the 5B model


T2V = WanVariant('wan', 16, False, 0, False)                    # Wan 2.1 1.3B / 14B, Wan 2.2 A14B T2V
I2V = WanVariant('wan_i2v', 16, True, 1, False)                 # Wan 2.1 I2V 14B (and Fun InP 1.3B)
FLF2V = WanVariant('wan_flf2v', 16, True, 2, False)             # Wan 2.1 FLF2V 14B
WAN22_I2V = WanVariant('wan2.2_i2v', 16, True, 0, False)        # Wan 2.2 A14B I2V: no CLIP vision
WAN22_5B = WanVariant('wan2.2_5b', 24, False, 0, True)          # Wan 2.2 TI2V 5B, text-to-video only


def detect_variant(shapes):
    """shapes: the diffusion model's tensor names (without a model.diffusion_model. prefix) -> shape."""
    for k in UNSUPPORTED_KEYS:
        if k in shapes:
            raise ValueError(f'This Wan variant is not supported (the diffusion model has {k})')
    if 'head.modulation' not in shapes or 'patch_embedding.weight' not in shapes:
        raise ValueError('The diffusion model file is not a Wan 2.1 / 2.2 model')
    in_dim = shapes['patch_embedding.weight'][1]
    out_dim = shapes['head.head.weight'][0] // 4
    if in_dim == out_dim:
        return WAN22_5B if out_dim == 48 else T2V
    if out_dim == 16 and in_dim == 36:
        if 'img_emb.emb_pos' in shapes:
            return FLF2V
        if 'img_emb.proj.0.bias' in shapes:
            return I2V
        return WAN22_I2V
    raise ValueError(f'Unsupported Wan variant: in_dim={in_dim}, out_dim={out_dim}')


def read_weight_shapes(path):
    with safetensors.safe_open(path, framework='pt', device='cpu') as f:
        return {re.sub(r'^model\.diffusion_model\.', '', k): tuple(f.get_slice(k).get_shape()) for k in f.keys()}


def _load_clip_vision(path):
    return comfy.clip_vision.load(path)


class WanPipeline(ComfyPipeline):
    name = 'wan'
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['WanAttentionBlock']
    keep_in_high_precision = ['patch_embedding', 'text_embedding', 'time_embedding', 'time_projection', 'head',
                              'modulation', 'img_emb']
    is_video_vae = True

    def __init__(self, config):
        model_config = config['model']
        for key, replacement in REMOVED_CONFIG_KEYS.items():
            if key in model_config:
                raise ValueError(
                    f'Wan: the {key} config key was removed. Wan now loads the ComfyUI model files; use {replacement}. '
                    'See docs/supported_models.md.'
                )
        super().__init__(config)
        self.variant = detect_variant(read_weight_shapes(self.model_config['diffusion_model']))
        self.name = self.variant.name
        self.framerate = self.model_config.get('framerate', self.variant.framerate)
        if self.variant.wan22_vae:
            self.latent_format = comfy.latent_formats.Wan22()
            self.pixels_round_to_multiple = 32
            self.spatial_compression = 16
            self.channels = 48
        else:
            self.latent_format = comfy.latent_formats.Wan21()
        if self.variant.clip_images:
            if 'clip_vision' not in self.model_config:
                raise ValueError(f'Wan: this model ({self.name}) needs clip_vision (the ComfyUI clip_vision_h file)')
            self.clip_vision = ModelWrapper(partial(_load_clip_vision, self.model_config['clip_vision']))
        else:
            self.clip_vision = None
        self.t_dist = None
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFile(
            self.config,
            support_video=True,
            framerate=self.framerate,
            round_height=self.pixels_round_to_multiple,
            round_width=self.pixels_round_to_multiple,
        )

    # ---------------------------------------------------------------- caching

    def get_dataset_spec(self):
        return self.default_dataset_spec()

    def num_text_encoders(self):
        return 1

    def cache_fingerprint_options(self, component):
        options = super().cache_fingerprint_options(component)
        if component == 'vae' and self.clip_vision is not None:
            options['clip_vision'] = self.model_config['clip_vision']
        return options

    def _spec_unload_vae(self):
        super()._spec_unload_vae()
        if self.clip_vision is not None:
            self.clip_vision.unload()

    def free_vae_and_te(self):
        super().free_vae_and_te()
        self.clip_vision = None

    def get_call_vae_fn(self, vae):
        variant = self.variant

        @torch.no_grad()
        def fn(pixels):
            """pixels: float [B, 3, F, H, W] in [0, 1]."""
            pixels = pixels.to('cuda', self.dtype)
            ret = {'latents': self.vae_encode(pixels)}
            if not variant.image_conditioning:
                return ret
            if pixels.shape[2] == 1:
                raise ValueError(f'Wan image-to-video ({self.name}) trains on videos only, but the dataset has images')
            # As ComfyUI's WanImageToVideo / WanFirstLastFrameToVideo: the conditioning frames, gray (0.5) elsewhere,
            # encoded as a video.
            cond = torch.full_like(pixels, 0.5)
            cond[:, :, 0] = pixels[:, :, 0]
            if variant.clip_images == 2:
                cond[:, :, -1] = pixels[:, :, -1]
            ret['y'] = self.vae_encode(cond)
            if variant.clip_images:
                self.clip_vision.load_model_if_needed()
                frames = [0] if variant.clip_images == 1 else [0, -1]
                # As ComfyUI's CLIPVisionEncode (crop='center'). First-last-frame: the two frames' tokens concatenated.
                ret['clip_fea'] = torch.cat([
                    self.clip_vision.encode_image(pixels[:, :, i].movedim(1, -1).float(), crop=True).penultimate_hidden_states
                    for i in frames
                ], dim=-2).to(self.dtype)
            return ret

        return fn

    def get_call_text_encoder_fn(self, text_encoder):
        @torch.inference_mode()
        def fn(captions, is_video):
            # ComfyUI pads every caption to 512 tokens and zeroes the padding's embeddings (zero_out_masked). Cache only
            # the tokens, padded to the batch's longest caption; prepare_inputs pads to 512 with zeros again.
            tokenizer = getattr(text_encoder.tokenizer, text_encoder.tokenizer.clip)
            key = text_encoder.tokenizer.clip_name
            token_lists = [text_encoder.tokenize(caption, min_length=1)[key][0] for caption in captions]
            lengths = [len(tokens) for tokens in token_lists]
            max_length = max(lengths)
            for tokens in token_lists:
                tokens.extend([(tokenizer.pad_token, 1.0)] * (max_length - len(tokens)))
            text_embeds = text_encoder.encode_from_tokens_scheduled({key: token_lists})[0][0]
            attention_mask = torch.zeros(text_embeds.shape[:2], dtype=torch.int64)
            for i, n in enumerate(lengths):
                attention_mask[i, :n] = 1
            return {'text_embeds_0': text_embeds.to(self.dtype), 'attention_mask_0': attention_mask}

        return fn

    # ---------------------------------------------------------------- training

    def load_diffusion_model(self):
        super().load_diffusion_model()
        self._check_diffusion_model()

    def _check_diffusion_model(self):
        # The variant was detected from the file in __init__; ComfyUI detected the architecture again when loading.
        model = self.diffusion_model
        in_dim = model.patch_embedding.weight.shape[1]
        assert (in_dim != model.out_dim) == self.variant.image_conditioning, (in_dim, model.out_dim, self.variant)
        assert (model.img_emb is not None) == bool(self.variant.clip_images), self.variant

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_blocks = len(diffusion_model.blocks)
        for i, block in enumerate(diffusion_model.blocks):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        mask = inputs['mask']
        text_embeds = pad_text_embeds(inputs['text_embeds_0'], inputs['attention_mask_0'])

        bs, channels, num_frames, h, w = latents.shape

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)  # make mask same number of dims as target

        if self.t_dist is None:
            self.t_dist = get_t_distribution(self.model_config)
        t = self.t_dist
        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)
        t = slice_t_distribution(t, min_t=self.model_config.get('min_t', 0.0), max_t=self.model_config.get('max_t', 1.0))
        t = sample_t(t, bs, quantile=timestep_quantile).to(latents.device)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        x = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        if self.variant.image_conditioning:
            # As ComfyUI's WAN21.concat_cond: a 4-channel mask (1 where the frame is given), then the encoded frames.
            # The mask's channels are the 4 video frames in a latent frame: the first frame fills all of latent frame
            # 0, the last frame (first-last-frame) only the last channel of the last latent frame.
            cond_mask = torch.zeros((bs, 4, num_frames, h, w), device=x.device, dtype=x.dtype)
            cond_mask[:, :, 0] = 1
            if self.variant.clip_images == 2:
                cond_mask[:, 3, -1] = 1
            x = torch.cat([x, cond_mask, inputs['y'].to(x.device, x.dtype)], dim=1)

        if self.variant.clip_images:
            clip_fea = inputs['clip_fea']
        else:
            clip_fea = torch.zeros((bs, 0, 1280), dtype=text_embeds.dtype)

        return (x, t * 1000, text_embeds, clip_fea), (target, mask)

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

    # ---------------------------------------------------------------- random components for tests
    # (see ComfyPipeline._init_random_diffusion_model). The variant still comes from the diffusion_model file, so
    # tests write a small file with the variant's tensor names (tests/models/test_wan.py).

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.wan.model.WanModel arguments, e.g. dim, ffn_dim, num_heads, num_layers,
        text_dim (= the text encoder's hidden size), flf_pos_embed_token_number (first-last-frame: 2 x the CLIP vision
        tokens). The defaults are the 1.3B sizes; in_dim, out_dim and model_type follow the variant."""
        v = self.variant
        out_dim = 48 if v.wan22_vae else 16
        unet_config = {
            'image_model': 'wan2.1', 'model_type': 'i2v' if v.clip_images else 't2v',
            'in_dim': out_dim + 20 if v.image_conditioning else out_dim, 'out_dim': out_dim,
            'dim': 1536, 'ffn_dim': 8960, 'num_heads': 12, 'num_layers': 30, 'patch_size': (1, 2, 2), 'freq_dim': 256,
            'window_size': (-1, -1), 'qk_norm': True, 'cross_attn_norm': True, 'eps': 1e-6,
            **({'flf_pos_embed_token_number': 514} if v.clip_images == 2 else {}),
            **unet_config_overrides,
        }
        if v.wan22_vae:
            model_config = comfy.supported_models.WAN22_T2V(unet_config)
        elif v.clip_images:
            model_config = comfy.supported_models.WAN21_I2V(unet_config)
        else:
            model_config = comfy.supported_models.WAN21_T2V(unet_config)
        self._init_random_diffusion_model(model_config)
        self._check_diffusion_model()

    def init_random_vae(self, dim=96):
        """The Wan 2.1 VAE with width dim. The Wan 2.2 VAE (5B) has ComfyUI's fixed width 160."""
        if self.variant.wan22_vae:
            import comfy.ldm.wan.vae2_2
            vae = comfy.ldm.wan.vae2_2.WanVAE(dim=160, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                                              temperal_downsample=[False, True, True], dropout=0.0)
        else:
            import comfy.ldm.wan.vae
            vae = comfy.ldm.wan.vae.WanVAE(dim=dim, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                                           temperal_downsample=[False, True, True], dropout=0.0)
        randomize_parameters(vae)
        self._init_random_vae(vae.state_dict())

    def init_random_text_encoder(self, spiece_model, **config):
        """UMT5-XXL; config overrides its config (comfy/text_encoders/umt5_config_xxl.json), e.g. d_model (= the
        diffusion model's text_dim), d_ff, d_kv, num_heads, num_layers, vocab_size (>= the tokenizer's).
        spiece_model: path of a SentencePiece model whose pad / end tokens are 0 / 1, as UMT5's."""
        with open(spiece_model, 'rb') as f:
            tokenizer_data = {'spiece_model': f.read()}
        self._init_random_text_encoder(
            0, comfy.text_encoders.wan.te(dtype_t5=torch.bfloat16), comfy.text_encoders.wan.WanT5Tokenizer,
            {'umt5xxl_model_config': config}, tokenizer_data=tokenizer_data,
        )

    def init_random_clip_vision(self, **config):
        """CLIP ViT-H/14 (comfy/clip_vision_config_h.json); config overrides it, e.g. num_hidden_layers,
        intermediate_size, image_size. hidden_size must stay 1280 (the diffusion model's img_emb input)."""
        import json
        import os
        with open(os.path.join(os.path.dirname(comfy.clip_vision.__file__), 'clip_vision_config_h.json')) as f:
            json_config = {**json.load(f), **config}
        clip_vision = comfy.clip_vision.ClipVisionModel(json_config)
        randomize_parameters(clip_vision.model)
        self.clip_vision.set_model(clip_vision)


def pad_text_embeds(text_embeds, attention_mask):
    """Cached UMT5 embeddings (a stacked tensor or a list of [L, D], with their masks) -> [B, 512, D]: each caption's
    tokens, then zeros, as ComfyUI pads them. A caption over 512 tokens isn't cut (nor is it in ComfyUI): the batch
    is padded to the longest."""
    items = [e[:int(m.sum())] for e, m in zip(text_embeds, attention_mask)]
    length = max(TEXT_LEN, max(len(e) for e in items))
    return torch.stack([torch.cat([e, e.new_zeros(length - len(e), e.shape[1])]) for e in items])


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.patch_embedding = model.patch_embedding
        self.time_embedding = model.time_embedding
        self.time_projection = model.time_projection
        self.text_embedding = model.text_embedding
        self.img_emb = model.img_emb
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        x, t, context, clip_fea = inputs
        bs, c, f, h, w = x.shape

        # As ComfyUI's WanModel._forward / forward_orig. ComfyUI gets the noisy latents in the model's dtype and runs
        # the patch embedding in float32.
        freqs = self.rope_encode(f, h, w, device=x.device, dtype=torch.float32)
        x = x.to(AUTOCAST_DTYPE)
        with torch.autocast('cuda', enabled=False):
            x = self.patch_embedding(x.float()).to(AUTOCAST_DTYPE)
        grid_sizes = torch.tensor(x.shape[2:], device=x.device)
        x = x.flatten(2).transpose(1, 2)

        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).to(dtype=x.dtype))
        e = e.reshape(t.shape[0], -1, e.shape[-1])
        e0 = self.time_projection(e).unflatten(2, (6, self.dim))

        context = self.text_embedding(context)
        context_img_len = 0
        if clip_fea.shape[1] > 0:
            context_clip = self.img_emb(clip_fea)
            context = torch.concat([context_clip, context], dim=1)
            context_img_len = clip_fea.shape[-2]

        freqs.requires_grad_(True)
        context_img_len = torch.tensor(context_img_len, device=x.device)
        return make_contiguous(x, e, e0, freqs, context, grid_sizes, context_img_len)


class TransformerLayer(nn.Module):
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
        x, e, e0, freqs, context, grid_sizes, context_img_len = inputs

        self.offloader.wait_for_block(self.block_idx)
        x = self.block(x, e=e0, freqs=freqs, context=context, context_img_len=int(context_img_len.item()) or None)
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(x, e, grid_sizes)
        return make_contiguous(x, e, e0, freqs, context, grid_sizes, context_img_len)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.head = model.head
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, e, grid_sizes = inputs
        x = self.head(x, e)
        return self.unpatchify(x, grid_sizes.tolist())
