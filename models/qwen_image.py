from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F

from dataset_v2.spec import RefSizing
from models.base import ComfyPipeline, PreprocessMediaFile, make_contiguous, randomize_parameters
from models.hunyuan_video import repad_text
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.ldm.qwen_image.model
import comfy.supported_models
import comfy.text_encoders.qwen_image


REMOVED_CONFIG_KEYS = {
    'diffusers_path': "diffusion_model, vae and text_encoders (ComfyUI files)",
    'transformer_path': 'diffusion_model (a ComfyUI file)',
    'vae_path': 'vae (the ComfyUI file)',
    'text_encoder_path': "text_encoders = [{path = '<qwen_2.5_vl_7b file>', type = 'qwen_image'}]",
    'transformer_dtype': 'diffusion_model_dtype',
}

# How reference images (edit training) are encoded, as ComfyUI's nodes (comfy_extras/nodes_qwen.py) do:
# 'edit': TextEncodeQwenImageEdit (Qwen-Image-Edit), one reference at about 1024x1024 pixels, its own aspect ratio, for
#   both the vision-language model and the reference latent (whose VAE crops it to multiples of 8);
# 'edit_plus': TextEncodeQwenImageEditPlus (Qwen-Image-Edit-2509 and 2511), references at about 384x384 for the
#   vision-language model and 1024x1024 (multiples of 8) for the latents, "Picture N:" before the caption.
EDIT_MODES = {
    'edit': {'latent': RefSizing('own_ar', 1024 * 1024, round=1), 'vlm': RefSizing('own_ar', 1024 * 1024, round=1)},
    'edit_plus': {'latent': RefSizing('own_ar', 1024 * 1024, round=8), 'vlm': RefSizing('own_ar', 384 * 384, round=1)},
}
EDIT_PLUS_TEMPLATE = (
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, "
    "background), then explain how the user's text instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency with the original input where "
    "appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)

# ComfyUI's Qwen-Image attention masks only text (encoder_hidden_states_mask). Training masks more: text padding and
# reference padding (items of a micro-batch with fewer or smaller references), so a key mask over the whole sequence
# goes in transformer_options under this key.
KEY_MASK = 'diffusion_pipe_key_mask'
_comfy_attention_masked = comfy.ldm.qwen_image.model.optimized_attention_masked


def _attention_masked(q, k, v, heads, mask=None, *args, transformer_options={}, **kwargs):
    key_mask = transformer_options.get(KEY_MASK)
    if key_mask is not None:
        assert mask is None
        mask = key_mask
    return _comfy_attention_masked(q, k, v, heads, mask, *args, transformer_options=transformer_options, **kwargs)


comfy.ldm.qwen_image.model.optimized_attention_masked = _attention_masked


def u8_to_comfy_image(ref):
    """uint8 [3, 1, h, w] (dataset_v2 references) -> ComfyUI IMAGE: float [1, h, w, 3] in [0, 1]."""
    return ref.squeeze(1).permute(1, 2, 0).unsqueeze(0).float() / 255


class QwenImagePipeline(ComfyPipeline):
    name = 'qwen_image'
    spatial_compression = 8
    channels = 16
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['QwenImageTransformerBlock']
    keep_in_high_precision = ['time_text_embed', 'img_in', 'txt_norm', 'txt_in', 'norm_out', 'proj_out']

    def __init__(self, config):
        for key, replacement in REMOVED_CONFIG_KEYS.items():
            if key in config['model']:
                raise ValueError(
                    f'Qwen-Image: the {key} config key was removed. Qwen-Image now loads the ComfyUI model files; '
                    f'use {replacement}. See docs/supported_models.md.'
                )
        super().__init__(config)
        self.edit_mode = self.model_config.get('edit_mode')
        if self.edit_mode is not None and self.edit_mode not in EDIT_MODES:
            raise ValueError(f'Qwen-Image: edit_mode must be one of {list(EDIT_MODES)}, got {self.edit_mode!r}')
        self.latent_format = comfy.latent_formats.Wan21()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def get_target_modules(self, target_model):
        # The last block's text output is unused (no block after it), so the linear layers that only compute it would
        # never train.
        last = f'transformer_blocks.{len(target_model.transformer_blocks) - 1}.'
        return [name for name in super().get_target_modules(target_model)
                if not (name.startswith(last) and ('.attn.to_add_out' in name or '.txt_mlp.' in name))]

    def get_preprocess_media_file_fn(self):
        # Legacy dataset code. A video VAE: latents are 5D, with 1 frame.
        return PreprocessMediaFile(self.config, support_video=True, framerate=1)

    # ---------------------------------------------------------------- caching

    def get_dataset_spec(self):
        spec = self.default_dataset_spec()
        if self.edit_mode is not None:
            # References are sized as ComfyUI's edit node of edit_mode sizes them, independent of the target.
            spec.ref_sizing = EDIT_MODES[self.edit_mode]['latent']
            spec.text_encoders[0].uses_refs = True
            spec.text_encoders[0].ref_sizing = EDIT_MODES[self.edit_mode]['vlm']
        return spec

    def cache_fingerprint_options(self, component):
        return {**super().cache_fingerprint_options(component), 'edit_mode': self.edit_mode}

    def num_text_encoders(self):
        return 1

    def _check_refs(self, refs):
        if not any(refs):
            return
        if self.edit_mode is None:
            raise ValueError(
                "Qwen-Image: the dataset has reference images (control_path or refs), so set edit_mode in the [model] "
                "config: 'edit' for Qwen-Image-Edit, 'edit_plus' for Qwen-Image-Edit-2509 and 2511."
            )
        if self.edit_mode == 'edit' and max(len(item_refs) for item_refs in refs) > 1:
            raise ValueError("Qwen-Image: edit_mode 'edit' (Qwen-Image-Edit) takes one reference image per item; "
                             "'edit_plus' (2509, 2511) takes several.")

    def _spec_encode_latents(self, batch):
        # References are encoded like the target, into a list per item ([] without references). Caching batches items
        # whose references have the same count and sizes.
        self._check_refs(batch.refs)
        out = super()._spec_encode_latents(batch)
        ref_latents = [[] for _ in batch.refs]
        for j in range(len(batch.refs[0])):
            refs = torch.stack([item_refs[j] for item_refs in batch.refs]).float() / 255
            for item_ref_latents, ref_latent in zip(ref_latents, self.get_call_vae_fn(self.get_vae())(refs)['latents']):
                item_ref_latents.append(ref_latent)
        out['ref_latents'] = ref_latents
        return out

    def _spec_encode_text(self, i, batch):
        text_encoder = self.get_text_encoders()[0]
        if batch.refs is None or not any(batch.refs):
            return self.get_call_text_encoder_fn(text_encoder)(batch.captions, batch.is_video)
        # ComfyUI's Qwen2.5-VL places an image's tokens for one prompt at a time: encode the captions one by one.
        self._check_refs(batch.refs)
        embeds = [self._encode_with_images(text_encoder, caption, refs) for caption, refs in zip(batch.captions, batch.refs)]
        max_length = max(len(e) for e in embeds)
        attention_mask = torch.zeros((len(embeds), max_length), dtype=torch.int64)
        for k, e in enumerate(embeds):
            attention_mask[k, :len(e)] = 1
        text_embeds = torch.stack([F.pad(e, (0, 0, 0, max_length - len(e))) for e in embeds])
        return {'text_embeds_0': text_embeds.to(self.dtype), 'attention_mask_0': attention_mask}

    @torch.inference_mode()
    def _encode_with_images(self, text_encoder, caption, refs):
        """One caption's embeddings [L, D], as the edit_mode node encodes it with its reference images (as the plain
        text encode node without)."""
        images = [u8_to_comfy_image(ref) for ref in refs]
        if not images:
            tokens = text_encoder.tokenize(caption)
        elif self.edit_mode == 'edit':
            tokens = text_encoder.tokenize(caption, images=images)
        else:
            pictures = ''.join(f'Picture {k + 1}: <|vision_start|><|image_pad|><|vision_end|>' for k in range(len(images)))
            tokens = text_encoder.tokenize(pictures + caption, images=images, llama_template=EDIT_PLUS_TEMPLATE)
        return text_encoder.encode_from_tokens_scheduled(tokens)[0][0][0]

    # ---------------------------------------------------------------- training

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_blocks = len(diffusion_model.transformer_blocks)
        for i, block in enumerate(diffusion_model.transformer_blocks):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def _pack_refs(self, ref_latents, bs):
        """Reference latents (a list per item) as ComfyUI's QwenImage model sequences them after the image: patchified,
        reference j at position index j + 1 (its "index" methods), each on its own grid centered at 0. Items with fewer
        or smaller references are padded at the end. Returns tokens [B, R, C*4], position ids [B, R, 3], and which tokens
        are references [B, R]."""
        method = self.diffusion_model.default_ref_method
        if method not in ('index', 'index_timestep_zero'):
            raise NotImplementedError(f'Qwen-Image: reference method {method!r}')
        tokens, ids = [], []
        for item_refs in (ref_latents if ref_latents is not None else [[]] * bs):
            item_tokens, item_ids = [], []
            for j, ref in enumerate(item_refs):
                t, i, _ = self.diffusion_model.process_img(ref.unsqueeze(0).float(), index=j + 1)
                item_tokens.append(t[0])
                item_ids.append(i[0])
            tokens.append(torch.cat(item_tokens) if item_tokens else torch.zeros((0, self.channels * 4)))
            ids.append(torch.cat(item_ids) if item_ids else torch.zeros((0, 3)))
        length = max(len(t) for t in tokens)
        valid = torch.zeros((bs, length), dtype=torch.bool)
        for k, t in enumerate(tokens):
            valid[k, :len(t)] = True
        tokens = torch.stack([F.pad(t, (0, 0, 0, length - len(t))) for t in tokens])
        ids = torch.stack([F.pad(i, (0, 0, 0, length - len(i))) for i in ids])
        return tokens, ids, valid

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        mask = inputs['mask']
        txt, txt_mask = repad_text(inputs['text_embeds_0'], inputs['attention_mask_0'])

        bs, c, num_frames, h, w = latents.shape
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

        # Reference images (edit training). Items can have different numbers and sizes of references (dataset
        # directories with and without control_path share buckets; references keep their own aspect ratio); padding
        # is masked as attention keys. key_mask covers text, image and reference tokens; empty when nothing is masked,
        # so attention runs without a mask.
        n_img = ((h + 1) // 2) * ((w + 1) // 2)
        ref_tokens, ref_ids, ref_valid = self._pack_refs(inputs.get('ref_latents'), bs)
        if not txt_mask.all() or not ref_valid.all():
            key_mask = torch.cat([txt_mask.bool(), torch.ones((bs, n_img), dtype=torch.bool), ref_valid], dim=1)
        else:
            key_mask = torch.ones((bs, 0), dtype=torch.bool)

        return (noisy_latents, t, txt, ref_tokens, ref_ids, key_mask), (target, mask)

    def save_model(self, save_dir, sd):
        # Qwen-Image-Edit-2511's file has an empty buffer by which ComfyUI detects its reference method; only
        # parameters are saved, so add it back.
        if self.diffusion_model.default_ref_method == 'index_timestep_zero':
            sd = {**sd, '__index_timestep_zero__': torch.tensor([])}
        super().save_model(save_dir, sd)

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

    # ---------------------------------------------------------------- random components for tests
    # (see ComfyPipeline._init_random_diffusion_model)

    def init_random_diffusion_model(self, **unet_config_overrides):
        """unet_config_overrides are comfy.ldm.qwen_image.model.QwenImageTransformer2DModel arguments, e.g.
        num_layers, num_attention_heads, attention_head_dim (= sum(axes_dims_rope)), joint_attention_dim (= the text
        encoder's hidden size), default_ref_method ('index_timestep_zero' for 2511). The defaults are the real
        sizes."""
        unet_config = {'image_model': 'qwen_image', 'in_channels': 64, 'out_channels': 16, 'num_layers': 60,
                       'attention_head_dim': 128, 'num_attention_heads': 24, 'joint_attention_dim': 3584,
                       'axes_dims_rope': (16, 56, 56), **unet_config_overrides}
        self._init_random_diffusion_model(comfy.supported_models.QwenImage(unet_config))

    def init_random_vae(self, dim=96):
        """The Qwen-Image VAE (the Wan 2.1 VAE's layout) with width dim."""
        import comfy.ldm.wan.vae
        vae = comfy.ldm.wan.vae.WanVAE(dim=dim, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                                       temperal_downsample=[False, True, True], dropout=0.0)
        randomize_parameters(vae)
        self._init_random_vae(vae.state_dict())

    def init_random_text_encoder(self, **config_overrides):
        """Qwen2.5-VL-7B (its vision tower stays full size: ComfyUI fixes it); config_overrides change
        comfy.text_encoders.llama.Qwen25_7BVLI_Config, e.g. hidden_size, intermediate_size, num_hidden_layers,
        num_attention_heads, num_key_value_heads."""
        self._init_random_text_encoder(
            0, comfy.text_encoders.qwen_image.te(dtype_llama=torch.bfloat16),
            comfy.text_encoders.qwen_image.QwenImageTokenizer, {'qwen25_7b_model_config': config_overrides},
        )


def attn_mask(key_mask):
    # key_mask: [B, text + image + reference tokens], False for padding; empty if nothing is masked.
    return None if key_mask.shape[1] == 0 else key_mask[:, None, None, :]


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.img_in = model.img_in
        self.txt_norm = model.txt_norm
        self.txt_in = model.txt_in
        self.time_text_embed = model.time_text_embed
        self.pe_embedder = model.pe_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)

        # As ComfyUI's QwenImageTransformer2DModel._forward. ComfyUI runs the model on inputs cast to its dtype.
        x, timesteps, context, ref_tokens, ref_ids, key_mask = inputs
        x = x.to(self.dtype)
        context = context.to(self.dtype)

        hidden_states, img_ids, orig_shape = self.process_img(x)
        n_img = hidden_states.shape[1]
        hidden_states = torch.cat([hidden_states, ref_tokens.to(hidden_states.dtype)], dim=1)
        img_ids = torch.cat([img_ids, ref_ids], dim=1)

        timestep_zero = self.default_ref_method == 'index_timestep_zero' and ref_tokens.shape[1] > 0
        if timestep_zero:
            # Qwen-Image-Edit-2511: reference tokens are modulated as at timestep 0.
            timesteps = torch.cat([timesteps, timesteps * 0], dim=0)

        txt_start = round(max(((x.shape[-1] + (self.patch_size // 2)) // self.patch_size) // 2,
                              ((x.shape[-2] + (self.patch_size // 2)) // self.patch_size) // 2))
        txt_ids = torch.arange(txt_start, txt_start + context.shape[1], device=x.device).reshape(1, -1, 1).repeat(x.shape[0], 1, 3)

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(self.txt_norm(context))
        temb = self.time_text_embed(timesteps, hidden_states)

        ids = torch.cat((txt_ids, img_ids), dim=1)
        pe = self.pe_embedder(ids).to(x.dtype).contiguous()
        pe.requires_grad_(True)  # sent between pipeline stages; gets a gradient through RoPE

        timestep_zero_index = torch.tensor(n_img if timestep_zero else -1, device=x.device)
        n_img = torch.tensor(n_img, device=x.device)
        shape = torch.tensor(orig_shape[2:] + x.shape[-2:], device=x.device)   # padded (t, h, w), then h, w
        return make_contiguous(hidden_states, encoder_hidden_states, temb, pe, key_mask, n_img, timestep_zero_index, shape)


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
        hidden_states, encoder_hidden_states, temb, pe, key_mask, n_img, timestep_zero_index, shape = inputs
        tz = timestep_zero_index.item()

        self.offloader.wait_for_block(self.block_idx)
        encoder_hidden_states, hidden_states = self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=None,
            temb=temb,
            image_rotary_emb=pe,
            timestep_zero_index=tz if tz >= 0 else None,
            transformer_options={KEY_MASK: attn_mask(key_mask)},
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(hidden_states, temb, n_img, timestep_zero_index, shape)
        return make_contiguous(hidden_states, encoder_hidden_states, temb, pe, key_mask, n_img, timestep_zero_index, shape)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm_out = model.norm_out
        self.proj_out = model.proj_out
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, temb, n_img, timestep_zero_index, shape = inputs
        if timestep_zero_index.item() >= 0:
            temb = temb.chunk(2, dim=0)[0]
        # Only the image's tokens (ComfyUI projects all, then keeps these; per token, so the same).
        hidden_states = hidden_states[:, :n_img.item()]
        hidden_states = self.proj_out(self.norm_out(hidden_states, temb))

        t, h_pad, w_pad, h, w = shape.tolist()
        b = hidden_states.shape[0]
        hidden_states = hidden_states.view(b, t, h_pad // 2, w_pad // 2, self.out_channels, 2, 2)
        hidden_states = hidden_states.permute(0, 4, 1, 2, 5, 3, 6)
        return hidden_states.reshape(b, self.out_channels, t, h_pad, w_pad)[:, :, :, :h, :w]
