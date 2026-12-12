import os
from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import safetensors
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange

from models.base import ComfyPipeline, make_contiguous, maybe_pad, random_flux2_vae_state_dict
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift, one_at_a_time
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.supported_models
import comfy.text_encoders.flux
from comfy.ldm.flux.layers import timestep_embedding, ModulationOut

# ComfyUI's Flux2 (model_base.Flux2.extra_conds) pads shorter text to 512 tokens, with zeros in front.
TEXT_LEN = 512

# Variants by the diffusion model's hidden size: (name, text encoder). The name is also the cache directory, and each
# variant has its own text encoder.
VARIANTS = {
    6144: ('flux2', 'mistral3_24b'),
    3072: ('flux2_klein_4b', 'qwen3_4b'),
    4096: ('flux2_klein_9b', 'qwen3_8b'),
}


def read_model_dim(path):
    """The diffusion model's hidden size, from the weight file's header."""
    with safetensors.safe_open(path, framework='pt', device='cpu') as f:
        for key in f.keys():
            if key.endswith('img_in.weight'):
                return f.get_slice(key).get_shape()[0]
    raise RuntimeError('Could not autodetect Flux2 model version from weights file.')


class Flux2Pipeline(ComfyPipeline):
    name = 'flux2'
    checkpointable_layers = ['DoubleTransformerLayer', 'SingleTransformerLayer']
    adapter_target_modules = ['DoubleStreamBlock', 'SingleStreamBlock']
    keep_in_high_precision = ['img_in', 'time_in', 'guidance_in', 'txt_in', 'final_layer', 'double_stream_modulation_img', 'double_stream_modulation_txt', 'single_stream_modulation']
    spatial_compression = 16
    channels = 128

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        model_dim = read_model_dim(self.model_config['diffusion_model'])
        if model_dim not in VARIANTS:
            raise RuntimeError(f'Unknown Flux2 model version with model_dim={model_dim}')
        self.name, self.text_encoder_name = VARIANTS[model_dim]
        self.is_32b = self.text_encoder_name == 'mistral3_24b'

        self.latent_format = comfy.latent_formats.Flux2()

        self.offloader_double = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.offloader_single = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop('offloader_double', None)
        state.pop('offloader_single', None)
        return state

    def load_diffusion_model(self):
        if self.is_32b:
            # Model is so big, it's easy to OOM while loading with multiple GPUs.
            with one_at_a_time():
                rank = int(os.environ['LOCAL_RANK'])
                print(f'Loading Flux2 on rank {rank}')
                super().load_diffusion_model()
        else:
            super().load_diffusion_model()

    # ---------------------------------------------------------------- caching

    def get_dataset_spec(self):
        # References (control_path) are resized to the target size, as the legacy code did.
        return self.default_dataset_spec()

    def num_text_encoders(self):
        return 1

    def _spec_encode_latents(self, batch):
        # References are encoded like the target, into a list per item ([] without references). Caching batches items
        # whose references have the same count and sizes.
        out = super()._spec_encode_latents(batch)
        ref_latents = [[] for _ in batch.refs]
        for j in range(len(batch.refs[0])):
            refs = torch.stack([item_refs[j] for item_refs in batch.refs]).float().squeeze(2) / 255
            for item_ref_latents, ref_latent in zip(ref_latents, self.get_call_vae_fn(self.get_vae())(refs)['latents']):
                item_ref_latents.append(ref_latent)
        out['ref_latents'] = ref_latents
        return out

    def get_call_vae_fn(self, vae):
        """Encodes images; with a second argument (legacy dataset code), also a control image per item."""
        parent_vae_fn = super().get_call_vae_fn(vae)

        def fn(*args):
            if len(args) == 1:
                return parent_vae_fn(args[0])
            elif len(args) == 2:
                tensor, control_tensor = args
                result = parent_vae_fn(tensor)
                result['control_latents'] = parent_vae_fn(control_tensor)['latents']
                return result
            else:
                raise RuntimeError(f'Unexpected number of args: {len(args)}')
        return fn

    def get_call_text_encoder_fn(self, text_encoder):
        @torch.inference_mode()
        def fn(captions: list[str], is_video: list[bool]):
            # Each caption's tokens as ComfyUI makes them for one prompt (Klein: padded to 512 with pad tokens, which the
            # DiT sees), padded at the end to the batch's longest and masked in the LLM: as the LLM is causal, every
            # caption gets what it gets alone. attention_mask_0 marks those tokens, which is what ComfyUI gives the DiT.
            key = text_encoder.tokenizer.clip
            tokenizer = getattr(text_encoder.tokenizer, key)
            if self.is_32b:
                # ComfyUI pads Mistral prompts in front (it never pads one prompt), and its LLM masks token 0 as padding
                # but the tokenizer pads with 11.
                tokenizer.pad_left = False
                clip = getattr(text_encoder.cond_stage_model, text_encoder.cond_stage_model.clip)
                clip.special_tokens['pad'] = tokenizer.pad_token
            tokens = [text_encoder.tokenize(caption)[key][0] for caption in captions]
            lengths = [len(t) for t in tokens]
            for t in tokens:
                maybe_pad(t, max(lengths), tokenizer)
            cond = text_encoder.encode_from_tokens_scheduled({key: tokens})[0][0]
            attention_mask = torch.zeros(cond.shape[:2], dtype=torch.int64)
            for i, n in enumerate(lengths):
                attention_mask[i, :n] = 1
            return {'text_embeds_0': cond.to(self.dtype), 'attention_mask_0': attention_mask}

        return fn

    # ---------------------------------------------------------------- training

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        num_double = len(diffusion_model.double_blocks)
        for i, block in enumerate(diffusion_model.double_blocks):
            layers.append(DoubleTransformerLayer(block, i, self.offloader_double, is_last=(i == num_double - 1)))
        layers.append(ConcatenateTxtImg(diffusion_model))
        num_single = len(diffusion_model.single_blocks)
        for i, block in enumerate(diffusion_model.single_blocks):
            layers.append(SingleTransformerLayer(block, i, self.offloader_single, is_last=(i == num_single - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def _text(self, inputs):
        """The text embeddings ComfyUI gives the DiT, padded at the end to the longest of the batch: [B, T, D], and
        which tokens are not that padding: [B, T] bool."""
        items = [e[:int(m.sum())] for e, m in zip(inputs['text_embeds_0'], inputs['attention_mask_0'])]
        items = [F.pad(e, (0, 0, max(0, TEXT_LEN - len(e)), 0)) for e in items]
        max_length = max(len(e) for e in items)
        txt = torch.stack([F.pad(e, (0, 0, 0, max_length - len(e))) for e in items])
        txt_valid = torch.zeros(txt.shape[:2], dtype=torch.bool)
        for i, e in enumerate(items):
            txt_valid[i, :len(e)] = True
        return txt, txt_valid

    def get_conds(self, inputs):
        # For sampling (one prompt: no padding, no references).
        txt, _ = self._text(inputs)
        guidance = torch.ones((txt.shape[0],), device=txt.device, dtype=torch.float32)
        return txt, guidance, torch.ones((txt.shape[0], 0), dtype=torch.bool, device=txt.device)

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        mask = inputs['mask']

        txt, txt_valid = self._text(inputs)
        bs, c, h, w = latents.shape
        device = latents.device
        guidance = torch.ones((bs,), device=device, dtype=torch.float32)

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

        # Reference images (edit training), placed as ComfyUI's Flux2 default ("index") method does: reference j at
        # position index ref_index_scale * (j + 1), each on its own grid. Items of a micro-batch can have different
        # numbers of references (dataset directories with and without control_path share buckets): missing ones are
        # zeros, masked out as attention keys. key_mask covers text, image and reference tokens; empty when nothing is
        # masked, so attention runs without a mask.
        ref_latents = inputs.get('ref_latents')
        if 'control_latents' in inputs:
            # The legacy dataset code: one reference per item, stacked.
            ref_latents = [[control_latents] for control_latents in inputs['control_latents']]
        num_refs = [len(item_refs) for item_refs in ref_latents] if ref_latents is not None else [0] * bs
        refs, ref_valid = [], []
        for j in range(max(num_refs)):
            template = next(item_refs[j] for item_refs in ref_latents if len(item_refs) > j)
            ref = torch.stack([item_refs[j] if len(item_refs) > j else torch.zeros_like(template)
                               for item_refs in ref_latents]).to(device).float()
            refs.append(ref)   # cached through vae_encode, which applies the latent format already
            ref_valid.append(torch.tensor([n > j for n in num_refs])[:, None].expand(-1, ref.shape[-2] * ref.shape[-1]))
        if len(set(num_refs)) > 1 or not txt_valid.all():
            key_mask = torch.cat([txt_valid, torch.ones((bs, h * w), dtype=torch.bool), *ref_valid], dim=1)
        else:
            key_mask = torch.ones((bs, 0), dtype=torch.bool)

        return (noisy_latents, t, txt, guidance, key_mask, *refs), (target, mask)

    def enable_block_swap(self, blocks_to_swap):
        transformer = self.diffusion_model
        double_blocks = transformer.double_blocks
        single_blocks = transformer.single_blocks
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
        transformer.double_blocks = None
        transformer.single_blocks = None
        transformer.to('cuda')
        transformer.double_blocks = double_blocks
        transformer.single_blocks = single_blocks
        self.prepare_block_swap_training()
        print(
            f'Block swap enabled. Swapping {blocks_to_swap} blocks, double blocks: {double_blocks_to_swap}, single blocks: {single_blocks_to_swap}.'
        )

    def prepare_block_swap_training(self):
        self.offloader_double.enable_block_swap()
        self.offloader_double.set_forward_only(False)
        self.offloader_double.prepare_block_devices_before_forward()
        self.offloader_single.enable_block_swap()
        self.offloader_single.set_forward_only(False)
        self.offloader_single.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader_double.disable_block_swap()
            self.offloader_single.disable_block_swap()
        self.offloader_double.set_forward_only(True)
        self.offloader_double.prepare_block_devices_before_forward()
        self.offloader_single.set_forward_only(True)
        self.offloader_single.prepare_block_devices_before_forward()

    # ---------------------------------------------------------------- random components for tests
    # (see ComfyPipeline._init_random_diffusion_model)

    def init_random_diffusion_model(self, **unet_config):
        """unet_config: the sizes, comfy.ldm.flux.model.FluxParams fields: hidden_size, num_heads (head size
        hidden_size / num_heads = sum(axes_dim)), axes_dim (4 axes), depth, depth_single_blocks, context_in_dim (3x the
        text encoder's hidden size: Flux2 stacks three of its layers). The rest is the Flux2 architecture, as ComfyUI's
        model detection sets it; the guidance embedding only for the 32B model."""
        unet_config = {
            'image_model': 'flux2', 'in_channels': 128, 'out_channels': 128, 'vec_in_dim': None, 'mlp_ratio': 3.0,
            'theta': 2000, 'patch_size': 1, 'qkv_bias': False, 'guidance_embed': self.is_32b, 'txt_ids_dims': [3],
            'global_modulation': True, 'mlp_silu_act': True, 'ops_bias': False, 'default_ref_method': 'index',
            'ref_index_scale': 10.0, 'yak_mlp': False, 'txt_norm': False,
            **unet_config,
        }
        self._init_random_diffusion_model(comfy.supported_models.Flux2(unet_config))

    def init_random_vae(self, decoder_ch=128):
        """A Flux2 VAE (see random_flux2_vae_state_dict)."""
        self._init_random_vae(random_flux2_vae_state_dict(decoder_ch))

    def init_random_text_encoder(self, tekken_model=None, **config_overrides):
        """The variant's text encoder: Mistral-3-Small-24B (32B; tekken_model: the tokenizer vocabulary, which the real
        weight file contains) or Qwen3 (Klein). config_overrides change its config (comfy.text_encoders.llama), e.g.
        hidden_size, num_hidden_layers: more than the last of the layers Flux2 stacks (Mistral 30, Qwen3 27)."""
        name = self.text_encoder_name
        if self.is_32b:
            clip_class, tokenizer_class = comfy.text_encoders.flux.flux2_te(dtype_llama=torch.bfloat16), comfy.text_encoders.flux.Flux2Tokenizer
            tokenizer_data = {'tekken_model': tekken_model}
        else:
            clip_class = comfy.text_encoders.flux.klein_te(dtype_llama=torch.bfloat16, model_type=name)
            tokenizer_class = comfy.text_encoders.flux.KleinTokenizer8B if name == 'qwen3_8b' else comfy.text_encoders.flux.KleinTokenizer
            tokenizer_data = {}
        self._init_random_text_encoder(0, clip_class, tokenizer_class, {f'{name}_model_config': config_overrides},
                                       tokenizer_data=tokenizer_data)


def attn_mask(key_mask):
    # key_mask: [B, text + image + reference tokens], False for padding; empty if nothing is masked.
    return None if key_mask.shape[1] == 0 else key_mask[:, None, None, :]


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.img_in = model.img_in
        self.time_in = model.time_in
        self.guidance_in = model.guidance_in
        self.vector_in = model.vector_in
        self.txt_norm = model.txt_norm
        self.txt_in = model.txt_in
        # Flux2 modulates all blocks of a kind from one module (ComfyUI's model detection sets it for every Flux2 file).
        assert model.params.global_modulation
        self.double_stream_modulation_img = model.double_stream_modulation_img
        self.double_stream_modulation_txt = model.double_stream_modulation_txt
        self.pe_embedder = model.pe_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)

        # As ComfyUI's Flux._forward / forward_orig.
        x, timesteps, txt, guidance, key_mask, *refs = inputs
        y = None

        bs, c, h_orig, w_orig = x.shape
        device = x.device

        img, img_ids = self.process_img(x)
        img_len = torch.tensor(img.shape[1], dtype=torch.int64, device=device)
        # References: the "index" method.
        for j, ref in enumerate(refs):
            ref_img, ref_ids = self.process_img(ref, index=self.params.ref_index_scale * (j + 1))
            img = torch.cat([img, ref_img], dim=1)
            img_ids = torch.cat([img_ids, ref_ids], dim=1)

        txt_ids = torch.zeros((bs, txt.shape[1], len(self.params.axes_dim)), device=device, dtype=torch.float32)
        if len(self.params.txt_ids_dims) > 0:
            for i in self.params.txt_ids_dims:
                txt_ids[:, :, i] = torch.linspace(0, txt.shape[1] - 1, steps=txt.shape[1], device=device, dtype=torch.float32)

        img = self.img_in(img)
        vec = self.time_in(timestep_embedding(timesteps, 256).to(img.dtype))
        if self.params.guidance_embed:
            if guidance is not None:
                vec = vec + self.guidance_in(timestep_embedding(guidance, 256).to(img.dtype))

        if self.vector_in is not None:
            if y is None:
                y = torch.zeros((img.shape[0], self.params.vec_in_dim), device=device, dtype=img.dtype)
            vec = vec + self.vector_in(y[:, :self.params.vec_in_dim])

        if self.txt_norm is not None:
            txt = self.txt_norm(txt)
        txt = self.txt_in(txt)

        vec_orig = vec
        vec = []
        for mod_out in (*self.double_stream_modulation_img(vec_orig), *self.double_stream_modulation_txt(vec_orig)):
            vec.extend((mod_out.shift, mod_out.scale, mod_out.gate))

        ids = torch.cat((txt_ids, img_ids), dim=1)
        pe = self.pe_embedder(ids)
        pe.requires_grad_(True)  # work around pipeline parallelism issue
        txt_len = torch.tensor(txt.shape[1], dtype=torch.int64, device=device)
        hw = torch.tensor([h_orig, w_orig], dtype=torch.int64, device=device)

        return make_contiguous(img, txt, pe, txt_len, img_len, hw, key_mask, vec_orig, *vec)


class DoubleTransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader, is_last=False):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader
        # The single blocks have their own modulation: the last double block doesn't pass on its own (with pipeline
        # parallelism, every float tensor sent to the next stage must get a gradient back).
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        img, txt, pe, txt_len, img_len, hw, key_mask, vec_orig, *vec = inputs

        mod_outs = [ModulationOut(*vec[i:i+3]) for i in range(0, len(vec), 3)]
        assert len(mod_outs) == 4
        tmp_vec = ((mod_outs[0], mod_outs[1]), (mod_outs[2], mod_outs[3]))

        self.offloader.wait_for_block(self.block_idx)
        img, txt = self.layer(img=img, txt=txt, vec=tmp_vec, pe=pe, attn_mask=attn_mask(key_mask))
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(img, txt, pe, txt_len, img_len, hw, key_mask, vec_orig)
        return make_contiguous(img, txt, pe, txt_len, img_len, hw, key_mask, vec_orig, *vec)


class ConcatenateTxtImg(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.single_stream_modulation = model.single_stream_modulation

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        img, txt, pe, txt_len, img_len, hw, key_mask, vec_orig = inputs

        img = torch.cat((txt, img), 1)
        mod_out, _ = self.single_stream_modulation(vec_orig)
        vec = [mod_out.shift, mod_out.scale, mod_out.gate]

        return make_contiguous(img, pe, txt_len, img_len, hw, key_mask, vec_orig, *vec)


class SingleTransformerLayer(nn.Module):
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
        img, pe, txt_len, img_len, hw, key_mask, vec_orig, *vec = inputs

        tmp_vec = ModulationOut(*vec)

        self.offloader.wait_for_block(self.block_idx)
        img = self.layer(img, vec=tmp_vec, pe=pe, attn_mask=attn_mask(key_mask))
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(img, txt_len, img_len, hw, vec_orig)
        return make_contiguous(img, pe, txt_len, img_len, hw, key_mask, vec_orig, *vec)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        img, txt_len, img_len, hw, vec_orig = inputs

        # The noisy image's tokens: after the text, before the references.
        img = img[:, txt_len.item():txt_len.item() + img_len.item(), ...]

        out = self.final_layer(img, vec_orig)
        h_orig = hw[0].item()
        w_orig = hw[1].item()
        patch_size = self.patch_size
        h_len = ((h_orig + (patch_size // 2)) // patch_size)
        w_len = ((w_orig + (patch_size // 2)) // patch_size)
        return rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h_len, w=w_len, ph=patch_size, pw=patch_size)[:,:,:h_orig,:w_orig]
