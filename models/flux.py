import logging
import math
import os.path
from functools import partial
from pathlib import Path

import diffusers
import torch
import transformers
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from safetensors.torch import save_file

from models.base import BasePipeline, make_contiguous, randomize_parameters
from utils.common import AUTOCAST_DTYPE, is_main_process, load_state_dict
from utils.offloading import ModelOffloader

logger = logging.getLogger(__name__)

NUM_DOUBLE_BLOCKS = 19
NUM_SINGLE_BLOCKS = 38

BFL_TO_DIFFUSERS_MAP = {
    "time_in.in_layer.weight": ["time_text_embed.timestep_embedder.linear_1.weight"],
    "time_in.in_layer.bias": ["time_text_embed.timestep_embedder.linear_1.bias"],
    "time_in.out_layer.weight": ["time_text_embed.timestep_embedder.linear_2.weight"],
    "time_in.out_layer.bias": ["time_text_embed.timestep_embedder.linear_2.bias"],
    "vector_in.in_layer.weight": ["time_text_embed.text_embedder.linear_1.weight"],
    "vector_in.in_layer.bias": ["time_text_embed.text_embedder.linear_1.bias"],
    "vector_in.out_layer.weight": ["time_text_embed.text_embedder.linear_2.weight"],
    "vector_in.out_layer.bias": ["time_text_embed.text_embedder.linear_2.bias"],
    "guidance_in.in_layer.weight": ["time_text_embed.guidance_embedder.linear_1.weight"],
    "guidance_in.in_layer.bias": ["time_text_embed.guidance_embedder.linear_1.bias"],
    "guidance_in.out_layer.weight": ["time_text_embed.guidance_embedder.linear_2.weight"],
    "guidance_in.out_layer.bias": ["time_text_embed.guidance_embedder.linear_2.bias"],
    "txt_in.weight": ["context_embedder.weight"],
    "txt_in.bias": ["context_embedder.bias"],
    "img_in.weight": ["x_embedder.weight"],
    "img_in.bias": ["x_embedder.bias"],
    "double_blocks.().img_mod.lin.weight": ["norm1.linear.weight"],
    "double_blocks.().img_mod.lin.bias": ["norm1.linear.bias"],
    "double_blocks.().txt_mod.lin.weight": ["norm1_context.linear.weight"],
    "double_blocks.().txt_mod.lin.bias": ["norm1_context.linear.bias"],
    "double_blocks.().img_attn.qkv.weight": ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight"],
    "double_blocks.().img_attn.qkv.bias": ["attn.to_q.bias", "attn.to_k.bias", "attn.to_v.bias"],
    "double_blocks.().txt_attn.qkv.weight": ["attn.add_q_proj.weight", "attn.add_k_proj.weight", "attn.add_v_proj.weight"],
    "double_blocks.().txt_attn.qkv.bias": ["attn.add_q_proj.bias", "attn.add_k_proj.bias", "attn.add_v_proj.bias"],
    "double_blocks.().img_attn.norm.query_norm.scale": ["attn.norm_q.weight"],
    "double_blocks.().img_attn.norm.key_norm.scale": ["attn.norm_k.weight"],
    "double_blocks.().txt_attn.norm.query_norm.scale": ["attn.norm_added_q.weight"],
    "double_blocks.().txt_attn.norm.key_norm.scale": ["attn.norm_added_k.weight"],
    "double_blocks.().img_mlp.0.weight": ["ff.net.0.proj.weight"],
    "double_blocks.().img_mlp.0.bias": ["ff.net.0.proj.bias"],
    "double_blocks.().img_mlp.2.weight": ["ff.net.2.weight"],
    "double_blocks.().img_mlp.2.bias": ["ff.net.2.bias"],
    "double_blocks.().txt_mlp.0.weight": ["ff_context.net.0.proj.weight"],
    "double_blocks.().txt_mlp.0.bias": ["ff_context.net.0.proj.bias"],
    "double_blocks.().txt_mlp.2.weight": ["ff_context.net.2.weight"],
    "double_blocks.().txt_mlp.2.bias": ["ff_context.net.2.bias"],
    "double_blocks.().img_attn.proj.weight": ["attn.to_out.0.weight"],
    "double_blocks.().img_attn.proj.bias": ["attn.to_out.0.bias"],
    "double_blocks.().txt_attn.proj.weight": ["attn.to_add_out.weight"],
    "double_blocks.().txt_attn.proj.bias": ["attn.to_add_out.bias"],
    "single_blocks.().modulation.lin.weight": ["norm.linear.weight"],
    "single_blocks.().modulation.lin.bias": ["norm.linear.bias"],
    "single_blocks.().linear1.weight": ["attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "proj_mlp.weight"],
    "single_blocks.().linear1.bias": ["attn.to_q.bias", "attn.to_k.bias", "attn.to_v.bias", "proj_mlp.bias"],
    "single_blocks.().linear2.weight": ["proj_out.weight"],
    "single_blocks.().norm.query_norm.scale": ["attn.norm_q.weight"],
    "single_blocks.().norm.key_norm.scale": ["attn.norm_k.weight"],
    "single_blocks.().linear2.weight": ["proj_out.weight"],
    "single_blocks.().linear2.bias": ["proj_out.bias"],
    "final_layer.linear.weight": ["proj_out.weight"],
    "final_layer.linear.bias": ["proj_out.bias"],
    "final_layer.adaLN_modulation.1.weight": ["norm_out.linear.weight"],
    "final_layer.adaLN_modulation.1.bias": ["norm_out.linear.bias"],
}


KEEP_IN_HIGH_PRECISION = ['time_text_embed', 'context_embedder', 'x_embedder']


def vae_encode(vae, image):
    image = image.to(vae.device, vae.dtype)
    image = image*2 - 1
    latents = vae.encode(image).latent_dist.sample()
    if hasattr(vae.config, 'shift_factor') and vae.config.shift_factor is not None:
        latents = latents - vae.config.shift_factor
    latents = latents * vae.config.scaling_factor
    return latents


def make_diffusers_to_bfl_map(num_double_blocks: int = NUM_DOUBLE_BLOCKS, num_single_blocks: int = NUM_SINGLE_BLOCKS) -> dict[str, tuple[int, str]]:
    # make reverse map from diffusers map
    diffusers_to_bfl_map = {}  # key: diffusers_key, value: (index, bfl_key)
    for b in range(num_double_blocks):
        for key, weights in BFL_TO_DIFFUSERS_MAP.items():
            if key.startswith("double_blocks."):
                block_prefix = f"transformer_blocks.{b}."
                for i, weight in enumerate(weights):
                    diffusers_to_bfl_map[f"{block_prefix}{weight}"] = (i, key.replace("()", f"{b}"))
    for b in range(num_single_blocks):
        for key, weights in BFL_TO_DIFFUSERS_MAP.items():
            if key.startswith("single_blocks."):
                block_prefix = f"single_transformer_blocks.{b}."
                for i, weight in enumerate(weights):
                    diffusers_to_bfl_map[f"{block_prefix}{weight}"] = (i, key.replace("()", f"{b}"))
    for key, weights in BFL_TO_DIFFUSERS_MAP.items():
        if not (key.startswith("double_blocks.") or key.startswith("single_blocks.")):
            for i, weight in enumerate(weights):
                diffusers_to_bfl_map[weight] = (i, key)
    return diffusers_to_bfl_map


def is_dev(safetensors_path):
    with safe_open(safetensors_path, framework='pt', device='cpu') as f:
        for key in f.keys():
            if key.startswith('guidance_in'):
                return True
    return False


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def guidance_embed_bypass_forward(self, timestep, guidance, pooled_projection):
    timesteps_proj = self.time_proj(timestep)
    timesteps_emb = self.timestep_embedder(
        timesteps_proj.to(dtype=pooled_projection.dtype))  # (N, D)
    pooled_projections = self.text_embedder(pooled_projection)
    conditioning = timesteps_emb + pooled_projections
    return conditioning


def bypass_flux_guidance(transformer):
    if hasattr(transformer.time_text_embed, '_bfg_orig_forward'):
        return
    # dont bypass if it doesnt have the guidance embedding
    if not hasattr(transformer.time_text_embed, 'guidance_embedder'):
        return
    transformer.time_text_embed._bfg_orig_forward = transformer.time_text_embed.forward
    transformer.time_text_embed.forward = partial(
        guidance_embed_bypass_forward, transformer.time_text_embed
    )


class FluxPipeline(BasePipeline):
    # Unique name, used to make the cache_dir path.
    name = 'flux'

    # layers that will participate in activation checkpointing
    checkpointable_layers = [
        'TransformerWrapper',
        'SingleTransformerWrapper',
    ]

    adapter_target_modules = ['FluxTransformerBlock', 'FluxSingleTransformerBlock']
    matrix_optimizer_exclude = ['x_embedder', 'context_embedder', 'time_text_embed', 'norm_out', 'proj_out']

    def __init__(self, config):
        self.config = config
        self.model_config = self.config['model']
        self.offloader_double = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.offloader_single = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

        # The VAE and text encoders (with their tokenizers) load lazily from diffusers_path, on first access of
        # self.vae / self.text_encoder / self.text_encoder_2: cache_dataset.py builds this object only for its dataset
        # spec, and pickles it into one process per GPU. Training from cache never loads them. The transformer loads in
        # load_diffusion_model().
        self.diffusers_pipeline = diffusers.FluxPipeline(
            scheduler=None, vae=None, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None,
            transformer=None,
        )

    def __getattr__(self, name):
        # Only for attributes this object lacks. Not dunders, and not before __init__ / unpickling has set
        # diffusers_pipeline (pickle looks up __setstate__ on an empty instance).
        if name.startswith('__') or 'diffusers_pipeline' not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.diffusers_pipeline, name)

    def __getstate__(self):
        # Only pickled for the caching processes, which never train: leave out the offloaders (hold queues).
        state = super().__getstate__()
        state.pop('offloader_double', None)
        state.pop('offloader_single', None)
        return state

    @property
    def vae(self):
        if self.diffusers_pipeline.vae is None:
            vae = diffusers.AutoencoderKL.from_pretrained(
                self.model_config['diffusers_path'], subfolder='vae', torch_dtype=self.model_config['dtype'])
            self.diffusers_pipeline.register_modules(vae=vae.requires_grad_(False))
        return self.diffusers_pipeline.vae

    @property
    def text_encoder(self):
        if self.diffusers_pipeline.text_encoder is None:
            path = self.model_config['diffusers_path']
            text_encoder = transformers.CLIPTextModel.from_pretrained(
                path, subfolder='text_encoder', torch_dtype=self.model_config['dtype'])
            tokenizer = transformers.CLIPTokenizer.from_pretrained(path, subfolder='tokenizer')
            self.diffusers_pipeline.register_modules(text_encoder=text_encoder.requires_grad_(False), tokenizer=tokenizer)
        return self.diffusers_pipeline.text_encoder

    @property
    def text_encoder_2(self):
        if self.diffusers_pipeline.text_encoder_2 is None:
            path = self.model_config['diffusers_path']
            text_encoder = transformers.T5EncoderModel.from_pretrained(
                path, subfolder='text_encoder_2', torch_dtype=self.model_config['dtype'])
            tokenizer = transformers.T5TokenizerFast.from_pretrained(path, subfolder='tokenizer_2')
            self.diffusers_pipeline.register_modules(text_encoder_2=text_encoder.requires_grad_(False), tokenizer_2=tokenizer)
        return self.diffusers_pipeline.text_encoder_2

    def free_vae_and_te(self):
        self.diffusers_pipeline.register_modules(vae=None, text_encoder=None, text_encoder_2=None)

    def load_diffusion_model(self):
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)

        if transformer_path := self.model_config.get('transformer_path', None):
            if is_main_process():
                print(f'Overriding transformer using {transformer_path}')
            transformer_config = 'configs/flux_dev_config.json' if is_dev(transformer_path) else 'configs/flux_schnell_config.json'
            transformer = diffusers.FluxTransformer2DModel.from_single_file(
                transformer_path,
                torch_dtype=dtype,
                config=transformer_config,
                local_files_only=True,
            )
        else:
            transformer = diffusers.FluxTransformer2DModel.from_pretrained(
                os.path.join(self.model_config['diffusers_path'], 'transformer'),
                torch_dtype=dtype,
            )
        if self.model_config.get('bypass_guidance_embedding', False):
            if is_main_process():
                print('Bypassing Flux guidance')
            bypass_flux_guidance(transformer)
        self.diffusers_pipeline.register_modules(transformer=transformer)

        if 'adapter' in self.config:
            if fuse_adapters := self.config['adapter'].get('fuse_adapters', None):
                print(f'Fusing adapters: {fuse_adapters}')
                for fuse_adapter in fuse_adapters:
                    self.load_adapter_weights(fuse_adapter['path'], fuse=True, fuse_weight=fuse_adapter.get('weight', 1.0))
                    self.unload_lora_weights()

        for name, p in transformer.named_parameters():
            if not (any(x in name for x in KEEP_IN_HIGH_PRECISION) or name.startswith('proj_out') or name.startswith('norm_out') or p.ndim == 1):
                p.data = p.data.to(transformer_dtype)
        self._setup_transformer()

    def _setup_transformer(self):
        self.is_flex2 = (self.transformer.x_embedder.weight.size(1) == 196)
        self.transformer.train()
        # We'll need the original parameter name for saving, and the name changes once we wrap modules for pipeline parallelism,
        # so store it in an attribute here. Same thing below if we're training a lora and creating lora weights.
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    # Randomly initialized components for tests, in place of loading weight files. Weights come from torch's global
    # RNG.

    def init_random_diffusion_model(self, **overrides):
        """overrides change the Flux dev transformer config (configs/flux_dev_config.json): attention_head_dim =
        sum(axes_dims_rope), joint_attention_dim = T5's d_model, pooled_projection_dim = CLIP's hidden size."""
        config = {**diffusers.FluxTransformer2DModel.load_config('configs/flux_dev_config.json'), **overrides}
        transformer = diffusers.FluxTransformer2DModel.from_config(config)
        with torch.no_grad():
            randomize_parameters(transformer)
        self.diffusers_pipeline.register_modules(transformer=transformer.to(self.model_config['dtype']))
        self._setup_transformer()

    def init_random_vae(self, **overrides):
        """overrides change the Flux VAE's config (configs/flux_vae), e.g. block_out_channels."""
        config = {**diffusers.AutoencoderKL.load_config('configs/flux_vae'), **overrides}
        vae = diffusers.AutoencoderKL.from_config(config).to(self.model_config['dtype'])
        self.diffusers_pipeline.register_modules(vae=vae.eval().requires_grad_(False))

    def init_random_text_encoder(self, i, **config):
        """Text encoder i (CLIP-L, T5): config is a CLIPTextConfig / T5Config. The tokenizers are the ones ComfyUI
        bundles."""
        if i == 0:
            model = transformers.CLIPTextModel(transformers.CLIPTextConfig(**config))
            tokenizer = transformers.CLIPTokenizer.from_pretrained('submodules/ComfyUI/comfy/sd1_tokenizer')
            names = ('text_encoder', 'tokenizer')
        else:
            model = transformers.T5EncoderModel(transformers.T5Config(**config))
            tokenizer = transformers.T5TokenizerFast.from_pretrained('submodules/ComfyUI/comfy/text_encoders/t5_tokenizer')
            names = ('text_encoder_2', 'tokenizer_2')
        model = model.to(self.model_config['dtype']).eval().requires_grad_(False)
        self.diffusers_pipeline.register_modules(**{names[0]: model, names[1]: tokenizer})

    # dataset_v2.

    def num_text_encoders(self):
        return 2

    def get_dataset_spec(self):
        spec = super().get_dataset_spec()
        spec.ref_sizing_configurable = True     # by default, references are resized to the target's size
        return spec

    def cache_fingerprint_options(self, component):
        return {'weights': self.model_config['diffusers_path']}

    def _text_encoder(self, i):
        return self.text_encoder if i == 0 else self.text_encoder_2

    def _spec_load_vae(self, device):
        self.vae.to(device)

    def _spec_unload_vae(self):
        self.diffusers_pipeline.register_modules(vae=None)

    def _spec_load_text_encoder(self, i, device):
        self._text_encoder(i).to(device)

    def _spec_unload_text_encoder(self, i):
        self.diffusers_pipeline.register_modules(**{'text_encoder' if i == 0 else 'text_encoder_2': None})

    def _spec_encode_text(self, i, batch):
        # Not through get_text_encoders(), which would load both.
        return self.get_call_text_encoder_fn(self._text_encoder(i))(batch.captions, batch.is_video)

    def _spec_encode_latents(self, batch):
        # uint8 [B, 3, 1, H, W] -> float [B, 3, H, W] in [0, 1]. References (Flux Kontext) are encoded the same way,
        # into a list per item ([] without references).
        # Caching batches items whose references have the same count and sizes.
        vae = self.vae
        latents = vae_encode(vae, batch.pixels.float().squeeze(2) / 255)
        ref_latents = [[] for _ in batch.refs]
        for j in range(len(batch.refs[0])):
            refs = torch.stack([item_refs[j] for item_refs in batch.refs]).float().squeeze(2) / 255
            for item_ref_latents, ref_latent in zip(ref_latents, vae_encode(vae, refs)):
                item_ref_latents.append(ref_latent)
        return {'latents': latents, 'ref_latents': ref_latents}

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return [self.text_encoder, self.text_encoder_2]

    def configure_adapter(self, adapter_config):
        if 'init_from_existing' in adapter_config:
            # For this model, load_adapter_weights() both creates the LoRA and loads its weights.
            return

        return super().configure_adapter(adapter_config)

    def save_adapter(self, save_dir, peft_state_dict):
        adapter_type = self.config['adapter']['type']
        if adapter_type == 'lora':
            self.save_lora_weights(save_dir, transformer_lora_layers=peft_state_dict)
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')

    def load_adapter_weights(self, adapter_path, fuse=False, fuse_weight=1.0):
        print(f'Loading adapter weights from path {adapter_path}')
        adapter_path = str(adapter_path)
        if adapter_path.endswith('.safetensors'):
            safetensors_file = adapter_path
        else:
            safetensors_files = list(Path(adapter_path).glob('*.safetensors'))
            if len(safetensors_files) == 0:
                raise RuntimeError(f'No safetensors file found in {adapter_path}')
            if len(safetensors_files) > 1:
                raise RuntimeError(f'Multiple safetensors files found in {adapter_path}')
            safetensors_file = safetensors_files[0]
        adapter_state_dict = load_state_dict(safetensors_file)
        self.diffusers_pipeline.load_lora_weights(adapter_state_dict, adapter_name='default')
        for name, p in self.transformer.named_parameters():
            p.original_name = name

        if fuse:
            self.fuse_lora(lora_scale=fuse_weight)

    def save_model(self, save_dir, diffusers_sd):
        diffusers_to_bfl_map = make_diffusers_to_bfl_map()

        # iterate over three safetensors files to reduce memory usage
        flux_sd = {}
        for diffusers_key, tensor in diffusers_sd.items():
            if diffusers_key in diffusers_to_bfl_map:
                index, bfl_key = diffusers_to_bfl_map[diffusers_key]
                if bfl_key not in flux_sd:
                    flux_sd[bfl_key] = []
                flux_sd[bfl_key].append((index, tensor))
            else:
                logger.error(f"Error: Key not found in diffusers_to_bfl_map: {diffusers_key}")
                raise KeyError(f"Key not found in diffusers_to_bfl_map: {diffusers_key}")

        # concat tensors if multiple tensors are mapped to a single key, sort by index
        for key, values in flux_sd.items():
            if len(values) == 1:
                flux_sd[key] = values[0][1]
            else:
                flux_sd[key] = torch.cat([value[1] for value in sorted(values, key=lambda x: x[0])])

        # special case for final_layer.adaLN_modulation.1.weight and final_layer.adaLN_modulation.1.bias
        def swap_scale_shift(weight):
            shift, scale = weight.chunk(2, dim=0)
            new_weight = torch.cat([scale, shift], dim=0)
            return new_weight

        if "final_layer.adaLN_modulation.1.weight" in flux_sd:
            flux_sd["final_layer.adaLN_modulation.1.weight"] = swap_scale_shift(flux_sd["final_layer.adaLN_modulation.1.weight"])
        if "final_layer.adaLN_modulation.1.bias" in flux_sd:
            flux_sd["final_layer.adaLN_modulation.1.bias"] = swap_scale_shift(flux_sd["final_layer.adaLN_modulation.1.bias"])

        save_file(flux_sd, save_dir / 'model.safetensors', metadata={"format": "pt"})

    def get_call_text_encoder_fn(self, text_encoder):
        # Compared with the Diffusers pipeline's attributes: self.text_encoder etc. would load the encoder.
        p = self.diffusers_pipeline
        if text_encoder is p.text_encoder:
            def fn(caption, is_video):
                # args are lists
                assert not any(is_video)
                return {'clip_embed': p._get_clip_prompt_embeds(prompt=caption, device=text_encoder.device)}
            return fn
        elif text_encoder is p.text_encoder_2:
            def fn(caption, is_video):
                # args are lists
                assert not any(is_video)
                # dtype given: Diffusers' default reads CLIP's, which isn't loaded while caching T5.
                return {'t5_embed': p._get_t5_prompt_embeds(prompt=caption, device=text_encoder.device,
                                                            dtype=text_encoder.dtype)}
            return fn
        else:
            raise RuntimeError(f'Text encoder {text_encoder.__class__} does not have a function to call it')

    def _pack_refs(self, ref_latents, token_dim):
        """Reference latents (a list per item), patchified and placed as ComfyUI's default ("offset") method does:
        position index 1, side by side in a 2D grid of positions that grows along its shorter side.

        The model takes one set of position ids for the whole batch, but an item's positions depend on the sizes of its
        references. So the token sequence has one slot for each position that any item uses (an item never uses one
        twice); the slots an item doesn't use are zeros. Items with references of the same sizes use all slots.
        Returns tokens [B, R, token_dim], position ids [R, 3], and which tokens are the item's own [B, R]."""
        tokens, positions, items = [], [], []
        for i, item_refs in enumerate(ref_latents):
            ref_h, ref_w = 0, 0
            for ref in item_refs:
                rh, rw = ref.shape[-2:]
                h_offset, w_offset = 0, 0
                if rh + ref_h > rw + ref_w:
                    w_offset = ref_w
                else:
                    h_offset = ref_h
                ref_h, ref_w = max(ref_h, rh + h_offset), max(ref_w, rw + w_offset)
                # The offsets are in latent pixels; to patches as ComfyUI rounds.
                rows = torch.arange(rh // 2) + (h_offset + 1) // 2
                cols = torch.arange(rw // 2) + (w_offset + 1) // 2
                positions.append(torch.cartesian_prod(rows, cols))
                tokens.append(rearrange(ref.float(), "c (h ph) (w pw) -> (h w) (c ph pw)", ph=2, pw=2))
                items.append(torch.full((len(positions[-1]),), i))
        bs = len(ref_latents)
        if not tokens:
            return torch.zeros((bs, 0, token_dim)), torch.zeros((0, 3)), torch.ones((bs, 0), dtype=torch.bool)
        tokens, positions, items = torch.cat(tokens), torch.cat(positions), torch.cat(items)

        # Slots in order of first use, so references of the same sizes stay in order, one after another.
        slot_positions, slots = torch.unique(positions, dim=0, return_inverse=True)
        num_slots = len(slot_positions)
        first_use = torch.full((num_slots,), len(slots)).scatter_reduce(0, slots, torch.arange(len(slots)), 'amin')
        order = first_use.argsort()
        slots = order.argsort()[slots]

        out = torch.zeros((bs, num_slots, token_dim), device=tokens.device)
        out[items, slots] = tokens
        valid = torch.zeros((bs, num_slots), dtype=torch.bool)
        valid[items, slots] = True
        return out, F.pad(slot_positions[order].float(), (1, 0), value=1.0), valid

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        clip_embed = inputs['clip_embed']
        t5_embed = inputs['t5_embed']
        mask = inputs['mask']

        # The following code taken and slightly modified from x-flux (https://github.com/XLabs-AI/x-flux/tree/main)
        bs, c, h, w = latents.shape

        if mask is not None:
            mask = mask.unsqueeze(1).expand((-1, c, -1, -1))  # make mask (bs, c, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = rearrange(mask, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)

        img_ids = self._prepare_latent_image_ids(bs, h // 2, w // 2, latents.device, latents.dtype)
        if img_ids.ndim == 2:
            # This method must return tensors with batch dimension, since we proceed to split along batch dimension for pipelining.
            img_ids = img_ids.unsqueeze(0).repeat((bs, 1, 1))
        txt_ids = torch.zeros(bs, t5_embed.shape[1], 3).to(latents.device, latents.dtype)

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
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)

        x_1 = latents
        x_0 = torch.randn_like(x_1)
        t_expanded = t.view(-1, 1, 1, 1)
        x_t = (1 - t_expanded) * x_1 + t_expanded * x_0
        target = x_0 - x_1
        guidance_vec = torch.full((x_t.shape[0],), float(self.model_config['guidance']), device=x_t.device, dtype=torch.float32)

        if self.is_flex2:
            x_t = F.pad(x_t, (0, 0, 0, 0, 0, 33))
        x_t = rearrange(x_t, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
        target = rearrange(target, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
        img_seq_len = torch.tensor(x_t.shape[1], device=x_t.device).repeat((bs,))

        # Reference images (Flux Kontext). Items of a micro-batch can have different numbers and sizes of references: the
        # tokens an item doesn't have are masked out as attention keys, so each item attends to exactly its own
        # references. key_mask covers text and image tokens; empty when nothing is masked, so attention runs without a
        # mask.
        ref_tokens, ref_ids, ref_valid = self._pack_refs(inputs.get('ref_latents') or [[]] * bs, x_t.shape[-1])
        img_ids = torch.cat([img_ids, ref_ids.to(img_ids).expand(bs, -1, -1)], dim=1)
        x_t = torch.cat([x_t, ref_tokens.to(x_t)], dim=1)
        if ref_valid.all():
            key_mask = torch.ones((bs, 0), dtype=torch.bool)
        else:
            key_mask = torch.cat([torch.ones((bs, t5_embed.shape[1] + target.shape[1]), dtype=torch.bool), ref_valid], dim=1)

        return (x_t, t5_embed, clip_embed, t, img_ids, txt_ids, guidance_vec, img_seq_len, key_mask), (target, mask)

    def to_layers(self):
        transformer = self.transformer
        layers = [EmbeddingWrapper(transformer.x_embedder, transformer.time_text_embed, transformer.context_embedder, transformer.pos_embed)]
        for i, block in enumerate(transformer.transformer_blocks):
            layers.append(TransformerWrapper(block, i, self.offloader_double))
        num_single_blocks = len(transformer.single_transformer_blocks)
        for i, block in enumerate(transformer.single_transformer_blocks):
            layers.append(SingleTransformerWrapper(block, i, self.offloader_single, is_last=i == num_single_blocks - 1))
        layers.append(OutputWrapper(transformer.norm_out, transformer.proj_out))
        return layers

    def enable_block_swap(self, blocks_to_swap):
        transformer = self.transformer
        double_blocks = transformer.transformer_blocks
        single_blocks = transformer.single_transformer_blocks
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
        transformer.transformer_blocks = None
        transformer.single_transformer_blocks = None
        transformer.to('cuda')
        transformer.transformer_blocks = double_blocks
        transformer.single_transformer_blocks = single_blocks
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


def attention_kwargs(key_mask):
    # key_mask: [B, text + image tokens], False for padded reference tokens; empty if there are none.
    if key_mask.shape[1] == 0:
        return None
    return {'attention_mask': key_mask[:, None, None, :]}


class EmbeddingWrapper(nn.Module):
    def __init__(self, x_embedder, time_text_embed, context_embedder, pos_embed):
        super().__init__()
        self.x_embedder = x_embedder
        self.time_text_embed = time_text_embed
        self.context_embedder = context_embedder
        self.pos_embed = pos_embed

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        # Don't know why I have to do this. I had to do it in qlora-pipe also.
        # Without it, you get RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        hidden_states, encoder_hidden_states, pooled_projections, timestep, img_ids, txt_ids, guidance, img_seq_len, key_mask = inputs
        hidden_states = self.x_embedder(hidden_states)
        timestep = timestep.to(hidden_states.dtype) * 1000
        guidance = guidance.to(hidden_states.dtype) * 1000
        # handle dev vs schnell
        if self.time_text_embed.__class__.__name__ == 'CombinedTimestepGuidanceTextProjEmbeddings':
            temb = self.time_text_embed(timestep, guidance, pooled_projections)
        else:
            temb = self.time_text_embed(timestep, pooled_projections)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        ids = torch.cat((txt_ids, img_ids), dim=0)
        freqs_cos, freqs_sin = self.pos_embed(ids)
        return make_contiguous(hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len, key_mask)


class TransformerWrapper(nn.Module):
    def __init__(self, block, block_idx, offloader):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len, key_mask = inputs

        self.offloader.wait_for_block(self.block_idx)
        encoder_hidden_states, hidden_states = self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=(freqs_cos, freqs_sin),
            joint_attention_kwargs=attention_kwargs(key_mask),
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len, key_mask)


class SingleTransformerWrapper(nn.Module):
    def __init__(self, block, block_idx, offloader, is_last=False):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader
        # The last block sends only what OutputWrapper uses: with pipeline parallelism, every float tensor sent to the
        # next stage must get a gradient from it.
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len, key_mask = inputs

        self.offloader.wait_for_block(self.block_idx)
        encoder_hidden_states, hidden_states = self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=(freqs_cos, freqs_sin),
            joint_attention_kwargs=attention_kwargs(key_mask),
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(hidden_states, temb, img_seq_len)
        return make_contiguous(hidden_states, encoder_hidden_states, temb, freqs_cos, freqs_sin, img_seq_len, key_mask)


class OutputWrapper(nn.Module):
    def __init__(self, norm_out, proj_out):
        super().__init__()
        self.norm_out = norm_out
        self.proj_out = proj_out

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, temb, img_seq_len = inputs
        img_seq_len = img_seq_len[0].item()
        hidden_states = hidden_states[:, :img_seq_len, ...]
        hidden_states = self.norm_out(hidden_states, temb)
        return self.proj_out(hidden_states)
