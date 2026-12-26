import math

import diffusers
import torch
import transformers
from torch import nn
import torch.nn.functional as F

from models.base import BasePipeline, make_contiguous, randomize_parameters
from utils.common import AUTOCAST_DTYPE


KEEP_IN_HIGH_PRECISION = ['pos_embed', 'time_text_embed', 'context_embedder', 'norm_out', 'proj_out']

# The text encoders, in get_text_encoders() order: (pipeline attribute, its tokenizer, model class, tokenizer class).
TEXT_ENCODERS = [
    ('text_encoder', 'tokenizer', transformers.CLIPTextModelWithProjection, transformers.CLIPTokenizer),
    ('text_encoder_2', 'tokenizer_2', transformers.CLIPTextModelWithProjection, transformers.CLIPTokenizer),
    ('text_encoder_3', 'tokenizer_3', transformers.T5EncoderModel, transformers.T5TokenizerFast),
]

# The SD3 VAE (stabilityai/stable-diffusion-3-medium-diffusers, vae/config.json), for random init in tests.
SD3_VAE_CONFIG = {
    'in_channels': 3, 'out_channels': 3, 'latent_channels': 16, 'layers_per_block': 2,
    'block_out_channels': [128, 256, 512, 512], 'down_block_types': ['DownEncoderBlock2D'] * 4,
    'up_block_types': ['UpDecoderBlock2D'] * 4, 'act_fn': 'silu', 'norm_num_groups': 32, 'sample_size': 1024,
    'scaling_factor': 1.5305, 'shift_factor': 0.0609, 'use_quant_conv': False, 'use_post_quant_conv': False,
    'force_upcast': True,
}


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


class SD3Pipeline(BasePipeline):
    name = 'sd3'
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['JointTransformerBlock']
    matrix_optimizer_exclude = ['pos_embed', 'context_embedder', 'time_text_embed', 'norm_out', 'proj_out']

    def __init__(self, config):
        self.config = config
        self.model_config = self.config['model']

        if 'diffusers_path' not in self.model_config:
            raise NotImplementedError()

        # The VAE and text encoders (with their tokenizers) load lazily, on first access of self.vae /
        # self.text_encoder etc., each on its own: cache_dataset.py builds this object only for its dataset spec, and
        # pickles it into one process per GPU. Training from cache never loads them. The transformer loads in
        # load_diffusion_model().
        self.diffusers_pipeline = diffusers.StableDiffusion3Pipeline(
            transformer=None, scheduler=None, vae=None, text_encoder=None, tokenizer=None, text_encoder_2=None,
            tokenizer_2=None, text_encoder_3=None, tokenizer_3=None,
        )

    def __getattr__(self, name):
        # Only for attributes this object lacks. Not dunders, and not before __init__ / unpickling has set
        # diffusers_pipeline (pickle looks up __setstate__ on an empty instance).
        if name.startswith('__') or 'diffusers_pipeline' not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.diffusers_pipeline, name)

    @property
    def vae(self):
        if self.diffusers_pipeline.vae is None:
            vae = diffusers.AutoencoderKL.from_pretrained(
                self.model_config['diffusers_path'], subfolder='vae', torch_dtype=self.model_config['dtype'])
            self.diffusers_pipeline.register_modules(vae=vae.requires_grad_(False))
        return self.diffusers_pipeline.vae

    def _text_encoder(self, i):
        name, tokenizer_name, model_class, tokenizer_class = TEXT_ENCODERS[i]
        if getattr(self.diffusers_pipeline, name) is None:
            path = self.model_config['diffusers_path']
            model = model_class.from_pretrained(path, subfolder=name, torch_dtype=self.model_config['dtype'])
            tokenizer = tokenizer_class.from_pretrained(path, subfolder=tokenizer_name)
            self.diffusers_pipeline.register_modules(**{name: model.requires_grad_(False), tokenizer_name: tokenizer})
        return getattr(self.diffusers_pipeline, name)

    @property
    def text_encoder(self):
        return self._text_encoder(0)

    @property
    def text_encoder_2(self):
        return self._text_encoder(1)

    @property
    def text_encoder_3(self):
        return self._text_encoder(2)

    def free_vae_and_te(self):
        self.diffusers_pipeline.register_modules(vae=None, **{name: None for name, *_ in TEXT_ENCODERS})

    # Randomly initialized components for tests, in place of loading weight files. Weights come from torch's global
    # RNG.

    def init_random_diffusion_model(self, **config):
        """config: SD3Transformer2DModel arguments (its defaults are SD3's sizes). joint_attention_dim = T5's d_model,
        pooled_projection_dim = the two CLIP projection dims together, caption_projection_dim =
        num_attention_heads * attention_head_dim."""
        transformer = diffusers.SD3Transformer2DModel(**config)
        randomize_parameters(transformer)
        self._setup_transformer(transformer.to(self.model_config['dtype']))

    def init_random_vae(self, **overrides):
        """overrides change SD3_VAE_CONFIG, e.g. block_out_channels."""
        vae = diffusers.AutoencoderKL(**{**SD3_VAE_CONFIG, **overrides}).to(self.model_config['dtype'])
        self.diffusers_pipeline.register_modules(vae=vae.eval().requires_grad_(False))

    def init_random_text_encoder(self, i, **config):
        """Text encoder i (CLIP-L, CLIP-G, T5): config is a CLIPTextConfig / T5Config. The tokenizers are the ones
        ComfyUI bundles (CLIP-G pads with '!', as SD3's tokenizer_2 does)."""
        name, tokenizer_name, model_class, tokenizer_class = TEXT_ENCODERS[i]
        if i < 2:
            model = model_class(transformers.CLIPTextConfig(**config))
            tokenizer = tokenizer_class.from_pretrained('submodules/ComfyUI/comfy/sd1_tokenizer')
            if i == 1:
                tokenizer.pad_token = '!'
        else:
            model = model_class(transformers.T5Config(**config))
            tokenizer = tokenizer_class.from_pretrained('submodules/ComfyUI/comfy/text_encoders/t5_tokenizer')
        model = model.to(self.model_config['dtype']).eval().requires_grad_(False)
        self.diffusers_pipeline.register_modules(**{name: model, tokenizer_name: tokenizer})

    # dataset_v2.

    def num_text_encoders(self):
        return len(TEXT_ENCODERS)

    def cache_fingerprint_options(self, component):
        return {'weights': self.model_config['diffusers_path']}

    def _spec_load_vae(self, device):
        self.vae.to(device)

    def _spec_unload_vae(self):
        self.diffusers_pipeline.register_modules(vae=None)

    def _spec_load_text_encoder(self, i, device):
        self._text_encoder(i).to(device)

    def _spec_unload_text_encoder(self, i):
        self.diffusers_pipeline.register_modules(**{TEXT_ENCODERS[i][0]: None})

    def _spec_encode_text(self, i, batch):
        # Not get_text_encoders(), which would load all three.
        return self.get_call_text_encoder_fn(self._text_encoder(i))(batch.captions, batch.is_video)

    def load_diffusion_model(self):
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)
        if diffusers_path := self.model_config.get('diffusers_path', None):
            transformer = diffusers.SD3Transformer2DModel.from_pretrained(diffusers_path, torch_dtype=dtype, subfolder='transformer')
        else:
            raise NotImplementedError()

        for name, p in transformer.named_parameters():
            if not (any(x in name for x in KEEP_IN_HIGH_PRECISION) or p.ndim == 1):
                p.data = p.data.to(transformer_dtype)

        self._setup_transformer(transformer)

    def _setup_transformer(self, transformer):
        for name, p in transformer.named_parameters():
            p.original_name = name
        self.diffusers_pipeline.transformer = transformer

    def get_vae(self):
        return self.vae

    def get_text_encoders(self):
        return [self.text_encoder, self.text_encoder_2, self.text_encoder_3]

    def save_adapter(self, save_dir, peft_state_dict):
        self.save_lora_weights(save_dir, transformer_lora_layers=peft_state_dict)

    def save_model(self, save_dir, diffusers_sd):
        raise NotImplementedError()

    def get_call_vae_fn(self, vae):
        def fn(tensor):
            tensor = tensor.to(vae.device, vae.dtype)
            tensor = tensor*2 - 1
            latents = vae.encode(tensor).latent_dist.sample()
            if hasattr(vae.config, 'shift_factor') and vae.config.shift_factor is not None:
                latents = latents - vae.config.shift_factor
            latents = latents * vae.config.scaling_factor
            return {'latents': latents}
        return fn

    def get_call_text_encoder_fn(self, text_encoder):
        # Compared with the loaded components only: the properties would load the others.
        p = self.diffusers_pipeline
        if text_encoder is p.text_encoder:
            def fn(caption, is_video):
                assert not any(is_video)
                prompt_embed, pooled_prompt_embed = self._encode_clip(p.tokenizer, text_encoder, caption)
                return {'prompt_embed': prompt_embed, 'pooled_prompt_embed': pooled_prompt_embed}
            return fn
        elif text_encoder is p.text_encoder_2:
            def fn(caption, is_video):
                assert not any(is_video)
                prompt_2_embed, pooled_prompt_2_embed = self._encode_clip(p.tokenizer_2, text_encoder, caption)
                return {'prompt_2_embed': prompt_2_embed, 'pooled_prompt_2_embed': pooled_prompt_2_embed}
            return fn
        elif text_encoder is p.text_encoder_3:
            def fn(caption, is_video):
                assert not any(is_video)
                return {'t5_prompt_embed': self._encode_t5(p.tokenizer_3, text_encoder, caption)}
            return fn
        else:
            raise RuntimeError(f'Text encoder {text_encoder.__class__} does not have a function to call it')

    # The Diffusers pipeline's _get_clip_prompt_embeds / _get_t5_prompt_embeds, without their reads of
    # self.text_encoder (CLIP-L) for the dtype: the text encoders are loaded one at a time.

    @staticmethod
    def _encode_clip(tokenizer, text_encoder, captions):
        input_ids = tokenizer(captions, padding='max_length', max_length=77, truncation=True, return_tensors='pt').input_ids
        out = text_encoder(input_ids.to(text_encoder.device), output_hidden_states=True)
        return out.hidden_states[-2], out[0]   # penultimate layer, pooled (projected)

    @staticmethod
    def _encode_t5(tokenizer, text_encoder, captions, max_sequence_length=256):
        input_ids = tokenizer(captions, padding='max_length', max_length=max_sequence_length, truncation=True,
                              add_special_tokens=True, return_tensors='pt').input_ids
        return text_encoder(input_ids.to(text_encoder.device))[0]

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        prompt_embed = inputs['prompt_embed']
        pooled_prompt_embed = inputs['pooled_prompt_embed']
        prompt_2_embed = inputs['prompt_2_embed']
        pooled_prompt_2_embed = inputs['pooled_prompt_2_embed']
        t5_prompt_embed = inputs['t5_prompt_embed']
        mask = inputs['mask']

        clip_prompt_embeds = torch.cat([prompt_embed, prompt_2_embed], dim=-1)
        clip_prompt_embeds = torch.nn.functional.pad(
            clip_prompt_embeds, (0, t5_prompt_embed.shape[-1] - clip_prompt_embeds.shape[-1])
        )
        prompt_embeds = torch.cat([clip_prompt_embeds, t5_prompt_embed], dim=-2)
        pooled_prompt_embeds = torch.cat([pooled_prompt_embed, pooled_prompt_2_embed], dim=-1)

        bs, c, h, w = latents.shape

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

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        return (noisy_latents, t * 1000, prompt_embeds, pooled_prompt_embeds), (target, mask)

    def to_layers(self):
        transformer = self.transformer
        layers = [InitialLayer(transformer)]
        for block in transformer.transformer_blocks:
            layers.append(TransformerLayer(block))
        layers.append(FinalLayer(transformer))
        return layers


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.pos_embed = model.pos_embed
        self.time_text_embed = model.time_text_embed
        self.context_embedder = model.context_embedder
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        hidden_states, timestep, encoder_hidden_states, pooled_projections = inputs

        height, width = hidden_states.shape[-2:]
        latent_size = torch.tensor([height, width]).to(hidden_states.device)

        hidden_states = self.pos_embed(hidden_states)  # takes care of adding positional embeddings too.
        temb = self.time_text_embed(timestep, pooled_projections)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        return make_contiguous(hidden_states, temb, latent_size, encoder_hidden_states)


class TransformerLayer(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        hidden_states, temb, latent_size, *extra = inputs
        encoder_hidden_states = extra[0] if len(extra) > 0 else None
        encoder_hidden_states, hidden_states = self.block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
        )
        result = make_contiguous(hidden_states, temb, latent_size)
        if encoder_hidden_states is not None:
            result += (encoder_hidden_states,)
        return result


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
        hidden_states, temb, latent_size, *_ = inputs
        height = latent_size[0].item()
        width = latent_size[1].item()

        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        # unpatchify
        patch_size = self.config.patch_size
        height = height // patch_size
        width = width // patch_size

        hidden_states = hidden_states.reshape(
            shape=(hidden_states.shape[0], height, width, patch_size, patch_size, self.out_channels)
        )
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        output = hidden_states.reshape(
            shape=(hidden_states.shape[0], self.out_channels, height * patch_size, width * patch_size)
        )
        return output
