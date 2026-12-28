# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import math
import os.path
import re
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
import safetensors
import transformers
from transformers import T5TokenizerFast, T5EncoderModel, AutoTokenizer, AutoModelForCausalLM
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device

from dataset_v2.spec import DatasetSpec, LatentEncodeBatch, TextEncodeBatch, TextEncoderSpec
from models.base import BasePipeline, make_contiguous
from models.cosmos_predict2_modeling import MiniTrainDIT
from utils.common import load_state_dict, AUTOCAST_DTYPE, is_main_process, iterate_safetensors, seeded_cpu_rng
from utils.offloading import ModelOffloader
from models.wan_vae import WanVAE_, Qwen2DVAE, is_qwen2d_vae_state_dict


KEEP_IN_HIGH_PRECISION = ['x_embedder', 't_embedder', 't_embedding_norm', 'final_layer']

# Images with at least this side length (sqrt of the area, in pixels) also get a loss at half resolution.
MULTISCALE_LOSS_THRESHOLD = 1024 * 0.9


def count_blocks(state_dict_keys, prefix_string):
    count = 0
    while True:
        c = False
        for k in state_dict_keys:
            if k.startswith(prefix_string.format(count)):
                c = True
                break
        if c == False:
            break
        count += 1
    return count


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def _video_vae(pretrained_path=None, z_dim=None, device='cpu', **kwargs):
    """
    Autoencoder3d adapted from Stable Diffusion 1.x, 2.x and XL, or its 2D image-only variant (Qwen2D-VAE).
    """
    vae_2d = kwargs.pop('vae_2d', False)

    if pretrained_path is None:
        # random init (tests)
        if vae_2d:
            cfg = dict(
                dim=96,
                z_dim=z_dim,
                dim_mult=(1, 2, 4, 4),
                num_res_blocks=2,
                attn_scales=(),
                image_channels=3,
                dropout=0.0,
            )
            cfg.update(**kwargs)
            return Qwen2DVAE(**cfg)
        cfg = dict(
            dim=96,
            z_dim=z_dim,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temperal_downsample=[False, True, True],
            dropout=0.0,
        )
        cfg.update(**kwargs)
        return WanVAE_(**cfg)

    sd = load_state_dict(pretrained_path)

    if is_qwen2d_vae_state_dict(sd):
        cfg = dict(
            dim=sd['decoder.norm_out.gamma'].shape[0],
            z_dim=sd['decoder.conv_in.weight'].shape[1],
            dim_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            attn_scales=(),
            image_channels=sd['decoder.conv_out.weight'].shape[0],
            dropout=0.0,
        )
        cfg.update(**kwargs)
        with torch.device('meta'):
            model = Qwen2DVAE(**cfg)
    else:
        cfg = dict(
            dim=sd['decoder.head.0.gamma'].shape[0] if 'decoder.head.0.gamma' in sd else 96,
            z_dim=sd['decoder.conv1.weight'].shape[1] if 'decoder.conv1.weight' in sd else z_dim,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temperal_downsample=[False, True, True],
            dropout=0.0,
        )
        cfg.update(**kwargs)
        with torch.device('meta'):
            model = WanVAE_(**cfg)

    model.load_state_dict(sd, assign=True)
    return model


class WanVAE:
    def __init__(self,
                 z_dim=16,
                 vae_pth=None,
                 dtype=torch.float,
                 device="cpu",
                 **vae_kwargs):
        # vae_pth=None means random init. vae_kwargs override the WanVAE_ / Qwen2DVAE architecture.
        self.dtype = dtype
        self.device = device

        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=dtype, device=device)
        self.std = torch.tensor(std, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.model = _video_vae(
            pretrained_path=vae_pth,
            z_dim=z_dim,
            **vae_kwargs,
        ).eval().requires_grad_(False).to(device, dtype)


def vae_encode(tensor, vae):
    tensor = tensor*2 - 1
    return vae.model.encode(tensor, vae.scale)


NUM_HEADS_BY_MODEL_CHANNELS = {2048: 16, 5120: 40, 1280: 20}


def make_dit_config(*, in_channels, model_channels, num_blocks, num_heads, crossattn_emb_channels=1024, llm_adapter_config=None):
    """MiniTrainDIT kwargs for the given architecture size. Everything else is fixed for Cosmos-Predict2 / Anima."""
    dit_config = {}
    dit_config["max_img_h"] = 1024
    dit_config["max_img_w"] = 1024
    dit_config["max_frames"] = 128
    dit_config["in_channels"] = in_channels
    dit_config["out_channels"] = 16
    dit_config["patch_spatial"] = 2
    dit_config["patch_temporal"] = 1
    dit_config["model_channels"] = model_channels
    dit_config["concat_padding_mask"] = True
    dit_config["crossattn_emb_channels"] = crossattn_emb_channels
    dit_config["pos_emb_cls"] = "rope3d"
    dit_config["pos_emb_learnable"] = True
    dit_config["pos_emb_interpolation"] = "crop"
    dit_config["min_fps"] = 1
    dit_config["max_fps"] = 30

    dit_config["use_adaln_lora"] = True
    dit_config["adaln_lora_dim"] = 256
    dit_config["num_blocks"] = num_blocks
    dit_config["num_heads"] = num_heads
    if llm_adapter_config is not None:
        dit_config["llm_adapter_config"] = llm_adapter_config

    if dit_config["in_channels"] == 16:
        dit_config["extra_per_block_abs_pos_emb"] = False
        dit_config["rope_h_extrapolation_ratio"] = 4.0
        dit_config["rope_w_extrapolation_ratio"] = 4.0
        dit_config["rope_t_extrapolation_ratio"] = 1.0
    elif dit_config["in_channels"] == 17:
        dit_config["extra_per_block_abs_pos_emb"] = False
        dit_config["rope_h_extrapolation_ratio"] = 3.0
        dit_config["rope_w_extrapolation_ratio"] = 3.0
        dit_config["rope_t_extrapolation_ratio"] = 1.0

    dit_config["extra_h_extrapolation_ratio"] = 1.0
    dit_config["extra_w_extrapolation_ratio"] = 1.0
    dit_config["extra_t_extrapolation_ratio"] = 1.0
    dit_config["rope_enable_fps_modulation"] = False

    return dit_config


def get_dit_config(state_dict, key_prefix=''):
    """Infer the architecture size from a checkpoint's state dict."""
    x_embedder_weight = state_dict['{}x_embedder.proj.1.weight'.format(key_prefix)]
    concat_padding_mask = True
    model_channels = x_embedder_weight.shape[0]
    return make_dit_config(
        in_channels=(x_embedder_weight.shape[1] // 4) - int(concat_padding_mask),
        model_channels=model_channels,
        num_blocks=count_blocks(list(state_dict.keys()), '{}blocks.'.format(key_prefix) + '{}.'),
        # 16 is the MiniTrainDIT default, used before for unrecognized sizes.
        num_heads=NUM_HEADS_BY_MODEL_CHANNELS.get(model_channels, 16),
    )


def _param_dtype(name, p, dtype, transformer_dtype):
    if any(keyword in name for keyword in KEEP_IN_HIGH_PRECISION) or p.ndim == 1:
        return dtype
    return transformer_dtype


TEXT_SEQ_LEN = 512
PATCH_SIZE = 2


# A micro-batch of differently sized images (aspect-ratio bucketing off) is trained as "strips": the 2x2 patches of each
# image are laid out in a single row, in the model's token order, and the rows are padded to the same length. The images
# have about the same area, so there is little padding. To the model a strip is an image of one patch row; only the RoPE
# positions and the self-attention need the real sizes, which are passed along as (height, width) in patches.

def to_strips(images):
    """List of [C, 1, H, W] tensors -> [B, C, 1, PATCH_SIZE, PATCH_SIZE * L], zero-padded to the most patches L."""
    strips = [rearrange(x, 'c t (h p) (w q) -> c t p (h w q)', p=PATCH_SIZE, q=PATCH_SIZE) for x in images]
    length = max(x.shape[-1] for x in strips)
    return torch.stack([F.pad(x, (0, length - x.shape[-1])) for x in strips])


def resize_mask(mask, size):
    """Pixel-space mask [B, img_h, img_w] -> [B, 1, 1, h, w] at the latent size."""
    return F.interpolate(mask.unsqueeze(1), size=tuple(size), mode='nearest-exact').unsqueeze(2)


def _tokenize(tokenizer, prompts):
    return tokenizer(
        prompts,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=TEXT_SEQ_LEN,
    )


def _trimmed_seq_len(mask: torch.Tensor, align: int = 16) -> int:
    """Shortest multiple of `align` covering all non-zero positions in `mask` (shape [B, L])."""
    full_len = mask.shape[1]
    active = mask.any(dim=0).nonzero()
    if active.numel() == 0:
        return min(align, full_len)
    needed = int(active[-1].item()) + 1
    return min(full_len, ((needed + align - 1) // align) * align)


def _compute_text_embeddings(text_encoder, input_ids, attn_mask, is_generic_llm=False):
    input_ids = input_ids.to(text_encoder.device)
    attn_mask = attn_mask.to(text_encoder.device)

    outputs = text_encoder(input_ids=input_ids, attention_mask=attn_mask)
    encoded_text = outputs.last_hidden_state
    return torch.where(attn_mask.bool().unsqueeze(-1), encoded_text, 0)


class CosmosPredict2Pipeline(BasePipeline):
    name = 'cosmos_predict2'
    # Part of the dataset_v2 cache fingerprints. Bump it when a code change alters what gets cached (latents or text
    # embeddings), so existing caches are recomputed.
    cache_version = 1
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = [
        'Block',
        'TransformerBlock',  # LLM adapter
    ]
    # llm_adapter.embed is an nn.Embedding and excluded automatically.
    matrix_optimizer_exclude = ['x_embedder', 't_embedder', 'final_layer', 'llm_adapter.out_proj']

    def __init__(self, config):
        self.config = config
        self.model_config = self.config['model']
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.cache_text_embeddings = self.model_config.get('cache_text_embeddings', True)
        self.multiscale_loss_weight = self.model_config.get('multiscale_loss_weight', None)

        # The VAE and text encoder are loaded lazily, on first access of self.vae / self.text_encoder. Training from
        # cached latents and text embeddings never touches them, which lets tests run without any weight files.
        self._vae = None
        self._text_encoder = None

        self.is_generic_llm = False
        self.t5_tokenizer = T5TokenizerFast(
            vocab_file='configs/t5_old/spiece.model',
            tokenizer_file='configs/t5_old/tokenizer.json',
        )

        if 't5_path' in self.model_config:
            self.tokenizer = self.t5_tokenizer
        elif 'llm_path' in self.model_config:
            llm_path = self.model_config['llm_path']
            if os.path.isdir(llm_path):
                # generic Transformers LLM
                self.tokenizer = AutoTokenizer.from_pretrained(llm_path, local_files_only=True)
            else:
                # assume Qwen3-0.6b (Anima)
                self.tokenizer = AutoTokenizer.from_pretrained('configs/qwen3_06b', local_files_only=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.is_generic_llm = True
            # text encoder is different from Cosmos, use a different cache dir
            self.name = 'anima'
        else:
            raise RuntimeError('Missing text encoder path')

        # Test-only (see AGENTS.md): build every component with seeded random weights instead of loading files.
        # t5_path / llm_path still select the variant; no path is opened. Sub-tables give the init_random_* kwargs.
        self.random_init = self.model_config.get('random_init', None)
        if self.random_init is not None:
            # Never mix random-weight latents/embeddings into a real cache.
            self.name += '_random_init'

    def _random_init_rng(self, component):
        # A fixed seed per component, so every rank and process builds identical weights, whatever the call order.
        offset = ['diffusion_model', 'vae', 'text_encoder'].index(component)
        return seeded_cpu_rng(self.random_init.get('seed', 0) * 3 + offset)

    @property
    def vae(self):
        if self._vae is None:
            if self.random_init is not None:
                with self._random_init_rng('vae'):
                    self.init_random_vae(**self.random_init.get('vae', {}))
            else:
                self._vae = self._make_vae(self.model_config['vae_path'])
        return self._vae

    def _make_vae(self, vae_pth, **vae_kwargs):
        # This isn't a nn.Module.
        vae = WanVAE(
            vae_pth=vae_pth,
            device='cpu',
            dtype=self.model_config['dtype'],
            **vae_kwargs,
        )
        # These need to be on the device the VAE will be moved to during caching.
        vae.mean = vae.mean.to('cuda')
        vae.std = vae.std.to('cuda')
        vae.scale = [vae.mean, 1.0 / vae.std]
        return vae

    def init_random_vae(self, **vae_kwargs):
        """Randomly initialized VAE, in place of loading vae_path. For tests.

        vae_kwargs override the WanVAE_ / Qwen2DVAE architecture, e.g. dim to make it small, or vae_2d=True for
        Qwen2DVAE. z_dim stays 16.
        """
        self._vae = self._make_vae(None, **vae_kwargs)

    @property
    def text_encoder(self):
        if self._text_encoder is None:
            if self.random_init is not None:
                with self._random_init_rng('text_encoder'):
                    self.init_random_text_encoder(**self.random_init.get('text_encoder', {}))
            else:
                self._text_encoder = self._load_text_encoder().requires_grad_(False)
        return self._text_encoder

    def init_random_text_encoder(self, **config_overrides):
        """Randomly initialized text encoder of the type the config selects, in place of loading t5_path / llm_path. For tests.

        config_overrides update the bundled T5 / Qwen3-0.6B transformers config, e.g. to make it tiny. The output
        hidden size (T5 d_model, Qwen3 hidden_size) is the text embedding dim the diffusion model must accept.
        """
        if 't5_path' in self.model_config:
            config_dict, _ = transformers.T5Config.get_config_dict('configs/t5_old/config.json')
            text_encoder = T5EncoderModel(transformers.T5Config(**{**config_dict, **config_overrides}))
        else:
            if os.path.isdir(self.model_config['llm_path']):
                raise NotImplementedError('random init is only implemented for the Qwen3-0.6B (Anima) text encoder')
            config_dict, _ = transformers.Qwen3Config.get_config_dict('configs/qwen3_06b')
            llm_config = transformers.Qwen3Config(**{**config_dict, **config_overrides})
            text_encoder = transformers.Qwen3ForCausalLM(llm_config).model
            text_encoder.config.use_cache = False
        self._text_encoder = text_encoder.to(self.model_config['dtype']).eval().requires_grad_(False)

    def _load_text_encoder(self):
        dtype = self.model_config['dtype']
        if 't5_path' in self.model_config:
            t5_state_dict = load_state_dict(self.model_config['t5_path'])
            if self.model_config.get('text_encoder_nf4', False):
                quantization_config = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=dtype,
                )
            else:
                quantization_config = None
            text_encoder = T5EncoderModel.from_pretrained(
                None,
                config='configs/t5_old/config.json',
                state_dict=t5_state_dict,
                torch_dtype='auto',
                local_files_only=True,
                quantization_config=quantization_config,
            )
            if quantization_config is None and self.model_config.get('text_encoder_fp8', False):
                for name, p in text_encoder.named_parameters():
                    if p.ndim == 2 and not ('shared' in name or 'relative_attention_bias' in name):
                        p.data = p.data.to(torch.float8_e4m3fn)
            return text_encoder
        else:
            llm_path = self.model_config['llm_path']
            if os.path.isdir(llm_path):
                # generic Transformers LLM
                text_encoder = AutoModelForCausalLM.from_pretrained(llm_path, dtype=dtype, local_files_only=True)
            else:
                # assume Qwen3-0.6b (Anima)
                llm_config = transformers.Qwen3Config.from_pretrained('configs/qwen3_06b', local_files_only=True)
                with init_empty_weights():
                    text_encoder = transformers.Qwen3ForCausalLM(llm_config)
                for key, tensor in iterate_safetensors(llm_path):
                    set_module_tensor_to_device(text_encoder, key, device='cpu', dtype=dtype, value=tensor)
            text_encoder = text_encoder.model
            text_encoder.config.use_cache = False
            return text_encoder

    def load_diffusion_model(self):
        if self.random_init is not None:
            with self._random_init_rng('diffusion_model'):
                self.init_random_diffusion_model(**self.random_init['diffusion_model'])
            return

        dtype = self.model_config['dtype']

        state_dict = load_state_dict(self.model_config['transformer_path'])
        new_state_dict = {}
        for k, v in state_dict.items():
            # Remove prefixes
            k = re.sub(r'^net\.', '', k)  # Cosmos2 original
            k = re.sub(r'^model\.diffusion_model\.', '', k)  # native ComfyUI
            new_state_dict[k] = v
        state_dict = new_state_dict

        dit_config = get_dit_config(state_dict)

        if 'llm_adapter_path' in self.model_config:
            self.use_llm_adapter = True
            dit_config['use_llm_adapter'] = True
            llm_adapter_state_dict = {
                k: v.to(dtype)
                for k, v in load_state_dict(self.model_config['llm_adapter_path']).items()
            }
        elif 'llm_adapter.out_proj.weight' in state_dict:
            self.use_llm_adapter = True
            dit_config['use_llm_adapter'] = True
            llm_adapter_state_dict = None  # llm_adapter gets loaded as part of the DiT
        else:
            self.use_llm_adapter = False
            llm_adapter_state_dict = None

        self._build_transformer(dit_config, state_dict, llm_adapter_state_dict)

    def init_random_diffusion_model(self, *, model_channels, num_blocks, num_heads, crossattn_emb_channels, llm_adapter_config=None):
        """Randomly initialized transformer of the given size, in place of load_diffusion_model(). For tests.

        The LLM adapter is included if the text encoder is an LLM (Anima), like the real checkpoints.
        llm_adapter_config overrides LLMAdapter kwargs; target_dim must equal crossattn_emb_channels.
        """
        self.use_llm_adapter = self.is_generic_llm
        dit_config = make_dit_config(
            in_channels=16,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            crossattn_emb_channels=crossattn_emb_channels,
            llm_adapter_config=llm_adapter_config,
        )
        dit_config['use_llm_adapter'] = self.use_llm_adapter
        self._build_transformer(dit_config)

    def _build_transformer(self, dit_config, state_dict=None, llm_adapter_state_dict=None):
        """Build the transformer from state_dict, or with random init if state_dict is None."""
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)

        if state_dict is None:
            transformer = MiniTrainDIT(**dit_config)
            for name, p in transformer.named_parameters():
                p.data = p.data.to(_param_dtype(name, p, dtype, transformer_dtype))
        else:
            with init_empty_weights():
                transformer = MiniTrainDIT(**dit_config)
                for name, p in transformer.named_parameters():
                    if name not in state_dict:
                        continue
                    set_module_tensor_to_device(transformer, name, device='cpu', dtype=_param_dtype(name, p, dtype, transformer_dtype), value=state_dict[name])

            if llm_adapter_state_dict is not None:
                llm_adapter = transformer.llm_adapter
                for name, p in llm_adapter.named_parameters():
                    set_module_tensor_to_device(llm_adapter, name, device='cpu', dtype=_param_dtype(name, p, dtype, transformer_dtype), value=llm_adapter_state_dict[name])

        self.transformer = transformer
        self.transformer.train()
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    def get_vae(self):
        return self.vae.model

    def get_text_encoders(self):
        if self.cache_text_embeddings:
            return [self.text_encoder]
        else:
            return []

    def save_adapter(self, save_dir, peft_state_dict):
        self.peft_config.save_pretrained(save_dir)
        # ComfyUI format.
        peft_state_dict = {'diffusion_model.'+k: v for k, v in peft_state_dict.items()}
        safetensors.torch.save_file(peft_state_dict, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})

    def save_model(self, save_dir, state_dict):
        state_dict = {'net.'+k: v for k, v in state_dict.items()}
        safetensors.torch.save_file(state_dict, save_dir / 'model.safetensors', metadata={'format': 'pt'})

    def _vae_encode(self, tensor):
        """tensor: float [B, 3, F, H, W] in [0, 1]."""
        p = next(self.vae.model.parameters())
        tensor = tensor.to(p.device, p.dtype)
        latents = vae_encode(tensor, self.vae)
        return {'latents': latents}

    def _encode_text(self, captions):
        batch_encoding = _tokenize(self.tokenizer, captions)
        t5_batch_encoding = _tokenize(self.t5_tokenizer, captions)
        encoded_text = _compute_text_embeddings(self.text_encoder, batch_encoding.input_ids, batch_encoding.attention_mask)
        return {'prompt_embeds': encoded_text, 'attn_mask': batch_encoding.attention_mask, 't5_input_ids': t5_batch_encoding.input_ids, 't5_attn_mask': t5_batch_encoding.attention_mask}

    # dataset_v2 (docs/design_docs/dataset_v2_design_doc.md §10). The spec's callables are methods of this object,
    # which is pickled into the caching processes; the VAE and text encoder load lazily, so it holds no weights then.

    def get_dataset_spec(self):
        if 't5_path' in self.model_config:
            te_name, te_path_key = 't5', 't5_path'
        else:
            te_name, te_path_key = 'llm', 'llm_path'
        latent_fp = self._cache_fingerprint(
            'vae', self.model_config['vae_path'] if self.random_init is None else None,
            round=self.pixels_round_to_multiple,
        )
        te_fp = self._cache_fingerprint(
            'text_encoder', self.model_config[te_path_key] if self.random_init is None else None,
            text_encoder=te_name,
            text_encoder_nf4=self.model_config.get('text_encoder_nf4', False),
            text_encoder_fp8=self.model_config.get('text_encoder_fp8', False),
        )
        text_encoder = TextEncoderSpec(
            name=te_name,
            fingerprint=te_fp,
            load=self._load_text_encoder_to,
            unload=self._unload_text_encoder,
            encode=self._encode_text_batch,
            cached=self.cache_text_embeddings,
        )
        # Image-only: latents always have 1 frame, even though the VAE is Wan's video VAE.
        return DatasetSpec(
            model_name=self.name,
            latent_fingerprint=latent_fp,
            encode_latents=self._encode_latents,
            load_vae=self._load_vae_to,
            unload_vae=self._unload_vae,
            round_w=self.pixels_round_to_multiple,
            round_h=self.pixels_round_to_multiple,
            supports_video=False,
            text_encoders=[text_encoder],
        )

    def __getstate__(self):
        # Only pickled for the caching processes, which never train: leave out the offloader (holds a queue).
        state = self.__dict__.copy()
        state.pop('offloader', None)
        return state

    def _cache_fingerprint(self, component, weights_path, **options):
        """Everything that determines a component's cached outputs. Not the transformer, adapter or training settings."""
        fp = {
            'model': self.name,
            'component': component,
            'cache_version': self.cache_version,
            'dtype': str(self.model_config['dtype']),
            'weights': weights_path,
            **options,
        }
        if self.random_init is not None:
            fp['random_init'] = {'seed': self.random_init.get('seed', 0), 'config': self.random_init.get(component, {})}
        return json.dumps(fp, sort_keys=True)

    def _load_vae_to(self, device):
        vae = self.vae
        vae.model.to(device)
        vae.mean = vae.mean.to(device)
        vae.std = vae.std.to(device)
        vae.scale = [vae.mean, 1.0 / vae.std]

    def _unload_vae(self):
        self._vae = None

    def _encode_latents(self, batch: LatentEncodeBatch):
        # uint8 [B, 3, 1, H, W] -> float in [0, 1].
        return self._vae_encode(batch.pixels.float() / 255)

    def _load_text_encoder_to(self, device):
        self.text_encoder.to(device)

    def _unload_text_encoder(self):
        self._text_encoder = None

    def _encode_text_batch(self, batch: TextEncodeBatch):
        return self._encode_text(batch.captions)

    # Note to myself / future readers:
    # The timestep sampling, input construction, and loss function have a different formulation here than how Nvidia does it
    # in the official code. It wasn't obvious at first, but if you work through the math you will see the this model is just
    # a standard rectified flow model, the same as Flux, SD3, Lumina 2, etc. The ONLY difference is that in the way Nvidia
    # formulated it, you end up with an effective loss weighting of t**2 + (1-t)**2. This is a quadratic that is 1 at the endpoints
    # t=0 and t=1, and 0.5 at t=0.5. So, the middle timesteps are downweighted slightly. I left out this weighting because I don't
    # see any justification or point to doing it. As such, everything here aligns with the other rectified flow models.
    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents']
        mask = inputs['mask']

        if self.cache_text_embeddings:
            src_tokens, attn_mask, t5_input_ids, t5_attn_mask = (
                inputs['prompt_embeds'], inputs['attn_mask'], inputs['t5_input_ids'], inputs['t5_attn_mask'],
            )
        else:
            captions = inputs['caption']
            batch_encoding = _tokenize(self.tokenizer, captions)
            t5_batch_encoding = _tokenize(self.t5_tokenizer, captions)
            src_tokens, attn_mask, t5_input_ids, t5_attn_mask = (
                batch_encoding.input_ids, batch_encoding.attention_mask,
                t5_batch_encoding.input_ids, t5_batch_encoding.attention_mask,
            )

        # Trim trailing padding on CPU so the text encoder, LLM adapter, and cross-attention K/V projections
        # skip all-pad positions. TransformerLayer accounts for the omitted zero tokens in cross-attention.
        if attn_mask.shape[1] == TEXT_SEQ_LEN:
            src_len = _trimmed_seq_len(attn_mask)
            if src_len < TEXT_SEQ_LEN:
                src_tokens = src_tokens[:, :src_len]
                attn_mask = attn_mask[:, :src_len]
        if t5_attn_mask.shape[1] == TEXT_SEQ_LEN:
            tgt_len = _trimmed_seq_len(t5_attn_mask)
            if tgt_len < TEXT_SEQ_LEN:
                t5_input_ids = t5_input_ids[:, :tgt_len]
                t5_attn_mask = t5_attn_mask[:, :tgt_len]
        prompt_embeds_or_batch_encoding = (src_tokens, attn_mask, t5_input_ids, t5_attn_mask)

        if isinstance(latents, list):
            # Images of different sizes (aspect-ratio bucketing off).
            sizes = torch.tensor([[x.shape[-2] // PATCH_SIZE, x.shape[-1] // PATCH_SIZE] for x in latents])
            if mask is not None:
                mask = to_strips([resize_mask(m.unsqueeze(0), x.shape[-2:]).squeeze(0) for m, x in zip(mask, latents)])
            latents = to_strips(latents).float()
            token_counts = sizes.prod(dim=1).tolist()
        else:
            sizes = None
            latents = latents.float()
            h, w = latents.shape[-2:]
            if mask is not None:
                mask = resize_mask(mask, (h, w))
            token_counts = [(h // PATCH_SIZE) * (w // PATCH_SIZE)] * len(latents)
        bs = len(latents)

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
            get_mu = get_lin_function(y1=0.5, y2=1.15)
            t = torch.cat([time_shift(get_mu(n), 1.0, t_i) for n, t_i in zip(token_counts, t.split(1), strict=True)])

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        noisy_latents = (1 - t_expanded)*latents + t_expanded*noise
        target = noise - latents
        t = t.view(-1, 1)

        features = (noisy_latents, t, *prompt_embeds_or_batch_encoding)
        if sizes is None:
            return features, (target, mask)
        return (*features, sizes), (target, sizes, mask)

    def to_layers(self):
        transformer = self.transformer
        text_encoder = None if self.cache_text_embeddings else self.text_encoder
        layers = [
            InitialLayer(transformer, text_encoder, self.is_generic_llm),
            LLMAdapterLayer(transformer.llm_adapter if self.use_llm_adapter else None),
        ]
        for i, block in enumerate(transformer.blocks):
            layers.append(
                TransformerLayer(
                    block,
                    i,
                    self.offloader,
                    transformer.pos_embedder,
                )
            )
        layers.append(FinalLayer(transformer))
        return layers

    def enable_block_swap(self, blocks_to_swap):
        transformer = self.transformer
        blocks = transformer.blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        transformer.blocks = None
        transformer.to('cuda')
        transformer.blocks = blocks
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

    def get_param_groups(self, parameters):
        base_params, self_attn_params, cross_attn_params, mlp_params, mod_params, llm_adapter_params = [], [], [], [], [], []
        for p in parameters:
            name = p.original_name
            if 'llm_adapter' in name:
                llm_adapter_params.append(p)
            elif '.self_attn' in name:
                self_attn_params.append(p)
            elif '.cross_attn' in name:
                cross_attn_params.append(p)
            elif '.mlp' in name:
                mlp_params.append(p)
            elif '.adaln_modulation' in name:
                mod_params.append(p)
            else:
                base_params.append(p)

        base_lr = self.config['optimizer'].get('lr', None)
        self_attn_lr = self.model_config.get('self_attn_lr', base_lr)
        cross_attn_lr = self.model_config.get('cross_attn_lr', base_lr)
        mlp_lr = self.model_config.get('mlp_lr', base_lr)
        mod_lr = self.model_config.get('mod_lr', base_lr)
        llm_adapter_lr = self.model_config.get('llm_adapter_lr', base_lr)

        if is_main_process():
            print(f'Using base_lr={base_lr}, self_attn_lr={self_attn_lr}, cross_attn_lr={cross_attn_lr}, mlp_lr={mlp_lr}, mod_lr={mod_lr}, llm_adapter_lr={llm_adapter_lr}')
            print(f'Num base params: {len(base_params)}')
            print(f'Num self_attn params: {len(self_attn_params)}')
            print(f'Num cross_attn params: {len(cross_attn_params)}')
            print(f'Num mlp params: {len(mlp_params)}')
            print(f'Num mod params: {len(mod_params)}')
            print(f'Num llm_adapter params: {len(llm_adapter_params)}')

        param_groups = []
        for lr, params in [(base_lr, base_params), (self_attn_lr, self_attn_params), (cross_attn_lr, cross_attn_params), (mlp_lr, mlp_params), (mod_lr, mod_params), (llm_adapter_lr, llm_adapter_params)]:
            if lr == 0:
                for p in params:
                    p.requires_grad_(False)
            elif len(params) > 0:
                param_groups.append({'params': params, 'lr': lr})

        return param_groups

    def get_loss_fn(self):
        def loss_fn(output, label):
            # target, output and mask are [B, C, 1, H, W], or strips (see to_strips) if there are sizes.
            target, *sizes, mask = label
            with torch.autocast('cuda', enabled=False):
                output = output.to(torch.float32)
                target = target.to(output.device, torch.float32)
                bs = len(target)
                max_tokens = target[0, 0].numel() // PATCH_SIZE**2
                if sizes:
                    tokens = sizes[0].to(output.device).prod(dim=1)
                    column = torch.arange(target.shape[-1], device=output.device)
                    is_image = column < PATCH_SIZE * tokens.view(-1, 1, 1, 1, 1)
                    output = torch.where(is_image, output, target)   # no loss on padding
                else:
                    tokens = torch.full((bs,), max_tokens, device=output.device)

                def mean_per_image(x):
                    # Padding is zero in x, and doesn't count toward the mean.
                    return x.flatten(1).mean(dim=1) * (max_tokens / tokens)

                if 'huber_delta' in self.config:
                    loss = F.huber_loss(output, target, reduction='none', delta=self.config['huber_delta'])
                elif 'smooth_l1_beta' in self.config:
                    loss = F.smooth_l1_loss(output, target, reduction='none', beta=self.config['smooth_l1_beta'])
                else:
                    loss = F.mse_loss(output, target, reduction='none')
                # empty tensor means no masking
                if mask.numel() > 0:
                    mask = mask.to(output.device, torch.float32)
                    loss *= mask
                loss = mean_per_image(loss)

                if self.multiscale_loss_weight:
                    # Averages each patch, so this is the same for strips.
                    output = F.avg_pool2d(output.squeeze(2), PATCH_SIZE)
                    target = F.avg_pool2d(target.squeeze(2), PATCH_SIZE)
                    downscaled_loss = mean_per_image(F.mse_loss(output, target, reduction='none'))
                    side_length = tokens.sqrt() * PATCH_SIZE * 8
                    weight = self.multiscale_loss_weight * (side_length >= MULTISCALE_LOSS_THRESHOLD)
                    loss = (loss + weight * downscaled_loss) / (1 + weight)

                # Each image counts the same, whatever its size.
                return loss.mean()
        return loss_fn


@torch.compiler.disable
def _enable_grad(tensor):
    # Setting requires_grad_() on a returned tensor inside a compiled frame causes a graph break that skips
    # compiling the whole InitialLayer (including the text encoder when cache_text_embeddings=false).
    return tensor.requires_grad_(True)


class InitialLayer(nn.Module):
    def __init__(self, model, text_encoder, is_generic_llm):
        super().__init__()
        self.x_embedder = model.x_embedder
        if model.extra_per_block_abs_pos_emb:
            self.extra_pos_embedder = model.extra_pos_embedder
        self.t_embedder = model.t_embedder
        self.t_embedding_norm = model.t_embedding_norm
        self.text_encoder = text_encoder
        self.concat_padding_mask = model.concat_padding_mask
        self.is_generic_llm = is_generic_llm

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        # sizes: only with differently sized images, see to_strips.
        x_B_C_T_H_W, timesteps_B_T, *prompt_embeds_or_batch_encoding = inputs[:6]
        sizes = inputs[6:]

        if torch.is_floating_point(prompt_embeds_or_batch_encoding[0]):
            crossattn_emb, attn_mask, t5_input_ids, t5_attn_mask = prompt_embeds_or_batch_encoding
        else:
            with torch.no_grad():
                input_ids, attn_mask, t5_input_ids, t5_attn_mask = prompt_embeds_or_batch_encoding
                crossattn_emb = _compute_text_embeddings(self.text_encoder, input_ids, attn_mask, is_generic_llm=self.is_generic_llm)

        if self.concat_padding_mask:
            padding_mask = torch.zeros(
                x_B_C_T_H_W.shape[0], 1, x_B_C_T_H_W.shape[2], x_B_C_T_H_W.shape[3], x_B_C_T_H_W.shape[4],
                dtype=x_B_C_T_H_W.dtype, device=x_B_C_T_H_W.device,
            )
            x_B_C_T_H_W = torch.cat([x_B_C_T_H_W, padding_mask], dim=1)
        x_B_T_H_W_D = self.x_embedder(x_B_C_T_H_W)

        if timesteps_B_T.ndim == 1:
            timesteps_B_T = timesteps_B_T.unsqueeze(1)
        t_embedding_B_T_D, adaln_lora_B_T_3D = self.t_embedder(timesteps_B_T)
        t_embedding_B_T_D = self.t_embedding_norm(t_embedding_B_T_D)

        # Nothing before this is trained, but with activation checkpointing the inputs require grad. Without the detach,
        # every step would backpropagate through the whole LLM adapter, even if it's frozen.
        crossattn_emb = crossattn_emb.detach()

        x_B_T_H_W_D, *outputs = make_contiguous(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, t5_input_ids, attn_mask, t5_attn_mask, adaln_lora_B_T_3D, *sizes)
        # Reentrant activation checkpointing only gives a layer gradients if an input of it requires grad.
        return (_enable_grad(x_B_T_H_W_D), *outputs)


class LLMAdapterLayer(nn.Module):
    def __init__(self, llm_adapter):
        super().__init__()
        self.llm_adapter = llm_adapter

    def compile(self, *args, **kwargs):
        # The adapter's blocks are identical, so compile one graph for all of them. Compiling the whole layer inlines
        # them into one large graph, which takes much longer.
        if self.llm_adapter is not None:
            for block in self.llm_adapter.blocks:
                block.compile(*args, **kwargs)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, t5_input_ids, attn_mask, t5_attn_mask, adaln_lora_B_T_3D, *sizes = inputs

        if self.llm_adapter is not None:
            crossattn_emb = self.llm_adapter(
                source_hidden_states=crossattn_emb,
                target_input_ids=t5_input_ids,
                target_attention_mask=t5_attn_mask,
                source_attention_mask=attn_mask,
            )
            crossattn_emb = torch.where(t5_attn_mask.bool().unsqueeze(-1), crossattn_emb, 0)

        return make_contiguous(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, adaln_lora_B_T_3D, *sizes)


class TransformerLayer(nn.Module):
    def __init__(self, block, block_idx, offloader, pos_embedder):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader
        # Each block computes the RoPE itself, so it isn't sent between pipeline stages or backpropagated into.
        self.pos_embedder = pos_embedder

    def compile(self, *args, **kwargs):
        # Compile only what is the same for every block, so that all blocks share one compiled graph. With block swapping,
        # compiling this layer's forward() would recompile for every block_idx until the recompile limit, after which the
        # remaining blocks silently run uncompiled. Compiling below the block's __call__ also leaves out the offloader's
        # backward hooks, which would break the graph.
        self.block.forward = torch.compile(MethodType(type(self.block).forward, self.block), *args, **kwargs)
        self.get_rope = torch.compile(self.get_rope, *args, **kwargs)

    def get_rope(self, x_B_T_H_W_D, sizes):
        """RoPE (cos, sin), and the length of each sequence if sizes isn't None."""
        _, T, H, W, _ = x_B_T_H_W_D.shape
        token_idx = torch.arange(T * H * W, device=x_B_T_H_W_D.device).unsqueeze(0)
        if sizes is not None:
            # Strips (see to_strips). Positions past an image's last patch are padding, and never used.
            heights, widths = sizes.split(1, dim=1)
            t_idx, h_idx, w_idx = torch.zeros_like(token_idx).expand(len(widths), -1), token_idx // widths, token_idx % widths
            seq_lens = (heights * widths).squeeze(1)
        else:
            t_idx, h_idx, w_idx = token_idx // (H * W), token_idx // W % H, token_idx % W
            seq_lens = None
        return self.pos_embedder.get_cos_sin(t_idx, h_idx, w_idx, x_B_T_H_W_D.dtype), seq_lens

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, adaln_lora_B_T_3D, *sizes = inputs

        self.offloader.wait_for_block(self.block_idx)
        rope_cos_sin, seq_lens = self.get_rope(x_B_T_H_W_D, sizes[0] if sizes else None)
        x_B_T_H_W_D = self.block(
            x_B_T_H_W_D,
            t_embedding_B_T_D,
            crossattn_emb,
            adaln_lora_B_T_3D=adaln_lora_B_T_3D,
            rope_cos_sin=rope_cos_sin,
            crossattn_full_len=TEXT_SEQ_LEN,
            seq_lens=seq_lens,
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, adaln_lora_B_T_3D, *sizes)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x_B_T_H_W_D, t_embedding_B_T_D, crossattn_emb, adaln_lora_B_T_3D, *sizes = inputs
        x_B_T_H_W_O = self.final_layer(x_B_T_H_W_D, t_embedding_B_T_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        net_output_B_C_T_H_W = self.unpatchify(x_B_T_H_W_O)
        return net_output_B_C_T_H_W
