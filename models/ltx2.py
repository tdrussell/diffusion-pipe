import json
import os
from functools import partial
from typing import Tuple
import math
from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F
import safetensors

from models.base import (
    CommonPipeline, ComfyPipeline, make_contiguous, ModelWrapper, patch_comfy_vae,
    randomize_parameters, _load_comfy_text_encoder,
)
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift, is_main_process, one_at_a_time
from utils.offloading import ModelOffloader
import comfy.ldm.common_dit
import comfy.latent_formats
import comfy.model_management
import comfy.sd
import comfy.supported_models
import comfy.text_encoders.lt
import comfy.utils
from comfy.ldm.lightricks.av_model import CompressedTimestep, BasicAVTransformerBlock
from comfy.ldm.lightricks.model import LTXBaseModel, LTXRopeType, LTXVModel

# The LTX-2.3 transformer config, from the metadata of ltx-2.3-22b-dev.safetensors (ComfyUI reads it from there). For
# init_random_diffusion_model.
LTX23_TRANSFORMER_CONFIG = {
    'activation_fn': 'gelu-approximate', 'attention_bias': True, 'attention_head_dim': 128, 'attention_type': 'default',
    'caption_channels': 3840, 'cross_attention_dim': 4096, 'double_self_attention': False, 'dropout': 0.0,
    'in_channels': 128, 'norm_elementwise_affine': False, 'norm_eps': 1e-06, 'norm_num_groups': 32,
    'num_attention_heads': 32, 'num_embeds_ada_norm': 1000, 'num_layers': 48, 'num_vector_embeds': None,
    'only_cross_attention': False, 'cross_attention_norm': True, 'out_channels': 128, 'upcast_attention': False,
    'use_linear_projection': False, 'qk_norm': 'rms_norm', 'standardization_norm': 'rms_norm',
    'positional_embedding_type': 'rope', 'positional_embedding_theta': 10000.0,
    'positional_embedding_max_pos': [20, 2048, 2048], 'timestep_scale_multiplier': 1000,
    'av_ca_timestep_scale_multiplier': 1000.0, 'causal_temporal_positioning': True, 'audio_num_attention_heads': 32,
    'audio_attention_head_dim': 64, 'use_audio_video_cross_attention': True, 'share_ff': False,
    'audio_out_channels': 128, 'audio_cross_attention_dim': 2048, 'audio_positional_embedding_max_pos': [20],
    'av_cross_ada_norm': True, 'use_embeddings_connector': True, 'connector_attention_head_dim': 128,
    'connector_num_attention_heads': 32, 'connector_num_layers': 8, 'connector_positional_embedding_max_pos': [4096],
    'connector_num_learnable_registers': 128, 'connector_norm_output': True, 'use_middle_indices_grid': True,
    'apply_gated_attention': True, 'connector_apply_gated_attention': True, 'caption_projection_first_linear': False,
    'caption_projection_second_linear': False, 'caption_proj_input_norm': False,
    'connector_learnable_registers_std': 1, 'caption_proj_before_connector': True,
    'audio_connector_attention_head_dim': 64, 'audio_connector_num_attention_heads': 32, 'cross_attention_adaln': True,
    'text_encoder_norm_type': 'per_token_rms', 'rope_type': 'split', 'frequencies_precision': 'float64',
}

# The LTX-2.3 video VAE config, from the same metadata. For init_random_vae.
LTX23_VAE_CONFIG = {
    '_class_name': 'CausalVideoAutoencoder', 'dims': 3, 'in_channels': 3, 'out_channels': 3, 'latent_channels': 128,
    'encoder_blocks': [['res_x', {'num_layers': 4}], ['compress_space_res', {'multiplier': 2}],
                       ['res_x', {'num_layers': 6}], ['compress_time_res', {'multiplier': 2}],
                       ['res_x', {'num_layers': 4}], ['compress_all_res', {'multiplier': 2}],
                       ['res_x', {'num_layers': 2}], ['compress_all_res', {'multiplier': 1}],
                       ['res_x', {'num_layers': 2}]],
    'decoder_blocks': [['res_x', {'num_layers': 4}], ['compress_space', {'multiplier': 2}],
                       ['res_x', {'num_layers': 6}], ['compress_time', {'multiplier': 2}],
                       ['res_x', {'num_layers': 4}], ['compress_all', {'multiplier': 1}],
                       ['res_x', {'num_layers': 2}], ['compress_all', {'multiplier': 2}],
                       ['res_x', {'num_layers': 2}]],
    'scaling_factor': 1.0, 'norm_layer': 'pixel_norm', 'patch_size': 4, 'latent_log_var': 'uniform',
    'use_quant_conv': False, 'causal_decoder': False, 'timestep_conditioning': False,
    'normalize_latent_channels': False, 'encoder_base_channels': 128, 'decoder_base_channels': 128,
    'spatial_padding_mode': 'zeros',
}

# Modules of the transformer blocks that only the audio stream uses. Training is video only (no audio latents), so
# they never get gradients: LoRA leaves them out.
AUDIO_BLOCK_MODULES = ('audio_attn1', 'audio_attn2', 'audio_ff', 'audio_to_video_attn', 'video_to_audio_attn')

# Patch this to handle attention_mask, and also return attention_mask.
def encode_token_weights(self, token_weight_pairs):
    token_weight_pairs = token_weight_pairs["gemma3_12b"]

    out, pooled, extra = self.gemma3_12b.encode_token_weights(token_weight_pairs)
    out_device = out.device
    if comfy.model_management.should_use_bf16(self.execution_device):
        out = out.to(device=self.execution_device, dtype=torch.bfloat16)

    attention_mask = extra["attention_mask"]
    bool_mask = attention_mask.bool().unsqueeze(1).unsqueeze(-1)
    out = torch.where(bool_mask, out, torch.zeros_like(out))

    assert self.text_projection_type == "dual_linear"
    out = self.text_embedding_projection(out)
    extra = {"unprocessed_ltxav_embeds": True, "attention_mask": attention_mask}

    return out.to(device=out_device, dtype=torch.float), pooled, extra

comfy.text_encoders.lt.LTXAVTEModel.encode_token_weights = encode_token_weights


# patch to remove in-place operations (doesn't work with training)
def forward(
    self, x: Tuple[torch.Tensor, torch.Tensor], v_context=None, a_context=None, attention_mask=None, v_timestep=None, a_timestep=None,
    v_pe=None, a_pe=None, v_cross_pe=None, a_cross_pe=None, v_cross_scale_shift_timestep=None, a_cross_scale_shift_timestep=None,
    v_cross_gate_timestep=None, a_cross_gate_timestep=None, transformer_options=None, self_attention_mask=None,
    v_prompt_timestep=None, a_prompt_timestep=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    run_vx = transformer_options.get("run_vx", True)
    run_ax = transformer_options.get("run_ax", True)

    vx, ax = x
    run_ax = run_ax and ax.numel() > 0
    run_a2v = run_vx and transformer_options.get("a2v_cross_attn", True) and ax.numel() > 0
    run_v2a = run_ax and transformer_options.get("v2a_cross_attn", True)

    # video
    if run_vx:
        # video self-attention
        vshift_msa, vscale_msa = (self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(0, 2)))
        norm_vx = comfy.ldm.common_dit.rms_norm(vx) * (1 + vscale_msa) + vshift_msa
        del vshift_msa, vscale_msa
        attn1_out = self.attn1(norm_vx, pe=v_pe, mask=self_attention_mask, transformer_options=transformer_options)
        del norm_vx
        # video cross-attention
        vgate_msa = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(2, 3))[0]
        vx = vx + attn1_out * vgate_msa
        del vgate_msa, attn1_out
        vx = vx + self._apply_text_cross_attention(
            vx, v_context, self.attn2, self.scale_shift_table,
            getattr(self, 'prompt_scale_shift_table', None),
            v_timestep, v_prompt_timestep, attention_mask, transformer_options
        )

    # audio
    if run_ax:
        # audio self-attention
        ashift_msa, ascale_msa = (self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(0, 2)))
        norm_ax = comfy.ldm.common_dit.rms_norm(ax) * (1 + ascale_msa) + ashift_msa
        del ashift_msa, ascale_msa
        attn1_out = self.audio_attn1(norm_ax, pe=a_pe, transformer_options=transformer_options)
        del norm_ax
        # audio cross-attention
        agate_msa = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(2, 3))[0]
        ax = ax + attn1_out * agate_msa
        del agate_msa, attn1_out
        ax = ax + self._apply_text_cross_attention(
            ax, a_context, self.audio_attn2, self.audio_scale_shift_table,
            getattr(self, 'audio_prompt_scale_shift_table', None),
            a_timestep, a_prompt_timestep, attention_mask, transformer_options
        )


    # video - audio cross attention.
    if run_a2v or run_v2a:
        vx_norm3 = comfy.ldm.common_dit.rms_norm(vx)
        ax_norm3 = comfy.ldm.common_dit.rms_norm(ax)

        # audio to video cross attention
        if run_a2v:
            scale_ca_audio_hidden_states_a2v, shift_ca_audio_hidden_states_a2v = self.get_ada_values(
                self.scale_shift_table_a2v_ca_audio[:4, :], ax.shape[0], a_cross_scale_shift_timestep)[:2]
            scale_ca_video_hidden_states_a2v_v, shift_ca_video_hidden_states_a2v_v = self.get_ada_values(
                self.scale_shift_table_a2v_ca_video[:4, :], vx.shape[0], v_cross_scale_shift_timestep)[:2]

            vx_scaled = vx_norm3 * (1 + scale_ca_video_hidden_states_a2v_v) + shift_ca_video_hidden_states_a2v_v
            ax_scaled = ax_norm3 * (1 + scale_ca_audio_hidden_states_a2v) + shift_ca_audio_hidden_states_a2v
            del scale_ca_video_hidden_states_a2v_v, shift_ca_video_hidden_states_a2v_v, scale_ca_audio_hidden_states_a2v, shift_ca_audio_hidden_states_a2v

            a2v_out = self.audio_to_video_attn(vx_scaled, context=ax_scaled, pe=v_cross_pe, k_pe=a_cross_pe, transformer_options=transformer_options)
            del vx_scaled, ax_scaled

            gate_out_a2v = self.get_ada_values(self.scale_shift_table_a2v_ca_video[4:, :], vx.shape[0], v_cross_gate_timestep)[0]
            vx = vx + a2v_out * gate_out_a2v
            del gate_out_a2v, a2v_out

        # video to audio cross attention
        if run_v2a:
            scale_ca_audio_hidden_states_v2a, shift_ca_audio_hidden_states_v2a = self.get_ada_values(
                self.scale_shift_table_a2v_ca_audio[:4, :], ax.shape[0], a_cross_scale_shift_timestep)[2:4]
            scale_ca_video_hidden_states_v2a, shift_ca_video_hidden_states_v2a = self.get_ada_values(
                self.scale_shift_table_a2v_ca_video[:4, :], vx.shape[0], v_cross_scale_shift_timestep)[2:4]

            ax_scaled = ax_norm3 * (1 + scale_ca_audio_hidden_states_v2a) + shift_ca_audio_hidden_states_v2a
            vx_scaled = vx_norm3 * (1 + scale_ca_video_hidden_states_v2a) + shift_ca_video_hidden_states_v2a
            del scale_ca_video_hidden_states_v2a, shift_ca_video_hidden_states_v2a, scale_ca_audio_hidden_states_v2a, shift_ca_audio_hidden_states_v2a

            v2a_out = self.video_to_audio_attn(ax_scaled, context=vx_scaled, pe=a_cross_pe, k_pe=v_cross_pe, transformer_options=transformer_options)
            del ax_scaled, vx_scaled

            gate_out_v2a = self.get_ada_values(self.scale_shift_table_a2v_ca_audio[4:, :], ax.shape[0], a_cross_gate_timestep)[0]
            ax = ax + v2a_out * gate_out_v2a
            del gate_out_v2a, v2a_out

        del vx_norm3, ax_norm3

    # video feedforward
    if run_vx:
        vshift_mlp, vscale_mlp = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(3, 5))
        vx_scaled = comfy.ldm.common_dit.rms_norm(vx) * (1 + vscale_mlp) + vshift_mlp
        del vshift_mlp, vscale_mlp

        ff_out = self.ff(vx_scaled)
        del vx_scaled

        vgate_mlp = self.get_ada_values(self.scale_shift_table, vx.shape[0], v_timestep, slice(5, 6))[0]
        vx = vx + ff_out * vgate_mlp
        del vgate_mlp, ff_out

    # audio feedforward
    if run_ax:
        ashift_mlp, ascale_mlp = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(3, 5))
        ax_scaled = comfy.ldm.common_dit.rms_norm(ax) * (1 + ascale_mlp) + ashift_mlp
        del ashift_mlp, ascale_mlp

        ff_out = self.audio_ff(ax_scaled)
        del ax_scaled

        agate_mlp = self.get_ada_values(self.audio_scale_shift_table, ax.shape[0], a_timestep, slice(5, 6))[0]
        ax = ax + ff_out * agate_mlp
        del agate_mlp, ff_out

    return vx, ax

BasicAVTransformerBlock.forward = forward



def _load_vae(checkpoint_path):
    # The video VAE is in the diffusion model's checkpoint, its config in the checkpoint's metadata.
    vae_sd = {}
    with safetensors.safe_open(checkpoint_path, framework='pt', device='cpu') as f:
        metadata = f.metadata()
        for key in f.keys():
            if key.startswith('vae.'):
                vae_sd[key.removeprefix('vae.')] = f.get_tensor(key)
    assert len(vae_sd) > 0, f'no VAE weights (vae.*) in {checkpoint_path}'
    vae = comfy.sd.VAE(sd=vae_sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    patch_comfy_vae(vae)
    return vae


def select_text(embeds, masks):
    """The cached text embeddings are padded to the longest caption of the batch they were encoded in, at the start
    (the Gemma tokenizer pads on the left). Take each caption's tokens and pad them at the end to the longest of this
    batch. Returns embeddings [B, L, D] and lengths [B]."""
    items = [e[m.bool().to(e.device)] for e, m in zip(embeds, masks)]
    max_length = max(len(e) for e in items)
    padded = torch.stack([F.pad(e, (0, 0, 0, max_length - len(e))) for e in items])
    lengths = torch.tensor([len(e) for e in items], dtype=torch.int64)
    return padded, lengths


class LTX2Pipeline(ComfyPipeline):
    name = 'ltx2'
    framerate = 24  # TODO: configurable
    round_frames = 8
    pixels_round_to_multiple = 32
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['BasicAVTransformerBlock']
    matrix_optimizer_exclude = [
        'patchify_proj', 'audio_patchify_proj', 'proj_out', 'audio_proj_out',
        'scale_shift_table', 'audio_scale_shift_table',
        'adaln_single', 'prompt_adaln_single', 'audio_adaln_single', 'audio_prompt_adaln_single',
        'av_ca_video_scale_shift_adaln_single', 'av_ca_a2v_gate_adaln_single',
        'av_ca_audio_scale_shift_adaln_single', 'av_ca_v2a_gate_adaln_single',
        'video_embeddings_connector.learnable_registers', 'audio_embeddings_connector.learnable_registers',
    ]
    # TODO: first 2 and last 2 layers like in fp8 checkpoint?
    keep_in_high_precision = [
        'audio_embeddings_connector',
        'video_embeddings_connector',
        'adaln_single',
        'audio_adaln_single',
        'audio_patchify_proj',
        'audio_proj_out',
        'audio_prompt_adaln_single',
        'audio_scale_shift_table',
        'av_ca_a2v_gate_adaln_single',
        'av_ca_audio_scale_shift_adaln_single',
        'av_ca_v2a_gate_adaln_single',
        'av_ca_video_scale_shift_adaln_single',
        'patchify_proj',
        'proj_out',
        'prompt_adaln_single',
        'scale_shift_table',
    ]

    def __init__(self, config):
        # Not ComfyPipeline.__init__: the VAE and the text projection are in the diffusion model's checkpoint. Nothing
        # loads here (the pipeline is pickled into the dataset caching processes).
        CommonPipeline.__init__(self)
        self.config = config
        self.model_config = self.config['model']
        self.dtype = self.model_config['dtype']
        self.latent_format = comfy.latent_formats.LTXAV()
        checkpoint = self.model_config['diffusion_model']
        self.vae = ModelWrapper(partial(_load_vae, checkpoint))
        # Gemma, and the text projection from the checkpoint.
        self.text_encoders = [ModelWrapper(partial(
            _load_comfy_text_encoder, [self.model_config['text_encoder'], checkpoint], comfy.sd.CLIPType.LTXV))]
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)

    def load_diffusion_model(self):
        # Model is so big, it's easy to OOM while loading with multiple GPUs.
        with one_at_a_time():
            rank = int(os.environ['LOCAL_RANK'])
            print(f'Loading model on rank {rank}')
            out = comfy.sd.load_checkpoint_guess_config(self.model_config['diffusion_model'], output_vae=False,
                                                        output_clip=False, disable_dynamic=True)
            self._setup_diffusion_model(out[0])

    def _setup_diffusion_model(self, model_patcher):
        dtype = self.model_config['dtype']
        for adapter_path in self.model_config.get('merge_adapters', []):
            if is_main_process():
                print(f'Merging adapter {adapter_path}')
            sd = comfy.utils.load_torch_file(adapter_path, safe_load=True)
            model_patcher, _ = comfy.sd.load_lora_for_models(model_patcher, None, sd, 1.0, 0.0)
            del sd

        model_patcher.set_model_compute_dtype(dtype)
        with torch.no_grad():
            model_patcher.patch_model()
        self.diffusion_model = model_patcher.model.diffusion_model
        del model_patcher

        # By full parameter name (ComfyPipeline.dequantize matches names relative to the parent module).
        diffusion_model_dtype = self.model_config.get('diffusion_model_dtype', dtype)
        for name, p in self.diffusion_model.named_parameters():
            if any(keyword in name for keyword in self.keep_in_high_precision) or p.ndim == 1:
                continue
            p.data = p.data.to(diffusion_model_dtype)

        self.diffusion_model.train()
        for name, p in self.diffusion_model.named_parameters():
            p.original_name = name
            p.requires_grad_(True)

    def get_target_modules(self, target_model):
        return [name for name in super().get_target_modules(target_model)
                if not any(f'.{m}.' in name for m in AUDIO_BLOCK_MODULES)]

    # ---------------------------------------------------------------- caching

    def num_text_encoders(self):
        return 1

    def get_call_text_encoder_fn(self, text_encoder):
        # ComfyUI's Gemma tokenizer pads every caption (on the left, masked) to at least 1024 tokens; the shared function
        # would cache that padding. Pad to the batch's longest caption instead: the caption's own tokens come out the
        # same (the padding is masked, and the position offset doesn't matter to RoPE).
        fn = super().get_call_text_encoder_fn(text_encoder)

        def call(captions, is_video):
            tokenizer = getattr(text_encoder.tokenizer, text_encoder.tokenizer.clip)
            min_length = tokenizer.min_length
            tokenizer.min_length = 1
            try:
                return fn(captions, is_video)
            finally:
                tokenizer.min_length = min_length

        return call

    def cache_fingerprint_options(self, component):
        if component == 'vae':
            return {'weights': self.model_config['diffusion_model']}
        return {'weights': [self.model_config['text_encoder'], self.model_config['diffusion_model']]}

    # ---------------------------------------------------------------- training

    def to_layers(self):
        diffusion_model = self.diffusion_model
        split_mode = diffusion_model.split_positional_embedding == LTXRopeType.SPLIT
        layers = [InitialLayer(diffusion_model, self.framerate)]
        num_blocks = len(diffusion_model.transformer_blocks)
        for i, block in enumerate(diffusion_model.transformer_blocks):
            layers.append(TransformerLayer(block, i, self.offloader, split_mode, is_last=(i == num_blocks - 1)))
        layers.append(FinalLayer(diffusion_model))
        return layers

    def prepare_inputs(self, inputs, timestep_quantile=None):
        self.check_same_size_latents(inputs)
        latents = inputs['latents'].float()
        text_embeds, text_lengths = select_text(inputs['text_embeds_0'], inputs['attention_mask_0'])
        mask = inputs['mask']

        bs, c, f, h, w = latents.shape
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

        return (noisy_latents, t, text_embeds, text_lengths), (target, mask)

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

    def init_random_diffusion_model(self, **overrides):
        """overrides change LTX23_TRANSFORMER_CONFIG, e.g. num_layers, num_attention_heads, attention_head_dim,
        cross_attention_dim (= heads x head dim), the audio_* and connector_* sizes (the connectors' heads x head dim
        must equal the video and audio cross-attention dims)."""
        unet_config = {'image_model': 'ltxav', **LTX23_TRANSFORMER_CONFIG, 'use_keyframes_abs_pos_embedding': False,
                       **overrides}
        self._init_random_diffusion_model(comfy.supported_models.LTXAV(unet_config))

    @staticmethod
    def random_vae_state_dict_and_metadata(**overrides):
        """Random weights of a video VAE with LTX23_VAE_CONFIG changed by overrides (e.g. encoder_base_channels,
        encoder_blocks; the compression factors are in the block types), and the metadata comfy.sd.VAE reads its
        config from."""
        import comfy.ldm.lightricks.vae.causal_video_autoencoder as cva
        config = {**LTX23_VAE_CONFIG, **overrides}
        vae = cva.VideoVAE(config=config)
        randomize_parameters(vae)
        # per_channel_statistics: mean 0, std 1 (randomize_parameters leaves buffers alone).
        for name, b in vae.named_buffers():
            if 'std' in name:
                b.fill_(1)
            elif 'mean' in name:
                b.zero_()
        return vae.state_dict(), {'config': json.dumps({'vae': config})}

    def init_random_vae(self, **overrides):
        state_dict, metadata = self.random_vae_state_dict_and_metadata(**overrides)
        vae = comfy.sd.VAE(sd=state_dict, metadata=metadata)
        vae.throw_exception_if_invalid()
        patch_comfy_vae(vae)
        self.vae.set_model(vae)

    def init_random_text_encoder(self, spiece_model, video_dim, audio_dim, **config_overrides):
        """Gemma 3 with the LTX-2.3 text projection (dual_linear: video_dim and audio_dim, the diffusion model's
        cross-attention dims). config_overrides change comfy.text_encoders.llama.Gemma3_12B_Config (e.g. hidden_size,
        num_hidden_layers; its vision tower stays full size: ComfyUI fixes it). spiece_model: a SentencePiece model
        file, which load_clip takes from the weight file."""
        with open(spiece_model, 'rb') as f:
            tokenizer_data = {'spiece_model': f.read()}
        clip_class = comfy.text_encoders.lt.ltxav_te(
            dtype_llama=torch.bfloat16, text_projection_type='dual_linear', video_projection_dim=video_dim,
            audio_projection_dim=audio_dim, video_projection_bias=True, audio_projection_bias=True)
        self._init_random_text_encoder(0, clip_class, comfy.text_encoders.lt.LTXAVGemmaTokenizer,
                                       # LTX-2's Gemma model has no model_name, so it reads its overrides from the
                                       # key with an empty name.
                                       {'_model_config': config_overrides}, tokenizer_data=tokenizer_data)


def connector_forward(connector, hidden_states, lengths):
    """ComfyUI's Embeddings1DConnector.forward on a batch of captions of different lengths. ComfyUI encodes one caption,
    without padding: its tokens, then the connector's learnable registers up to 1024 tokens (or the caption's
    length, if longer), all attended. Here each caption gets the registers after its own tokens, so it gets what it
    gets alone. Returns the hidden states and the attention mask over them ([B, L] bool, or None if all attended:
    always, unless captions over 1024 tokens are in a batch with shorter ones, or the connector has no registers)."""
    max_length = int(lengths.max())
    mask = None
    if connector.num_learnable_registers:
        total = max(1024, max_length)
        num_registers_duplications = math.ceil(total / connector.num_learnable_registers)
        learnable_registers = torch.tile(connector.learnable_registers.to(hidden_states), (num_registers_duplications, 1))
        rows = []
        for x, length in zip(hidden_states, lengths.tolist()):
            alone = max(1024, length)
            rows.append(torch.cat([x[:length], learnable_registers[length:total]], dim=0))
            if alone < total:
                mask = torch.ones((len(lengths), total), dtype=torch.bool, device=hidden_states.device) if mask is None else mask
                mask[len(rows) - 1, alone:] = False
        hidden_states = torch.stack(rows, dim=0)
    else:
        mask = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None, :] < lengths.to(hidden_states.device)[:, None]

    indices_grid = torch.arange(hidden_states.shape[1], dtype=torch.float32, device=hidden_states.device)
    indices_grid = indices_grid[None, None, :].repeat(hidden_states.shape[0], 1, 1)
    freqs_cis = connector.precompute_freqs_cis(indices_grid, out_dtype=hidden_states.dtype)

    attn_mask = None if mask is None else mask[:, None, None, :]
    for block in connector.transformer_1d_blocks:
        hidden_states = block(hidden_states, attention_mask=attn_mask, pe=freqs_cis)

    hidden_states = comfy.ldm.common_dit.rms_norm(hidden_states)
    return hidden_states, mask


# Video only: the layers pass (vx, v_context, text_mask, v_timestep, v_freqs, v_prompt_timestep, v_embedded_timestep,
# orig_shape). text_mask is an empty tensor when every text token is attended (as at inference, where there is no
# mask); v_prompt_timestep is empty for models without prompt modulation. The last block passes only what the final
# layer uses.

# The diffusion model's top-level modules and parameters, by the layer that holds them (so that full fine-tuning
# trains and saves all of them). The audio ones are unused (video-only training).
INITIAL_LAYER_MEMBERS = (
    'patchify_proj', 'adaln_single', 'prompt_adaln_single', 'caption_projection', 'video_embeddings_connector',
    'audio_patchify_proj', 'audio_adaln_single', 'audio_prompt_adaln_single', 'audio_caption_projection',
    'audio_embeddings_connector', 'av_ca_video_scale_shift_adaln_single', 'av_ca_a2v_gate_adaln_single',
    'av_ca_audio_scale_shift_adaln_single', 'av_ca_v2a_gate_adaln_single',
)
FINAL_LAYER_MEMBERS = ('scale_shift_table', 'norm_out', 'proj_out', 'audio_scale_shift_table', 'audio_norm_out',
                       'audio_proj_out')


def _register_members(layer, model, names):
    for name in names:
        member = getattr(model, name, None)
        if isinstance(member, (nn.Module, nn.Parameter)):
            setattr(layer, name, member)


class InitialLayer(nn.Module):
    def __init__(self, model, framerate):
        super().__init__()
        _register_members(self, model, INITIAL_LAYER_MEMBERS)
        self.framerate = framerate
        self.model = [model]

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable()
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        vx, timestep, context, text_lengths = inputs
        model = self.model[0]
        batch_size = vx.shape[0]
        input_dtype = vx.dtype

        # The text: the video part of the projected Gemma output, through the video connector (ComfyUI's
        # preprocess_text_embeds and _prepare_context, for the video stream).
        if context.shape[-1] == model.cross_attention_dim + model.audio_cross_attention_dim:
            context = context[:, :, :model.cross_attention_dim]
        if model.caption_proj_before_connector:
            context = model.caption_projection(context)
        v_context, text_mask = connector_forward(model.video_embeddings_connector, context, text_lengths)
        if not model.caption_proj_before_connector:
            v_context = model.caption_projection(v_context)
        v_context = v_context.view(batch_size, -1, model.inner_dim)

        # The video latents (LTXVModel's input processing; the audio-video model's adds an empty audio stream).
        vx, pixel_coords, additional_args = LTXVModel._process_input(model, vx, None, None)
        orig_shape = additional_args['orig_shape']

        # Timesteps: as ComfyUI's audio-video model computes them, without the audio stream's.
        (v_timestep, _, _, v_prompt_timestep, _), (v_embedded_timestep, _), _ = model._prepare_timestep(
            timestep, batch_size, input_dtype, orig_shape=orig_shape, has_spatial_mask=False)
        v_timestep = v_timestep.expand() if isinstance(v_timestep, CompressedTimestep) else v_timestep
        if isinstance(v_embedded_timestep, CompressedTimestep):
            v_embedded_timestep = v_embedded_timestep.expand()
        if v_prompt_timestep is None:
            v_prompt_timestep = torch.empty(0, device=vx.device)

        v_freqs, _ = LTXBaseModel._prepare_positional_embeddings(model, pixel_coords, self.framerate, input_dtype)

        text_mask = torch.empty(0, dtype=torch.int64, device=vx.device) if text_mask is None else text_mask.long()
        outputs = make_contiguous(vx, v_context, text_mask, v_timestep, v_freqs, v_prompt_timestep,
                                  v_embedded_timestep, torch.tensor(orig_shape, device=vx.device))
        for item in outputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        return outputs


class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader, split_mode, is_last=False):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader
        self.split_mode = split_mode
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        vx, v_context, text_mask, v_timestep, v_freqs, v_prompt_timestep, v_embedded_timestep, orig_shape = inputs

        if text_mask.numel() > 0:
            # ComfyUI's _prepare_attention_mask: additive, [B, 1, 1, L].
            attention_mask = (text_mask - 1).to(vx.dtype).reshape(text_mask.shape[0], 1, -1, text_mask.shape[-1]) * torch.finfo(vx.dtype).max
        else:
            attention_mask = None

        self.offloader.wait_for_block(self.block_idx)
        vx, _ = self.layer(
            (vx, vx.new_empty(0)),   # no audio stream
            v_context=v_context,
            attention_mask=attention_mask,
            v_timestep=v_timestep,
            v_pe=(v_freqs, self.split_mode),
            self_attention_mask=None,
            v_prompt_timestep=v_prompt_timestep if v_prompt_timestep.numel() > 0 else None,
            transformer_options={},
        )
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            return make_contiguous(vx, v_embedded_timestep, orig_shape)
        return make_contiguous(vx, v_context, text_mask, v_timestep, v_freqs, v_prompt_timestep, v_embedded_timestep,
                               orig_shape)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        _register_members(self, model, FINAL_LAYER_MEMBERS)
        self.model = [model]

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable()
    def forward(self, inputs):
        vx, v_embedded_timestep, orig_shape = inputs
        return LTXVModel._process_output(self.model[0], vx, v_embedded_timestep, None, orig_shape=orig_shape.tolist())
