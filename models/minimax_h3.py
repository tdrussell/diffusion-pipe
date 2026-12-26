"""MiniMax H3 (audio + video) and MiniMax-H3-Image, on ComfyUI's model code. Text-to-video (with audio) and
text-to-image training only: no first/last-frame or reference conditioning.

ComfyUI's model runs one sample at a time: a packed [S, hidden] sequence [text | audio | video] (no audio for the
image model). The layers here run the model's own modules batched, [B, S, hidden], each sample packed as ComfyUI packs
it alone: its own caption tokens (no padding), its audio if it has any, then the video, at the positions ComfyUI gives
them. Samples are padded at the end to the batch's longest sequence, and the padding is masked as attention keys.
"""
from dataclasses import replace
from functools import partial
import os

from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn
import torch.nn.functional as F
import comfy_kitchen

from models.base import ComfyPipeline, make_contiguous, ModelWrapper, randomize_parameters, _load_comfy_vae
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift, one_at_a_time
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.model_management
import comfy.sd
import comfy.supported_models
import comfy.utils
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.minimax.model import PackedLayout, time_shift_sigma, pdd_grid, patchify_video, rope_rotation_table
import comfy.text_encoders.minimax
import comfy.text_encoders.qwen3vl

FRAMERATE = 24  # fixed for this model
AUDIO_SAMPLE_RATE = 32000
# The VAE encodes 17-frame clips into 5 latent frames each and drops the last 3 latent frames of the video. Its encoder
# is causal, so a video of 17k + 5 frames gives 5k + 2 latent frames that use every frame; one frame gives one latent.
CLIP_FRAMES = 17
FRAMES_REMAINDER = 5
AUDIO_CHANNELS = 32   # audio latent channels; audio latents are [32, 2 (stereo), T]

# adaLN rows of the packed sequence (ComfyUI: timestep index * 3 + modality tag, tags video 0, text 1, audio 2), with
# timestep 0 the video's (text follows it) and timestep 1 the audio's.
ROW_VIDEO, ROW_TEXT, ROW_AUDIO = 0, 1, 5


class MinimaxVAEs:
    """The video VAE and the optional audio VAE, loaded together."""
    def __init__(self, video, audio=None):
        self.video = video
        self.audio = audio


def _load_vaes(vae_path, audio_vae_path):
    audio = None
    if audio_vae_path:
        audio = comfy.sd.VAE(sd=comfy.utils.load_torch_file(audio_vae_path))
        audio.throw_exception_if_invalid()
    return MinimaxVAEs(_load_comfy_vae(vae_path), audio)


def select_text(embeds, masks):
    """Each caption's tokens (by its mask), padded at the end to the longest: (padded [B, L, D], lengths int64 [B])."""
    items = [e[m.to(e.device).bool()] for e, m in zip(embeds, masks)]
    lengths = torch.tensor([len(x) for x in items], dtype=torch.int64)
    max_len = int(lengths.max())
    padded = torch.stack([F.pad(x, (0, 0, 0, max_len - len(x))) for x in items])
    return padded, lengths


def pdd_head_weights(sigmas, grid, n):
    """(B, n) weights of a PDD checkpoint's n stacked output heads for single training sigmas: head 0 (the full head),
    plus the offset head of the grid interval containing sigma (ostris' rule, from AI-Toolkit).

    Head k is distilled for the sampling step from grid[k] to grid[k + 1], so a sigma inside that interval is on the
    stretch of trajectory head k covers. ComfyUI picks heads differently: a step from sigma to sigma_next takes the
    heads between the grid points nearest each. The two agree where ComfyUI samples the turbo model, at its grid: its
    1000-entry sigma table puts those steps a hair above the grid points (0.8002 for 0.8), where this rule would take
    the previous interval's head, but it trains head k up to grid[k] from below, and the model is smooth in sigma.
    They differ for sigmas far from the grid, which ComfyUI only reaches with other schedules. Keep this rule:
    training adapters for MiniMax-H3-Image were trained with it, on continuous sigmas."""
    weights = torch.zeros(len(sigmas), n)
    weights[:, 0] = 1
    for i, sigma in enumerate(sigmas):
        k = 0
        for j in range(n):
            # tolerance: a float32 sigma on a grid point belongs to the interval starting there
            if grid[j] >= sigma - 1e-5:
                k = j
        if k >= 1:
            weights[i, k] = 1
    return weights


def _fp32_linear(linear, x):
    """The layers the checkpoint keeps in float32 (patch projections, time embedder, output heads, the curve-form adaLN),
    computed in float32 as ComfyUI computes them, not in autocast's bfloat16."""
    weight = linear.weight.to(torch.float32)
    bias = None if linear.bias is None else linear.bias.to(torch.float32)
    with torch.autocast('cuda', enabled=False):
        return F.linear(x.to(torch.float32), weight, bias)


def _adaln(proj, t_emb):
    """An AdalnProj per sample: t_emb [B, M, t_dim] -> expand tensors of [B, M * modalities, hidden], rows as
    ComfyUI's (timestep index * modalities + tag)."""
    x = F.silu(t_emb) if proj.apply_silu else t_emb
    if proj.linear.weight.dtype == torch.float32:   # curve form: ComfyUI computes it in float32
        x = _fp32_linear(proj.linear, x)
    else:
        x = proj.linear(x)
    x = x.view(x.shape[0], x.shape[1] * proj.modalities, proj.expand * proj.hidden)
    return x.chunk(proj.expand, dim=-1)


def _segments(bounds, seq_len):
    """One sample's adaLN segments (start, stop, row): text, audio, video, then the padding (any row: unused)."""
    text_end, audio_end, video_end = bounds
    segments = [(0, text_end, ROW_TEXT), (text_end, audio_end, ROW_AUDIO), (audio_end, video_end, ROW_VIDEO),
                (video_end, seq_len, ROW_VIDEO)]
    # TODO: I saw it hitting recompile limits with this as the last reason
    return [s for s in segments if s[1] > s[0]]


def _per_segment(x, bounds, fn):
    """fn(x piece, sample index or slice, row) on each segment of each sample, concatenated back to x's shape."""
    seq_len = x.shape[1]
    if all(b == bounds[0] for b in bounds):
        return torch.cat([fn(x[:, a:b], slice(None), row) for a, b, row in _segments(bounds[0], seq_len)], dim=1)
    return torch.stack([
        torch.cat([fn(x[i, a:b], i, row) for a, b, row in _segments(bounds[i], seq_len)])
        for i in range(len(bounds))
    ])


def _vec(vecs, i, row, dtype):
    # [B, rows, hidden] -> the row's vector for sample i (an index) or every sample (a slice), broadcastable to a piece
    v = vecs[i, row].to(dtype)
    return v[:, None] if isinstance(i, slice) else v


def _modulate(x, shift, scale, bounds):
    return _per_segment(x, bounds, lambda p, i, row: p * (1 + _vec(scale, i, row, p.dtype)) + _vec(shift, i, row, p.dtype))


def _gate(x, gate, other, bounds):
    # x + other * gate (ComfyUI adds in place, which autograd can't)
    gated = _per_segment(other, bounds, lambda p, i, row: p * _vec(gate, i, row, p.dtype))
    return x + gated


def attention(attn, x, rope, mask):
    """ComfyUI's MiniMax H3 Attention, batched [B, S, hidden], with an optional key mask [B, 1, 1, S] (bool)."""
    b, s = x.shape[:2]
    q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
    q = q.view(b, s, attn.heads, attn.head_dim)
    k = k.view(b, s, attn.heads, attn.head_dim)
    v = v.view(b, s, attn.heads, attn.head_dim)
    if rope is not None:
        # Per-head RMSNorm and partial split-half RoPE. models/base.py points this at comfy-kitchen's PyTorch version,
        # which has a backward.
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        q, k = comfy_kitchen.rms_rope_split_half(q, k, rope, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rope.shape[-3] * 2)
    else:
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    q = AttentionTensorContainer(q.to(v.dtype).transpose(1, 2))
    k = AttentionTensorContainer(k.to(v.dtype).transpose(1, 2))
    v = AttentionTensorContainer(v.transpose(1, 2))
    out = optimized_attention(q, k, v, attn.heads, mask=mask, skip_reshape=True)
    return attn.out_proj(out)


def block_forward(block, x, t_emb, bounds, rope, mask):
    """ComfyUI's DiTBlock, batched; bounds: per sample (text end, audio end, video end)."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _adaln(block.adaln_proj, t_emb)
    h = _modulate(block.norm1(x), shift_msa, scale_msa, bounds)
    x = _gate(x, gate_msa, attention(block.attn, h, rope, mask), bounds)
    h = _modulate(block.norm2(x), shift_mlp, scale_mlp, bounds)
    return _gate(x, gate_mlp, block.mlp(h), bounds)


_comfy_dit_block_forward = comfy.ldm.minimax.model.DiTBlock.forward


def _dit_block_forward(self, *args, batched=False, **kwargs):
    """block(..., batched=True) runs block_forward. Training calls blocks through their __call__ rather than calling
    block_forward on them directly, so that module hooks fire: block swapping moves blocks back to the GPU in backward
    from full backward hooks on them. Anything else gets ComfyUI's forward."""
    if batched:
        return block_forward(self, *args, **kwargs)
    return _comfy_dit_block_forward(self, *args, **kwargs)

comfy.ldm.minimax.model.DiTBlock.forward = _dit_block_forward


def token_refiner_forward(refiner, x, mask):
    """ComfyUI's TokenRefiner, batched, with a key mask for the captions' padding."""
    for block in refiner.blocks:
        x = x + attention(block.attn, block.norm1(x), None, mask)
        x = x + block.mlp(block.norm2(x))
    return refiner.final_norm(x)


def _key_mask(lengths, seq_len, device):
    """[B, 1, 1, seq_len] bool, True for each sample's first `lengths` positions; None if no sample has padding."""
    if all(n == seq_len for n in lengths):
        return None
    positions = torch.arange(seq_len, device=device)
    return (positions[None] < torch.tensor(lengths, device=device)[:, None])[:, None, None, :]


def _empty_if_none(x, device):
    # On the GPU: pipeline parallelism sends it to the next stage.
    return torch.empty(0, dtype=torch.bool, device=device) if x is None else x


class MinimaxH3Pipeline(ComfyPipeline):
    name = 'minimax_h3'
    checkpointable_layers = ['InitialLayer', 'TransformerLayer']
    adapter_target_modules = ['DiTBlock', 'RefinerBlock']
    matrix_optimizer_exclude = ['video_patch_proj', 'audio_patch_proj', 'condition_proj', 'time_embedder', 'final_layer']
    keep_in_high_precision = ['time_embedder', 'audio_patch_proj', 'condition_proj', 'final_layer', 'rope.inv_freq', 'token_refiner', 'video_patch_proj', 'adaln_t_table']
    framerate = FRAMERATE
    round_frames = CLIP_FRAMES
    pixels_round_to_multiple = 32   # 16x VAE, 2x2 patches

    def __init__(self, config):
        # Not ComfyPipeline.__init__: the VAE is the video and (optional) audio VAE together.
        super(ComfyPipeline, self).__init__()
        self.config = config
        self.model_config = self.config['model']
        self.dtype = self.model_config['dtype']
        self.latent_format = comfy.latent_formats.MiniMaxH3Video()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.vae = ModelWrapper(partial(_load_vaes, self.model_config['vae'], self.model_config.get('audio_vae')))
        self.text_encoders = []
        for te_config in self.model_config['text_encoders']:
            paths = te_config.get('paths', te_config.get('path'))
            if isinstance(paths, str):
                paths = [paths]
            self.text_encoders.append(ModelWrapper(partial(_load_comfy_text_encoder, paths)))

        self.cfg = self.model_config.get('cfg', 1.0)
        if self.cfg > 1:
            # The unconditional branch runs without grad, but tensors passed between pipeline stages must get one.
            assert self.config.get('pipeline_stages', 1) == 1, 'CFG training requires pipeline_stages=1'
        # CFG-augmented training needs the empty caption's text embeddings (utils/dataloader.py adds them).
        self.uses_uncond_text = self.cfg > 1

    @property
    def audio_sample_rate(self):
        return AUDIO_SAMPLE_RATE if self.model_config.get('audio_vae') else None

    def load_diffusion_model(self):
        # Model is so big, it's easy to OOM while loading with multiple GPUs.
        with one_at_a_time():
            rank = int(os.environ.get('LOCAL_RANK', 0))
            print(f'Loading model on rank {rank}')
            super().load_diffusion_model()

    # Override to exclude adaln, since full and pruned model have different sizes. Makes LoRA compatible with both.
    def get_target_modules(self, target_model):
        target_modules = set()
        for name, module in target_model.named_modules():
            if module.__class__.__name__ not in self.adapter_target_modules:
                continue
            for full_submodule_name, submodule in module.named_modules(prefix=name):
                if 'adaln' in full_submodule_name:
                    continue
                if isinstance(submodule, nn.Linear):
                    target_modules.add(full_submodule_name)
        return list(target_modules)

    # ------------------------------------------------------------ dataset

    def get_dataset_spec(self):
        spec = super().get_dataset_spec()
        latent_options = {'round': self.pixels_round_to_multiple, 'framerate': self.framerate,
                          'round_frames': self.round_frames, 'frames_remainder': FRAMES_REMAINDER,
                          'audio_sample_rate': self.audio_sample_rate}
        return replace(spec, latent_fingerprint=self.dataset_cache_fingerprint('vae', **latent_options),
                       frames_remainder=FRAMES_REMAINDER, audio_sample_rate=self.audio_sample_rate)

    def cache_fingerprint_options(self, component):
        if component == 'vae':
            return {'weights': self.model_config['vae'], 'audio_weights': self.model_config.get('audio_vae')}
        return super().cache_fingerprint_options(component)

    def _spec_encode_latents(self, batch):
        # uint8 [B, 3, F, H, W] -> float [0, 1], as ComfyUI's VAE takes them.
        return self.get_call_vae_fn(self.get_vae())(batch.pixels.float() / 255, batch.audio)

    def get_call_vae_fn(self, vae):
        def fn(pixels, audio=None):
            # pixels [B, 3, F, H, W] in [0, 1]. Not cast to bfloat16 first: the VAE works in float16 or float32.
            if audio is None:
                audio = [None] * len(pixels)
            latents = vae.video.encode(pixels.to('cuda').movedim(1, -1))
            out = {'latents': self.latent_format.process_in(latents)}
            if vae.audio is not None:
                audio_latents = []
                for a in audio:
                    if a is not None:
                        a = a.reshape(-1, a.shape[-1])   # [C, S]
                        # To the nearest whole number of latent frames (40 per second; 800 samples): F video frames get
                        # round(F * 5 / 3) audio latent frames, as many as ComfyUI generates for F frames. (ComfyUI's
                        # VAE wrapper would crop to whole frames, the audio VAE itself pads.)
                        hop = vae.audio.downscale_ratio
                        n = max(1, round(a.shape[-1] / hop)) * hop
                        a = F.pad(a[:, :n], (0, max(0, n - a.shape[-1])))
                        a = vae.audio.encode(a[None].movedim(1, -1))[0]   # [32, 2, T]
                    audio_latents.append(a)
                out['audio_latents'] = audio_latents
            return out
        return fn

    def get_call_text_encoder_fn(self, text_encoder):
        encode = super().get_call_text_encoder_fn(text_encoder)

        def fn(captions, is_video):
            # ComfyUI's MiniMax text encoder returns no attention mask. It pads at the end and its language model is
            # causal, so the captions' tokens are as when encoded alone; the mask marks them.
            out = encode(captions, is_video)
            lengths = [len(next(v for k, v in text_encoder.tokenize(c).items() if k != 'keep_vision')[0]) for c in captions]
            mask = torch.zeros(out['text_embeds_0'].shape[:2], dtype=torch.int64, device=out['text_embeds_0'].device)
            for i, n in enumerate(lengths):
                mask[i, :n] = 1
            out['attention_mask_0'] = mask
            return out
        return fn

    # ------------------------------------------------------------ training

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        n = len(diffusion_model.blocks)
        for i, block in enumerate(diffusion_model.blocks):
            layers.append(TransformerLayer(block, i, self.offloader, is_last=i == n - 1))
        layers.append(FinalLayer(diffusion_model, self.cfg))
        return layers

    def _sample_t(self, bs, f, h, w, device, timestep_quantile):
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
            t = torch.sigmoid(t * self.model_config.get('sigmoid_scale', 1.0))
        shift = self.model_config.get('shift', None)
        if f == 1:
            shift = self.model_config.get('image_shift', shift)
        if shift:
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)
        return t

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        mask = inputs['mask']
        bs, c, f, h, w = latents.shape
        device = latents.device

        # Audio latents [32, 2, T] per item, None for images and videos without audio. Videos in a batch share a frame
        # count, so their audio has the same length.
        audio_list = inputs.get('audio_latents')
        if audio_list is None:
            audio_list = [None] * bs
        audio_list = [None if a is None else a.reshape(AUDIO_CHANNELS, 2, -1).float() for a in audio_list]
        present = [a for a in audio_list if a is not None]
        audio_t = present[0].shape[-1] if present else 0
        assert all(a.shape[-1] == audio_t for a in present), [a.shape for a in present]
        audio_latents = torch.stack([a if a is not None else latents.new_zeros(AUDIO_CHANNELS, 2, audio_t) for a in audio_list])
        audio_weight = torch.tensor([float(a is not None) for a in audio_list], device=device)

        text_embeds, text_lengths = select_text(inputs['text_embeds_0'], inputs['attention_mask_0'])

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)

        t = self._sample_t(bs, f, h, w, device, timestep_quantile)
        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        # The audio runs on its own schedule, mapped from the video's in closed form (as ComfyUI's model does).
        dm = self.diffusion_model
        audio_noise = torch.randn_like(audio_latents)
        audio_t_expanded = time_shift_sigma(t, dm.sigma_shift_video, dm.sigma_shift_audio).view(-1, 1, 1, 1)
        noisy_audio_latents = (1 - audio_t_expanded) * audio_latents + audio_t_expanded * audio_noise
        audio_target = audio_noise - audio_latents

        unconds = ()
        if self.cfg > 1:
            # The empty caption's record, added by utils/dataloader.py (uses_uncond_text).
            uncond = inputs['uncond_text']
            embeds, lengths = select_text([uncond['text_embeds_0']], [uncond['attention_mask_0']])
            unconds = (embeds.expand(bs, -1, -1), lengths.expand(bs))

        features = (noisy_latents, noisy_audio_latents, audio_weight > 0, t, text_embeds, text_lengths, *unconds)
        return features, (target, audio_target, audio_weight, mask)

    def get_loss_fn(self):
        @torch.autocast('cuda', enabled=False)
        def single_loss(output, target):
            output = output.to(torch.float32)
            target = target.to(output.device, torch.float32)
            if 'huber_delta' in self.config:
                return F.huber_loss(output, target, reduction='none', delta=self.config['huber_delta'])
            elif 'smooth_l1_beta' in self.config:
                return F.smooth_l1_loss(output, target, reduction='none', beta=self.config['smooth_l1_beta'])
            return F.mse_loss(output, target, reduction='none')

        def loss_fn(outputs, label):
            output, audio_output = outputs
            target, audio_target, audio_weight, mask = label
            video_loss = single_loss(output, target)
            # empty tensor means no masking
            if mask is not None and mask.numel() > 0:
                video_loss = video_loss * mask.to(video_loss.device, torch.float32)
            audio_weight = audio_weight.to(video_loss.device, torch.float32)
            audio_loss = single_loss(audio_output, audio_target) * audio_weight.view(-1, 1, 1, 1)
            # Each element counts the same, video or audio. Samples without audio count none.
            video_elements = video_loss.numel()
            audio_elements = audio_weight.sum() * audio_loss[0].numel()
            return (video_loss.sum() + audio_loss.sum()) / (video_elements + audio_elements)
        return loss_fn

    # ------------------------------------------------------------ block swap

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

    # ------------------------------------------------------------ random models for tests

    def init_random_diffusion_model(self, **overrides):
        """overrides: comfy.ldm.minimax.model.MiniMaxH3Model arguments (the defaults are the real sizes), e.g.
        hidden_size, num_layers, num_attention_heads, attention_head_dim, text_dim (the text encoder's hidden size),
        rope_inv_freq_len (RoPE covers 6 * rope_inv_freq_len dims of each head), adaln_curve_grid (curve-form adaLN, as
        the pruned checkpoints). image_model='minimax_h3_image' with pdd_sigmas and pdd_steps: MiniMax-H3-Image."""
        unet_config = {'image_model': 'minimax_h3', **overrides}
        if unet_config['image_model'] == 'minimax_h3_image':
            model_config = comfy.supported_models.MiniMaxH3Image(unet_config)
        else:
            model_config = comfy.supported_models.MiniMaxH3(unet_config)
        self._init_random_diffusion_model(model_config)
        dm = self.diffusion_model
        # Buffers ComfyUI leaves uninitialized until weights load.
        with torch.no_grad():
            n = dm.rope.inv_freq.shape[0]
            dm.rope.inv_freq.copy_(1.0 / 10000 ** (torch.arange(n, dtype=torch.float32) / n))
            if dm.use_adaln_curves:
                dm.adaln_t_table.copy_(torch.randn_like(dm.adaln_t_table))

    def init_random_vae(self):
        """The video VAE's encoder (real size: ComfyUI fixes it; no decoder) and, with an audio_vae configured, the audio
        VAE (real size)."""
        import comfy.ldm.minimax.vae
        import comfy.ldm.minimax.audio_vae
        video = comfy.ldm.minimax.vae.MiniMaxH3VideoVAE(decoder=False)
        randomize_parameters(video)
        video = comfy.sd.VAE(sd=video.state_dict())
        video.throw_exception_if_invalid()
        from models.base import patch_comfy_vae
        patch_comfy_vae(video)
        audio = None
        if self.model_config.get('audio_vae'):
            audio_model = comfy.ldm.minimax.audio_vae.MiniMaxH3AudioVAE()
            randomize_parameters(audio_model)
            # Buffers, uninitialized until weights load. Garbage in zero_k_bias (the key bias between q_bias and
            # v_bias) overflowed the attention logits of some frames: NaN in their latents.
            audio_model.latents_mean.zero_()
            audio_model.latents_std.fill_(1)
            audio_model.pre_block.attn.zero_k_bias.zero_()
            audio = comfy.sd.VAE(sd=audio_model.state_dict())
            audio.throw_exception_if_invalid()
        self.vae.set_model(MinimaxVAEs(video, audio))

    def init_random_text_encoder(self, vision_config, **config_overrides):
        """Qwen3-VL-32B as MiniMax H3 uses it; config_overrides change comfy.text_encoders.llama.Qwen3VL_32BConfig,
        e.g. hidden_size, num_hidden_layers (head_dim 128 is fixed). vision_config: the vision tower's sizes, which
        ComfyUI takes from a table (built, unused for text)."""
        table = comfy.text_encoders.qwen3vl.QWEN3VL_VISION
        real_vision = table['qwen3vl_32b']
        table['qwen3vl_32b'] = vision_config
        try:
            self._init_random_text_encoder(
                0, comfy.text_encoders.minimax.te(dtype_llama=torch.bfloat16), comfy.text_encoders.minimax.MiniMaxH3Tokenizer,
                {'qwen3vl_32b_model_config': config_overrides},
            )
        finally:
            table['qwen3vl_32b'] = real_vision


def _load_comfy_text_encoder(paths):
    return comfy.sd.load_clip(ckpt_paths=paths, clip_type=comfy.sd.CLIPType.MINIMAX, disable_dynamic=True)


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        if model.use_adaln_curves:
            self.adaln_t_table = model.adaln_t_table
        else:
            self.time_embedder = model.time_embedder
        self.audio_patch_proj = getattr(model, 'audio_patch_proj', None)
        self.video_patch_proj = model.video_patch_proj
        self.condition_proj = model.condition_proj
        self.rope = model.rope
        self.token_refiner = model.token_refiner
        self.model = [model]

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    def text_states(self, context, lengths):
        """ComfyUI's preprocess_text_embeds, batched: [B, L, text_dim] -> [B, L, hidden]."""
        if context.shape[-1] == self.hidden_size:
            return context
        mask = _key_mask(lengths, context.shape[1], context.device)
        return token_refiner_forward(self.token_refiner, self.condition_proj(context), mask)

    def time_embedding(self, t_vals):
        """[B, M] timesteps (1 - sigma) -> [B, M, t_dim], as ComfyUI's _time_embedding."""
        if self.use_adaln_curves:
            table = comfy.model_management.cast_to(self.adaln_t_table, device=t_vals.device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(-1))
        te = self.time_embedder
        half = te.freq_dim // 2
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32, device=t_vals.device) / half)
        args = t_vals.float()[..., None] * freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        emb = _fp32_linear(te.proj_out, F.silu(_fp32_linear(te.proj_in, emb)))
        return emb.to(AUTOCAST_DTYPE)

    def pack(self, video_embed, audio_embed, audio_valid, text, lengths, latent_shape):
        """Each sample packed as ComfyUI packs it alone, padded at the end: (h [B, S, hidden], RoPE table, key mask or
        None, bounds int32 [B, 3])."""
        latent_t, lat_h, lat_w = latent_shape
        device = video_embed.device
        rows, ropes, bounds = [], [], []
        for i in range(video_embed.shape[0]):
            n = int(lengths[i])
            audio = audio_embed[i] if bool(audio_valid[i]) else audio_embed[i, :0]
            layout = PackedLayout(n, latent_t, lat_h, lat_w, audio.shape[0] // 2)
            assert [k for _, _, k in layout.segments] == ['text'] + (['audio'] if len(audio) else []) + ['video']
            rows.append(torch.cat([text[i, :n], audio, video_embed[i]]))
            angles = self.rope_freqs(layout.position_ids, device)
            ropes.append(rope_rotation_table(angles, video_embed.dtype))
            bounds.append((n, n + len(audio), layout.seq_len))
        seq_lens = [b[2] for b in bounds]
        seq_len = max(seq_lens)
        h = torch.stack([F.pad(x, (0, 0, 0, seq_len - len(x))) for x in rows])
        rope = torch.cat([F.pad(r, (0, 0, 0, 0, 0, 0, 0, 0, 0, seq_len - r.shape[1])) for r in ropes])
        mask = _key_mask(seq_lens, seq_len, device)
        return h, rope, mask, torch.tensor(bounds, dtype=torch.int32, device=device)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        video_x, audio_x, audio_valid, t, context, lengths, *uncond = inputs
        dtype = AUTOCAST_DTYPE
        bs = video_x.shape[0]
        latent_t, lat_h, lat_w = video_x.shape[2:]
        has_audio = self.audio_patch_proj is not None

        # Embeddings of the latents (float32 layers, as in ComfyUI).
        video_rows = patchify_video(video_x.float(), self.patch_size).view(bs, -1, self.latents_dim * 4)
        video_embed = _fp32_linear(self.video_patch_proj, video_rows).to(dtype)
        audio_t = audio_x.shape[-1] if has_audio else 0
        if audio_t:
            # [B, 32, 2, T] -> [B, 2T, 32], channel-major (ComfyUI's pack_audio)
            audio_rows = audio_x.float().permute(0, 2, 3, 1).reshape(bs, 2 * audio_t, -1)
            audio_embed = _fp32_linear(self.audio_patch_proj, audio_rows).to(dtype)
        else:
            audio_embed = video_embed.new_zeros(bs, 0, self.hidden_size)
            audio_valid = torch.zeros_like(audio_valid)

        # Timesteps: video (text follows it), and audio on its own schedule. ComfyUI gets sigma * 1000.
        sigma = t.float()
        if has_audio:
            sigma = sigma.clamp(min=1e-6)
        sigma_audio = time_shift_sigma(sigma, self.sigma_shift_video, self.sigma_shift_audio)
        t_emb = self.time_embedding(torch.stack([1 - sigma, 1 - sigma_audio], dim=1))

        lengths = lengths.tolist()
        text = self.text_states(context.to(dtype), lengths)
        h, rope, mask, bounds = self.pack(video_embed, audio_embed, audio_valid, text, lengths, (latent_t, lat_h, lat_w))
        # The sigmas as int32 bits: only the final layer uses them (PDD heads), and float tensors passed between pipeline
        # stages must get a gradient.
        sigma_bits = sigma.contiguous().view(torch.int32)
        shape = torch.tensor([latent_t, lat_h, lat_w, audio_t], dtype=torch.int32, device=h.device)
        outputs = [h, t_emb, rope, _empty_if_none(mask, h.device), bounds, sigma_bits, shape]
        for x in (h, t_emb, rope):
            x.requires_grad_(True)

        if uncond:
            # CFG-augmented training: the empty caption's branch, without grad.
            context_u, lengths_u = uncond
            lengths_u = lengths_u.tolist()
            with torch.no_grad():
                text_u = self.text_states(context_u.to(dtype), lengths_u)
                h_u, rope_u, mask_u, bounds_u = self.pack(video_embed, audio_embed, audio_valid, text_u, lengths_u,
                                                          (latent_t, lat_h, lat_w))
            uncond_tensors = (h_u, rope_u, _empty_if_none(mask_u, h.device), bounds_u)
            for x in uncond_tensors:
                x.no_backward = True   # utils/unsloth_utils.py doesn't save them for backward
            outputs += uncond_tensors
        return make_contiguous(*outputs)


class TransformerLayer(nn.Module):
    def __init__(self, block, block_idx, offloader, is_last):
        super().__init__()
        self.block = block
        self.block_idx = block_idx
        self.offloader = offloader
        self.is_last = is_last

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        h, t_emb, rope, mask, bounds, sigma_bits, shape, *uncond = inputs

        self.offloader.wait_for_block(self.block_idx)
        # Through the block's __call__ (see _dit_block_forward): block swapping's backward hooks are on it.
        h = self.block(h, t_emb, bounds.tolist(), rope, mask if mask.numel() else None, batched=True)
        if uncond:
            h_u, rope_u, mask_u, bounds_u = uncond
            # With 'unsloth' activation checkpointing, the recomputation in backward gets None for the unconditional
            # tensors (not saved). They aren't needed there; return as many values.
            if h_u is not None:
                with torch.no_grad():
                    h_u = block_forward(self.block, h_u, t_emb, bounds_u.tolist(), rope_u, mask_u if mask_u.numel() else None)
                h_u.no_backward = True
            uncond = [h_u, rope_u, mask_u, bounds_u]
        self.offloader.submit_move_blocks_forward(self.block_idx)

        if self.is_last:
            # Only what the final layer uses (pipeline parallelism).
            return make_contiguous(h, t_emb, bounds, sigma_bits, shape, *([uncond[0], uncond[3]] if uncond else []))
        return make_contiguous(h, t_emb, rope, mask, bounds, sigma_bits, shape, *uncond)


class FinalLayer(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]
        self.cfg = cfg

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    def head_weights(self, sigma):
        """PDD checkpoints: (B, n) weights of the stacked heads; None for one head."""
        n = self.final_layer.pdd_steps
        if n == 1:
            return None
        pdd_sigmas = getattr(self.model[0], 'pdd_sigmas', None)
        grid = pdd_sigmas if pdd_sigmas is not None else pdd_grid(n, self.sigma_shift_video)
        return pdd_head_weights(sigma.tolist(), grid, n)

    def output(self, h, t_emb, bounds, head_weights, shape):
        """ComfyUI's FinalLayer and unpacking, per sample: (video [B, C, T, H, W], audio [B, 32, 2, T] (zeros for samples
        without audio)). Without autocast: ComfyUI computes the heads in float32."""
        fl = self.final_layer
        latent_t, lat_h, lat_w, audio_t = shape.tolist()
        with torch.autocast('cuda', enabled=False):
            shift, scale = _adaln(fl.adaln_proj, t_emb)

            def head(linear, i, a, b, row):
                x = fl.norm(h[i, a:b]) * (1 + scale[i, row]) + shift[i, row]
                out = _fp32_linear(linear, x)
                if head_weights is not None:
                    n = head_weights.shape[1]
                    out = torch.einsum('rkd,k->rd', out.view(out.shape[0], n, -1), head_weights[i].to(out.device))
                return out

            video, audio = [], []
            for i, (text_end, audio_end, video_end) in enumerate(bounds.tolist()):
                video.append(head(fl.video_out, i, audio_end, video_end, 0))
                if fl.audio_out is not None:
                    if audio_end > text_end:
                        audio.append(head(fl.audio_out, i, text_end, audio_end, 1))
                    else:
                        audio.append(video[-1].new_zeros(2 * audio_t, AUDIO_CHANNELS))
            v = torch.stack(video)   # [B, V, C * 4]
            video_out = v.view(-1, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, 1, 2, 2)
            video_out = torch.einsum('nthwcrpq->nctrhpwq', video_out).reshape(-1, self.latents_dim, latent_t, lat_h, lat_w)
            if audio:
                # [B, 2T, 32] -> [B, 32, 2, T] (ComfyUI's unpack_audio)
                audio_out = torch.stack(audio).view(len(audio), 2, audio_t, AUDIO_CHANNELS).permute(0, 3, 1, 2)
            else:
                audio_out = v.new_zeros(v.shape[0], AUDIO_CHANNELS, 2, 0)
        return video_out, audio_out

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        h, t_emb, bounds, sigma_bits, shape, *uncond = inputs
        head_weights = self.head_weights(sigma_bits.view(torch.float32))
        video_out, audio_out = self.output(h, t_emb, bounds, head_weights, shape)

        if uncond:
            assert self.cfg > 1
            h_u, bounds_u = uncond
            with torch.no_grad():
                video_u, audio_u = self.output(h_u, t_emb, bounds_u, head_weights, shape)
            # "Raw" velocity from the guidance-distilled output and its own uncond (the CFG equation rearranged), so the
            # model keeps its guidance distillation.
            video_out = (video_out + (self.cfg - 1) * video_u) / self.cfg
            audio_out = (audio_out + (self.cfg - 1) * audio_u) / self.cfg

        # ComfyUI's model returns the negated output. The audio velocity isn't rescaled as at inference (an
        # inference-only device to sample both streams on one schedule).
        return -video_out, -audio_out
