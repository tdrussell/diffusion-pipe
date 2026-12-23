from typing import Optional
from utils.submodules import add_submodule_path
add_submodule_path('ComfyUI')

import torch
from torch import nn, Tensor
import torch._inductor.runtime.triton_heuristics
import peft
from peft.tuners._buffer_dict import BufferDict

# No comfy imports at module level: importing comfy initializes CUDA on the current device (comfy.model_management),
# and train.py imports this module before it selects each rank's GPU. Every rank would hold a CUDA context on GPU 0.


def _move_adapter_to_device_of_base_layer(self, adapter_name: str, device: Optional[torch.device] = None) -> None:
    """
    Move the adapter of the given name to the device of the base layer.
    """
    if device is None:
        # check weight and qweight (for GPTQ)
        for weight_name in ("weight", "qweight"):
            weight = getattr(self.get_base_layer(), weight_name, None)
            if weight is not None:
                device = weight.device
                dtype = weight.dtype
                break
        else:
            # no break encountered: could not determine the device
            return

    meta = torch.device("meta")

    # loop through all potential adapter layers and move them to the device of the base layer; be careful to only
    # move this specific adapter to the device, as the other adapters could be on different devices
    # see #1639
    for adapter_layer_name in self.adapter_layer_names + self.other_param_names:
        adapter_layer = getattr(self, adapter_layer_name, None)
        if not isinstance(adapter_layer, (nn.ModuleDict, nn.ParameterDict, BufferDict)):
            continue
        if adapter_name not in adapter_layer:
            continue
        if any(p.device == meta for p in adapter_layer.parameters()):
            continue

        if ((weight.dtype.is_floating_point or weight.dtype.is_complex)
            # This is the part I added.
            and not (weight.dtype == torch.float8_e4m3fn or weight.dtype == torch.float8_e5m2)):
            adapter_layer[adapter_name] = adapter_layer[adapter_name].to(device, dtype=dtype)
        else:
            adapter_layer[adapter_name] = adapter_layer[adapter_name].to(device)


def copy_args_to_cpu_if_needed(self, *args, **kwargs):
    """
    To support benchmarking in the presence of mutated args, we need to avoid
    autotuning contanminating them. We try to pass cloned args to the kernel.
    If those clones would increase the peak memory usage, however, we instead
    copy to cpu and restore them after each iteration. Figure out the args
    to be copied and do the copying.
    """
    if not self.optimize_mem:
        return {}

    copies = {}
    budget = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()

    def maybe_copy(name, arg):
        if name in self.mutated_arg_names and arg.is_cuda:
            nonlocal budget
            assert isinstance(arg, torch.Tensor)
            required_storage_length = torch._prims_common.compute_required_storage_length(
                arg.size(),
                arg.stride(),
                0,
            )
            size = required_storage_length * arg.element_size()
            if size > budget:
                cpu_arg = torch.empty_strided(
                    (required_storage_length,),
                    (1,),
                    dtype=arg.dtype,
                    device="cpu",
                )
                cpu_arg.copy_(
                    arg.as_strided((required_storage_length,), (1,)),
                    non_blocking=True,
                )
                copies[name] = (arg, cpu_arg)
            else:
                budget -= size

    for name, arg in zip(self.fn.arg_names, args):
        maybe_copy(name, arg)

    for name, arg in kwargs.items():
        maybe_copy(name, arg)

    return copies


def double_stream_forward(self, img: Tensor, txt: Tensor, vec: Tensor, pe: Tensor, attn_mask=None, modulation_dims_img=None, modulation_dims_txt=None, transformer_options={}):
    from comfy.ldm.flux.layers import apply_mod
    from comfy.ldm.flux.math import attention

    if self.modulation:
        img_mod1, img_mod2 = self.img_mod(vec)
        txt_mod1, txt_mod2 = self.txt_mod(vec)
    else:
        (img_mod1, img_mod2), (txt_mod1, txt_mod2) = vec

    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()

    # prepare image for attention
    img_modulated = self.img_norm1(img)
    img_modulated = apply_mod(img_modulated, (1 + img_mod1.scale), img_mod1.shift, modulation_dims_img)
    img_qkv = self.img_attn.qkv(img_modulated)
    del img_modulated
    img_q, img_k, img_v = img_qkv.view(img_qkv.shape[0], img_qkv.shape[1], 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    del img_qkv
    img_q, img_k = self.img_attn.norm(img_q, img_k, img_v)

    # prepare txt for attention
    txt_modulated = self.txt_norm1(txt)
    txt_modulated = apply_mod(txt_modulated, (1 + txt_mod1.scale), txt_mod1.shift, modulation_dims_txt)
    txt_qkv = self.txt_attn.qkv(txt_modulated)
    del txt_modulated
    txt_q, txt_k, txt_v = txt_qkv.view(txt_qkv.shape[0], txt_qkv.shape[1], 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    del txt_qkv
    txt_q, txt_k = self.txt_attn.norm(txt_q, txt_k, txt_v)

    q = torch.cat((txt_q, img_q), dim=2)
    del txt_q, img_q
    k = torch.cat((txt_k, img_k), dim=2)
    del txt_k, img_k
    v = torch.cat((txt_v, img_v), dim=2)
    del txt_v, img_v

    extra_options["img_slice"] = [txt.shape[1], q.shape[2]]
    if "attn1_patch" in transformer_patches:
        patch = transformer_patches["attn1_patch"]
        for p in patch:
            out = p(q, k, v, pe=pe, attn_mask=attn_mask, extra_options=extra_options)
            q, k, v, pe, attn_mask = out.get("q", q), out.get("k", k), out.get("v", v), out.get("pe", pe), out.get("attn_mask", attn_mask)

    # run actual attention
    attn = attention(q, k, v, pe=pe, mask=attn_mask, transformer_options=transformer_options)
    del q, k, v

    if "attn1_output_patch" in transformer_patches:
        patch = transformer_patches["attn1_output_patch"]
        for p in patch:
            attn = p(attn, extra_options)

    txt_attn, img_attn = attn[:, : txt.shape[1]], attn[:, txt.shape[1]:]

    # calculate the img bloks
    img = img + apply_mod(self.img_attn.proj(img_attn), img_mod1.gate, None, modulation_dims_img)
    del img_attn
    img = img + apply_mod(self.img_mlp(apply_mod(self.img_norm2(img), (1 + img_mod2.scale), img_mod2.shift, modulation_dims_img)), img_mod2.gate, None, modulation_dims_img)

    # calculate the txt bloks
    txt = txt + apply_mod(self.txt_attn.proj(txt_attn), txt_mod1.gate, None, modulation_dims_txt)
    del txt_attn
    txt = txt + apply_mod(self.txt_mlp(apply_mod(self.txt_norm2(txt), (1 + txt_mod2.scale), txt_mod2.shift, modulation_dims_txt)), txt_mod2.gate, None, modulation_dims_txt)

    if txt.dtype == torch.float16:
        txt = torch.nan_to_num(txt, nan=0.0, posinf=65504, neginf=-65504)

    return img, txt


def single_stream_forward(self, x: Tensor, vec: Tensor, pe: Tensor, attn_mask=None, modulation_dims=None, transformer_options={}) -> Tensor:
    from comfy.ldm.flux.layers import apply_mod
    from comfy.ldm.flux.math import attention

    if self.modulation:
        mod, _ = self.modulation(vec)
    else:
        mod = vec

    transformer_patches = transformer_options.get("patches", {})
    extra_options = transformer_options.copy()

    qkv, mlp = torch.split(self.linear1(apply_mod(self.pre_norm(x), (1 + mod.scale), mod.shift, modulation_dims)), [3 * self.hidden_size, self.mlp_hidden_dim_first], dim=-1)

    q, k, v = qkv.view(qkv.shape[0], qkv.shape[1], 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    del qkv
    q, k = self.norm(q, k, v)

    if "attn1_patch" in transformer_patches:
        patch = transformer_patches["attn1_patch"]
        for p in patch:
            out = p(q, k, v, pe=pe, attn_mask=attn_mask, extra_options=extra_options)
            q, k, v, pe, attn_mask = out.get("q", q), out.get("k", k), out.get("v", v), out.get("pe", pe), out.get("attn_mask", attn_mask)

    # compute attention
    attn = attention(q, k, v, pe=pe, mask=attn_mask, transformer_options=transformer_options)
    del q, k, v

    if "attn1_output_patch" in transformer_patches:
        patch = transformer_patches["attn1_output_patch"]
        for p in patch:
            attn = p(attn, extra_options)

    # compute activation in mlp stream, cat again and run second linear layer
    if self.yak_mlp:
        mlp = self.mlp_act(mlp[..., self.mlp_hidden_dim_first // 2:]) * mlp[..., :self.mlp_hidden_dim_first // 2]
    else:
        mlp = self.mlp_act(mlp)
    output = self.linear2(torch.cat((attn, mlp), 2))
    x = x + apply_mod(output, mod.gate, None, modulation_dims)
    if x.dtype == torch.float16:
        x = torch.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
    return x


def apply_patches():
    # Prevent PEFT from downcasting LoRA weights to fp8 only for this script to upcast them again.
    # TODO: probably should send a PR to PEFT. Default behavior looks like a mistake to me.
    peft.tuners.tuners_utils.BaseTunerLayer._move_adapter_to_device_of_base_layer = _move_adapter_to_device_of_base_layer

    # Remove pin_memory=True which is causing failures in some cases when using torch compile.
    torch._inductor.runtime.triton_heuristics.CachingAutotuner.copy_args_to_cpu_if_needed = copy_args_to_cpu_if_needed

    # Fix training issues caused by in-place tensor modification and backward pass (+= operations). Used by Flux2,
    # HunyuanVideo and HunyuanVideo 1.5. Still needed as of ComfyUI 74eb0c4b8 (2026-11): without it, their tests/models
    # training-step tests fail with in-place autograd errors. Apart from that, these copies differ from ComfyUI's
    # forwards only in ignoring a weight file's per-block attention config (preferred_attention), and in skipping the
    # fused adaln kernel ComfyUI uses outside training (modulated_norm).
    from comfy.ldm.flux.layers import DoubleStreamBlock, SingleStreamBlock
    DoubleStreamBlock.forward = double_stream_forward
    SingleStreamBlock.forward = single_stream_forward
