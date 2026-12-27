# Summary

| Model          | LoRA | Full Fine Tune | fp8/quantization |
|----------------|------|----------------|------------------|
|SDXL            |✅    |✅              |❌                |
|Flux            |✅    |✅              |✅                |
|HunyuanVideo    |✅    |✅              |✅                |
|Lumina Image 2.0|✅    |✅              |✅                |
|Wan2.1          |✅    |✅              |✅                |
|Chroma          |✅    |✅              |✅                |
|SD3             |✅    |❌              |✅                |
|Cosmos-Predict2 |✅    |✅              |✅                |
|Flux Kontext    |✅    |✅              |✅                |
|Wan2.2          |✅    |✅              |✅                |
|Qwen-Image      |✅    |✅              |✅                |
|Qwen-Image-Edit |✅    |✅              |✅                |
|AuraFlow        |✅    |❌              |✅                |
|Z-Image         |✅    |✅              |✅                |
|HunyuanVideo-1.5|✅    |✅              |✅                |
|Flux 2          |✅    |✅              |✅                |
|Anima           |✅    |✅              |✅                |
|Ernie-Image     |✅    |✅              |✅                |
|LTX 2.3         |✅    |❌              |✅                |
|Ideogram4       |✅    |✅              |✅                |
|Krea 2          |✅    |✅              |✅                |
|MiniMax H3      |✅    |✅              |✅                |
|Qwen-Image-2.1  |✅    |✅              |✅                |
|MOSS-Image      |✅    |✅              |✅                |
|MiniMax-H3-Image|✅    |✅              |✅                |


## SDXL
```
[model]
type = 'sdxl'
checkpoint_path = '/data2/imagegen_models/sdxl/sd_xl_base_1.0_0.9vae.safetensors'
dtype = 'bfloat16'
# You can train v-prediction models (e.g. NoobAI vpred) by setting this option.
#v_pred = true
# Min SNR is supported. Same meaning as sd-scripts
#min_snr_gamma = 5
# Debiased estimation loss is supported. Same meaning as sd-scripts.
#debiased_estimation_loss = true
# You can set separate learning rates for unet and text encoders. If one of these isn't set, the optimizer learning rate will apply.
unet_lr = 4e-5
text_encoder_1_lr = 2e-5
text_encoder_2_lr = 2e-5
```
Unlike other models, for SDXL the text embeddings are not cached, and the text encoders are trained. Captions are given to the text encoders as ComfyUI does at inference: in chunks of 75 tokens, each padded to 77, so captions can be longer than 77 tokens. Parentheses in captions are plain text (no prompt weighting), as escaped parentheses are in ComfyUI.

SDXL can be full fine tuned. Just remove the [adapter] table in the config file. You will need 48GB VRAM. 2x24GB GPUs works with pipeline_stages=2.

SDXL LoRAs are saved in Kohya sd-scripts format. SDXL full fine tune models are saved in the original SDXL checkpoint format.

## Flux
```
[model]
type = 'flux'
# Path to Huggingface Diffusers directory for Flux
diffusers_path = '/data2/imagegen_models/FLUX.1-dev'
# You can override the transformer from a BFL format checkpoint.
#transformer_path = '/data2/imagegen_models/flux-dev-single-files/consolidated_s6700-schnell.safetensors'
dtype = 'bfloat16'
# Flux supports fp8 for the transformer when training LoRA.
transformer_dtype = 'float8'
# Resolution-dependent timestep shift towards more noise. Same meaning as sd-scripts.
flux_shift = true
# For FLEX.1-alpha, you can bypass the guidance embedding which is the recommended way to train that model.
#bypass_guidance_embedding = true
```
For Flux, you can override the transformer weights by setting transformer_path to an original Black Forest Labs (BFL) format checkpoint. For example, the above config loads the model from Diffusers format FLUX.1-dev, but the transformer_path, if uncommented, loads the transformer from Flux Dev De-distill.

Flux LoRAs are saved in Diffusers format.

## HunyuanVideo
```
[model]
type = 'hunyuan-video'
diffusion_model = '/data2/imagegen_models/comfyui-models/hunyuan_video_t2v_720p_bf16.safetensors'
vae = '/data2/imagegen_models/comfyui-models/hunyuan_video_vae_bf16.safetensors'
text_encoders = [
    {paths = [
        '/data2/imagegen_models/comfyui-models/clip_l.safetensors',
        '/data2/imagegen_models/comfyui-models/llava_llama3_fp16.safetensors',
    ], type = 'hunyuan_video'},
]
dtype = 'bfloat16'
# You can use fp8 for the diffusion model when training LoRA.
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
# The embedded guidance strength the model is trained with (default 1.0). ComfyUI's default is 6.0.
#guidance = 1.0
```

All model files are the [ComfyUI versions](https://huggingface.co/Comfy-Org/HunyuanVideo_repackaged): HunyuanVideo runs on ComfyUI's model code, and doesn't need the original checkpoint folder. Only the text-to-video model is supported. Earlier versions loaded the original model's files; their `ckpt_path`, `transformer_path`, `vae_path`, `llm_path`, `clip_path` and `transformer_dtype` keys are gone (the error message names the replacement). Captions are encoded with ComfyUI's prompt template, for images as for videos.

HunyuanVideo LoRAs are saved in ComfyUI format. LoRAs saved by earlier versions (original parameter names, prefixed with "transformer.") still load with `init_from_existing`. Full fine-tuning saves the diffusion model as a ComfyUI file.

## Lumina Image 2.0
```
[model]
type = 'lumina_2'
diffusion_model = '/data2/imagegen_models/lumina-2-single-files/lumina_2_model_bf16.safetensors'
vae = '/data2/imagegen_models/lumina-2-single-files/flux_vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/lumina-2-single-files/gemma_2_2b_fp16.safetensors', type = 'lumina2'}
]
dtype = 'bfloat16'
lumina_shift = true
# You can reduce VRAM by having most weights in fp8 (small quality loss).
#diffusion_model_dtype = 'float8'
```
All model files should be the [ComfyUI versions](https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged). Lumina 2 runs on ComfyUI's model code (as Z-Image does). The `transformer_path`, `llm_path` and `vae_path` keys of earlier versions are now `diffusion_model`, `text_encoders` and `vae`.

See the [Lumina 2 example dataset config](../examples/recommended_lumina_dataset_config.toml) which shows how to add a caption prefix and contains the recommended resolution settings.

In addition to LoRA, Lumina 2 supports full fine tuning. It can be fine tuned at 1024x1024 resolution on a single 24GB GPU. For FFT, delete or comment out the [adapter] block in the config. If doing FFT with 24GB VRAM, you will need to use an alternative optimizer to lower VRAM use:
```
[optimizer]
type = 'adamw8bitkahan'
lr = 5e-6
betas = [0.9, 0.99]
weight_decay = 0.01
eps = 1e-8
```

This uses a custom AdamW8bit optimizer with Kahan summation (required for proper bf16 training). If you have a >24GB GPU, or multiple GPUs and use pipeline parallelism, you can perhaps just use the normal adamw_optimi optimizer type.

Lumina 2 LoRAs are saved in ComfyUI format.

## Wan2.1
```
[model]
type = 'wan'
diffusion_model = '/data2/imagegen_models/comfyui-models/wan2.1_t2v_1.3B_bf16.safetensors'
vae = '/data2/imagegen_models/comfyui-models/wan_2.1_vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/umt5_xxl_fp16.safetensors', type = 'wan'}
]
# Only for the i2v (image-to-video) and flf2v (first-last-frame) models.
#clip_vision = '/data2/imagegen_models/comfyui-models/clip_vision_h.safetensors'
dtype = 'bfloat16'
# You can use fp8 for the diffusion model when training LoRA.
#diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```

All model files are the [ComfyUI versions](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged): Wan runs on ComfyUI's model code, and doesn't need the original checkpoint folder. The model variant (t2v, i2v, flf2v) is detected from the diffusion model file. Earlier versions loaded the original checkpoint folder; their `ckpt_path`, `transformer_path`, `llm_path`, `transformer_dtype`, `text_encoder_fp8` and `cache_text_embeddings` keys are gone (the error message names the replacement). For an fp8 text encoder, use an fp8 UMT5 file. Text embeddings are always cached.

The training framerate is 16 fps. For models trained at another framerate, such as SkyReels V2 (24 fps), set it with `framerate = 24` in `[model]`.

For i2v and flf2v training, you **MUST** train on a dataset of only videos. The training script will crash with an error otherwise. The first frame of each video clip (and for flf2v also the last) is used as the image conditioning, as ComfyUI's WanImageToVideo / WanFirstLastFrameToVideo nodes make it, and the model is trained to predict the rest of the video. Pay attention to `video_clip_mode` in the dataset config: it defaults to 'single_beginning', which is reasonable for i2v training. The i2v and flf2v models also need `clip_vision`, the ComfyUI CLIP vision file (`clip_vision_h.safetensors`). Only the 14B model has an i2v variant (plus the community Wan2.1-Fun-InP 1.3B), and it requires training on videos, so VRAM requirements are high. Use block swapping as needed if you don't have enough VRAM.

Wan2.1 LoRAs are saved in ComfyUI format.

## Chroma
```
[model]
type = 'chroma'
diffusers_path = '/data2/imagegen_models/FLUX.1-dev'
transformer_path = '/data2/imagegen_models/chroma/chroma-unlocked-v10.safetensors'
dtype = 'bfloat16'
# You can optionally load the transformer in fp8 when training LoRAs.
transformer_dtype = 'float8'
flux_shift = true
```
Chroma is a model that is architecturally modifed and finetuned from Flux Schnell. The modifications are significant enough that it has its own model type. Set transformer_path to the Chroma single model file, and set diffusers_path to either Flux Dev or Schnell Diffusers folder (the Diffusers model is needed for loading the VAE and text encoder).

Chroma LoRAs are saved in ComfyUI format.

## Stable Diffusion 3
```
[model]
type = 'sd3'
diffusers_path = '/data2/imagegen_models/stable-diffusion-3.5-medium'
dtype = 'bfloat16'
#transformer_dtype = 'float8'
#flux_shift = true
```

Stable Diffusion 3 LoRA training is supported. You need the full Diffusers folder for the model. Tested on SD3.5 Medium and Large.

SD3 LoRAs are saved in Diffusers format. This format works in ComfyUI.

## Cosmos-Predict2
```
[model]
type = 'cosmos_predict2'
transformer_path = '/data2/imagegen_models/Cosmos-Predict2-2B-Text2Image/model.pt'
vae_path = '/data2/imagegen_models/comfyui-models/wan_2.1_vae.safetensors'
t5_path = '/data2/imagegen_models/comfyui-models/oldt5_xxl_fp16.safetensors'
dtype = 'bfloat16'
#transformer_dtype = 'float8_e5m2'
```

Cosmos-Predict2 supports LoRA and full fine tuning. Currently only for the t2i model variants.

Set transformer_path to the original model checkpoint, vae_path to the ComfyUI Wan VAE (or the 2D-collapsed [Qwen2D-VAE](https://huggingface.co/Anzhc/Qwen2D-VAE), which is autodetected from the weights), and t5_path to the ComfyUI [old T5 model file](https://huggingface.co/comfyanonymous/cosmos_1.0_text_encoder_and_VAE_ComfyUI/blob/main/text_encoders/oldt5_xxl_fp16.safetensors). Please note this is the OLDER version of T5, not the one that is more commonly used with other models.

This model appears more sensitive to fp8 / quantization than most models. float8_e4m3fn WILL NOT work well. If you are using fp8 transformer, use float8_e5m2 as in the config above. Probably avoid using fp8 on the 2B model if you can. float8_e5m2 on the 14B transformer seems fine, and is required for training on a 24GB GPU.

float8_e5m2 is also the only fp8 datatype that works for inference (as of this writing). But beware, in ComfyUI, **LoRAs don't work well when applied on a float8_e5m2 model**. The generated images are very noisy. I guess the stochastic rounding when merging the LoRA weights with this datatype just introduces too much noise. This issue doesn't affect training because the LoRA weights are separate and not merged during training. TLDR: you can use ```transformer_dtype = 'float8_e5m2'``` for training LoRAs for the 14B, but don't use fp8 on this model when applying LoRAs in ComfyUI. UPDATE: LoRAs will work fine for inference using GGUF model weights, because in that case the LoRAs aren't merged into the quantized weights.

Aspect-ratio bucketing can be turned off with any micro-batch size: leave out all of `min_ar`, `max_ar`, `num_ar_buckets` and `ar_buckets` in the dataset config. Images then keep their own aspect ratio, and images of different shapes (but the same resolution) are trained together. This is somewhat slower than same-size batches. Images more extreme than 4:1 are skipped by default (`skip_ar_above`).

Cosmos-Predict2 LoRAs are saved in ComfyUI format.

## Flux Kontext
```
[model]
type = 'flux'
# Or just point to Flux Kontext Diffusers folder without needing transformer_path
diffusers_path = '/data2/imagegen_models/FLUX.1-dev'
transformer_path = '/data2/imagegen_models/flux-dev-single-files/flux1-kontext-dev.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
#flux_shift = true
```

Flux Kontext is supported, both for standard t2i datasets and edit datasets. The weight shapes are 100% compatible with Flux Dev, so if you already have the Dev Diffusers folder you can use transformer_path to point to the Kontext single model file to save space.

See the [Flux Kontext example dataset config](../examples/flux_kontext_dataset.toml) for how to configure the dataset.

With several `control_path` directories, each target image gets one reference image from each, placed as ComfyUI places chained ReferenceLatent references (its default "offset" method).

**IMPORTANT**: By default, the control/context images should be approximately the same aspect ratio as the target images. All of the aspect ratio and size bucketing is done with respect to the target images. Then, the control image is resized and cropped to match the target image size. If the aspect ratio of the control image is very different from the target image, it will be cropping away a lot of the control image. If your control images have other aspect ratios than the targets (e.g. they show a subject or a style), set `ref_sizing = 'own_ar'` in the dataset config: they then keep their own aspect ratio, at the resolution of the target or at `ref_resolution`.

Flux Kontext LoRAs are saved in Diffusers format, which will work in ComfyUI.

## Wan2.2
```
[model]
type = 'wan'
diffusion_model = '/data/imagegen_models/comfyui-models/wan2.2_t2v_low_noise_14B_fp16.safetensors'
vae = '/data/imagegen_models/comfyui-models/wan_2.1_vae.safetensors'
text_encoders = [
    {path = '/data/imagegen_models/comfyui-models/umt5_xxl_fp16.safetensors', type = 'wan'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
min_t = 0
max_t = 0.875
```

As Wan2.1 (see above), all files are the [ComfyUI versions](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged). The A14B models (T2V and I2V) use the Wan2.1 VAE. The I2V model trains on videos only, as Wan2.1 i2v, but needs no `clip_vision`.

The 5B model is also supported, but only for t2v / t2i training, not i2v. It uses the Wan2.2 VAE (`wan2.2_vae.safetensors`) and trains at 24 fps.

The LoRAs are saved in ComfyUI format.

### Timestep ranges
Wan2.2 A14B has two models: low noise and high noise. They process different parts of the timestep range during inference, switching between models once the timestep reaches a certain boundary. t=0 is no noise, t=1 is fully noise. The models are independent; you can train LoRAs for either one, or both.

I couldn't find any exact details on what timesteps the Wan team used to train each model, but presumably they trained it to match how it would be used at inference time. For the T2V model, the configured inference boundary timestep is 0.875. For I2V, it is 0.9. You can (and should) use the ```min_t``` and ```max_t``` parameters to restrict the training timestep range appropriate for the model. For example, the model config above has the timestep range set for the low noise T2V model. I don't know if the training timestep range should exactly match the inference boundary or not. For the high noise T2V model, you would use:
```
min_t = 0.875
max_t = 1
```
Controlling the timestep range like this will work correctly even if you are using the ```shift``` or ```flux_shift``` parameters to shift the timestep distribution.

Alternatively, people have noticed that the low noise model can be used entirely on its own. So you could just train the low noise model without restricting the timestep range, just like you would do with Wan2.1.

## Qwen-Image
```
[model]
type = 'qwen_image'
diffusion_model = '/data/imagegen_models/comfyui-models/qwen_image_bf16.safetensors'
vae = '/data/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
text_encoders = [
    {path = '/data/imagegen_models/comfyui-models/qwen_2.5_vl_7b.safetensors', type = 'qwen_image'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
All model files are the [ComfyUI versions](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI). Configs from before 2026-12-12 (`diffusers_path`, `transformer_path`, `text_encoder_path`, `vae_path`, `transformer_dtype`) give an error: use the keys above. Training matches ComfyUI's inference code.

Qwen-Image LoRAs are saved in ComfyUI format.

### Training LoRAs on a single 24GB GPU
- You will need block swapping. See the [example 24GB VRAM config](../examples/qwen_image_24gb_vram.toml) which has everything set correctly.
- Use the expandable segments CUDA feature: ```PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --config /home/you/path/to/config.toml```
- Use a dataset resolution of 640. This is one of the resolutions the model was trained with and might work a bit better than 512.
- If you use higher LoRA rank or higher resolution, you might need to increase blocks_to_swap.

## Qwen-Image-Edit
```
[model]
type = 'qwen_image'
diffusion_model = '/data/imagegen_models/comfyui-models/qwen_image_edit_2511_bf16.safetensors'
vae = '/data/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
text_encoders = [
    {path = '/data/imagegen_models/comfyui-models/qwen_2.5_vl_7b.safetensors', type = 'qwen_image'}
]
# 'edit' for Qwen-Image-Edit, 'edit_plus' for Qwen-Image-Edit-2509 and 2511.
edit_mode = 'edit_plus'
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
Configure an edit dataset as for Flux-Kontext, see the [example dataset config](../examples/flux_kontext_dataset.toml): reference images with `control_path`, or several per item with a `refs` column in a metadata file (`edit_plus` only). `edit_mode` is required when the dataset has reference images. Reference images are encoded as ComfyUI's edit nodes encode them: `edit` as Text Encode Qwen Image Edit (one reference, at about 1024x1024 pixels for both the text encoder and the reference latent), `edit_plus` as Text Encode Qwen Image Edit Plus (references at about 384x384 for the text encoder and 1024x1024 for the latents, "Picture 1: ..." before the caption). References keep their own aspect ratio, independent of the target's size bucket (so the dataset settings `ref_sizing` and `ref_resolution` aren't supported). Qwen-Image-Edit-2511's reference method (references modulated as at timestep 0) is detected from its model file, as in ComfyUI. A dataset can mix directories with and without references.

The references are about 1024x1024 pixels whatever the training resolution, so edit training is slower and uses more VRAM than text-to-image training, more so at low resolutions.

Qwen-Image-Edit LoRAs are saved in ComfyUI format.

## AuraFlow
```
[model]
type = 'auraflow'
# All these paths are to the ComfyUI files.
transformer_path = '/data2/imagegen_models/comfyui-models/auraflow/pony-v7-base.safetensors'
text_encoder_path = '/data2/imagegen_models/comfyui-models/auraflow/umt5_auraflow.fp16.safetensors'
vae_path = '/data2/imagegen_models/comfyui-models/auraflow/sdxl_vae.safetensors'
dtype = 'bfloat16'
transformer_dtype = 'float8'
timestep_sample_method = 'logit_normal'
max_sequence_length = 768  # 768 for Pony-V7. Base AuraFlow is 256.
```

AuraFlow LoRAs are saved in Diffusers format. This format will work in ComfyUI.

## Z-Image
```
[model]
type = 'z_image'
diffusion_model = '/data2/imagegen_models/comfyui-models/z_image_turbo_bf16.safetensors'
vae = '/data2/imagegen_models/comfyui-models/flux_vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen_3_4b.safetensors', type = 'lumina2'}
]
# Use if training Z-Image-Turbo
merge_adapters = ['/data2/imagegen_models/comfyui-models/zimage_turbo_training_adapter_v1.safetensors']
dtype = 'bfloat16'
# You can reduce VRAM by having most weights in fp8 (small quality loss).
#diffusion_model_dtype = 'float8'
```

All model files should be the [ComfyUI versions](https://huggingface.co/Comfy-Org/z_image_turbo). If training Z-Image-Turbo, make sure to merge the [adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter). Credit to Ostris and [AI Toolkit](https://github.com/ostris/ai-toolkit) for making this adapter.

Z-Image LoRAs are saved in ComfyUI format. This is different from Diffusers format.

## HunyuanVideo-1.5
```
[model]
type = 'hunyuan_video_15'
diffusion_model = '/data2/imagegen_models/comfyui-models/hunyuanvideo1.5_480p_t2v_fp16.safetensors'
vae = '/data2/imagegen_models/comfyui-models/hunyuanvideo15_vae_fp16.safetensors'
text_encoders = [
    {paths = [
        '/data/imagegen_models/comfyui-models/qwen_2.5_vl_7b.safetensors',
        '/data/imagegen_models/comfyui-models/byt5_small_glyphxl_fp16.safetensors',
    ], type = 'hunyuan_video_15'},
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
# Higher shift (default is 1) might be useful for video training.
#shift = 3
```

All model files are the ComfyUI versions. Only text-to-video (and text-to-image) training: image-to-video models train as text-to-video. As in ComfyUI, text in double quotes in a caption is also encoded with ByT5. LoRAs are saved in ComfyUI format.

## Flux 2
Dev:
```
[model]
type = 'flux2'
diffusion_model = '/home/anon/ComfyUI/models/diffusion_models/flux2-dev.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/home/anon/ComfyUI/models/text_encoders/mistral_3_small_flux2_fp8.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```

Klein 4b:
```
[model]
type = 'flux2'
diffusion_model = '/data2/imagegen_models/comfyui-models/flux-2-klein-base-4b.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen_3_4b.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
# Probably don't need fp8 for 4b unless you have very low VRAM.
#diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```

Klein 9b:
```
[model]
type = 'flux2'
diffusion_model = '/data2/imagegen_models/comfyui-models/flux-2-klein-base-9b.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen_3_8b.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```

Notes:
- Use ComfyUI-compatible weights for all models.
- For Klein, **use the base model**. Klein is step-distilled, and so the distilled version will not work well.
- Edit training also works, see the [example dataset config](../examples/flux_kontext_dataset.toml) for how to configure an edit dataset. Reference images are resized and cropped to the size of the target; with `ref_sizing = 'own_ar'` in the dataset config they keep their own aspect ratio, at the resolution of the target or at `ref_resolution`.
- Without block swapping, Dev needs at least 48GB VRAM for LoRA training and probably a lot of system RAM also.
- The Flux2 VAE has more channels, so a timestep shift value above 1 is useful. I don't know the best value but 3 seems to work well.
- Make sure you're using the right text encoder. Each version uses a different TE. If you use the wrong one, the caching will still run but you will get shape mismatch errors when it tries to train.
- Text and reference images go to the model as in ComfyUI: text shorter than 512 tokens is padded with zeros in front, and reference images use ComfyUI's default ("index") placement. A dataset can mix directories with and without `control_path`.

LoRAs are saved in ComfyUI format.

## Anima
```
[model]
type = 'anima'
transformer_path = '/data2/imagegen_models/comfyui-models/anima-preview.safetensors'
vae_path = '/data2/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
llm_path = '/data2/imagegen_models/comfyui-models/qwen_3_06b_base.safetensors'
dtype = 'bfloat16'
# Comment out to train the llm_adapter, or adjust the learning rate to be >0.
llm_adapter_lr = 0
```

Use the official [ComfyUI format model files](https://huggingface.co/circlestone-labs/Anima). For `vae_path`, you can also use the 2D-collapsed [Qwen2D-VAE](https://huggingface.co/Anzhc/Qwen2D-VAE) (autodetected from the weights) for faster latent encoding and lower VRAM usage.

Notes:
- Might need to use lower learning rate than other models.
- You can control the llm_adapter learning rate separately. This is an adapter that processes the Qwen3 embeddings before feeding into the diffusion model.
  - Setting `llm_adapter_lr=0` disables training it entirely. This probably makes training more stable for small datasets.
  - If you have a larger dataset or a lot of brand-new concepts, you can try training the llm_adapter and see if it helps.

Text embeddings are cached by default. With `cache_text_embeddings = false` in `[model]`, the text encoder runs at training time on each batch's captions instead, which is what the dataset's `caption_fn` needs (see [dataset_v2.md](dataset_v2.md)). It costs some speed and memory (the text encoder stays on the GPU).

Aspect-ratio bucketing can be turned off with any micro-batch size: leave out all of `min_ar`, `max_ar`, `num_ar_buckets` and `ar_buckets` in the dataset config. Images then keep their own aspect ratio, and images of different shapes (but the same resolution) are trained together. This is somewhat slower than same-size batches. Images more extreme than 4:1 are skipped by default (`skip_ar_above`).

Anima LoRAs are saved in ComfyUI format.


## Ernie-Image
```
[model]
type = 'ernie_image'
diffusion_model = '/data2/imagegen_models/comfyui-models/ernie-image.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/ministral-3-3b.safetensors', type = 'flux2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'  # can remove if you have a lot of VRAM
timestep_sample_method = 'logit_normal'
shift = 3  # probably good for any model with Flux2 VAE
```

Use ComfyUI-compatible model files. LoRAs are saved in ComfyUI format.

## LTX 2.3
```
[model]
type = 'ltx2'
diffusion_model = '/data2/imagegen_models/comfyui-models/ltx-2.3-22b-dev.safetensors'
text_encoder = '/data2/imagegen_models/comfyui-models/gemma_3_12B_it_fp4_mixed.safetensors'
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 1
```

Only LTX2.3 is supported. Currently, only T2I and T2V training with no audio is supported. Audio / I2V will be added later.

Use ComfyUI-compatible model files. Text encoder can be any safetensors weight format (e.g. the fp4_mixed).

I don't know what the shift value should be. I did one test run with shift=1 and got okay results, but maybe it should be greater than 1.

`blocks_to_swap = 46` is the maximum for this model, and with that, it might barely fit in 24GB VRAM if the resolution, video length, and LoRA rank are all low enough. More VRAM or multiple GPUs + pipeline parallelism is better for this model though.

LoRAs are saved in ComfyUI format, without the transformer blocks' audio modules (they aren't trained without audio). Full finetune is technically possible, but it would save only the diffusion model and not the packed checkpoint (which includes things like VAE, audio vocoder, etc). I can't test full finetune because I don't have enough VRAM.

## Ideogram4
```
[model]
type = 'ideogram4'
diffusion_model = '/data2/imagegen_models/comfyui-models/ideogram4_fp8_scaled.safetensors'
vae = '/home/anon/ComfyUI/models/vae/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_8b_fp8_scaled.safetensors', type = 'ideogram4'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
shift = 3
```
This configuration should train a LoRA with 24GB VRAM. Models are saved in ComfyUI format.

## Krea 2
```
[model]
type = 'krea2'
diffusion_model = '/data2/imagegen_models/comfyui-models/krea2_raw.safetensors'
vae = '/data2/imagegen_models/comfyui-models/qwen_image_vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_4b_bf16.safetensors', type = 'krea2'}
]
dtype = 'bfloat16'
diffusion_model_dtype = 'float8'
timestep_sample_method = 'logit_normal'
```
This configuration can train a rank 32 LoRA at 512 resolution with 24GB VRAM.

## MiniMax H3
```
[model]
type = 'minimax_h3'
diffusion_model = '/data2/imagegen_models/comfyui-models/minimax_h3_fl2va_pruned_int8_convrot.safetensors'
vae = '/data2/imagegen_models/comfyui-models/minimax_h3_video_vae_fp16.safetensors'
audio_vae = '/data2/imagegen_models/comfyui-models/minimax_h3_audio_vae_fp32.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_32b_minimax_h3_int8_convrot.safetensors', type = 'minimax'}
]
dtype = 'bfloat16'
timestep_sample_method = 'uniform'  # or logit_normal
shift = 8  # IDK what this should be but 1 is way too low for videos
# CFG-augmented training to preserve distillation. Use either this or a training adapter (not both).
cfg = 4
```
There is a document for [MiniMax H3 notes](minimax_h3_notes.md). Read the whole thing before you train. Also look at the [MiniMax H3 example TOML](../examples/minimax_h3_example.toml).

Everything is ComfyUI format, including the saved models. You can now train LoRAs directly on quantized models, and it is recommended to use int8 convrot (faster, better quality, and less VRAM).

## Qwen-Image-2.1
```
[model]
type = 'qwen_image21'
diffusion_model = '/data2/imagegen_models/comfyui-models/qwen_image_2.1_int8_convrot.safetensors'
vae = '/data2/imagegen_models/comfyui-models/qwen_image_2.1_vae_bf16.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_8b_int8_convrot.safetensors', type = 'qwen_image'}
]
dtype = 'bfloat16'
timestep_sample_method = 'logit_normal'
#merge_adapters = ['/path/to/training_adapter.safetensors']  # merges adapters into weights before training starts
```
Everything is ComfyUI model format. Only T2I is currently supported. I2I edit training would require significant refactors of the dataset processing code (it assumes the text embeddings can be computed from the text prompt alone, which isn't true for this model). Qwen-Image-2.1 is a CFG-distilled model. Training it without a de-distillation adapter breaks the distillation and you will need to use CFG for inference.

## MOSS-Image
```
[model]
type = 'moss_image'
diffusion_model = '/data2/imagegen_models/comfyui-models/moss_image_base_int8_convrot_attn.safetensors'
vae = '/data2/imagegen_models/comfyui-models/flux2-vae.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3.5_9b_int8_convrot.safetensors', type = 'moss_image'}
]
dtype = 'bfloat16'
timestep_sample_method = 'logit_normal'
shift = 3
```
All input models and saved models are in ComfyUI format.

## MiniMax-H3-Image
```
[model]
type = 'minimax_h3'
diffusion_model = '/data2/imagegen_models/comfyui-models/minimax_h3_image_pruned_int8_convrot.safetensors'
vae = '/data2/imagegen_models/comfyui-models/minimax_h3_video_vae_fp16.safetensors'
text_encoders = [
    {path = '/data2/imagegen_models/comfyui-models/qwen3vl_32b_minimax_h3_int8_convrot.safetensors', type = 'minimax'}
]
dtype = 'bfloat16'
timestep_sample_method = 'logit_normal'
merge_adapters = ['/data2/imagegen_models/comfyui-models/minimax_h3_image_undistill_lora.safetensors']
```
Everything is ComfyUI format. T2I training only. You can use either the video model or image model VAE: they share the same encoder and latent space (only the decoder differs, which doesn't affect training). Use [this adapter](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Undistill-Lora) for training. The VAE has 2x more spatial compression compared to most other VAEs, so you should probably train at minimum 1024 resolution.