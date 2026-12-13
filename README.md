# diffusion-pipe
A pipeline parallel training script for diffusion models.

Models supported: SDXL, Flux, HunyuanVideo (t2v), Lumina Image 2.0, Wan2.1 (t2v and i2v), Chroma, Stable Diffusion 3, Cosmos-Predict2, Flux Kontext, Wan2.2, Qwen-Image, Qwen-Image-Edit, AuraFlow, Z-Image, HunyuanVideo-1.5, Flux 2 (Dev and Klein), Anima, Ernie-Image, LTX 2.3, Ideogram4, Krea 2, MiniMax H3, Qwen-Image-2.1, MOSS-Image, MiniMax-H3-Image.

## Features
- Pipeline parallelism, for training models larger than can fit on a single GPU
- Useful metrics logged to Tensorboard
- Compute metrics on a held-out eval set, for measuring generalization
- Training state checkpointing and resuming from checkpoint
- Efficient multi-process, multi-GPU pre-caching of latents and text embeddings
- Seemlessly supports both image and video models in a unified way
- Easily add new models by implementing a single subclass

## Recent changes
- 2026-11-18
  - Support MiniMax-H3-Image.
  - Fix MOSS not being able to train on int8-convrot weights.
- 2026-10-18
  - Support MOSS-Image.
- 2026-09-28
  - Support Qwen-Image-2.1 (T2I training only).
- 2026-08-08
  - Add CFG-augmented training for MiniMax H3. You need to enable it, see the example TOML file. You probably always want to use either this, or a training adapter.
- 2026-08-06
  - Support MiniMax H3. Only T2I and T2VA training.
  - Modify dataset code to support audio from videos.
  - Allow training LoRAs directly on quantized models. This should theoretically work with any ComfyUI-based model (Z-Image and later, excluding Anima).
  - Simplified some latent caching code. If training Z-Image, Flux2, or Ernie-Image, make sure to `--regenerate_cache` because latent scaling is now done in the caching phase and not in the model.
- 2026-06-24
  - Support Krea 2.
- 2026-06-07
  - Remove attention masking from Flux2. The model is supposed to take the full 512 length text embeds even with padding.
    - This gives slightly lower starting loss, but seems to make almost no difference to the final trained result. Still, it should theoretically be better now.
    - Delete cache folder or use `--regenerate_cache` or else you might get Tensor shape errors from the old cached files.
  - For ComfyUI-based models (Z-Image and later), support training directly from Comfy quantized weights, e.g. fp8_scaled.
  - Support Ideogram4.
- 2026-05-15
  - Initial LTX 2.3 support. Only T2I and T2V training for now, and no audio.
- 2026-04-23
  - Support Ernie-Image.

## Windows support
It will be difficult or impossible to make training work on native Windows. This is because Deepspeed only has [partial Windows support](https://github.com/microsoft/DeepSpeed/blob/master/blogs/windows/08-2024/README.md). Deepspeed is a hard requirement because the entire training script is built around Deepspeed pipeline parallelism. However, it will work on Windows Subsystem for Linux, specifically WSL 2. If you must use Windows I recommend trying WSL 2.

## Installing
Clone the repository:
```
git clone --recurse-submodules https://github.com/tdrussell/diffusion-pipe
```

If you alread cloned it and forgot to do --recurse-submodules:
```
git submodule init
git submodule update
```

Install uv: https://docs.astral.sh/uv/getting-started/installation/
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the environment. uv will download Python 3.12 automatically if you don't have it. Run this from the diffusion-pipe directory:
```
uv venv --python 3.12
source .venv/bin/activate
```
You need to activate the environment (`source .venv/bin/activate`) in every new shell before training.

Install PyTorch first. It is not listed in the requirements file, because certain GPUs sometimes need different versions of PyTorch or CUDA, and you might have to find a combination that works for your hardware. As of this writing (October 26, 2025), PyTorch 2.9.0 with CUDA 12.8 works on my 4090:
```
uv pip install torch torchvision torchaudio
```
To get a specific CUDA build, use the matching index, e.g. `uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`. See https://pytorch.org/get-started/locally/.

Install nvcc (the CUDA compiler). Deepspeed needs it to compile CUDA code. Try to match the CUDA version of PyTorch (check with `python -c "import torch; print(torch.version.cuda)"`). Any of these work:
- Your Linux distro's CUDA toolkit package, or NVIDIA's installer: https://developer.nvidia.com/cuda-downloads
- conda, if you already use it: https://anaconda.org/nvidia/cuda-nvcc

If nvcc isn't on your `PATH`, set `CUDA_HOME` to the toolkit directory (e.g. `export CUDA_HOME=/usr/local/cuda`).

Install the rest of the dependencies:
```
uv pip install -r requirements.txt
```

If you prefer conda or a plain venv, that works too: create a Python 3.12 environment and use `pip install` in place of `uv pip install` in the commands above.

## Updating
```
git pull
git submodule update
```
Make sure to run `git submodule update` in case any submodule has been updated to a new commit.

### Updating dependencies
Most dependencies are intentionally left unpinned in the requirements.txt file. If you want to update them to the latest version, you can run ```uv pip install -r requirements.txt -U``` (with the environment activated).

## Dataset preparation
A dataset consists of one or more directories containing image or video files, and corresponding captions. You can mix images and videos in the same directory, but it's probably a good idea to separate them in case you need to specify certain settings on a per-directory basis. Caption files should be .txt files with the same base name as the corresponding media file, e.g. image1.png should have caption file image1.txt in the same directory. Subdirectories are included, and uncompressed .tar files are read like directories. By default a media file without a caption file is skipped (set `skip_empty_caption = false` in the dataset config to train it with an empty caption). Captions can also come from a .jsonl or .parquet metadata file instead; see [the dataset config example](./examples/dataset.toml).

Images: .jpg, .jpeg, .png, .webp, .bmp, .tif, .tiff (and .avif if your Pillow supports it). Videos: .mp4, .mov, .mkv, .webm, .avi, .m4v, .gif, decoded with PyAV. **Animated WebPs are not supported** (they are skipped).

## Supported models
See the [supported models doc](./docs/supported_models.md) for more information on how to configure each model, the options it supports, and the format of the saved LoRAs.

## Training
**Start by reading through the config files in the examples directory.** Almost everything is commented, explaining what each setting does. [This config file](./examples/main_example.toml) is the main example with all of the comments. [This dataset config file](./examples/dataset.toml) has the documentation for the dataset options.

Once you've familiarized yourself with the config file format, go ahead and make a copy and edit to your liking. At minimum, change all the paths to conform to your setup, including the paths in the dataset config file.

Cache the dataset first (see [Pre-caching](#pre-caching)):
```
python cache_dataset.py --config examples/main_example.toml
```

Then launch training like this:
```
NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" deepspeed --num_gpus=1 train.py --deepspeed --config examples/main_example.toml
```
RTX 4000 series needs those 2 environment variables set. Other GPUs may not need them. You can try without them, Deepspeed will complain if it's wrong.

If you enabled checkpointing, you can resume training from the latest checkpoint by simply re-running the exact same command but with the `--resume_from_checkpoint` flag. You can also specify a specific checkpoint folder name after the flag to resume from that particular checkpoint (e.g. `--resume_from_checkpoint "20250212_07-06-40"`). This option is particularly useful if you have run multiple training sessions with different datasets and want to resume from a specific training folder.

Please note that resuming from checkpoint uses the **config file on the command line**, not the config file saved into the output directory. You are responsible for making sure that the config file you pass in matches what was previously used.

## Output files
A new directory will be created in ```output_dir``` for each training run. This contains the checkpoints, saved models, and Tensorboard metrics. Saved models/LoRAs will be in directories named like epoch1, epoch2, etc. Deepspeed checkpoints are in directories named like global_step1234. These checkpoints contain all training state, including weights, optimizer, and dataloader state, but can't be used directly for inference. The saved model directory will have the safetensors weights, PEFT adapter config JSON, as well as the diffusion-pipe config file for easier tracking of training run settings.

## Reducing VRAM requirements
The [wan_14b_min_vram.toml](./examples/wan_14b_min_vram.toml) example file has all of these settings enabled.
- Use AdamW8BitKahan optimizer:
  ```
  [optimizer]
  type = 'AdamW8bitKahan'
  lr = 5e-5
  betas = [0.9, 0.99]
  weight_decay = 0.01
  stabilize = false
  ```
- Use block swapping if the model supports it: ```blocks_to_swap = 32```
- Try the expandable_segments feature in the CUDA memory allocator:
  - ```PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" deepspeed --num_gpus=1 train.py --deepspeed --config /home/you/path/to/config.toml```
  - I've seen this help a lot when training on video with multiple aspect ratio buckets.
  - On my system, sometimes this causes random CUDA failures. If training gets through a few steps though, it will train indefinitely without failures. Very weird.
- Use unsloth activation checkpointing: ```activation_checkpointing = 'unsloth'```

## Parallelism
This code uses hybrid data- and pipeline-parallelism. Set the ```--num_gpus``` flag appropriately for your setup. Set ```pipeline_stages``` in the config file to control the degree of pipeline parallelism. Then the data parallelism degree will automatically be set to use all GPUs (number of GPUs must be divisible by pipeline_stages). For example, with 4 GPUs and pipeline_stages=2, you will run two instances of the model, each divided across two GPUs.

## Pre-caching
Latents and text embeddings are cached to disk before training, with a separate command that takes the training config:
```
python cache_dataset.py --config examples/main_example.toml
```
This way, the VAE and text encoders don't need to be kept loaded during training. Caching runs on every visible GPU (`--num_gpus N` to change that). `train.py` doesn't cache: it stops with an error naming this command if the cache is missing or doesn't match the current config. The caching flags `train.py` used to have (`--cache_only`, `--regenerate_cache`, `--trust_cache`) now only stop with an error pointing at `cache_dataset.py`.

- Caching can be interrupted with Ctrl+C at any time; run the same command again to continue where it stopped.
- The list of files in each dataset directory is kept between runs. After adding, removing or editing images, videos or captions, pass `--rescan`; only new or changed files are cached again.
- Changing settings (resolutions, buckets, caption prefix, ...) only caches what is affected.
- `--regenerate_cache` deletes this model's caches for the configured directories and builds them from scratch.
- Caches only grow, so that, e.g., configs with different resolutions over the same data can share one cache. `--gc` deletes what the current config doesn't use (asks first).

The cache is written into a directory named "cache" inside each dataset directory, or under `cache_root` if the dataset config sets it. Caches written by earlier versions of diffusion-pipe can't be reused: caching stops with an error if it finds one for the model, and `--regenerate_cache` deletes it.

Because text embeddings are cached, the text encoders are not trained, except for SDXL (see the [supported models doc](./docs/supported_models.md)).

See [docs/dataset_v2.md](./docs/dataset_v2.md) for more on the dataset code.

## Extra
You can check out my [qlora-pipe](https://github.com/tdrussell/qlora-pipe) project, which is basically the same thing as this but for LLMs.
