This document was the starting point for a session with Claude that produced dataset_v2_design_doc.md. It's being retained as a historical artifact.

---

Project: new dataset processing, caching, and dataloader code for this training script. This document is a rough dump of my ideas and known requirements, and may be incomplete.

Relevant existing code files and legacy implementation:
- utils/dataset.py: the dataset and dataloader code
- utils/cache.py: backend cache for storing items in sharded files on disk
- models/base.py: has the PreprocessMediaFile class

**You need not follow any convention in the legacy code or design.** Only use it as reference, if that's helpful. It grew organically over time, and is a bit of a mess in places. Some assumptions it made may be bad. We are aiming to make a greenfield implementation of the dataset code, and do better. I can modify the training code to handle any new way of doing things.

We'll develop the new dataset code and tests standalone, and then later integrate it into the existing trainer. You (the AI agent) don't have a GPU in this VM, but you shouldn't need one for this.

# Basic example
dataset.toml
```toml
# multi-resolution training. side length of a square image
resolutions = [512]

# aspect ratio bucketing (optional). if missing, assume the model can handle a batch with different AR images in it
min_ar = 0.5
max_ar = 2.0
num_ar_buckets = 9
# present, if video model
frame_buckets = [1, 34, 68, 102, 136]

num_repeats = 2  # logical repeats in a single epoch

[[directory]]
path = '/path/to/images1'

[[directory]]
path = '/path/to/videos1'

[[directory]]
path = '/path/to/images2'
# any of the above settings can be overridden per-directory
resolutions = [1024]
num_repeats = 1
```

training_config.toml
```toml
dataset = '/path/to/dataset.toml'
# model, training settings, everything else...
```

Compute text embeddings and latents, and cache them:

`python cache_dataset.py --config training_config.toml`

Then, invoking the training script would assume the dataset is already cached beforehand, and use those cached results.

# Requirements
Dumping my thoughts. Not in any real order.
- Images could be on slow network storage.
- Image captions often come in txt sidecar files with same stem as the image.
- Also want to support captions, and other image metadata that could be used in training (e.g. per-image weight), in a more structured format (Parquet file?). In this mode, could have multiple captions per image. Each one logically is a different training example.
- Multi-res training, and multiple captions per images, means there's a one-to-many relationship between source data file and training examples.
- In multi-res training, you need to cache latents at different resolutions. But you only need to (and only should) cache the text embeddings once.
    - Unless, we are training an image editing model, that uses a VLM for text embeddings that takes the reference image as additional input, at the same resolution as the target image. This edge case throws a wrench into things. Could be ignored if there's not a clean/easy solution.
- Speaking of which, we should support image editing models and edit-style datasets. How to structure the data? IDK. You could have multiple reference images. Don't know best / most convenient way to have the user structure their dataset for this.
- Do minimal number of passes over the source files while caching.
    - You already know the buckets before you start. So don't do a pass just to assign images to buckets.
    - One pass for each VAE and text encoder. That's all you need, unless I'm missing something.
    - In fact, even listing the files could take a long time for huge datasets. Do that once and cache the results with fingerprint.
- There will be a --regenerate_cache flag, passed down as a parameter to any code that needs it.
- Legacy code also has a --trust_cache flag. For the new code, invert this behavior: cache will be trusted by default; a new flag can cause the code to list the source files again and check if something changed.
- Want to use a configurable batch size > 1 for calling any VAE / LLM, to ensure good utilization.
- Eventually want the option to support Amazon S3 and/or Cloudflare R2 as the backend storage. Not a core requirement (local disk comes first), but may be worth it to design things in a way where this can be added later.
- You're going to a want it to be a map-style dataset that has a known length, and can arbitrarily index an item.
- Division of the dataset into directories shouldn't functionally change anything. That is, same shape / aspect ratio bucket from different folders should all be (at least logically) shuffled together, same as if it was all from one folder.
- Aspect ratio bucketing is optional. Some models could handle images of different aspect ratios in the same batch (e.g. Transformer that flattens out the image into a sequence, and can have attention masking). But many models can't, and need a single tensor with spatial dimensions. The existing training code doesn't currently support the "no aspect ratio bucketing" mode at all, but I want to start adding it for some models.
- I say "image" a lot but it could be a video. Anywhere you're dealing with a tensor of pixels or latents generically, have a frame dimension. It will just be 1 for images.
- Video datasets will have "frame buckets" as another dimension of bucketing. Unlike aspect ratio, which when varied doesn't change the total pixel count (up to rounding), frame count does directly affect the total video pixel count. So even in a video model that can handle different aspect ratios in the same batch, it won't want to have different frame counts in the same batch (you would have wildly different sequence lengths in that case, which is bad).
- A video model could also support audio. In this case, since we want to minimize passes over the data, the VAE will be a "combined" video/audio VAE object even if those are separate models, so one function call can compute both video and audio latents.
- Dataset caching flow should support Ctrl+C and then just launch again to resume where you left off. Okay if some work gets dropped and needs to be done again, i.e. don't need to "commit" after every single item.
- Dataloader should support resuming from a saved training checkpoint.
- By default, put all cached files inside a "cache" folder in each dataset directory. But allow setting a different cache root dir. If a different cache root, will need some way to uniquely identify each cache folder inside and tie them to the original dataset directories.
- Have some marker or method to know a dataset is fully cached. Training script then has a way to fail if dataset isn't cached yet.
- Write tests to cover core functionality. Make your own testdata, suggested format: images with the resolution and aspect ratio rendered as text in them, in case a human is ever looking at the images or using them for something.
- Don't use the HuggingFace Datasets library for the main cached data. TLDR it requires reading a significant amount of data from disk just to set up a mmap, so is slow to load with large datasets. I had to switch off it in the legacy code. You can use HF Datasets for smaller metadata if you think that's the best option.

# Assumptions
- Single node only, but multi-GPU. All GPUs need to be utilized for computing latents and text embeddings.
- You will have access to a model object (not an nn.Module) that can have methods to get the VAE and text encoder(s), as well as get the functions for computing latents and text embeddings.
    - Calling a provided function to get latents / text embeddings will return a dict. String keys, Tensor or list values. Values have a batch dimension, but might come as a list. If list, don't assume tensor entries, could be arbitrary objects to be serialized and cached. Example: {'text_embeddings': tensor, 'attention_mask': list of tensor or None}
- 20m images is the max practical dataset size someone would use. If anyone is training on 1m+ images, can assume they're on linux.
- You can have ComfyUI as a submodule, and use it for e.g. loading videos with audio as the original code does, or even also loading images if that's convenient. Training script already has ComfyUI as a submodule.
- One video = one cached latent. In the existing training code, PreprocessMediaFile originally supported slicing a video into multiple clips (a one-to-many mapping), but this made other things difficult and was eventually removed.

# Two sampling modes
## Fixed iteration order
The default. Dataset is shuffled. Divided into global batches by resolution bucket or image shape bucket. Round down (drop images). Rounding will happen based on configured training batch size, so this happens at training time. Single fixed iteration order of global batches is determined. This iteration order list could be huge (millions), might take many seconds to compute, so cache it to disk (with fingerprint, so you know if it needs to change, e.g. when user changes batch size). Dataloader will need to keep track of epoch and location in the iteration order, for saving and resuming from checkpoint.

## Random sampling
Training simply randomly samples examples. Want to support per-image sampling weights and per-directory sampling weights. No notion of epoch here. No dataloader state to load when resuming training from a checkpoint.

# Open questions
- If linux, can the filesystem (e.g. ext4) handle 10m images in a folder? If not, shard into a few folders?
- Can the cached latents / text embeddings be individual files on disk? Or is it better to have some other format?
- Best format for the source data when you have an image editing model that could take multiple reference images.
- Use ComfyUI for loading images / videos / audio? In the original code I use it for video/audio, since I couldn't find a clean way to also do audio with only Python libraries.
- Use HuggingFace Datasets library for various metadata, as the legacy code does, or avoid it?

# Goal
Figure out design, write design_doc.md. It should be human readable (I'll be reviewing it), but also detailed enough for another AI agent with empty context to implement everything.