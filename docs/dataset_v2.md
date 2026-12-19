# Dataset v2 (caching and loading)

The dataset code `train.py` uses: datasets are cached beforehand with `cache_dataset.py`. Commented example:
`examples/dataset.toml`. Design: `docs/design_docs/dataset_v2_design_doc.md`.

## Workflow

```
python cache_dataset.py --config training_config.toml
```

This lists the source data, computes latents and text embeddings on every local GPU, and writes *plans*. Training
then loads the plans and fails with "dataset not fully cached for this config" if they are missing or stale.

- Ctrl+C at any time, then run the same command again to resume. At most ~30 s of work per GPU is lost.
- Existing listings are trusted. After adding, removing or editing source files or captions, pass `--rescan`; only
  new or changed items are recomputed.
- Changing settings (resolutions, captions, `caption_prefix`, ...) recomputes only what is affected.
- `--regenerate_cache` deletes this model's caches and the listings for the configured directories and rebuilds them.
- A cache written by the previous dataset code for the same model (in `<path>/cache/<model>/`) can't be reused. Caching
  stops with an error if one is found; run with `--regenerate_cache` to delete it and build the new cache.
- `--gc` deletes cached records and plans that the current config doesn't use (asks first; `--yes` to skip).
  Caches only grow otherwise, so that e.g. 512 and 1024 configs over the same data can share one cache.
- `--num_gpus N` (default: all visible GPUs; `0` = CPU).

## dataset.toml

```toml
resolutions = [512]                 # side lengths or [w, h]; several = multi-resolution training
min_ar = 0.5                        # AR bucketing is on if any AR key is set at the top level
max_ar = 2.0
num_ar_buckets = 9                  # or: ar_buckets = [1.0, 1.5] or [[832, 1216], [1024, 1024]] (not mixed)
frame_buckets = [1, 33, 65]         # videos
# size_buckets = [[960, 960, 1], [1280, 704, 1]]   # explicit [w, h, frames] instead of resolutions/AR
video_clip_mode = 'single_beginning'               # or 'single_middle'

caption_prefix = ''
tag_shuffle_variants = 0            # N > 0: each caption becomes N tag-shuffled variants
tag_shuffle_delimiter = ', '
skip_empty_caption = true           # items with no caption source are skipped (false: use '')
caption_dropout = 0.0               # probability of training with the empty caption
# caption_fn = 'my_captions.py:build'              # build captions at training time; see below
# caption_fn_args = {tag_dropout = 0.1}            # keyword arguments for caption_fn

sampling = 'fixed'                  # 'fixed' (epochs) or 'random' (weighted)
num_repeats = 1                     # fixed mode; fractional allowed
sampling_weight = 1.0               # random mode; per-directory multiplier
seed = 0
# cache_root = '/fast/disk/cache'

[[directory]]
path = '/data/images'
# control_path = ['/data/ctrlA', '/data/ctrlB']   # reference images, matched by relative path stem
# mask_path = '/data/masks'                       # masks matched by stem; R channel: 255 = train, 0 = ignore
# metadata_file = 'metadata.parquet'              # or .jsonl; see below
```

Every key except `sampling`, `seed`, `cache_root` and AR on/off can be overridden in a `[[directory]]` table.
Unknown keys are errors (the message maps legacy keys to new ones).

Source layouts: folders searched recursively with `.txt` caption sidecars; uncompressed `.tar` shards (WebDataset
convention; `.tar.gz` is rejected); or a metadata file with columns `file`, `caption` (str or list), `weight`,
`refs` (list of paths), `mask`, `width`/`height`/`frames`/`fps` (size hints), plus any scalar columns, which are passed
through to batches as `batch['extra'][name]`.

Captions in one column per kind (e.g. `short` and `long`, as a captioning tool exports several kinds): set
`caption_columns = ['short', 'long']` on the directory. Each item's non-null values of those columns, in that order,
are its caption variants, like a list in `caption`. It replaces the `caption` column (list `'caption'` too to use
both). A metadata file that gives no item a caption (no `caption` column, no caption files) but has other string
columns, with neither `caption_columns` nor `caption_fn`, is an error rather than training on empty captions.

`caption_fn` builds each example's caption at training time, every time the example is loaded, for captions that
should change from one epoch to the next (random tag dropout, choosing between several caption styles, ...). It is
`'module:function'` (importable from the repo root) or `'file.py:function'` (relative to the dataset config), called in
the dataloader workers as

```python
def build(caption: str, extra: dict, rng: numpy.random.Generator, **caption_fn_args) -> str: ...
```

`caption` is the processed caption (prefix and tag shuffling applied), `extra` the item's extra metadata columns, and
`rng` is seeded by `(seed, step, position in the global batch)`, so runs are reproducible and resume exactly. Examples
emptied by `caption_dropout` skip it. The function must not import model code (that would initialize CUDA in every
worker). Only models that encode captions at training time can use it: Cosmos-Predict2 and Anima with
`cache_text_embeddings = false` in `[model]`. With cached text embeddings, training stops with an error. Changing
`caption_fn` or its arguments needs no re-caching.

## Cache location

By default each directory's cache is `<path>/cache/`; paths inside are relative, so moving the dataset folder keeps
the cache valid. With `cache_root`, each directory gets `<cache_root>/<name>-<hash of the absolute path>/`; **moving a
dataset then creates a new cache folder** (the old one can be deleted). Each cache folder has a `source.json` naming
its dataset.

## Training-side settings (training config)

`micro_batch_size_per_gpu` (int or `[[resolution, bs], ...]`), `image_micro_batch_size_per_gpu`,
`gradient_accumulation_steps`, `caching_batch_size`, `video_caching_batch_size`, `text_encoder_caching_batch_size`,
`caching_num_workers`, `scan_threads`, `num_dataloader_workers`, `iteration_order_dir`
(default `~/.cache/diffusion-pipe/iteration_orders`).

Pixel-space models (no VAE) decode source files during training. Use `num_dataloader_workers >= 8` per GPU; a
warning is logged when training waits on data for more than 10% of steps.

## Tests

```
uv pip install -r requirements-dev.txt
python -m pytest tests/dataset_v2
```
