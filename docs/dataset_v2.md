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
# skip_ar_above = 4                 # skip items with a more extreme aspect ratio, in every bucketing mode (inf: no limit)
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

# Inline eval splits (all overridable per [[directory]]; no re-caching when changed):
# eval_size = 1000                  # or eval_fraction = 0.01 (items held out from training)
# eval_train_size = 1000            # or eval_train_fraction = 0.01 (items from remaining training items)
# eval_resolutions = [1024]         # subset of resolutions to evaluate on (default: all)
# eval_name = 'eval'                # eval dataset name; directories with the same name are merged
# eval_train_name = 'eval_train'    # default: '<eval_name>_train'
# eval_seed = 0                     # default: seed

[[directory]]
path = '/data/images'
# control_path = ['/data/ctrlA', '/data/ctrlB']   # reference images, matched by relative path stem
# ref_sizing = 'own_ar'                           # keep the reference images' own aspect ratios; see below
# ref_resolution = 768                            # with own_ar: their resolution (default: the target's)
# mask_path = '/data/masks'                       # masks matched by stem; R channel: 255 = train, 0 = ignore
# metadata_file = 'metadata.parquet'              # or .jsonl; see below
# group = 'refs1'                                 # batches never mix groups; see below
```

Every key except `sampling`, `seed`, `cache_root` and AR on/off can be overridden in a `[[directory]]` table. `path` and
`group` can only be set there.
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

## Reference images

`control_path`, or `refs` in a metadata file, gives each item reference images, for the models that take them (see
[supported models](supported_models.md)). Two settings, at the top level or per directory, determine their size:

- `ref_sizing = 'match_target'`: resized and cropped to the size of the target. For pairs with the same framing, such as
  before / after.
- `ref_sizing = 'own_ar'`: the reference keeps its own aspect ratio, so nothing is cropped. For references that show a
  subject or a style, and can have any shape. They get the resolution of the target, or `ref_resolution` if set.

Without `ref_sizing`, the model's default applies (Flux Kontext and Flux 2: `match_target`). Models that determine the
sizes themselves, such as Qwen-Image-Edit, stop with an error if it is set. With `own_ar`, a batch can hold references of
different sizes, which are padded.

Changing these settings encodes the items with references again (also when setting `ref_sizing` to the default
explicitly). Other items aren't affected, and latents cached with other settings stay in the cache.

## Groups

Directories are pooled: a batch can mix examples from any of them that have the same shape. To keep some apart, give
them a `group` name. A global batch (all micro-batches of a step, on all GPUs) then comes entirely from one group;
directories without `group` form the default group. This is for examples that would need a lot of padding in one batch,
e.g. with different numbers of reference images:

```toml
[[directory]]
path = '/data/edit'
metadata_file = 'one-reference.parquet'
group = 'refs1'

[[directory]]
path = '/data/edit'
metadata_file = 'three-references.parquet'
group = 'refs3'
```

Groups don't change how often an example is used: with `random` sampling that depends only on the weights. With `fixed`
sampling, each group's buckets are rounded down to whole global batches separately, so more examples can be dropped,
which matters most for small eval sets. Changing a group needs no re-caching.

Groups can have their own batch sizes, in the training config:

```toml
micro_batch_size_per_gpu = 8
group_micro_batch_size_per_gpu = {refs1 = 4, refs3 = [[512, 2], [1024, 1]]}
```

They replace `micro_batch_size_per_gpu` and `image_micro_batch_size_per_gpu` for those groups. They are meant for fitting
memory, and don't change how much the examples of a group count:

- How often each example is used stays the same, so a group with smaller batches gets more steps.
- The loss is averaged over each batch, so an example in a smaller batch would have a larger effect on the weights. To
  undo that, the gradients of a group's batches are scaled by its batch size / the default group's at the same
  resolution, here 4 / 8 for `refs1`. Logged losses are not scaled.

So set `micro_batch_size_per_gpu` to what fits without a group, even if every directory has one: it is the reference for
the scale. To give a group more or less weight, use `sampling_weight` or `num_repeats`.

Between resolutions there is no such scaling: with smaller batches for a higher resolution, its examples count for more.

A group with small batches takes many steps for its share of the training, so keep the sizes as close as memory allows.
Eval losses are averages over batches: use one eval batch size for all groups, or give each group its own `eval_name`.

## Inline eval splits

Instead of splitting files on disk into separate eval datasets, you can hold out an `eval` set and/or sample an
`eval_train` set (a fixed subset of the training items, for a seed-stabilized training loss curve) directly in
`dataset.toml`:

- `eval_size` / `eval_fraction` (mutually exclusive at the same level): items held out from training and excluded
  across all resolutions.
- `eval_train_size` / `eval_train_fraction`: items drawn from the remaining training items (always disjoint from
  `eval`; `eval_train_fraction` is a fraction of the remaining training items).
- `eval_resolutions`: optional subset of `resolutions` to evaluate on (useful for multi-res training, e.g.
  `resolutions = [512, 1024]`, `eval_resolutions = [1024]`). Not used with `size_buckets`.
- `eval_name` (default `'eval'`) and `eval_train_name` (default `'<eval_name>_train'`): directories sharing a name
  are combined into one eval dataset; different names are tracked separately. Directories with neither size nor
  fraction set (or overridden to `0`) do not participate in eval.
- `eval_seed` (default `seed`): seed for the deterministic path-hash split.

Splits happen at the item level (so multiple resolutions or caption variants of the same item never leak across train
and eval) using a keyed blake2b hash of each item's relative path, so adding/removing files on `--rescan` keeps the
split stable. Eval splits share the training plan and cache, always run with fixed sampling, `num_repeats = 1`, and
`caption_dropout = 0`, and can be combined with external `eval_datasets` in the training config (names must not
collide). Changing any `eval_*` setting needs no re-caching.

## Cache location

By default each directory's cache is `<path>/cache/`; paths inside are relative, so moving the dataset folder keeps
the cache valid. With `cache_root`, each directory gets `<cache_root>/<name>-<hash of the absolute path>/`; **moving a
dataset then creates a new cache folder** (the old one can be deleted). Each cache folder has a `source.json` naming
its dataset.

## Training-side settings (training config)

`micro_batch_size_per_gpu` (int or `[[resolution, bs], ...]`), `image_micro_batch_size_per_gpu`,
`group_micro_batch_size_per_gpu` (see Groups), `gradient_accumulation_steps`, `caching_batch_size`,
`video_caching_batch_size`, `text_encoder_caching_batch_size`,
`caching_num_workers`, `scan_threads`, `num_dataloader_workers`, `iteration_order_dir`
(default `~/.cache/diffusion-pipe/iteration_orders`).

Pixel-space models (no VAE) decode source files during training. Use `num_dataloader_workers >= 8` per GPU; a
warning is logged when training waits on data for more than 10% of steps.

## Tests

```
uv pip install -r requirements-dev.txt
python -m pytest tests/dataset_v2
```
