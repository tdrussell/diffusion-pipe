# Dataset v2: Design Document

Status: Approved (by tdrussell)<br>
Branch: `dataset_v2`<br>
Inputs: `dataset_v2_initial_notes.md` (requirements), the legacy code in `utils/dataset.py`, `utils/cache.py` and `models/base.py` (`PreprocessMediaFile`), and the design discussion summarized in §17.

This document says what to build and why. It is written so that an implementer with no other context can build the whole thing. Where a choice was made deliberately, the reasoning is given so that it isn't undone by accident.

---

## 1. Overview

The new dataset system has three jobs:

1. **Caching** (`python cache_dataset.py --config training_config.toml`): list the source data, compute latents and text embeddings using every local GPU, and store the results in an append-only, content-addressed cache. The run can be stopped with Ctrl+C and resumed by simply running it again.
2. **Planning**: when caching finishes, join the source listing with the cache. The result is a compact *plan*: a table of every training example and where its cached data lives. A plan that exists and matches the current config is the "fully cached" marker.
3. **Training-time loading**: a map-style dataset with a known length. It reads plans with memory mapping, builds batches from bucket-pure global batches (fixed iteration order) or by weighted random sampling, and returns collated batches for this process's data-parallel rank. For pixel-space models (no VAE), it decodes source media on the fly instead of reading cached latents.

### 1.1 Goals
- Scales to about 20M source images. Startup time must not grow with the amount of cached tensor data: open files with memory mapping and never load everything into Python objects.
- Reads the source data the minimum number of times: one listing, plus one media pass (VAE or size probe). Text encoders read only captions, which were collected during listing. The exception is text encoders that consume reference images, which have to read those images again.
- Uses every GPU on the node for caching.
- Trusts existing caches by default. Re-listing only happens on request (`--rescan`).
- Changing or adding source files, captions or settings recomputes only what is affected. This falls out of content-addressed keys (§7).
- Designed so that S3/R2 storage can be added later behind a storage interface (§6).

### 1.2 Non-goals (for now)
- Multi-node training.
- Slicing one video into several clips. One video gives one latent per resolution.
- Random augmentations such as flips or random crops. They become possible for pixel-space models later.
- Backward compatibility with legacy cache files or the HF Datasets cache. A new cache is built. A legacy cache doesn't coexist with a new one for the same model: caching a model fails if `<path>/cache/<model_name>/` holds legacy files, and `--regenerate_cache` deletes them (`legacy.py`). Legacy caches of other models are left alone.
- Integration into `train.py`. That is a separate phase; §15 lists what the trainer will need.

---

## 2. Glossary

| Term | Meaning |
|---|---|
| **Directory** | One `[[directory]]` entry in `dataset.toml`. It is the unit of configuration and of on-disk cache placement. Directories otherwise have **no** functional effect: buckets from different directories are pooled, unless they are in different groups. |
| **Item** | One source media file (an image or a video, possibly a member of a tar file), together with its captions, mask, reference images, weight and extra metadata. One row of the manifest. |
| **Manifest** | Per-directory table of items, produced by listing. Model-independent. |
| **Media entry** | One (item, resolution) pair. Corresponds to one cached latent record (or, for pixel-space models, one "probe" record). |
| **Example** | One (media entry, caption) pair. The thing that appears in a training batch. |
| **Bucket** | Group of media entries that can share a batch. With aspect-ratio (AR) bucketing it is an exact shape `(w, h, frames)`. Without AR bucketing it is `(resolution, frames)`. Directories in different groups never share a bucket. |
| **Group** | Optional name on a directory (`group`). A global batch comes entirely from one group. Directories without one form the default group. |
| **Record** | One serialized blob in the cache: a latent record or a text-embedding (TE) record. |
| **Key** | 128-bit hash identifying a record by its inputs (content addressing). |
| **Store** | Per-directory, per-model, per-kind collection of records: packs plus an index. |
| **Pack** | Large append-only file holding many records. |
| **Plan** | Per-directory, per-config tables that link examples to record locations. Written at the end of caching. |
| **Global batch** | All examples for one optimizer step across all data-parallel (DP) ranks: `micro_bs × grad_accum × dp_world_size`. |
| **Spec** | Declarative description supplied by the model: fingerprints, rounding, encode functions, and so on (§10). |

---

## 3. User-facing configuration

### 3.1 `dataset.toml`

Every key below can be set at the top level. Keys marked **(dir)** can be overridden in a `[[directory]]` table. Keys marked **(top)** are top-level only.

```toml
# ---------------- Resolution / bucketing ----------------
# Training areas, given as square side lengths or [w, h] pairs (area = w*h). Multiple values = multi-resolution training:
# every item is cached and trained at every resolution.
resolutions = [512]                      # (dir)

# Aspect-ratio bucketing. Enabled if ANY of min_ar/max_ar/num_ar_buckets/ar_buckets is set at the TOP LEVEL. (top for on/off)
# If disabled, each item keeps its own aspect ratio (resized to the target area, rounded to the model's multiples),
# and batches only group by (resolution, frames); the model receives lists of differently-shaped tensors.
min_ar = 0.5                             # (dir) width/height
max_ar = 2.0                             # (dir)
num_ar_buckets = 9                       # (dir) geometric spacing between min_ar and max_ar
# ar_buckets = [1.0, 1.5]               # (dir) alternative explicit list: ratios or [w, h] pairs (not mixed: the toml library rejects mixed arrays)

# Video frame buckets. 1 is always added. Videos go to the largest bucket <= their frame count (after framerate
# conversion), and never to bucket 1. Videos that are too short for any bucket > 1 are skipped.
frame_buckets = [1, 33, 65]              # (dir)

# Explicit final sizes instead of resolutions + AR. Mutually exclusive with resolutions/AR keys.
# size_buckets = [[960, 960, 1], [1280, 704, 1]]   # (dir) [w, h, frames]

video_clip_mode = 'single_beginning'     # (dir) or 'single_middle'

# ---------------- Captions ----------------
caption_prefix = ''                      # (dir) prepended to every caption
tag_shuffle_variants = 0                 # (dir) N>0: replace each caption with N tag-shuffled variants (legacy cache_shuffle_num)
tag_shuffle_delimiter = ', '             # (dir)
skip_empty_caption = true                # (dir) items with NO caption source are skipped; false = use ''
caption_dropout = 0.0                    # (dir) probability of replacing the text conditioning with the empty caption at train time
# caption_fn = 'file.py:build'           # (dir) build captions at train time (§12.5); only with uncached text encoders
# caption_fn_args = {}                   # (dir) keyword arguments for caption_fn

# ---------------- Sampling ----------------
sampling = 'fixed'                       # (top) 'fixed' | 'random'
num_repeats = 1                          # (dir) fixed mode only; float allowed (fractional part = seeded random subset)
sampling_weight = 1.0                    # (dir) random mode only; multiplier (see §12.3)
seed = 0                                 # (top) all shuffles and samplers derive from this

# ---------------- Inline eval splits (§12.8) ----------------
# eval_size = 1000                       # (dir) items held out from training; mutually exclusive with eval_fraction at same level
# eval_fraction = 0.01                   # (dir) fraction of valid items in [0, 1)
# eval_train_size = 1000                 # (dir) items from remaining training items; mutually exclusive with eval_train_fraction
# eval_train_fraction = 0.01             # (dir) fraction of remaining training items in [0, 1]
# eval_resolutions = [1024]              # (dir) optional subset of resolutions for eval (default: all)
# eval_name = 'eval'                     # (dir) eval dataset name; directories with the same name are merged
# eval_train_name = 'eval_train'         # (dir) defaults to '<eval_name>_train'
# eval_seed = 0                          # (dir) defaults to seed

# ---------------- Cache placement ----------------
# cache_root = '/fast/disk/dp_cache'     # (top) default: <directory path>/cache

[[directory]]
path = '/path/to/images1'
# control_path = '/path/to/control'      # (dir) str or list[str]: reference images matched by relative path stem (§5.4)
# ref_sizing = 'own_ar'                  # (dir) sizes of reference latents: 'match_target' or 'own_ar' (§8.3). Default: the model's
# ref_resolution = 768                   # (dir) own_ar only: side length or [w, h]. Default: the target's resolution
# mask_path = '/path/to/masks'           # (dir) masks matched by relative path stem
# metadata_file = 'metadata.parquet'     # (dir) relative to path, or absolute; .parquet or .jsonl (§5.3)
# caption_columns = ['short', 'long']    # (dir) take captions from these metadata columns (§5.3)
# group = 'refs1'                        # only in [[directory]]: batches never mix groups (§12.1). Default: no name
```

Validation rules. All of these are errors raised at config load, with a message that names the directory.
- `size_buckets` combined with `resolutions` or any AR key, at the same level.
- Turning AR bucketing on or off per directory. Only the values can be overridden per directory, because a mix would make batches inconsistent.
- Bucketing *mode* across levels: a directory may switch between sized mode (`size_buckets`) and AR mode, because both produce exact shapes. A directory setting `size_buckets` ignores the inherited `resolutions`/AR values, and a directory setting `resolutions` ignores an inherited `size_buckets`. It is an error if the result would mix exact-shape directories with free-mode (no AR bucketing) directories.
- Partial AR keys: unless `ar_buckets` is given, `min_ar`, `max_ar` and `num_ar_buckets` must all be set (after inheritance). `ar_buckets` combined with any of those three (after inheritance): error.
- `num_repeats <= 0`, `sampling_weight < 0`, `caption_dropout` outside `[0, 1)`.
- `num_repeats` set (≠ 1) on any directory in random mode: **warning**, then ignored.
- `sampling_weight` set in fixed mode: **warning**, then ignored.
- Unknown keys: error. This catches typos and stale legacy keys; the message lists the legacy-key mapping from §16.
- A `path` that doesn't exist or isn't a directory. Two `[[directory]]` entries with the same resolved path and the same listing settings: error (almost certainly a mistake; use `num_repeats` instead).
- `.tar.gz` / `.tgz` files found during listing: error, since they can't be read with random access (§5.2).
- Inline eval splits: `eval_size` and `eval_fraction` (or `eval_train_size` and `eval_train_fraction`) both set at the same level; negative sizes, `eval_fraction` outside `[0, 1)`, `eval_train_fraction` outside `[0, 1]`; `eval_resolutions` used with `size_buckets` or not a subset of the directory's `resolutions` (a top-level `eval_resolutions` is ignored on directories that opt out of eval); `eval_name` colliding with `eval_train_name` across active directories, or colliding with an entry in `eval_datasets`; inline eval splits defined inside a standalone `eval_datasets` config.

Duplicate resolutions are removed (exact duplicates only), and the list is sorted.

### 3.2 Training config keys (dataset-related)

```toml
dataset = '/path/to/dataset.toml'
eval_datasets = [{name = 'x', config = '/path/to/eval.toml'}]

micro_batch_size_per_gpu = 1             # int, or [[resolution, bs], ...] (nearest resolution by sqrt(w*h))
image_micro_batch_size_per_gpu = 4       # optional; used for buckets with frames == 1
group_micro_batch_size_per_gpu = {refs3 = 1}   # optional; group = int or per-resolution list; overrides both above
gradient_accumulation_steps = 1

caching_batch_size = 8                   # VAE batch size for images
video_caching_batch_size = 1             # VAE batch size for videos
text_encoder_caching_batch_size = 32     # defaults to caching_batch_size
caching_num_workers = 8                  # CPU decode workers per GPU during caching
scan_threads = 4                         # I/O threads for listing (caption reads, tar headers); default: 1 on a
                                         # spinning disk (sysfs `queue/rotational`), else 4
num_dataloader_workers = 2               # training-time workers per rank (pixel-space models want more)
```

### 3.3 CLI

`cache_dataset.py --config training_config.toml [--regenerate_cache] [--rescan] [--num_gpus N] [--gc]`

- Default: trust existing listings and caches, compute only missing records, and write plans.
- `--rescan`: list every directory again, compare against the existing manifest, and print added/removed/changed counts. Only new or changed items get computed.
- `--regenerate_cache`: delete this model's stores, plans and the listing for every directory in the config, plus this model's legacy cache files in `<path>/cache/<model_name>/`, then rebuild from scratch. Without it, caching fails if this model has a legacy cache. It is passed as a parameter to every function that needs it (no globals).
- `--gc`: delete records that the current config doesn't reference, along with plans other than the current ones (§7.6). Prints what it will delete and asks for confirmation; `--yes` skips the prompt.
- `--num_gpus`: defaults to all visible CUDA devices. If 0 or no CUDA is available, runs on CPU with one process. Tests use CPU with 2 processes (§14).

The training script takes no rescan or regenerate flags. It loads plans and **fails** with an actionable error if any plan is missing or stale: "dataset not fully cached for this config; run `python cache_dataset.py --config ...`".

---

## 4. Architecture

```
                      cache_dataset.py (spawns 1 process per GPU)
  dataset.toml ─┐
                ▼
  [config.py] resolve per-directory settings
                │
                ▼
  [scan.py] rank 0 lists each directory ──► manifest (Arrow IPC, model-independent)
                │ barrier
                ▼
  [caching.py] MEDIA PASS (all ranks, items strided by rank)
     DataLoader workers: read+decode+bucket+resize (media.py, buckets.py)
     main loop: group by shape → spec.encode_latents (or probe only) → records
                │                      └─► [store.py] packs + index segments (per writer)
                ▼ barrier, rank 0 merges indexes
  [caching.py] TEXT ENCODER PASS × N (all ranks)
     captions from manifest (+ refs decoded by workers if the TE uses refs)
                │                      └─► [store.py]
                ▼ barrier, merge
  [plan.py] each rank joins its item partition → plan fragments; rank 0 concatenates
                ▼
  plan files (per directory)  = "fully cached" marker

                      train.py
  [training_dataset.py] load plans (mmap) → global bucket table → sampler
     fixed:  iteration order (cached by fingerprint) + per-epoch batch permutation
     random: bucket choice ∝ mass/GBS, then weighted draw within the bucket, RNG seeded by step
     __getitem__(step) → this rank's examples → read records / decode pixels → collate
```

### 4.1 Package layout

All new code lives in a new top-level package `dataset_v2/`. It must **not** import `deepspeed`, `utils/*`, `models/*` or `train.py`. It may import ComfyUI only lazily, inside the video decode path, so that image-only use and the tests don't pay for the import.

```
dataset_v2/
  __init__.py
  config.py            # parse/validate dataset.toml → DatasetConfig, DirectoryConfig (dataclasses)
  storage.py           # Storage interface + LocalStorage
  scan.py              # listing → manifest; rescan diff; tar member indexing
  media.py             # decode (PIL / ComfyUI), probe, crop+resize, framerate, audio, masks, refs
  buckets.py           # bucket enumeration and assignment (pure functions)
  keys.py              # canonical hashing → 128-bit keys
  records.py           # record (de)serialization
  store.py             # pack writer/reader, index segments, merge, locking
  spec.py              # DatasetSpec, TextEncoderSpec, LatentEncodeBatch, TextEncodeBatch, RefSizing
  caching.py           # pass orchestration (distributed), batching queues
  plan.py              # building, writing and loading plans
  sampling.py          # fixed iteration order, random sampler
  training_dataset.py  # map-style TrainingDataset, collate, DataLoader wrapper, state_dict
cache_dataset.py       # CLI entry point (repo root)
tests/dataset_v2/      # pytest suite + test-data generator + fake model specs
```

Dependencies: `torch`, `numpy`, `pyarrow`, `Pillow`, `av` (PyAV), `hashlib` (stdlib), and ComfyUI for video and audio. These are all already installed in `.venv`. `pytest` is a dev dependency, listed in `requirements-dev.txt`. **No HF Datasets.** torchaudio is not used: no version matching the installed torch is available, so audio resampling uses PyAV's `AudioResampler` (as ComfyUI does).

---

## 5. Source data and listing

### 5.1 Layouts we accept
1. **Folder with sidecars.** Media files with `.txt` captions that share the filename stem (`foo.jpg` + `foo.txt`). The folder is searched **recursively**, so users can split large datasets into subfolders.
2. **Tar shards.** Any uncompressed `.tar` file found during the recursive search is treated as a container. Its members follow the same conventions: a media member `x/foo.jpg` and a caption member `x/foo.txt` in the same tar. This is the WebDataset convention.
3. **Metadata file** (`metadata_file`). A Parquet or JSONL file that lists items explicitly, along with captions, weights, reference images, masks, size hints and extra columns (§5.3). When it is set, it defines the item list and the directory is not searched for media. Its paths can point at plain files or tar members.

Folders and tar files can be mixed in one directory.

### 5.2 Unified relative path ("item path")
Every item, mask and reference has a path relative to its root directory. A tar member's path is the tar's relative path followed by the member name: `shards/0001.tar/foo.jpg`. Member names are normalized the way `posixpath.normpath` treats metadata file paths: `.` and empty components are dropped, so a tar made with `tar -cf x.tar .` (names like `./foo.jpg`) gives `x.tar/foo.jpg`. Members with `..` in the name are skipped, and if a name appears more than once in a tar, the last entry wins. To resolve a path, walk its components; the first component that ends in a registered container suffix (currently only `.tar`, see §6.1) and is a regular file is the container, and the rest is the member name. The *stem key* used for matching is the item path without its final extension (`shards/0001.tar/foo`).

For each tar member, listing records `(data_offset, data_size)` (`TarInfo.offset_data`, `TarInfo.size`). Reading a member is then a single byte-range read of the tar file: no extraction, and it works the same way over S3 later. Listing a tar walks only its headers; for an uncompressed tar, `tarfile` seeks past member data. Compressed tars are rejected (§3.1).

What listing includes and excludes:
- Extensions are matched case-insensitively. Image: `.jpg .jpeg .png .webp .bmp .tif .tiff .avif` (`.avif` only if Pillow supports it). Video: `.mp4 .mov .mkv .webm .avi .m4v .gif`. Everything else is ignored as media (`.txt` files are read as captions).
- Animated WebP: the media pass detects it and records it as skipped (legacy behavior was an error).
- Excluded from the search: hidden files and folders (leading `.`), the directory's own `cache/` folder (only when the cache is at its default location), and `metadata_file` itself.

### 5.3 Metadata file schema
Parquet, or JSONL with one JSON object per line.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `file` | str | yes | Item path (§5.2), relative to the directory or absolute under it |
| `caption` | str or list[str] | no | If missing or null, fall back to the `.txt` sidecar, then `skip_empty_caption` |
| `weight` | float | no (1.0) | Per-image sampling weight. Used only in random mode; ignored in fixed mode |
| `refs` | list[str] | no | Reference images, in order; paths as for `file`. Can't be combined with `control_path` |
| `mask` | str | no | Mask image path. Takes precedence over `mask_path` |
| `width`, `height`, `frames`, `fps` | int/float | no | Size hints. If all needed hints are present, pixel-space models skip the probe (§8.3). VAE models ignore them |
| anything else | scalar (bool/int/float/str) | no | Passed through to training batches under `batch['extra'][col]` |

Files listed in the metadata file but missing on disk: warning with a count, and the item is dropped.

**Captions in several columns** (`caption_columns`, per directory). A list of metadata columns, e.g.
`['short', 'long']`, one per caption kind, as captioning tools export them. An item's captions are
the non-null values of these columns, in the order listed: the same caption variants a list-valued `caption` gives.
An item with none of them falls back like a null `caption` (sidecar, then `skip_empty_caption`). The listed columns
are not passed into `extra`; unlisted columns are, as usual. It replaces the `caption` column: a metadata file with
captions in `caption` that `caption_columns` doesn't list is an error (list `'caption'` to use both). Also errors:
a listed column the file doesn't have (typos), and reserved columns (`file`, `weight`, ...). It is part of the
listing settings, so changing it re-lists the directory; directories without it keep their `listing_fp` and `d_hash`.

Without `caption_columns` or `caption_fn`, a metadata file that gives no item a caption (no `caption` values, no
caption files) but has other string columns is an error, so that a multi-kind caption export can't silently train
on empty captions. It's checked whenever the listing is used, cached or not, since `caption_fn` and new caption
files don't change the listing. A file with no captions and no string columns (e.g. only weights) is allowed.

### 5.4 Reference images (edit datasets) and masks
- `control_path = '/dir'` or `['/dirA', '/dirB']`. For each item, reference *k* is the file in `control_path[k]` whose stem key equals the item's stem key, with any image extension. Control folders are searched recursively too, and tar members work. A missing reference is an **error** that names the item; it is a data bug. For a variable number of references per item, use the `refs` column of a metadata file.
- `mask_path`: matched by stem key in the same way. A missing mask means no mask for that item. Missing masks are counted and reported once per directory, not once per file.
- Masks must have the same pixel size as their item. Otherwise the item is skipped with reason `mask_size_mismatch` (legacy raised an error; per §8.3, a single bad file is never fatal). The mask value is the R channel: 255 = train, 0 = ignore.

### 5.5 Captions
For each item, in priority order: the metadata `caption` column, then the `.txt` sidecar (whole file, `.strip()`ed; an empty file means the caption `''`), then none. With no caption: skip the item if `skip_empty_caption`, otherwise use `['']`. Listing does **not** apply `skip_empty_caption`: the manifest keeps every item, with `raw_captions = []` meaning "no caption source". The setting is applied when caching and planning (it is part of `plan_fp`), so changing it doesn't require re-listing. Captions are **read during listing** (with `scan_threads` parallel reads), so no later pass touches the caption files.

The manifest stores **raw** captions. Processing happens later and is cheap and deterministic (§9.4), so changing `caption_prefix` doesn't require re-listing.

### 5.6 Manifest format
Per directory: `<cache_dir>/listing/<listing_fp>/manifest.arrow` (Arrow IPC file format, uncompressed, opened with `pa.memory_map`), plus `manifest.json`:
```json
{"manifest_id": "<uuid4 hex>", "listing_fingerprint": "...", "num_items": 123, "created": "...", "skipped": {"missing_ref": 0, ...}}
```
`listing_fp` = hash of the settings that affect listing: the resolved `path`, `control_path` list, `mask_path`, `metadata_file` (plus its size and mtime), `caption_columns` (only when set), and the listing code version.

Columns (one row per item; row number = `item_idx`):

| Column | Arrow type | Notes |
|---|---|---|
| `path` | string | item path |
| `container_offset`, `container_size` | int64 | tar member byte range; -1 for plain files |
| `size`, `mtime_ns` | int64 | plain file: its own stat. Tar member: the tar's mtime, and the member's size |
| `media_type` | int8 | 0 = image, 1 = video (from the extension) |
| `raw_captions` | list<string> | |
| `weight` | float32 | |
| `mask` | string (nullable) | resolved mask path |
| `refs` | list<string> | resolved reference paths (empty if none) |
| `ref_revisions`, `mask_revision` | list<binary(16)>, binary(16) nullable | revision hashes (§7.1) of refs and mask |
| `hint_width`, `hint_height`, `hint_frames`, `hint_fps` | nullable | from the metadata file |
| `extra_*` | as given | pass-through columns |

Items are sorted by `path`, so the order is deterministic.

**Trust and rescan.** If a manifest exists for `listing_fp`, it is used as-is. With `--rescan`, the directory is listed again and compared with the existing manifest using `(path, size, mtime_ns, container_offset)`, plus the refs, mask and captions. If nothing changed, the old manifest (and its `manifest_id`) is kept. Otherwise a new manifest with a new `manifest_id` is written atomically, replacing the old one. Changed items get a new revision hash, so their keys change automatically; no explicit invalidation is needed.

Listing parallelism: `os.scandir` recursion runs in a thread pool. `stat`, caption reads and tar header walks go through the same pool, which is I/O bound and benefits a lot from concurrency on network storage. A tqdm progress bar shows files found.

---

## 6. Storage abstraction

All file I/O for source data and caches goes through `Storage`, so that `s3://` / `r2://` can be added later without touching other modules.

```python
class Storage(Protocol):
    def list_dir_recursive(self, root: str) -> Iterator[FileStat]          # FileStat(relpath, size, mtime_ns, is_dir)
    def stat(self, path: str) -> FileStat | None
    def read_bytes(self, path: str, offset: int = 0, length: int | None = None) -> bytes
    def open_read(self, path: str) -> BinaryIO                             # seekable
    def write_atomic(self, path: str, data: bytes) -> None                 # tmp + fsync + rename
    def open_append(self, path: str) -> AppendWriter                       # write(bytes)->offset, flush_durable()
    def delete(self, path: str) -> None
    def makedirs(self, path: str) -> None
```

`LocalStorage` details:
- `read_bytes` uses `os.pread` on a per-process LRU cache of open file descriptors (default 256 entries). Opening a file per read is slow on network filesystems.
- The descriptor cache is keyed by PID, so DataLoader workers forked after first use never share descriptors.
- `write_atomic` writes `path.tmp.<pid>`, fsyncs, renames, then fsyncs the directory.

Notes for a future object-store backend: packs map to objects, and a record read is a ranged GET. Append-only writing maps to multipart upload of a pack, plus small segment objects. Nothing in the design requires in-place modification.

### 6.1 Source reader
`Storage` moves bytes; it knows nothing about containers. Every read of **source** data (media, captions, masks, references, metadata files) goes through `SourceReader` in `scan.py`/`media.py`. Listing, the media pass and pixel-space training loading never call `Storage.read_bytes` on source paths directly.

```python
class SourceReader(Protocol):
    def read_item(self, row: ManifestRow) -> bytes                 # a plain file, or a member via its byte range
    def read_path(self, path: str) -> bytes                        # masks, refs, sidecars, metadata file
    def list_container(self, path: str) -> Iterator[MemberInfo]    # MemberInfo(name, data_offset, size)
```

The only implementation for now handles plain files and uncompressed tar. Which suffixes count as containers is a registry (`CONTAINER_SUFFIXES = {'.tar': TarHandler}`), not literal `.tar` checks scattered through the code. These seams exist so that source encryption and compressed tars (§18) can be added as new handlers without a refactor. Decoded source data is only ever held in memory, never written to temp files.

---

## 7. Keys, fingerprints, cache layout

### 7.1 Hashing
`keys.py` provides `h128(*parts) -> bytes` (16 bytes): `hashlib.blake2b(digest_size=16)` over a canonical encoding. Each part is type-tagged and length-prefixed; ints are 8-byte little-endian; floats are `repr()` strings so values round-trip; tuples and lists are recursive. Never use Python `hash()` or `str(dict)`.

- **Item revision** = `h128('rev', path, size, mtime_ns, container_offset)`. Refs and masks have their own revisions, computed the same way.
- **Model fingerprints** come from the spec (§10): `spec.latent_fingerprint` and `te.fingerprint` for each text encoder. Each is a string the model builds from its name, every config value that affects that encoding (checkpoint identity, dtype, prompt template and so on), and a `cache_version` integer the model author bumps when the encode code changes. **Namespaces are per model**: encodings are never shared between models, even if they use the same VAE or text encoder.
- **Latent key** (one per media entry) = `h128('latent', latent_fp, item_rev, ref_revs, mask_rev, target_rule)`.
  `target_rule` is the bucketing rule for *this resolution*, not the resulting shape, which isn't known until the media is decoded: `('ar', area, ar_list, frame_buckets, clip_mode)`, `('free', area, frame_buckets, clip_mode)` or `('sized', size_buckets, clip_mode)`. Rounding multiples, framerate, audio rate and the model's reference sizing are part of `latent_fp`, because the spec owns them. If the directory sets `ref_sizing`, its `RefSizing.key()` is added for items with references; other keys don't change.
- **TE key** = `h128('te', te_fp, processed_caption, is_video, ref_part, res_part)`.
  `ref_part` = `(ref_revs, ref_sizing)` if the text encoder uses references, else `()`. `res_part` = `(w, h, frames)` of the media entry if the text encoder depends on resolution, else `()`.
  Identical captions collapse to a single record. The empty caption `''` (for each `is_video` value that occurs) is always cached, for caption dropout (§12.5), except for text encoders with `depends_on_resolution`: they have no resolution-free empty-caption record, and their uncond records are cached per media entry shape only when `caption_dropout > 0` (§9.5). The empty caption is exactly `''`; `caption_prefix` is not applied to it.

### 7.2 Cache directory placement
- Default: `<directory path>/cache/`.
- With `cache_root`: `<cache_root>/<sanitized basename>-<first 12 hex chars of h128(resolved absolute path)>/`.
- Both locations contain `source.json` = `{"path": "<resolved absolute path>"}`, so a human can tell which cache folder belongs to which dataset. In default placement, moving the dataset keeps the cache valid, because all stored paths are relative. With `cache_root`, a moved dataset gets a new cache folder; document this.
- If the dataset folder isn't writable and `cache_root` isn't set: error suggesting `cache_root`.

```
<cache_dir>/
  source.json
  listing/<listing_fp>/manifest.arrow, manifest.json
  <model_name>/
    .lock                              # flock held by rank 0 during cache_dataset.py
    latents/                           # "media" store (latent records, or probe-only records for pixel-space models)
      packs/<writer_id>-<seq>.pack
      segments/<writer_id>-<seq>.seg.arrow
      index.arrow, index.json          # merged, sorted index; index.json has the pack table
      skipped.jsonl                    # human-readable list of skipped items and reasons
    te_<i>_<te_name>/                  # one store per text encoder
      packs/ segments/ index.arrow index.json
    plans/<plan_fp>/                   # §11
```

### 7.3 Record format (`records.py`)
A record serializes `dict[str, Value]`, where `Value` is a Tensor, `None`, a JSON scalar, a list or dict of Values, or any picklable object.
```
magic b'DPR1' | u32 header_len | header (UTF-8 JSON) | zero padding to 64-byte boundary | tensor bytes (each block 64-byte aligned)
header = {"tree": <structure>, "tensors": [{"dtype": "bfloat16", "shape": [..], "offset": n, "nbytes": n}, ...],
          "pickles": [{"offset": n, "nbytes": n}, ...]}
```
In `tree`, dicts and lists stay as they are. A tensor leaf becomes `{"__t": i}` and a pickled leaf becomes `{"__p": i}`; JSON scalars and `null` are stored as-is.

Encoding: `t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()`. This handles bf16, which numpy doesn't support.

Decoding: `torch.frombuffer(buf, dtype=uint8, offset, count).view(dtype).reshape(shape)`. Decoding must return tensors that own their memory: call `.clone()` once on the full buffer (one copy), never on views into a reused buffer.

Round-trip tests must cover bf16/fp16/fp32/int64/bool, 0-dim tensors, empty tensors, `None` inside lists, nested lists, and pickled objects.

Unbatching model outputs: tensor values are split on dim 0; list values are indexed. Values that aren't length B are an error naming the key.

Reserved keys that model outputs must not use: `mask`, `pixels`, `caption`, `is_video`, `extra`, `bucket`, `grad_scale`, `audio_pixels`, `ref_pixels`. Tuples in model outputs are stored as pickled leaves. Latent and TE output keys must not collide with each other either. Both are checked on the first batch of each pass, with an error naming the colliding key.

### 7.4 Packs, index segments, commits (`store.py`)
- Each writer (one per rank per run) has `writer_id = <uuid4 hex[:12]>`. It appends records to `packs/<writer_id>-<seq>.pack` and rolls over to a new pack at `pack_size_bytes` (default 2 GiB).
- **Commit** every `commit_interval_s` (default 30 s), at pass end, and on KeyboardInterrupt:
  1. Flush and fsync the pack.
  2. Write `segments/<writer_id>-<seq>.seg.arrow` atomically, containing the records added since the last commit: `key_hi:u64, key_lo:u64, pack:string, offset:u64, length:u32, status:u8, w:u32, h:u32, frames:u32, has_mask:bool, src_w:u32, src_h:u32`. `status` is 0 = ok, 1 = skipped; skipped records have length 0, and their reason goes to `skipped.jsonl`. `w`/`h`/`frames` are the target size, `src_w`/`src_h` the item's own size before cropping and resizing; all are zero for TE stores.

  Bytes after the last committed record in a pack are garbage and are simply never referenced. A resumed run never appends to an old pack; it always starts a new writer.
- **Index**: `index.arrow` holds the same columns, sorted by `(key_hi, key_lo)` and deduplicated (first occurrence wins). Pack names are replaced by `pack_id:u32` in the table, with the id-to-filename table in `index.json`.
  **Merge** (rank 0, after each pass and at the start of a run): read index + all segments, dedupe, sort, `write_atomic` the new index + json, *then* delete the merged segments. A crash in between only leaves duplicates, which the next merge removes.
- **Lookup**: `KeyIndex` loads `key_hi`/`key_lo` as numpy arrays (memory-mapped through Arrow), runs `searchsorted` on `key_hi`, and checks `key_lo` across the equal range. `contains_many(keys) -> bool mask` and `locate_many(keys) -> row indices (-1 if missing)` are vectorized. During a pass, each writer also keeps a Python `set` of keys it has written, so duplicates within a run are skipped.
- **Locking**: rank 0 holds `fcntl.flock(LOCK_EX | LOCK_NB)` on `<cache_dir>/<model_name>/.lock` for the whole run. If it can't get the lock: "another cache_dataset.py is running on <dir>". Training doesn't lock, because it only reads immutable packs and plans.

### 7.5 Fingerprint of a plan
`plan_fp = h128('plan', manifest_id, resolved directory settings (resolutions, AR, frames, size_buckets, clip mode, caption processing settings including `skip_empty_caption`, caption_dropout > 0), latent_fp, [te_fp...], plan code version)`. Batch size, repeats, sampling weights and seed are **not** part of it, because they only affect sampling (§12).

### 7.6 Garbage
Stores only grow. That is deliberate: two configs that share a directory (say, 512 and 1024 training) coexist in one store. `--gc` builds the set of records referenced by the *current* config's plans, deletes packs that hold no referenced record (and their index rows), and deletes plans other than the current ones. It always prints sizes before deleting. Compaction (rewriting partially referenced packs) is deferred (§18).

---

## 8. Media decoding and preprocessing (`media.py`, `buckets.py`)

### 8.1 Pixel tensor convention
Every pixel tensor has a frame dimension: `uint8 [C=3, F, H, W]`. Batches are `uint8 [B, 3, F, H, W]`. Models convert with `x.float() / 255` (and `*2-1` if they need it). This applies to `encode_latents` inputs during caching and to training-time `pixels` for pixel-space models. Keeping uint8 makes inter-process transfer 4× cheaper.

Audio: `float32 [channels, samples]` at `spec.audio_sample_rate`, or `None`.
Mask: `uint8 [H, W]` per item. Training batches turn it into `float32 [B, H, W]` in `[0, 1]`.

### 8.2 Bucketing (`buckets.py`, pure and unit-tested)
Inputs: the resolved directory settings, the spec's `round_w`, `round_h` and `round_frames`, and an item's `(w, h, frames, is_video)`.

- **Frame bucket list**: add 1, then map each value through `align_frames(f) = ((f - 1) // round_frames) * round_frames + 1`, then sort and dedupe. Warn once if alignment changed any value.
- **Frame bucket choice**: images get 1. Videos get the largest bucket `fb > 1` with `fb <= frames`; if there is none, skip the item (`too_short`).
- **AR mode**: `ars` = `geomspace(min_ar, max_ar, num_ar_buckets)` or the explicit `ar_buckets`, rounded to 3 decimals, deduped and sorted. Pick the bucket with the smallest `|log(w/h) - log(ar_i)|`. For each resolution with area A: `bw = round_to_multiple(sqrt(A * ar), round_w)` and `bh = round_to_multiple(A / sqrt(A * ar), round_h)`. Bucket = `(bw, bh, fb)`. The full set of buckets can be enumerated from the config alone, for logging.
- **Free mode** (AR bucketing off): `bw`/`bh` are computed in the same way using the item's own `ar = w/h`. Bucket key = `('free', A, fb)`; the shape is per item.
- **Sized mode**: legacy algorithm. Sort `size_buckets` by frames, descending. Rank candidates by AR distance with a stable sort, and take the first where `frames >= fb`, also requiring `fb > 1` for videos. If none fits, skip.
- **Aspect ratio limit** (all modes): items whose own `max(w, h) / min(w, h)` is above `skip_ar_above` (default 4) are left out when building the plan (`extreme_ar`), using the original size stored in the latent index (`src_w`, `src_h`). The limit is in the plan fingerprint but not in the latent key, so changing it re-encodes nothing.
- `round_to_multiple(x, m) = max(m, int(round(x / m)) * m)`. Never 0.

### 8.3 Decoding and the probe
- **Images**: `PIL.Image.open(BytesIO or path)`. *Probe* means reading `.size` without loading the pixels (header only). *Decode* means `convert_crop_and_resize(img, (bw, bh))`: if the image has transparency, convert to RGBA and composite on white; convert to RGB; then `ImageOps.fit` (center crop then resize, the legacy behavior). Apply EXIF orientation (`ImageOps.exif_transpose`) **before** both probing and resizing. The legacy code didn't do this, which is a bug for phone photos. The probe must report the post-transpose size.
- **Videos**: ComfyUI `InputImpl.VideoFromFile(path or BytesIO)`, imported lazily.
  - *Probe*: `get_dimensions()`, `get_frame_count()`, `get_frame_rate()`. For `.mkv` (and any container that reports 0 frames), fall back to a full decode. The probe decodes the first frame to honor rotation metadata (phone videos), because decoding applies the rotation.
  - Frames after framerate conversion = `int(src_frames * spec.framerate / src_fps)`.
  - *Decode*: compute the needed clip window first (`single_beginning`: start 0; `single_middle`: centered), in source time, with a small margin. Decode only that window, using `VideoFromFile(..., start_time=, duration=)` / `as_trimmed`. Then resample frames with `linspace` indices (legacy `convert_framerate`), cut exactly `fb` frames, and crop/resize each frame like an image.
  - Audio (if `spec.audio_sample_rate`): take the waveform from the same components, resample with PyAV's `AudioResampler` if the rate differs, and cut the window that matches the video clip. If it is short, zero-pad and count a warning (legacy behavior).
  - Videos for a model with `supports_video=False`: skip (`video_unsupported`).
- **References**: decoded like images. Videos as references aren't supported (error). Two files with the same stem key in one control or mask folder: error. Sizing follows `RefSizing` (§10): `match_target` resizes to the item's `(bw, bh)`, and `own_ar(area)` resizes to the reference's own AR at `area` (without one: the area of the target), rounded to the spec's multiples (or to `round`, if set). The spec has the default for latents; a directory can replace it with `ref_sizing` and `ref_resolution` if the spec sets `ref_sizing_configurable`, otherwise setting them is an error. They don't apply to text encoders.
- **Errors**: any decode exception skips the item, with reason `decode_error: <exception type>: <message>` written to `skipped.jsonl` and a count in the summary. Errors are never fatal for a single file.

`preprocess_item(item_row, target, spec, storage) -> MediaTensors(pixels, audio, mask, refs)` is **the single function** used by both caching and pixel-space training. That guarantees pixel models see exactly what a VAE model would have encoded.

---

## 9. Caching pipeline (`caching.py`, `cache_dataset.py`)

### 9.1 Process model
`cache_dataset.py` parses the configs, constructs the model object **without** loading diffusion-model weights, gets the spec (§10), and then `torch.multiprocessing.spawn`s `num_gpus` workers. The CLI resolves the spec with a lazy dispatch on `model.type` that calls the model's `get_dataset_spec()`; until a model implements it (trainer integration), the CLI fails with a clear error for that model. The work itself is done by a library entry point in `caching.py` that takes a spec object directly, which is what tests call with fake specs. Each worker:
1. Sets its device and initializes a `gloo` process group (TCP on localhost with a free port chosen by the parent). The group is used only for barriers and small broadcasts.
2. Runs the passes below. Rank 0 does every single-writer step: listing, merges, plan concatenation, locking.

This replaces the legacy design of a coordinator process, `multiprocess.Manager` queues and pipes, and HF `map`. Every rank owns its GPU, its decode workers and its writers, and nothing is sent between processes except barriers.

**Datasets in one run**: the training dataset plus every eval dataset. Directories are deduped by `(cache_dir, listing_fp)` for listing. Work units are deduped by key, so a directory used by two datasets at the same settings is encoded once.

### 9.2 Item partitioning
Every rank enumerates the same list of work groups, in deterministic order, and takes the groups where `global_group_counter % world == rank`. For now a work group is a single (directory, item_idx). Keep the partitioning code in terms of groups, so that a later change can group all members of one container (§18) without touching the rest of the pass. Within a rank, the DataLoader workers further split their share by `worker_id`. Each rank computes keys **only for its own partition**; hashing is the main Python cost at 20M items, and this spreads it across ranks.

Because partitioning is recomputed from scratch each run, a resumed run can use a different number of GPUs.

### 9.3 Media pass
For each rank's items, the missing work is the set of media entries whose latent key is not in the index. Work unit = **one item** with its list of missing resolutions, because one decode serves every resolution.

1. Load the VAE (`spec.load_vae(device)`). Skip this step for pixel-space models.
2. `DataLoader(IterableDataset(work units), num_workers=caching_num_workers, batch_size=None, prefetch_factor=4)`. Each worker reads the bytes, probes, assigns buckets, and, for VAE models, decodes and resizes once for each missing resolution, plus refs and mask. It yields a list of `PreparedEntry(key, bucket_shape, pixels, audio, mask, refs, is_video, ...)` or a `Skipped(key(s), reason)`.
   **Pixel-space models**: only probe, or skip the probe when the metadata hints are complete. Yield entries with no tensors; they become probe-only records (`length=0` in the pack, `w/h/frames` filled in the index).
3. The main loop keeps **shape queues**, keyed by `(pixel shape, ref shapes)`. When a queue reaches its batch size (`video_caching_batch_size` if frames > 1, else `caching_batch_size`), stack it, move it to the device, call `spec.encode_latents(LatentEncodeBatch)`, unbatch, add `mask` (uint8) to each record if present, and append to the store.
   **Memory bound**: if the total bytes queued exceed `max_pending_bytes` (default 4 GiB), flush the queue with the most items, even though it isn't full. In free-AR mode most shapes are unique, so batches are mostly of size 1; that is inherent to models that need per-item shapes.
   **Open files**: a tensor received from a DataLoader worker holds a file descriptor while it stays in shared memory, and the queues can hold thousands of items. So the main process copies each item into ordinary memory on arrival (`caching._load`, also used for the references of text encoders); only the prefetched items hold descriptors.
   At the end, flush every queue.
4. Commit, barrier, rank 0 merges, barrier. Unload the VAE (`spec.unload_vae()`).

A progress bar per rank, or only on rank 0 with totals gathered, shows items done out of total, starting from the number already cached.

### 9.4 Caption processing (deterministic)
`process_captions(raw_captions, item_path, dir_cfg) -> list[str]`:
1. If `tag_shuffle_variants = N > 0`, each raw caption *c* (index *j*) becomes *N* variants. Variant *v* is *c* split on the delimiter, shuffled with `random.Random(int.from_bytes(h128('tags', item_path, j, v)[:8]))`, and joined again.
2. Prepend `caption_prefix`.

Training needs the same text, but reads it from the plan (§11) instead of recomputing it.

### 9.5 Text encoder passes
For each text encoder *i* that has `cached=True`:
1. The rank builds `(te_key, caption, is_video, refs?, target_size?)` for its item partition. `target_size` comes from the merged latents index, which is why TE passes run after the media pass. It also adds the empty-caption keys (not for `depends_on_resolution` encoders), and, if `caption_dropout > 0`, uncond keys: `('', refs)` for each item if the text encoder uses references, and `('', is_video, (w, h, frames))` for each media entry if it depends on resolution (§12.5). Then it dedupes within the rank and drops keys already in the index. Duplicates *across* ranks, such as a common caption, may be computed twice; merge dedupes them.
2. If the text encoder uses references, a DataLoader decodes them (same worker setup as §9.3). Otherwise everything stays in the main process; no source reads at all. A reference that fails to decode here (possible for pixel-space models, whose media pass doesn't decode references) is recorded as a skipped TE record, and planning drops that item with a count.
3. Sort the pending work by caption length in chunks of `64 × batch_size` (less padding waste), batch by `text_encoder_caching_batch_size`, call `te.encode(TextEncodeBatch)`, unbatch, append.
4. Commit, barrier, merge, unload.

### 9.6 Plans
After all passes, each rank builds the plan fragment for its item partition (§11.2), writes it to `plans/<plan_fp>/fragments/rank<r>.arrow`, and hits a barrier. Rank 0 concatenates the fragments in item order, writes the final plan files atomically, deletes the fragments, and **writes `plan.json` last**. `plan.json` is the completion marker. If any required key is missing at this point, building the plan fails loudly; that would be a bug.

### 9.7 Interruption and regeneration
- **Ctrl+C**: SIGINT reaches every rank. Each rank catches `KeyboardInterrupt`, shuts its DataLoader down, does a best-effort commit, and exits; the parent joins them and exits nonzero. A hard kill loses only uncommitted work, at most about `commit_interval_s` per writer. Running again resumes, because work selection is "keys not in the index".
- **`--regenerate_cache`**: before anything else, rank 0 deletes `<model_name>/` and `listing/` for every directory in the config, then proceeds as usual.
- **End-of-run summary** (rank 0), per directory: number of items, items skipped by reason, media entries per bucket, and examples. The bucket table gets an extra column for examples that would be dropped by rounding at the configured batch sizes, if they are known.

---

## 10. Model interface (`spec.py`)

Models implement `get_dataset_spec() -> DatasetSpec`. This is the **only** coupling between models and the dataset code. Legacy model methods (`get_call_vae_fn`, `get_preprocess_media_file_fn`, ...) are replaced by it during integration.

```python
@dataclass(frozen=True)
class RefSizing:
    mode: Literal['match_target', 'own_ar']
    area: int | None = None            # own_ar: area of each reference (default: the target's own w * h)
    round: int | None = None           # own_ar: round each side to this multiple (default: the spec's round_w / round_h)

@dataclass
class LatentEncodeBatch:
    pixels: torch.Tensor               # uint8 [B,3,F,H,W] on the device
    audio: list[torch.Tensor | None]   # float32 [C,S], CPU
    refs: list[list[torch.Tensor]]     # per item: uint8 [3,1,h,w] on the device; [] if none
    is_video: list[bool]

@dataclass
class TextEncodeBatch:
    captions: list[str]
    is_video: list[bool]
    refs: list[list[torch.Tensor]] | None          # only if uses_refs; sized by this TE's ref_sizing
    target_size: list[tuple[int,int,int]] | None   # only if depends_on_resolution

@dataclass
class TextEncoderSpec:
    name: str                          # e.g. 'qwen_vl'; used in the store folder name
    fingerprint: str                   # model name + relevant config + cache_version
    load: Callable[[torch.device], None]
    unload: Callable[[], None]
    encode: Callable[[TextEncodeBatch], dict[str, Tensor | list]]
    uses_refs: bool = False
    ref_sizing: RefSizing | None = None
    depends_on_resolution: bool = False
    cached: bool = True                # False: not cached; the model encodes raw captions at train time (trainable TE)
    padding_masks: tuple = ()          # (embeddings key, mask key) pairs: cache only the tokens the mask marks

@dataclass
class DatasetSpec:
    model_name: str                    # store folder name; namespaces are per model
    latent_fingerprint: str            # includes rounding, framerate, audio rate, ref sizing, cache_version
    encode_latents: Callable[[LatentEncodeBatch], dict] | None   # None = pixel-space model
    load_vae: Callable[[torch.device], None] | None
    unload_vae: Callable[[], None] | None
    round_w: int; round_h: int; round_frames: int = 1
    supports_video: bool = False
    framerate: float | None = None
    audio_sample_rate: int | None = None
    ref_sizing: RefSizing = RefSizing('match_target')
    ref_sizing_configurable: bool = False   # directories can replace ref_sizing; references then have any sizes
    text_encoders: list[TextEncoderSpec] = field(default_factory=list)
```

Text encoders encode captions in batches, padded to the longest. A text encoder that returns a mask marking each caption's tokens declares the pair in `padding_masks`, and caching stores each item's embeddings cut to those tokens (`records.strip_padding`), with the mask then all ones. Without it, an item's cached embeddings would carry the padding of whichever batch it was encoded in, and every training step would compute on it (padded text tokens cost about as much as real ones: MOSS-Image at 512px, 100 vs 400 text tokens per image, is 1.71 vs 2.22 s per step). Models that pad every caption to a fixed length, without a mask, declare nothing. `ComfyPipeline` declares `(text_embeds_<i>, attention_mask_<i>)`, which every ComfyUI-based model returns, and includes the pairs in the text encoder fingerprint.

Spec validation (at load): a text encoder with `uses_refs` must set `ref_sizing`, and `ref_sizing = match_target` requires `depends_on_resolution=True`, because match-target references depend on the target size, which is only in the TE key via `res_part`.

The spec object has to be picklable, because it is passed to spawned processes. In practice, that means the model object must be cheap to construct and contain no loaded weights at spawn time. `load_*` happens inside each rank. Lifecycle (`.to(device)`, ComfyUI `load_model_if_needed`, freeing memory) is the model's concern, so the dataset code doesn't need to know about `nn.Module` versus ComfyUI wrappers.

**Example (Qwen-Image-Edit)**, as first designed (the implementation sizes references as ComfyUI's edit nodes do instead, see `models/qwen_image.py`): `ref_sizing=match_target` for latents. One TE with `uses_refs=True`, `ref_sizing=RefSizing('own_ar', 1024*1024)` (that model's VLM resizes references to 1024² regardless of training resolution), and `depends_on_resolution=False`. Its embeddings are therefore cached once per (caption, refs) and shared across resolutions.

---

## 11. Plans (`plan.py`)

### 11.1 Files (per directory, `plans/<plan_fp>/`, Arrow IPC, uncompressed, memory-mapped)

`items.arrow`: one row per item that produced ≥1 media entry.

| col | type | |
|---|---|---|
| `item_idx` | u32/u64 | row in the manifest |
| `weight` | f32 | |
| `media_start`, `media_count` | u64, u16 | range in media_entries |
| `is_video` | bool | |

`media_entries.arrow`: one row per (item, resolution).

| col | type | |
|---|---|---|
| `item_row` | u64 | row in items |
| `res_idx` | u16 | |
| `bucket_kind` | u8 | 0 = exact shape, 1 = free |
| `w`, `h`, `frames` | u32 | actual tensor size |
| `bucket_area` | u32 | free mode bucket key (with frames) |
| `pack_id`, `offset`, `length` | u32, u64, u32 | latent record locator. `length = 0` for pixel-space models (read the source instead) |
| `has_mask` | bool | |
| `example_start`, `example_count` | u64, u32 | range in examples |

`examples.arrow`: one row per (media entry, processed caption).

| col | type | |
|---|---|---|
| `media_row` | u64 | |
| `caption_row` | u64 | row in captions |
| `te{i}_row` | u32/u64 | row in `te{i}_records` (cached TEs only) |
| `te{i}_uncond_row` | u32/u64 | empty-caption record (with the same refs/res if applicable); present only if `caption_dropout > 0` |

`captions.arrow`: `text: string`, the processed captions (row-addressed from examples).

`te{i}_records.arrow`: the unique TE records the plan uses: `pack_id, offset, length`.

`plan.json`: `{plan_fp, manifest_id, counts, packs: {"latents": [names...], "te0": [names...]}, uncond: {"te0": {"image": [pack_id, offset, length], "video": [...]}}, created, code_version}`. `uncond` holds the locators of the resolution-free empty-caption records, so `get_uncond_record` needs no hashing at training time. Pack ids in the tables index into these lists, so a plan doesn't depend on the mutable merged index.

Sizing check at the extreme of 20M items, 2 resolutions and 3 captions: about 40M media rows × ~60 B ≈ 2.4 GB, and 120M example rows × ~16–24 B ≈ 2–3 GB, all memory-mapped. Use the narrowest dtype that is safe for each column.

### 11.2 Building (per rank partition, vectorized where possible)
For each item in the partition:
1. Compute the latent key for each resolution and look it up in the merged index. Skipped records (status 1) mean the item contributes nothing for that resolution. A missing key is an error (a bug).
2. Compute processed captions (§9.4) and, for each text encoder, the TE keys, using `(w, h, frames)` from step 1 if `depends_on_resolution`. Look them up, also the uncond keys.
3. Emit rows. Translate merged-index row → `(pack_id, offset, length)` and dedupe TE records within the fragment; rank 0 dedupes again when concatenating.

### 11.3 Loading (training)
`load_plan(dir_cfg, spec, manifest)`:
- Compute `plan_fp` from `manifest.json` and the configs (cheap).
- Require `plans/<plan_fp>/plan.json`, else raise `DatasetNotCachedError`.
- `stat` every referenced pack (fail fast if one is missing).
- Memory-map every table.

No hashing happens at training startup.

---

## 12. Training-time dataset (`sampling.py`, `training_dataset.py`)

### 12.1 Global view
`TrainingDataset(dataset_cfg, spec, batch_cfg, dp_rank, dp_world, barrier_fn, is_eval=False, split=None)`:
- Loads each directory's plan, and gives each directory an id `d` and offsets that turn its local rows into global ones. Directories are put in a canonical order (sorted by `d_hash`, §12.2) before assigning ids, so the order of `[[directory]]` entries never changes global ids or cached iteration orders. Arrays are not concatenated; a small offset table maps global row → (directory, local row) with `searchsorted`.
- When `dataset_cfg` defines inline eval splits (§12.8), `split` is `'train'` (default when `is_eval=False`), `'eval'`, or `'eval_train'`. Splitting filters only the sampler's active items/examples — the underlying plan tables and global offsets are unchanged.
- Builds the **global bucket table**: unique `(kind, w, h, frames)` for exact buckets and `(kind, area, frames)` for free ones, gathered across all directories. The group of a directory, if it has one, is part of the bucket: its name is appended to the key, and keys of the default group are plain shapes. So everything below treats groups as separate buckets, and configs without groups get the same batches as before groups existed. Each media row gets a global bucket id (an in-memory int32 array of length = total media rows; at most 40M × 4 B = 160 MB).
- `batch_cfg`: `micro_bs(bucket) -> int` (nearest-resolution lookup, with the group's own sizes if set, else the image override when frames == 1), `grad_accum`, `dp_world`. `GBS(b) = micro_bs(b) * grad_accum * dp_world`.
- `grad_scale(b) = micro_bs(b) / micro_bs(same shape, default group)`: undoes the effect of a group's own batch size on the weight of its examples, since the loss is a mean over the batch. Differences between resolutions are left alone on purpose: a high-resolution example has more pixels to learn from. A step has one bucket, so one scale; it travels in the micro-batch (`grad_scale`), then at the end of the label tuple, and `utils.pipeline.scale_gradient` applies it to the gradient but not to the loss value.

### 12.2 Fixed iteration order (default)
**Composition** is computed once and cached:
1. For each directory *d*, take its examples (global ids). Repeats: `k = floor(num_repeats)` full copies, plus a seeded random subset of size `round(frac * n_d)` (`rng = default_rng([seed, d_hash, 1])`, with `d_hash` derived from the resolved path so that reordering `[[directory]]` entries doesn't change anything).
2. Group by global bucket. For each bucket *b*: concatenate, shuffle with `default_rng([seed, bucket_hash])`, truncate to a multiple of `GBS(b)` (log dropped counts, and warn if a bucket drops entirely), and split into batches. With repeats, two copies of the same example can land in one global batch; this is intended, so don't add constrained shuffling.
3. Store `order.npy` (int64 example ids, laid out bucket by bucket) and `batches.npy` (`[n_batches, 2]`: start, size), plus `order.json` (fingerprint, counts, per-bucket table).
   Location: `~/.cache/diffusion-pipe/iteration_orders/<order_fp>/`, overridable with `iteration_order_dir` in the training config. `order_fp = h128(sorted plan_fps, num_repeats per dir[, split key when split][, group when set], GBS per bucket, seed, code version)`. The group has to be there per directory: the bucket keys don't say which directory is in which group.
   Rank 0 builds it if missing; the other ranks wait at `barrier_fn()` and then memory-map it.

**Order per epoch**: `perm_e = default_rng([seed, 2, e]).permutation(n_batches)`. This is computed on demand and costs milliseconds even with millions of batches; each worker caches the last two.

**Indexing**: the dataset is indexed by a *global batch counter* `s` (0, 1, 2, ... across epochs). `epoch = s // n_batches` (0-based internally, reported 1-based), `i = s % n_batches`, `batch = perm_epoch[i]`. `__len__` = `n_batches` (one epoch). `__getitem__(s)` takes this rank's slice of the global batch, `examples[start + r*per_rank : start + (r+1)*per_rank]` with `per_rank = GBS/dp_world`, loads it, splits it into its `grad_accum` gradient-accumulation micro-batches of consecutive examples, and collates each one on its own (§12.4), so it returns a list of micro-batches. Collating per micro-batch, in the worker, means a micro-batch is batched only with its own items: in free-AR mode one step mixes shapes even when the micro-batch size is 1.

### 12.3 Random sampling
The thing sampled is the **image**. Per-image mass `m_i = sampling_weight(dir(i)) * weight_i`. This is a multiplier relative to uniform random sampling over images, so a directory's share is `Σ_{i∈d} m_i / Σ_all m_i`. The resolution of an image and its caption are each chosen uniformly.

Precompute at load time:
- Media-entry mass `μ_e = m_i / n_res(i)` (with `m_i = 0` for items held out by an inline `eval` split, §12.8).
- Per bucket: active entries `E_b` (`μ_e > 0`), the cumulative sum of `μ` (float64), and bucket mass `M_b`.
- Bucket choice weights `M_b / GBS(b)` over non-empty buckets (`M_b > 0`), so that the expected number of *examples* drawn from each bucket is proportional to `M_b`, even though batch sizes differ.

Batch for step `s`: `rng = default_rng([seed, 3, s])`. Choose a bucket from the cumulative bucket weights. Draw `GBS(b)` media entries with replacement (`searchsorted(cumsum, rng.random(n) * total)`). For each entry, choose a caption with `rng.integers(example_count)`. Every rank computes the same global batch and takes its slice.

No dataloader state is needed: step *s* fully determines the batch, so resuming at step *s* continues exactly. `__len__` = nominal epoch = `ceil(total_images / mean GBS weighted by bucket choice probability)`, documented as nominal so that epoch-based trainer settings still work. `num_repeats` is ignored (warning). Eval datasets must use fixed mode.

### 12.4 Loading and collating a batch
For each example: read the latent record (`Storage.read_bytes(pack, offset, length)` → `records.decode`), or for pixel-space models call `preprocess_item` on the source with the media entry's target. Then read the TE record(s) for each cached text encoder, applying caption dropout (§12.5), the caption text, `is_video`, and extra columns.

`collate(examples) -> dict`, for the examples of one micro-batch:
- Tensor values: `torch.stack` if every shape matches, else a list (free-AR mode).
- List values (from records): list. `None` stays `None` in the list.
- `mask`: if no example has a mask, `None`. Otherwise `float32 [B, H, W]` (or a list in free mode), with missing masks filled with ones, as in legacy.
- `pixels` (pixel-space models): `uint8 [B, 3, F, H, W]` or a list. `audio_pixels` likewise, as a list. `ref_pixels`: per item, a list of uint8 `[3, 1, h, w]` reference tensors.
- `caption: list[str]`, `is_video: list[bool]`, `extra: dict[str, list]` (union of the columns in the batch; `None` where an item's directory lacks a column). `__getitem__` adds `bucket: tuple`.
- Values that were skipped or are unsupported for a key: error naming the key.

### 12.5 Caption dropout
Per example: `drop = rng.random() < caption_dropout`. The RNG is derived from `(seed, 4, s, slot)` (fixed mode uses the global batch counter *s*), so it is reproducible and resumable. When `drop` is true, use `te{i}_uncond_row` for every cached text encoder and set `caption = ''`. Eval datasets force `caption_dropout = 0`. For text encoders with `uses_refs`, the uncond record is `('', same refs)`, precomputed per item during caching only when `caption_dropout > 0` (§9.5).

**`caption_fn`** (`caption_fn.py`). When a directory sets it, each example that is not dropped gets its caption from
`caption_fn(caption, extra, rng, **caption_fn_args)`, where `caption` is the processed caption from the plan, `extra`
the item's extra columns, and `rng` is derived from `(seed, 5, s, slot)`. The function runs in the dataloader workers,
is imported lazily in each process (cached per process, so the dataset still pickles), and must return a `str`. It is
not part of any fingerprint: the plan's captions and the cache are unchanged, which is only correct because
`TrainingDataset` refuses `caption_fn` when the spec has any cached text encoder (the cached embeddings would not
match the built caption). It is also imported once when `TrainingDataset` is built, so a bad reference fails before
training starts. Eval datasets run it too (with their own dataset config); their captions are the same at every eval
because `s` restarts.

### 12.6 DataLoader wrapper and checkpoint state
`DataLoaderWrapper` keeps the legacy `PipelineDataLoader` behavior: infinite iteration, yielding gradient-accumulation micro-batches one at a time, epoch tracking, and `sync_epoch`. It is rebuilt around these pieces:
- A sampler that yields global batch counters `s0, s0+1, ...` forever (the DataLoader is created **once**; no re-creation per epoch, no `SkipFirstNSampler`).
- `num_workers = num_dataloader_workers`, persistent workers, prefetch 2. Model-specific `prepare_inputs` stays in the trainer, not in the workers.
- Optional hook `prepare_fn(micro_batch)`, called in the main process on each micro-batch of a batch as soon as the batch is loaded; the trainer plugs in `prepare_inputs` and the pipeline-parallel target broadcast here. The number of micro-batches comes from the dataset's `BatchConfig.grad_accum`.
- `state_dict() = {'mode', 'batches_consumed', 'order_fp', 'n_batches'}`, counting only batches *returned to the trainer* (not prefetched ones).
- `last_global_batch_size`: examples in the last loaded batch, over all data-parallel ranks. The trainer counts examples seen with it, since batch sizes can differ. Settings in examples (`save_every_n_examples`, `eval_every_n_examples`, `beta2_half_life`) use `TrainingDataset.mean_global_batch_size` instead: they need a fixed number that is the same on every rank.
- `load_state_dict`: in fixed mode, if `order_fp` matches, resume at `s = batches_consumed`. If it differs (dataset or batch size changed), keep the epoch and scale the position within it proportionally (`i_new = round(i_old / n_old * n_new)`), with a warning. In random mode, state is only `batches_consumed`, so the RNG continues from that step.
- `epoch` is derived from *s*, so there is nothing to synchronize except across pipeline stages that don't load data (keep `sync_epoch`).

### 12.7 Pixel-space models at training time
Workers read source bytes through `Storage` (a plain file, or a tar byte range), call `preprocess_item` with the target shape stored in the plan, and return uint8 tensors. Masks and references are loaded the same way. Throughput depends on `num_dataloader_workers` and the speed of the storage; document recommending ≥ 8 workers per rank, and log a warning if the main loop is waiting on data for more than 10% of steps (measured in the wrapper).

### 12.8 Inline eval splits
Directories in the training `dataset.toml` can split off a held-out `eval` set and/or an `eval_train` set (a fixed subset of the remaining training items, for a seed-stabilized training loss curve) without duplicating files, caches, or plans.

- **No cache or plan invalidation.** None of the `eval_*` keys enter `listing_settings`, `d_hash`, or `plan_fingerprint`. Inline eval datasets load the training directory's plan as-is (even when `caption_dropout > 0`), then force runtime `caption_dropout = 0`, `sampling = 'fixed'`, and `num_repeats = 1`.
- **Item-level deterministic path-hash split.** Per directory, each valid item in `plan.items` is hashed by its manifest relative path with keyed blake2b-64 (`key = h128('eval_split', eval_seed, d_hash)`). Splitting at the item level ensures multi-resolution copies and caption variants never leak between train and eval, and hashing by path keeps membership stable across `--rescan`.
  - `eval` takes the `n_eval` smallest hashes (ties broken by `item_row`), excluded from `train` across all resolutions.
  - `eval_train` takes the `n_eval_train` largest hashes among the remaining training items, so `eval` and `eval_train` are always disjoint and changing one size does not shift the other.
  - Rank 0 computes the split once and caches `eval.npy` / `eval_train.npy` / `split.json` under `<iteration_order_dir>/splits/<split_fp>/` (`split_fp` includes `plan_fp`, `d_hash`, split settings, and `SPLIT_VERSION`); other ranks wait at `barrier_fn()` and load it.
- **Resolution filtering and grouping.** `eval_resolutions` filters `media_entries` by `res_idx` for `eval` and `eval_train` while keeping `train` on all resolutions. `DatasetConfig.inline_eval_specs()` groups directories with `eval` by `eval_name` and directories with `eval_train` by `eval_train_name`; directories with neither set (or set to `0`) do not participate in eval. `train.py` builds one `TrainingDataset` per group alongside any external `eval_datasets` and seeds RNG per eval dataset inside `_evaluate`.

---

## 13. Performance and scale notes

| Concern | Approach |
|---|---|
| Listing 10M+ files on network storage | Done once and trusted; thread pool for scandir/stat/caption reads; tar shards reduce it to a few thousand files plus header walks |
| ext4 with 10M files in one folder | Only an issue for *source* data: without `large_dir`, one folder tops out at roughly 10M entries, and listing or rsyncing such folders is slow. Recursive listing lets users shard; tar shards are recommended for huge sets and for copying (rsync and S3 are bound by the number of files). Caches never create many files (packs are ~2 GiB) |
| Startup at 20M items | Plans and manifests are memory-mapped Arrow; the only O(N) startup work is the global bucket id array and (fixed mode) memory-mapping the cached order, or (random mode) cumulative sums per bucket (numpy, seconds) |
| Many DataLoader workers × many ranks | Memory-mapped pages are shared through the page cache; no per-worker copies of tables |
| Record read cost | One `pread` per record per example; file descriptors cached per process |
| Hashing cost while caching | Spread across ranks by item partition; blake2b in C, about 2–3 µs per key including Python overhead |
| GPU utilization while caching | Decode workers per rank, shape queues for VAE batching, length-sorted TE batches |

---

## 14. Testing (`tests/dataset_v2/`, pytest)

### 14.1 Test data generator (`make_testdata.py`, also used as a fixture)
- **Images**: a grid of sizes and ARs (e.g. 512×512, 768×512, 512×768, 1024×256, 300×700, 64×64), each with `"{w}x{h} AR {w/h:.2f}"` and the filename drawn in large text on a colored background (PIL `ImageDraw`, default font at a larger size). Formats: jpg, png (some RGBA with transparency), webp, and one jpg with an EXIF rotation.
- **Videos** (PyAV): short mp4s at 24/30 fps with different lengths (10, 40, 80 frames) and sizes. Each frame has its frame index and size rendered. Some have a sine-wave audio track. One `.mkv`.
- **Captions**: `.txt` sidecars, some missing, one empty.
- **Tar shard**: a few images, videos and captions packed in an uncompressed `.tar`. One `.tar.gz` (for the rejection test).
- **Masks**: in a separate folder, for a subset of items. One with the wrong size.
- **Edit data**: a target folder and two control folders.
- **Metadata**: a parquet file and a jsonl file with list captions, weights, refs, hints and extra columns.
- **Broken**: a corrupt jpg and a truncated mp4.

### 14.2 Fake models (`fake_specs.py`)
- **FakeVAE**: `latents = avg_pool(pixels.float()/255, 8)` with 4 channels (RGB + mean), and `F → (F-1)//4+1`; deterministic. Its output also includes a `list` value whose entries are tensors or `None`, to exercise lists in records. With audio, it returns `audio_latents` as a list.
- **FakeTE**: a variable-length tensor list (`len = 1 + len(caption) % 7`) filled with hash-derived values, so that the exact embedding for a given caption can be checked. Also a pickled-object value.
- **FakeRefTE** (`uses_refs`), **FakeResTE** (`depends_on_resolution`).
- **Pixel-space spec**: no VAE.
- Each fake counts calls, so tests can assert what was (re)computed.

### 14.3 Required tests
1. **Config**: defaults, per-directory overrides, every validation error, legacy-key hints.
2. **Buckets**: AR choice, rounding, frame alignment, videos never in bucket 1, too-short videos, sized mode, free mode. Property test: bucket area stays within the rounding tolerance of the target.
3. **Keys**: stable across runs and processes (golden values); sensitive to each input.
4. **Records**: round-trips (§7.3).
5. **Store**: write/commit/read; simulated crash (subprocess SIGKILL during a pass) followed by a resume gives a complete, duplicate-free index; merge is idempotent; lock contention.
6. **Listing**: folder (recursive), tar (offsets read correctly), metadata parquet and jsonl, control/mask matching, missing control is an error, `.tar.gz` rejected, `--rescan` diff (add, remove, touch a file, edit a caption).
7. **Caching end to end** (CPU, 1 and 2 ranks): stores complete; a second run computes nothing; adding one image computes only that image's entries; changing `caption_prefix` recomputes only TEs; adding a resolution computes only the new latents; skipped items are reported; edit dataset with ref TE; resolution-dependent TE; empty-caption and uncond-with-refs records present.
8. **Plans**: training fails before caching (`DatasetNotCachedError`); succeeds after; becomes stale after rescan-with-changes.
9. **Fixed order**: deterministic; every global batch is bucket-pure; the dropped count is correct; per-epoch permutations differ while composition stays the same; DP slices across ranks exactly partition each global batch; `num_repeats` (integer and fractional); resuming from a state dict mid-epoch yields exactly the uninterrupted sequence; changed batch size → proportional resume with a warning; directory order in the toml doesn't matter.
10. **Random**: reproducible per step; empirical frequencies over many steps match `m_i/Σm` per image and per directory within tolerance (chi-square or a fixed tolerance with a large sample), including with different per-bucket batch sizes and multiple resolutions; captions uniform.
11. **Collate**: stacking versus lists, masks mixed with None, free-AR lists, extra columns.
12. **Caption dropout**: rate within tolerance; reproducible; eval forces 0.
13. **Pixel-space**: on-the-fly batch equals `preprocess_item` output, and equals what the media pass would have produced for a VAE model (same shapes and pixels).
14. **Video**: framerate conversion frame count; `single_beginning`/`single_middle` windows (frame index text can be checked by comparing against a re-render, or by reading the frame index encoded in a corner pixel block, which is more robust than OCR, so render it); audio length matches the clip; `.mkv` probe fallback.

Tests run in CPU-only CI in under about 2 minutes. Mark video tests with `@pytest.mark.video` so they can be skipped if ComfyUI is unavailable.

---

## 15. Trainer integration (done; see `docs/working_docs/DATASET_V2_MIGRATION.md`)

- Each model implements `get_dataset_spec()` and ports `prepare_inputs` to the new batch format (uint8 pixel convention, `[C, F, H, W]` everywhere, model-defined latent/TE keys, `mask` float or None, `caption`, `extra`).
- `train.py`: drop `DatasetManager` and caching. Build `TrainingDataset` and `DataLoaderWrapper`; save and restore `state_dict()` in checkpoints; pass `barrier_fn` (deepspeed comm barrier) and the DP rank/world.
- Models that need the empty-caption embedding (legacy `model.uncond_dict`) get it from `TrainingDataset.get_uncond_record(te_index, is_video)`.
- `--dump_dataset` debug: decode latents from a few batches (a trainer feature; easy with the new loader). Not done: the legacy flag was removed.

---

## 16. Legacy feature mapping

| Legacy | New |
|---|---|
| `enable_ar_bucket` | Implied by the presence of AR keys at the top level |
| `cache_shuffle_num`, `shuffle_tags`, `cache_shuffle_delimiter` | `tag_shuffle_variants`, `tag_shuffle_delimiter` |
| `captions.json`, `online_captions` | `metadata_file` (jsonl/parquet); captions are always in batches |
| `uncond_fraction` (training config) | `caption_dropout` (dataset config, per directory) |
| `video_clip_mode` (training config) | Dataset config, per directory |
| `size_buckets`, `ar_buckets`, `resolutions` as `[w,h]` | Kept |
| `mask_path`, `control_path` | Kept; `control_path` can also be a list |
| `--trust_cache` | Default behavior; `--rescan` to re-list |
| `map_num_proc` | `caching_num_workers` |
| `default_mask_file`, `subsample_ratio`, `shuffle_metadata`, warning for >3 resolutions / `--i_know_what_i_am_doing` | Dropped |
| Tar files of images | Kept, with random access through stored offsets; compressed tars rejected |
| Sharing latents between Wan and Cosmos-Predict2 | Dropped: namespaces are per model |

---

## 17. Decision log (from review)

1. **Cache namespaces are per model.** Never share encodings between models, even with the same VAE or text encoder; a little duplicate data is acceptable. Fingerprints come from the model and include a `cache_version`.
2. **Pixel-space models** (no VAE) don't cache pixels. The media pass only records sizes and buckets, and training decodes source files on the fly with the same preprocessing function.
3. **Edit datasets**: `control_path` (str or list, matched by stem) for simple cases; a metadata file with `refs: [...]` for the general case.
4. **Tar support**: yes. Uncompressed only; random access through member offsets recorded at listing time.
5. **Random-mode weights** are multipliers on uniform-over-images sampling: `m_i = dir_weight × image_weight`. The image is what gets sampled; resolution and caption are uniform given the image. `num_repeats` is ignored in random mode (warning).
6. **Fixed mode**: batch composition is fixed and cached; batch order is reshuffled every epoch.
7. **Kept legacy features**: masks, `caption_prefix`, tag-shuffle variants, explicit `size_buckets`, caption dropout, `video_clip_mode`.
8. **Each caption is its own example in fixed mode** (from the notes): an image with 3 captions appears 3× per epoch per resolution.
9. **Cache storage**: append-only packs plus a sorted Arrow index; no per-item files, no SQLite, no HF Datasets. Arrow IPC with memory mapping for manifests and plans.
10. **Source loading**: PIL for images (header-only probe); ComfyUI `VideoFromFile` for video and audio, imported lazily, decoding only the needed time window.

11. **Per-image `weight` is ignored in fixed mode**; it is only a sampling weight in random mode. A model can still read any extra metadata column, e.g. a `loss_weight`, from `batch['extra']`.
12. **With repeats, the same example can land twice in one global batch** (fixed mode), as in legacy. This is intended; no constrained shuffling.
13. **Implementation-time clarifications** (folded into the sections above): PyAV instead of torchaudio for audio resampling; library caching entry point taking a spec, with a CLI dispatch to `get_dataset_spec()`; uncond records for resolution-dependent text encoders are per shape and only when `caption_dropout > 0`; ref text encoders with `match_target` must be resolution-dependent; sized and AR modes may mix across directories but not with free mode; AR keys must be complete; `ref_pixels` batch key for pixel-space edit models; `DataLoaderWrapper` `prepare_fn` hook (per micro-batch; batches are collated per micro-batch in `__getitem__`); `--gc --compact` deferred; `skip_empty_caption` applied at plan time; canonical directory order by `d_hash`.

## 18. Open items (not blocking implementation)

- **`iteration_order_dir` defaults to `~/.cache/diffusion-pipe/`.** Old orders accumulate (each is at most ~1 GB at extreme scale). Consider LRU cleanup later.
- **S3/R2 backend**, and listing directly from object stores.
- **`--gc --compact`**: rewriting partially referenced packs. It must also rewrite the pack locators of the current plans in place (`plan.json` last), since plans reference packs by name.
- **Encrypted source data, and compressed tars.** This would encrypt source files only (individual files and tars), for minimal privacy on cloud storage or rented machines. Sketch, if picked up:
  - **Format:** age (`.age` suffix, `pyrage`). Require key-file identities, because passphrase (scrypt) decryption costs about 1 s per file. The key path comes from the training config or an environment variable, never from `dataset.toml`.
  - **Compressed tars:** `.tar.gz`/`.tgz`/`.tar.zst`/`.tar.xz`, optionally with `.age`, read whole into memory.
  - **Reading:** new `SourceReader` container handlers (§6.1). Strip `.age` before matching stems and extensions.
  - **Listing:** a shipped encryption tool writes an `__index__.json` as each tar's first member (names and captions), so listing streams only the start of each shard. Tars without it fall back to a full read.
  - **Caching:** work groups (§9.2) become whole containers. Peak memory is about workers × decompressed shard size.
  - **Pixel-space models:** compressed or encrypted tars are unsupported, because random access would need a full shard decode per sample. Individually encrypted files work. Random access inside encrypted *uncompressed* tars is possible later by implementing age's 64 KiB chunked payload directly.
  - **Caveat to document:** this does not protect the cache. Latents decode back to approximately the original images, and the listing and the example index hold captions and paths in plain text. The protection is only meaningful if `cache_root` is on storage the user controls.
  - **No lock-in today**, given the §6.1 and §9.2 seams.

## 19. Suggested implementation order

1. `config.py`, `buckets.py`, `keys.py`, `records.py`, with unit tests.
2. `storage.py` (local), `store.py` (packs, segments, merge, lock), plus crash/resume tests.
3. Test-data generator; `scan.py` (folder, tar, metadata, controls, masks, rescan).
4. `media.py` for images, then video and audio.
5. `spec.py`, fake specs; `caching.py` single process (media pass, TE passes).
6. Distributed caching (spawn + gloo), interruption handling, and the 2-rank tests.
7. `plan.py` (build, write, load) and the "not cached" error.
8. `sampling.py` (fixed, random) and `training_dataset.py` (dataset, collate, dropout, wrapper, state).
9. Pixel-space path end to end.
10. `cache_dataset.py` CLI and summary output; `--gc`.
