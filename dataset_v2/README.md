# dataset_v2: code overview

A map of this package for engineers who are about to read or change the code. For the full specification and the reasons behind each decision, see `docs/design_docs/dataset_v2_design_doc.md`; section numbers below (§N) point into it. For the user-facing config and CLI, see `docs/dataset_v2.md`.

**Used by:** `cache_dataset.py` (caching) and `train.py` (training-time loading, through `utils/dataloader.py`). Every model implements `get_dataset_spec()`. The CPU test suite in `tests/dataset_v2/` exercises the package with fake model specs; `tests/models/` and `tests/train/` run it with the actual model classes on tiny random weights.

## What it does

The package has three jobs:

1. **Caching.** List the source files, run the model's VAE and text encoders over them on every local GPU, and store the outputs in an append-only cache. The run can be interrupted at any point and resumed by running it again.
2. **Planning.** When caching finishes, join the source listing with the cache into a *plan*: compact tables listing every training example and where its cached data lives. A plan that exists for the current config is the "fully cached" marker.
3. **Training-time loading.** A map-style PyTorch dataset that memory-maps the plans, picks the examples for each step (fixed epoch order or weighted random sampling), reads their records and returns a collated batch for this data-parallel rank.

```
dataset.toml ─► config.py ─► scan.py ─► manifest          (per directory, model-independent)
                                │
                                ▼
                  caching.py: media pass ─► latent store  (store.py + records.py)
                              TE passes  ─► TE stores
                                │
                                ▼
                  plan.py ─► plan tables                  (per directory, per config)
                                │
                                ▼
         training_dataset.py + sampling.py ─► collated batches
```

## Ideas to have in your head before reading

**Content-addressed keys.** Every cached record is named by a 128-bit hash of everything that produced it (`keys.py`). A latent key covers the model's latent fingerprint, the source file's revision (path, size, mtime, tar offset), its refs and mask, and the bucketing rule. A text-embedding key covers the text encoder's fingerprint, the processed caption, and refs or resolution if that encoder uses them. Nothing is ever explicitly invalidated: change a file, a caption or a setting and its keys change, so the caching passes compute only the keys missing from the store. "What needs computing?" is always answered by "which keys aren't in the index?"

**Append-only stores.** A store (`store.py`) is a folder of large pack files plus a sorted Arrow index of `key → (pack, offset, length, w, h, frames, ...)`. Each writer appends to its own packs and periodically commits a small index *segment*. Rank 0 later merges the segments into the main index. Stores only grow, so caches for different configs over the same data (say 512 and 1024) live side by side; `--gc` removes unreferenced packs.

**The spec is the only model coupling.** A model describes itself to this package with a `DatasetSpec` (`spec.py`): fingerprints, rounding multiples, framerate, `load_vae`/`encode_latents`, and one `TextEncoderSpec` per text encoder. The dataset code never imports `models/`, `utils/` or DeepSpeed. ComfyUI is imported lazily, only for video. A spec with `encode_latents=None` is a pixel-space model: caching only probes sizes, and training decodes source media on the fly.

**One preprocessing function.** `media.preprocess_item` (decode, EXIF transpose, crop and resize, frame resampling, audio, mask, refs) is used both by the caching media pass and by pixel-space training. Pixels are always `uint8 [3, F, H, W]`, images included (`F = 1`).

**Memory-mapped Arrow everywhere.** Manifests, store indexes and plans are uncompressed Arrow IPC files opened with memory mapping. Columns become numpy arrays and lookups are vectorized (`searchsorted`). The target is about 20M source images without per-item Python objects at startup.

**Batches are indexed by a global step counter.** `TrainingDataset[s]` returns the batch for global batch number `s`. In fixed mode, `s` maps to (epoch, position) through a cached batch composition and a per-epoch permutation. In random mode, `s` seeds the RNG. In both, every rank computes the same global batch and takes its slice, so no sampler state needs to be saved except the counter.

## Vocabulary

| Term | Meaning |
|---|---|
| Directory | One `[[directory]]` entry in `dataset.toml` (`DirectoryConfig`). The unit of configuration and cache placement. |
| Item | One source media file (plain file or tar member) with its captions, mask, refs and metadata. One manifest row. |
| Media entry | One (item, resolution) pair. One latent record. |
| Example | One (media entry, processed caption) pair. What appears in a batch. |
| Bucket | Shape group that can share a batch: exact `(w, h, frames)`, or `('free', area, frames)` with AR bucketing off. |
| Record | One serialized dict of tensors and values in a pack. |
| Global batch | All examples for one optimizer step across DP ranks: `micro_bs × grad_accum × dp_world`. |

## Files

Listed bottom-up, roughly the order to read them in.

### Foundations

- **`config.py`**: parses and validates `dataset.toml` into frozen dataclasses: `DatasetConfig` holds a tuple of `DirectoryConfig`, one per `[[directory]]`, with top-level values inherited and per-directory overrides applied. It resolves bucketing mode (`'ar'`, `'free'` or `'sized'`), computes each directory's `cache_dir`, and raises `ConfigError` on unknown or legacy keys. It also holds the dataset-related training-config keys (`TrainingDataConfig`) and `BatchConfig`, which gives micro/global batch size per bucket. `DirectoryConfig.d_hash()` is a stable directory id independent of toml order.
- **`keys.py`**: `h128(*parts)`, a blake2b-128 hash over a canonical, type-tagged encoding of its arguments. Also the `(key_hi, key_lo)` uint64 split used by the indexes, and `item_revision`.
- **`records.py`**: the record format. `encode(dict) -> bytes` and `decode(bytes) -> dict`: a JSON header describing the tree, then 64-byte-aligned raw tensor bytes (handles bf16), with a pickle fallback for other values. `unbatch` splits a model's batched output into per-item dicts. `RESERVED_KEYS` lists the batch keys model outputs may not use.
- **`storage.py`**: the `Storage` protocol (stat, ranged reads, atomic writes, append writers) and `LocalStorage`. It exists so an object-store backend can be added later. Ranged reads use `os.pread` on a per-process file descriptor cache.
- **`spec.py`**: `DatasetSpec`, `TextEncoderSpec`, `RefSizing`, and the batch dataclasses passed to model callbacks (`LatentEncodeBatch`, `TextEncodeBatch`). `validate_spec` checks combinations, e.g. a text encoder with `uses_refs` must set `ref_sizing`.

### Source data

- **`scan.py`**: listing. `scan_directory` walks a directory recursively in a thread pool (or reads a `metadata_file`), indexes uncompressed `.tar` members by byte offset, matches `.txt` captions, masks and control images by stem, and produces the **manifest**: one Arrow row per item, sorted by path. `ensure_manifest` reuses an existing manifest unless `--rescan` is given; a rescan diffs against the old one and writes a new `manifest_id` only if something changed. Every stage that can take long on millions of items has a progress bar (`_bar`, `_map_with_bar`, `walk_containers`). `SourceReader` is the only way source bytes are read: plain files, or tar members through their stored byte range (`CONTAINER_SUFFIXES` is the extension point for other container types).
- **`buckets.py`**: pure functions. A `TargetRule` is a directory's bucketing rule for one resolution; `rule.assign(w, h, frames, is_video)` returns the target shape, or `None` to skip the item (e.g. a video too short for any frame bucket). The rule, not the resulting shape, goes into the latent key, because the shape isn't known until the media is probed.
- **`media.py`**: decoding. `SourceMedia` wraps one item, probes it cheaply (image header; video metadata), and renders it at any number of target shapes, decoding at most once. Images use PIL; video and audio use ComfyUI's `VideoFromFile`, decoding only the needed clip window. Decode failures raise or are turned into skip reasons; one bad file is never fatal.

### Cache

- **`store.py`**: `StoreWriter` appends records to `packs/<writer_id>-<seq>.pack` and commits `segments/*.seg.arrow` every ~30 s and on exit. A crash loses only uncommitted work, and a resumed run always starts new packs. `merge_store` folds segments into `index.arrow` (sorted and deduped, with the index written before the segments are deleted, so a crash mid-merge is safe). `KeyIndex` memory-maps the index for vectorized `contains_many`/`locate_many`. `StoreLock` (`flock`) keeps two caching runs off the same store. Skipped items are stored as `status = 1` rows with zero length, and their reasons go to `skipped.jsonl`. Also `gc_store`/`gc_plan` for `--gc`.
- **`legacy.py`**: recognizes a cache written by the legacy dataset code for the model being cached, in `<path>/cache/<model_name>/` (`<path>/cache/` is also the new default location). Caching refuses to run while one exists, and `--regenerate_cache` deletes it. Other models' legacy caches are left alone.

### Caching orchestration

- **`caching.py`**: `run_caching(datasets, spec, opts)` is the library entry point; tests call it directly with fake specs. It spawns one `RankRunner` per GPU (or runs inline for one process), connected by a `gloo` group used only for barriers and small gathers. `RankRunner.run()` does, in order:
  1. `setup`: rank 0 fails if this model has a legacy cache (see `legacy.py`), takes the store locks, handles `--regenerate_cache`, ensures a manifest for every directory, and merges leftover segments from an interrupted run.
  2. `media_pass`: each rank takes a strided share of the items, computes latent keys for its share only, and keeps the missing ones. DataLoader workers (`MediaWorkDataset`) decode each item once for all its missing resolutions. The main loop groups the results into per-shape queues, calls `spec.encode_latents` when a queue is full (or when pending bytes exceed a cap), and appends the records. Pixel-space models write probe-only records (shape, no data).
  3. `te_pass`, once per cached text encoder: build the missing TE keys from the manifest captions, plus empty-caption and caption-dropout records. This runs after the media pass because resolution-dependent encoders need the shapes from the merged latent index. Work is sorted by caption length, batched, encoded and appended. References are decoded in workers only if the encoder uses them.
  4. `plans`: each rank builds a plan fragment for its items, and rank 0 concatenates them.

  A merge (barrier, rank 0 merges, barrier) follows each pass. Directories sharing the same cache folder and listing settings form a `Group` that shares one manifest and one set of stores. The file also has the end-of-run summary and `run_gc`.

### Plans

- **`plan.py`**: owns the key and caption helpers shared by caching and planning (`latent_key`, `te_key`, `process_captions` for prefix and tag-shuffle variants) and the cache path helpers (`model_dir`, `latent_store_dir`, `te_store_dir`, `plan_dir`). `FragmentBuilder` joins one rank's items with the merged indexes, recomputing the keys and looking them up. A key missing at this point is a bug and raises. `concat_fragments` writes the plan tables (`items`, `media_entries`, `examples`, `captions`, `te{i}_records`) and writes `plan.json` last, as the completion marker. `plan_fingerprint` covers the manifest id, the directory's bucketing and caption settings, and the model fingerprints, but not batch size, repeats or seed, which affect only sampling. `load_plan` is the training-time entry point: it recomputes the fingerprint (cheap) and raises `DatasetNotCachedError` if the plan or a referenced pack is missing.

### Training-time loading

- **`sampling.py`**: the two samplers and inline eval splitting. *Splits*: `compute_item_split` partitions a directory's plan items into held-out `eval` and train-subset `eval_train` by keyed blake2b-64 path hash, cached by rank 0 under `<iteration_order_dir>/splits/<split_fp>/`. *Fixed*: `build_fixed_order` applies any active example mask and `num_repeats`, groups examples by bucket, shuffles each bucket, truncates it to a multiple of its global batch size, and splits it into batches. The result (`order.npy`, `batches.npy`) is cached under `~/.cache/diffusion-pipe/iteration_orders/<order_fp>/`, built by rank 0 while the other ranks wait. `FixedSampler` permutes the batch order per epoch. *Random*: `RandomSampler` filters out zero-mass entries, picks a bucket in proportion to its mass divided by its batch size, then draws media entries with replacement by per-image weight, using an RNG seeded by the step.
- **`training_dataset.py`**:
  - `TrainingDataset` loads every directory's plan in canonical (`d_hash`) order. It builds the global bucket table (shape codes packed into a uint64, per `group`), applies any inline eval split (`split='train' | 'eval' | 'eval_train'`, sharing the training plan and filtering `eval_resolutions` by `res_idx`), and builds the sampler. `__getitem__(s)` takes this rank's slice of global batch `s` and, per example, reads the latent record (or calls `preprocess_item` for pixel-space models) and the TE records. It applies caption dropout with an RNG seeded by `(seed, s, slot)` (disabled when `is_eval`) and adds the caption, `is_video` and the metadata `extra` columns. If the directory sets `caption_fn`, the caption comes from that user function instead (`caption_fn.py` resolves and imports it). It returns the slice as a list of gradient-accumulation micro-batches, each collated on its own.
  - `collate` (one micro-batch) stacks tensors of the same shape and makes lists otherwise (free-AR mode). `mask` is `None` if no example has one; otherwise examples without a mask get ones.
  - `DataLoaderWrapper` creates the DataLoader once, with an infinite counter sampler starting at `batches_consumed`. It yields each batch's micro-batches one at a time, tracks the epoch, and saves and restores `state_dict()`. If the batch composition changed since the checkpoint, it resumes at the same proportional position in the epoch. An optional `prepare_fn` hook lets the caller transform each micro-batch.

### Outside the package

- **`cache_dataset.py`** (repo root): CLI wrapper around `run_caching`/`run_gc`. It loads the configs, builds the model from `model.type` without weights, and asks it for its spec.
- **`tests/dataset_v2/`**: see below.

## On-disk layout

Per directory (`<path>/cache/` by default, or under `cache_root`):

```
<cache_dir>/
  source.json                         # which dataset this cache belongs to
  listing/<listing_fp>/               # scan.py: manifest.arrow, manifest.json
  <model_name>/
    .lock                             # held by rank 0 during caching
    latents/                          # store.py: packs/, segments/, index.arrow, index.json, skipped.jsonl
    te_<i>_<te_name>/                 # one store per cached text encoder
    plans/<plan_fp>/                  # plan.py: *.arrow tables, plan.json (written last)
```

Plans refer to packs by position in the pack-name lists in `plan.json`, not through the mutable merged index, so a plan stays valid while later runs append to the same stores.

## Following one example through the system

1. `scan.py` lists `photos/cat.jpg` with its caption from `cat.txt` and writes it as manifest row 17.
2. In the media pass, the rank that owns item 17 computes `latent_key(latent_fp, row, rule)` for each resolution rule. For each key missing from the index, a worker decodes the image, `rule.assign` picks the bucket shape, and `preprocess_item` crops and resizes. The main loop batches it with other images of the same shape, calls `encode_latents`, and appends the record together with its `w/h/frames` in the index.
3. In the TE pass, the caption is processed (prefix, tag-shuffle variants), and each resulting `te_key` not yet in the TE store is encoded and appended.
4. `FragmentBuilder` looks the same keys up again and writes one `items` row, a `media_entries` row per resolution (bucket shape and latent locator), and an `examples` row per caption (caption row and TE record rows).
5. At training time, `TrainingDataset` maps a global example id to (directory, row) with `searchsorted` over offsets, reads the latent and TE records with one `pread` each, and `collate` builds the batch.

## Tests

`tests/dataset_v2/` runs on CPU (`python -m pytest tests/dataset_v2`). Useful starting points:

- `make_testdata.py` generates the synthetic dataset: images with their size drawn on them, videos with frame indices and audio, tar shards, masks, control folders, metadata files, and broken files.
- `fake_specs.py` provides deterministic fake VAEs and text encoders, which log each encode call so tests can assert what was (re)computed.
- `helpers.py`: `ds_config(...)` and `cache(...)`, the usual way a test builds a config and runs caching (including with 2 processes).
- One test file per module, plus `test_caching.py` (end-to-end incremental behavior), `test_training.py` (sampling, resume, dropout, collate) and `test_cli_gc.py` (CLI, `--gc`, interrupt and resume). Video tests are marked `video` and skip if ComfyUI isn't importable.

## Where to look when changing things

- Changing what goes into a key or fingerprint changes which records count as cached. Keys live in `plan.py` (`latent_key`, `te_key`) and `keys.py`. Listing, plan, order and split fingerprints have version constants (`LISTING_VERSION`, `PLAN_VERSION`, `ORDER_VERSION`, `SPLIT_VERSION`) to bump when their format or meaning changes.
- New per-directory settings: `config.py` (parsing and validation), then decide whether they affect listing (`listing_settings`), plans (`dir_plan_settings` in `plan.py`) or only sampling.
- New source container types: `CONTAINER_SUFFIXES` and `SourceReader` in `scan.py`. New storage backends: implement `Storage`.
- Design history, rejected alternatives and open items: §17 and §18 of the design doc.
