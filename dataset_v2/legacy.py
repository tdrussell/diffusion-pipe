"""Detect and delete caches written by the legacy dataset code (utils/dataset.py, utils/cache.py).

The legacy code cached each model under `<directory path>/cache/<model name>/`, and `<directory path>/cache/` is also
dataset_v2's default cache location. A legacy cache for the model being cached can't be reused, and the two don't
coexist: caching that model fails while its legacy cache exists, and --regenerate_cache deletes it. Legacy caches of
other models are left alone. This relies on `DatasetSpec.model_name` being the same as the legacy pipeline's `name`.

The check always looks at `<path>/cache/<model name>/`, also when `cache_root` is set, because that is where the
legacy code wrote.

Recognized legacy entries in that folder (the layout since 2024-11): `metadata/`, `cache_<bucket>/`,
`ar_frames_<...>/` and `uncond_text_embeddings_<i>/`. None of these are names dataset_v2 creates there (`.lock`,
`latents/`, `te_<i>_<name>/`, `plans/`). Older layouts, with `.arrow` files directly in `cache/`, belong to no
particular model and are ignored.
"""
import os

LEGACY_ENTRIES = ('metadata',)
LEGACY_PREFIXES = ('cache_', 'ar_frames_', 'uncond_text_embeddings_')


class LegacyCacheError(RuntimeError):
    pass


def legacy_model_dir(path: str, model_name: str) -> str:
    return os.path.join(path, 'cache', model_name)


def find_legacy_cache(path: str, model_name: str) -> list[str]:
    """Paths of legacy cache entries for `model_name` under `<path>/cache/` (empty if there are none)."""
    md = legacy_model_dir(path, model_name)
    if not os.path.isdir(md):
        return []
    return [os.path.join(md, name) for name in sorted(os.listdir(md))
            if name in LEGACY_ENTRIES or name.startswith(LEGACY_PREFIXES)]


def legacy_cache_models(path: str) -> list[str]:
    """Names of the models with a legacy cache under `<path>/cache/` (cheap: no model needed)."""
    root = os.path.join(path, 'cache')
    if not os.path.isdir(root):
        return []
    return [name for name in sorted(os.listdir(root))
            if os.path.isdir(os.path.join(root, name)) and find_legacy_cache(path, name)]


def check_no_legacy_cache(paths, model_name: str) -> None:
    """Raise LegacyCacheError if any directory in `paths` has a legacy cache for `model_name`."""
    found = {p: find_legacy_cache(p, model_name) for p in sorted(set(paths))}
    found = {p: f for p, f in found.items() if f}
    if not found:
        return
    lines = [f'  {legacy_model_dir(p, model_name)} ({", ".join(os.path.basename(e) for e in f)})'
             for p, f in found.items()]
    raise LegacyCacheError(
        f'Found a {model_name!r} cache written by the previous dataset code, which the new caching cannot use:\n'
        + '\n'.join(lines)
        + '\nRun cache_dataset.py again with --regenerate_cache to delete it and build a new cache.')


def delete_legacy_cache(path: str, model_name: str, storage, log=print) -> list[str]:
    """Delete the legacy cache entries for `model_name` under `<path>/cache/`, then the folders left empty.
    dataset_v2 files and other models' caches are kept. Returns the deleted paths."""
    entries = find_legacy_cache(path, model_name)
    for p in entries:
        log(f'--regenerate_cache: deleting legacy cache {p}')
        storage.delete(p)
    if entries:
        md = legacy_model_dir(path, model_name)
        for d in (md, os.path.dirname(md)):
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)
    return entries
