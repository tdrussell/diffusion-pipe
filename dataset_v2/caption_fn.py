"""User caption functions (the `caption_fn` dataset key): build each example's caption at training time.

`caption_fn = 'package.module:function'` names an importable module (the repo root is on the path);
`caption_fn = 'path/to/file.py:function'` loads a file (relative paths are resolved against the dataset config's
folder). The function is called as

    function(caption: str, extra: dict, rng: numpy.random.Generator, **caption_fn_args) -> str

once per example, every time the example is loaded, in the dataset worker processes. `caption` is the processed
caption (prefix and tag shuffling applied), `extra` the item's extra metadata columns (`batch['extra']`), and `rng` a
generator seeded by (seed, step, position in the global batch), so a run is reproducible and the same image gets a
fresh draw each time it comes up. Not called for examples that caption dropout empties.
"""
import hashlib
import importlib
import importlib.util
import os
import sys


class CaptionFnError(ValueError):
    pass


def resolve(ref, base_dir: str) -> str:
    """Validate a `caption_fn` value; a file path becomes absolute. Returns 'target:function'."""
    if not isinstance(ref, str) or ref.count(':') < 1:
        raise CaptionFnError(f"caption_fn must be 'module:function' or 'file.py:function', got {ref!r}")
    target, _, name = ref.rpartition(':')
    if not target or not name.isidentifier():
        raise CaptionFnError(f"caption_fn must be 'module:function' or 'file.py:function', got {ref!r}")
    if target.endswith('.py'):
        path = os.path.expanduser(target)
        if not os.path.isabs(path):
            path = os.path.join(base_dir, path)
        path = os.path.realpath(path)
        if not os.path.isfile(path):
            raise CaptionFnError(f'caption_fn: file {path} does not exist')
        return f'{path}:{name}'
    return f'{target}:{name}'


_cache = {}


def load(ref: str):
    """Import the function named by a resolved `caption_fn` value (cached per process)."""
    fn = _cache.get(ref)
    if fn is not None:
        return fn
    target, _, name = ref.rpartition(':')
    try:
        if target.endswith('.py'):
            mod_name = '_caption_fn_' + hashlib.sha1(target.encode()).hexdigest()[:12]
            mod = sys.modules.get(mod_name)
            if mod is None:
                spec = importlib.util.spec_from_file_location(mod_name, target)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                try:
                    spec.loader.exec_module(mod)
                except BaseException:
                    del sys.modules[mod_name]
                    raise
        else:
            mod = importlib.import_module(target)
    except Exception as e:
        raise CaptionFnError(f'caption_fn {ref!r}: importing {target} failed: {type(e).__name__}: {e}') from e
    fn = getattr(mod, name, None)
    if not callable(fn):
        raise CaptionFnError(f'caption_fn {ref!r}: {target} has no function {name!r}')
    _cache[ref] = fn
    return fn
