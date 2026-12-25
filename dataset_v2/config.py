"""Parse and validate dataset.toml and the dataset-related training config keys (design §3)."""
import math
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import toml

from .caption_fn import CaptionFnError
from .caption_fn import resolve as resolve_caption_fn
from .keys import h128
from .spec import RefSizing


class ConfigError(ValueError):
    pass


AR_KEYS = ('min_ar', 'max_ar', 'num_ar_buckets', 'ar_buckets')
RES_KEYS = ('resolutions',) + AR_KEYS
DEFAULT_SKIP_AR_ABOVE = 4.0

# Keys that can be set at the top level and overridden per directory.
DIR_KEYS = {
    'resolutions', 'min_ar', 'max_ar', 'num_ar_buckets', 'ar_buckets', 'skip_ar_above', 'frame_buckets', 'size_buckets',
    'video_clip_mode', 'caption_prefix', 'tag_shuffle_variants', 'tag_shuffle_delimiter', 'skip_empty_caption',
    'caption_dropout', 'caption_fn', 'caption_fn_args', 'num_repeats', 'sampling_weight', 'control_path', 'mask_path',
    'metadata_file', 'caption_columns', 'ref_sizing', 'ref_resolution',
    'eval_size', 'eval_fraction', 'eval_train_size', 'eval_train_fraction',
    'eval_name', 'eval_train_name', 'eval_resolutions', 'eval_seed',
}
DIR_ONLY_KEYS = {'path', 'group'}
TOP_ONLY_KEYS = {'sampling', 'seed', 'cache_root', 'directory'}

LEGACY_KEYS = {
    'enable_ar_bucket': 'AR bucketing is enabled by setting any of min_ar/max_ar/num_ar_buckets/ar_buckets at the top level',
    'cache_shuffle_num': 'use tag_shuffle_variants',
    'shuffle_tags': 'use tag_shuffle_variants',
    'cache_shuffle_delimiter': 'use tag_shuffle_delimiter',
    'online_captions': 'use metadata_file (jsonl/parquet)',
    'uncond_fraction': 'use caption_dropout (dataset config, per directory)',
    'map_num_proc': 'use caching_num_workers in the training config',
    'default_mask_file': 'dropped',
    'subsample_ratio': 'dropped',
    'shuffle_metadata': 'dropped',
}

# Keys the legacy code read from the training config that v2 replaces. Rejected so they aren't silently ignored.
TRAINING_LEGACY_KEYS = {
    'uncond_fraction': LEGACY_KEYS['uncond_fraction'],
    'map_num_proc': LEGACY_KEYS['map_num_proc'],
    'video_clip_mode': 'set video_clip_mode in the dataset config (top level or per directory)',
}

VIDEO_CLIP_MODES = ('single_beginning', 'single_middle')
REF_SIZINGS = ('match_target', 'own_ar')


@dataclass(frozen=True)
class DirectoryConfig:
    path: str                       # resolved absolute path
    control_paths: tuple            # resolved absolute paths
    mask_path: str | None
    metadata_file: str | None       # resolved absolute path
    mode: str                       # 'ar' | 'free' | 'sized'
    resolutions: tuple              # ((w, h), ...) sorted by area; empty in sized mode
    ars: tuple                      # AR list (3 decimals) in 'ar' mode; empty otherwise
    frame_buckets: tuple            # raw (1 added, sorted, deduped); alignment depends on the spec
    size_buckets: tuple             # ((w, h, frames), ...) in sized mode
    video_clip_mode: str
    caption_prefix: str
    tag_shuffle_variants: int
    tag_shuffle_delimiter: str
    skip_empty_caption: bool
    caption_dropout: float
    num_repeats: float
    sampling_weight: float
    cache_dir: str
    index: int                      # position in the toml (for messages only)
    caption_fn: str | None = None   # 'module:function' or '/abs/file.py:function' (see caption_fn.py)
    caption_fn_args: dict = field(default_factory=dict, hash=False)
    caption_columns: tuple = ()     # metadata columns whose non-null values are the item's captions, in order
    eval_size: int | None = None
    eval_fraction: float | None = None
    eval_train_size: int | None = None
    eval_train_fraction: float | None = None
    eval_name: str = 'eval'
    eval_train_name: str = 'eval_train'
    eval_resolutions: tuple = ()    # subset of resolutions for eval; empty = all resolutions
    eval_seed: int = 0
    skip_ar_above: float = DEFAULT_SKIP_AR_ABOVE    # skip items whose own longer side / shorter side is above this
    group: str | None = None        # a global batch never mixes groups; None = the default group
    ref_sizing: RefSizing | None = None     # sizes of the reference images' latents; None = the model's default

    @property
    def num_resolutions(self) -> int:
        return 1 if self.mode == 'sized' else len(self.resolutions)

    @property
    def has_eval(self) -> bool:
        return self.eval_size is not None or self.eval_fraction is not None

    @property
    def has_eval_train(self) -> bool:
        return self.eval_train_size is not None or self.eval_train_fraction is not None

    @property
    def has_eval_split(self) -> bool:
        return self.has_eval or self.has_eval_train

    def eval_split_settings(self):
        return (self.eval_seed, self.eval_size, self.eval_fraction, self.eval_train_size, self.eval_train_fraction)

    def listing_settings(self):
        s = (self.path, list(self.control_paths), self.mask_path, self.metadata_file)
        # Added only when set, so directories without it keep their d_hash (and their sampling streams).
        return s + (list(self.caption_columns),) if self.caption_columns else s

    def d_hash(self) -> int:
        """Stable id for this directory, independent of its position in the toml."""
        return int.from_bytes(h128('dir', *self.listing_settings())[:8], 'little') & 0x7FFF_FFFF_FFFF_FFFF

    def name(self) -> str:
        return f'[[directory]] #{self.index} ({self.path})'

    def caption_settings(self):
        return (self.caption_prefix, self.tag_shuffle_variants, self.tag_shuffle_delimiter, self.skip_empty_caption)


@dataclass(frozen=True)
class DatasetConfig:
    directories: tuple
    sampling: str
    seed: int
    cache_root: str | None
    source: str | None = None

    @property
    def has_eval_splits(self) -> bool:
        return any(d.has_eval_split for d in self.directories)

    def inline_eval_specs(self) -> dict:
        """Return {name: (DatasetConfig, role)} for inline eval splits (role in ('eval', 'eval_train')),
        grouped by eval_name / eval_train_name in order of first appearance."""
        import dataclasses
        groups = {}
        for d in self.directories:
            if d.has_eval:
                groups.setdefault(d.eval_name, ('eval', []))[1].append(d)
            if d.has_eval_train:
                groups.setdefault(d.eval_train_name, ('eval_train', []))[1].append(d)
        return {
            name: (dataclasses.replace(self, directories=tuple(ds)), role)
            for name, (role, ds) in groups.items()
        }


def _sanitize(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]', '_', name) or 'dataset'


def cache_dir_for(path: str, cache_root: str | None) -> str:
    if cache_root is None:
        return os.path.join(path, 'cache')
    return os.path.join(cache_root, f'{_sanitize(os.path.basename(path))}-{h128(path).hex()[:12]}')


def _resolve_path(p, base_dir):
    p = os.path.expanduser(str(p))
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    return os.path.realpath(p)


def _normalize_resolutions(values, where):
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        raise ConfigError(f'{where}: resolutions must be a non-empty list')
    out = []
    for r in values:
        if isinstance(r, (list, tuple)):
            if len(r) != 2:
                raise ConfigError(f'{where}: resolution {r!r} must be a side length or [w, h]')
            w, h = int(r[0]), int(r[1])
        elif isinstance(r, (int, float)):
            w = h = int(r)
        else:
            raise ConfigError(f'{where}: invalid resolution {r!r}')
        if w <= 0 or h <= 0:
            raise ConfigError(f'{where}: resolution {r!r} must be positive')
        out.append((w, h))
    out = sorted(set(out), key=lambda wh: (wh[0] * wh[1], wh))
    return tuple(out)


def _ar_list(cfg, where):
    if 'ar_buckets' in cfg:
        ars = []
        for a in cfg['ar_buckets']:
            if isinstance(a, (list, tuple)):
                if len(a) != 2:
                    raise ConfigError(f'{where}: ar_buckets entry {a!r} must be a ratio or [w, h]')
                a = a[0] / a[1]
            if a <= 0:
                raise ConfigError(f'{where}: ar_buckets entry {a!r} must be positive')
            ars.append(float(a))
    else:
        ars = np.geomspace(float(cfg['min_ar']), float(cfg['max_ar']), int(cfg['num_ar_buckets'])).tolist()
    ars = sorted(set(round(a, 3) for a in ars))
    if not ars:
        raise ConfigError(f'{where}: empty AR bucket list')
    return tuple(ars)


def _check_unknown(d: dict, allowed: set, where: str):
    for k in d:
        if k not in allowed:
            msg = f'{where}: unknown key {k!r}'
            if k in LEGACY_KEYS:
                msg += f' (legacy key: {LEGACY_KEYS[k]})'
            else:
                msg += '. Legacy key mapping: ' + '; '.join(f'{a}: {b}' for a, b in LEGACY_KEYS.items())
            raise ConfigError(msg)


def _parse_split_amount(top: dict, d: dict, size_key: str, frac_key: str, allow_one: bool, where: str):
    if size_key in d and frac_key in d:
        raise ConfigError(f'{where}: {size_key} and {frac_key} cannot both be set')
    if size_key in d:
        size, frac = d[size_key], None
    elif frac_key in d:
        size, frac = None, d[frac_key]
    else:
        size, frac = top.get(size_key), top.get(frac_key)
    if size is not None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ConfigError(f'{where}: {size_key} must be a non-negative integer')
        size = None if size == 0 else int(size)
    if frac is not None:
        if isinstance(frac, bool) or not isinstance(frac, (int, float)) or math.isnan(float(frac)):
            raise ConfigError(f'{where}: {frac_key} must be a number')
        frac = float(frac)
        hi_ok = frac <= 1.0 if allow_one else frac < 1.0
        if not (0.0 <= frac and hi_ok):
            bound = '[0, 1]' if allow_one else '[0, 1)'
            raise ConfigError(f'{where}: {frac_key} must be in {bound}')
        frac = None if frac == 0.0 else frac
    return size, frac


def _parse_ref_sizing(top: dict, d: dict, where: str) -> RefSizing | None:
    mode = d.get('ref_sizing', top.get('ref_sizing'))
    if mode is not None and mode not in REF_SIZINGS:
        raise ConfigError(f'{where}: ref_sizing must be one of {REF_SIZINGS}, got {mode!r}')
    resolution = d.get('ref_resolution', top.get('ref_resolution'))
    if mode == 'match_target' and 'ref_sizing' in d and 'ref_resolution' not in d:
        resolution = None       # an inherited ref_resolution belongs to the inherited ref_sizing
    if resolution is None:
        return None if mode is None else RefSizing(mode)
    if mode != 'own_ar':
        raise ConfigError(f"{where}: ref_resolution needs ref_sizing = 'own_ar'")
    ((w, h),) = _normalize_resolutions([resolution], f'{where}: ref_resolution')
    return RefSizing(mode, w * h)


def parse_dataset_config(cfg: dict, base_dir: str | None = None, source: str | None = None) -> DatasetConfig:
    """Parse a dataset.toml dict. Relative paths are resolved against base_dir (default: cwd)."""
    base_dir = base_dir or os.getcwd()
    cfg = dict(cfg)
    _check_unknown(cfg, DIR_KEYS | DIR_ONLY_KEYS | TOP_ONLY_KEYS, 'dataset config (top level)')
    for k in DIR_ONLY_KEYS:
        if k in cfg:
            raise ConfigError(f'dataset config: {k!r} must be set inside a [[directory]] table')
    if 'eval_size' in cfg and 'eval_fraction' in cfg:
        raise ConfigError('dataset config (top level): eval_size and eval_fraction cannot both be set')
    if 'eval_train_size' in cfg and 'eval_train_fraction' in cfg:
        raise ConfigError('dataset config (top level): eval_train_size and eval_train_fraction cannot both be set')
    if 'eval_resolutions' in cfg:
        _normalize_resolutions(cfg['eval_resolutions'], 'dataset config (top level): eval_resolutions')

    sampling = cfg.get('sampling', 'fixed')
    if sampling not in ('fixed', 'random'):
        raise ConfigError(f"dataset config: sampling must be 'fixed' or 'random', got {sampling!r}")
    seed = int(cfg.get('seed', 0))
    cache_root = _resolve_path(cfg['cache_root'], base_dir) if cfg.get('cache_root') is not None else None

    top_sized = 'size_buckets' in cfg
    top_res = any(k in cfg for k in RES_KEYS)
    if top_sized and top_res:
        raise ConfigError('dataset config (top level): size_buckets cannot be combined with resolutions or AR keys')
    ar_enabled = any(k in cfg for k in AR_KEYS)

    dirs_raw = cfg.get('directory', [])
    if not isinstance(dirs_raw, list) or not dirs_raw:
        raise ConfigError('dataset config: at least one [[directory]] is required')

    directories = []
    for i, d in enumerate(dirs_raw):
        where = f'[[directory]] #{i}'
        if not isinstance(d, dict):
            raise ConfigError(f'{where}: must be a table')
        _check_unknown(d, DIR_KEYS | DIR_ONLY_KEYS, where)
        if 'path' not in d:
            raise ConfigError(f'{where}: path is required')
        path = _resolve_path(d['path'], base_dir)
        where = f'[[directory]] #{i} ({path})'
        if not os.path.isdir(path):
            raise ConfigError(f'{where}: path does not exist or is not a directory')

        dir_sized = 'size_buckets' in d
        dir_res = any(k in d for k in RES_KEYS)
        if dir_sized and dir_res:
            raise ConfigError(f'{where}: size_buckets cannot be combined with resolutions or AR keys')
        if any(k in d for k in AR_KEYS) and not ar_enabled:
            raise ConfigError(f'{where}: AR bucketing cannot be turned on per directory; set the AR keys at the top level')

        def get(key, default=None):
            return d[key] if key in d else cfg.get(key, default)

        if dir_sized or (top_sized and not dir_res):
            mode = 'sized'
        else:
            mode = 'ar' if ar_enabled else 'free'

        resolutions, ars, size_buckets = (), (), ()
        if mode == 'sized':
            sb = get('size_buckets')
            if not isinstance(sb, list) or not sb:
                raise ConfigError(f'{where}: size_buckets must be a non-empty list of [w, h, frames]')
            out = []
            for b in sb:
                if not isinstance(b, (list, tuple)) or len(b) != 3 or any(int(x) <= 0 for x in b):
                    raise ConfigError(f'{where}: size bucket {b!r} must be [w, h, frames] with positive values')
                out.append(tuple(int(x) for x in b))
            size_buckets = tuple(sorted(set(out), key=lambda t: (t[2], t[0], t[1])))
        else:
            if get('resolutions') is None:
                raise ConfigError(f'{where}: resolutions (or size_buckets) must be set')
            resolutions = _normalize_resolutions(get('resolutions'), where)
            if mode == 'ar':
                eff = {k: get(k) for k in AR_KEYS if get(k) is not None}
                if 'ar_buckets' in eff:
                    extra = [k for k in ('min_ar', 'max_ar', 'num_ar_buckets') if k in eff]
                    if extra:
                        raise ConfigError(f'{where}: ar_buckets cannot be combined with {extra}')
                else:
                    missing = [k for k in ('min_ar', 'max_ar', 'num_ar_buckets') if k not in eff]
                    if missing:
                        raise ConfigError(f'{where}: AR bucketing needs min_ar, max_ar and num_ar_buckets (or ar_buckets); missing {missing}')
                    if not (0 < float(eff['min_ar']) <= float(eff['max_ar'])) or int(eff['num_ar_buckets']) < 1:
                        raise ConfigError(f'{where}: need 0 < min_ar <= max_ar and num_ar_buckets >= 1')
                ars = _ar_list(eff, where)

        skip_ar_above = get('skip_ar_above', DEFAULT_SKIP_AR_ABOVE)
        if isinstance(skip_ar_above, bool) or not isinstance(skip_ar_above, (int, float)) or not skip_ar_above >= 1:
            raise ConfigError(f'{where}: skip_ar_above must be a number >= 1 (inf for no limit)')

        fb = get('frame_buckets', [1])
        if not isinstance(fb, list) or any(int(f) < 1 for f in fb):
            raise ConfigError(f'{where}: frame_buckets must be a list of positive ints')
        frame_buckets = tuple(sorted(set([1] + [int(f) for f in fb])))

        clip_mode = get('video_clip_mode', 'single_beginning')
        if clip_mode not in VIDEO_CLIP_MODES:
            raise ConfigError(f'{where}: video_clip_mode must be one of {VIDEO_CLIP_MODES}')

        num_repeats = float(get('num_repeats', 1))
        if num_repeats <= 0:
            raise ConfigError(f'{where}: num_repeats must be > 0')
        sampling_weight = float(get('sampling_weight', 1.0))
        if sampling_weight < 0:
            raise ConfigError(f'{where}: sampling_weight must be >= 0')
        caption_dropout = float(get('caption_dropout', 0.0))
        if not (0 <= caption_dropout < 1):
            raise ConfigError(f'{where}: caption_dropout must be in [0, 1)')
        if sampling == 'random' and num_repeats != 1:
            warnings.warn(f'{where}: num_repeats is ignored in random sampling mode')
            num_repeats = 1.0
        if sampling == 'fixed' and sampling_weight != 1.0:
            warnings.warn(f'{where}: sampling_weight is ignored in fixed sampling mode')
            sampling_weight = 1.0
        caption_fn = get('caption_fn')
        if caption_fn is not None:
            try:
                caption_fn = resolve_caption_fn(caption_fn, base_dir)
            except CaptionFnError as e:
                raise ConfigError(f'{where}: {e}') from None
        caption_fn_args = get('caption_fn_args', {})
        if not isinstance(caption_fn_args, dict):
            raise ConfigError(f'{where}: caption_fn_args must be a table')
        if caption_fn_args and caption_fn is None:
            raise ConfigError(f'{where}: caption_fn_args is set but caption_fn is not')
        tsv = int(get('tag_shuffle_variants', 0))
        if tsv < 0:
            raise ConfigError(f'{where}: tag_shuffle_variants must be >= 0')

        cp = get('control_path')
        if cp is None:
            control_paths = ()
        else:
            control_paths = tuple(_resolve_path(p, base_dir) for p in ([cp] if isinstance(cp, str) else cp))
        for p in control_paths:
            if not os.path.isdir(p):
                raise ConfigError(f'{where}: control_path {p} does not exist or is not a directory')
        mask_path = _resolve_path(get('mask_path'), base_dir) if get('mask_path') is not None else None
        if mask_path is not None and not os.path.isdir(mask_path):
            raise ConfigError(f'{where}: mask_path {mask_path} does not exist or is not a directory')
        mf = get('metadata_file')
        metadata_file = _resolve_path(mf, path) if mf is not None else None
        if metadata_file is not None:
            if not os.path.isfile(metadata_file):
                raise ConfigError(f'{where}: metadata_file {metadata_file} does not exist')
            if not metadata_file.endswith(('.parquet', '.jsonl')):
                raise ConfigError(f'{where}: metadata_file must be .parquet or .jsonl')
        cc = get('caption_columns')
        caption_columns = ()
        if cc is not None:
            if (not isinstance(cc, list) or not cc or not all(isinstance(c, str) and c for c in cc)
                    or len(set(cc)) != len(cc)):
                raise ConfigError(f'{where}: caption_columns must be a non-empty list of distinct column names')
            if metadata_file is None:
                raise ConfigError(f'{where}: caption_columns needs a metadata_file')
            caption_columns = tuple(cc)

        eval_size, eval_fraction = _parse_split_amount(cfg, d, 'eval_size', 'eval_fraction', False, where)
        eval_train_size, eval_train_fraction = _parse_split_amount(
            cfg, d, 'eval_train_size', 'eval_train_fraction', True, where)
        eval_name = get('eval_name', 'eval')
        if not isinstance(eval_name, str) or not eval_name.strip():
            raise ConfigError(f'{where}: eval_name must be a non-empty string')
        if 'eval_train_name' in d:
            eval_train_name = d['eval_train_name']
        elif 'eval_name' in d:
            eval_train_name = f'{eval_name}_train'
        elif 'eval_train_name' in cfg:
            eval_train_name = cfg['eval_train_name']
        else:
            eval_train_name = f'{eval_name}_train'
        if not isinstance(eval_train_name, str) or not eval_train_name.strip():
            raise ConfigError(f'{where}: eval_train_name must be a non-empty string')
        eval_seed_raw = get('eval_seed', seed)
        if isinstance(eval_seed_raw, bool) or not isinstance(eval_seed_raw, int):
            raise ConfigError(f'{where}: eval_seed must be an integer')
        eval_seed = int(eval_seed_raw)
        participates_eval = (eval_size is not None or eval_fraction is not None
                             or eval_train_size is not None or eval_train_fraction is not None)
        er_raw = get('eval_resolutions')
        eval_resolutions = ()
        if er_raw is not None and (participates_eval or 'eval_resolutions' in d):
            if mode == 'sized':
                raise ConfigError(f'{where}: eval_resolutions cannot be used with size_buckets')
            eval_resolutions = _normalize_resolutions(er_raw, f'{where}: eval_resolutions')
            extra_res = [r for r in eval_resolutions if r not in resolutions]
            if extra_res:
                raise ConfigError(f'{where}: eval_resolutions {extra_res} must be a subset of resolutions '
                                  f'{list(resolutions)}')

        group = d.get('group')
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ConfigError(f'{where}: group must be a non-empty string')

        directories.append(DirectoryConfig(
            path=path, control_paths=control_paths, mask_path=mask_path, metadata_file=metadata_file,
            mode=mode, resolutions=resolutions, ars=ars, frame_buckets=frame_buckets, size_buckets=size_buckets,
            video_clip_mode=clip_mode, caption_prefix=str(get('caption_prefix', '')),
            tag_shuffle_variants=tsv, tag_shuffle_delimiter=str(get('tag_shuffle_delimiter', ', ')),
            skip_empty_caption=bool(get('skip_empty_caption', True)), caption_dropout=caption_dropout,
            num_repeats=num_repeats, sampling_weight=sampling_weight,
            cache_dir=cache_dir_for(path, cache_root), index=i,
            caption_fn=caption_fn, caption_fn_args=dict(caption_fn_args), caption_columns=caption_columns,
            eval_size=eval_size, eval_fraction=eval_fraction, eval_train_size=eval_train_size,
            eval_train_fraction=eval_train_fraction, eval_name=eval_name, eval_train_name=eval_train_name,
            eval_resolutions=eval_resolutions, eval_seed=eval_seed, skip_ar_above=float(skip_ar_above),
            group=group, ref_sizing=_parse_ref_sizing(cfg, d, where),
        ))

    modes = {d.mode for d in directories}
    if 'free' in modes and len(modes) > 1:
        raise ConfigError('dataset config: free mode (no AR bucketing) directories cannot be mixed with exact-shape '
                          '(AR bucketing or size_buckets) directories')
    seen = {}
    for d in directories:
        k = repr(d.listing_settings())
        if k in seen:
            raise ConfigError(f'{d.name()}: same path and listing settings as [[directory]] #{seen[k]}; use num_repeats instead')
        seen[k] = d.index
    eval_names = {d.eval_name for d in directories if d.has_eval}
    eval_train_names = {d.eval_train_name for d in directories if d.has_eval_train}
    overlap = eval_names & eval_train_names
    if overlap:
        raise ConfigError(f'dataset config: eval_name and eval_train_name cannot collide ({sorted(overlap)[0]!r})')

    return DatasetConfig(directories=tuple(directories), sampling=sampling, seed=seed, cache_root=cache_root, source=source)


def load_dataset_config(path: str) -> DatasetConfig:
    path = os.path.realpath(path)
    with open(path) as f:
        cfg = toml.load(f)
    return parse_dataset_config(cfg, base_dir=os.path.dirname(path), source=path)


def with_eval_overrides(ds: DatasetConfig) -> DatasetConfig:
    """Eval datasets force caption_dropout = 0."""
    import dataclasses
    return dataclasses.replace(ds, directories=tuple(dataclasses.replace(d, caption_dropout=0.0) for d in ds.directories))


# ---------------------------------------------------------------- training config


def _parse_bs(v, name):
    if v is None:
        return None
    if isinstance(v, int):
        if v < 1:
            raise ConfigError(f'{name} must be >= 1')
        return int(v)
    if isinstance(v, list):
        out = []
        for e in v:
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                raise ConfigError(f'{name}: entries must be [resolution, batch_size]')
            r, bs = e
            side = math.sqrt(r[0] * r[1]) if isinstance(r, (list, tuple)) else float(r)
            out.append((side, int(bs)))
        if not out:
            raise ConfigError(f'{name} must not be empty')
        return tuple(out)
    raise ConfigError(f'{name} must be an int or a list of [resolution, batch_size]')


def _parse_group_bs(v, name) -> dict:
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise ConfigError(f'{name} must be a table of group = batch size')
    return {g: _parse_bs(bs, f'{name}.{g}') for g, bs in v.items()}


@dataclass(frozen=True)
class TrainingDataConfig:
    dataset: str
    eval_datasets: tuple = ()                     # ((name, path), ...)
    micro_batch_size_per_gpu: object = 1
    image_micro_batch_size_per_gpu: object = None
    group_micro_batch_size_per_gpu: dict = field(default_factory=dict, hash=False)
    gradient_accumulation_steps: int = 1
    eval_micro_batch_size_per_gpu: object = 1
    eval_image_micro_batch_size_per_gpu: object = None
    eval_group_micro_batch_size_per_gpu: dict = field(default_factory=dict, hash=False)
    eval_gradient_accumulation_steps: int = 1
    caching_batch_size: int = 8
    video_caching_batch_size: int = 1
    text_encoder_caching_batch_size: int = 32
    caching_num_workers: int = 8
    scan_threads: int | None = None
    num_dataloader_workers: int = 2
    iteration_order_dir: str | None = None


def parse_training_config(cfg: dict, base_dir: str | None = None) -> TrainingDataConfig:
    if 'dataset' not in cfg:
        raise ConfigError('training config: dataset is required')
    for k, hint in TRAINING_LEGACY_KEYS.items():
        if k in cfg:
            raise ConfigError(f'training config: {k} is no longer supported ({hint})')
    base_dir = base_dir or os.getcwd()

    def p(x):
        return x if os.path.isabs(os.path.expanduser(x)) else (x if os.path.exists(x) else os.path.join(base_dir, x))

    evals = []
    for e in cfg.get('eval_datasets', []):
        if not isinstance(e, dict) or 'name' not in e or 'config' not in e:
            raise ConfigError('training config: eval_datasets entries must be {name = ..., config = ...}')
        evals.append((str(e['name']), p(e['config'])))
    cbs = int(cfg.get('caching_batch_size', 8))
    mbs = _parse_bs(cfg.get('micro_batch_size_per_gpu', 1), 'micro_batch_size_per_gpu')
    image_mbs = _parse_bs(cfg.get('image_micro_batch_size_per_gpu'), 'image_micro_batch_size_per_gpu')
    group_mbs = _parse_group_bs(cfg.get('group_micro_batch_size_per_gpu'), 'group_micro_batch_size_per_gpu')
    # Eval batch sizes default to the training ones. An explicit eval_micro_batch_size_per_gpu also applies to images
    # and groups unless eval_image_micro_batch_size_per_gpu / eval_group_micro_batch_size_per_gpu is set.
    if 'eval_micro_batch_size_per_gpu' in cfg:
        eval_mbs = _parse_bs(cfg['eval_micro_batch_size_per_gpu'], 'eval_micro_batch_size_per_gpu')
        eval_image_mbs, eval_group_mbs = None, {}
    else:
        eval_mbs, eval_image_mbs, eval_group_mbs = mbs, image_mbs, group_mbs
    if 'eval_image_micro_batch_size_per_gpu' in cfg:
        eval_image_mbs = _parse_bs(cfg['eval_image_micro_batch_size_per_gpu'], 'eval_image_micro_batch_size_per_gpu')
    if 'eval_group_micro_batch_size_per_gpu' in cfg:
        eval_group_mbs = _parse_group_bs(cfg['eval_group_micro_batch_size_per_gpu'], 'eval_group_micro_batch_size_per_gpu')
    return TrainingDataConfig(
        dataset=p(cfg['dataset']),
        eval_datasets=tuple(evals),
        micro_batch_size_per_gpu=mbs,
        image_micro_batch_size_per_gpu=image_mbs,
        group_micro_batch_size_per_gpu=group_mbs,
        gradient_accumulation_steps=int(cfg.get('gradient_accumulation_steps', 1)),
        eval_micro_batch_size_per_gpu=eval_mbs,
        eval_image_micro_batch_size_per_gpu=eval_image_mbs,
        eval_group_micro_batch_size_per_gpu=eval_group_mbs,
        eval_gradient_accumulation_steps=int(cfg.get('eval_gradient_accumulation_steps', 1)),
        caching_batch_size=cbs,
        video_caching_batch_size=int(cfg.get('video_caching_batch_size', 1)),
        text_encoder_caching_batch_size=int(cfg.get('text_encoder_caching_batch_size', cbs)),
        caching_num_workers=int(cfg.get('caching_num_workers', 8)),
        scan_threads=int(cfg['scan_threads']) if cfg.get('scan_threads') is not None else None,
        num_dataloader_workers=int(cfg.get('num_dataloader_workers', 2)),
        iteration_order_dir=cfg.get('iteration_order_dir'),
    )


def load_training_config(path: str) -> tuple[dict, TrainingDataConfig]:
    with open(path) as f:
        cfg = toml.load(f)
    return cfg, parse_training_config(cfg, base_dir=os.path.dirname(os.path.realpath(path)))


def warn_unknown_groups(t: TrainingDataConfig, datasets):
    """Warn about batch sizes for groups that no directory of `datasets` (all training and eval ones) is in."""
    groups = {d.group for ds in datasets for d in ds.directories}
    unknown = sorted((t.group_micro_batch_size_per_gpu.keys() | t.eval_group_micro_batch_size_per_gpu.keys()) - groups)
    if unknown:
        warnings.warn(f'training config: batch sizes are set for groups {unknown}, but no [[directory]] has such a group')


def lookup_bs(spec, side: float) -> int:
    if isinstance(spec, int):
        return spec
    best = min(spec, key=lambda e: (abs(e[0] - side), e[0]))
    return best[1]


@dataclass(frozen=True)
class BatchConfig:
    micro_batch_size_per_gpu: object = 1
    image_micro_batch_size_per_gpu: object = None
    grad_accum: int = 1
    dp_world: int = 1
    group_micro_batch_size_per_gpu: dict = field(default_factory=dict, hash=False)   # overrides the others

    @classmethod
    def from_training_config(cls, t: TrainingDataConfig, dp_world: int):
        return cls(t.micro_batch_size_per_gpu, t.image_micro_batch_size_per_gpu, t.gradient_accumulation_steps, dp_world,
                   t.group_micro_batch_size_per_gpu)

    @classmethod
    def for_eval(cls, t: TrainingDataConfig, dp_world: int):
        return cls(t.eval_micro_batch_size_per_gpu, t.eval_image_micro_batch_size_per_gpu,
                   t.eval_gradient_accumulation_steps, dp_world, t.eval_group_micro_batch_size_per_gpu)

    def micro_bs(self, side: float, frames: int, group: str | None = None) -> int:
        if group in self.group_micro_batch_size_per_gpu:
            return lookup_bs(self.group_micro_batch_size_per_gpu[group], side)
        if frames == 1 and self.image_micro_batch_size_per_gpu is not None:
            return lookup_bs(self.image_micro_batch_size_per_gpu, side)
        return lookup_bs(self.micro_batch_size_per_gpu, side)

    def per_rank(self, side: float, frames: int, group: str | None = None) -> int:
        return self.micro_bs(side, frames, group) * self.grad_accum

    def gbs(self, side: float, frames: int, group: str | None = None) -> int:
        return self.per_rank(side, frames, group) * self.dp_world

    def grad_scale(self, side: float, frames: int, group: str | None) -> float:
        """Gradient scale for a batch of this group. The loss is a mean over the batch, so an example's effect on the
        weights is proportional to 1 / batch size. A group's own batch size is there to fit memory (e.g. reference images
        make sequences longer), not to give its examples more or less weight. So this gives them the weight they'd have
        with the batch size of the default group at the same resolution. Differences between resolutions stay."""
        return self.micro_bs(side, frames, group) / self.micro_bs(side, frames)
