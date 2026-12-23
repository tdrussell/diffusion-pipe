"""Cache a dataset for training: list sources, compute latents and text embeddings on every GPU, write plans.

    python cache_dataset.py --config training_config.toml [--regenerate_cache] [--rescan] [--num_gpus N] [--gc [--yes]]

See docs/design_docs/dataset_v2_design_doc.md.
"""
import argparse
import functools
import sys

import torch

from dataset_v2.caching import CacheOptions, CachingError, run_caching, run_gc
from dataset_v2.legacy import LegacyCacheError
from dataset_v2.config import BatchConfig, ConfigError, load_dataset_config, load_training_config, warn_unknown_groups, with_eval_overrides
from models.registry import check_model_type, get_model_class
from utils import common
from utils.config import normalize_config

def spec_from_training_config(config: dict):
    """Construct the model (no diffusion-model weights) and get its DatasetSpec. `config` is the raw TOML dict."""
    model_type = config.get('model', {}).get('type')
    check_model_type(model_type)
    # Normalize the way train.py does, and set AUTOCAST_DTYPE before the model module is imported.
    config = normalize_config(config)
    common.AUTOCAST_DTYPE = config['model']['dtype']
    return get_model_class(model_type)(config).get_dataset_spec()


def plain(obj):
    """A copy of a loaded TOML document with only plain dicts and lists. The toml library returns inline tables as
    instances of a class local to a function, which doesn't pickle."""
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj


def make_spec_factory(spec_factory, config: dict):
    """The picklable zero-argument spec factory each caching process calls."""
    return functools.partial(spec_factory, plain(config))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='training config (toml)')
    p.add_argument('--regenerate_cache', action='store_true',
                   help="delete this model's stores, plans and the listing for every directory, and any cache "
                        "written for this model by the legacy dataset code, then rebuild")
    p.add_argument('--rescan', action='store_true', help='list every directory again and compute what changed')
    p.add_argument('--num_gpus', type=int, default=None, help='default: all visible CUDA devices; 0 = CPU')
    p.add_argument('--gc', action='store_true',
                   help='delete records not referenced by the current config, and plans other than the current ones')
    p.add_argument('--yes', action='store_true', help='with --gc: do not ask for confirmation')
    return p.parse_args(argv)


def main(argv=None, spec_factory=spec_from_training_config):
    args = parse_args(argv)
    config, tcfg = load_training_config(args.config)
    train_ds = load_dataset_config(tcfg.dataset)
    datasets = [train_ds]
    inline_names = set(train_ds.inline_eval_specs())
    seen_eval_names = set()
    for name, path in tcfg.eval_datasets:
        ds = load_dataset_config(path)
        if ds.has_eval_splits:
            raise ConfigError(f'eval dataset {name!r} ({path}): eval_datasets configs cannot define inline eval splits')
        if name in seen_eval_names:
            raise ConfigError(f'duplicate eval dataset name {name!r}')
        if name in inline_names:
            raise ConfigError(f'inline eval split {name!r} collides with an entry in eval_datasets')
        seen_eval_names.add(name)
        datasets.append(with_eval_overrides(ds))
    warn_unknown_groups(tcfg, datasets)
    if spec_factory is spec_from_training_config:
        check_model_type(config.get('model', {}).get('type'))     # here, rather than once per caching process
    if args.gc:
        run_gc(datasets, spec_factory(config), yes=args.yes)
        return 0
    # Each caching process builds the model itself, after selecting its GPU. Building it here would import ComfyUI,
    # which initializes CUDA on GPU 0 and keeps a context there for the whole run, taking memory from that GPU's rank.
    spec = make_spec_factory(spec_factory, config)
    opts = CacheOptions.from_training_config(tcfg, regenerate_cache=args.regenerate_cache, rescan=args.rescan)
    # For the summary's dropped-by-rounding column: assume training uses every local GPU.
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    dp = max(1, (args.num_gpus or n_gpus) // int(config.get('pipeline_stages', 1)))
    opts.batch_config = BatchConfig.from_training_config(tcfg, dp)
    if args.num_gpus == 0 or not torch.cuda.is_available():
        run_caching(datasets, spec, opts, num_procs=1, device_type='cpu')
    else:
        run_caching(datasets, spec, opts, num_procs=args.num_gpus, device_type='cuda')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (CachingError, LegacyCacheError) as e:
        print(f'\n{e}', file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print('Interrupted. Run the same command again to resume.', file=sys.stderr)
        sys.exit(130)
