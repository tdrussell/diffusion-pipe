"""Cache a dataset for training: list sources, compute latents and text embeddings on every GPU, write plans.

    python cache_dataset.py --config training_config.toml [--regenerate_cache] [--rescan] [--num_gpus N] [--gc [--yes]]

See design_docs/dataset_v2_design_doc.md.
"""
import argparse
import os
import sys

# Spawned processes (caching ranks and their dataloader workers) inherit sys.path, where model modules have put
# submodules/ComfyUI first, and run this file before anything else. ComfyUI's `utils` package would then shadow ours
# (a namespace package, which loses to a regular package anywhere on the path). Import ours with ComfyUI hidden.
_comfy_dir = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submodules', 'ComfyUI'))
_sys_path = sys.path[:]
sys.path[:] = [p for p in sys.path if os.path.realpath(p or '.') != _comfy_dir]
import utils.common  # noqa: E402
sys.path[:] = _sys_path

import torch

from dataset_v2.caching import CacheOptions, run_caching, run_gc
from dataset_v2.config import BatchConfig, load_dataset_config, load_training_config, with_eval_overrides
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
    cls = get_model_class(model_type)
    if not hasattr(cls, 'get_dataset_spec'):
        raise NotImplementedError(
            f'Model type {model_type!r} ({cls.__name__}) does not implement get_dataset_spec() yet, so it cannot be '
            'used with cache_dataset.py. train.py caches the dataset itself for this model.')
    return cls(config).get_dataset_spec()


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
    datasets = [load_dataset_config(tcfg.dataset)]
    for _, path in tcfg.eval_datasets:
        datasets.append(with_eval_overrides(load_dataset_config(path)))
    spec = spec_factory(config)
    if args.gc:
        run_gc(datasets, spec, yes=args.yes)
        return 0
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
    except KeyboardInterrupt:
        print('Interrupted. Run the same command again to resume.', file=sys.stderr)
        sys.exit(130)
