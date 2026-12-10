"""Cache a dataset for training: list sources, compute latents and text embeddings on every GPU, write plans.

    python cache_dataset.py --config training_config.toml [--regenerate_cache] [--rescan] [--num_gpus N] [--gc [--yes]]

See design_docs/dataset_v2_design_doc.md.
"""
import argparse
import importlib
import sys

import torch

from dataset_v2.caching import CacheOptions, run_caching, run_gc
from dataset_v2.config import BatchConfig, load_dataset_config, load_training_config, with_eval_overrides

# model.type → (module, class). Mirrors the dispatch in train.py.
MODEL_CLASSES = {
    'flux': ('models.flux', 'FluxPipeline'),
    'ltx-video': ('models.ltx_video', 'LTXVideoPipeline'),
    'hunyuan-video': ('models.hunyuan_video', 'HunyuanVideoPipeline'),
    'sdxl': ('models.sdxl', 'SDXLPipeline'),
    'cosmos': ('models.cosmos', 'CosmosPipeline'),
    'lumina_2': ('models.lumina_2', 'Lumina2Pipeline'),
    'wan': ('models.wan.wan', 'WanPipeline'),
    'chroma': ('models.chroma', 'ChromaPipeline'),
    'hidream': ('models.hidream', 'HiDreamPipeline'),
    'sd3': ('models.sd3', 'SD3Pipeline'),
    'cosmos_predict2': ('models.cosmos_predict2', 'CosmosPredict2Pipeline'),
    'anima': ('models.cosmos_predict2', 'CosmosPredict2Pipeline'),
    'omnigen2': ('models.omnigen2', 'OmniGen2Pipeline'),
    'qwen_image': ('models.qwen_image', 'QwenImagePipeline'),
    'hunyuan_image': ('models.hunyuan_image', 'HunyuanImagePipeline'),
    'auraflow': ('models.auraflow', 'AuraFlowPipeline'),
    'z_image': ('models.z_image', 'ZImagePipeline'),
    'hunyuan_video_15': ('models.hunyuan_video_15', 'HunyuanVideo15Pipeline'),
    'flux2': ('models.flux2', 'Flux2Pipeline'),
    'ernie_image': ('models.ernie_image', 'ErnieImagePipeline'),
    'ltx2': ('models.ltx2', 'LTX2Pipeline'),
    'ideogram4': ('models.ideogram4', 'Ideogram4Pipeline'),
    'krea2': ('models.krea2', 'Krea2Pipeline'),
    'minimax_h3': ('models.minimax_h3', 'MinimaxH3Pipeline'),
    'minimax_h3_image': ('models.minimax_h3', 'MinimaxH3Pipeline'),
    'qwen_image21': ('models.qwen_image21', 'QwenImage21Pipeline'),
    'moss_image': ('models.moss_image', 'MossImagePipeline'),
}


def spec_from_training_config(config: dict):
    """Construct the model (no diffusion-model weights) and get its DatasetSpec."""
    model_type = config.get('model', {}).get('type')
    if model_type not in MODEL_CLASSES:
        raise NotImplementedError(f'Model type {model_type!r} is not implemented')
    module, cls_name = MODEL_CLASSES[model_type]
    cls = getattr(importlib.import_module(module), cls_name)
    if not hasattr(cls, 'get_dataset_spec'):
        raise NotImplementedError(
            f'Model type {model_type!r} ({cls_name}) does not implement get_dataset_spec() yet, so it cannot be used '
            'with cache_dataset.py. (Dataset v2 trainer integration is a separate phase.)')
    return cls(config).get_dataset_spec()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='training config (toml)')
    p.add_argument('--regenerate_cache', action='store_true',
                   help="delete this model's stores, plans and the listing for every directory, then rebuild")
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
