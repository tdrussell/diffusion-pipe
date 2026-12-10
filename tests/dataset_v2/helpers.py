import os

import numpy as np
import torch

import make_testdata
from dataset_v2.caching import CacheOptions, run_caching
from dataset_v2.config import BatchConfig, parse_dataset_config


def ds_config(base, top=None, dirs=()):
    return parse_dataset_config({**(top or {}), 'directory': list(dirs)}, base_dir=str(base))


def cache(datasets, spec, nprocs=1, workers=0, **kw):
    if not isinstance(datasets, (list, tuple)):
        datasets = [datasets]
    opts = CacheOptions(caching_num_workers=workers, progress=False, caching_batch_size=3, **kw)
    run_caching(list(datasets), spec, opts, num_procs=nprocs, device_type='cpu')


def make_synthetic(root, name, n, sizes=((64, 64), (96, 64), (64, 96)), captions_per=1, seed=0, weights=None):
    """n small images cycling through sizes, with captions; optional metadata weights (jsonl)."""
    import json
    rng = np.random.default_rng(seed)
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    rows = []
    for i in range(n):
        w, h = sizes[i % len(sizes)]
        color = tuple(int(x) for x in rng.integers(0, 255, 3))
        make_testdata.save_image(f'{d}/img{i:04d}.png', w, h, color=color)
        caps = [f'{name} image {i} caption {j}' for j in range(captions_per)]
        if weights is None and captions_per == 1:
            with open(f'{d}/img{i:04d}.txt', 'w') as f:
                f.write(caps[0])
        rows.append({'file': f'img{i:04d}.png', 'caption': caps, 'weight': None if weights is None else float(weights[i]),
                     'idx': i, 'dir': name})
    if weights is not None or captions_per > 1:
        with open(f'{d}/meta.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
    return d
