"""Model-agnostic helpers for end-to-end tests that run train.py as a user would (python / torchrun).

The tests run in a subprocess exactly as a user would cache the dataset and launch training, so they cover
config handling, dataset caching, the dataloader, the training engine, eval, saving, and checkpoint resume. Models
are built from the test-only `[model.random_init]` config key, so no weight files are needed.
"""

import glob
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import toml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_TAIL_LINES = 80


def free_port():
    with socket.socket() as s:
        s.bind(('localhost', 0))
        return s.getsockname()[1]


def make_image_dir(path, sizes, captions, masks_for=(), seed=0):
    """Write PNG images of the given (w, h) sizes with .txt captions. If masks_for lists image indices, also write
    a half-black mask for each of them into path/../<name>_masks. Returns (image_dir, mask_dir or None)."""
    path = Path(path)
    path.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i, ((w, h), caption) in enumerate(zip(sizes, captions, strict=True)):
        pixels = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path / f'{i}.png')
        (path / f'{i}.txt').write_text(caption)
    mask_dir = None
    if masks_for:
        mask_dir = path.parent / f'{path.name}_masks'
        mask_dir.mkdir()
        for i in masks_for:
            w, h = sizes[i]
            mask = np.full((h, w), 255, dtype=np.uint8)
            mask[:, : w // 2] = 0
            Image.fromarray(mask, mode='L').save(mask_dir / f'{i}.png')
    return path, mask_dir


def write_toml(path, data):
    with open(path, 'w') as f:
        toml.dump(data, f)
    return path


def _run_logged(cmd, log_path, timeout):
    """Run cmd from the repo root with output to log_path. Returns (exit code or 'timeout', log text)."""
    env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
    with open(log_path, 'w') as log_file:
        try:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT, timeout=timeout)
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            returncode = 'timeout'
    return returncode, Path(log_path).read_text(errors='replace')


def _fail(what, returncode, log, log_path):
    tail = '\n'.join(log.splitlines()[-LOG_TAIL_LINES:])
    raise AssertionError(f'{what} failed (exit {returncode}). Full log: {log_path}\n...\n{tail}')


def launch_train(config_path, log_path, num_gpus=1, resume=False, timeout=900, extra_args=(), use_torchrun=None):
    """Launch `train.py` from the repo root and wait. Uses plain `python` for 1 GPU (unless use_torchrun=True) and
    `torchrun` for multi-GPU. Returns (exit code or 'timeout', log text)."""
    if use_torchrun is None:
        use_torchrun = num_gpus > 1
    if use_torchrun:
        torchrun_bin = Path(sys.executable).parent / 'torchrun'
        port = str(free_port())
        cmd = [
            str(torchrun_bin), f'--nproc_per_node={num_gpus}', f'--master_port={port}',
            'train.py', '--config', str(config_path),
        ]
    else:
        cmd = [sys.executable, 'train.py', '--config', str(config_path)]
    if resume:
        cmd.append('--resume_from_checkpoint')
    cmd.extend(extra_args)
    return _run_logged(cmd, log_path, timeout)


def run_train(config_path, log_path, num_gpus=1, resume=False, timeout=900, use_torchrun=None):
    """launch_train, and fail the test with the log tail unless training completes. Returns the full log text."""
    returncode, log = launch_train(config_path, log_path, num_gpus=num_gpus, resume=resume, timeout=timeout, use_torchrun=use_torchrun)
    if returncode != 0 or 'TRAINING COMPLETE!' not in log:
        _fail('train.py', returncode, log, log_path)
    return log


def run_cache(config_path, log_path, num_gpus=1, timeout=600):
    """Run `python cache_dataset.py` from the repo root on num_gpus GPUs, and fail the test with
    the log tail if it fails. Returns the full log text."""
    cmd = [sys.executable, 'cache_dataset.py', '--config', str(config_path), '--num_gpus', str(num_gpus)]
    returncode, log = _run_logged(cmd, log_path, timeout)
    if returncode != 0:
        _fail('cache_dataset.py', returncode, log, log_path)
    return log


def only_run_dir(output_dir):
    run_dirs = [p for p in Path(output_dir).iterdir() if p.is_dir()]
    assert len(run_dirs) == 1, f'expected one run directory in {output_dir}, found {run_dirs}'
    return run_dirs[0]


def read_scalars(run_dir):
    """All TensorBoard scalars in run_dir, from every event file (a resumed run adds one): {tag: [(step, value)]}."""
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

    scalars = {}
    for event_file in sorted(glob.glob(str(Path(run_dir) / 'events.out.tfevents.*'))):
        for event in EventFileLoader(event_file).Load():
            for value in event.summary.value:
                if value.HasField('tensor'):
                    v = float(value.tensor.float_val[0]) if value.tensor.float_val else float(np.frombuffer(value.tensor.tensor_content, dtype=np.float32)[0])
                else:
                    v = value.simple_value
                scalars.setdefault(value.tag, []).append((event.step, v))
    return scalars


def check_finite_series(scalars, tag, expected_steps):
    assert tag in scalars, f'no {tag!r} scalars logged; tags: {sorted(scalars)}'
    steps = [step for step, _ in scalars[tag]]
    assert steps == list(expected_steps), f'{tag}: logged at steps {steps}, expected {list(expected_steps)}'
    bad = [(step, v) for step, v in scalars[tag] if not math.isfinite(v)]
    assert not bad, f'{tag}: non-finite values {bad}'
