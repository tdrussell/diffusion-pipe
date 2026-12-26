"""End to end: train.py trains tiny random Cosmos-Predict2 / Anima models, evaluates, saves, and resumes.

Each test launches `train.py` (plain python for 1 GPU, torchrun for multi-GPU) twice: a fresh run to step 3, then
--resume_from_checkpoint to step 5. Nothing here checks numerical correctness; it checks that the whole training flow
runs and that its outputs (TensorBoard scalars, saved models, checkpoints, resume position) are what the config asks for.

The dataset has 4 training images in 2 aspect-ratio buckets of 2, and a global batch of 2, so an epoch is 2 steps:
run 1 crosses an epoch boundary and stops mid-epoch, and run 2 resumes mid-epoch and crosses another. The dataset is
cached with cache_dataset.py first.
"""

import pytest
import toml
import torch
from safetensors import safe_open

from tests.models.cosmos_predict2_tiny import random_init_config
from tests.train.harness import (
    check_finite_series, launch_train, make_image_dir, only_run_dir, read_scalars, run_cache, run_train, write_toml,
)

pytestmark = [pytest.mark.gpu, pytest.mark.e2e]

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

TRAIN_SIZES = [(80, 80), (72, 72), (128, 64), (120, 60)]  # 2 square, 2 at AR 2
TRAIN_CAPTIONS = ['a red square', 'a blue square with a long caption about nothing in particular', 'a wide image', '']
EVAL_SIZES = [(64, 64), (96, 96)]
EVAL_CAPTIONS = ['an eval image', 'another eval image']

FIRST_RUN_STEPS = 3
RESUMED_RUN_STEPS = 5
SAVE_EVERY = EVAL_EVERY = 2


def make_dataset_config(tmp_path, name, sizes, captions, masks_for=()):
    image_dir, mask_dir = make_image_dir(tmp_path / name, sizes, captions, masks_for=masks_for)
    directory = {'path': str(image_dir), 'num_repeats': 1}
    if mask_dir:
        directory['mask_path'] = str(mask_dir)
    config = {
        'resolutions': [64],
        'min_ar': 0.5,
        'max_ar': 2.0,
        'num_ar_buckets': 3,
        'directory': [directory],
        # The training data has an empty caption, and each bucket needs both of its images.
        'skip_empty_caption': False,
    }
    return write_toml(tmp_path / f'{name}.toml', config)


def make_config(tmp_path, variant, adapter, pipeline_stages=1, gradient_accumulation_steps=2):
    model = {
        'type': variant,
        'dtype': 'bfloat16',
        # Selects the variant; never opened with random_init. No vae_path / transformer_path needed either.
        ('llm_path' if variant == 'anima' else 't5_path'): 'random_init',
        'random_init': random_init_config(variant),
    }
    train_dataset = make_dataset_config(tmp_path, 'train', TRAIN_SIZES, TRAIN_CAPTIONS, masks_for=[0, 2])
    eval_dataset = make_dataset_config(tmp_path, 'eval', EVAL_SIZES, EVAL_CAPTIONS)
    config = {
        'output_dir': str(tmp_path / 'output'),
        'dataset': str(train_dataset),
        'eval_datasets': [{'name': 'eval', 'config': str(eval_dataset)}],
        'epochs': 100,
        'max_steps': FIRST_RUN_STEPS,
        'micro_batch_size_per_gpu': 1,
        'pipeline_stages': pipeline_stages,
        'gradient_accumulation_steps': gradient_accumulation_steps,
        'gradient_clipping': 1.0,
        'eval_every_n_steps': EVAL_EVERY,
        'eval_before_first_step': True,
        'save_every_n_steps': SAVE_EVERY,
        'activation_checkpointing': True,
        'partition_method': 'parameters',
        'save_dtype': 'bfloat16',
        'model': model,
        'optimizer': {'type': 'adamw', 'lr': 1e-4, 'weight_decay': 0.01},
        'iteration_order_dir': str(tmp_path / 'iteration_orders'),  # default is under ~/.cache
    }
    if adapter == 'lora':
        config['adapter'] = {'type': 'lora', 'rank': 4, 'dtype': 'bfloat16'}
    return config


def check_saved_model(save_dir, adapter):
    if adapter == 'lora':
        path, prefix = save_dir / 'adapter_model.safetensors', 'diffusion_model.'
        assert (save_dir / 'adapter_config.json').exists()
    else:
        path, prefix = save_dir / 'model.safetensors', 'net.'
    assert path.exists(), f'missing {path}'
    with safe_open(path, 'pt') as f:
        keys = list(f.keys())
        assert keys, f'{path} is empty'
        assert all(k.startswith(prefix) for k in keys), [k for k in keys if not k.startswith(prefix)][:5]
        if adapter == 'lora':
            assert all('lora_' in k for k in keys), [k for k in keys if 'lora_' not in k][:5]
        else:
            assert not any('lora_' in k for k in keys)
        dtypes = {f.get_tensor(k).dtype for k in keys}
    assert dtypes == {torch.bfloat16}, f'save_dtype is bfloat16 but saved {dtypes}'


def train_and_resume(
    tmp_path, variant, adapter, num_gpus=1, pipeline_stages=1, gradient_accumulation_steps=2, extra_config=None,
):
    config = make_config(tmp_path, variant, adapter, pipeline_stages, gradient_accumulation_steps)
    if extra_config:
        config.update(extra_config)
    config_path = write_toml(tmp_path / 'config.toml', config)
    run_cache(config_path, tmp_path / 'cache.log', num_gpus=num_gpus)
    run_train(config_path, tmp_path / 'train_1.log', num_gpus=num_gpus)

    config['max_steps'] = RESUMED_RUN_STEPS
    write_toml(config_path, config)
    log = run_train(config_path, tmp_path / 'train_2.log', num_gpus=num_gpus, resume=True)

    # 2 steps per epoch: run 1 ends during epoch 2.
    assert f'Resuming at epoch: 2, step: {FIRST_RUN_STEPS + 1}' in log

    run_dir = only_run_dir(config['output_dir'])
    scalars = read_scalars(run_dir)
    check_finite_series(scalars, 'train/loss', range(1, RESUMED_RUN_STEPS + 1))
    check_finite_series(scalars, 'train/grad_norm', range(1, RESUMED_RUN_STEPS + 1))
    # Epochs 1 and 2 finish at steps 2 and 4, one in each run.
    check_finite_series(scalars, 'train/epoch_loss', [1, 2])
    # Eval before the first step (not again on resume), then every EVAL_EVERY steps.
    check_finite_series(scalars, 'eval/loss', [0, 2, 4])

    # Saves every SAVE_EVERY steps, plus a final save at the end of each run.
    saved = sorted(p.name for p in run_dir.glob('step*'))
    assert saved == ['step2', 'step3', 'step4', 'step5'], saved
    for name in saved:
        check_saved_model(run_dir / name, adapter)
    # A training-state checkpoint at the end of each run (none during: no checkpoint_every_* setting).
    checkpoints = sorted(p.name for p in run_dir.glob('global_step*'))
    assert len(checkpoints) == 2, checkpoints


@pytest.mark.parametrize('adapter', ['lora', 'full'])
@pytest.mark.parametrize('variant', ['cosmos_predict2', 'anima'])
def test_train_and_resume(tmp_path, variant, adapter):
    train_and_resume(tmp_path, variant, adapter)


@pytest.mark.parametrize('adapter, options', [
    ('lora', {'second_moment_type': 'factored'}),
    ('full', {'muon': True, 'cpu_offload': True}),
    ('full', {'sinkhorn': True, 'automagic': True}),
    ('full', {'dion3': True, 'polar_express': True, 'cpu_offload': True}),
    ('full', {'dion2': True, 'lr': 1e-3, 'matrix_lr_scaling': 'spectral', 'adam_lr_multiplier': 0.1}),
], ids=['factored', 'muon_offload', 'sinkhorn_automagic', 'dion3_offload', 'dion2_spectral'])
def test_train_and_resume_generic_optim(tmp_path, adapter, options):
    optimizer = {'type': 'GenericOptim', 'lr': 1e-4, 'weight_decay': 0.01} | options
    train_and_resume(tmp_path, 'anima', adapter, extra_config={'optimizer': optimizer, 'gradient_clipping': 0})


def test_fails_without_cache(tmp_path):
    # train.py doesn't cache: it must stop with the caching command, before loading the diffusion model.
    config_path = write_toml(tmp_path / 'config.toml', make_config(tmp_path, 'anima', 'lora'))
    returncode, log = launch_train(config_path, tmp_path / 'train.log')
    assert returncode != 0, 'train.py succeeded without a cached dataset'
    assert 'DatasetNotCachedError' in log and 'cache_dataset.py --config' in log, log[-3000:]
    assert 'trainable params' not in log, 'the error should come before the diffusion model is loaded'


def test_caching_flags_point_to_cache_dataset(tmp_path):
    # train.py's former caching flags are kept only to say where caching went.
    config_path = write_toml(tmp_path / 'config.toml', make_config(tmp_path, 'anima', 'lora'))
    returncode, log = launch_train(config_path, tmp_path / 'train.log', extra_args=['--regenerate_cache'])
    assert returncode != 0, 'train.py accepted --regenerate_cache'
    assert '--regenerate_cache: train.py no longer caches the dataset' in log and 'cache_dataset.py --config' in log, log[-3000:]


def test_removed_gradient_release_errors(tmp_path):
    config = make_config(tmp_path, 'anima', 'lora')
    config['optimizer']['gradient_release'] = True
    config_path = write_toml(tmp_path / 'config.toml', config)
    returncode, log = launch_train(config_path, tmp_path / 'train.log')
    assert returncode != 0, 'train.py accepted removed gradient_release option'
    assert 'gradient_release has been removed' in log, log[-3000:]


@pytest.mark.parametrize('adapter, message', [('lora', 'only for full fine-tuning'), ('full', 'has no fused matrices')])
def test_split_fused_matrices_errors_when_unsupported(tmp_path, adapter, message):
    config = make_config(tmp_path, 'anima', adapter)
    config['optimizer'] = {'type': 'GenericOptim', 'lr': 1e-4, 'muon': True, 'split_fused_matrices': True}
    config_path = write_toml(tmp_path / 'config.toml', config)
    run_cache(config_path, tmp_path / 'cache.log')
    returncode, log = launch_train(config_path, tmp_path / 'train.log')
    assert returncode != 0, 'train.py accepted split_fused_matrices'
    assert message in log, log[-3000:]


def test_single_gpu_torchrun(tmp_path):
    # Verify torchrun --nproc_per_node=1 works in addition to plain python train.py.
    config = make_config(tmp_path, 'anima', 'lora')
    config['max_steps'] = 2
    config_path = write_toml(tmp_path / 'config.toml', config)
    run_cache(config_path, tmp_path / 'cache.log', num_gpus=1)
    run_train(config_path, tmp_path / 'train.log', num_gpus=1, use_torchrun=True)
    run_dir = only_run_dir(config['output_dir'])
    check_finite_series(read_scalars(run_dir), 'train/loss', [1, 2])


two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs 2 GPUs')
three_gpus = pytest.mark.skipif(torch.cuda.device_count() < 3, reason='needs 3 GPUs')
four_gpus = pytest.mark.skipif(torch.cuda.device_count() < 4, reason='needs 4 GPUs')


@pytest.mark.slow
@two_gpus
def test_train_and_resume_data_parallel(tmp_path):
    # Global batch = 1 micro-batch x 2 ranks, so the 2-image buckets still give 2 steps per epoch.
    train_and_resume(tmp_path, 'anima', 'lora', num_gpus=2, pipeline_stages=1, gradient_accumulation_steps=1)


@pytest.mark.slow
@two_gpus
def test_train_and_resume_pipeline_parallel(tmp_path):
    train_and_resume(tmp_path, 'anima', 'lora', num_gpus=2, pipeline_stages=2, gradient_accumulation_steps=2)


@pytest.mark.slow
@three_gpus
def test_train_and_resume_three_stage_pp_selective_compile(tmp_path):
    # Exercises middle stage, gas < num_stages, selective checkpointing, and per-layer torch.compile over NCCL.
    train_and_resume(
        tmp_path, 'anima', 'lora', num_gpus=3, pipeline_stages=3, gradient_accumulation_steps=2,
        extra_config={'activation_checkpointing': 'selective', 'compile': True},
    )


@pytest.mark.slow
@four_gpus
def test_train_and_resume_hybrid_dp_pp_full_compile(tmp_path):
    # 4 GPUs = DP=2 x PP=2 with full fine-tune (cross-stage save_full_model) and torch.compile.
    train_and_resume(
        tmp_path, 'anima', 'full', num_gpus=4, pipeline_stages=2, gradient_accumulation_steps=1,
        extra_config={'compile': True},
    )


def make_free_ar_config(tmp_path, **extra):
    """Aspect-ratio bucketing off and 2 images per micro-batch: 8 images in 8 shapes, so micro-batches mix sizes."""
    sizes = [(64, 64), (96, 64), (64, 96), (128, 64), (64, 128), (160, 64), (64, 160), (400, 64), (112, 64)]
    image_dir, mask_dir = make_image_dir(tmp_path / 'free', sizes, [f'image {i}' for i in range(len(sizes))], masks_for=[0, 2])
    config = make_config(tmp_path, 'anima', 'lora')
    write_toml(config['dataset'], {
        'resolutions': [64], 'directory': [{'path': str(image_dir), 'mask_path': str(mask_dir)}],
    })
    config |= {'micro_batch_size_per_gpu': 2, 'gradient_accumulation_steps': 2, **extra}
    return write_toml(tmp_path / 'config.toml', config), config


def check_free_ar(tmp_path, num_gpus=1, **extra):
    config_path, config = make_free_ar_config(tmp_path, **extra)
    log = run_cache(config_path, tmp_path / 'cache.log', num_gpus=num_gpus)
    assert "'extreme_ar': 1" in log   # the 400x64 image
    run_train(config_path, tmp_path / 'train.log', num_gpus=num_gpus)
    scalars = read_scalars(only_run_dir(config['output_dir']))
    check_finite_series(scalars, 'train/loss', range(1, FIRST_RUN_STEPS + 1))
    check_finite_series(scalars, 'eval/loss', [0, 2])


def test_free_ar(tmp_path):
    check_free_ar(tmp_path)


@pytest.mark.slow
@two_gpus
def test_free_ar_pipeline_parallel_selective_compile(tmp_path):
    check_free_ar(tmp_path, num_gpus=2, pipeline_stages=2, activation_checkpointing='selective', compile=True)


CAPTION_FN = '''
import os

def build(caption, extra, rng, log, suffix):
    out = f'{caption}, {suffix} {int(rng.integers(1000))}'
    with open(log, 'a') as f:
        f.write(f'{os.getpid()}\\t{out}\\n')
    return out
'''


def test_caption_fn_with_uncached_text_embeddings(tmp_path):
    # caption_fn builds each caption in the dataloader workers; the model encodes it at train time.
    config = make_config(tmp_path, 'anima', 'lora')
    config['model']['cache_text_embeddings'] = False
    log_path = tmp_path / 'captions.log'
    (tmp_path / 'fns.py').write_text(CAPTION_FN)
    dataset = toml.load(config['dataset'])
    dataset['caption_fn'] = str(tmp_path / 'fns.py') + ':build'
    dataset['caption_fn_args'] = {'log': str(log_path), 'suffix': 'built'}
    write_toml(config['dataset'], dataset)
    # Relative to the training config's folder (train.py runs from the repo root).
    config['dataset'] = 'train.toml'
    config_path = write_toml(tmp_path / 'config.toml', config)
    run_cache(config_path, tmp_path / 'cache.log')
    run_train(config_path, tmp_path / 'train.log')
    lines = log_path.read_text().splitlines()
    # 3 steps x 2 examples, plus what the workers prefetched.
    assert len(lines) >= 6, lines
    assert all('\tbuilt ' in line or ', built ' in line for line in lines), lines
    captions = {line.split('\t', 1)[1].rsplit(', built ', 1)[0] for line in lines}
    assert captions <= set(TRAIN_CAPTIONS), captions
    check_finite_series(read_scalars(only_run_dir(config['output_dir'])), 'train/loss', range(1, FIRST_RUN_STEPS + 1))


def test_inline_eval_splits_e2e(tmp_path):
    # Single dataset config with two directories:
    # - dir_a: multi-res [64, 96], eval_resolutions = [96], eval_name = 'eval_a', eval_size = 2, eval_train_size = 2
    # - dir_b: opts out of eval completely
    # Plus sampling = 'random' and caption_dropout > 0 (eval splits share the training plan and force fixed + dropout=0).
    dir_a, _ = make_image_dir(tmp_path / 'dir_a', [(80, 80)] * 6, [f'img a {i}' for i in range(6)])
    dir_b, _ = make_image_dir(tmp_path / 'dir_b', [(80, 80)] * 4, [f'img b {i}' for i in range(4)])
    ds_path = write_toml(tmp_path / 'dataset.toml', {
        'resolutions': [64, 96],
        'min_ar': 0.5,
        'max_ar': 2.0,
        'num_ar_buckets': 3,
        'sampling': 'random',
        'caption_dropout': 0.2,
        'eval_resolutions': [96],
        'directory': [
            {'path': str(dir_a), 'eval_name': 'eval_a', 'eval_size': 2, 'eval_train_size': 2},
            {'path': str(dir_b)},
        ],
    })
    config = {
        'output_dir': str(tmp_path / 'output'),
        'dataset': str(ds_path),
        'epochs': 100,
        'max_steps': FIRST_RUN_STEPS,
        'micro_batch_size_per_gpu': 1,
        'eval_micro_batch_size_per_gpu': 1,
        'pipeline_stages': 1,
        'gradient_accumulation_steps': 2,
        'eval_gradient_accumulation_steps': 1,
        'gradient_clipping': 1.0,
        'eval_every_n_steps': EVAL_EVERY,
        'eval_before_first_step': True,
        'save_every_n_steps': SAVE_EVERY,
        'activation_checkpointing': True,
        'partition_method': 'parameters',
        'save_dtype': 'bfloat16',
        'model': {
            'type': 'anima',
            'dtype': 'bfloat16',
            'llm_path': 'random_init',
            'random_init': random_init_config('anima'),
        },
        'adapter': {'type': 'lora', 'rank': 4, 'dtype': 'bfloat16'},
        'optimizer': {'type': 'adamw', 'lr': 1e-4, 'weight_decay': 0.01},
        'iteration_order_dir': str(tmp_path / 'iteration_orders'),
    }
    config_path = write_toml(tmp_path / 'config.toml', config)
    run_cache(config_path, tmp_path / 'cache.log', num_gpus=1)
    log = run_train(config_path, tmp_path / 'train.log', num_gpus=1)
    assert "inline eval split 'eval_a' (eval): 2 examples" in log
    assert "inline eval split 'eval_a_train' (eval_train): 2 examples" in log
    scalars = read_scalars(only_run_dir(config['output_dir']))
    check_finite_series(scalars, 'train/loss', range(1, FIRST_RUN_STEPS + 1))
    check_finite_series(scalars, 'eval_a/loss', [0, 2])
    check_finite_series(scalars, 'eval_a_train/loss', [0, 2])


def test_group_batch_sizes_and_example_counts(tmp_path):
    # Two groups with global batches of 2 and 4 examples: an epoch is 2 batches of each, 12 examples in 4 steps.
    dir_a, _ = make_image_dir(tmp_path / 'dir_a', [(64, 64)] * 4, [f'img a {i}' for i in range(4)])
    dir_b, _ = make_image_dir(tmp_path / 'dir_b', [(64, 64)] * 8, [f'img b {i}' for i in range(8)])
    config = make_config(tmp_path, 'anima', 'lora')
    write_toml(config['dataset'], {
        'resolutions': [64], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3,
        'directory': [{'path': str(dir_a)}, {'path': str(dir_b), 'group': 'b'}],
    })
    for key in ('save_every_n_steps', 'eval_every_n_steps'):
        del config[key]
    config |= {'group_micro_batch_size_per_gpu': {'b': 2}, 'x_axis_examples': True, 'max_steps': 4,
               'save_every_n_examples': 6, 'eval_every_n_examples': 6}
    config['optimizer'] |= {'betas': [0.9, 0.99], 'beta2_half_life': 300}
    config_path = write_toml(tmp_path / 'config.toml', config)
    run_cache(config_path, tmp_path / 'cache.log')
    log = run_train(config_path, tmp_path / 'train_1.log')
    # Settings in examples use the average of 3 examples per step.
    assert 'Global batch size = 3\n' in log
    assert 'Computed save_every_n_steps = 2' in log and 'Computed eval_every_n_steps = 2' in log
    assert f'Computed beta2 = {0.5 ** (3 / 300)}' in log
    config['max_steps'] = 8
    write_toml(config_path, config)
    run_train(config_path, tmp_path / 'train_2.log', resume=True)

    run_dir = only_run_dir(config['output_dir'])
    assert sorted(p.name for p in run_dir.glob('step*')) == ['step2', 'step4', 'step6', 'step8']
    # The x axis counts the examples actually seen, also across the resume.
    seen = [x for x, _ in sorted(read_scalars(run_dir)['train/loss'])]
    assert len(seen) == 8 and seen[3] == 12 and seen[7] == 24, seen
    per_step = [b - a for a, b in zip([0] + seen, seen)]
    assert sorted(per_step[:4]) == sorted(per_step[4:]) == [2, 2, 4, 4], per_step
