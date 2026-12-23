import argparse
from collections import defaultdict
from datetime import datetime, timezone
import glob
import os
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import wandb

from utils import common
from dataset_v2.config import (
    BatchConfig, ConfigError, load_dataset_config, parse_training_config, warn_unknown_groups, with_eval_overrides,
)
from dataset_v2.plan import load_plan
from dataset_v2.spec import without_callables
from dataset_v2.training_dataset import TrainingDataset
from models.registry import get_model_class
from utils.common import barrier, broadcast_object, empty_cuda_cache, get_rank, is_main_process
from utils.config import load_config
from utils.dataloader import TrainerDataLoader
from utils.distributed import ProcessGrid, get_local_rank, init_distributed
from utils.isolate_rng import isolate_rng
from utils.patches import apply_patches
from utils.pipeline import (
    StageModule,
    TrainEngine,
    get_activation_checkpoint_func,
    scale_gradient,
)
import utils.saver

wandb_enable = False

TIMESTEP_QUANTILES_FOR_EVAL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

parser = argparse.ArgumentParser()
parser.add_argument('--config', help='Path to TOML configuration file.')
parser.add_argument('--resume_from_checkpoint', nargs='?', const=True, default=None,
                    help='resume training from checkpoint. If no value is provided, resume from the most recent checkpoint. If a folder name is provided, resume from that specific folder.')
parser.add_argument('--reset_dataloader', action='store_true', help='Start dataloader from scratch when resuming from checkpoint, i.e. only load the optimizer states.')
parser.add_argument('--reset_optimizer', action='store_true')
parser.add_argument('--reset_optimizer_params', action='store_true')
# Caching moved to cache_dataset.py. These flags are kept only to say so (check_removed_caching_options).
parser.add_argument('--regenerate_cache', action='store_true', help=argparse.SUPPRESS)
parser.add_argument('--cache_only', action='store_true', help=argparse.SUPPRESS)
parser.add_argument('--trust_cache', action='store_true', help=argparse.SUPPRESS)
parser.add_argument('--test_sample', action='store_true', help='Generate and write an image to example.png and then quit.')
args = parser.parse_args()


class DummyOptimizer(torch.optim.Optimizer):
    def __init__(self):
        self.state = defaultdict(dict)
        self.param_groups = []

    def step(self, closure=None):
        pass

    def zero_grad(self, set_to_none: bool = True):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


def get_most_recent_run_dir(output_dir):
    return list(sorted(glob.glob(os.path.join(output_dir, '*'))))[-1]


def print_model_info(model):
    if not is_main_process():
        return
    print(model)
    for name, module in model.named_modules():
        print(f'{type(module)}: {name}')
        for pname, p in module.named_parameters(recurse=False):
            print(pname)
            print(p.dtype)
            print(p.device)
            print(p.requires_grad)
            print()


# Preload all micro-batches before the pipeline step runs, since pulling from the dataloader broadcasts
# targets from stage 0 to the last stage and must not interleave with 1F1B P2P exchanges.
def preload_micro_batches(dataloader, engine, num_micro_batches=None):
    num_micro_batches = num_micro_batches or engine.gradient_accumulation_steps
    if not (engine.is_first_stage() or engine.is_last_stage()):
        return None
    dataloader_iter = iter(dataloader)
    return [next(dataloader_iter) for _ in range(num_micro_batches)]


def evaluate_single(engine, eval_dataloader, eval_gradient_accumulation_steps, quantile, pbar=None):
    eval_dataloader.set_eval_quantile(quantile)
    total_loss = 0.0
    count = 0
    while True:
        micro_batches = preload_micro_batches(eval_dataloader, engine, num_micro_batches=eval_gradient_accumulation_steps)
        loss = engine.eval_batch(micro_batches, num_micro_batches=eval_gradient_accumulation_steps)
        eval_dataloader.sync_epoch()
        if pbar:
            pbar.update(1)
        total_loss += loss
        count += 1
        if eval_dataloader.epoch == 2:
            break

    eval_dataloader.reset()
    return total_loss / count


def _evaluate(engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps):
    pbar_total = 0
    for eval_dataloader in eval_dataloaders.values():
        pbar_total += len(eval_dataloader) * len(TIMESTEP_QUANTILES_FOR_EVAL) // eval_gradient_accumulation_steps
    if is_main_process():
        print('Running eval')
        pbar = tqdm(total=pbar_total)
    else:
        pbar = None

    start = time.time()
    for name, eval_dataloader in eval_dataloaders.items():
        seed = get_rank()
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        losses = []
        for quantile in TIMESTEP_QUANTILES_FOR_EVAL:
            loss = evaluate_single(engine, eval_dataloader, eval_gradient_accumulation_steps, quantile, pbar=pbar)
            losses.append(loss)
            if is_main_process():
                tb_writer.add_scalar(f'{name}/loss_quantile_{quantile:.2f}', loss, step)
                if wandb_enable:
                    wandb.log({f'{name}/loss_quantile_{quantile:.2f}': loss, 'step': step})
        avg_loss = sum(losses) / len(losses)
        if is_main_process():
            tb_writer.add_scalar(f'{name}/loss', avg_loss, step)
            if wandb_enable:
                wandb.log({f'{name}/loss': avg_loss, 'step': step})

    duration = time.time() - start
    if is_main_process():
        tb_writer.add_scalar('eval/eval_time_sec', duration, step)
        if wandb_enable:
            wandb.log({'eval/eval_time_sec': duration, 'step': step})
        pbar.close()


def evaluate(model, engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps, disable_block_swap):
    if len(eval_dataloaders) == 0:
        return
    empty_cuda_cache()
    model.prepare_block_swap_inference(disable_block_swap=disable_block_swap)
    with torch.no_grad(), isolate_rng():
        _evaluate(engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps)
    empty_cuda_cache()
    model.prepare_block_swap_training()


def check_removed_caching_options(args, config):
    """train.py used to cache the dataset itself. Point anyone still using its caching options at cache_dataset.py."""
    caching_flags = [f'--{name}' for name in ('regenerate_cache', 'trust_cache', 'cache_only') if getattr(args, name)]
    if 'regenerate_cache' in config:
        caching_flags.append('regenerate_cache (config key)')
    if caching_flags:
        raise ValueError(
            f'{", ".join(caching_flags)}: train.py no longer caches the dataset. Cache with '
            '`python cache_dataset.py --config <training config>` (it has --regenerate_cache and --rescan), then train.')


def load_dataset_configs(config, config_path):
    """Parse the dataset keys of the training config and every dataset config. Returns (training data config,
    train dataset config, {eval name: eval dataset config}, {inline eval name: (dataset config, role)})."""
    tcfg = parse_training_config(config, base_dir=os.path.dirname(os.path.realpath(config_path)))
    train_cfg = load_dataset_config(tcfg.dataset)
    eval_cfgs = {}
    for name, path in tcfg.eval_datasets:
        ds = load_dataset_config(path)
        if ds.has_eval_splits:
            raise ConfigError(f'eval dataset {name!r} ({path}): eval_datasets configs cannot define inline eval splits')
        if name in eval_cfgs:
            raise ConfigError(f'duplicate eval dataset name {name!r}')
        eval_cfgs[name] = with_eval_overrides(ds)
    inline_eval_specs = train_cfg.inline_eval_specs()
    for name in inline_eval_specs:
        if name in eval_cfgs:
            raise ConfigError(f'inline eval split {name!r} collides with an entry in eval_datasets')
    warn_unknown_groups(tcfg, (train_cfg, *eval_cfgs.values()))
    return tcfg, train_cfg, eval_cfgs, inline_eval_specs


def build_dataloaders(tcfg, train_cfg, eval_cfgs, spec, model, grid, gradient_accumulation_steps, inline_eval_specs=None):
    dp_rank = grid.dp_rank
    dp_world = grid.dp_size
    # Workers never need the model's callables, and must not import the model module (CUDA, ComfyUI).
    spec = without_callables(spec)

    def make(ds_cfg, batch_cfg, is_eval, split=None):
        return TrainingDataset(ds_cfg, spec, batch_cfg, dp_rank=dp_rank, dp_world=dp_world, barrier_fn=barrier,
                               is_eval=is_eval, iteration_order_dir=tcfg.iteration_order_dir, split=split)

    train_batch_cfg = BatchConfig.from_training_config(tcfg, dp_world)
    assert train_batch_cfg.grad_accum == gradient_accumulation_steps
    train_ds = make(train_cfg, train_batch_cfg, False, split='train' if train_cfg.has_eval_splits else None)
    train_dataloader = TrainerDataLoader(train_ds, model, grid, num_workers=tcfg.num_dataloader_workers)
    eval_batch_cfg = BatchConfig.for_eval(tcfg, dp_world)
    # No workers for eval: reset() after each of the timestep quantiles would restart them.
    eval_dataloaders = {
        name: TrainerDataLoader(make(ds_cfg, eval_batch_cfg, True), model, grid, num_workers=0)
        for name, ds_cfg in eval_cfgs.items()
    }
    for name, (ds_cfg, role) in (inline_eval_specs or {}).items():
        ds = make(ds_cfg, eval_batch_cfg, True, split=role)
        if is_main_process():
            print(f'[dataset_v2] inline eval split {name!r} ({role}): {ds.n_examples} examples, '
                  f'{len(ds)} eval batches across {len(ds.dirs)} dir(s)')
        eval_dataloaders[name] = TrainerDataLoader(ds, model, grid, num_workers=0)
    return train_dataloader, eval_dataloaders


def get_prodigy_d(optimizer):
    d = 0
    for group in optimizer.param_groups:
        d += group['d']
    return d / len(optimizer.param_groups)


def _get_automagic_lrs(optimizer):
    lrs = []
    for group in optimizer.param_groups:
        for p in group['params']:
            state = optimizer.state[p]
            lr = optimizer._get_lr(group, state)
            lrs.append(lr)
    lrs = torch.stack(lrs)
    return lrs, lrs.mean()


def _current_lr(optimizer):
    if not optimizer.param_groups:
        return 0.0
    lr = optimizer.param_groups[0].get('lr', 0.0)
    return lr.item() if torch.is_tensor(lr) else float(lr)


if __name__ == '__main__':
    # First, before anything can initialize CUDA (apply_patches() imports ComfyUI, which does): CUDA initializes on the
    # current device, so a rank that touches CUDA before this holds a context (~400 MiB) on GPU 0 for its whole life.
    local_rank = get_local_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)

    torch._functorch.config.donated_buffer = False  # fixes a compile failure originally seen on MiniMax H3
    # With multiple GPUs / large batch sizes, the dataloader can trigger "too many open files" errors unless we do this.
    torch.multiprocessing.set_sharing_strategy('file_system')
    apply_patches()

    config = load_config(args.config)
    common.AUTOCAST_DTYPE = config['model']['dtype']

    if config.get('optimizer', {}).get('gradient_release', False):
        raise ValueError('optimizer.gradient_release has been removed; please remove it from your config.')

    world_size, rank, local_rank = init_distributed()
    num_stages = config.get('pipeline_stages', 1)
    grid = ProcessGrid(num_stages=num_stages, world_size=world_size, rank=rank)

    resume_from_checkpoint = (
        args.resume_from_checkpoint if args.resume_from_checkpoint is not None
        else config.get('resume_from_checkpoint', False)
    )

    model_type = config['model']['type']
    model = get_model_class(model_type)(config)

    # The dataset is cached beforehand by cache_dataset.py.
    check_removed_caching_options(args, config)
    tcfg, train_dataset_cfg, eval_dataset_cfgs, inline_eval_specs = load_dataset_configs(config, args.config)
    dataset_spec = model.get_dataset_spec()
    if not args.test_sample:
        # Fail now, before loading the diffusion model, if caching hasn't been done for the current config.
        for ds_cfg in (train_dataset_cfg, *eval_dataset_cfgs.values()):
            for d in ds_cfg.directories:
                load_plan(d, dataset_spec)

    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    gradient_clipping = config.get('gradient_clipping', 1.0)
    steps_per_print = config.get('steps_per_print', 1)

    if config['model'].get('cache_text_embeddings', True) and not args.test_sample:
        # Only ComfyUI-based models, and only if we are caching text embeddings (which most models require).
        model.free_vae_and_te()

    if args.test_sample:
        model.prepare_sample_test('a golden retriever running through a grassy field', cfg=1)

    model.load_diffusion_model()

    if adapter_config := config.get('adapter', None):
        model.configure_adapter(adapter_config)
        is_adapter = True
        if init_from_existing := adapter_config.get('init_from_existing', None):
            model.load_adapter_weights(init_from_existing)
    else:
        is_adapter = False

    # Determine run_dir on rank 0 and broadcast it
    if is_main_process():
        if resume_from_checkpoint is True:
            run_dir = get_most_recent_run_dir(config['output_dir'])
        elif isinstance(resume_from_checkpoint, str):
            run_dir = os.path.join(config['output_dir'], resume_from_checkpoint)
        else:
            run_dir = os.path.join(config['output_dir'], datetime.now(timezone.utc).strftime('%Y%m%d_%H-%M-%S'))
    else:
        run_dir = None
    run_dir = broadcast_object(run_dir, src=0)

    os.makedirs(run_dir, exist_ok=True)
    if not resume_from_checkpoint and is_main_process():
        shutil.copy(args.config, run_dir)
        # The resolved paths: a relative path in the config is relative to the config's folder, not the cwd.
        shutil.copy(tcfg.dataset, run_dir)
        for _, eval_dataset_path in tcfg.eval_datasets:
            shutil.copy(eval_dataset_path, run_dir)
    barrier()

    # WandB logging
    wandb_enable = config.get('monitoring', {}).get('enable_wandb', False)
    if wandb_enable and is_main_process():
        wandb_api_key     = config['monitoring']['wandb_api_key']
        wandb_tracker     = config['monitoring']['wandb_tracker_name']
        wandb_run_name    = config['monitoring']['wandb_run_name']
        logging_dir       = run_dir
        wandb.login(key=wandb_api_key)
        wandb.init(
            project=wandb_tracker,
            name=wandb_run_name,
            config=config,
            dir=logging_dir
        )

    # Block swapping
    blocks_to_swap = config.get('blocks_to_swap', 0)
    if blocks_to_swap:
        assert num_stages == 1, 'Block swapping only works with pipeline_stages=1'
        assert 'adapter' in config, 'Block swapping only works when training LoRA'
        model.enable_block_swap(blocks_to_swap)

    layers = model.to_layers()
    activation_checkpointing = config['activation_checkpointing']
    if activation_checkpointing == 'selective':
        assert not blocks_to_swap, "activation_checkpointing='selective' is not compatible with blocks_to_swap"
        assert not config['reentrant_activation_checkpointing'], "activation_checkpointing='selective' requires reentrant_activation_checkpointing=false"
        checkpoint_func = None
    elif activation_checkpointing:
        checkpoint_func = get_activation_checkpoint_func(config)
    else:
        checkpoint_func = None

    partition_method = config.get('partition_method', 'parameters')
    partition_split = config.get('partition_split', None)
    stage_module = StageModule(
        layers=layers,
        grid=grid,
        partition_method=partition_method,
        manual_partition_split=partition_split,
        activation_checkpointing=activation_checkpointing,
        checkpointable_layers=model.checkpointable_layers,
        checkpoint_func=checkpoint_func,
    )
    if not blocks_to_swap:
        stage_module.to(device)
    model.pipeline_model = stage_module

    if config['compile']:
        stage_module.compile(dynamic=True)

    parameters_to_train = [p for p in stage_module.parameters() if p.requires_grad]

    if args.test_sample:
        import torchvision
        img = model.sample(w=512, h=512)
        img = img.squeeze(0).movedim(-1, 0)
        print(img.shape, img.min().item(), img.max().item())
        torchvision.utils.save_image(img, 'example.png')
        quit()

    train_dataloader, eval_dataloaders = build_dataloaders(
        tcfg, train_dataset_cfg, eval_dataset_cfgs, dataset_spec, model, grid,
        gradient_accumulation_steps, inline_eval_specs,
    )

    # An average: batch sizes can differ by resolution, between images and videos, and by group.
    global_batch_size = train_dataloader.dataset.mean_global_batch_size
    if is_main_process():
        print(f'Global batch size = {global_batch_size:g}')

    if save_every_n_examples := config.pop('save_every_n_examples', None):
        config['save_every_n_steps'] = max(1, int(save_every_n_examples / global_batch_size))
        if is_main_process():
            print(f"Computed save_every_n_steps = {config['save_every_n_steps']}")
    if eval_every_n_examples := config.pop('eval_every_n_examples', None):
        config['eval_every_n_steps'] = max(1, int(eval_every_n_examples / global_batch_size))
        if is_main_process():
            print(f"Computed eval_every_n_steps = {config['eval_every_n_steps']}")

    def get_optimizer(model_parameters):
        if len(model_parameters) == 0:
            return DummyOptimizer()

        optim_config = config['optimizer']
        optim_type = optim_config['type']
        optim_type_lower = optim_type.lower()

        if beta2_half_life := optim_config.pop('beta2_half_life', None):
            betas = optim_config['betas']
            assert len(betas) == 2
            betas[1] = 0.5 ** (global_batch_size / beta2_half_life)
            if is_main_process():
                print(f'Computed beta2 = {betas[1]}')
            optim_config['betas'] = betas

        opt_args = []
        kwargs = {k: v for k, v in optim_config.items() if k != 'type'}

        if optim_type_lower == 'adamw':
            klass = torch.optim.AdamW
        elif optim_type_lower == 'adamw8bit':
            import bitsandbytes
            klass = bitsandbytes.optim.AdamW8bit
        elif optim_type_lower == 'adamw_optimi':
            import optimi
            klass = optimi.AdamW
        elif optim_type_lower == 'stableadamw':
            import optimi
            klass = optimi.StableAdamW
        elif optim_type_lower == 'sgd':
            klass = torch.optim.SGD
        elif optim_type_lower == 'adamw8bitkahan':
            from optimizers import adamw_8bit
            klass = adamw_8bit.AdamW8bitKahan
        elif optim_type_lower == 'offload':
            from torchao.prototype.low_bit_optim import CPUOffloadOptimizer
            klass = CPUOffloadOptimizer
            opt_args.append(torch.optim.AdamW)
            kwargs['fused'] = True
        elif optim_type_lower == 'automagic':
            from optimizers import automagic
            klass = automagic.Automagic
        elif optim_type_lower == 'genericoptim':
            from optimizers import generic_optim
            klass = generic_optim.GenericOptim
        else:
            import pytorch_optimizer
            klass = getattr(pytorch_optimizer, optim_type)

        if optim_type_lower == 'genericoptim':
            kwargs['compile'] = config['compile']
            kwargs['pp_group'] = grid.pp_group
            new_param_groups = []
            param_groups = model.get_param_groups(model_parameters)
            for pg in param_groups:
                params = pg.pop('params')
                params_2d = []
                params_other = []
                for p in params:
                    if p.ndim == 2:
                        params_2d.append(p)
                    else:
                        params_other.append(p)
                pg_2d = pg.copy()
                pg_2d['params'] = params_2d
                if kwargs.get('second_moment_type', None) == 'sn':
                    pg_2d['subset_size'] = 'heuristics'
                for key in ('rank', 'proj_type', 'update_proj_gap'):
                    if key in kwargs:
                        pg_2d[key] = kwargs.pop(key)
                new_param_groups.append(pg_2d)
                pg_other = pg
                pg_other['params'] = params_other
                new_param_groups.append(pg_other)
            param_groups = new_param_groups
        else:
            param_groups = model.get_param_groups(model_parameters)

        # split weight decay and no weight decay params
        new_param_groups = []
        for pg in param_groups:
            params_no_wd = []
            params_wd = []
            params = pg.pop('params')
            for p in params:
                if p.ndim == 1 or p.original_name.startswith('llm_adapter.embed'):
                    params_no_wd.append(p)
                else:
                    params_wd.append(p)
            pg_no_wd = pg.copy()
            pg['params'] = params_wd
            pg_no_wd['params'] = params_no_wd
            pg_no_wd['weight_decay'] = 0
            if optim_type_lower == 'genericoptim':
                # If we aren't using weight decay, don't use Muon either (handles LLM adapter embed properly)
                pg_no_wd['muon'] = False
                pg_no_wd['adamuon'] = False
                pg_no_wd['normuon'] = False
            if len(params_wd) > 0:
                new_param_groups.append(pg)
            if len(params_no_wd) > 0:
                new_param_groups.append(pg_no_wd)
        param_groups = new_param_groups

        return klass(param_groups, *opt_args, **kwargs)

    optimizer = get_optimizer(parameters_to_train)

    steps_per_epoch = len(train_dataloader) // gradient_accumulation_steps

    scheduler_type = config.get('lr_scheduler', 'constant')
    if scheduler_type == 'constant':
        lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    elif scheduler_type == 'linear':
        lr_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=config['epochs'] * steps_per_epoch)
    elif scheduler_type == 'cosine':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'] * steps_per_epoch, eta_min=1e-6)
    else:
        raise NotImplementedError(f'Unknown lr_scheduler: {scheduler_type}')
    if config['warmup_steps'] > 0:
        warmup_steps = config['warmup_steps']
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/warmup_steps, total_iters=warmup_steps)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, lr_scheduler], milestones=[warmup_steps])

    engine = TrainEngine(
        stage_module=stage_module,
        grid=grid,
        loss_fn=scale_gradient(model.get_loss_fn()),
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_clipping=gradient_clipping,
        device=device,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        activation_checkpointing=activation_checkpointing,
    )
    engine.sync_initial_params()

    step = 1
    # Examples seen, including the current step's. Counted from the batches this rank loads, so it stays behind on middle
    # pipeline stages, which load none. Only use it where the main process does the work (logging) or in checkpoints.
    examples = 0
    if resume_from_checkpoint:
        param_groups = optimizer.param_groups.copy()
        load_path, client_state = engine.load_checkpoint(
            run_dir,
            load_lr_scheduler_states='force_constant_lr' not in config and not args.reset_optimizer and not args.reset_optimizer_params,
            load_optimizer_states=not args.reset_optimizer,
        )
        if args.reset_optimizer_params:
            optimizer.param_groups = param_groups
        barrier()  # just so the print below doesn't get swamped
        assert load_path is not None
        train_dataloader.load_checkpoint_state(client_state['custom_loader'], reset_dataloader=args.reset_dataloader)
        step = client_state['step'] + 1
        if 'examples' in client_state:
            examples = client_state['examples']
        else:
            examples = round(client_state['step'] * global_batch_size)
        del client_state
        if is_main_process():
            print(f'Resuming training from checkpoint. Resuming at epoch: {train_dataloader.epoch}, step: {step}')

    if 'force_constant_lr' in config:
        engine.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
        for pg in optimizer.param_groups:
            pg['lr'] = config['force_constant_lr']

    epoch = train_dataloader.epoch
    tb_writer = SummaryWriter(log_dir=run_dir) if is_main_process() else None
    saver = utils.saver.Saver(args, config, is_adapter, run_dir, model, train_dataloader, engine, stage_module)

    disable_block_swap_for_eval = config.get('disable_block_swap_for_eval', False)
    if config['eval_before_first_step'] and not resume_from_checkpoint:
        evaluate(model, engine, eval_dataloaders, tb_writer, 0, config['eval_gradient_accumulation_steps'], disable_block_swap_for_eval)

    # TODO: this is state we need to save and resume when resuming from checkpoint. It only affects logging.
    epoch_loss = 0.0
    num_steps = 0
    empty_cuda_cache()
    while True:
        step_start = time.time()
        micro_batches = preload_micro_batches(train_dataloader, engine)
        loss = engine.train_batch(micro_batches)
        step_time = time.time() - step_start
        examples += train_dataloader.last_global_batch_size
        epoch_loss += loss
        num_steps += 1
        train_dataloader.sync_epoch()

        if is_main_process() and steps_per_print and step % steps_per_print == 0:
            print(f'step={step}, loss={loss:.4f}, lr={_current_lr(optimizer):.3e}, step_time={step_time:.2f}s', flush=True)

        new_epoch, checkpointed, saved = saver.process_epoch(epoch, step, examples)
        finished_epoch = new_epoch != epoch

        x_axis = examples if config['x_axis_examples'] else step

        if is_main_process() and step % config['logging_steps'] == 0:
            tb_writer.add_scalar('train/loss', loss, x_axis)
            if hasattr(optimizer, '_grad_norm'):
                tb_writer.add_scalar('train/grad_norm', optimizer._grad_norm, x_axis)
            if wandb_enable:
                wandb.log({'train/loss': loss, 'step': x_axis})
                if hasattr(optimizer, '_grad_norm'):
                    wandb.log({'train/grad_norm': optimizer._grad_norm, 'step': x_axis})
            if optimizer.__class__.__name__ == 'Prodigy':
                prodigy_d = get_prodigy_d(optimizer)
                tb_writer.add_scalar('train/prodigy_d', prodigy_d, x_axis)
            if optimizer.__class__.__name__ in ('Automagic', 'GenericOptim'):
                lrs, avg_lr = _get_automagic_lrs(optimizer)
                if avg_lr > 0:
                    tb_writer.add_histogram('train/automagic_lrs', lrs, x_axis)
                    tb_writer.add_scalar('train/automagic_avg_lr', avg_lr, x_axis)

        if (config['eval_every_n_steps'] and step % config['eval_every_n_steps'] == 0) or (finished_epoch and config['eval_every_n_epochs'] and epoch % config['eval_every_n_epochs'] == 0):
            evaluate(model, engine, eval_dataloaders, tb_writer, x_axis, config['eval_gradient_accumulation_steps'], disable_block_swap_for_eval)

        if finished_epoch:
            if is_main_process():
                tb_writer.add_scalar('train/epoch_loss', epoch_loss/num_steps, epoch)
                if wandb_enable:
                    wandb.log({'train/epoch_loss': epoch_loss/num_steps, 'epoch': epoch})
            epoch_loss = 0.0
            num_steps = 0
            if new_epoch is None:
                final_model_name = f'epoch{epoch}'
                break
            epoch = new_epoch

        checkpointed, saved = saver.process_step(step, examples)
        if 'max_steps' in config and step >= config['max_steps']:
            final_model_name = f'step{step}'
            break
        step += 1

    # Save final training state checkpoint and model, unless we just saved them.
    if not checkpointed:
        saver.save_checkpoint(step, examples)
    if not saved:
        saver.save_model(final_model_name)

    if is_main_process():
        print('TRAINING COMPLETE!')
