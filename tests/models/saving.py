"""Model-agnostic helpers: save an adapter or a full model through utils.saver.Saver, as train.py does, and check the
saved files.

Saver collects the trainable (adapter) or all parameters from the pipeline model's layers by their `original_name`,
converts them to save_dtype, and calls the model's save_adapter / save_model. Here the pipeline model is a
ModuleList of model.to_layers(): the same parameters StageModule holds with one stage.
"""

from pathlib import Path
from types import SimpleNamespace

import safetensors.torch
import torch
from torch import nn

from utils.distributed import ProcessGrid
from utils.saver import Saver

# Data-parallel rank 0, pipeline stage 0: the rank that writes the files.
_ENGINE = SimpleNamespace(grid=ProcessGrid(num_stages=1, world_size=1, rank=0))


def _layer_modules(model):
    # to_layers() can include plain functions (StageModule takes them); they have no parameters.
    return nn.ModuleList([layer for layer in model.to_layers() if isinstance(layer, nn.Module)])


def _save(model, tmp_path, is_adapter, save_dtype):
    config_path = tmp_path / 'train.toml'   # Saver copies the training config next to the saved model
    config_path.write_text('# training config\n')
    pipeline_model = _layer_modules(model)
    saver = Saver(SimpleNamespace(config=str(config_path)), {'save_dtype': save_dtype}, is_adapter, tmp_path / 'saved',
                  model, train_dataloader=None, engine=_ENGINE, stage_module=pipeline_model)
    saver.save_model('test')
    save_dir = tmp_path / 'saved' / 'test'
    assert not (save_dir / 'tmp').exists()
    assert (save_dir / 'train.toml').exists()
    return save_dir, pipeline_model


def _single_safetensors(save_dir):
    files = list(Path(save_dir).glob('*.safetensors'))
    assert len(files) == 1, f'expected one .safetensors file in {save_dir}, got {[f.name for f in files]}'
    return files[0], safetensors.torch.load_file(files[0])


def check_adapter_saving(model, tmp_path, key_prefix, save_dtype=torch.float16, peft_config=True, load_back=None):
    """Save the model's adapter (configure_adapter must have run) and load it back with load_adapter_weights; or with
    load_back(save_dir), which returns a model with the adapter loaded (for models that load adapters into a fresh
    model only).

    Checks: one .safetensors file plus PEFT's adapter_config.json (if peft_config; Diffusers' save_lora_weights doesn't
    write it); one key per trainable parameter, named
    key_prefix + its name in the diffusion model with PEFT's '.default' removed (what ComfyUI loads); values in
    save_dtype; and load_adapter_weights puts the saved values back into the same parameters.
    Returns the saved state dict.
    """
    pipeline_model = _layer_modules(model)
    trainable = [p for p in pipeline_model.parameters() if p.requires_grad]
    assert trainable, 'no trainable parameters'
    # LoRA B starts at zero; give every adapter weight a distinct nonzero value so the round trip means something.
    with torch.no_grad():
        for p in trainable:
            p.normal_()
    snapshot = {p.original_name: p.detach().clone() for p in trainable}

    save_dir, _ = _save(model, tmp_path, is_adapter=True, save_dtype=save_dtype)
    assert (save_dir / 'adapter_config.json').exists() == peft_config
    _, saved = _single_safetensors(save_dir)

    expected = {key_prefix + name.replace('.default', ''): name for name in snapshot}
    assert set(saved) == set(expected), (
        f'unexpected keys {sorted(set(saved) - set(expected))[:5]}, missing keys {sorted(set(expected) - set(saved))[:5]}')
    for key, name in expected.items():
        assert saved[key].dtype == save_dtype, f'{key}: {saved[key].dtype}, expected {save_dtype}'
        assert torch.equal(saved[key], snapshot[name].cpu().to(save_dtype)), key

    if load_back is None:
        with torch.no_grad():
            for p in trainable:
                p.zero_()
        model.load_adapter_weights(save_dir)
        loaded = model
    else:
        loaded = load_back(save_dir)
    params = {p.original_name: p for p in _layer_modules(loaded).parameters()}
    for key, name in expected.items():
        assert name in params, f'{name} not in the model the adapter was loaded into'
        assert torch.equal(params[name].detach().cpu(), saved[key].to(params[name].dtype)), f'{name} not loaded back'
    return saved


def save_full_model(model, tmp_path, save_dtype=torch.bfloat16):
    """Save the full diffusion model, as a full fine-tune does, into one .safetensors file. Returns its path, its state
    dict and the pipeline layers. For models that save in another format than their parameter names."""
    save_dir, pipeline_model = _save(model, tmp_path, is_adapter=False, save_dtype=save_dtype)
    path, saved = _single_safetensors(save_dir)
    return path, saved, pipeline_model


def check_full_model_saving(model, tmp_path, key_prefix, save_dtype=torch.bfloat16, extra_keys=()):
    """Save the full diffusion model, as a full fine-tune does.

    Checks: one .safetensors file; one key per diffusion model parameter in the pipeline layers, named key_prefix +
    its name in the diffusion model (and extra_keys, which aren't checked further); values in save_dtype. Returns the
    saved file's path and state dict, to load it back the model's own way.
    """
    path, saved, pipeline_model = save_full_model(model, tmp_path, save_dtype)

    # Parameters without original_name are not the diffusion model's (e.g. a text encoder run inside a layer).
    params = {p.original_name: p for p in pipeline_model.parameters() if hasattr(p, 'original_name')}
    expected = {key_prefix + name: name for name in params}
    keys = {*expected, *extra_keys}
    assert set(saved) == keys, f'unexpected keys {sorted(set(saved) - keys)[:5]}, missing keys {sorted(keys - set(saved))[:5]}'
    for key, name in expected.items():
        assert saved[key].dtype == save_dtype, f'{key}: {saved[key].dtype}, expected {save_dtype}'
        assert torch.equal(saved[key], params[name].detach().cpu().to(save_dtype)), key
    return path, saved
