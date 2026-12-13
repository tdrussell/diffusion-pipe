import contextlib
import functools
import os
import socket
import sys
import warnings

import pytest
import torch

from utils import common

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Must happen before any model module is imported. Layer forward() methods are decorated with
# @torch.autocast('cuda', dtype=AUTOCAST_DTYPE), which captures the value at import time.
# train.py sets this from the config's model dtype in the same way.
common.AUTOCAST_DTYPE = torch.bfloat16


def _free_port():
    with socket.socket() as s:
        s.bind(('localhost', 0))
        return s.getsockname()[1]


@pytest.fixture(scope='session', autouse=True)
def _train_py_setup():
    """The process-wide setup train.py does before building a model."""
    if not torch.cuda.is_available():
        yield
        return
    from utils.patches import apply_patches
    apply_patches()

    # Single-process distributed group, as if launched with `deepspeed --num_gpus=1`. Model code calls
    # is_main_process() etc., which need it.
    import deepspeed
    for key, value in [('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1'), ('MASTER_ADDR', 'localhost'), ('MASTER_PORT', str(_free_port()))]:
        os.environ.setdefault(key, value)
    deepspeed.init_distributed()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    yield
    torch.distributed.destroy_process_group()


@contextlib.contextmanager
def uninitialized_memory_as_nan():
    """Fill memory that torch.empty & co. allocate with NaN (integers with their max) instead of leaving whatever it
    held. ComfyUI builds modules with empty parameters and buffers, and an init_random_* method that misses one leaves
    garbage in it: a test that passes or fails depending on what earlier tests freed. With this it fails every time."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    # fill_uninitialized_memory takes effect only in deterministic mode; warn_only, so ops without a deterministic
    # implementation still run (it only affects their warnings, which are of no interest here).
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*deterministic', category=UserWarning)
            yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def _with_uninitialized_memory_as_nan(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with uninitialized_memory_as_nan():
            return fn(*args, **kwargs)
    return wrapper


@pytest.fixture(scope='session', autouse=True)
def _random_init_without_uninitialized_memory():
    """Run every model's init_random_* methods (and ComfyPipeline's _init_random_* helpers) under
    uninitialized_memory_as_nan. The test modules import their models at collection, before this runs."""
    patched = []
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith('models.'):
            continue
        for cls in list(vars(module).values()):
            if not (isinstance(cls, type) and cls.__module__ == module_name):
                continue
            for name, fn in list(vars(cls).items()):
                if name.startswith(('init_random_', '_init_random_')) and callable(fn):
                    patched.append((cls, name, fn))
                    setattr(cls, name, _with_uninitialized_memory_as_nan(fn))
    yield
    for cls, name, fn in patched:
        setattr(cls, name, fn)


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    # Models load bundled tokenizer/config files by relative path (configs/...).
    monkeypatch.chdir(REPO_ROOT)
