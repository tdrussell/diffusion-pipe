import os
import socket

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


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    # Models load bundled tokenizer/config files by relative path (configs/...).
    monkeypatch.chdir(REPO_ROOT)
