"""Putting the git submodules' source directories on sys.path.

Use add_submodule_path() instead of sys.path.insert(0, ...). It puts the directory right after the repo root, so our
top-level packages (utils, models, tests) win name clashes with a submodule's: ComfyUI has its own regular `utils` and
`tests` packages. That holds whatever the import order, and in spawned processes, which inherit sys.path.
Submodules still come before installed packages, and the one added last comes first among them, as with insert(0).
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBMODULES_DIR = os.path.join(REPO_ROOT, 'submodules')


def _same_dir(entry, path):
    return os.path.realpath(entry or '.') == path  # '' on sys.path means the current directory


def add_submodule_path(name=''):
    """Put submodules/<name> (or submodules/ itself, if name is empty) on sys.path after the repo root."""
    path = os.path.realpath(os.path.join(SUBMODULES_DIR, name))
    sys.path[:] = [p for p in sys.path if not _same_dir(p, path)]
    root_idx = next((i for i, p in enumerate(sys.path) if _same_dir(p, REPO_ROOT)), None)
    if root_idx is None:
        sys.path.insert(0, REPO_ROOT)
        root_idx = 0
    sys.path.insert(root_idx + 1, path)
    return path
