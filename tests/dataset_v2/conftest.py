import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_testdata  # noqa: E402


def _comfy_available():
    try:
        from dataset_v2.media import import_comfy_video
        import_comfy_video()
        return True
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if not any('video' in it.keywords for it in items):
        return
    if _comfy_available():
        return
    skip = pytest.mark.skip(reason='ComfyUI video support unavailable')
    for it in items:
        if 'video' in it.keywords:
            it.add_marker(skip)


@pytest.fixture(scope='session')
def testdata_master(tmp_path_factory):
    root = tmp_path_factory.mktemp('testdata_master')
    make_testdata.make_all(str(root), video=True)
    return root


@pytest.fixture
def testdata(testdata_master, tmp_path):
    """A fresh, mutable copy of the test data for each test."""
    dst = tmp_path / 'data'
    shutil.copytree(testdata_master, dst, symlinks=True)
    return dst
