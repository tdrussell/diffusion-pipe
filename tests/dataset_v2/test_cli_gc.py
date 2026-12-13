import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

import cache_dataset
from dataset_v2.config import load_dataset_config
from dataset_v2.plan import DatasetNotCachedError, load_plan, latent_store_dir
from dataset_v2.store import KeyIndex
from fake_specs import CallLog, make_spec
from helpers import cache, ds_config

AR = {'resolutions': [64, 96], 'min_ar': 0.5, 'max_ar': 2.0, 'num_ar_buckets': 3}


def write_configs(base, top, eval_top=None):
    import toml
    ds = {**top, 'directory': [{'path': str(base / 'images')}]}
    (base / 'dataset.toml').write_text(toml.dumps(ds))
    train = {'dataset': str(base / 'dataset.toml'), 'model': {'type': 'fake'}, 'caching_num_workers': 0,
             'micro_batch_size_per_gpu': 2}
    if eval_top is not None:
        (base / 'eval.toml').write_text(toml.dumps({**eval_top, 'directory': [{'path': str(base / 'images')}]}))
        train['eval_datasets'] = [{'name': 'ev', 'config': str(base / 'eval.toml')}]
    (base / 'train.toml').write_text(toml.dumps(train))
    return str(base / 'train.toml')


def test_cli(testdata, tmp_path):
    log = CallLog(str(tmp_path / 'calls'))
    spec = make_spec(log.path)
    cfg = write_configs(testdata, {**AR, 'caption_dropout': 0.1}, eval_top=AR)
    assert cache_dataset.main(['--config', cfg, '--num_gpus', '0'], spec_factory=lambda c: spec) == 0
    ds = load_dataset_config(str(testdata / 'dataset.toml'))
    ev = load_dataset_config(str(testdata / 'eval.toml'))
    load_plan(ds.directories[0], spec)
    from dataset_v2.config import with_eval_overrides
    load_plan(with_eval_overrides(ev).directories[0], spec)
    n = log.items('latent')
    log.reset()
    cache_dataset.main(['--config', cfg, '--num_gpus', '0', '--regenerate_cache'], spec_factory=lambda c: spec)
    assert log.items('latent') == n


def test_cli_model_without_spec(testdata):
    with pytest.raises(NotImplementedError, match='not implemented'):
        cache_dataset.spec_from_training_config({'model': {'type': 'nope'}})


def test_gc(testdata, tmp_path):
    spec = make_spec(str(tmp_path / 'calls'))
    ds_a = ds_config(testdata, AR, [{'path': 'images'}])
    ds_b = ds_config(testdata, {**AR, 'resolutions': [128]}, [{'path': 'images'}])
    cache(ds_a, spec)
    cache(ds_b, spec)
    d = ds_a.directories[0]
    lstore = latent_store_dir(d, spec)
    packs_before = set(os.listdir(os.path.join(lstore, 'packs')))
    assert len(packs_before) == 2
    # declined
    r = cache_dataset_gc(ds_a, spec, yes=False, answer='n')
    assert r.get('aborted') and set(os.listdir(os.path.join(lstore, 'packs'))) == packs_before
    # accepted: ds_b's pack and plan go away; ds_a still loads
    r = cache_dataset_gc(ds_a, spec, yes=True)
    assert r['deleted_bytes'] > 0
    assert len(os.listdir(os.path.join(lstore, 'packs'))) == 1
    load_plan(d, spec)
    with pytest.raises(DatasetNotCachedError):
        load_plan(ds_b.directories[0], spec)
    idx = KeyIndex(lstore)
    assert all(idx.pack_name(p) is not None for p in set(idx.col('pack_id').tolist()) - {0xFFFFFFFF})
    from dataset_v2.config import BatchConfig
    from dataset_v2.training_dataset import TrainingDataset
    t = TrainingDataset(ds_a, spec, BatchConfig(1), iteration_order_dir=str(tmp_path / 'o'))
    for g in range(t.n_examples):
        t.load_example(g)
    # second gc: nothing to do
    assert cache_dataset_gc(ds_a, spec, yes=True)['deleted_bytes'] == 0
    # recaching ds_b recomputes its latents
    log = CallLog(str(tmp_path / 'calls'))
    log.reset()
    cache(ds_b, spec)
    assert log.items('latent') > 0


def cache_dataset_gc(ds, spec, yes, answer='y'):
    from dataset_v2.caching import run_gc
    return run_gc([ds], spec, yes=yes, input_fn=lambda prompt: answer)


SIGINT_SCRIPT = textwrap.dedent('''
    import sys, time
    sys.path.insert(0, {tests!r})
    from fake_specs import make_spec, FakeVAE
    from helpers import ds_config
    from dataset_v2.caching import run_caching, CacheOptions

    class SlowVAE(FakeVAE):
        def encode(self, batch):
            time.sleep(0.15)
            return super().encode(batch)

    def main():
        spec = make_spec({log!r})
        vae = SlowVAE({log!r})
        spec.encode_latents, spec.load_vae, spec.unload_vae = vae.encode, vae.load, vae.unload
        ds = ds_config({root!r}, {{'resolutions': [32, 48, 64, 80]}}, [{{'path': 'A'}}])
        print('start', flush=True)
        run_caching([ds], spec, CacheOptions(caching_num_workers=0, progress=False, caching_batch_size=1,
                                             commit_interval_s=0.2), num_procs={nprocs}, device_type='cpu')

    if __name__ == '__main__':
        main()
''')


@pytest.mark.parametrize('nprocs', [1, 2])
def test_sigint_and_resume(tmp_path, nprocs):
    from helpers import make_synthetic
    make_synthetic(str(tmp_path), 'A', 12)
    log = CallLog(str(tmp_path / 'calls'))
    script = tmp_path / 'run.py'
    script.write_text(SIGINT_SCRIPT.format(tests=os.path.dirname(__file__), log=log.path, root=str(tmp_path),
                                           nprocs=nprocs))
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    p = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    assert p.stdout.readline().strip() == b'start'
    deadline = time.time() + 60
    while log.items('latent') < 8 and time.time() < deadline:
        time.sleep(0.05)
    os.killpg(p.pid, signal.SIGINT)
    out, err = p.communicate(timeout=60)
    assert p.returncode != 0, err.decode()[-2000:]
    done_first = log.items('latent')
    assert 8 <= done_first < 48
    spec = make_spec(log.path)
    ds = ds_config(tmp_path, {'resolutions': [32, 48, 64, 80]}, [{'path': 'A'}])
    log.reset()
    cache(ds, spec)
    # resumed: did not redo everything (some work may be lost since the last commit)
    assert log.items('latent') < 48
    assert load_plan(ds.directories[0], spec).meta['counts']['media_entries'] == 48


def test_spec_factory_pickles_with_inline_tables(tmp_path):
    # cache_dataset.py sends the training config to each caching process. The toml library loads inline tables as
    # instances of a function-local class, which don't pickle.
    import pickle
    from dataset_v2.config import load_training_config
    (tmp_path / 'images').mkdir()
    (tmp_path / 'dataset.toml').write_text("resolutions = [64]\n[[directory]]\npath = 'images'\n")
    (tmp_path / 'train.toml').write_text(
        "dataset = 'dataset.toml'\n"
        "eval_datasets = [{name = 'ev', config = 'dataset.toml'}]\n"
        "[model]\ntype = 'anima'\nrandom_init = {vae = {dim = 16}}\n")
    config, _ = load_training_config(str(tmp_path / 'train.toml'))
    with pytest.raises(Exception, match="Can't pickle"):
        pickle.dumps(config)    # what failed before plain()
    factory = pickle.loads(pickle.dumps(cache_dataset.make_spec_factory(cache_dataset.spec_from_training_config, config)))
    assert factory.args[0]['eval_datasets'] == [{'name': 'ev', 'config': 'dataset.toml'}]
    assert type(factory.args[0]['model']['random_init']) is dict
