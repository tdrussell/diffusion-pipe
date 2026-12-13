import subprocess
import sys

import pytest
import torch

from dataset_v2 import records
from dataset_v2.keys import h128, hilo_to_key, keys_to_hilo

GOLDEN_EXPR = "h128('latent', 'fp', b'\\x00' * 16, [1, 2.5, None, True, ('x', [])]).hex()"


def test_h128_golden_and_stable_across_processes():
    here = eval(GOLDEN_EXPR)
    out = subprocess.run([sys.executable, '-c', f'from dataset_v2.keys import h128; print({GOLDEN_EXPR})'],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert here == out
    # Golden value: if this changes, every existing cache is invalidated. Only change it deliberately.
    assert here == GOLDEN_VALUE


GOLDEN_VALUE = '8d8515dc861da3a48c61daabdfffb767'


@pytest.mark.parametrize('a,b', [
    (('x', 1), ('x', 2)),
    (('x', 1), ('x', 1.0)),
    (('x', 1), ('x', True)),
    (('x', '1'), ('x', 1)),
    (('x', ['a', 'b']), ('x', ['ab'])),
    (('x', ['a'], 'b'), ('x', ['a', 'b'])),
    (('x', None), ('x', '')),
    (('x', b'a'), ('x', 'a')),
    (('x', 0.1), ('x', 0.1 + 1e-17 + 1e-16)),
])
def test_h128_sensitive(a, b):
    assert h128(*a) != h128(*b)


def test_h128_tuple_equals_list():
    assert h128((1, 2)) == h128([1, 2])
    assert len(h128('a')) == 16


def test_hilo_roundtrip():
    keys = [h128(i) for i in range(10)]
    hi, lo = keys_to_hilo(keys)
    assert [hilo_to_key(a, b) for a, b in zip(hi, lo)] == keys
    # numeric order equals byte order
    order = sorted(range(10), key=lambda i: (int(hi[i]), int(lo[i])))
    assert [keys[i] for i in order] == sorted(keys)


class Obj:
    def __init__(self, v):
        self.v = v

    def __eq__(self, o):
        return isinstance(o, Obj) and o.v == self.v


def _eq(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return a == b and type(a) == type(b)


def test_record_roundtrip():
    rec = {
        'bf16': torch.randn(3, 5).bfloat16(),
        'fp16': torch.randn(2, 7).half(),
        'fp32': torch.randn(4),
        'i64': torch.arange(5),
        'bool': torch.tensor([True, False, True]),
        'scalar': torch.tensor(3.5),
        'empty': torch.zeros(0, 4),
        'u8': torch.randint(0, 255, (3, 1, 9, 7), dtype=torch.uint8),
        'list': [torch.ones(2), None, [torch.zeros(1, 3), None], 'str', 1, 2.5, True],
        'obj': Obj(5),
        'tuple': (1, 'a'),
        'nested': {'a': {'b': [None]}},
        'none': None,
        'nan': float('nan'),
        'big': 2 ** 60,
        'nonstrkeys': {1: 'a'},
        'clash': {'__t': 1},
    }
    buf = records.encode(rec)
    assert buf[:4] == b'DPR1'
    out = records.decode(buf)
    nan = out.pop('nan')
    assert nan != nan
    rec.pop('nan')
    assert _eq(rec, out) or all(_eq(rec[k], out[k]) for k in rec), {k: (rec[k], out[k]) for k in rec if not _eq(rec[k], out[k])}
    assert out['tuple'] == (1, 'a')
    # tensors are writable and own their memory independent of the input buffer
    out['fp32'] += 1
    out2 = records.decode(memoryview(buf))
    assert torch.equal(out2['fp32'], rec['fp32'])
    # 64-byte alignment of tensor blocks
    assert len(buf) % 64 == 0


def test_record_view_of_noncontiguous():
    t = torch.randn(4, 6)[:, ::2]
    out = records.decode(records.encode({'t': t}))
    assert torch.equal(out['t'], t)


def test_unbatch():
    out = records.unbatch({'a': torch.arange(6).reshape(3, 2), 'b': [1, None, 'x']}, 3)
    assert out[1]['b'] is None and torch.equal(out[2]['a'], torch.tensor([4, 5]))
    with pytest.raises(ValueError, match="'a'"):
        records.unbatch({'a': torch.zeros(2)}, 3)
    with pytest.raises(ValueError, match="'b'"):
        records.unbatch({'b': [1]}, 3)


def test_strip_padding():
    emb = torch.arange(12.).reshape(4, 3)
    pairs = (('emb', 'mask'),)
    # Padding at the end or at the start: only the masked-in rows are kept, in order. Other keys are untouched.
    for mask, rows in ([1, 1, 0, 0], [0, 1]), ([0, 0, 1, 1], [2, 3]):
        out = records.strip_padding({'emb': emb, 'mask': torch.tensor(mask), 'other': 'x'}, pairs)
        assert torch.equal(out['emb'], emb[rows]) and torch.equal(out['mask'], torch.ones(2, dtype=torch.int64))
        assert out['other'] == 'x'
    # Nothing to strip: the same tensors.
    full = {'emb': emb, 'mask': torch.ones(4, dtype=torch.bool)}
    assert records.strip_padding(full, pairs)['emb'] is emb
    # All padding (e.g. HunyuanVideo 1.5's ByT5 embeddings of a caption without quoted text): empty.
    assert records.strip_padding({'emb': emb, 'mask': torch.zeros(4)}, pairs)['emb'].shape == (0, 3)
    with pytest.raises(ValueError, match="'mask'"):
        records.strip_padding({'emb': emb}, pairs)
    with pytest.raises(ValueError, match='its mask'):
        records.strip_padding({'emb': emb, 'mask': torch.ones(3)}, pairs)
    with pytest.raises(ValueError, match='its mask'):
        records.strip_padding({'emb': emb, 'mask': torch.ones(1, 4)}, pairs)


def test_reserved_keys():
    with pytest.raises(ValueError, match='mask'):
        records.check_output_keys({'mask': 1}, 'latents')
    with pytest.raises(ValueError, match='collides'):
        records.check_output_keys({'x': 1}, 'te0', other_keys={'x'})

