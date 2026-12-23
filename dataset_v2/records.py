"""Record (de)serialization (design §7.3).

    magic b'DPR1' | u32 header_len | header (UTF-8 JSON) | zero pad to 64 | tensor/pickle blocks (each 64-aligned)

Tree encoding: dicts (with str keys) and lists stay as they are; JSON scalars and None are stored as-is; a tensor leaf
becomes {"__t": i}; anything else (tuples, objects, dicts with non-str keys) becomes a pickled leaf {"__p": i}.
"""
import json
import pickle
import struct

import torch

MAGIC = b'DPR1'
ALIGN = 64

RESERVED_KEYS = frozenset({'mask', 'pixels', 'caption', 'is_video', 'extra', 'bucket', 'grad_scale', 'audio_pixels', 'ref_pixels'})

_DTYPES = {
    'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float64': torch.float64,
    'int64': torch.int64, 'int32': torch.int32, 'int16': torch.int16, 'int8': torch.int8, 'uint8': torch.uint8,
    'bool': torch.bool,
    'float8_e4m3fn': torch.float8_e4m3fn, 'float8_e5m2': torch.float8_e5m2,
}
_DTYPE_NAMES = {v: k for k, v in _DTYPES.items()}


def _pad(n: int) -> int:
    return (-n) % ALIGN


class _Encoder:
    def __init__(self):
        self.tensors = []   # (meta, bytes)
        self.pickles = []   # bytes

    def tree(self, v):
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            if t.dtype not in _DTYPE_NAMES:
                raise TypeError(f'Unsupported tensor dtype {t.dtype}')
            data = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() > 0 else b''
            self.tensors.append(({'dtype': _DTYPE_NAMES[t.dtype], 'shape': list(t.shape)}, data))
            return {'__t': len(self.tensors) - 1}
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, int) and not isinstance(v, bool):
            if -(2 ** 53) <= v <= 2 ** 53:
                return v
        elif isinstance(v, float):
            if v == v and v not in (float('inf'), float('-inf')):  # JSON can't hold nan/inf
                return v
        elif isinstance(v, list):
            return [self.tree(x) for x in v]
        elif isinstance(v, dict) and all(isinstance(k, str) for k in v) and not (set(v) & {'__t', '__p'}):
            return {k: self.tree(x) for k, x in v.items()}
        self.pickles.append(pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL))
        return {'__p': len(self.pickles) - 1}


def encode(record: dict) -> bytes:
    enc = _Encoder()
    tree = enc.tree(record)
    # Lay out blocks: tensors, then pickles. Offsets are relative to the start of the data section.
    blocks = []
    offset = 0
    tensor_meta = []
    for meta, data in enc.tensors:
        tensor_meta.append({**meta, 'offset': offset, 'nbytes': len(data)})
        blocks.append(data)
        blocks.append(b'\0' * _pad(len(data)))
        offset += len(data) + _pad(len(data))
    pickle_meta = []
    for data in enc.pickles:
        pickle_meta.append({'offset': offset, 'nbytes': len(data)})
        blocks.append(data)
        blocks.append(b'\0' * _pad(len(data)))
        offset += len(data) + _pad(len(data))
    header = json.dumps({'tree': tree, 'tensors': tensor_meta, 'pickles': pickle_meta}, separators=(',', ':')).encode()
    prefix = MAGIC + struct.pack('<I', len(header)) + header
    prefix += b'\0' * _pad(len(prefix))
    return prefix + b''.join(blocks)


def decode(buf) -> dict:
    """Decode a record. Returned tensors own their memory (one copy of the whole buffer)."""
    mv = memoryview(buf)
    if bytes(mv[:4]) != MAGIC:
        raise ValueError('Not a dataset_v2 record (bad magic)')
    (header_len,) = struct.unpack('<I', mv[4:8])
    header = json.loads(bytes(mv[8:8 + header_len]))
    data_start = 8 + header_len
    data_start += _pad(data_start)
    data = mv[data_start:]
    # One copy of the full data section; every tensor is a view into it, so they own (shared) memory that is not
    # a view into a reused buffer.
    base = torch.frombuffer(bytearray(data), dtype=torch.uint8) if len(data) > 0 else torch.empty(0, dtype=torch.uint8)

    tensors = []
    for m in header['tensors']:
        dtype = _DTYPES[m['dtype']]
        if m['nbytes'] == 0:
            tensors.append(torch.empty(m['shape'], dtype=dtype))
        else:
            tensors.append(base[m['offset']:m['offset'] + m['nbytes']].view(dtype).reshape(m['shape']))
    pickles = [m for m in header['pickles']]

    def build(node):
        if isinstance(node, dict):
            if len(node) == 1 and '__t' in node:
                return tensors[node['__t']]
            if len(node) == 1 and '__p' in node:
                m = pickles[node['__p']]
                return pickle.loads(data[m['offset']:m['offset'] + m['nbytes']])
            return {k: build(v) for k, v in node.items()}
        if isinstance(node, list):
            return [build(x) for x in node]
        return node

    return build(header['tree'])


def unbatch(outputs: dict, batch_size: int, what: str = 'model output') -> list[dict]:
    """Split a batched model output dict into per-item dicts. Tensors split on dim 0; lists are indexed."""
    result = [{} for _ in range(batch_size)]
    for k, v in outputs.items():
        if torch.is_tensor(v):
            if v.dim() == 0 or v.shape[0] != batch_size:
                raise ValueError(f'{what}: key {k!r} has shape {tuple(v.shape)}, expected batch dim {batch_size}')
            for i in range(batch_size):
                result[i][k] = v[i]
        elif isinstance(v, (list, tuple)):
            if len(v) != batch_size:
                raise ValueError(f'{what}: key {k!r} is a list of length {len(v)}, expected {batch_size}')
            for i in range(batch_size):
                result[i][k] = v[i]
        else:
            raise ValueError(f'{what}: key {k!r} has type {type(v).__name__}; expected a Tensor or list of length {batch_size}')
    return result


def strip_padding(rec: dict, padding_masks, what: str = 'model output') -> dict:
    """One item's encoder output without its padding: for each (embeddings key, mask key) pair, the embeddings [L, ...]
    and mask [L] cut to the positions where the mask is nonzero (wherever the padding is, start or end)."""
    rec = dict(rec)
    for emb_key, mask_key in padding_masks:
        for k in (emb_key, mask_key):
            if k not in rec:
                raise ValueError(f'{what}: padding_masks names key {k!r}, which the output lacks')
        emb, mask = rec[emb_key], rec[mask_key]
        if not (torch.is_tensor(emb) and torch.is_tensor(mask) and mask.dim() == 1 and emb.dim() >= 1
                and emb.shape[0] == mask.shape[0]):
            raise ValueError(f'{what}: {emb_key!r} must be a tensor [L, ...] and {mask_key!r} its mask [L]; got '
                             f'{_describe(emb)} and {_describe(mask)}')
        keep = mask != 0
        if not keep.all():
            rec[emb_key], rec[mask_key] = emb[keep.to(emb.device)], mask[keep]
    return rec


def _describe(v):
    return f'shape {tuple(v.shape)}' if torch.is_tensor(v) else type(v).__name__


def check_output_keys(outputs: dict, what: str, other_keys=()):
    for k in outputs:
        if k in RESERVED_KEYS:
            raise ValueError(f'{what} uses reserved key {k!r} (reserved: {sorted(RESERVED_KEYS)})')
        if k in other_keys:
            raise ValueError(f'{what} key {k!r} collides with another encoder\'s output key')
