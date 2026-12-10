"""Canonical hashing → 128-bit keys (design §7.1).

Never use Python hash() or str(dict) for anything persisted. Every part is type-tagged and length-prefixed so that
different structures can never encode to the same byte string.
"""
import hashlib
import struct

import numpy as np


def _encode(part, out: list):
    if part is None:
        out.append(b'N')
    elif isinstance(part, (bool, np.bool_)):
        out.append(b'B1' if part else b'B0')
    elif isinstance(part, (int, np.integer)):
        out.append(b'I')
        out.append(struct.pack('<q', int(part)))
    elif isinstance(part, (float, np.floating)):
        r = repr(float(part)).encode()
        out.append(b'F')
        out.append(struct.pack('<I', len(r)))
        out.append(r)
    elif isinstance(part, str):
        b = part.encode('utf-8')
        out.append(b'S')
        out.append(struct.pack('<Q', len(b)))
        out.append(b)
    elif isinstance(part, (bytes, bytearray, memoryview)):
        b = bytes(part)
        out.append(b'Y')
        out.append(struct.pack('<Q', len(b)))
        out.append(b)
    elif isinstance(part, (list, tuple)):
        out.append(b'L')
        out.append(struct.pack('<Q', len(part)))
        for p in part:
            _encode(p, out)
    else:
        raise TypeError(f'Cannot hash value of type {type(part).__name__}: {part!r}')


def canonical_bytes(*parts) -> bytes:
    out = []
    _encode(list(parts), out)
    return b''.join(out)


def h128(*parts) -> bytes:
    """16-byte blake2b digest of the canonical encoding of parts."""
    return hashlib.blake2b(canonical_bytes(*parts), digest_size=16).digest()


def h128_hex(*parts) -> str:
    return h128(*parts).hex()


def h128_int64(*parts) -> int:
    """Non-negative int derived from the hash, for seeding RNGs."""
    return int.from_bytes(h128(*parts)[:8], 'little') & 0x7FFF_FFFF_FFFF_FFFF


def keys_to_hilo(keys) -> tuple[np.ndarray, np.ndarray]:
    """list of 16-byte keys → (hi, lo) uint64 arrays. Big-endian, so numeric order equals byte order."""
    if len(keys) == 0:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    arr = np.frombuffer(b''.join(keys), dtype='>u8').reshape(-1, 2).astype(np.uint64)
    return np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1])


def hilo_to_key(hi: int, lo: int) -> bytes:
    return int(hi).to_bytes(8, 'big') + int(lo).to_bytes(8, 'big')


def item_revision(path: str, size: int, mtime_ns: int, container_offset: int) -> bytes:
    return h128('rev', path, size, mtime_ns, container_offset)
