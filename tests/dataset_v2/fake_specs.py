"""Fake model specs for tests (design §14.2).

Every encode call appends a line to a log file, so tests can count what was (re)computed even across spawned
processes. All callables are methods of picklable objects.
"""
import hashlib
import os

import torch
import torch.nn.functional as F

from dataset_v2.spec import DatasetSpec, RefSizing, TextEncoderSpec


class CallLog:
    def __init__(self, path):
        self.path = path

    def write(self, kind, n):
        with open(self.path, 'a') as f:
            f.write(f'{kind} {n}\n')

    def counts(self):
        out = {}
        if not os.path.exists(self.path):
            return out
        for line in open(self.path):
            k, n = line.split()
            c = out.setdefault(k, [0, 0])
            c[0] += 1          # calls
            c[1] += int(n)     # items
        return out

    def items(self, kind):
        return self.counts().get(kind, [0, 0])[1]

    def reset(self):
        if os.path.exists(self.path):
            os.remove(self.path)


def fake_latents(pixels_u8: torch.Tensor) -> torch.Tensor:
    """[3,F,H,W] uint8 → [4, (F-1)//4+1, H/8, W/8] float32."""
    x = pixels_u8.float() / 255
    x = x[:, ::4]
    x = torch.cat([x, x.mean(0, keepdim=True)], 0)
    c, f, h, w = x.shape
    x = F.avg_pool2d(x.reshape(c * f, 1, h, w), 8).reshape(c, f, h // 8, w // 8)
    return x


def caption_values(caption: str, n: int, salt: str = '') -> torch.Tensor:
    d = hashlib.blake2b((salt + caption).encode(), digest_size=32).digest()
    vals = torch.tensor(list(d), dtype=torch.float32)
    return vals[:8].repeat(n, 1) + torch.arange(n, dtype=torch.float32)[:, None]


def fake_te_embedding(caption: str, is_video: bool = False, salt: str = '') -> torch.Tensor:
    n = 1 + len(caption) % 7
    return caption_values(caption + ('|v' if is_video else ''), n, salt)


class FakeVAE:
    def __init__(self, log_path):
        self.log = CallLog(log_path)
        self.loaded = False

    def load(self, device):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def encode(self, batch):
        assert batch.pixels.dtype == torch.uint8 and batch.pixels.dim() == 5
        B = batch.pixels.shape[0]
        self.log.write('latent', B)
        lat = torch.stack([fake_latents(batch.pixels[i]) for i in range(B)])
        out = {
            'latents': lat.to(torch.bfloat16),
            'aux': [torch.tensor([float(batch.is_video[i])]) if i % 2 == 0 else None for i in range(B)],
        }
        if any(a is not None for a in batch.audio):
            out['audio_latents'] = [None if a is None else a.mean(0, keepdim=True)[:, ::100].clone() for a in batch.audio]
        if any(batch.refs):
            out['ref_latents'] = [[fake_latents(r) for r in refs] for refs in batch.refs]
        return out


class FakeTE:
    def __init__(self, log_path, name='te', salt=''):
        self.log = CallLog(log_path)
        self.name = name
        self.salt = salt

    def load(self, device):
        pass

    def unload(self):
        pass

    def encode(self, batch):
        self.log.write(self.name, len(batch.captions))
        return {
            f'{self.name}_emb': [fake_te_embedding(c, v, self.salt) for c, v in zip(batch.captions, batch.is_video)],
            f'{self.name}_obj': [('caption', c) for c in batch.captions],
        }


class FakePaddedTE(FakeTE):
    """Like a real text encoder: a batch's embeddings padded to its longest caption (with nonzero values, at the end
    or at the start), and a mask marking each caption's tokens. Declare padding_masks=PADDED_TE_PADDING_MASKS."""

    def __init__(self, log_path, name='padte', salt='', pad_left=False):
        super().__init__(log_path, name, salt)
        self.pad_left = pad_left

    def encode(self, batch):
        self.log.write(self.name, len(batch.captions))
        embs = [fake_te_embedding(c, v, self.salt) for c, v in zip(batch.captions, batch.is_video)]
        n = max(len(e) for e in embs)
        out, masks = torch.full((len(embs), n, embs[0].shape[1]), -1.0), torch.zeros(len(embs), n, dtype=torch.int64)
        for i, e in enumerate(embs):
            rows = slice(n - len(e), n) if self.pad_left else slice(0, len(e))
            out[i, rows], masks[i, rows] = e, 1
        return {f'{self.name}_emb': out, f'{self.name}_mask': masks}


PADDED_TE_PADDING_MASKS = (('padte_emb', 'padte_mask'),)


class FakeRefTE(FakeTE):
    def encode(self, batch):
        self.log.write(self.name, len(batch.captions))
        assert batch.refs is not None
        return {
            f'{self.name}_emb': [fake_te_embedding(c, v, self.salt) for c, v in zip(batch.captions, batch.is_video)],
            f'{self.name}_refsig': [torch.tensor([len(r)] + [float(x.float().mean()) for x in r] +
                                                 [float(x.shape[-1] * x.shape[-2]) for x in r]) for r in batch.refs],
        }


class FakeResTE(FakeTE):
    def encode(self, batch):
        self.log.write(self.name, len(batch.captions))
        assert batch.target_size is not None
        return {
            f'{self.name}_emb': [fake_te_embedding(c, v, self.salt) for c, v in zip(batch.captions, batch.is_video)],
            f'{self.name}_size': torch.tensor([list(s) for s in batch.target_size]),
        }


def te_spec(te: FakeTE, **kw) -> TextEncoderSpec:
    return TextEncoderSpec(name=te.name, fingerprint=f'fake-{te.name}-v1{te.salt}', load=te.load, unload=te.unload,
                           encode=te.encode, **kw)


def make_spec(log_path, kind='vae', video=False, audio=False, tes=('basic',), model_name='fake', round_=16,
              ref_sizing=RefSizing('match_target'), te_salt='', ref_sizing_configurable=False) -> DatasetSpec:
    tspecs = []
    for t in tes:
        if t == 'basic':
            tspecs.append(te_spec(FakeTE(log_path, 'te', te_salt)))
        elif t == 'ref':
            tspecs.append(te_spec(FakeRefTE(log_path, 'refte', te_salt), uses_refs=True, ref_sizing=RefSizing('own_ar', 64 * 64)))
        elif t == 'ref_match':
            tspecs.append(te_spec(FakeRefTE(log_path, 'refmte', te_salt), uses_refs=True,
                                  ref_sizing=RefSizing('match_target'), depends_on_resolution=True))
        elif t == 'res':
            tspecs.append(te_spec(FakeResTE(log_path, 'reste', te_salt), depends_on_resolution=True))
        elif t in ('padded', 'padded_left'):
            tspecs.append(te_spec(FakePaddedTE(log_path, 'padte', te_salt, pad_left=t == 'padded_left'),
                                  padding_masks=PADDED_TE_PADDING_MASKS))
        elif t == 'uncached':
            tspecs.append(te_spec(FakeTE(log_path, 'trainte', te_salt), cached=False))
        else:
            raise ValueError(t)
    vae = FakeVAE(log_path) if kind == 'vae' else None
    return DatasetSpec(
        model_name=model_name,
        latent_fingerprint=f'fake-{kind}-r{round_}-v{int(video)}-a{int(audio)}-{ref_sizing}-v1',
        encode_latents=vae.encode if vae else None,
        load_vae=vae.load if vae else None,
        unload_vae=vae.unload if vae else None,
        round_w=round_, round_h=round_, round_frames=4 if video else 1,
        supports_video=video, framerate=24.0 if video else None, audio_sample_rate=16000 if audio else None,
        ref_sizing=ref_sizing, ref_sizing_configurable=ref_sizing_configurable, text_encoders=tspecs,
    )


class FailingVAE(FakeVAE):
    """Raises on rank `fail_rank`; on the other ranks every batch takes `slow_s` seconds (a long run that a failure
    elsewhere must stop)."""

    def __init__(self, log_path, fail_rank, slow_s, fail_after=0):
        super().__init__(log_path)
        self.fail_rank, self.slow_s, self.fail_after = fail_rank, slow_s, fail_after
        self.batches = 0

    def encode(self, batch):
        import time
        import torch.distributed as tdist
        if tdist.get_rank() == self.fail_rank:
            if self.batches >= self.fail_after:
                raise RuntimeError('fake CUDA out of memory')
        else:
            time.sleep(self.slow_s)
        self.batches += 1
        return super().encode(batch)


def failing_spec(log_path, fail_rank, slow_s, fail_after=0) -> DatasetSpec:
    """fail_after: batches rank `fail_rank` encodes before it fails."""
    from dataclasses import replace
    vae = FailingVAE(log_path, fail_rank, slow_s, fail_after)
    return replace(make_spec(log_path), encode_latents=vae.encode, load_vae=vae.load, unload_vae=vae.unload)


class SpecFactory:
    """A picklable spec factory that records which processes call it."""

    def __init__(self, log_path):
        self.log_path = log_path

    def __call__(self):
        with open(self.log_path + '.pids', 'a') as f:
            f.write(f'{os.getpid()}\n')
        return make_spec(self.log_path)
