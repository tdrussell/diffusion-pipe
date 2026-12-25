"""Model interface (design §10). This is the only coupling between models and the dataset code."""
import re
from dataclasses import dataclass, field, replace
from typing import Callable, Literal

import torch


@dataclass(frozen=True)
class RefSizing:
    mode: Literal['match_target', 'own_ar']
    area: int | None = None            # own_ar: area of each reference (default: the target's own w * h)
    round: int | None = None           # own_ar: round each side to this multiple (default: the spec's round_w / round_h)

    def key(self):
        return (self.mode, self.area) if self.round is None else (self.mode, self.area, self.round)


@dataclass
class LatentEncodeBatch:
    pixels: torch.Tensor               # uint8 [B,3,F,H,W] on the device
    audio: list                        # list[float32 [C,S] | None], CPU
    refs: list                         # per item: list of uint8 [3,1,h,w] on the device; [] if none
    is_video: list


@dataclass
class TextEncodeBatch:
    captions: list
    is_video: list
    refs: list | None = None           # only if uses_refs; sized by this TE's ref_sizing
    target_size: list | None = None    # only if depends_on_resolution: [(w, h, frames), ...]


@dataclass
class TextEncoderSpec:
    name: str                          # e.g. 'qwen_vl'; used in the store folder name
    fingerprint: str                   # model name + relevant config + cache_version
    load: Callable
    unload: Callable
    encode: Callable                   # TextEncodeBatch -> dict[str, Tensor | list]
    uses_refs: bool = False
    ref_sizing: RefSizing | None = None
    depends_on_resolution: bool = False
    cached: bool = True                # False: not cached; the model encodes raw captions at train time
    # (embeddings key, mask key) pairs of encode's output: embeddings [L, ...] per item and a mask [L] marking the
    # caption's tokens. Captions are encoded in batches padded to the longest; caching stores each item's embeddings
    # cut to the tokens its mask marks (and the mask, then all ones), not the padding (records.strip_padding).
    padding_masks: tuple = ()


@dataclass
class DatasetSpec:
    model_name: str                    # store folder name; namespaces are per model
    latent_fingerprint: str            # includes rounding, framerate, audio rate, ref sizing, cache_version
    encode_latents: Callable | None    # LatentEncodeBatch -> dict; None = pixel-space model
    load_vae: Callable | None
    unload_vae: Callable | None
    round_w: int
    round_h: int
    round_frames: int = 1
    frames_remainder: int = 1          # video frame counts are frames_remainder + a multiple of round_frames
    supports_video: bool = False
    framerate: float | None = None
    audio_sample_rate: int | None = None
    ref_sizing: RefSizing = RefSizing('match_target')
    # Whether a directory can replace ref_sizing (its ref_sizing setting). The model must then handle references of any
    # sizes, which can differ between the items of a batch.
    ref_sizing_configurable: bool = False
    text_encoders: list = field(default_factory=list)

    @property
    def is_pixel_space(self) -> bool:
        return self.encode_latents is None

    @property
    def rounding(self):
        from .buckets import Rounding
        return Rounding(self.round_w, self.round_h, self.round_frames, self.frames_remainder)

    def cached_text_encoders(self):
        return [(i, te) for i, te in enumerate(self.text_encoders) if te.cached]


def _model_callable_stub(*args, **kwargs):
    raise RuntimeError('model callables are not available in dataset worker processes')


def te_without_callables(te: TextEncoderSpec) -> TextEncoderSpec:
    return replace(te, load=_model_callable_stub, unload=_model_callable_stub, encode=_model_callable_stub)


def without_callables(spec: DatasetSpec) -> DatasetSpec:
    """A copy of the spec for dataset worker processes, which only read its plain fields.

    The model's callables are replaced by a module-level stub, so unpickling the copy imports nothing from the model.
    With spawned workers that import is slow, and models built on ComfyUI initialize CUDA when imported, which costs
    a CUDA context (hundreds of MiB of GPU memory) per worker. is_pixel_space is unchanged."""
    def stub(f):
        return None if f is None else _model_callable_stub
    return replace(spec, encode_latents=stub(spec.encode_latents), load_vae=stub(spec.load_vae),
                   unload_vae=stub(spec.unload_vae), text_encoders=[te_without_callables(te) for te in spec.text_encoders])


class SpecError(ValueError):
    pass


# Model and text encoder names become folder names under the cache dir. No separators, and no leading '.', so
# '.' and '..' can't make a store path resolve to the cache dir or the dataset itself (regenerate deletes it).
_SAFE_NAME = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9._-]*')


def validate_spec(spec: DatasetSpec, datasets=()):
    """Check the spec, and that the directories of datasets (DatasetConfigs) only set what the model supports."""
    if not isinstance(spec.model_name, str) or not _SAFE_NAME.fullmatch(spec.model_name):
        raise SpecError(f'invalid model_name {spec.model_name!r} (allowed: letters, digits, _ - ., not starting with .)')
    if spec.round_w < 1 or spec.round_h < 1 or spec.round_frames < 1 or spec.frames_remainder < 1:
        raise SpecError('round_w, round_h, round_frames and frames_remainder must be >= 1')
    if spec.encode_latents is not None and (spec.load_vae is None or spec.unload_vae is None):
        raise SpecError('a spec with encode_latents must also provide load_vae and unload_vae')
    if spec.supports_video and not spec.framerate:
        raise SpecError('supports_video requires framerate')
    if spec.audio_sample_rate and not spec.supports_video:
        raise SpecError('audio_sample_rate requires supports_video')
    for sizing in [spec.ref_sizing] + [te.ref_sizing for te in spec.text_encoders if te.ref_sizing is not None]:
        if sizing.round is not None and (sizing.mode != 'own_ar' or sizing.round < 1):
            raise SpecError(f'{sizing}: round is for own_ar sizing, and must be >= 1')
    names = set()
    for i, te in enumerate(spec.text_encoders):
        where = f'text encoder {i} ({te.name})'
        if not isinstance(te.name, str) or not _SAFE_NAME.fullmatch(te.name):
            raise SpecError(f'{where}: invalid name (allowed: letters, digits, _ - ., not starting with .)')
        if te.name in names:
            raise SpecError(f'{where}: duplicate text encoder name')
        names.add(te.name)
        if te.uses_refs:
            if te.ref_sizing is None:
                raise SpecError(f'{where}: uses_refs requires ref_sizing')
            if te.ref_sizing.mode == 'match_target' and not te.depends_on_resolution:
                raise SpecError(f"{where}: ref_sizing='match_target' requires depends_on_resolution=True, because "
                                'match-target references depend on the target size')
            if te.ref_sizing.mode == 'own_ar' and not te.ref_sizing.area:
                raise SpecError(f"{where}: RefSizing('own_ar') requires area")
    if not spec.ref_sizing_configurable:
        for d in (d for ds in datasets for d in ds.directories):
            if d.ref_sizing is not None:
                raise SpecError(f'{d.name()}: {spec.model_name} does not support the ref_sizing setting. Remove it: the '
                                'model determines the size of reference images')
