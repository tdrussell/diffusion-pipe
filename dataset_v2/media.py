"""Decode, probe, crop+resize, framerate, audio, masks, refs (design §8).

`SourceMedia` decodes an item once and renders it at any number of targets. `preprocess_item` is the single entry point
used by both caching and pixel-space training (it is `SourceMedia(...).render(target)`), so pixel-space models see
exactly what a VAE model would have encoded.
"""
import io
import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, ImageOps

from .buckets import round_to_multiple
from .scan import MEDIA_VIDEO, ManifestRow, SourceReader, ext_of
from .spec import RefSizing

_COMFY = None
_ORIENT_SWAP = {5, 6, 7, 8}


class SkipItem(Exception):
    """Raised for items that are skipped (not fatal). str(e) is the reason."""


def import_comfy_video():
    """Lazy import of ComfyUI's VideoFromFile (only video paths pay for it)."""
    global _COMFY
    if _COMFY is None:
        from utils.submodules import add_submodule_path
        add_submodule_path('ComfyUI')
        from comfy_api.latest import InputImpl
        _COMFY = InputImpl.VideoFromFile
    return _COMFY


# ---------------------------------------------------------------- images

def open_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def probe_image(img: Image.Image) -> tuple[int, int]:
    """Size after EXIF orientation, from the header only."""
    w, h = img.size
    try:
        o = img.getexif().get(0x0112)
    except Exception:
        o = None
    if o in _ORIENT_SWAP:
        w, h = h, w
    return w, h


def convert_crop_and_resize(img: Image.Image, wh) -> Image.Image:
    if img.mode not in ('RGB', 'RGBA') and 'transparency' in img.info:
        img = img.convert('RGBA')
    if img.mode in ('LA', 'PA'):
        img = img.convert('RGBA')
    if img.mode == 'RGBA':
        canvas = Image.new('RGBA', img.size, (255, 255, 255))
        canvas.alpha_composite(img)
        img = canvas.convert('RGB')
    else:
        img = img.convert('RGB')
    return ImageOps.fit(img, tuple(wh))


def pil_to_u8(img: Image.Image) -> torch.Tensor:
    """RGB PIL → uint8 [3, H, W]."""
    a = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()


def decode_image_full(data: bytes) -> Image.Image:
    img = open_image(data)
    if getattr(img, 'is_animated', False) and getattr(img, 'n_frames', 1) > 1 and (img.format or '').upper() == 'WEBP':
        raise SkipItem('animated_webp')
    img = ImageOps.exif_transpose(img)
    img.load()
    return img


def ref_target_size(ref_w: int, ref_h: int, sizing: RefSizing, target_wh, round_w: int, round_h: int):
    if sizing.mode == 'match_target':
        return tuple(target_wh)
    if sizing.round is not None:
        round_w = round_h = sizing.round
    A = sizing.area or target_wh[0] * target_wh[1]
    s = math.sqrt(A * ref_w / ref_h)
    return round_to_multiple(s, round_w), round_to_multiple(A / s, round_h)


# ---------------------------------------------------------------- audio

def resample_audio(wave: torch.Tensor, src_rate: int, dst_rate: int) -> torch.Tensor:
    """float32 [C, S] → [C, S'] at dst_rate, using PyAV's resampler."""
    if src_rate == dst_rate:
        return wave
    import av
    c = wave.shape[0]
    layouts = {1: 'mono', 2: 'stereo'}
    if c not in layouts:
        # Downmix exotic layouts to stereo-compatible processing per channel.
        return torch.stack([resample_audio(wave[i:i + 1], src_rate, dst_rate)[0] for i in range(c)])
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(wave.float().numpy()), format='fltp', layout=layouts[c])
    frame.sample_rate = src_rate
    rs = av.AudioResampler(format='fltp', layout=layouts[c], rate=dst_rate)
    out = rs.resample(frame) + rs.resample(None)
    if not out:
        return torch.zeros(c, 0)
    return torch.from_numpy(np.concatenate([f.to_ndarray() for f in out], axis=1)).float()


# ---------------------------------------------------------------- source media

@dataclass
class Probe:
    w: int
    h: int
    frames: int          # after framerate conversion (1 for images)
    is_video: bool
    src_frames: int = 1
    src_fps: float = 0.0


@dataclass
class MediaTensors:
    pixels: torch.Tensor | None          # uint8 [3, F, H, W]
    audio: torch.Tensor | None           # float32 [C, S]
    mask: torch.Tensor | None            # uint8 [H, W]
    refs: list = field(default_factory=list)   # uint8 [3, 1, h, w] each


warned_audio_pad = [0]


class SourceMedia:
    """One item's source media, decoded lazily and at most once per clip window."""

    def __init__(self, row: ManifestRow, reader: SourceReader, framerate: float | None = None,
                 audio_sample_rate: int | None = None):
        self.row = row
        self.reader = reader
        self.framerate = framerate
        self.audio_sample_rate = audio_sample_rate
        self._data = None
        self._img = None
        self._probe = None
        self._clips = {}
        self._mask_img = None

    @property
    def is_video(self):
        return self.row.media_type == MEDIA_VIDEO

    def data(self) -> bytes:
        if self._data is None:
            self._data = self.reader.read_item(self.row)
        return self._data

    def _video(self, **kw):
        VideoFromFile = import_comfy_video()
        return VideoFromFile(io.BytesIO(self.data()), **kw)

    # ---- probe
    def probe(self) -> Probe:
        if self._probe is not None:
            return self._probe
        if not self.is_video:
            img = open_image(self.data())
            if getattr(img, 'is_animated', False) and getattr(img, 'n_frames', 1) > 1 and (img.format or '').upper() == 'WEBP':
                raise SkipItem('animated_webp')
            w, h = probe_image(img)
            self._probe = Probe(w, h, 1, False)
            return self._probe
        if not self.framerate:
            raise SkipItem('video_unsupported')
        import av
        with av.open(io.BytesIO(self.data()), mode='r') as c:
            if not c.streams.video:
                raise SkipItem('decode_error: ValueError: no video stream')
            vs = c.streams.video[0]
            w, h = vs.width, vs.height
            fps = float(vs.average_rate) if vs.average_rate else 0.0
            n = int(vs.frames or 0)
            full_count = ext_of(self.row.path) == '.mkv' or n <= 0
            frames = c.decode(vs)
            first = next(frames, None)
            # Rotation metadata (phone videos): decoding applies it, so the probe must report the rotated size.
            if first is not None and first.rotation and int(round(first.rotation / 90)) % 2:
                w, h = h, w
            if full_count:
                n = (first is not None) + sum(1 for _ in frames)   # full decode fallback
        if fps <= 0 or n <= 0:
            raise SkipItem('decode_error: ValueError: cannot determine frame count/rate')
        self._probe = Probe(w, h, int(n * self.framerate / fps), True, n, fps)
        return self._probe

    def probe_from_hints(self) -> Probe | None:
        r = self.row
        if self.is_video:
            if None in (r.hint_width, r.hint_height, r.hint_frames, r.hint_fps) or not self.framerate:
                return None
            self._probe = Probe(r.hint_width, r.hint_height, int(r.hint_frames * self.framerate / r.hint_fps), True,
                                r.hint_frames, r.hint_fps)
            return self._probe
        if None in (r.hint_width, r.hint_height):
            return None
        self._probe = Probe(r.hint_width, r.hint_height, 1, False)
        return self._probe

    # ---- decode
    def image(self) -> Image.Image:
        if self._img is None:
            self._img = decode_image_full(self.data())
        return self._img

    def clip(self, fb: int, clip_mode: str):
        """Video: (list of HWC uint8 frames, audio [C,S] or None) for a clip of fb frames at the target framerate."""
        key = (fb, clip_mode)
        if key in self._clips:
            return self._clips[key]
        p = self.probe()
        n_conv = int(p.src_frames * self.framerate / p.src_fps)
        if n_conv < fb:
            raise SkipItem('too_short')
        start = 0 if clip_mode == 'single_beginning' else int((n_conv - fb) / 2)
        src_idx = torch.linspace(0, p.src_frames - 1, n_conv).to(torch.int32)[start:start + fb].tolist()
        first, last = src_idx[0], src_idx[-1]
        clip_start = first / p.src_fps
        win_start = max(0.0, (first - 0.5) / p.src_fps)
        win_dur = max((last - first + 1) / p.src_fps, fb / self.framerate) + 1.0 / p.src_fps
        comps = self._video(start_time=win_start, duration=win_dur).get_components()
        images = comps.images
        base = first if win_start > 0 else 0
        local = [i - base for i in src_idx]
        if images.shape[0] == 0 or local[-1] >= images.shape[0]:
            # Windowed decode came up short (VFR or odd timestamps): decode everything.
            comps = self._video().get_components()
            images = comps.images
            local = src_idx
            clip_start, win_start = first / p.src_fps, 0.0
            if local[-1] >= images.shape[0]:
                raise SkipItem(f'decode_error: ValueError: decoded {images.shape[0]} frames, expected {p.src_frames}')
        frames = [(images[i].clamp(0, 1) * 255).round().to(torch.uint8).numpy() for i in local]
        audio = None
        if self.audio_sample_rate and comps.audio is not None:
            wave = comps.audio['waveform'][0].float()
            wave = resample_audio(wave, int(comps.audio['sample_rate']), self.audio_sample_rate)
            off = max(0, int(round((clip_start - win_start) * self.audio_sample_rate)))
            need = int(fb / self.framerate * self.audio_sample_rate)
            audio = wave[:, off:off + need]
            if audio.shape[1] < need:
                warned_audio_pad[0] += 1
                audio = torch.nn.functional.pad(audio, (0, need - audio.shape[1]))
        self._clips = {key: (frames, audio)}   # keep only the latest clip in memory
        return frames, audio

    def render(self, target, clip_mode: str = 'single_beginning') -> tuple[torch.Tensor, torch.Tensor | None]:
        """pixels uint8 [3, F, H, W] (and audio) at target (w, h, frames)."""
        w, h, fb = target
        if not self.is_video:
            px = pil_to_u8(convert_crop_and_resize(self.image(), (w, h))).unsqueeze(1)
            return px, None
        frames, audio = self.clip(fb, clip_mode)
        out = torch.empty((3, fb, h, w), dtype=torch.uint8)
        for i, f in enumerate(frames):
            out[:, i] = pil_to_u8(convert_crop_and_resize(Image.fromarray(f), (w, h)))
        return out, audio

    def mask(self, target_wh) -> torch.Tensor | None:
        if not self.row.mask:
            return None
        if self._mask_img is None:
            m = decode_image_full(self.reader.read_path(self.row.mask)).convert('RGB')
            p = self.probe()
            if (m.width, m.height) != (p.w, p.h):
                raise SkipItem(f'mask_size_mismatch: mask {self.row.mask} is {m.width}x{m.height}, '
                               f'item is {p.w}x{p.h}')
            self._mask_img = m
        fitted = ImageOps.fit(self._mask_img, tuple(target_wh))
        return torch.from_numpy(np.asarray(fitted, dtype=np.uint8)[:, :, 0].copy())

    def refs(self, sizing: RefSizing, target_wh, round_w: int, round_h: int) -> list:
        out = []
        for rp in self.row.refs:
            img = decode_image_full(self.reader.read_path(rp))
            sz = ref_target_size(img.width, img.height, sizing, target_wh, round_w, round_h)
            out.append(pil_to_u8(convert_crop_and_resize(img, sz)).unsqueeze(1))
        return out


def preprocess_item(row: ManifestRow, target, spec, reader: SourceReader, clip_mode: str = 'single_beginning',
                    with_refs: bool = True, with_mask: bool = True, media: SourceMedia | None = None,
                    ref_sizing: RefSizing | None = None) -> MediaTensors:
    """The single preprocessing function for caching and pixel-space training. target = (w, h, frames).
    ref_sizing: the directory's setting, None for the spec's."""
    m = media or SourceMedia(row, reader, spec.framerate, spec.audio_sample_rate)
    pixels, audio = m.render(target, clip_mode)
    mask = m.mask(target[:2]) if with_mask else None
    refs = m.refs(ref_sizing or spec.ref_sizing, target[:2], spec.round_w, spec.round_h) if with_refs else []
    return MediaTensors(pixels, audio, mask, refs)


def describe_error(e: BaseException) -> str:
    if isinstance(e, SkipItem):
        return str(e)
    return f'decode_error: {type(e).__name__}: {e}'
