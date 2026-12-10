import io
import os

import numpy as np
import pytest
import torch
from PIL import Image

import make_testdata
from dataset_v2.config import parse_dataset_config
from dataset_v2.media import SkipItem, SourceMedia, describe_error, preprocess_item, resample_audio
from dataset_v2.scan import SourceReader, ensure_manifest
from dataset_v2.spec import RefSizing
from dataset_v2.storage import LocalStorage
from fake_specs import make_spec


def manifest(base, **d):
    cfg = parse_dataset_config({'resolutions': [256], 'directory': [d]}, base_dir=str(base)).directories[0]
    m = ensure_manifest(cfg, threads=4)
    return cfg, {r.path: r for r in m.rows()}, SourceReader(cfg.path, LocalStorage())


def test_image_probe_and_render(testdata, tmp_path):
    cfg, rows, reader = manifest(testdata, path='images')
    spec = make_spec(str(tmp_path / 'log'))
    sm = SourceMedia(rows['exif_rot.jpg'], reader)
    p = sm.probe()
    assert (p.w, p.h, p.frames, p.is_video) == (300, 400, 1, False)
    mt = preprocess_item(rows['exif_rot.jpg'], (48, 64, 1), spec, reader)
    assert mt.pixels.shape == (3, 1, 64, 48) and mt.pixels.dtype == torch.uint8
    assert mt.audio is None and mt.mask is None and mt.refs == []
    # RGBA composited on white: top band of wide_768x512.png is transparent
    mt = preprocess_item(rows['wide_768x512.png'], (96, 64, 1), spec, reader)
    assert (mt.pixels[:, 0, :5, 40:] == 255).all()
    # tar member
    mt = preprocess_item(rows['shards/0001.tar/x/a.jpg'], (64, 48, 1), spec, reader)
    assert mt.pixels.shape == (3, 1, 48, 64)


def test_broken_image(testdata):
    cfg, rows, reader = manifest(testdata, path='images')
    with pytest.raises(Exception) as ei:
        SourceMedia(rows['broken.jpg'], reader).probe()
    assert describe_error(ei.value).startswith('decode_error: ')


def test_animated_webp_skipped(testdata):
    d = testdata / 'anim'
    d.mkdir()
    frames = [make_testdata.render_image(64, 64, str(i), color=(i * 40, 0, 0)) for i in range(3)]
    frames[0].save(d / 'a.webp', save_all=True, append_images=frames[1:], duration=100)
    cfg, rows, reader = manifest(testdata, path='anim')
    with pytest.raises(SkipItem, match='animated_webp'):
        SourceMedia(rows['a.webp'], reader).probe()


def test_masks(testdata, tmp_path):
    cfg, rows, reader = manifest(testdata, path='images', mask_path='masks')
    spec = make_spec(str(tmp_path / 'log'))
    mt = preprocess_item(rows['sq_512.jpg'], (64, 64, 1), spec, reader)
    assert mt.mask.shape == (64, 64) and mt.mask.dtype == torch.uint8
    assert mt.mask[:, :30].min() == 255 and mt.mask[:, 34:].max() == 0
    with pytest.raises(SkipItem, match='mask_size_mismatch'):
        preprocess_item(rows['wide_768x512.png'], (96, 64, 1), spec, reader)


def test_refs(testdata, tmp_path):
    cfg, rows, reader = manifest(testdata, path='edit/target', control_path=['edit/ctrl1', 'edit/ctrl2'])
    spec = make_spec(str(tmp_path / 'log'))
    mt = preprocess_item(rows['e2.jpg'], (80, 48, 1), spec, reader)
    assert [tuple(r.shape) for r in mt.refs] == [(3, 1, 48, 80), (3, 1, 48, 80)]
    sm = SourceMedia(rows['e2.jpg'], reader)
    refs = sm.refs(RefSizing('own_ar', 64 * 64), (80, 48), 16, 16)
    # ctrl1/e2 is 384x640 (portrait), ctrl2/e2 is 300x300
    assert tuple(refs[0].shape[-2:]) == (80, 48) and tuple(refs[1].shape[-2:]) == (64, 64)


def test_resample_audio():
    w = torch.sin(torch.arange(48000) / 48000 * 2 * torch.pi * 440).repeat(2, 1).float()
    r = resample_audio(w, 48000, 16000)
    assert r.shape[0] == 2 and abs(r.shape[1] - 16000) <= 32


@pytest.mark.video
class TestVideo:
    def spec(self, tmp_path, framerate=24.0, audio=True):
        s = make_spec(str(tmp_path / 'log'), video=True, audio=audio)
        s.framerate = framerate
        return s

    def test_probe(self, testdata):
        cfg, rows, reader = manifest(testdata, path='videos')
        p = SourceMedia(rows['v24_40.mp4'], reader, 24.0).probe()
        assert (p.w, p.h, p.frames, p.src_frames, p.is_video) == (320, 240, 40, 40, True)
        assert SourceMedia(rows['v24_40.mp4'], reader, 12.0).probe().frames == 20
        assert SourceMedia(rows['v30_80.mp4'], reader, 24.0).probe().frames == 64
        # mkv: container reports 0 frames → full decode fallback
        assert SourceMedia(rows['v_mkv.mkv'], reader, 24.0).probe().frames == 40
        # tar member
        assert SourceMedia(rows['vt.tar/tv.mp4'], reader, 24.0).probe().frames == 40
        # rotation metadata: the probe reports the displayed (rotated) size
        p = SourceMedia(rows['v_rot.mp4'], reader, 24.0).probe()
        assert (p.w, p.h, p.frames) == (240, 320, 40)
        with pytest.raises(SkipItem, match='video_unsupported'):
            SourceMedia(rows['v24_40.mp4'], reader, None).probe()

    @pytest.mark.parametrize('path,fr,fb,mode', [
        ('v24_40.mp4', 24.0, 17, 'single_beginning'),
        ('v24_40.mp4', 24.0, 17, 'single_middle'),
        ('v30_80.mp4', 24.0, 33, 'single_middle'),
        ('v30_80.mp4', 24.0, 33, 'single_beginning'),
        ('v24_40.mp4', 12.0, 9, 'single_middle'),
        ('v24_10.mp4', 30.0, 9, 'single_beginning'),
        ('v_mkv.mkv', 24.0, 17, 'single_middle'),
        ('v_rot.mp4', 24.0, 17, 'single_middle'),
    ])
    def test_clip_windows(self, testdata, tmp_path, path, fr, fb, mode):
        cfg, rows, reader = manifest(testdata, path='videos')
        spec = self.spec(tmp_path, fr)
        sm = SourceMedia(rows[path], reader, fr, spec.audio_sample_rate)
        p = sm.probe()
        # Legacy semantics: framerate conversion over the whole video, then cut.
        idx = torch.linspace(0, p.src_frames - 1, p.frames).to(torch.int32)
        start = 0 if mode == 'single_beginning' else int((p.frames - fb) / 2)
        expected = idx[start:start + fb].tolist()
        w, h = (64, 48) if p.w > p.h else ((48, 64) if p.w < p.h else (64, 64))
        mt = preprocess_item(rows[path], (w, h, fb), spec, reader, clip_mode=mode, media=sm)
        assert mt.pixels.shape == (3, fb, h, w)
        got = [make_testdata.frame_index_of(mt.pixels[:, i].numpy()) for i in range(fb)]
        assert got == expected
        if path in ('v24_40.mp4', 'v30_80.mp4'):
            assert mt.audio is not None and mt.audio.shape == (2, int(fb / fr * spec.audio_sample_rate))
        else:
            assert mt.audio is None

    def test_too_short_and_broken(self, testdata, tmp_path):
        cfg, rows, reader = manifest(testdata, path='videos')
        sm = SourceMedia(rows['v24_10.mp4'], reader, 24.0)
        with pytest.raises(SkipItem, match='too_short'):
            sm.clip(17, 'single_beginning')
        with pytest.raises(Exception) as ei:
            sm = SourceMedia(rows['broken.mp4'], reader, 24.0)
            sm.probe()
            sm.clip(17, 'single_beginning')
        assert describe_error(ei.value)
