"""Generate the dataset_v2 test data (design §14.1). Usable as a script or from the pytest fixture.

Every image shows its size, AR and filename. Every video frame shows its index and size; in addition, a block in the
center of each frame is filled with gray level FRAME_LEVEL_STEP * index, which survives center crops and resizes, so
tests can recover the frame index robustly (no OCR).
"""
import io
import json
import math
import os
import sys
import tarfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FRAME_LEVEL_STEP = 3


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_image(w, h, label, color=(70, 120, 200), mode='RGB'):
    img = Image.new(mode, (w, h), color + ((255,) if mode == 'RGBA' else ()))
    d = ImageDraw.Draw(img)
    fs = max(8, min(w, h) // 8)
    d.text((4, 4), f'{w}x{h} AR {w / h:.2f}', fill=(255, 255, 255), font=_font(fs))
    d.text((4, 8 + fs), label, fill=(255, 255, 0), font=_font(max(8, fs // 2)))
    return img


def save_image(path, w, h, color=(70, 120, 200), fmt=None, rgba=False, exif_orientation=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = render_image(w, h, os.path.basename(path), color, 'RGBA' if rgba else 'RGB')
    if rgba:
        a = np.array(img)
        a[: h // 3, :, 3] = 0  # transparent band at the top
        img = Image.fromarray(a, 'RGBA')
    kw = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kw['exif'] = exif
    img.save(path, format=fmt, **kw)
    return path


def image_bytes(w, h, fmt='JPEG', label='x', color=(70, 120, 200)):
    b = io.BytesIO()
    render_image(w, h, label, color).save(b, format=fmt)
    return b.getvalue()


def video_frame(w, h, i):
    img = render_image(w, h, f'frame {i}', color=(40, 40, 40))
    a = np.array(img)
    level = min(255, FRAME_LEVEL_STEP * i)
    a[h * 3 // 8: h * 5 // 8, w * 3 // 8: w * 5 // 8, :] = level
    return a


def frame_index_of(frame_u8_hwc_or_chw) -> int:
    """Recover the frame index from a decoded/resized frame (uint8 [3,H,W] or [H,W,3])."""
    a = np.asarray(frame_u8_hwc_or_chw)
    if a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    h, w = a.shape[:2]
    block = a[h * 15 // 32: h * 17 // 32, w * 15 // 32: w * 17 // 32].astype(np.float64)
    return int(round(np.median(block) / FRAME_LEVEL_STEP))


def write_video(path, w, h, fps, nframes, audio_rate=None, codec='libx264', fmt=None, rotation=None):
    import av
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with av.open(path, 'w', format=fmt) as c:
        vs = c.add_stream(codec, rate=fps)
        vs.width, vs.height = w, h
        vs.pix_fmt = 'yuv420p'
        if rotation:
            vs.set_display_rotation(rotation)   # phone-style rotation metadata
        if codec == 'libx264':
            vs.options = {'crf': '10', 'preset': 'ultrafast'}
        a_s = None
        if audio_rate:
            a_s = c.add_stream('aac', rate=audio_rate)
            a_s.layout = 'stereo'
        for i in range(nframes):
            fr = av.VideoFrame.from_ndarray(video_frame(w, h, i), format='rgb24')
            for p in vs.encode(fr):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        if a_s is not None:
            total = int(nframes / fps * audio_rate)
            t = np.arange(total) / audio_rate
            wave = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            data = np.stack([wave, wave])
            pts = 0
            for s in range(0, total, 1024):
                chunk = np.ascontiguousarray(data[:, s:s + 1024])
                af = av.AudioFrame.from_ndarray(chunk, format='fltp', layout='stereo')
                af.sample_rate = audio_rate
                af.pts = pts
                pts += chunk.shape[1]
                for p in a_s.encode(af):
                    c.mux(p)
            for p in a_s.encode():
                c.mux(p)
    return path


def _txt(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def _tar_add(tf, name, data: bytes, mtime=1_700_000_000):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    ti.mtime = mtime
    tf.addfile(ti, io.BytesIO(data))


def make_images(root):
    d = os.path.join(root, 'images')
    save_image(f'{d}/sq_512.jpg', 512, 512)
    _txt(f'{d}/sq_512.txt', 'a square image, blue')
    save_image(f'{d}/wide_768x512.png', 768, 512, rgba=True)
    _txt(f'{d}/wide_768x512.txt', 'a wide image, transparent band')
    save_image(f'{d}/tall_512x768.webp', 512, 768, color=(200, 80, 80))
    _txt(f'{d}/tall_512x768.txt', 'tag1, tag2, tag3, tag4')
    save_image(f'{d}/sub/pano_1024x256.jpg', 1024, 256, color=(80, 200, 80))
    _txt(f'{d}/sub/pano_1024x256.txt', 'panorama')
    save_image(f'{d}/sub/deeper/t_300x700.png', 300, 700)
    _txt(f'{d}/sub/deeper/t_300x700.txt', '  narrow tall  \n')
    save_image(f'{d}/tiny_64x64.jpg', 64, 64)                 # no caption
    save_image(f'{d}/empty_cap.jpg', 256, 256)
    _txt(f'{d}/empty_cap.txt', '')                           # empty caption
    save_image(f'{d}/exif_rot.jpg', 400, 300, exif_orientation=6)   # displays as 300x400
    _txt(f'{d}/exif_rot.txt', 'rotated by exif')
    save_image(f'{d}/.hidden/h.jpg', 64, 64)
    _txt(f'{d}/.hidden/h.txt', 'hidden')
    with open(f'{d}/broken.jpg', 'wb') as f:
        f.write(b'\xff\xd8\xff\xe0 this is not really a jpeg' + os.urandom(64))
    _txt(f'{d}/broken.txt', 'broken image')
    _txt(f'{d}/notes.md', 'ignored')
    os.makedirs(f'{d}/shards', exist_ok=True)
    with tarfile.open(f'{d}/shards/0001.tar', 'w') as tf:
        _tar_add(tf, 'x/a.jpg', image_bytes(320, 240, label='tar a'))
        _tar_add(tf, 'x/a.txt', b'tar image a')
        _tar_add(tf, 'b.png', image_bytes(240, 320, 'PNG', label='tar b'))
        _tar_add(tf, 'b.txt', b'tar image b')
        _tar_add(tf, 'c.webp', image_bytes(200, 200, 'WEBP', label='tar c'))   # no caption
    return d


def make_targz(root):
    d = os.path.join(root, 'targz')
    os.makedirs(d, exist_ok=True)
    with tarfile.open(f'{d}/x.tar.gz', 'w:gz') as tf:
        _tar_add(tf, 'a.jpg', image_bytes(64, 64))
    save_image(f'{d}/ok.jpg', 64, 64)
    return d


def make_masks(root):
    d = os.path.join(root, 'masks')
    os.makedirs(d, exist_ok=True)
    m = np.zeros((512, 512, 3), np.uint8)
    m[:, :256, 0] = 255
    Image.fromarray(m).save(f'{d}/sq_512.png')
    Image.fromarray(np.full((100, 100, 3), 255, np.uint8)).save(f'{d}/wide_768x512.png')   # wrong size
    os.makedirs(f'{d}/sub', exist_ok=True)
    m3 = np.zeros((700, 300, 3), np.uint8)
    m3[350:, :, 0] = 255
    Image.fromarray(m3).save(f'{d}/sub/deeper/t_300x700.png') if os.path.isdir(f'{d}/sub/deeper') else None
    os.makedirs(f'{d}/sub/deeper', exist_ok=True)
    Image.fromarray(m3).save(f'{d}/sub/deeper/t_300x700.png')
    return d


def make_edit(root):
    d = os.path.join(root, 'edit')
    for n, (w, h) in {'e1': (512, 512), 'e2': (640, 384)}.items():
        save_image(f'{d}/target/{n}.jpg', w, h, color=(10, 10, 200))
        _txt(f'{d}/target/{n}.txt', f'edit target {n}')
        save_image(f'{d}/ctrl1/{n}.png', h, w, color=(200, 10, 10))
        save_image(f'{d}/ctrl2/{n}.jpg', 300, 300, color=(10, 200, 10))
    os.makedirs(f'{d}/ctrl_missing', exist_ok=True)
    save_image(f'{d}/ctrl_missing/e1.png', 64, 64)
    return d


def make_metadata(root):
    d = os.path.join(root, 'meta')
    for i, (w, h) in enumerate([(512, 512), (640, 384), (384, 640)]):
        save_image(f'{d}/files/m{i}.jpg', w, h)
    _txt(f'{d}/files/m2.txt', 'sidecar caption m2')
    save_image(f'{d}/refs/r0.png', 256, 256)
    save_image(f'{d}/refs/r1.png', 300, 200)
    with tarfile.open(f'{d}/files/t.tar', 'w') as tf:
        _tar_add(tf, 'm3.jpg', image_bytes(320, 320, label='meta tar'))
    rows = [
        {'file': 'files/m0.jpg', 'caption': ['first caption', 'second caption'], 'weight': 2.0,
         'refs': ['refs/r0.png'], 'width': 512, 'height': 512, 'score': 0.5, 'source': 'web'},
        {'file': 'files/m1.jpg', 'caption': 'single caption', 'weight': 1.0, 'refs': ['refs/r0.png', 'refs/r1.png'],
         'score': 0.9, 'source': 'cam'},
        {'file': 'files/m2.jpg', 'caption': None, 'refs': [], 'score': 0.1, 'source': 'web'},
        {'file': 'files/t.tar/m3.jpg', 'caption': 'in a tar', 'refs': [], 'score': 0.3, 'source': 'tar'},
        {'file': 'files/missing.jpg', 'caption': 'gone', 'refs': [], 'score': 0.0, 'source': 'x'},
    ]
    with open(f'{d}/metadata.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    import pyarrow as pa
    import pyarrow.parquet as pq
    prow = [dict(r) for r in rows]
    for r in prow:
        if isinstance(r.get('caption'), str):
            r['caption'] = [r['caption']]
        r.setdefault('width', None)
        r.setdefault('height', None)
        r.setdefault('weight', None)
    pq.write_table(pa.Table.from_pylist(prow), f'{d}/metadata.parquet')
    return d


def make_videos(root):
    d = os.path.join(root, 'videos')
    write_video(f'{d}/v24_40.mp4', 320, 240, 24, 40, audio_rate=44100)
    _txt(f'{d}/v24_40.txt', 'video 24fps 40 frames with audio')
    write_video(f'{d}/v30_80.mp4', 256, 256, 30, 80, audio_rate=48000)
    _txt(f'{d}/v30_80.txt', 'video 30fps 80 frames with audio')
    write_video(f'{d}/v24_10.mp4', 320, 240, 24, 10)
    write_video(f'{d}/v_rot.mp4', 320, 240, 24, 40, rotation=90)   # displays as 240x320
    _txt(f'{d}/v_rot.txt', 'rotated video')
    _txt(f'{d}/v24_10.txt', 'short video')
    write_video(f'{d}/v_mkv.mkv', 240, 320, 24, 40, codec='ffv1', fmt='matroska')
    _txt(f'{d}/v_mkv.txt', 'mkv video')
    with open(f'{d}/v24_40.mp4', 'rb') as f:
        data = f.read()
    with open(f'{d}/broken.mp4', 'wb') as f:
        f.write(data[: len(data) // 3])
    _txt(f'{d}/broken.txt', 'truncated video')
    save_image(f'{d}/still.jpg', 320, 240)
    _txt(f'{d}/still.txt', 'an image among videos')
    with tarfile.open(f'{d}/vt.tar', 'w') as tf:
        with open(f'{d}/v24_40.mp4', 'rb') as f:
            _tar_add(tf, 'tv.mp4', f.read())
        _tar_add(tf, 'tv.txt', b'video in a tar')
    return d


def make_all(root, video=True):
    os.makedirs(root, exist_ok=True)
    out = {
        'images': make_images(root), 'targz': make_targz(root), 'masks': make_masks(root),
        'edit': make_edit(root), 'meta': make_metadata(root),
    }
    if video:
        out['videos'] = make_videos(root)
    return out


if __name__ == '__main__':
    print(make_all(sys.argv[1]))
