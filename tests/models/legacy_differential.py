"""Model-agnostic helpers for the differential tests: dataset_v2 preprocessing and encoding against the legacy dataset
code. Temporary: delete with the legacy code (DATASET_V2_MIGRATION.md phase 3)."""

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from dataset_v2.media import SourceMedia
from dataset_v2.spec import TextEncodeBatch


class _FileReader:
    """The part of dataset_v2.scan.SourceReader that SourceMedia uses, for plain files."""

    def read_item(self, row):
        return open(row.path, 'rb').read()

    def read_path(self, path):
        return open(path, 'rb').read()


def _write_test_images(tmp_path):
    """Two images whose aspect ratios differ from the target (so they are cropped and resized), one RGBA (composited
    on white), and a mask for the first. No EXIF rotation: dataset_v2 handles it differently on purpose."""
    rng = np.random.default_rng(0)
    rgb = tmp_path / 'rgb.png'
    Image.fromarray(rng.integers(0, 256, (70, 100, 3), dtype=np.uint8)).save(rgb)
    rgba = tmp_path / 'rgba.png'
    Image.fromarray(rng.integers(0, 256, (90, 60, 4), dtype=np.uint8), mode='RGBA').save(rgba)
    mask = tmp_path / 'rgb_mask.png'
    mask_pixels = np.full((70, 100), 255, dtype=np.uint8)
    mask_pixels[:, :37] = 0
    mask_pixels[:10] = 128
    Image.fromarray(mask_pixels, mode='L').save(mask)
    return [(rgb, mask), (rgba, None)]


def preprocess_legacy_and_v2(model, tmp_path, target):
    """Preprocess the same two images (one with a mask) to target = (w, h, frames) with the legacy code and with
    dataset_v2, and check that pixels and masks agree. Returns (legacy, v2), each with .pixels and .masks:
    legacy pixels as the legacy VAE function gets them (float in [0, 1], stacked), v2 pixels as the spec's
    encode_latents gets them (uint8 [B, 3, 1, H, W])."""
    images = _write_test_images(tmp_path)

    # Legacy: PreprocessMediaFile (float pixels in [0, 1], float16 mask).
    preprocess = model.get_preprocess_media_file_fn()
    legacy_items = [preprocess((None, str(path)), mask_path and str(mask_path), size_bucket=target)[0] for path, mask_path in images]
    legacy = SimpleNamespace(pixels=torch.stack([pixels for pixels, _, _ in legacy_items]),
                             masks=[mask for _, _, mask in legacy_items])

    # dataset_v2: media preprocessing (uint8 pixels and mask).
    v2_pixels, v2_masks = [], []
    for path, mask_path in images:
        row = SimpleNamespace(path=str(path), media_type=0, mask=mask_path and str(mask_path), refs=[])
        media = SourceMedia(row, _FileReader())
        v2_pixels.append(media.render(target)[0])
        v2_masks.append(media.mask(target[:2]))
    v2 = SimpleNamespace(pixels=torch.stack(v2_pixels), masks=v2_masks)

    # ToTensor() of a uint8 image is exactly x / 255. Image models got [3, H, W] from the legacy code, video-capable
    # ones [3, F, H, W].
    assert torch.equal(v2.pixels.float().reshape(legacy.pixels.shape) / 255, legacy.pixels)
    assert torch.allclose(v2.masks[0].float() / 255, legacy.masks[0].float(), atol=1e-3)   # legacy stored float16
    assert v2.masks[1] is None and legacy.masks[1] is None
    return legacy, v2


@torch.no_grad()
def check_text_encoder_matches_legacy(te_spec, captions, legacy_out):
    """The spec's text encoder gives exactly what the legacy text encoder function gave (legacy_out)."""
    te_spec.load('cuda')
    v2_out = te_spec.encode(TextEncodeBatch(captions, [False] * len(captions)))
    assert set(v2_out) == set(legacy_out)
    for key in legacy_out:
        assert torch.equal(v2_out[key].cpu(), legacy_out[key].cpu()), key
