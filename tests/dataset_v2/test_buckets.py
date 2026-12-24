import math
import random

import pytest

from dataset_v2.buckets import (KIND_EXACT, KIND_FREE, Rounding, align_frames, choose_frame_bucket, enumerate_buckets,
                                frame_bucket_list, round_to_multiple, target_rules)
from dataset_v2.config import parse_dataset_config


def dcfg(tmp_path, **kw):
    (tmp_path / 'a').mkdir(exist_ok=True)
    return parse_dataset_config({**kw, 'directory': [{'path': 'a'}]}, base_dir=str(tmp_path)).directories[0]


def test_round_to_multiple():
    assert round_to_multiple(0, 16) == 16
    assert round_to_multiple(7, 16) == 16
    assert round_to_multiple(25, 16) == 32
    assert round_to_multiple(23, 16) == 16


def test_frame_alignment():
    assert align_frames(33, 4) == 33
    assert align_frames(34, 4) == 33
    assert align_frames(1, 4) == 1
    with pytest.warns(UserWarning, match='aligned'):
        assert frame_bucket_list([34, 68], 4) == (1, 33, 65)


def test_frame_alignment_with_remainder(tmp_path):
    # MiniMax H3: 5 + a multiple of 17 frames. Counts below the remainder become 1 (the image bucket).
    assert [align_frames(f, 17, 5) for f in (1, 4, 5, 21, 22, 38, 39)] == [1, 1, 5, 5, 22, 22, 39]
    with pytest.warns(UserWarning, match=r'aligned to \[1, 22, 56\] \(5 \+ a multiple of 17 frames\)'):
        assert frame_bucket_list([1, 34, 68], 17, 5) == (1, 22, 56)
    d = dcfg(tmp_path, resolutions=[64], frame_buckets=[1, 22, 39])
    (rule,) = target_rules(d, Rounding(32, 32, 17, 5))
    assert rule.fbs == (1, 22, 39)
    assert rule.assign(64, 64, 30, True).frames == 22
    assert rule.assign(64, 64, 21, True) == 'too_short'


def test_frame_bucket_choice():
    fbs = (1, 17, 33)
    assert choose_frame_bucket(1, False, fbs) == 1
    assert choose_frame_bucket(100, False, fbs) == 1
    assert choose_frame_bucket(40, True, fbs) == 33
    assert choose_frame_bucket(33, True, fbs) == 33
    assert choose_frame_bucket(20, True, fbs) == 17
    assert choose_frame_bucket(10, True, fbs) is None   # never bucket 1 for videos


def test_ar_mode(tmp_path):
    d = dcfg(tmp_path, resolutions=[512], min_ar=0.5, max_ar=2.0, num_ar_buckets=3, frame_buckets=[17])
    (rule,) = target_rules(d, Rounding(16, 16, 4))
    a = rule.assign(1000, 1000, 1, False)
    assert (a.kind, a.w, a.h, a.frames) == (KIND_EXACT, 512, 512, 1)
    a = rule.assign(2000, 1000, 1, False)
    assert a.shape == (round_to_multiple(math.sqrt(512 * 512 * 2), 16), round_to_multiple(512 * 512 / math.sqrt(512 * 512 * 2), 16), 1)
    a = rule.assign(1300, 1000, 1, False)   # closer to 1.0 than 2.0 in log space
    assert a.w == a.h == 512
    a = rule.assign(300, 1000, 1, False)
    assert a.w < a.h
    v = rule.assign(640, 640, 20, True)
    assert v.frames == 17
    assert rule.assign(640, 640, 10, True) == 'too_short'
    assert rule.key[0] == 'ar'
    assert len(enumerate_buckets(d, Rounding(16, 16, 4))) == 3 * 2


def test_free_mode(tmp_path):
    d = dcfg(tmp_path, resolutions=[512])
    (rule,) = target_rules(d, Rounding(16, 16))
    a = rule.assign(1234, 567, 1, False)
    assert a.kind == KIND_FREE and a.area == 512 * 512
    assert abs(a.w / a.h - 1234 / 567) < 0.1
    assert rule.key[0] == 'free'


@pytest.mark.parametrize('res', [512, 720, 1024])
def test_free_mode_ratio_limit(tmp_path, res):
    (rule,) = target_rules(dcfg(tmp_path, resolutions=[res]), Rounding(16, 16))

    def exceeds(w, h, limit=4.0):
        a = rule.assign(w, h, 1, False)
        return rule.exceeds_ratio(a.w, a.h, limit)
    # Never rejects an item within the limit, however its target size is rounded.
    for long_side in range(100, 401):
        assert not exceeds(long_side, 100) and not exceeds(100, long_side), long_side
    assert exceeds(500, 100) and exceeds(100, 500)
    assert not exceeds(5000, 100, math.inf)


def test_sized_mode(tmp_path):
    d = dcfg(tmp_path, size_buckets=[[512, 512, 1], [768, 384, 1], [512, 512, 33], [768, 384, 17]])
    (rule,) = target_rules(d, Rounding(16, 16, 4))
    assert rule.assign(1000, 1000, 1, False).shape == (512, 512, 1)
    assert rule.assign(2000, 1000, 1, False).shape == (768, 384, 1)
    assert rule.assign(1000, 1000, 40, True).shape == (512, 512, 33)
    # wide video that is too short for the wide 17-frame bucket? (it's long enough here)
    assert rule.assign(2000, 1000, 20, True).shape == (768, 384, 17)
    # square video with 20 frames: 33 too long, falls back to AR-ranked next candidate with frames <= 20
    assert rule.assign(1000, 1000, 20, True).shape == (768, 384, 17)
    assert rule.assign(1000, 1000, 5, True) == 'too_short'


def test_multi_res_rules(tmp_path):
    d = dcfg(tmp_path, resolutions=[256, 512])
    rules = target_rules(d, Rounding(8, 8))
    assert [r.area for r in rules] == [256 * 256, 512 * 512]
    assert rules[0].key != rules[1].key


@pytest.mark.parametrize('mode', ['ar', 'free'])
def test_area_within_tolerance(tmp_path, mode):
    kw = dict(resolutions=[384, 512, 1024])
    if mode == 'ar':
        kw.update(min_ar=0.25, max_ar=4.0, num_ar_buckets=13)
    d = dcfg(tmp_path, **kw)
    rnd = random.Random(0)
    for rule in target_rules(d, Rounding(16, 16)):
        for _ in range(300):
            w, h = rnd.randint(64, 4000), rnd.randint(64, 4000)
            if not 0.25 <= w / h <= 4:
                continue
            a = rule.assign(w, h, 1, False)
            A = rule.area
            # each side is within m/2 of the exact value
            ar = (a.w / a.h)
            exact_w = math.sqrt(A * ar)
            assert abs(a.w * a.h - A) <= 8 * (exact_w + A / exact_w) + 64 + 1
            assert a.w % 16 == 0 and a.h % 16 == 0
