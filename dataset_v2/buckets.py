"""Bucket enumeration and assignment (design §8.2). Pure functions."""
import math
import warnings
from dataclasses import dataclass

from .config import DirectoryConfig

KIND_EXACT = 0
KIND_FREE = 1


def round_to_multiple(x: float, m: int) -> int:
    return max(m, int(round(x / m)) * m)


def align_frames(f: int, round_frames: int, frames_remainder: int = 1) -> int:
    """Round a frame count down to frames_remainder + a multiple of round_frames; counts below frames_remainder
    become 1 (an image)."""
    if f < frames_remainder:
        return 1
    return ((f - frames_remainder) // round_frames) * round_frames + frames_remainder


_warned_alignment = set()


def frame_bucket_list(frame_buckets, round_frames: int, frames_remainder: int = 1) -> tuple:
    out = sorted(set(align_frames(f, round_frames, frames_remainder) for f in set(frame_buckets) | {1}))
    if set(out) != set(frame_buckets) | {1}:
        key = (tuple(frame_buckets), round_frames, frames_remainder)
        if key not in _warned_alignment:
            _warned_alignment.add(key)
            rule = f'round_frames={round_frames}' if frames_remainder == 1 else \
                f'{frames_remainder} + a multiple of {round_frames} frames'
            warnings.warn(f'frame_buckets {list(frame_buckets)} were aligned to {out} ({rule})')
    return tuple(out)


def choose_frame_bucket(frames: int, is_video: bool, fbs) -> int | None:
    if not is_video:
        return 1
    cands = [fb for fb in fbs if fb > 1 and fb <= frames]
    return max(cands) if cands else None


@dataclass(frozen=True)
class Rounding:
    round_w: int
    round_h: int
    round_frames: int = 1
    frames_remainder: int = 1   # video frame counts are frames_remainder + a multiple of round_frames


@dataclass(frozen=True)
class Assignment:
    kind: int      # KIND_EXACT or KIND_FREE
    w: int
    h: int
    frames: int
    area: int      # target area (bucket key in free mode); 0 in sized mode

    @property
    def shape(self):
        return (self.w, self.h, self.frames)


@dataclass(frozen=True)
class TargetRule:
    """Bucketing rule for one resolution of a directory. `key` goes into the latent key (§7.1)."""
    mode: str
    area: int
    ars: tuple
    fbs: tuple
    size_buckets: tuple
    clip_mode: str
    rounding: Rounding

    @property
    def key(self):
        if self.mode == 'ar':
            return ('ar', self.area, self.ars, self.fbs, self.clip_mode)
        if self.mode == 'free':
            return ('free', self.area, self.fbs, self.clip_mode)
        return ('sized', self.size_buckets, self.clip_mode)

    def assign(self, w: int, h: int, frames: int, is_video: bool):
        """Return an Assignment, or a skip reason string."""
        r = self.rounding
        if w <= 0 or h <= 0:
            return 'invalid_size'
        log_ar = math.log(w / h)
        if self.mode == 'sized':
            ranked = sorted(self.size_buckets, key=lambda b: -b[2])
            ranked = sorted(ranked, key=lambda b: abs(log_ar - math.log(b[0] / b[1])))
            for bw, bh, bf in ranked:
                if is_video and bf == 1:
                    continue
                if not is_video and bf != 1:
                    continue
                if frames >= bf:
                    return Assignment(KIND_EXACT, bw, bh, bf, 0)
            return 'too_short' if is_video else 'no_size_bucket'
        fb = choose_frame_bucket(frames, is_video, self.fbs)
        if fb is None:
            return 'too_short'
        A = self.area
        if self.mode == 'ar':
            ar = min(self.ars, key=lambda a: abs(log_ar - math.log(a)))
            kind = KIND_EXACT
        else:
            ar = w / h
            kind = KIND_FREE
        s = math.sqrt(A * ar)
        bw = round_to_multiple(s, r.round_w)
        bh = round_to_multiple(A / s, r.round_h)
        return Assignment(kind, bw, bh, fb, A)

    def exceeds_ratio(self, w: int, h: int, max_ratio: float) -> bool:
        """Free mode: whether an item with target size (w, h) has a more extreme aspect ratio than max_ratio.

        Only the target size is known when planning, which rounding makes a bit more or less extreme than the item. So
        compare with the target size of an item right at the limit: then none within the limit is ever rejected."""
        if self.mode != 'free' or math.isinf(max_ratio):
            return False
        widest, tallest = self.assign(max_ratio, 1, 1, False), self.assign(1, max_ratio, 1, False)
        return w / h > widest.w / widest.h or h / w > tallest.h / tallest.w


def target_rules(d: DirectoryConfig, rounding: Rounding) -> list[TargetRule]:
    """One rule per resolution index (sized mode: a single rule)."""
    if d.mode == 'sized':
        sbs = tuple(sorted(set(
            (round_to_multiple(w, rounding.round_w), round_to_multiple(h, rounding.round_h), align_frames(f, rounding.round_frames, rounding.frames_remainder))
            for w, h, f in d.size_buckets
        ), key=lambda t: (t[2], t[0], t[1])))
        return [TargetRule('sized', 0, (), (), sbs, d.video_clip_mode, rounding)]
    fbs = frame_bucket_list(d.frame_buckets, rounding.round_frames, rounding.frames_remainder)
    return [TargetRule(d.mode, w * h, d.ars, fbs, (), d.video_clip_mode, rounding) for w, h in d.resolutions]


def group_suffix(group: str | None) -> tuple:
    """What a directory's group adds to its bucket keys: (w, h, frames) or ('free', area, frames), then the group name.
    Nothing for the default group, so that its iteration orders don't depend on whether groups exist."""
    return () if group is None else (group,)


def bucket_group(key: tuple) -> str | None:
    return key[3] if len(key) > 3 else None


def enumerate_buckets(d: DirectoryConfig, rounding: Rounding) -> list[tuple]:
    """All exact buckets a directory can produce (for logging). Free mode: (('free', area, frames), ...)."""
    out = set()
    for rule in target_rules(d, rounding):
        if rule.mode == 'sized':
            out.update(rule.size_buckets)
        elif rule.mode == 'ar':
            for ar in rule.ars:
                s = math.sqrt(rule.area * ar)
                for fb in rule.fbs:
                    out.add((round_to_multiple(s, rounding.round_w), round_to_multiple(rule.area / s, rounding.round_h), fb))
        else:
            for fb in rule.fbs:
                out.add(('free', rule.area, fb))
    return sorted(out, key=str)
