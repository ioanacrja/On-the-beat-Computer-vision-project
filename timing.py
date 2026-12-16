"""Are the dancers on the beat? Compare the steps seen in the video with the
beats heard in the music.

The videos are salsa. The music (audio.py) gives the beat times; everything
else comes from the picture:

1. Foot speed: how fast each foot moves, after removing the camera's own motion,
   in leg-lengths per second (so it doesn't depend on how big the dancer looks).
2. Steps: a burst of foot movement. The step happens when the foot *lands*: the
   moment its speed falls back down after the burst. (Salsa only: a foot that
   comes back down where it started counts as a step too.)
3. Timing: each step is matched to the nearest music beat. It is on the beat if
   it lands within a quarter of a beat of it; the offset says early or late.
4. Count: taken from the music (audio.music_count); salsa pauses on 4 and 8,
   so the report says how often each dancer doesn't step on them.
5. Turns: when a dancer faces away from the camera, their left shoulder appears
   on the left of the picture (and their nose disappears). Turning away and
   back within about a second is a spin.
6. Partner sync: on how many beats both dancers do the same thing (step or not).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from rhythm import _body_scale

NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 0, 5, 6, 11, 12, 15, 16

# ---- Tunable constants: first guesses, check them on videos you know ----
MIN_SPEED = 1.0  # leg-lengths/s: slower foot motion is never a step (keypoint jitter)
SPEED_FRAC = 0.35  # a step must reach this fraction of the dancer's fast foot speed (95th pct)
STILL_PCT = 40  # a foot is planted while slower than this percentile of the dancer's foot speed
MIN_PLANT_S = 0.08  # ... for at least this long (seconds)
MAX_MOVE_S = 1.0  # a foot moving longer than this between plants isn't one step
MIN_PATH = 0.08  # leg-lengths: shorter foot movements are ignored
REL_PATH = 0.3  # a step must move at least this share of the dancer's usual step (75th pct)
ON_BEAT = 0.25  # on the beat = within this fraction of a beat
TURN_SIDE = 0.3  # |shoulder width| / torso above this = clearly facing front or back
MAX_TURN_S = 1.2  # turn away and back within this time = a spin
MIN_TURN_S = 0.25  # ... but not faster than this (that is keypoint jitter)
FACE_CONF = 0.5  # nose confidence: below = face hidden, above = face visible
TOGETHER_S = 0.5  # both feet landing within this fraction of a beat = one step, not two
FEET_OVERLAP = 0.2  # a foot this close to a partner's foot (leg-lengths): step not judged


@dataclass
class Step:
    dancer: int  # 1 or 2
    foot: str  # "left" or "right"
    time: float  # landing time, seconds
    beat: int  # index of the nearest music beat
    offset: float  # seconds; negative = early, positive = late
    on_beat: bool
    foot_sure: bool = True  # False: both feet seemed to move, so which foot is a guess


@dataclass
class Turn:
    dancer: int
    start: float  # seconds
    end: float


@dataclass
class DancerReport:
    dancer: int
    beats_danced: int
    steps: int
    turns: int
    on_beat: float | None  # fraction of steps landing on the beat
    mean_offset_ms: float | None  # average early (-) / late (+)
    spread_ms: float | None  # how much the timing varies from step to step
    pattern: float | None  # pauses (no step) on 4/8 (fraction)


@dataclass
class TimingResult:
    bpm: float
    beats: np.ndarray  # beat times, seconds
    beat_counts: np.ndarray  # count 1-8 of each beat
    count_found: bool  # False = the music's 1 couldn't be found
    steps: list[Step] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    dancers: list[DancerReport] = field(default_factory=list)
    sync: float | None = None  # fraction of beats where both dancers agree
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- feet

def _foot_velocity(foot, cams, fps):
    """Velocity (N, 2) of one foot in pixels/s, without the camera's motion.
    cams[f] maps pixels of frame f-1 to frame f."""
    prev = np.vstack([foot[:1], foot[:-1]])
    where_if_still = np.einsum("nij,nj->ni", cams[:, :, :2], prev) + cams[:, :, 2]
    vel = pd.DataFrame((foot - where_if_still) * fps)
    vel = vel.interpolate(limit=max(1, round(0.1 * fps)), limit_area="inside")
    # average the velocity *vectors*: keypoint jitter points in random directions and cancels
    return vel.rolling(max(3, round(0.17 * fps)) | 1, center=True, min_periods=2).mean().to_numpy()


def _detect_steps(vel, speed, thr, still_level, fps):
    """Steps of one foot: the foot lifts from where it was planted and is planted
    again. The step happens when it is planted again (the weight lands). Salsa
    only, so coming back down on the same spot is a step too. Jitter that never
    really leaves the place doesn't count.
    Returns a list of (landing time s, path length in leg-lengths)."""
    n = len(speed)
    sp = np.nan_to_num(speed, nan=np.inf)  # unknown frames are never "planted"
    still = sp < still_level
    min_plant = max(2, round(MIN_PLANT_S * fps))
    plants, i = [], 0  # (first frame, last frame) of each planted moment
    while i < n:
        if still[i]:
            j = i
            while j + 1 < n and still[j + 1]:
                j += 1
            if j - i + 1 >= min_plant:
                plants.append((i, j))
            i = j + 1
        else:
            i += 1

    out = []
    for (_, end0), (start1, _) in zip(plants, plants[1:]):
        between = slice(end0 + 1, start1)
        seg = vel[between]
        seg = seg[np.isfinite(seg).all(axis=1)]
        if not len(seg) or np.nanmax(speed[between]) < thr:
            continue  # the foot never really moved: same plant
        if start1 - end0 - 1 > MAX_MOVE_S * fps:
            continue  # moving for too long (walking around, or the foot was lost)
        path = np.linalg.norm(seg, axis=1).sum() / fps
        if path < MIN_PATH:
            continue
        # landing: where the speed crosses the "still" level, between two frames
        s0, s1 = speed[start1 - 1], speed[start1]
        frac = (s0 - still_level) / (s0 - s1) if np.isfinite(s0) and s0 > s1 else 1.0
        t_land = (start1 - 1 + frac) / fps
        out.append((t_land, path))
    return out


def _merge_together(left, right, period):
    """Both feet landing within half a beat is one step, not two: the weight can
    only go onto one foot per beat in the basic. The other 'landing' is a small
    adjustment of the other foot, or the pose model moving both ankles at once
    (feet seen from the side, trousers, reflections). Keep the bigger movement,
    marked as not sure which foot it was.
    left, right: from _detect_steps. Returns a list of (foot, event, foot_sure)."""
    events = [("left", e, True) for e in left] + [("right", e, True) for e in right]
    events.sort(key=lambda x: x[1][0])
    out, i = [], 0
    while i < len(events):
        foot, e, _ = events[i]
        if i + 1 < len(events):
            foot2, e2, _ = events[i + 1]
            if foot2 != foot and e2[0] - e[0] < TOGETHER_S * period:
                out.append((foot, e, False) if e[1] >= e2[1] else (foot2, e2, False))
                i += 2
                continue
        out.append((foot, e, True))
        i += 1
    return out


# ---------------------------------------------------------------- turns

def _facing(kp, conf, min_conf, fps):
    """Which way one dancer faces in each frame: +1 the camera, -1 away, 0 unknown
    (from the shoulders: facing the camera, the dancer's left shoulder is on the
    right of the picture). Kept through sideways frames (hysteresis)."""
    ok = conf >= min_conf
    sh = np.where(ok[:, [L_SHOULDER, R_SHOULDER], None], kp[:, [L_SHOULDER, R_SHOULDER]], np.nan)
    hip = np.where(ok[:, [L_HIP, R_HIP], None], kp[:, [L_HIP, R_HIP]], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        torso = np.linalg.norm(np.nanmean(sh, 1) - np.nanmean(hip, 1), axis=1)
    torso = pd.Series(torso).rolling(round(fps), center=True, min_periods=1).median().to_numpy()
    # facing the camera: the dancer's left shoulder is on the right of the picture
    width = pd.Series((sh[:, 0, 0] - sh[:, 1, 0]) / torso)
    width = width.interpolate(limit=round(0.2 * fps), limit_area="inside")
    width = width.rolling(3, center=True, min_periods=1).mean().to_numpy()
    state, cur = np.zeros(len(width), int), 0
    for i, w in enumerate(width):
        if w > TURN_SIDE:
            cur = 1
        elif w < -TURN_SIDE:
            cur = -1
        state[i] = cur
    return state


def _turns(state, nose, fps):
    """Spins of one dancer: facing away and back (or the other way) quickly.
    state: from _facing; nose: nose keypoint confidence per frame."""
    # runs of the same state: (state, first frame, last frame)
    runs, start = [], 0
    for i in range(1, len(state) + 1):
        if i == len(state) or state[i] != state[start]:
            runs.append((state[start], start, i - 1))
            start = i
    turns, last_end = [], -1
    for (s0, _, e0), (s1, a1, e1), (s2, a2, _) in zip(runs, runs[1:], runs[2:]):
        if s0 == 0 or s1 == 0 or s0 != s2 or a1 <= last_end:
            continue
        if (a2 - a1) / fps > MAX_TURN_S:
            continue  # too slow: a change of position, not a spin
        if (a2 - e0 - 1) / fps < MIN_TURN_S:
            continue  # too fast for a real turn: keypoint jitter
        face = nose[a1:e1 + 1]
        if (s1 == -1 and face.min() >= FACE_CONF) or (s1 == 1 and face.max() < FACE_CONF):
            continue  # the face disagrees: probably the model swapped left and right
        turns.append(((e0 + 1) / fps, a2 / fps))
        last_end = a2
    return turns


# ---------------------------------------------------------------- main

def analyze_timing(kp, conf, feet, cams, min_conf, fps, beats, period,
                   counts=None, count_found=True) -> TimingResult:
    """kp: (N, 2, 17, 2) keypoints, conf: (N, 2, 17), feet: (N, 2, 2, 2) foot points
    (frame, dancer, left/right, xy), cams: (N, 2, 3) camera motion, beats: music
    beat times (s), period: beat period (s),
    counts: the music's count 1-8 of each beat (from audio.music_count)."""
    n, m = len(kp), len(beats)
    if counts is None:
        counts, count_found = np.arange(m) % 8 + 1, False
    res = TimingResult(60 / period, beats, np.asarray(counts, int), count_found)
    t_frames = np.arange(n) / fps

    # where a foot is right next to one of the partner's feet, the pose model can
    # mix them up, so steps landing there are not judged
    ok_all = conf >= min_conf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        legs = np.nanmean([_body_scale(kp[:, d], ok_all[:, d], fps) for d in range(2)], axis=0)
    near = np.zeros((2, 2, n), bool)  # near[dancer, side, frame]
    for d in range(2):
        for side in range(2):
            gaps = np.linalg.norm(feet[:, d, side, None] - feet[:, 1 - d], axis=2)  # (n, 2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                near[d, side] = np.nanmin(gaps, axis=1) / legs < FEET_OVERLAP  # NaN -> False

    present, facing, hidden = [], {}, 0
    stepped = np.zeros((2, m), bool)  # this dancer stepped on this beat
    moved = np.zeros((2, m))  # how far the feet moved around this beat
    active = np.zeros((2, m), bool)  # this dancer was visible and dancing
    for d in range(2):
        ok = conf[:, d] >= min_conf
        visible = ok[:, [L_ANKLE, R_ANKLE]].any(axis=1)
        if visible.sum() < 2 * fps:
            continue  # this dancer isn't in the video
        present.append(d)
        if visible.mean() < 0.5:
            res.notes.append(f"Dancer {d + 1}'s feet were visible only {visible.mean():.0%} of the "
                             "time (hidden by the partner or out of the picture), so their numbers "
                             "are incomplete.")
        scale = _body_scale(kp[:, d], ok, fps)
        vels = [_foot_velocity(feet[:, d, side], cams, fps) / scale[:, None] for side in range(2)]
        speeds = [np.linalg.norm(v, axis=1) for v in vels]
        both = np.concatenate([s[np.isfinite(s)] for s in speeds])
        thr = max(MIN_SPEED, SPEED_FRAC * np.percentile(both, 95)) if len(both) else MIN_SPEED

        # "planted": slower than most of this dancer's frames (the level adapts to how
        # much the keypoints jitter for this dancer, e.g. wide trousers)
        still = float(np.clip(np.percentile(both, STILL_PCT) if len(both) else 0.5 * thr,
                              0.3 * thr, 0.7 * thr))
        per_foot = [_detect_steps(vels[side], speeds[side], thr, still, fps) for side in range(2)]
        # small movements compared with this dancer's own usual step are jitter or
        # styling, not steps (the usual step size depends on the dancer and the camera)
        paths = [e[1] for side in per_foot for e in side]
        if len(paths) >= 8:
            min_path = REL_PATH * np.percentile(paths, 75)
            per_foot = [[e for e in side if e[1] >= min_path] for side in per_foot]
        for foot, (t, _), sure in _merge_together(*per_foot, period):
            side = 0 if foot == "left" else 1
            if near[d, side, min(int(round(t * fps)), n - 1)]:
                hidden += 1
                continue
            k = int(np.argmin(np.abs(beats - t)))
            off = t - beats[k]
            if abs(off) > 0.75 * period:
                continue  # before the music starts or after it ends
            res.steps.append(Step(d + 1, foot, t, k, off, abs(off) <= ON_BEAT * period, sure))
            stepped[d, k] = True

        # per beat: visibility and how much the feet moved in the beat's window
        total = np.nan_to_num(speeds[0]) + np.nan_to_num(speeds[1])
        for k, b in enumerate(beats):
            w = (t_frames >= b - period / 2) & (t_frames < b + period / 2)
            if w.any():
                moved[d, k] = total[w].mean()
                active[d, k] = visible[w].mean() > 0.5
        # "dancing" = the feet move in the surrounding beats (not standing still)
        nearby = pd.Series(moved[d]).rolling(8, center=True, min_periods=1).mean().to_numpy()
        active[d] &= nearby > thr / 3

        facing[d] = _facing(kp[:, d], conf[:, d], min_conf, fps)
        res.turns += [Turn(d + 1, a, b) for a, b in _turns(facing[d], conf[:, d, NOSE], fps)]

    if not present:
        res.notes.append("No dancer's feet were visible long enough to analyze.")
        return res
    if hidden > 0.15 * (hidden + len(res.steps)):
        res.notes.append(f"{hidden} steps landed right next to the partner's feet, where the "
                         "program can't be sure whose foot it is, so they were not judged.")

    # the count comes from the music only (see audio.music_count); the dancers'
    # steps are then judged against it
    is_48 = (res.beat_counts == 4) | (res.beat_counts == 8)

    # ---- per-dancer report
    for d in present:
        mine = [s for s in res.steps if s.dancer == d + 1 and active[d, s.beat]]
        offs = np.array([s.offset for s in mine])
        pattern = None
        quiet = active[d] & is_48
        if quiet.sum() >= 4:  # pause = no step on 4/8
            pattern = float(1 - stepped[d, quiet].mean())
        res.dancers.append(DancerReport(
            dancer=d + 1,
            beats_danced=int(active[d].sum()),
            steps=len(mine),
            turns=sum(t.dancer == d + 1 for t in res.turns),
            on_beat=float(np.mean([s.on_beat for s in mine])) if mine else None,
            mean_offset_ms=float(1000 * offs[np.abs(offs) <= ON_BEAT * period].mean())
            if (np.abs(offs) <= ON_BEAT * period).any() else None,
            spread_ms=float(1000 * offs[np.abs(offs) <= ON_BEAT * period].std())
            if (np.abs(offs) <= ON_BEAT * period).sum() > 1 else None,
            pattern=pattern,
        ))

    if len(present) == 2:
        both = active[0] & active[1]
        if both.sum() >= 8:
            res.sync = float((stepped[0, both] == stepped[1, both]).mean())
    return res
