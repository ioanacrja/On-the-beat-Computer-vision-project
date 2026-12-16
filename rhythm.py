"""Find each dancer's count from foot motion and decide: salsa or bachata?

Vision only: the beat comes from the rhythm of the feet, not from the music.

Idea
----
Both dances take three steps, then do something on 4 and 8:
  * salsa:   step step step PAUSE  -> the feet are still on 4/8
  * bachata: step step step TAP    -> a foot still moves on 4/8 (no weight change)
And salsa music is usually faster (~160-220 BPM) than bachata (~120-140 BPM).

Steps
-----
1. Activity: how fast each dancer's feet move in each frame, measured in
   leg-lengths per second so it doesn't depend on how big the dancer looks.
2. Tempo: the time between beats, from the autocorrelation of the activity
   (dancers move once per beat, so the activity repeats once per beat).
3. Beats: dynamic-programming beat tracker (Ellis 2007) that places one beat per
   period on the activity peaks, and bridges pauses.
4. Count: every 4th beat is the weakest one (the salsa pause or bachata tap).
   That beat is called 4/8 and the others are numbered from it.
5. Verdict: compare foot motion on 4/8 with the other beats, plus the tempo.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

L_HIP, R_HIP, L_ANKLE, R_ANKLE = 11, 12, 15, 16

MIN_BEAT_S, MAX_BEAT_S = 0.24, 0.65  # beat period search range (~250 .. 92 BPM)

# Decision thresholds. These are first guesses: tune them on videos you know the answer for.
QUIET_RATIO_SPLIT = 0.45  # motion on 4/8 vs other beats; lower = pause (salsa)
BPM_SPLIT = 150.0  # faster = salsa, slower = bachata
PATTERN_WEIGHT = 0.65  # how much the 4/8 pattern counts vs. the tempo


@dataclass
class DancerRhythm:
    dancer: int  # 1 or 2
    active_beats: int  # beats where this dancer was visibly dancing
    quiet_ratio: float | None  # foot motion on 4/8 relative to the other beats


@dataclass
class RhythmResult:
    bpm: float | None
    dance: str | None  # "Salsa", "Bachata" or None if it couldn't decide
    confidence: float  # 0.5 (coin flip) .. 1.0
    dancers: list[DancerRhythm]
    frame_counts: np.ndarray  # (2, n_frames): count 1-8 shown in each frame, 0 = none
    reasons: list[str]


def _nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _body_scale(kp, ok, fps):
    """Leg length (hip to ankle) in pixels for each frame, smoothed over ~2 s."""
    pts = np.where(ok[..., None], kp, np.nan)
    hip = _nanmean(pts[:, [L_HIP, R_HIP]], axis=1)
    ankle = _nanmean(pts[:, [L_ANKLE, R_ANKLE]], axis=1)
    leg = pd.Series(np.linalg.norm(hip - ankle, axis=1))
    leg = leg.rolling(max(1, round(2 * fps)), center=True, min_periods=1).median()
    return leg.fillna(leg.median()).to_numpy()


def _activity(feet, scale, fps):
    """Total foot speed per frame, in leg-lengths per second. feet: (N, 2 sides, 2)."""
    total = np.zeros(len(feet))
    win = max(1, round(0.1 * fps))
    for side in range(2):
        p = pd.DataFrame(feet[:, side]).interpolate(limit=round(0.3 * fps), limit_area="inside")
        p = p.rolling(win, center=True, min_periods=1).mean().to_numpy()
        step = np.diff(p, axis=0, prepend=p[:1])
        total += np.nan_to_num(np.hypot(step[:, 0], step[:, 1]) * fps / scale)
    if (total > 0).any():  # cap glitches (e.g. a keypoint jumping to the other dancer)
        total = np.minimum(total, np.percentile(total[total > 0], 99))
    return total


def _estimate_period(envs, fps):
    """Beat period in frames (float), from the summed autocorrelation of the activity."""
    n = len(envs[0])
    lo, hi = int(MIN_BEAT_S * fps), min(int(np.ceil(MAX_BEAT_S * fps)), n // 4)
    if lo < 2 or hi <= lo + 1:
        return None
    acf = np.zeros(n)
    for o in envs:
        trend = pd.Series(o).rolling(round(2 * fps), center=True, min_periods=1).mean()
        x = o - trend.to_numpy()  # keep the beat-level wiggle, drop slow changes
        if x.std() < 1e-9:
            continue
        f = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        acf += ac / ac[0]
    peaks = [l for l in range(lo, hi + 1) if acf[l] >= acf[l - 1] and acf[l] >= acf[l + 1]]
    if not peaks or acf[max(peaks, key=lambda l: acf[l])] <= 0:
        return None
    best = max(peaks, key=lambda l: acf[l])
    # step-step-step-pause also repeats every 2 beats; prefer 1 beat if it is nearly as strong
    half = round(best / 2)
    if half - 1 >= lo and acf[half - 1:half + 2].max() >= 0.6 * acf[best]:
        best = half - 1 + int(np.argmax(acf[half - 1:half + 2]))
    a, b, c = acf[best - 1], acf[best], acf[best + 1]
    d = a - 2 * b + c
    return best + (0.5 * (a - c) / d if d < 0 else 0.0)  # sub-frame refinement


def _track_beats(o, period, tightness=100.0):
    """Ellis-style DP beat tracker: beats on activity peaks, spaced ~period apart."""
    n = len(o)
    o = o / (o.std() + 1e-9)
    t = np.arange(-int(period), int(period) + 1)
    local = np.convolve(o, np.exp(-0.5 * (t * 8 / period) ** 2), "same")
    score, back = local.copy(), np.full(n, -1)
    far, near = round(2 * period), max(1, round(period / 2))
    for i in range(near, n):
        taus = np.arange(max(0, i - far), i - near + 1)
        cand = score[taus] - tightness * np.log((i - taus) / period) ** 2
        j = int(np.argmax(cand))
        score[i], back[i] = local[i] + cand[j], taus[j]
    tail = max(0, n - int(np.ceil(period)))
    i = tail + int(np.argmax(score[tail:]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    return np.array(beats[::-1])


def _count_beats(o, beats, visible, period):
    """Number the beats 1-8 (0 = not dancing). Returns counts, quiet ratio, #active beats."""
    m = len(beats)
    w = max(1, int(0.25 * period))
    s = np.array([o[max(0, b - w):b + w + 1].max() for b in beats])
    vis = np.array([visible[max(0, b - w):b + w + 1].mean() for b in beats])
    counts = np.zeros(m, int)
    if not (vis > 0.5).any() or np.percentile(s[vis > 0.5], 90) <= 0:
        return counts, None, 0
    ref = np.percentile(s[vis > 0.5], 90)
    nearby = pd.Series(s).rolling(4, center=True, min_periods=1).mean().to_numpy()
    active = (vis > 0.5) & (nearby > 0.3 * ref)  # skip standing around / dancer hidden

    # Phase: which beat of every 4 is the weakest (= 4/8)? Decided locally so the
    # count can re-align if a beat is missed somewhere.
    phase = np.full(m, np.nan)
    for i in range(m):
        idx = np.arange(max(0, i - 8), min(m, i + 8))
        idx = idx[active[idx]]
        if len(idx) < 8:
            continue
        means = [s[idx[idx % 4 == p]].mean() if (idx % 4 == p).any() else np.inf for p in range(4)]
        phase[i] = int(np.argmin(means))
    phase = pd.Series(phase).ffill().bfill()
    if phase.isna().all():
        return counts, None, int(active.sum())
    phase = phase.to_numpy().astype(int)
    phase = np.array([np.bincount(phase[max(0, i - 4):i + 5], minlength=4).argmax()
                      for i in range(m)])  # smooth out flickers

    idx = np.arange(m)
    counts = (idx - phase - 1) % 8 + 1  # the weak beat becomes 4 or 8
    counts[~active] = 0
    quiet = (idx - phase) % 4 == 0
    q, other = s[quiet & active], s[~quiet & active]
    ratio = None
    if len(q) >= 4 and len(other) >= 8 and np.median(other) > 0:
        ratio = float(np.median(q) / np.median(other))
    return counts, ratio, int(active.sum())


def analyze_rhythm(kp, conf, feet, min_conf, fps) -> RhythmResult:
    """kp: (N, 2, 17, 2) keypoints, conf: (N, 2, 17), feet: (N, 2, 2, 2) foot points
    (frame, dancer, left/right, xy), NaN where not seen."""
    n = kp.shape[0]
    frame_counts = np.zeros((2, n), int)

    envs, visible = {}, {}
    for d in range(2):
        ok = conf[:, d] >= min_conf
        vis = ok[:, [L_ANKLE, R_ANKLE]].any(axis=1)
        if vis.sum() < 2 * fps:
            continue  # this dancer isn't in the video (e.g. single footwork)
        envs[d] = _activity(feet[:, d], _body_scale(kp[:, d], ok, fps), fps)
        visible[d] = vis.astype(float)
    if not envs:
        return RhythmResult(None, None, 0.0, [], frame_counts,
                            ["No dancer's feet were visible long enough to analyze."])

    period = _estimate_period(list(envs.values()), fps)
    if period is None:
        return RhythmResult(None, None, 0.0, [], frame_counts,
                            ["Couldn't find a steady beat in the footwork "
                             "(video too short, or not enough dancing)."])
    bpm = 60 * fps / period

    dancers = []
    for d, o in envs.items():
        beats = _track_beats(o, period)
        counts, ratio, n_active = _count_beats(o, beats, visible[d], period)
        for i, b in enumerate(beats):
            if counts[i]:
                end = beats[i + 1] if i + 1 < len(beats) else min(n, b + round(period))
                frame_counts[d, b:end] = counts[i]
        dancers.append(DancerRhythm(d + 1, n_active, ratio))

    tempo_score = float(np.clip((bpm - BPM_SPLIT) / 25, -1, 1))
    reasons = [f"Footwork tempo: about {bpm:.0f} beats per minute "
               f"({'typical of salsa' if bpm >= BPM_SPLIT else 'typical of bachata'})."]
    with_ratio = [d for d in dancers if d.quiet_ratio is not None]
    if with_ratio:
        ratio = (sum(d.quiet_ratio * d.active_beats for d in with_ratio)
                 / sum(d.active_beats for d in with_ratio))
        pattern_score = float(np.clip((QUIET_RATIO_SPLIT - ratio) / 0.2, -1, 1))
        total = PATTERN_WEIGHT * pattern_score + (1 - PATTERN_WEIGHT) * tempo_score
        reasons.append(f"On beats 4 and 8 the feet move {ratio:.0%} as much as on the other beats "
                       f"({'a pause, like salsa' if ratio < QUIET_RATIO_SPLIT else 'a tap, like bachata'}).")
    else:
        total = tempo_score
        reasons.append("Not enough steady dancing to check what happens on 4 and 8; "
                       "decided on tempo only.")

    return RhythmResult(bpm, "Salsa" if total > 0 else "Bachata", 0.5 + 0.5 * abs(total),
                        dancers, frame_counts, reasons)
