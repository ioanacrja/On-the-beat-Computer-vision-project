"""Find Dancer 1 and Dancer 2 in every frame by the colour of their clothes.

The tracker follows people by position and motion, so when the dancers get very
close, pass each other or turn together it can swap them. Clothes don't change,
so the dancers are found again in every frame:

1. Appearance: for every person detected in a frame, a colour histogram (Lab
   colour space) of their top (shoulders to hips) and bottom (hips to knees),
   taken inside the body outline given by the pose keypoints. Pixels where
   another person's body overlaps are left out.
2. Two looks: from the frames where the two dancers are clearly apart, learn
   what each one looks like (Dancer 1 = the one on the left the first time
   they are apart). A 2-means clustering where the two people of a frame must
   go to different clusters refines the looks over the whole video.
3. Who is who: every frame offers a few choices (which detected person is
   Dancer 1, which is Dancer 2, or "not visible"). The choice for the whole
   video is made at once (Viterbi): looking like the dancer's clothes is
   rewarded, and jumping from one place to another between frames is
   penalized. Colours seen while the dancers overlap count for less.
   Bystanders are left out because they don't look like either dancer.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

NOSE = 0
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 13, 14, 15, 16
PARTS = ((L_SHOULDER, R_SHOULDER, R_HIP, L_HIP),  # top: shirt / dress
         (L_HIP, R_HIP, R_KNEE, L_KNEE))  # bottom: shorts / trousers / skirt
BINS = (4, 6, 6)  # Lightness, a (green-red), b (blue-yellow)
N_BINS = int(np.prod(BINS))

SHRINK = 0.75  # use the middle of the body outline (skip arms and background at the edges)
APART = 1.2  # hips further apart than this (leg-lengths) = a clean view of both
MIN_SEPARATION = 0.25  # the two looks must differ at least this much to be trusted
MAX_PEOPLE = 4  # people considered per frame (the largest ones)

# costs of the frame-by-frame choice (one unit = "looks like the other dancer")
OVERLAP_TRUST = 0.35  # weight of the colours of a person who overlaps someone else
MISSING_COST = 0.8  # cost of saying a dancer isn't visible in a frame
SMALL_COST = 1.0  # extra cost for a person much smaller than the biggest (background people)
STEP_SCALE = 0.2  # normal movement per frame, in leg-lengths
JUMP_COST = 0.5  # cost per (movement / STEP_SCALE)^2, capped at JUMP_CAP
JUMP_CAP = 6.0
NEW_ID_COST = 0.3  # the tracker gave this person a different ID than the frame before
APPEAR_COST = 2.0  # a dancer who was not visible becomes visible again


@dataclass
class Detection:
    track_id: int  # the tracker's ID (-1 if none)
    kp: np.ndarray  # (17, 2)
    conf: np.ndarray  # (17,)
    box: np.ndarray  # x0, y0, x1, y1
    look: np.ndarray | None = None  # (parts, N_BINS), NaN rows for parts not seen


def _outline(kp, conf, min_conf):
    """Convex hull of the confident body keypoints (shoulders down), or None."""
    pts = kp[5:][conf[5:] >= min_conf]
    return cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2) if len(pts) >= 3 else None


def describe_frame(frame_bgr, people: list[Detection], min_conf):
    """Fill in .look for every person of a frame. Each part's histogram uses the
    middle of that part's outline, minus the pixels covered by other people."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    outlines = [_outline(p.kp, p.conf, min_conf) for p in people]
    for i, p in enumerate(people):
        p.look = np.full((len(PARTS), N_BINS), np.nan, np.float32)
        for j, idx in enumerate(PARTS):
            if (p.conf[list(idx)] < min_conf).any():
                continue
            poly = p.kp[list(idx)].astype(np.float32)
            poly = poly.mean(0) + SHRINK * (poly - poly.mean(0))
            x0, y0 = np.floor(poly.min(0)).astype(int).clip(0, [w - 1, h - 1])
            x1, y1 = np.ceil(poly.max(0)).astype(int).clip(0, [w - 1, h - 1])
            if (x1 - x0) * (y1 - y0) < 60:
                continue  # too small to say anything about the colour
            mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            cv2.fillPoly(mask, [np.round(poly - [x0, y0]).astype(np.int32)], 255)
            for k, other in enumerate(outlines):
                if k != i and other is not None:
                    cv2.fillPoly(mask, [np.round(other - [x0, y0]).astype(np.int32)], 0)
            if cv2.countNonZero(mask) < 40:
                continue
            hist = cv2.calcHist([lab[y0:y1 + 1, x0:x1 + 1]], [0, 1, 2], mask, list(BINS),
                                [0, 256, 0, 256, 0, 256])
            p.look[j] = hist.ravel() / max(hist.sum(), 1)


def _distance(a, b):
    """Bhattacharyya distance (0 = same colours, 1 = nothing in common), averaged
    over the parts both have; NaN if none."""
    d = [np.sqrt(max(0.0, 1 - float(np.sum(np.sqrt(a[i] * b[i])))))
         for i in range(len(PARTS)) if np.isfinite(a[i]).all() and np.isfinite(b[i]).all()]
    return float(np.mean(d)) if d else np.nan


def _mean_look(looks):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.array([np.nanmean(looks[:, i], axis=0) for i in range(len(PARTS))])


def _center_and_leg(p: Detection, min_conf):
    ok = p.conf >= min_conf
    hips = p.kp[[L_HIP, R_HIP]][ok[[L_HIP, R_HIP]]]
    center = hips.mean(0) if len(hips) else (p.box[:2] + p.box[2:]) / 2
    ankles = p.kp[[L_ANKLE, R_ANKLE]][ok[[L_ANKLE, R_ANKLE]]]
    knees = p.kp[[L_KNEE, R_KNEE]][ok[[L_KNEE, R_KNEE]]]
    if len(hips) and len(ankles):
        leg = np.linalg.norm(hips.mean(0) - ankles.mean(0))
    elif len(hips) and len(knees):
        leg = 2 * np.linalg.norm(hips.mean(0) - knees.mean(0))
    else:
        leg = 0.45 * (p.box[3] - p.box[1])
    return center, max(float(leg), 1.0)


def _overlaps(a, b):
    """Share of box a covered by box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max((a[2] - a[0]) * (a[3] - a[1]), 1)


def _learn_looks(frames, centers, legs):
    """The two dancers' looks, from frames where the two largest people are apart.
    Returns (looks (2, parts, bins), separation) or (None, 0)."""
    pairs = []
    for f, people in enumerate(frames):
        if len(people) < 2:
            continue
        a, b = people[0], people[1]  # the two largest
        if not (np.isfinite(a.look[0]).all() and np.isfinite(b.look[0]).all()):
            continue
        if np.linalg.norm(centers[f][0] - centers[f][1]) <= APART * np.median(legs[f][:2]):
            continue
        # order the pair left to right, so the first pair says who is Dancer 1
        pairs.append((a.look, b.look) if centers[f][0][0] <= centers[f][1][0] else (b.look, a.look))
    if len(pairs) < 10:
        return None, 0.0
    pairs = np.array(pairs)  # (n, 2, parts, bins)
    looks = _mean_look(pairs[:5, 0]), _mean_look(pairs[:5, 1])  # the start of the video
    looks = np.stack(looks)
    for _ in range(10):
        flip = np.array([_distance(p[0], looks[1]) + _distance(p[1], looks[0])
                         < _distance(p[0], looks[0]) + _distance(p[1], looks[1]) for p in pairs])
        first = np.where(flip[:, None, None], pairs[:, 1], pairs[:, 0])
        second = np.where(flip[:, None, None], pairs[:, 0], pairs[:, 1])
        new = np.stack([_mean_look(first), _mean_look(second)])
        if np.allclose(new, looks, equal_nan=True):
            break
        looks = new
    return looks, _distance(looks[0], looks[1])


def assign_dancers(frames: list[list[Detection]], min_conf):
    """frames: the people detected in each frame (with .look filled in).
    Returns keypoints (N, 2, 17, 2), confidences (N, 2, 17) for Dancer 1 and 2
    (NaN / 0 where not visible) and a note for the user, or None."""
    n = len(frames)
    frames = [sorted(people, key=lambda p: -(p.box[2] - p.box[0]) * (p.box[3] - p.box[1]))[:MAX_PEOPLE]
              for people in frames]
    centers, legs = [], []
    for people in frames:
        cl = [_center_and_leg(p, min_conf) for p in people]
        centers.append([c for c, _ in cl])
        legs.append([l for _, l in cl])

    looks, separation = _learn_looks(frames, centers, legs)
    note = None
    use_colour = looks is not None and separation >= MIN_SEPARATION
    if looks is not None and not use_colour:
        note = ("The two dancers' clothes look too similar to tell them apart by colour, "
                "so they may get mixed up when they come close.")
    elif looks is None and sum(len(p) >= 2 for p in frames) > 0.2 * n:
        note = ("The two dancers were never clearly apart, so the program couldn't learn "
                "their clothes; they may get mixed up when one hides the other.")

    # ---- per frame: the choices and their costs
    # a choice is (who is Dancer 1, who is Dancer 2), each a person index or -1 = not visible
    choices, costs = [], []
    for f, people in enumerate(frames):
        k = len(people)
        own = np.full((2, k + 1), MISSING_COST)  # own[d, c]: cost of person c being dancer d
        areas = [(p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) for p in people]
        for c, p in enumerate(people):
            extra = SMALL_COST if areas[c] < 0.3 * max(areas) else 0.0
            trust = OVERLAP_TRUST if any(_overlaps(p.box, q.box) > 0.2
                                         for q in people if q is not p) else 1.0
            for d in range(2):
                colour = 0.5  # unknown: halfway between the two dancers
                if use_colour:
                    dist = _distance(p.look, looks[d])
                    if np.isfinite(dist):
                        colour = trust * dist / separation + (1 - trust) * 0.5
                own[d, c] = colour + extra + 1e-3 * d  # a lone dancer becomes Dancer 1
        pairs = [(a, b) for a in range(-1, k) for b in range(-1, k) if a != b or a == -1]
        choices.append(np.array(pairs))
        costs.append(np.array([own[0, a] + own[1, b] for a, b in pairs]))

    def move_cost(f):
        """(k_prev + 1, k + 1): cost for one dancer to go from person i to person j."""
        prev, cur = frames[f - 1], frames[f]
        m = np.zeros((len(prev) + 1, len(cur) + 1))  # last row/col (= index -1): not visible
        m[-1, :-1] = APPEAR_COST  # reappearing must be worth it, or labels flip for free
        for i, p in enumerate(prev):
            for j, q in enumerate(cur):
                leg = 0.5 * (legs[f - 1][i] + legs[f][j])
                step = np.linalg.norm(centers[f - 1][i] - centers[f][j]) / (STEP_SCALE * leg)
                m[i, j] = JUMP_COST * min(step ** 2, JUMP_CAP / JUMP_COST)
                if p.track_id >= 0 and p.track_id != q.track_id:
                    m[i, j] += NEW_ID_COST
        return m

    # ---- Viterbi: the cheapest choices for the whole video
    total = costs[0].copy()
    back = [None]
    for f in range(1, n):
        m = move_cost(f)
        pa, pb = choices[f - 1][:, 0], choices[f - 1][:, 1]
        ca, cb = choices[f][:, 0], choices[f][:, 1]
        trans = m[pa[:, None], ca[None, :]] + m[pb[:, None], cb[None, :]]
        cand = total[:, None] + trans
        best = np.argmin(cand, axis=0)
        back.append(best)
        total = cand[best, np.arange(len(ca))] + costs[f]
    pick = int(np.argmin(total))

    kp = np.full((n, 2, 17, 2), np.nan, np.float32)
    conf = np.zeros((n, 2, 17), np.float32)
    for f in range(n - 1, -1, -1):
        for d, c in enumerate(choices[f][pick]):
            if c >= 0:
                kp[f, d], conf[f, d] = frames[f][c].kp, frames[f][c].conf
        if f:
            pick = back[f][pick]
    return kp, conf, note
