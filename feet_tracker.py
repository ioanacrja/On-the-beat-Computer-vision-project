"""Track the feet of up to two dancers in a video and check whether they step
on the beat of the music.

Uses a YOLO pose model (COCO 17 keypoints) with built-in multi-object tracking.
COCO keypoints have ankles but no toes, so each "foot" point is estimated by
extending the knee->ankle line a little past the ankle (toward the floor).

Steps:
  1. music: beat times from the sound track (audio.py)
  2. track: find the dancers' keypoints in every frame, and the camera motion
  3. analyze: find the steps and spins and compare them with the beats (timing.py)
  4. render: draw the annotated video, with the original sound
"""

from __future__ import annotations

import hashlib
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from audio import beats_from_signal, load_audio, music_count
from identity import Detection, assign_dancers, describe_frame
from timing import TimingResult, analyze_timing

# COCO keypoint indices
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

MAX_DANCERS = 2
DANCER_COLORS = [(255, 140, 0), (200, 0, 200)]  # BGR: Dancer 1 blue, Dancer 2 purple
FOOT_COLORS = [(0, 220, 0), (0, 0, 255)]  # BGR: left green, right red


@dataclass
class Settings:
    model_name: str = "yolo11n-pose.pt"  # n=fastest; try yolo11s/m-pose for accuracy
    min_keypoint_conf: float = 0.3
    foot_extension: float = 0.15  # fraction of shin length to extend past ankle
    trail_length: int = 30  # frames of trail drawn behind each foot
    imgsz: int = 640


class _Camera:
    """How the camera moved between frames, from the background (everything
    except the people), so that panning isn't mistaken for steps."""

    def __init__(self, width):
        self.k = min(1.0, 480 / width)  # work on a small copy for speed
        self.prev = self.gray = None
        self.m = np.eye(2, 3)

    def update(self, frame, boxes):
        """Returns a 2x3 matrix mapping previous-frame pixels to this frame."""
        self.prev = self.gray
        small = cv2.resize(frame, None, fx=self.k, fy=self.k) if self.k < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.gray = gray
        m = np.eye(2, 3)
        if self.prev is not None:
            mask = np.full(gray.shape, 255, np.uint8)
            for x0, y0, x1, y1 in boxes * self.k:  # ignore the people, with a margin
                mx, my = 0.15 * (x1 - x0), 0.1 * (y1 - y0)
                mask[max(0, int(y0 - my)):int(y1 + my), max(0, int(x0 - mx)):int(x1 + mx)] = 0
            pts = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 8, mask=mask)
            if pts is not None and len(pts) >= 10:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None)
                good = st.ravel() == 1
                if good.sum() >= 10:
                    est, _ = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC,
                                                         ransacReprojThreshold=2.0)
                    if est is not None:
                        m = est
                        m[:, 2] /= self.k  # back to full-size pixels
        return m


def _detect(path, s: Settings, total, progress):
    """Pass 1: every person in every frame (keypoints, tracker ID, clothes colours),
    and the camera motion (N, 2, 3): previous frame -> this frame."""
    cap = cv2.VideoCapture(str(path))
    model = YOLO(s.model_name)
    camera = _Camera(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    frames, cams = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(frame, persist=True, imgsz=s.imgsz, verbose=False,
                          tracker="bytetrack.yaml", classes=[0])[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        cams.append(camera.update(frame, boxes))
        people = []
        if res.keypoints is not None and len(boxes):
            ids = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None \
                else np.full(len(boxes), -1)
            kxy = res.keypoints.xy.cpu().numpy()
            kconf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None \
                else np.ones(kxy.shape[:2])
            people = [Detection(int(i), xy, c, b) for i, xy, c, b in zip(ids, kxy, kconf, boxes)]
            describe_frame(frame, people, s.min_keypoint_conf)
        frames.append(people)
        if progress and total:
            progress(min(len(frames) / total, 1.0))
    cap.release()
    if not frames:
        raise ValueError("The video has no readable frames.")
    return frames, np.stack(cams)


def _track(path, s: Settings, total, progress):
    """Returns keypoints (N, 2, 17, 2) and confidences (N, 2, 17) (0 = not seen) of
    Dancer 1 and 2, camera motion (N, 2, 3), and a note (or None) about telling
    the dancers apart."""
    frames, cams = _detect(path, s, total, progress)
    # find the two dancers in every frame by their clothes and movement (identity.py)
    kp, conf, note = assign_dancers(frames, s.min_keypoint_conf)
    return kp, conf, cams, note


SHIN_TOLERANCE = 0.3  # an ankle this much nearer/further from its knee than usual is wrong


def _clean_ankles(ankle, knee, fps):
    """Remove wrong ankle points (N, 2) of one leg of one dancer. The pose model
    sometimes puts the ankle on a reflection in a shiny floor, on a wide trouser
    leg or on the partner's foot; each of those jumps would look like a step.
    1. The shin (knee to ankle) keeps about the same length: points where it is
       suddenly much longer or shorter than usual (over ~2 s) are dropped.
    2. A short median filter removes jumps that last only a frame or two."""
    shin = pd.Series(np.linalg.norm(ankle - knee, axis=1))
    usual = shin.rolling(max(3, round(2 * fps)), center=True, min_periods=3).median()
    bad = (np.abs(shin - usual) > SHIN_TOLERANCE * usual).to_numpy()
    ankle = np.where(bad[:, None], np.nan, ankle)
    win = max(3, round(0.1 * fps) | 1)
    return pd.DataFrame(ankle).rolling(win, center=True, min_periods=win // 2 + 1).median().to_numpy()


def _untangle(ankles, knees):
    """Undo the pose model's left/right swaps of one dancer's legs.

    Seen from the side, or with wide trousers, the model often swaps which leg it
    calls left and which right from one frame to the next; each swap would look
    like both feet jumping. Each foot is followed by continuity instead (it is
    where it was a frame ago, or close), and then each path is called left or
    right by what the model said most of the time.
    ankles, knees: (N, 2 sides, 2) for one dancer; returns them reordered."""
    n = len(ankles)
    order = np.zeros(n, int)  # 1 = this frame's labels are swapped
    last = [None, None]  # last known position of path 0 and path 1
    for f in range(n):
        a = ankles[f]
        seen = np.isfinite(a).all(axis=1)
        cur = 0
        if seen.all() and last[0] is not None and last[1] is not None:
            keep = np.linalg.norm(a[0] - last[0]) + np.linalg.norm(a[1] - last[1])
            swap = np.linalg.norm(a[0] - last[1]) + np.linalg.norm(a[1] - last[0])
            cur = int(swap < 0.7 * keep)  # clearly better swapped
        elif seen.sum() == 1 and last[0] is not None and last[1] is not None:
            i = int(np.argmax(seen))
            cur = int(np.linalg.norm(a[i] - last[1 - i]) < 0.7 * np.linalg.norm(a[i] - last[i]))
        order[f] = cur
        for side in range(2):
            if seen[side]:
                last[side ^ cur] = a[side]
    # majority: is path 0 mostly what the model called left?
    if order.mean() > 0.5:
        order = 1 - order
    idx = np.stack([order, 1 - order], axis=1)  # (n, 2): which model side feeds each path
    rows = np.arange(n)[:, None]
    return ankles[rows, idx], knees[rows, idx]


def _feet(kp, conf, s: Settings, fps: float = 30.0):
    """Estimated foot points (N, 2 dancers, 2 sides, xy); NaN where the ankle isn't seen."""
    pts = np.where((conf >= s.min_keypoint_conf)[..., None], kp, np.nan)
    feet = np.full(kp.shape[:2] + (2, 2), np.nan, np.float32)
    for d in range(kp.shape[1]):
        ankles, knees = _untangle(pts[:, d, [L_ANKLE, R_ANKLE]], pts[:, d, [L_KNEE, R_KNEE]])
        ankles = np.stack([_clean_ankles(ankles[:, side], knees[:, side], fps)
                           for side in range(2)], axis=1)
        extended = ankles + (ankles - knees) * s.foot_extension
        feet[:, d] = np.where(np.isnan(knees), ankles, extended)
    return feet


FONT = cv2.FONT_HERSHEY_SIMPLEX
ON_BEAT_COLOR, OFF_BEAT_COLOR = (80, 220, 80), (0, 165, 255)  # BGR green, orange
FLASH_S = 0.3  # how long a step's on/off-beat marker stays on screen


def _box(frame, x0, y0, bw, bh, color, k):
    roi = frame[y0:y0 + bh, x0:x0 + bw]
    roi[:] = (roi * 0.4).astype(roi.dtype)  # darken behind the text
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), color, max(2, int(3 * k)), cv2.LINE_AA)


def _text_centered(frame, text, cx, y, scale, color, thick):
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    cv2.putText(frame, text, (int(cx - tw / 2), int(y)), FONT, scale, color, thick, cv2.LINE_AA)


def _draw_count(frame, count, beat_age, k):
    """Music count, top centre. It flashes white right on the beat."""
    w = frame.shape[1]
    bw, bh = int(110 * k), int(110 * k)
    x0, y0 = (w - bw) // 2, int(12 * k)
    color = (255, 255, 255) if beat_age < 0.08 else (200, 200, 200)
    _box(frame, x0, y0, bw, bh, color, k)
    _text_centered(frame, "count", w / 2, y0 + 22 * k, 0.55 * k, color, max(1, int(1.5 * k)))
    _text_centered(frame, str(count) if count else "-", w / 2, y0 + bh - 18 * k,
                   2.4 * k, color, max(2, int(5 * k)))


def _draw_dancer_box(frame, d, steps, turns, last, k):
    """Dancer 1 top-left, Dancer 2 top-right: running totals and the last step."""
    w = frame.shape[1]
    bw, bh, m = int(150 * k), int(110 * k), int(12 * k)
    x0 = m if d == 0 else w - m - bw
    color = DANCER_COLORS[d]
    _box(frame, x0, m, bw, bh, color, k)
    small, thin = 0.5 * k, max(1, int(1.5 * k))
    cv2.putText(frame, f"Dancer {d + 1}", (x0 + int(8 * k), m + int(24 * k)), FONT, 0.65 * k,
                color, max(1, int(2 * k)), cv2.LINE_AA)
    cv2.putText(frame, f"steps {steps}", (x0 + int(8 * k), m + int(50 * k)), FONT, small,
                (230, 230, 230), thin, cv2.LINE_AA)
    cv2.putText(frame, f"spins {turns}", (x0 + int(8 * k), m + int(72 * k)), FONT, small,
                (230, 230, 230), thin, cv2.LINE_AA)
    if last is not None:
        label, c = ("on beat", ON_BEAT_COLOR) if last.on_beat else \
            (("early" if last.offset < 0 else "late"), OFF_BEAT_COLOR)
        cv2.putText(frame, label, (x0 + int(8 * k), m + int(98 * k)), FONT, 0.6 * k, c,
                    max(1, int(2 * k)), cv2.LINE_AA)


def _render(src, dst, kp, conf, feet, r: TimingResult, s: Settings, progress):
    """Pass 2: draw labels, foot markers, trails, the music count and each
    dancer's steps (green ring = on the beat, orange = off the beat)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    present = [d.dancer - 1 for d in r.dancers]
    trails = [[deque(maxlen=max(1, s.trail_length)) for _ in range(2)] for _ in range(MAX_DANCERS)]
    k = min(w, h) / 720 * 1.3  # text size relative to the picture
    side_of = {"left": 0, "right": 1}
    n = len(kp)

    for f in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        t = f / fps
        for d in range(MAX_DANCERS):
            color = DANCER_COLORS[d]
            for side in range(2):
                p = feet[f, d, side]
                trails[d][side].append(None if np.isnan(p).any() else tuple(map(int, p)))
            seen = conf[f, d] >= s.min_keypoint_conf
            if seen.any():  # label above the head
                top = kp[f, d][seen]
                cv2.putText(frame, f"Dancer {d + 1}",
                            (int(top[:, 0].min()), max(int(top[:, 1].min()) - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            for side, trail in enumerate(trails[d]):
                pts, fc = list(trail), FOOT_COLORS[side]
                for j in range(1, len(pts)):
                    if pts[j - 1] is not None and pts[j] is not None:
                        cv2.line(frame, pts[j - 1], pts[j], fc, max(1, int(4 * j / len(pts))),
                                 cv2.LINE_AA)
                if pts and pts[-1] is not None:
                    cv2.circle(frame, pts[-1], 9, color, -1, cv2.LINE_AA)
                    cv2.circle(frame, pts[-1], 9, fc, 3, cv2.LINE_AA)

        # steps that just landed: a ring around the foot, green on the beat, orange off it
        for st in r.steps:
            if 0 <= t - st.time < FLASH_S:
                p = feet[f, st.dancer - 1, side_of[st.foot]]
                if not np.isnan(p).any():
                    c = ON_BEAT_COLOR if st.on_beat else OFF_BEAT_COLOR
                    grow = int(14 + 30 * (t - st.time) / FLASH_S)
                    cv2.circle(frame, tuple(map(int, p)), grow, c, 3, cv2.LINE_AA)

        beat = int(np.searchsorted(r.beats, t, side="right")) - 1
        if beat >= 0 and t < r.beats[-1] + 60 / r.bpm:
            _draw_count(frame, r.beat_counts[beat], t - r.beats[beat], k)
        for d in present:
            done = [x for x in r.steps if x.dancer == d + 1 and x.time <= t]
            last = done[-1] if done and t - done[-1].time < FLASH_S * 2 else None
            spins = sum(1 for x in r.turns if x.dancer == d + 1 and x.end <= t)
            if any(x.dancer == d + 1 and x.start <= t < x.end for x in r.turns):
                seen = conf[f, d] >= s.min_keypoint_conf
                if seen.any():
                    top = kp[f, d][seen]
                    cv2.putText(frame, "SPIN", (int(top[:, 0].min()), max(int(top[:, 1].min()) - 40, 50)),
                                FONT, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
            _draw_dancer_box(frame, d, len(done), spins, last, k)
        writer.write(frame)
        if progress:
            progress((f + 1) / n)
    cap.release()
    writer.release()


def _to_h264(original: Path, drawn: Path, dst: Path):
    """Re-encode the drawn video to H.264 so it plays in browsers, with the
    original sound added back (OpenCV writes pictures only)."""
    import imageio_ffmpeg

    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(drawn),
         "-i", str(original), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(dst)],
        check=True,
    )


_TRACK_CACHE: dict = {}


def analyze_video(
    input_path: str | Path,
    output_video: str | Path,
    settings: Settings | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> TimingResult:
    """Process a salsa video: writes the annotated MP4 and returns the timing
    analysis.
    progress(fraction, message) is called as work proceeds."""
    s = settings or Settings()
    input_path, output_video = Path(input_path), Path(output_video)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    y = load_audio(input_path)  # first, so a silent video fails fast
    music = beats_from_signal(y) if y is not None else None
    if music is None:
        raise ValueError("The video has no music (or it is too quiet or too short), "
                         "so there is no beat to compare the steps with.")
    beats, period = music
    if progress:
        progress(0.0, "Finding count 1 in the music...")
    counts, _, count_note = music_count(y, beats)  # the count comes from the music only

    def report(lo, hi, msg):
        return (lambda p: progress(lo + (hi - lo) * p, msg)) if progress else None

    # tracking is the slow part: keep it, so a second run (e.g. other settings) is quick
    key = (hashlib.sha1(input_path.read_bytes()).hexdigest(), s.model_name, s.imgsz,
           s.min_keypoint_conf)
    if key not in _TRACK_CACHE:
        _TRACK_CACHE.clear()  # keep only the last video
        _TRACK_CACHE[key] = _track(input_path, s, total,
                                   report(0.0, 0.8, "Finding the dancers' feet..."))
    kp, conf, cams, id_note = _TRACK_CACHE[key]
    feet = _feet(kp, conf, s, fps)
    if progress:
        progress(0.8, "Comparing the steps with the music...")
    result = analyze_timing(kp, conf, feet, cams, s.min_keypoint_conf, fps, beats, period,
                            counts, count_found=count_note is None)
    if count_note:
        result.notes.append(count_note)
    if id_note:
        result.notes.append(id_note)

    raw_out = output_video.with_suffix(".raw.mp4")
    _render(input_path, raw_out, kp, conf, feet, result, s,
            report(0.8, 0.97, "Drawing the video..."))
    if progress:
        progress(0.97, "Finishing the video...")
    _to_h264(input_path, raw_out, output_video)
    raw_out.unlink(missing_ok=True)
    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Check whether salsa dancers step on the beat of the music.")
    ap.add_argument("video")
    ap.add_argument("-o", "--output", default="output.mp4")
    ap.add_argument("--model", default=Settings.model_name)
    args = ap.parse_args()

    r = analyze_video(args.video, args.output, Settings(model_name=args.model),
                      progress=lambda p, msg: print(f"\r{p:6.1%} {msg:<40}", end="", flush=True))
    print(f"\n\nMusic: {r.bpm:.0f} beats per minute")
    for d in r.dancers:
        print(f"Dancer {d.dancer}: {d.steps} steps, {d.turns} spins, "
              + (f"{d.on_beat:.0%} on the beat" if d.on_beat is not None else "timing unknown")
              + (f", on average {abs(d.mean_offset_ms):.0f} ms "
                 f"{'early' if d.mean_offset_ms < 0 else 'late'}" if d.mean_offset_ms is not None else ""))
    if r.sync is not None:
        print(f"The partners do the same thing on {r.sync:.0%} of the beats.")
    for note in r.notes:
        print(" -", note)
    print(f"Saved {args.output}")
