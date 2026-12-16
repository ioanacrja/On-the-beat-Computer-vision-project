"""Music beat and tempo from the video's sound track (NumPy only).

The music is the reference clock: it says *when* the beats are. Vision
(timing.py) then measures what the dancers' feet do relative to those beats.

1. Onsets: spectral flux (how much new sound starts), every ~23 ms.
2. Tempo: the strongest periodicity in salsa's usual tempo range.
3. Beats: a dynamic-programming beat tracker (Ellis 2007).
4. Steady grid: a recorded song keeps its tempo, so the beats are evened out
   (a straight line fitted through the beats around each one).
5. Fine alignment: the grid is shifted onto the sharp attacks of the sound,
   measured every ~6 ms.
6. Count (music_count): where 1 is, from a neural network that hears where
   bars start (Beat This!), decided once for the whole song.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512  # ~23 ms per onset frame
N_FFT = 2048


def load_audio(path: str | Path) -> np.ndarray | None:
    """Mono float audio at SR Hz, or None if the video has no sound."""
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn",
           "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError:
        return None
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    return y if len(y) > 5 * SR and np.abs(y).max() > 1e-3 else None


def onset_envelope(y: np.ndarray) -> np.ndarray:
    """Spectral flux: how much new sound energy starts in each ~23 ms frame."""
    n = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(y[idx] * np.hanning(N_FFT), axis=1))
    spec = spec[:, : int(N_FFT * 8000 / SR)]  # up to 8 kHz: drums, guitar, guira
    logspec = np.log1p(100 * spec)
    flux = np.maximum(np.diff(logspec, axis=0, prepend=logspec[:1]), 0).sum(axis=1)
    k = int(SR / HOP)  # remove the slow loudness changes (~1 s)
    flux = flux - np.convolve(flux, np.ones(k) / k, "same")
    return np.maximum(flux, 0)


def autocorrelation(x: np.ndarray) -> np.ndarray:
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(f * np.conj(f))[: len(x)]
    return ac / ac[0] if ac[0] > 0 else ac


def tempo_candidates(env: np.ndarray, rate: float, lo_s=0.2, hi_s=1.3, top=6):
    """Strongest periodicities (period in seconds, strength), best first."""
    ac = autocorrelation(env)
    lo, hi = int(lo_s * rate), min(int(hi_s * rate), len(ac) - 2)
    peaks = []
    for l in range(max(lo, 1), hi + 1):
        if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > 0:
            a, b, c = ac[l - 1], ac[l], ac[l + 1]
            d = a - 2 * b + c
            peaks.append(((l + (0.5 * (a - c) / d if d < 0 else 0)) / rate, float(b)))
    return sorted(peaks, key=lambda p: -p[1])[:top]


# Usual tempo of salsa, in beats per minute. The beat period is searched only in
# this range: this avoids picking the half-beat or the bar instead of the beat.
SALSA_BPM = (150, 230)


@functools.lru_cache(maxsize=1)
def _downbeat_model():
    """Beat This! (Foscarin et al., ISMIR 2024): a neural network trained on many
    kinds of music to find beats and the first beat of each bar. Downloaded the
    first time (then kept on the computer)."""
    from beat_this.inference import Audio2Frames

    return Audio2Frames(checkpoint_path="final0", device="cpu")


def music_count(y, beats):
    """Number the beats 1-8 from the music alone.

    The model gives, for every moment of the song, how likely it is to be the
    first beat of a bar. That is read at each beat, summed over the WHOLE song for
    each of the 8 positions, and the best position becomes 1. The count is decided
    once, so it simply runs 1-8 and never jumps.
    Returns (counts per beat, how sure 0..1, a note or None)."""
    k = np.arange(len(beats))
    try:
        import torch

        _, downbeat_logits = _downbeat_model()(y, SR)
        prob = torch.sigmoid(downbeat_logits).numpy()  # 50 values per second
    except Exception as e:  # no model (e.g. no internet the first time)
        return k % 8 + 1, 0.0, (f"The count's 1 couldn't be found in the music ({e}); "
                                "it starts on the first beat.")
    frame = np.round(np.asarray(beats) * 50).astype(int)
    at_beat = np.array([prob[max(0, f - 3):f + 4].max() if f < len(prob) else 0.0
                        for f in frame])  # strongest value within +-70 ms
    score = np.array([at_beat[k % 8 == p].mean() if (k % 8 == p).any() else 0 for p in range(8)])
    one = int(np.argmax(score))
    second = np.sort(score)[-2]
    sure = float((score[one] - second) / score[one]) if score[one] > 0 else 0.0
    note = None
    if sure < 0.1:
        note = "The music doesn't make it clear where count 1 is, so the count may be off."
    return (k - one) % 8 + 1, sure, note


def music_beats(path):
    """Beat times (s) and beat period (s) from the sound, or None if there is no
    usable sound."""
    y = load_audio(path)
    if y is None:
        return None
    return beats_from_signal(y)


def beats_from_signal(y):
    """music_beats for an already loaded sound (mono, SR Hz)."""
    from rhythm import _track_beats  # same DP beat tracker as for the feet

    env = onset_envelope(y)
    rate = SR / HOP
    cands = tempo_candidates(env, rate, top=10)
    if not cands:
        return None
    lo, hi = 60 / SALSA_BPM[1], 60 / SALSA_BPM[0]
    in_range = [p for p in cands if lo <= p[0] <= hi]
    if in_range:
        period = in_range[0][0]
    else:  # fold the strongest periodicity into the range (x2 or /2)
        period = cands[0][0]
        while period > hi:
            period /= 2
        while period < lo:
            period *= 2
    beats = _track_beats(env, period * rate) / rate
    beats = _steady_grid(beats, period)
    beats = _steady_grid(beats + _fine_offsets(y, beats), period)  # align, then even out again
    beats = beats[(beats >= 0) & (beats <= len(y) / SR)]
    return beats, float(np.median(np.diff(beats)))


def _steady_grid(beats, period, half_window=8):
    """A recorded song keeps a steady tempo, but the beat tracker's beats wobble
    (each one snaps to the nearest strong sound, at ~23 ms resolution). Fit a
    straight line (time = start + n x period) through the beats around each beat,
    so the beats are evenly spaced but can still follow slow tempo changes."""
    if len(beats) < 4:
        return beats
    # number the beats, allowing for a beat the tracker skipped
    gaps = np.maximum(1, np.round(np.diff(beats) / period)).astype(int)
    k = np.r_[0, np.cumsum(gaps)]
    out = []
    for i in range(k[-1] + 1):
        near = np.abs(k - i) <= half_window
        slope, start = np.polyfit(k[near], beats[near], 1)
        out.append(start + slope * i)
    return np.array(out)


def _fine_offsets(y, beats, max_shift=0.08, half_window=8):
    """Line the beats up with the sharp attacks in the sound (drums, claves),
    measured every ~6 ms. Each beat gets the shift (within +-80 ms) that best fits
    the beats around it, so the alignment can differ along the song.
    Returns one shift in seconds per beat."""
    hop, nfft = 128, 512
    n = 1 + (len(y) - nfft) // hop
    if n < 2:
        return np.zeros(len(beats))
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.log1p(100 * np.abs(np.fft.rfft(y[idx] * np.hanning(nfft), axis=1)))
    flux = np.maximum(np.diff(spec, axis=0, prepend=spec[:1]), 0).sum(axis=1)
    times = (np.arange(n) * hop + nfft / 2) / SR  # the middle of each window
    shifts = np.arange(-max_shift, max_shift + 1e-9, hop / SR)
    # strength of the sound at every beat, for every possible shift: (shifts, beats)
    at = np.array([np.interp(beats + s, times, flux) for s in shifts])
    kernel = np.ones(2 * half_window + 1)
    local = np.array([np.convolve(row, kernel, "same") for row in at])  # sum over nearby beats
    return shifts[np.argmax(local, axis=0)]
