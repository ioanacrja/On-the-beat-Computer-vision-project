"""One image (PNG) with the results shown in the app: tempo, each
dancer's numbers, the partners' sync, and a timeline of the whole video."""

from __future__ import annotations

import io
import textwrap

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from timing import TimingResult  # noqa: E402

INK, MUTED, GRID, SURFACE = "#1f2328", "#59636e", "#d0d7de", "#ffffff"
ON_BEAT, OFF_BEAT = "#2563c9", "#d9480f"  # blue / orange: safe for colour-blind readers
SPIN = "#b197fc"
DANCER_COLORS = {1: "#008cff", 2: "#c800c8"}  # the same as the boxes in the video


def _n(count, word):
    return f"{count} {word}" + ("" if count == 1 else "s")


def _dancer_panel(ax, r: TimingResult, d):
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0.9), 0.035, 0.07, color=DANCER_COLORS[d.dancer],
                           transform=ax.transAxes, clip_on=False))
    ax.text(0.05, 0.935, f"Dancer {d.dancer}", fontsize=13, weight="bold", color=INK,
            va="center", transform=ax.transAxes)
    big = f"{d.on_beat:.0%}" if d.on_beat is not None else "–"
    ax.text(0, 0.6, big, fontsize=30, weight="bold", color=INK, transform=ax.transAxes)
    ax.text(0, 0.5, "steps on the beat", fontsize=10, color=MUTED, transform=ax.transAxes)
    lines = []
    if d.mean_offset_ms is not None:
        word = "early" if d.mean_offset_ms < 0 else "late"
        lines.append(f"On average {abs(d.mean_offset_ms):.0f} ms {word} (± {d.spread_ms or 0:.0f} ms)")
    lines += [_n(d.steps, "step"), _n(d.turns, "spin"),
              f"{_n(d.beats_danced, 'beat')} of dancing"]
    if d.pattern is not None:
        lines.append(f"Pauses on 4 and 8: {d.pattern:.0%} of the time")
    for i, line in enumerate(lines):
        ax.text(0, 0.36 - i * 0.1, line, fontsize=10.5, color=INK, transform=ax.transAxes)


def _sync_panel(ax, r: TimingResult):
    ax.axis("off")
    ax.text(0, 0.935, "Partners together", fontsize=13, weight="bold", color=INK, va="center",
            transform=ax.transAxes)
    ax.text(0, 0.6, f"{r.sync:.0%}", fontsize=30, weight="bold", color=INK, transform=ax.transAxes)
    ax.text(0, 0.5, "same step on the same beat", fontsize=10, color=MUTED, transform=ax.transAxes)
    ax.text(0, 0.36, "Both step, or both pause.", fontsize=10.5, color=INK, transform=ax.transAxes)


def _timeline(ax, r: TimingResult):
    dancers = [d.dancer for d in r.dancers]
    rows = {d: i for i, d in enumerate(reversed(dancers))}  # Dancer 1 on top
    end = float(r.beats[-1]) + 60 / r.bpm
    for t, c in zip(r.beats, r.beat_counts):  # beats: darker on 1
        ax.axvline(t, color=GRID if c != 1 else MUTED, lw=0.6 if c != 1 else 1.0, zorder=0)
    for t in r.turns:
        if t.dancer in rows:
            ax.add_patch(Rectangle((t.start, rows[t.dancer] - 0.32), t.end - t.start, 0.64,
                                   color=SPIN, alpha=0.5, lw=0, zorder=1))
    for s in r.steps:
        if s.dancer not in rows:
            continue
        color = ON_BEAT if s.on_beat else OFF_BEAT
        marker = "o" if s.on_beat else "X"
        ax.scatter(s.time, rows[s.dancer], s=46, marker=marker, color=color,
                   edgecolors=SURFACE, linewidths=1.2, zorder=3)  # surface ring between marks
    ax.set_yticks(list(rows.values()), [f"Dancer {d}" for d in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, end)
    ax.set_xlabel("time (seconds)", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Timeline: every step against the music's beats (darker lines = count 1)",
                 loc="left", fontsize=11.5, color=INK, pad=10)
    legend = [Line2D([], [], marker="o", ls="", color=ON_BEAT, label="step on the beat", ms=8),
              Line2D([], [], marker="X", ls="", color=OFF_BEAT, label="step off the beat", ms=8),
              Patch(color=SPIN, alpha=0.5, label="spin")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3,
              frameon=False, fontsize=10, labelcolor=INK)


def make_report(r: TimingResult, video_name: str = "") -> bytes:
    """The results as a PNG image."""
    panels = len(r.dancers) + (r.sync is not None)
    notes = [textwrap.fill("⚠ " + n, 150) for n in r.notes]
    note_h = 0.28 * sum(n.count("\n") + 1 for n in notes)
    fig = plt.figure(figsize=(14, 7.6 + note_h), dpi=130, facecolor=SURFACE)
    top = 1 - (1.05 + note_h) / (7.6 + note_h)  # room for the header and the notes
    grid = fig.add_gridspec(2, max(panels, 1), height_ratios=[1.15, 1], top=top, bottom=0.14,
                            left=0.08, right=0.97, hspace=0.45, wspace=0.12)

    fig.text(0.04, 1 - 0.3 / (7.6 + note_h), "On the beat? · Salsa", fontsize=18,
             weight="bold", color=INK, va="top")
    sub = [f"Music: {r.bpm:.0f} beats per minute, {len(r.beats)} beats"]
    if video_name:
        sub.insert(0, video_name)
    fig.text(0.04, 1 - 0.72 / (7.6 + note_h), "   ·   ".join(sub), fontsize=10.5, color=MUTED,
             va="top")
    for i, n in enumerate(notes):
        fig.text(0.04, 1 - (1.0 + 0.28 * i) / (7.6 + note_h), n, fontsize=10, color="#9a6700",
                 va="top")

    for i, d in enumerate(r.dancers):
        _dancer_panel(fig.add_subplot(grid[0, i]), r, d)
    if r.sync is not None:
        _sync_panel(fig.add_subplot(grid[0, panels - 1]), r)
    if r.steps:
        _timeline(fig.add_subplot(grid[1, :]), r)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE)
    plt.close(fig)
    return buf.getvalue()
