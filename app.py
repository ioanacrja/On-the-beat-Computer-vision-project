"""Streamlit UI: upload a salsa video and find out whether the dancers step on
the beat of the music.

Run with:  streamlit run app.py   (or double-click "Start Dance Tracker.bat")
"""

import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from feet_tracker import Settings, analyze_video
from report import make_report

QUALITY = {
    "Fast (good for a quick look)": "yolo11n-pose.pt",
    "Balanced": "yolo11s-pose.pt",
    "Most accurate (slowest)": "yolo11m-pose.pt",
}
DANCER_NAMES = {1: ":blue[**Dancer 1**] (blue, top-left)",
                2: ":violet[**Dancer 2**] (purple, top-right)"}

st.set_page_config(page_title="On the beat?", page_icon="💃", layout="wide")
# while the app is busy, Streamlit shows changing sports icons in the top-right
# corner; there is no setting for it, so CSS swaps them for a dancer
st.markdown("""<style>
[data-testid="stStatusWidgetRunningIcon"] > * { display: none !important; }
[data-testid="stStatusWidgetRunningIcon"]::before {
    content: "💃"; font-size: 1.4rem; line-height: 1; display: inline-block;
    animation: dance-sway 0.7s ease-in-out infinite alternate;
}
@keyframes dance-sway { from { transform: rotate(-12deg); } to { transform: rotate(12deg); } }
</style>""", unsafe_allow_html=True)
st.title("💃 On the beat?")
st.caption("Upload a salsa video of one dancer or a couple. The program finds the "
           "beat in the music, follows the dancers' feet, and checks whether their steps "
           "land on the beat. It also counts steps and spins.")

# ---------- Sidebar: settings ----------
with st.sidebar:
    st.header("Settings")
    quality = st.radio("Speed or accuracy?", list(QUALITY), index=1,
                       help="The model is downloaded automatically the first time you use it.")
    with st.expander("Advanced"):
        conf = st.slider("How sure the model must be to mark a foot", 0.0, 1.0, 0.3, 0.05,
                         help="Higher = fewer but more reliable markers.")
        ext = st.slider("Move marker from ankle toward the toes", 0.0, 0.4, 0.15, 0.05,
                        help="0 = mark the ankle itself.")
        trail = st.slider("Length of the motion trail (frames)", 0, 120, 30, 5,
                          help="0 = no trail.")
    st.divider()
    st.markdown("**For best results**\n- Whole body and feet in view\n"
                "- Camera kept still (on a tripod or propped up)\n"
                "- Music recorded live, not added afterwards\n"
                "- At least 20–30 seconds of dancing\n- Good light, no heavy blur")

# ---------- Step 1: upload ----------
st.subheader("1. Choose a video")
uploaded = st.file_uploader("Drag a video here or click Browse",
                            type=["mp4", "mov", "avi", "mkv", "webm"],
                            key=f"upload_{st.session_state.get('upload_round', 0)}")
if uploaded is None:
    st.info("Upload a video of one dancer or a couple dancing salsa to get started.")
    st.stop()
with st.expander("Preview the uploaded video", expanded=False):
    st.video(uploaded)

# ---------- Step 2: analyze ----------
st.subheader("2. Analyze")
if st.button("▶ Check the timing", type="primary", width="stretch"):
    workdir = Path(tempfile.mkdtemp(prefix="dance_"))
    src = workdir / uploaded.name
    src.write_bytes(uploaded.getbuffer())
    out = workdir / "annotated.mp4"

    bar = st.progress(0.0, text="Starting... (the first run downloads the model)")
    settings = Settings(model_name=QUALITY[quality], min_keypoint_conf=conf,
                        foot_extension=ext, trail_length=trail)
    try:
        result = analyze_video(src, out, settings,
                               progress=lambda p, msg: bar.progress(min(p, 1.0), text=f"{msg} {p:.0%}"))
    except Exception as e:  # show a friendly message instead of a stack trace
        bar.empty()
        st.error(f"Sorry, the video could not be analyzed: {e}")
        st.stop()
    bar.empty()
    st.session_state["result"] = (uploaded.name, out.read_bytes(), result)

saved = st.session_state.get("result")
if not saved or saved[0] != uploaded.name:
    st.caption("Click the button above. Analysis takes a few times as long as the video "
               "on a normal computer.")
    st.stop()

# ---------- Step 3: results ----------
_, video_bytes, r = saved
st.subheader("3. Result")
for note in r.notes:
    st.warning(note)

st.markdown(f"**Music:** {r.bpm:.0f} beats per minute · {len(r.beats)} beats · "
            "the count (1-8) is taken from the music")
if r.dancers:
    cols = st.columns(len(r.dancers) + (r.sync is not None))
    for col, d in zip(cols, r.dancers):
        with col:
            st.markdown(DANCER_NAMES[d.dancer])
            st.metric("Steps on the beat", f"{d.on_beat:.0%}" if d.on_beat is not None else "–",
                      help="A step is on the beat if the foot lands within a quarter of a "
                           "beat of the music's beat.")
            if d.mean_offset_ms is not None:
                word = "early" if d.mean_offset_ms < 0 else "late"
                st.caption(f"On average **{abs(d.mean_offset_ms):.0f} ms {word}**, "
                           f"varying by ±{d.spread_ms or 0:.0f} ms.")
            st.markdown(f"- {d.steps} step{'s' * (d.steps != 1)}\n"
                        f"- {d.turns} spin{'s' * (d.turns != 1)}\n"
                        f"- {d.beats_danced} beats of dancing")
            if d.pattern is not None:
                st.markdown(f"- pauses on 4 and 8: {d.pattern:.0%} of the time")
    if r.sync is not None:
        with cols[-1]:
            st.markdown("**Partners together**")
            st.metric("Same step on the same beat", f"{r.sync:.0%}",
                      help="On how many beats both dancers do the same thing: both step, "
                           "or both pause.")

# ---------- timeline ----------
if r.steps:
    st.markdown("**Timeline:** grey lines are the music's beats (darker on 1 and 5); each dot "
                "is a foot landing, green on the beat and orange off it. Drag to scroll, "
                "scroll to zoom.")
    steps = pd.DataFrame([{
        "time (s)": s.time, "dancer": f"Dancer {s.dancer}", "foot": s.foot,
        "timing": "on the beat" if s.on_beat else "off the beat",
        "offset (ms)": round(1000 * s.offset), "count": int(r.beat_counts[s.beat]),
    } for s in r.steps])
    beats = pd.DataFrame({"time (s)": r.beats, "count": r.beat_counts,
                          "one": [c in (1, 5) for c in r.beat_counts]})
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    x = alt.X("time (s):Q", scale=alt.Scale(domain=[0, min(15, float(r.beats[-1]))]))
    rules = alt.Chart(beats).mark_rule().encode(
        x=x, opacity=alt.condition("datum.one", alt.value(0.6), alt.value(0.15)),
        tooltip=["count"])
    dots = alt.Chart(steps).mark_point(filled=True, size=70).encode(
        x="time (s):Q", y=alt.Y("dancer:N", title=None),
        color=alt.Color("timing:N", scale=alt.Scale(domain=["on the beat", "off the beat"],
                                                    range=["#2e9e44", "#f08c00"])),
        tooltip=["time (s)", "dancer", "foot", "count", "offset (ms)"])
    layers = [rules, dots]
    if r.turns:
        spins = pd.DataFrame([{"start": t.start, "end": t.end, "dancer": f"Dancer {t.dancer}"}
                              for t in r.turns])
        layers.insert(1, alt.Chart(spins).mark_bar(opacity=0.25, color="#7048e8").encode(
            x="start:Q", x2="end:Q", y="dancer:N", tooltip=["start", "end"]))
    st.altair_chart(alt.layer(*layers).add_params(zoom).properties(height=180),
                    width="stretch")
    st.caption("Purple bars are spins.")

st.video(video_bytes)


def _next_video():
    """Forget this video and its result, and empty the upload box."""
    st.session_state.pop("result", None)
    st.session_state["upload_round"] = st.session_state.get("upload_round", 0) + 1


c1, c2, c3 = st.columns(3)
c1.download_button("⬇ Download the annotated video", video_bytes, "dance_timing.mp4", "video/mp4",
                   width="stretch",
                   help="Download the annotated video: the count, the step markers and the "
                        "dancers' boxes, with the music.")
c2.download_button("⬇ Download the results as an image", make_report(r, uploaded.name),
                   "dance_results.png", "image/png", width="stretch",
                   help="Download the results as an image (PNG): the tempo, each "
                        "dancer's numbers, the partners' sync and a timeline of the whole video.")
c3.button("🔄 Try next video", on_click=_next_video, width="stretch",
          help="Try next video: clears this video and its result so you can upload another one.")
