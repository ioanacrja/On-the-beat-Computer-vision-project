# On the beat? (Dance Feet Tracker)

Upload a video of one dancer or a couple dancing **salsa**. The program finds
the beat in the music, follows each
dancer's feet, and checks whether their steps land on the beat. It also counts
steps and spins, and measures how well the partners move together.

## Run it

Double-click **Start Dance Tracker.bat**. The first time, it sets everything up,
and then it opens the app in your browser. Keep the black window open while you
use the app, and close it when you're done.

Or from a terminal:

```powershell
.\.venv\Scripts\streamlit run app.py                                 # the app
.\.venv\Scripts\python feet_tracker.py my_dance.mp4 -o out.mp4        # command line
```

## What you get

- The video with the music's **count** at the top, each dancer's feet marked
  (left = green, right = red), and a ring every time a foot lands: **green on
  the beat, orange off it**. Each dancer has a box with their running number of
  steps and spins: **Dancer 1 blue, top-left**, **Dancer 2 purple, top-right**.
- For each dancer: the share of steps on the beat, whether they tend to be
  early or late (in milliseconds), steps, spins, and how often they pause
  on 4 and 8.
- How often the two partners do the same thing on the same beat.
- A timeline of all beats, steps and spins, and a downloadable image (PNG)
  with all the results (`report.py`).

## How it works

The music is the clock; vision measures the dancers against it.

1. **Music beat** (`audio.py`): spectral flux of the sound track gives the
   onsets, their autocorrelation gives the tempo (searched only in salsa's
   usual range, 150–230 BPM), and a
   dynamic-programming beat tracker (Ellis 2007) places the beats.
2. **Pose and tracking** (`feet_tracker.py`): YOLO11-pose finds up to two people
   and their body keypoints, and ByteTrack keeps each person's identity. Each
   foot point is the ankle pushed slightly along the knee→ankle line. The
   camera's own motion is estimated from the background (optical flow on
   everything except the people) and removed.
3. **Who is who** (`identity.py`): the tracker can swap the dancers when they
   come close or pass each other, so the program finds them again in every
   frame by their clothes. Every detected person's top and bottom are
   described by colour histograms (Lab colours, inside the body outline from
   the keypoints, leaving out pixels where another person overlaps). The two
   dancers' looks are learned from frames where they are clearly apart
   (**Dancer 1 = the one on the left the first time they are apart**). Then a
   Viterbi pass over the whole video picks, in every frame, which person is
   Dancer 1 and which is Dancer 2: looking like the dancer's clothes is
   rewarded, jumping between places is penalized, and colours seen while the
   dancers overlap count for less. Bystanders don't look like either dancer
   and are left out. This needs the dancers to wear different colours.
4. **Steps** (`timing.py`): first the foot points are cleaned (`feet_tracker.py`):
   the model's left/right swaps of a dancer's legs are undone by following each
   foot from frame to frame, and ankle points whose shin length suddenly
   changes (e.g. put on a reflection in a shiny floor) are dropped. Then each
   foot's speed is measured in leg-lengths per second. A foot is **planted**
   when it is still (slower than most of that dancer's frames, so the level
   adapts to how much their keypoints jitter). A **step** is the foot lifting
   and being planted again; it happens when it lands. Since the app is for
   salsa only, coming back down on the same spot also counts as a step. Movements
   much smaller than the dancer's usual step are ignored, and two feet landing
   within half a beat count as one step.
5. **Timing**: each landing is compared with the nearest beat. Within a quarter
   of a beat = on the beat; the signed offset says early or late.
6. **Count** (`audio.music_count`): taken from the music only, never from the
   dancers. A neural network trained on many songs (Beat This!, Foscarin et
   al., ISMIR 2024) says, for every moment, how likely it is to be the first
   beat of a bar. That is read at each of our beats and averaged over the whole
   song for each of the 8 positions; the strongest becomes 1. The count is
   decided once, so it always runs 1-2-...-8 and never jumps. The dancers are
   then judged against it (e.g. whether they pause on 4 and 8). The model is
   downloaded the first time.
7. **Spins**: when a dancer faces away, their left shoulder is on the left of the
   picture and their nose is hidden. Clearly facing away and back again (not
   just shoulders seen edge-on from the side) within 0.25–1.2 s is a spin.

The thresholds are at the top of `timing.py`. They are first guesses and
should be tuned on videos where you know the answer (count the steps by hand
on a few short clips and compare with the timeline).

`rhythm.py` is the earlier vision-only version that tried to tell salsa from
bachata from the feet alone. The app only uses its helper functions (beat
tracker, body scale), not its verdict.

## Limits

- The music must be the sound recorded while they danced. If the song was
  added later in an editor, it may not be in sync with the picture.
- Count 1 comes from the music. In salsa, 1 and 5 sound very much alike, so
  the count can be off by 4 on some songs; if the music gives no clear answer
  the app says so.
- Salsa percussion is often strongest on the "and" between beats; the beat
  tracker can then be half a beat off.
- In the salsa basic, the steps on 2 and 6 are weight changes in place: the
  foot hardly moves, so many of them are not seen. The step count is mostly
  the travelling steps (about 4 per 8 counts).
- A dancer hidden behind the partner (e.g. camera in line with the couple)
  can't be measured; the app says so.
- Works best with a still camera, the feet clearly in view, and 20+ seconds
  of dancing. Turns, styling, long skirts, grass and dancers overlapping all
  add noise. Spin counting is approximate.
