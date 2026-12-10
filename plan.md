# MoveMatch — Project Plan: Dance Teaching App with Pose Comparison

_Last updated: 2026-12-09_

## 1. Goal

A **website** for dance students (prototype runs locally in the browser). The student picks a **pre-recorded teacher video**, the video plays,
and the student dances along **live in front of their webcam**. The app detects the student's pose,
compares it with the teacher's pose at the same moment, and shows whether the student is in the
correct pose.

**Feedback in this version**
- **Coloured skeleton:** each body part on the student's skeleton is green (matches the teacher),
  yellow (close) or red (wrong), updated live.
- **Live score:** a percentage match that updates continuously while dancing.

**Decisions made**
| Question | Decision |
|---|---|
| Platform | **Website prototype** (changed from desktop app on 2026-12-09). Runs locally in the browser |
| Teacher videos | AIST dataset clips for now; own teacher recordings later |
| Feedback | Coloured skeleton + live score (text hints and end-of-session report are future work) |

## 2. How it works

**Split between Python and the browser**
- **Python (offline, once):** prepare teacher videos and teacher poses, and test/tune the scoring.
- **Browser (live):** play the teacher video with music, run MediaPipe on the webcam, compare poses,
  and draw the coloured skeleton and score. No server-side processing: the webcam video never leaves
  the student's computer, and there is no network lag.
- Teacher poses come from MediaPipe 1.3.0 in Python and student poses from MediaPipe 1.3.0 in the
  browser (same version, same model file), so they are directly comparable.
- The scoring logic is written in Python first (tested with `evaluate_scoring.py`), then ported to
  JavaScript with the same settings.

```
 OFFLINE (once per teacher video)            LIVE SESSION
 ┌───────────────────────┐                   ┌──────────────────────────────┐
 │ teacher video         │                   │ webcam frame                 │
 │   → pose detection    │                   │   → pose detection (student) │
 │   → teacher pose file │──── loaded ─────▶ │   → compare with teacher pose│
 └───────────────────────┘                   │     at current video time    │
                                             │   → colour skeleton + score  │
                                             └──────────────────────────────┘
```

### Pose comparison — the core of the app
Comparing raw joint positions would fail as soon as the student is taller, shorter, closer to the
camera or standing off-centre. So the comparison uses the **direction each body part points**
(upper arms, forearms, thighs, shins, torso), which doesn't depend on body size or position.

1. **Shape:** angle between the student's and teacher's direction for each part
   (≤ 8° full marks, ≥ 35° no marks).
2. **Movement:** how each part moved over the last 0.3 s. When the teacher (or student) is moving a
   part, the student must move it the same way and by a similar amount.
   Frame score = 30% shape + 70% movement. Shape alone turned out to be fooled by standing still
   (see findings below).
3. **Mirroring:** students copy a video like a mirror, so the teacher's left arm is compared with
   the student's right arm. On by default, with a toggle.
4. **Timing tolerance:** each webcam frame is compared with every teacher pose from 0.6 s before to
   0.2 s after the current video time, and the best match counts.
5. **Shown score:** the raw score is rescaled for the student (raw 0.30 → 0%, raw 0.70 → 100%) and
   smoothed over ~0.5 s. Body parts are coloured green / yellow / red by their own score.
6. **Unreliable points:** joints the model can't see clearly are skipped, not marked wrong.

All settings live in `ScoringConfig` (`pose_detection/compare.py`) and are exported to the website,
so Python and JavaScript score identically (checked frame by frame).

### Model choice
**MediaPipe** for both teacher and student:
- one person at a time, which suits a student alone at a webcam
- 33 points including heels and toes, useful for footwork
- runs inside the browser (MediaPipe Tasks for Web), which a website needs; YOLO would need a server
- using the **same model** for teacher and student keeps the comparison consistent

YOLO stays in the Python tools for comparison (tested in the foundation phase), but not on the website.

## 3. Teacher videos (AIST dataset)

The teacher library uses the **solo, front-facing** clips: situation Basic or Advanced, camera c01.
That gives **67 clips** covering all 10 genres.

| Level | Source | Clips | Length |
|---|---|---|---|
| Beginner | Basic (sBM) | 29 | ~8 s |
| Advanced | Advanced (sFM) | 38 | ~30–42 s |

Not used as teacher videos: other camera angles (side/back views are hard to copy), moving-camera,
group, showcase, battle and cypher clips.

**Built-in test data:** AIST records the **same choreography performed by different dancers**
(e.g. `gBR_sBM_c01_d04_mBR3_ch03` and `gBR_sBM_c01_d06_mBR3_ch03`). One can act as the
teacher and the other as a "student", so the scoring can be checked on real dancers without a webcam.

## 4. Project structure (planned)

```
Pose_Detection/
├── plan.md / README.md / requirements.txt
├── pose_detection/
│   ├── estimators.py     YOLO + MediaPipe wrappers            (done)
│   ├── drawing.py        skeleton / HUD drawing                (done)
│   ├── dataset.py        AIST filename parsing                 (done)
│   ├── angles.py         body-part directions, mirroring       (done)
│   └── compare.py        teacher-vs-student scoring (shape + movement) (done)
├── process_videos.py     batch pose detection                  (done)
├── realtime.py           live webcam pose demo (Python)        (done)
├── build_library.py      teacher videos → teacher poses        (done)
├── evaluate_scoring.py   offline scoring tests with AIST pairs (done)
├── export_web.py         teacher library → website data        (done)
├── serve.py              run the website locally               (done)
├── teachers/             teacher videos, music, poses          (generated)
└── web/                  the website                           (done)
    ├── index.html        choose a teacher video
    ├── practice.html     dance along: teacher video + webcam + feedback
    ├── js/scoring.js     JavaScript port of compare.py
    ├── js/practice.js    webcam, MediaPipe, sync, drawing
    ├── css/style.css
    ├── vendor/           MediaPipe Tasks for Web 1.3.0 (local copy)
    └── data/, media/     generated by export_web.py
```

## 5. Phases and status

### Phase 0 — Foundation: pose detection ✅ done
- [x] Dataset unzipped (223 clips), environment set up, YOLO + MediaPipe models downloaded
- [x] Batch pose detection on videos (`process_videos.py`), tested on 3 clips
- [x] Live pose detection from webcam/video (`realtime.py`), tested on a video file
- [ ] Test `realtime.py` on the actual webcam (camera permission on macOS)

### Phase 1 — Teacher library ✅ done
- [x] `build_library.py`: MediaPipe on the 67 teacher clips, pose file per clip (2D + 3D)
- [x] Library index: name, genre, level (Beginner/Advanced), duration, dancer, choreography
- [x] 960px / 30 fps copy of each video plus its music track
- Result: 67 clips, dancer detected in ≥ 95% of frames in every clip.

### Phase 2 — Pose comparison engine ✅ done
- [x] `angles.py`: body-part directions, left/right mirroring
- [x] `compare.py`: shape + movement scoring, time-window matching, colour levels, smoothed live score
- [x] `evaluate_scoring.py`: 8 tests on the library (results below)
- [x] Tried and rejected: 3D world directions (no better than 2D), lower forearm weight (worse),
      locking onto a steady lag (no better), movement mixed into each part's own score (fooled by standing still)

**Results** (`python evaluate_scoring.py`; AUC = chance a correct student outscores the other case)

| Test | Shown score | AUC vs correct |
|---|---|---|
| Self / 0.3 s delayed / mirrored | 100% | – |
| Correct: other dancer, same choreography | 68% | – |
| Same genre, different choreography | 24% | 0.91 |
| Different genre | 3% | 0.99 |
| Standing still | 13% | 0.90 |

**Round 2 (after first user test, 2026-12-09):** testing on a real webcam found the colours right but the score "a bit
high even for wrong steps" (wrong routine showed ~42% vs ~72% correct). Fix: stricter movement check
(direction² × amount instead of direction × √amount) and display re-calibrated to the real range
(standing still ≈ 0.38 raw, not 0.30). Part-colour thresholds re-set so correct dancing keeps the
same colour mix (~65% green). Wrong routine now ~24% vs ~68% correct.

### Phase 3 — Website prototype ✅ done (tested with a simulated webcam)
- [x] `export_web.py`: teacher videos with music, pose files (JSON), thumbnails, library list + scoring settings
- [x] **Library page**: teacher clips as cards, filter by genre and level
- [x] **Practice page**: teacher video (with music) next to the student's mirrored webcam
- [x] MediaPipe running in the browser (GPU, ~50 FPS in Chrome on this Mac; CPU fallback)
- [x] Scoring ported to JavaScript; matches Python frame by frame
- [x] Coloured student skeleton, live score, session average at the end
- [x] Teacher skeleton toggle, 3-2-1 countdown, pause/restart, 0.5× / 0.75× / 1× speed, mirror toggle
- [x] "Step back" / "Can't see you" warnings
- [x] `python serve.py` runs it on localhost
- [x] Browser tests with Chrome's fake webcam (a recorded AIST dancer): correct routine 57%,
      wrong genre 43%, standing still 5%; no console errors

### Phase 4 — Testing with real students 🟡 in progress
- [x] Round 1 (user, real webcam): correct dancing turns mostly green ✅, mistakes show red ✅,
      score too high for wrong steps ❌ → scoring made stricter (see Phase 2, round 2)
- [ ] Round 2: re-test the stricter score. Watch for the opposite problem: correct dancing scoring
      too low (a poorly synced recorded pair now shows 35% in the browser test)
- [ ] Check lag between movement and feedback, and FPS on other computers / browsers (Safari, Firefox)
- [ ] Test in different lighting, distances, clothing

**Done when:** correct dancing reliably looks green and scores high, and mistakes show up red and score low.

### Phase 5 — Future work (not in this version)
- Text hints ("raise your left arm")
- End-of-session report: overall score, weakest moves and body parts, replay
- Import own teacher recordings
- Host the website online (needs HTTPS for webcam access, and hosting for the videos)
- Desktop app version
- Progress tracking per student over time

## 6. Risks and open questions

- **Scores for correct dancing are moderate, not near 100%.** Two different dancers doing the same
  routine differ in timing and style; the shown score is rescaled so a correct student sees ~70–80%.
- **Hard negatives:** routines in the same genre share moves and music, so a wrong routine in the
  same genre still scores ~42% (vs ~72% correct). Fine for feedback, not for strict grading.

- **Browser support:** MediaPipe in the browser needs WebGL/WebAssembly; test in Chrome first,
  then Safari and Firefox.
- **Webcam permission:** browsers only allow webcam access on `localhost` or HTTPS sites.
- **Webcam framing:** a laptop camera often can't see the whole body. The student needs to stand
  back 2–3 m; the app should warn when legs or feet are out of view.
- **Lag:** the student is always slightly behind the teacher; the timing window must absorb this
  without rewarding the wrong move.
- **Angles miss some things:** joint angles ignore where the body is in space (e.g. jumps, travelling
  steps, facing direction). Fine for a first version; may need extra checks later.
- **Speed on 60 fps teacher clips:** teacher poses are precomputed, so only the webcam needs live
  detection; the teacher video can be shown at reduced resolution.
