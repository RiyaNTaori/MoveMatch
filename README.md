# MoveMatch — Real-Time Dance Pose Feedback

MoveMatch is a dance teaching prototype. A student picks a teacher routine, dances along in front of
their webcam, and sees how closely their pose matches the teacher's in real time: each body part on
their skeleton turns **green**, **yellow** or **red**, with a live match score and a session average.

Everything runs in the browser. Pose estimation uses MediaPipe on the student's own device, so the
webcam video never leaves their computer. Python is used offline to prepare the teacher videos and to
evaluate and tune the scoring.

The project also includes a YOLO vs MediaPipe comparison on dance videos, which decided the model
used in the app.

## Demo

| Starting a routine | Dancing along with live feedback |
|---|---|
| [![Starting a routine](docs/demo_1.gif)](docs/demo_1.mp4) | [![Dancing along with live feedback](docs/demo_2.gif)](docs/demo_2.mp4) |

Click a preview for the full-quality video. Teacher clips are from the AIST Dance Video Database.

## Features

- **Routine library**: teacher clips by genre (Break, Pop, Lock, House, Krump, Waack, …) and level
- **Practice page**: teacher video with music next to the student's mirrored webcam
- **Live feedback**: per-body-part colours, smoothed match score, "step back" warning when the full
  body isn't visible
- **Practice tools**: 3-2-1 countdown, pause/restart, 0.5× / 0.75× / 1× speed, mirror toggle,
  teacher skeleton overlay
- **Offline tools**: batch pose detection with YOLO and MediaPipe, real-time webcam demo in Python,
  scoring evaluation

## How the scoring works

Comparing raw joint positions fails as soon as the student is taller, shorter, further from the
camera or off-centre. MoveMatch compares the **direction** of 9 body segments (upper arms, forearms,
thighs, shins, torso) instead, which doesn't depend on body size or position.

- **Shape (30%)**: angle between the student's and the teacher's segment directions
- **Movement (70%)**: how each segment moved over the last 0.3 s; when the teacher moves a body
  part, the student must move it the same way and by a similar amount
- **Mirroring**: students copy the screen like a mirror, so the teacher's left arm is compared with
  the student's right
- **Timing tolerance**: each webcam frame is matched with the best teacher pose from 0.6 s before
  to 0.2 s after the current video time, since students lag behind the video

Shape alone was not enough: in most dance poses the legs and torso stay roughly upright, so a
student standing still scored almost as high as one dancing correctly. Adding movement fixed that.

The scoring is written in Python (`pose_detection/compare.py`) and ported to JavaScript
(`web/js/scoring.js`) with the same settings; the two agree frame by frame.

## Results

Scoring evaluation (`python evaluate_scoring.py`) on a library of 67 solo, front-camera clips from
the AIST Dance Video Database. A "correct student" is a different dancer performing the same
choreography. AUC is the probability that a correct student scores higher than the other case.

| Student | Score shown | AUC vs correct |
|---|---|---|
| Teacher vs itself / 0.3 s delayed / mirrored | 100% | – |
| Correct: other dancer, same choreography | 68% | – |
| Same genre, different choreography | 24% | 0.91 |
| Different genre | 3% | 0.99 |
| Standing still | 13% | 0.90 |

Model comparison on sample dance clips (1080p, Apple Silicon):

| | YOLO (`yolo26n-pose`) | MediaPipe Pose Landmarker (`full`) |
|---|---|---|
| Dancer detected (single-dancer clips) | 98.5% of frames | 100% of frames |
| Inference speed | ~37 FPS (GPU) | ~40 FPS (CPU) |
| Multiple dancers | Tracks all dancers | Mostly tracks one |
| Keypoints | 17 (COCO) | 33 (incl. hands, heels, toes) |
| Runs in the browser | No (needs a server) | Yes, ~50 FPS in Chrome |

MediaPipe is used in the app: it suits a single student at a webcam, tracks the feet, and runs in
the browser. YOLO is the better choice for group, battle and cypher videos.

See [plan.md](plan.md) for the design decisions, the experiments that didn't work, and the tuning
history.

## Getting started

Requires Python 3.10+ and Chrome (other browsers untested).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Get the dance videos

The videos are **not included** in this repository: the AIST Dance Video Database may not be
redistributed. Download them from the [AIST Dance Video Database](https://aistdancedb.ongaaccel.jp/)
(free for research use, subject to its terms) and put the `.mp4` files in `data/lite/`.

The teacher library uses the solo, front-camera clips: situation Basic (`sBM`) or Advanced (`sFM`),
camera `c01`, e.g. `gBR_sBM_c01_d04_mBR3_ch03.mp4`.

### 2. Build the teacher library and the website data

```bash
python build_library.py   # teacher videos -> teachers/ (30 fps video, music, pose per frame)
python export_web.py      # teachers/ -> web/ (also downloads MediaPipe for Web and the pose model)
```

### 3. Run the website

```bash
python serve.py           # opens http://localhost:8000
```

Allow camera access, stand 2–3 m from the camera so your whole body is visible, pick a routine and
press Start (or Space). Browsers only allow webcam access on `localhost` or HTTPS, so open the site
through `serve.py` rather than the HTML file.

## Other tools

```bash
# Batch pose detection on videos (annotated videos, keypoints .npz, summary.csv)
python process_videos.py --model both --limit 3 --compare

# Real-time pose detection from a webcam in Python (m = switch model, r = record, q = quit)
python realtime.py --model both

# Scoring evaluation (add --compare-2d-3d to compare 2D image vs MediaPipe 3D world directions)
python evaluate_scoring.py
```

Model weights are downloaded into `models/` on first use.

## Project structure

```
pose_detection/
  estimators.py       YOLO and MediaPipe behind one interface
  angles.py           body-segment directions, mirroring
  compare.py          teacher vs student scoring (shape + movement)
  drawing.py          skeleton overlay for the Python tools
  dataset.py          AIST filename parsing (genre, situation, camera, dancer, ...)
build_library.py      teacher videos -> teacher library
export_web.py         teacher library -> website data
evaluate_scoring.py   offline scoring tests
serve.py              local web server
process_videos.py     batch pose detection (YOLO / MediaPipe)
realtime.py           Python webcam demo
web/
  index.html          routine library
  practice.html       practice page
  js/scoring.js       JavaScript port of compare.py
  js/practice.js      webcam, MediaPipe, sync, drawing
  css/style.css
```

## Credits and licenses

- Code: [MIT License](LICENSE)
- Dance videos: [AIST Dance Video Database](https://aistdancedb.ongaaccel.jp/) — S. Tsuchida,
  S. Fukayama, M. Hamasaki and M. Goto, "AIST Dance Video Database: Multi-genre, Multi-dancer, and
  Multi-camera Database for Dance Information Processing", ISMIR 2019. Not redistributed here.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0): pose estimation in Python
  and in the browser
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0): used by the offline
  comparison tools only, installed as a dependency
