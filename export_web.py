"""Export the teacher library (built by build_library.py) for the website.

Writes into web/:
  vendor/tasks-vision/    MediaPipe Tasks for Web (downloaded once from npm)
  models/                 MediaPipe pose model (copied from models/ or downloaded once)
  media/<id>.mp4          teacher video with its music, for the browser to play
  media/thumbs/<id>.jpg   thumbnail for the library page
  data/poses/<id>.json    teacher pose per frame (normalised x, y, visibility for 33 landmarks)
  data/library.json       list of clips + the scoring settings (from pose_detection/compare.py),
                          so the website scores exactly like the Python evaluation

Example:
  python export_web.py
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from pose_detection.angles import BODY_PARTS, MID_HIP, MID_SHOULDER
from pose_detection.compare import ScoringConfig
from pose_detection.estimators import MEDIAPIPE_MODEL_URLS, MODELS_DIR, download

# Keep in step with the Python mediapipe version so teacher and student poses match.
TASKS_VISION_VERSION = "1.3.0"
TASKS_VISION_URL = f"https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-{TASKS_VISION_VERSION}.tgz"
VENDOR_FILES = ["vision_bundle.mjs", "wasm/vision_wasm_internal.js", "wasm/vision_wasm_internal.wasm",
                "LICENSE", "package.json"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default="teachers/library.json")
    p.add_argument("--web", default="web")
    p.add_argument("--overwrite", action="store_true", help="re-export media that already exists")
    return p.parse_args()


def ensure_browser_runtime(web: Path) -> None:
    """Download MediaPipe Tasks for Web and the pose model into web/ if they're missing."""
    vendor = web / "vendor" / "tasks-vision"
    if not all((vendor / f).exists() for f in VENDOR_FILES):
        print(f"Downloading MediaPipe Tasks for Web {TASKS_VISION_VERSION}...")
        data = download(TASKS_VISION_URL)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for name in VENDOR_FILES:
                member = tar.extractfile(f"package/{name}")
                (vendor / name).parent.mkdir(parents=True, exist_ok=True)
                (vendor / name).write_bytes(member.read())

    model = web / "models" / "pose_landmarker_full.task"
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        local = MODELS_DIR / model.name
        if local.exists():
            shutil.copy(local, model)
        else:
            print("Downloading MediaPipe pose model...")
            model.write_bytes(download(MEDIAPIPE_MODEL_URLS["full"]))


def ffmpeg(*args: str) -> None:
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    subprocess.run(cmd, check=True)


def export_media(entry: dict, media_dir: Path, overwrite: bool) -> None:
    video_out = media_dir / f"{entry['id']}.mp4"
    if overwrite or not video_out.exists():
        inputs = ["-i", entry["video"]]
        if entry.get("audio"):
            inputs += ["-i", entry["audio"]]
            ffmpeg(*inputs, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                   "-shortest", "-movflags", "+faststart", str(video_out))
        else:
            ffmpeg(*inputs, "-c", "copy", "-movflags", "+faststart", str(video_out))

    thumb = media_dir / "thumbs" / f"{entry['id']}.jpg"
    if overwrite or not thumb.exists():
        thumb.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-ss", f"{entry['duration_s'] / 2:.2f}", "-i", entry["video"], "-frames:v", "1",
               "-vf", "scale=480:-2", "-q:v", "4", str(thumb))


def export_poses(entry: dict, out_path: Path) -> None:
    d = np.load(entry["poses"])
    kp = d["keypoints"].astype(np.float64)  # (frames, 33, 3) pixels + visibility, NaN = not detected
    width, height = float(d["width"]), float(d["height"])
    frames = []
    for pose in kp:
        if not np.isfinite(pose[:, 0]).all():
            frames.append(None)
            continue
        norm = np.column_stack([pose[:, 0] / width, pose[:, 1] / height, pose[:, 2]])
        frames.append([round(float(v), 5) for v in norm.ravel()])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "fps": float(d["fps"]), "width": int(width), "height": int(height),
        "times_ms": [int(t) for t in d["timestamp_ms"]],
        "frames": frames,  # per frame: [x0, y0, v0, x1, y1, v1, ...] for 33 landmarks, or null
    }, separators=(",", ":")))


def main():
    args = parse_args()
    library = json.loads(Path(args.library).read_text())
    web = Path(args.web)
    ensure_browser_runtime(web)
    media_dir = web / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    clips = []
    for i, entry in enumerate(library, 1):
        print(f"[{i}/{len(library)}] {entry['id']}")
        export_media(entry, media_dir, args.overwrite)
        export_poses(entry, web / "data" / "poses" / f"{entry['id']}.json")
        clips.append({k: entry[k] for k in ("id", "title", "genre", "level", "choreo", "dancer", "duration_s")} | {
            "video": f"media/{entry['id']}.mp4",
            "thumb": f"media/thumbs/{entry['id']}.jpg",
            "poses": f"data/poses/{entry['id']}.json",
        })

    config = dataclasses.asdict(ScoringConfig())
    if config.pop("use_3d"):
        print("Note: the website scores with 2D directions; use_3d is ignored there.")
    special = {MID_SHOULDER: "mid_shoulder", MID_HIP: "mid_hip"}
    body_parts = {name: [special.get(a, a), special.get(b, b)] for name, (a, b) in BODY_PARTS.items()}

    (web / "data" / "library.json").write_text(json.dumps(
        {"clips": clips, "scoring": config, "body_parts": body_parts}, indent=2))
    print(f"\nExported {len(clips)} clips to {web}/")


if __name__ == "__main__":
    main()
