"""Prepare teacher videos for the teaching app.

For each teacher clip this creates:
  teachers/videos/<name>.mp4   960px wide, 30 fps copy that the app plays (fast to decode)
  teachers/audio/<name>.mp3    music track, played in sync by the app
  teachers/poses/<name>.npz    MediaPipe pose for every frame of the 30 fps copy
and writes teachers/library.json, the list of clips the app offers.

By default the library is the solo, front-facing AIST clips (situation Basic or Advanced,
camera c01): 67 clips across all 10 genres.

Examples:
  python build_library.py                 # build / update the whole library
  python build_library.py --filter gBR    # only Break clips
  python build_library.py --input my_teacher_video.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from tqdm import tqdm

from pose_detection.dataset import find_videos, parse_aist_name
from pose_detection.estimators import MEDIAPIPE_KEYPOINTS, MediaPipePose

LEVELS = {"Basic": "Beginner", "Advanced": "Advanced"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/lite", help="video file or folder")
    p.add_argument("--output", default="teachers")
    p.add_argument("--filter", default="", help="only clips whose name contains this")
    p.add_argument("--all-clips", action="store_true",
                   help="use every clip in --input, not just solo front-camera AIST clips")
    p.add_argument("--width", type=int, default=960, help="width of the app's copy of the video")
    p.add_argument("--fps", type=int, default=30, help="frame rate of the app's copy of the video")
    p.add_argument("--mp-variant", choices=["lite", "full", "heavy"], default="full",
                   help="use the same variant the app uses for students, so poses are comparable")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def is_teacher_clip(path: Path) -> bool:
    """Solo dancer, front camera: easiest for a student to copy."""
    return "_c01_" in path.name and ("_sBM_" in path.name or "_sFM_" in path.name)


def ffmpeg(*args: str) -> None:
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    subprocess.run(cmd, check=True)


def has_audio(path: Path) -> bool:
    # ffmpeg prints stream info to stderr and exits non-zero when given no output; that's expected.
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                           capture_output=True, text=True)
    return "Audio:" in probe.stderr


def transcode(src: Path, video_out: Path, audio_out: Path | None, width: int, fps: int) -> None:
    video_out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg("-i", str(src), "-vf", f"scale={width}:-2,fps={fps}", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(video_out))
    if audio_out:
        audio_out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-i", str(src), "-vn", "-c:a", "libmp3lame", "-b:a", "160k", str(audio_out))


def extract_poses(video: Path, estimator: MediaPipePose) -> dict:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    estimator.reset()
    keypoints, world, timestamps = [], [], []
    missing = np.full((33, 3), np.nan, np.float32)
    frame_idx = 0
    with tqdm(total=total, desc=video.stem[:40], unit="f", leave=False) as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = int(round(frame_idx * 1000 / fps))
            result = estimator.process(frame, ts)
            if result.num_people:
                keypoints.append(result.keypoints[0])
                world.append(result.world[0] if result.world is not None else missing)
            else:
                keypoints.append(missing)
                world.append(missing)
            timestamps.append(ts)
            frame_idx += 1
            bar.update(1)
    cap.release()

    return {
        "keypoints": np.stack(keypoints),  # (frames, 33, [x_px, y_px, visibility]); NaN = not detected
        "world": np.stack(world),          # (frames, 33, [x, y, z]) metres, hip-centred
        "timestamp_ms": np.array(timestamps),
        "keypoint_names": np.array(MEDIAPIPE_KEYPOINTS),
        "fps": fps, "width": width, "height": height,
    }


def describe(path: Path, duration_s: float) -> dict:
    meta = parse_aist_name(path)
    level = LEVELS.get(meta["situation"], meta["situation"] or "Custom")
    genre = meta["genre"] or "Custom"
    title = f"{genre} · {level}"
    if meta["choreo"]:
        title += f" · {meta['choreo']}"
    if meta["dancers"]:
        title += f" ({meta['dancers']})"
    return {"id": path.stem, "title": title, "genre": genre, "level": level,
            "choreo": meta["choreo"], "dancer": meta["dancers"], "music": meta["music"],
            "duration_s": round(duration_s, 1)}


def main():
    args = parse_args()
    out = Path(args.output)
    videos = [v for v in find_videos(args.input) if args.filter in v.name]
    if not args.all_clips and Path(args.input).is_dir():
        videos = [v for v in videos if is_teacher_clip(v)]
    if not videos:
        raise SystemExit("No matching teacher videos found.")

    library_path = out / "library.json"
    library = {e["id"]: e for e in json.loads(library_path.read_text())} if library_path.exists() else {}

    estimator = MediaPipePose(variant=args.mp_variant)
    print(f"Building teacher library from {len(videos)} clips -> {out}/")
    try:
        for i, src in enumerate(videos, 1):
            stem = src.stem
            video_out = out / "videos" / f"{stem}.mp4"
            audio_out = out / "audio" / f"{stem}.mp3"
            pose_out = out / "poses" / f"{stem}.npz"
            if stem in library and pose_out.exists() and not args.overwrite:
                continue
            print(f"[{i}/{len(videos)}] {src.name}")

            audio = has_audio(src)
            transcode(src, video_out, audio_out if audio else None, args.width, args.fps)
            poses = extract_poses(video_out, estimator)
            pose_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pose_out, **poses, mp_variant=args.mp_variant)

            frames = len(poses["timestamp_ms"])
            detected = float(np.isfinite(poses["keypoints"][:, 0, 0]).mean()) if frames else 0.0
            entry = describe(src, frames / poses["fps"] if frames else 0.0)
            entry.update({
                "frames": frames, "fps": poses["fps"], "detection_rate": round(detected, 3),
                "video": str(video_out), "audio": str(audio_out) if audio else None,
                "poses": str(pose_out), "source": str(src),
            })
            library[stem] = entry
            print(f"    {entry['title']}: {frames} frames, dancer detected in {detected:.0%}")
            # Save after every clip so an interrupted build keeps its progress.
            library_path.write_text(json.dumps(sorted(library.values(), key=lambda e: (e["level"], e["genre"], e["id"])), indent=2))
    except KeyboardInterrupt:
        print("\nInterrupted; progress so far is saved.")
    finally:
        estimator.close()

    print(f"\nLibrary has {len(library)} clips: {library_path}")


if __name__ == "__main__":
    main()
