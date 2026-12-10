"""Run YOLO-Pose and/or MediaPipe over the dance video dataset.

For every video and model this writes:
  outputs/<model>/videos/<name>.mp4       annotated video with skeleton overlay
  outputs/<model>/keypoints/<name>.npz    per-frame keypoints (NaN where nobody was detected)
and a summary row per (video, model) to outputs/summary.csv.

Examples:
  python process_videos.py --model both --limit 3
  python process_videos.py --model yolo --filter gBR --stride 2
  python process_videos.py --input data/lite/gBR_sBM_c01_d04_mBR3_ch03.mp4 --model both --compare
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from pose_detection.dataset import find_videos, parse_aist_name
from pose_detection.drawing import draw_hud, draw_pose, resize_to_width
from pose_detection.estimators import make_estimator


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/lite", help="video file or folder of videos")
    p.add_argument("--output", default="outputs", help="output folder")
    p.add_argument("--model", choices=["yolo", "mediapipe", "both"], default="both")
    p.add_argument("--filter", default="", help="only process videos whose name contains this (e.g. gBR, sBM, c01)")
    p.add_argument("--limit", type=int, default=0, help="process at most N videos (0 = all)")
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame (2 halves the work on 60 fps clips)")
    p.add_argument("--max-frames", type=int, default=0, help="stop each video after N processed frames (0 = all)")
    p.add_argument("--out-width", type=int, default=960, help="width of saved videos (0 = original size)")
    p.add_argument("--no-video", action="store_true", help="save keypoints only, skip annotated videos")
    p.add_argument("--compare", action="store_true", help="with --model both, also save a side-by-side video")
    p.add_argument("--show", action="store_true", help="preview while processing (press q to skip a video)")
    p.add_argument("--overwrite", action="store_true", help="re-process videos that already have keypoints")
    # Model options
    p.add_argument("--yolo-weights", default="yolo26n-pose.pt",
                   help="e.g. yolo26n/s/m/l/x-pose.pt or yolo11n-pose.pt (downloaded automatically)")
    p.add_argument("--conf", type=float, default=0.5, help="YOLO person confidence threshold")
    p.add_argument("--max-people", type=int, default=10, help="YOLO max people per frame")
    p.add_argument("--mp-variant", choices=["lite", "full", "heavy"], default="full")
    p.add_argument("--mp-num-poses", type=int, default=1,
                   help="MediaPipe max people (raise for group/battle clips; slower)")
    p.add_argument("--device", default=None, help="YOLO device: cpu, mps, cuda (default: auto)")
    return p.parse_args()


def build_estimators(args):
    names = ["yolo", "mediapipe"] if args.model == "both" else [args.model]
    return {
        n: make_estimator(
            n, weights=args.yolo_weights, conf=args.conf, max_people=args.max_people,
            device=args.device, variant=args.mp_variant, num_poses=args.mp_num_poses,
        )
        for n in names
    }


def open_writer(path: Path, fps: float, size: tuple[int, int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    return writer


def pack_keypoints(per_frame: list[np.ndarray], num_kp: int) -> np.ndarray:
    """Stack variable-sized (people, kp, 3) arrays into (frames, max_people, kp, 3), NaN-padded."""
    max_people = max((len(k) for k in per_frame), default=0)
    out = np.full((len(per_frame), max(max_people, 1), num_kp, 3), np.nan, np.float32)
    for i, k in enumerate(per_frame):
        if len(k):
            out[i, : len(k)] = k
    return out


def process_video(video: Path, estimators: dict, args) -> list[dict]:
    out_root = Path(args.output)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  ! could not open {video}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = fps / args.stride

    for est in estimators.values():
        est.reset()

    writers: dict[str, cv2.VideoWriter] = {}
    keypoints = {n: [] for n in estimators}
    inference_ms = {n: [] for n in estimators}
    frame_indices, timestamps = [], []

    expected = total // args.stride if total > 0 else None
    if args.max_frames and expected:
        expected = min(expected, args.max_frames)
    bar = tqdm(total=expected, desc=video.stem[:40], unit="f", leave=False)

    frame_idx = -1
    wall_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % args.stride:
            continue
        ts_ms = int(round(frame_idx * 1000 / fps))
        frame_indices.append(frame_idx)
        timestamps.append(ts_ms)

        panels = []
        for name, est in estimators.items():
            result = est.process(frame, ts_ms)
            keypoints[name].append(result.keypoints)
            inference_ms[name].append(result.inference_ms)

            if args.no_video and not args.show:
                continue
            annotated = draw_pose(frame, result, est)
            annotated = resize_to_width(annotated, args.out_width)
            draw_hud(annotated, [f"{name}  people: {result.num_people}  {result.inference_ms:.0f} ms"])
            panels.append(annotated)

            if not args.no_video:
                if name not in writers:
                    h, w = annotated.shape[:2]
                    writers[name] = open_writer(out_root / name / "videos" / f"{video.stem}.mp4", out_fps, (w, h))
                writers[name].write(annotated)

        if panels and args.compare and len(panels) > 1 and not args.no_video:
            combined = np.hstack(panels)
            if "compare" not in writers:
                h, w = combined.shape[:2]
                writers["compare"] = open_writer(out_root / "compare" / f"{video.stem}.mp4", out_fps, (w, h))
            writers["compare"].write(combined)

        if args.show and panels:
            cv2.imshow("pose detection (q = skip video, Esc = quit)", resize_to_width(np.hstack(panels), 1600))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 27:
                raise KeyboardInterrupt

        bar.update(1)
        if args.max_frames and len(frame_indices) >= args.max_frames:
            break

    bar.close()
    cap.release()
    for w in writers.values():
        w.release()
    wall_s = time.perf_counter() - wall_start

    rows = []
    meta = parse_aist_name(video)
    for name, est in estimators.items():
        kp = pack_keypoints(keypoints[name], len(est.keypoint_names))
        kp_dir = out_root / name / "keypoints"
        kp_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            kp_dir / f"{video.stem}.npz",
            keypoints=kp,  # (frames, people, keypoints, [x_px, y_px, conf])
            frame_index=np.array(frame_indices),
            timestamp_ms=np.array(timestamps),
            keypoint_names=np.array(est.keypoint_names),
            skeleton=np.array(est.skeleton),
            fps=fps, stride=args.stride, width=width, height=height,
        )

        people = np.array([len(k) for k in keypoints[name]])
        ms = np.array(inference_ms[name]) if inference_ms[name] else np.array([np.nan])
        conf = kp[..., 2]
        rows.append({
            "video": video.name, "model": name, **meta,
            "frames_processed": len(frame_indices),
            "detection_rate": float((people > 0).mean()) if len(people) else 0.0,
            "mean_people": float(people.mean()) if len(people) else 0.0,
            "max_people": int(people.max()) if len(people) else 0,
            "mean_kp_conf": float(np.nanmean(conf)) if np.isfinite(conf).any() else np.nan,
            "median_inference_ms": float(np.nanmedian(ms)),  # median ignores model warm-up
            "inference_fps": float(1000 / np.nanmedian(ms)) if np.nanmedian(ms) > 0 else np.nan,
            "wall_time_s": round(wall_s, 2),
        })
    return rows


def main():
    args = parse_args()
    videos = [v for v in find_videos(args.input) if args.filter in v.name]
    if args.limit:
        videos = videos[: args.limit]
    if not videos:
        raise SystemExit(f"No videos found in {args.input!r} matching {args.filter!r}")

    model_names = ["yolo", "mediapipe"] if args.model == "both" else [args.model]
    if not args.overwrite:
        done = lambda v: all((Path(args.output) / m / "keypoints" / f"{v.stem}.npz").exists() for m in model_names)
        skipped = [v for v in videos if done(v)]
        videos = [v for v in videos if not done(v)]
        if skipped:
            print(f"Skipping {len(skipped)} already-processed videos (use --overwrite to redo)")

    print(f"Processing {len(videos)} videos with: {', '.join(model_names)}")
    estimators = build_estimators(args)

    summary_path = Path(args.output) / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        for i, video in enumerate(videos, 1):
            print(f"[{i}/{len(videos)}] {video.name}")
            rows = process_video(video, estimators, args)
            if not rows:
                continue
            new = pd.DataFrame(rows)
            if summary_path.exists():
                old = pd.read_csv(summary_path)
                old = old[~old.set_index(["video", "model"]).index.isin(new.set_index(["video", "model"]).index)]
                new = pd.concat([old, new], ignore_index=True)
            new.to_csv(summary_path, index=False)
            for r in rows:
                print(f"    {r['model']:<9} detected in {r['detection_rate']:.0%} of frames, "
                      f"{r['mean_people']:.1f} people avg, {r['inference_fps']:.1f} FPS inference")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        for est in estimators.values():
            est.close()
        cv2.destroyAllWindows()

    if summary_path.exists():
        df = pd.read_csv(summary_path)
        print(f"\nSummary ({summary_path}):")
        print(df.groupby("model")[["detection_rate", "mean_people", "mean_kp_conf", "inference_fps"]].mean().round(3))


if __name__ == "__main__":
    main()
