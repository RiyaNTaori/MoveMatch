"""Real-time pose detection from a webcam (or any video file / stream URL).

Examples:
  python realtime.py                          # webcam 0, YOLO
  python realtime.py --model mediapipe
  python realtime.py --model both             # side-by-side comparison
  python realtime.py --source data/lite/gBR_sBM_c01_d04_mBR3_ch03.mp4 --model both

Keys while running:
  m  cycle model (yolo -> mediapipe -> both)
  r  start/stop recording to outputs/realtime/
  s  save a snapshot to outputs/realtime/
  f  toggle mirror (webcam only)
  q / Esc  quit
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pose_detection.drawing import draw_hud, draw_pose, resize_to_width
from pose_detection.estimators import make_estimator

MODES = ["yolo", "mediapipe", "both"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="webcam index (0, 1, ...), video file, or stream URL")
    p.add_argument("--model", choices=MODES, default="yolo")
    p.add_argument("--width", type=int, default=1280, help="requested webcam width")
    p.add_argument("--height", type=int, default=720, help="requested webcam height")
    p.add_argument("--display-width", type=int, default=1280, help="width of each panel on screen")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the webcam image")
    p.add_argument("--output", default="outputs/realtime")
    p.add_argument("--record", action="store_true", help="start recording immediately")
    p.add_argument("--headless", action="store_true", help="no window (useful with --record / testing)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    # Model options
    p.add_argument("--yolo-weights", default="yolo26n-pose.pt")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--max-people", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size (smaller = faster, e.g. 480)")
    p.add_argument("--mp-variant", choices=["lite", "full", "heavy"], default="full")
    p.add_argument("--mp-num-poses", type=int, default=1)
    p.add_argument("--device", default=None)
    return p.parse_args()


def open_source(args):
    is_webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
    if not cap.isOpened():
        hint = " (on macOS, allow camera access for your terminal in System Settings > Privacy & Security > Camera)" if is_webcam else ""
        raise SystemExit(f"Could not open source {args.source!r}{hint}")
    return cap, is_webcam


class Recorder:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.writer = None
        self.path = None

    def toggle(self, frame_shape, fps):
        if self.writer:
            self.stop()
        else:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.path = self.out_dir / f"rec_{datetime.now():%Y%m%d_%H%M%S}.mp4"
            h, w = frame_shape[:2]
            self.size = (w, h)
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            print(f"Recording -> {self.path}")

    def write(self, frame):
        if self.writer:
            if (frame.shape[1], frame.shape[0]) != self.size:
                frame = cv2.resize(frame, self.size)
            self.writer.write(frame)

    def stop(self):
        if self.writer:
            self.writer.release()
            print(f"Saved recording {self.path}")
        self.writer = None


def main():
    args = parse_args()
    cap, is_webcam = open_source(args)
    mirror = is_webcam and not args.no_mirror
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if source_fps <= 1 or source_fps > 240:
        source_fps = 30.0

    estimators = {}

    def get_estimator(name):
        if name not in estimators:
            print(f"Loading {name}...")
            estimators[name] = make_estimator(
                name, weights=args.yolo_weights, conf=args.conf, max_people=args.max_people,
                imgsz=args.imgsz, device=args.device, variant=args.mp_variant, num_poses=args.mp_num_poses,
            )
        return estimators[name]

    mode = args.model
    recorder = Recorder(Path(args.output))
    frame_times = deque(maxlen=30)
    start = time.monotonic()
    frames = 0
    window = "Real-time pose detection"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("End of stream.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            ts_ms = int((time.monotonic() - start) * 1000)

            names = ["yolo", "mediapipe"] if mode == "both" else [mode]
            panels = []
            for name in names:
                est = get_estimator(name)
                result = est.process(frame, ts_ms)
                panel = resize_to_width(draw_pose(frame, result, est), args.display_width)
                draw_hud(panel, [f"{name}: {result.num_people} people, {result.inference_ms:.0f} ms"])
                panels.append(panel)
            view = np.hstack(panels) if len(panels) > 1 else panels[0]

            frame_times.append(time.perf_counter())
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0
            status = f"FPS {fps:.1f}" + ("   REC" if recorder.writer else "")
            h = view.shape[0]
            cv2.putText(view, status, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(view, status, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if recorder.writer else (0, 255, 0), 2, cv2.LINE_AA)

            if args.record and frames == 0:
                recorder.toggle(view.shape, source_fps if not is_webcam else 20.0)
            recorder.write(view)

            key = -1
            if not args.headless:
                cv2.imshow(window, view)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                print(f"Model: {mode}")
                if recorder.writer:  # frame size changes between single and side-by-side views
                    recorder.stop()
            elif key == ord("r"):
                recorder.toggle(view.shape, max(fps, 1.0) if is_webcam else source_fps)
            elif key == ord("s"):
                Path(args.output).mkdir(parents=True, exist_ok=True)
                snap = Path(args.output) / f"snap_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                cv2.imwrite(str(snap), view)
                print(f"Saved {snap}")
            elif key == ord("f") and is_webcam:
                mirror = not mirror

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        recorder.stop()
        cap.release()
        for est in estimators.values():
            est.close()
        cv2.destroyAllWindows()
        if frames:
            print(f"Processed {frames} frames in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
