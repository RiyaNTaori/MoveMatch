"""Common wrapper around YOLO-Pose and MediaPipe Pose Landmarker.

Both estimators take a BGR frame (as read by OpenCV) and return a PoseResult
whose keypoints are in pixel coordinates, so the rest of the pipeline does not
care which model produced them.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MEDIAPIPE_MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

# COCO-17 keypoints used by YOLO-Pose.
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COCO_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]

# BlazePose-33 landmarks used by MediaPipe.
MEDIAPIPE_KEYPOINTS = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
MEDIAPIPE_SKELETON = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23),
    (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29),
    (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]


def download(url: str) -> bytes:
    """Fetch a URL. Uses certifi's certificates when available (python.org builds on macOS ship without any)."""
    import ssl

    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    with urllib.request.urlopen(url, context=context) as response:
        return response.read()


@dataclass
class PoseResult:
    # (num_people, num_keypoints, 3) -> x_px, y_px, confidence
    keypoints: np.ndarray
    # (num_people, 4) -> x1, y1, x2, y2 in pixels (may be empty)
    boxes: np.ndarray
    inference_ms: float
    # MediaPipe only: (num_people, num_keypoints, 3) 3D landmarks in metres, centred on the hips
    world: np.ndarray | None = None

    @property
    def num_people(self) -> int:
        return len(self.keypoints)


class PoseEstimator:
    name: str
    keypoint_names: list[str]
    skeleton: list[tuple[int, int]]

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseResult:
        raise NotImplementedError

    def reset(self) -> None:
        """Forget tracking state, e.g. before starting a new video."""

    def close(self) -> None:
        pass


def _pick_torch_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloPose(PoseEstimator):
    name = "yolo"
    keypoint_names = COCO_KEYPOINTS
    skeleton = COCO_SKELETON

    def __init__(self, weights: str = "yolo26n-pose.pt", conf: float = 0.5,
                 max_people: int = 10, imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO

        weights_path = Path(weights)
        if not weights_path.is_absolute() and not weights_path.exists():
            weights_path = MODELS_DIR / weights_path.name
        if weights_path.exists():
            self.model = YOLO(str(weights_path))
        else:
            # Ultralytics downloads official weights by name into the cwd; move them to models/.
            self.model = YOLO(weights_path.name)
            downloaded = Path(weights_path.name)
            if downloaded.exists():
                MODELS_DIR.mkdir(exist_ok=True)
                downloaded.replace(weights_path)
        self.conf = conf
        self.max_people = max_people
        self.imgsz = imgsz
        self.device = device or _pick_torch_device()

    def process(self, frame_bgr, timestamp_ms):
        start = time.perf_counter()
        result = self.model.predict(
            frame_bgr, conf=self.conf, max_det=self.max_people, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        elapsed = (time.perf_counter() - start) * 1000

        if result.keypoints is None or len(result.keypoints) == 0:
            return PoseResult(np.zeros((0, 17, 3), np.float32), np.zeros((0, 4), np.float32), elapsed)

        xy = result.keypoints.xy.cpu().numpy()
        kconf = result.keypoints.conf
        kconf = kconf.cpu().numpy() if kconf is not None else np.ones(xy.shape[:2], np.float32)
        keypoints = np.concatenate([xy, kconf[..., None]], axis=-1).astype(np.float32)
        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        return PoseResult(keypoints, boxes, elapsed)


class MediaPipePose(PoseEstimator):
    name = "mediapipe"
    keypoint_names = MEDIAPIPE_KEYPOINTS
    skeleton = MEDIAPIPE_SKELETON

    def __init__(self, variant: str = "full", num_poses: int = 1,
                 min_detection_conf: float = 0.5, min_tracking_conf: float = 0.5):
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = MODELS_DIR / f"pose_landmarker_{variant}.task"
        if not model_path.exists():
            MODELS_DIR.mkdir(exist_ok=True)
            print(f"Downloading MediaPipe model -> {model_path}")
            model_path.write_bytes(download(MEDIAPIPE_MODEL_URLS[variant]))

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            # VIDEO mode tracks landmarks across frames; it works for files and webcams
            # as long as timestamps keep increasing.
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_conf,
            min_pose_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self._vision = vision
        self._options = options
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1

    def reset(self):
        self.landmarker.close()
        self.landmarker = self._vision.PoseLandmarker.create_from_options(self._options)
        self._last_ts = -1

    def process(self, frame_bgr, timestamp_ms):
        import mediapipe as mp

        # MediaPipe rejects timestamps that do not strictly increase.
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = timestamp_ms

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        start = time.perf_counter()
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        elapsed = (time.perf_counter() - start) * 1000

        people = []
        boxes = []
        world = [np.array([[lm.x, lm.y, lm.z] for lm in wl], dtype=np.float32)
                 for wl in (result.pose_world_landmarks or [])]
        for landmarks in result.pose_landmarks:
            kp = np.array([[lm.x * w, lm.y * h, lm.visibility if lm.visibility is not None else 1.0]
                           for lm in landmarks], dtype=np.float32)
            people.append(kp)
            visible = kp[kp[:, 2] > 0.5, :2]
            if len(visible):
                x1, y1 = visible.min(axis=0)
                x2, y2 = visible.max(axis=0)
                boxes.append([x1, y1, x2, y2])
            else:
                boxes.append([0, 0, 0, 0])

        if not people:
            return PoseResult(np.zeros((0, 33, 3), np.float32), np.zeros((0, 4), np.float32), elapsed,
                              world=np.zeros((0, 33, 3), np.float32))
        return PoseResult(np.stack(people), np.array(boxes, np.float32), elapsed,
                          world=np.stack(world) if len(world) == len(people) else None)

    def close(self):
        self.landmarker.close()


def make_estimator(model: str, **kwargs) -> PoseEstimator:
    if model == "yolo":
        return YoloPose(**{k: v for k, v in kwargs.items()
                           if k in ("weights", "conf", "max_people", "imgsz", "device")})
    if model == "mediapipe":
        return MediaPipePose(**{k: v for k, v in kwargs.items()
                                if k in ("variant", "num_poses", "min_detection_conf", "min_tracking_conf")})
    raise ValueError(f"Unknown model: {model!r} (expected 'yolo' or 'mediapipe')")
