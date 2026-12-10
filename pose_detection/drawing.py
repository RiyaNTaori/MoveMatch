"""Skeleton overlay and HUD drawing with OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

from .estimators import PoseEstimator, PoseResult

# Distinct BGR colours so multiple dancers are easy to tell apart.
PERSON_COLORS = [
    (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255),
    (0, 255, 255), (255, 255, 0), (128, 0, 255), (0, 0, 255),
]


def draw_pose(frame: np.ndarray, result: PoseResult, estimator: PoseEstimator,
              kp_threshold: float = 0.5, draw_boxes: bool = True) -> np.ndarray:
    out = frame.copy()
    scale = max(1, round(min(frame.shape[:2]) / 540))
    for i, person in enumerate(result.keypoints):
        color = PERSON_COLORS[i % len(PERSON_COLORS)]
        for a, b in estimator.skeleton:
            if person[a, 2] >= kp_threshold and person[b, 2] >= kp_threshold:
                pa = tuple(int(v) for v in person[a, :2])
                pb = tuple(int(v) for v in person[b, :2])
                cv2.line(out, pa, pb, color, 2 * scale, cv2.LINE_AA)
        for x, y, c in person:
            if c >= kp_threshold:
                cv2.circle(out, (int(x), int(y)), 3 * scale, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(out, (int(x), int(y)), 3 * scale, color, 1, cv2.LINE_AA)
        if draw_boxes and i < len(result.boxes):
            x1, y1, x2, y2 = (int(v) for v in result.boxes[i])
            if x2 > x1 and y2 > y1:
                cv2.rectangle(out, (x1, y1), (x2, y2), color, scale)
    return out


def draw_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    scale = max(0.5, min(frame.shape[:2]) / 900)
    thickness = max(1, round(scale * 2))
    pad = int(6 * scale) + 2
    y = pad
    for line in lines:
        (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.rectangle(frame, (0, y), (tw + 2 * pad, y + th + base + 2 * pad), (32, 32, 32), -1)
        cv2.putText(frame, line, (pad, y + pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
        y += th + base + 2 * pad
    return frame


def resize_to_width(frame: np.ndarray, width: int | None) -> np.ndarray:
    if not width or frame.shape[1] <= width:
        return frame
    h = int(frame.shape[0] * width / frame.shape[1])
    return cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)
