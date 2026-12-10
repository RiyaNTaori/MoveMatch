"""Pose features for comparing a student with a teacher.

A pose is described by the direction each body segment points (upper arm, forearm, thigh, shin,
torso). Directions don't depend on the dancer's height, distance from the camera or position in
the frame, and unlike joint angles they tell "arm raised forward" apart from "arm raised to the
side".

All functions work on MediaPipe's 33 landmarks, either 2D (x_px, y_px, visibility) or 3D world
coordinates (x, y, z) paired with the 2D visibility.
"""

from __future__ import annotations

import numpy as np

# MediaPipe landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# Pseudo-landmarks for the torso, computed as midpoints.
MID_SHOULDER, MID_HIP = -1, -2

# Body parts scored and coloured in the app: name -> (from, to) landmark.
BODY_PARTS: dict[str, tuple[int, int]] = {
    "left_upper_arm": (L_SHOULDER, L_ELBOW),
    "left_forearm": (L_ELBOW, L_WRIST),
    "right_upper_arm": (R_SHOULDER, R_ELBOW),
    "right_forearm": (R_ELBOW, R_WRIST),
    "left_thigh": (L_HIP, L_KNEE),
    "left_shin": (L_KNEE, L_ANKLE),
    "right_thigh": (R_HIP, R_KNEE),
    "right_shin": (R_KNEE, R_ANKLE),
    "torso": (MID_HIP, MID_SHOULDER),
}
PART_NAMES = list(BODY_PARTS)

# Left/right landmark pairs, used to mirror a pose.
_LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
             (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_INDEX = np.arange(33)
for _a, _b in _LR_PAIRS:
    MIRROR_INDEX[_a], MIRROR_INDEX[_b] = _b, _a


def _point(coords: np.ndarray, idx: int) -> np.ndarray:
    """coords: (..., 33, D). Returns (..., D)."""
    if idx == MID_SHOULDER:
        return (coords[..., L_SHOULDER, :] + coords[..., R_SHOULDER, :]) / 2
    if idx == MID_HIP:
        return (coords[..., L_HIP, :] + coords[..., R_HIP, :]) / 2
    return coords[..., idx, :]


def _visibility(vis: np.ndarray, idx: int) -> np.ndarray:
    if idx == MID_SHOULDER:
        return np.minimum(vis[..., L_SHOULDER], vis[..., R_SHOULDER])
    if idx == MID_HIP:
        return np.minimum(vis[..., L_HIP], vis[..., R_HIP])
    return vis[..., idx]


def segment_directions(coords: np.ndarray, visibility: np.ndarray,
                       min_visibility: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Unit direction vector of every body part.

    coords:     (..., 33, D) landmark positions (D = 2 for image pixels, 3 for world metres)
    visibility: (..., 33) per-landmark visibility in [0, 1]; NaN means not detected
    Returns (directions (..., parts, D), valid (..., parts)).
    """
    dirs, valid = [], []
    vis = np.nan_to_num(visibility, nan=0.0)
    for a, b in BODY_PARTS.values():
        v = _point(coords, b) - _point(coords, a)
        length = np.linalg.norm(v, axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            dirs.append(v / length)
        ok = (np.minimum(_visibility(vis, a), _visibility(vis, b)) >= min_visibility)
        valid.append(ok & np.isfinite(length[..., 0]) & (length[..., 0] > 1e-6))
    directions = np.nan_to_num(np.stack(dirs, axis=-2))
    return directions, np.stack(valid, axis=-1)


def pose_features(keypoints: np.ndarray, world: np.ndarray | None = None,
                  use_3d: bool = False, min_visibility: float = 0.5):
    """Features for one pose (33, 3) or a sequence (frames, 33, 3).

    keypoints: (..., 33, 3) x_px, y_px, visibility. world: (..., 33, 3) metres (needed if use_3d).
    """
    visibility = keypoints[..., 2]
    coords = world if use_3d else keypoints[..., :2]
    if coords is None:
        raise ValueError("use_3d=True needs world landmarks")
    return segment_directions(coords, visibility, min_visibility)


def mirror_pose(keypoints: np.ndarray, width: float, world: np.ndarray | None = None):
    """Mirror a pose horizontally, as if seen in a mirror (left and right labels swap too).

    keypoints: (..., 33, 3) in pixels of an image `width` pixels wide.
    """
    mirrored = keypoints[..., MIRROR_INDEX, :].copy()
    mirrored[..., 0] = width - mirrored[..., 0]
    if world is None:
        return mirrored
    mirrored_world = world[..., MIRROR_INDEX, :].copy()
    mirrored_world[..., 0] = -mirrored_world[..., 0]
    return mirrored, mirrored_world
