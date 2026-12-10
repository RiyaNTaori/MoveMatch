"""Score a student's pose against the teacher's.

Two checks per body part (upper arms, forearms, thighs, shins, torso):

1. Shape: the angle between the student's and the teacher's segment direction.
       angle <= full_marks_deg -> 1.0,  angle >= zero_marks_deg -> 0.0,  linear in between
2. Movement: how the segment moved over the last motion_delta_ms. If either dancer is moving the
   part, the student must move it the same way (cosine of the two movements, ** direction_power)
   and by a similar amount (smaller/larger ratio, ** amount_power). Standing still while the
   teacher moves scores 0.

Frame score = (1 - motion_weight) * mean shape score over visible parts
            + motion_weight       * mean movement score over moving parts (1.0 if nothing moves)

Movement is averaged over the moving parts only, so one part the student fails to move costs a lot
even when most of the body is still. (Mixing movement into each part's own score instead let a
student standing still collect full marks on their legs and torso.)

For the coloured skeleton each part also gets its own score, shape and movement mixed the same
way, and a level: "good" / "close" / "wrong".

Shape alone isn't enough: in most dance poses the legs and torso are roughly upright, so a student
standing still matched the shape of a correct dancer almost as well (see evaluate_scoring.py).

Students lag behind the video, so a student frame at time t is compared with every teacher frame
in [t - lag_window_ms, t + lead_window_ms] and the best-matching teacher frame is used.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .angles import PART_NAMES, pose_features


@dataclass
class ScoringConfig:
    # Shape
    full_marks_deg: float = 8.0
    zero_marks_deg: float = 35.0
    # Movement
    motion_weight: float = 0.7
    motion_delta_ms: float = 300.0   # movement = direction now - direction this long ago
    motion_floor: float = 0.17       # smaller direction changes (~10° turn) count as "not moving"
    # movement score = cos(angle between movements) ** direction_power * (smaller/larger amount) ** amount_power
    # Stricter than plain cosine x sqrt(ratio): webcam testing found wrong steps scored too high.
    direction_power: float = 2.0
    amount_power: float = 1.0
    # Colour levels for each body part, by part score (set so correct dancing is ~65% green, ~24% red)
    good_score: float = 0.42
    close_score: float = 0.30
    # Timing
    lag_window_ms: float = 600.0     # student may be this far behind the teacher
    lead_window_ms: float = 200.0    # ... or slightly ahead
    # Other
    min_parts: int = 4               # fewer visible parts than this -> no score for the frame
    min_visibility: float = 0.5
    use_3d: bool = False             # compare 3D world directions instead of 2D image directions
    smoothing_s: float = 0.5         # time constant of the live score's smoothing
    part_weights: dict[str, float] = field(default_factory=dict)  # body part -> weight (default 1)
    # Shown score = raw score rescaled so display_floor -> 0% and display_ceiling -> 100%.
    # Calibrated with evaluate_scoring.py (raw -> shown): correct dancing 0.55 -> ~68%,
    # wrong routine 0.42 -> ~24%, standing still 0.38 -> ~13%, wrong genre 0.35 -> ~3%.
    display_floor: float = 0.37
    display_ceiling: float = 0.60
    # Colour of the shown score on the website: green from display_good, yellow from display_close.
    # (see display_floor for the shown scores of each test)
    display_good: float = 0.65
    display_close: float = 0.40


def display_score(raw: float, config: ScoringConfig) -> float:
    span = config.display_ceiling - config.display_floor
    return float(np.clip((raw - config.display_floor) / span, 0.0, 1.0))


@dataclass
class TeacherPoses:
    times_ms: np.ndarray    # (T,)
    keypoints: np.ndarray   # (T, 33, 3)
    world: np.ndarray       # (T, 33, 3)
    fps: float
    width: int
    height: int

    @classmethod
    def load(cls, path: str | Path) -> "TeacherPoses":
        d = np.load(path)
        return cls(d["timestamp_ms"].astype(np.float64), d["keypoints"], d["world"],
                   float(d["fps"]), int(d["width"]), int(d["height"]))

    def features(self, config: ScoringConfig):
        return pose_features(self.keypoints, self.world, config.use_3d, config.min_visibility)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between unit vectors along the last axis (broadcasts)."""
    cos = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def part_scores(angles_deg: np.ndarray, config: ScoringConfig) -> np.ndarray:
    span = config.zero_marks_deg - config.full_marks_deg
    return np.clip((config.zero_marks_deg - angles_deg) / span, 0.0, 1.0)


def motion_features(dirs: np.ndarray, valid: np.ndarray, times_ms: np.ndarray, delta_ms: float):
    """Movement of each part over the last delta_ms: (frames, parts, D) and validity (frames, parts)."""
    prev = np.searchsorted(times_ms, times_ms - delta_ms, side="left")
    elapsed = times_ms - times_ms[prev]
    ok = elapsed >= 0.5 * delta_ms  # need enough history
    motion = dirs - dirs[prev]
    mvalid = valid & valid[prev] & ok[:, None]
    return np.where(mvalid[..., None], motion, 0.0), mvalid


def score_parts(angles, both, s_motion, s_mvalid, t_motion, t_mvalid, config: ScoringConfig):
    """Shape and movement scores of every part. Inputs broadcast to (..., parts[, D]).

    Returns (frame score (...), per-part score for colouring (..., parts)).
    """
    shape = part_scores(angles, config)
    weights = np.array([config.part_weights.get(p, 1.0) for p in PART_NAMES])
    w_shape = both * weights
    wsum = w_shape.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        shape_mean = (shape * w_shape).sum(axis=-1) / wsum
    enough = (both.sum(axis=-1) >= config.min_parts) & (wsum > 0)

    mw = config.motion_weight
    if mw <= 0:
        return np.where(enough, shape_mean, np.nan), shape

    # No movement history for the student yet (first moments): don't score rather than guess.
    enough = enough & (both & s_mvalid).any(axis=-1)
    t_mag = np.linalg.norm(t_motion, axis=-1)
    s_mag = np.linalg.norm(s_motion, axis=-1)
    floor = config.motion_floor
    moving = both & s_mvalid & t_mvalid & ((t_mag > floor) | (s_mag > floor))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(np.sum(s_motion * t_motion, axis=-1) / np.maximum(t_mag * s_mag, 1e-9), 0.0, 1.0)
        ratio = np.minimum(t_mag, s_mag) / np.maximum(np.maximum(t_mag, s_mag), floor)
        movement = np.where((t_mag > floor) & (s_mag > floor),
                            cos ** config.direction_power * ratio ** config.amount_power, 0.0)
        w_move = moving * weights
        msum = w_move.sum(axis=-1)
        movement_mean = np.where(msum > 0, (movement * w_move).sum(axis=-1) / msum, 1.0)

    frame = np.where(enough, (1 - mw) * shape_mean + mw * movement_mean, np.nan)
    per_part = np.where(moving, (1 - mw) * shape + mw * movement, shape)
    return frame, per_part


def level_for(part_score: float, valid: bool, config: ScoringConfig) -> str:
    if not valid:
        return "unknown"
    if part_score >= config.good_score:
        return "good"
    if part_score >= config.close_score:
        return "close"
    return "wrong"


class _TeacherFeatures:
    def __init__(self, teacher: TeacherPoses, config: ScoringConfig):
        self.dirs, self.valid = teacher.features(config)
        self.motion, self.mvalid = motion_features(self.dirs, self.valid, teacher.times_ms, config.motion_delta_ms)


@dataclass
class FrameComparison:
    score: float | None                  # this frame's raw score in [0, 1], None if not scorable
    smoothed_score: float | None         # smoothed raw score
    display: float | None                # smoothed score rescaled for showing to the student
    part_levels: dict[str, str]          # body part -> good / close / wrong / unknown
    part_scores: dict[str, float]        # body part -> score in [0, 1]
    teacher_index: int | None            # matched teacher frame
    lag_ms: float | None                 # how far behind the teacher the student is (positive = behind)


@dataclass
class PoseComparer:
    """Live comparison of student frames against one teacher clip."""

    teacher: TeacherPoses
    config: ScoringConfig = field(default_factory=ScoringConfig)

    def __post_init__(self):
        self._t = _TeacherFeatures(self.teacher, self.config)
        self.reset()

    def reset(self):
        self._smoothed = None
        self._last_time = None
        self._history: deque = deque()  # (student_time_ms, dirs, valid)

    def _student_motion(self, dirs, valid, now_ms, delta_ms):
        self._history.append((now_ms, dirs, valid))
        while self._history and now_ms - self._history[0][0] > 2 * delta_ms:
            self._history.popleft()
        target = now_ms - delta_ms
        past = None
        for t, d, v in self._history:  # oldest frame at or after the target time
            if t >= target:
                past = (t, d, v)
                break
        if past is None or now_ms - past[0] < 0.5 * delta_ms:
            return np.zeros_like(dirs), np.zeros_like(valid)
        mvalid = valid & past[2]
        return np.where(mvalid[:, None], dirs - past[1], 0.0), mvalid

    def compare(self, student_keypoints: np.ndarray | None, video_time_ms: float,
                student_world: np.ndarray | None = None, student_time_ms: float | None = None,
                playback_rate: float = 1.0) -> FrameComparison:
        """Compare the student's pose (33, 3) at teacher-video time video_time_ms.

        student_time_ms is the student's own clock (e.g. webcam timestamp); it defaults to the video
        time. At slower playback the student's movement is measured over a proportionally longer time.
        """
        cfg = self.config
        unknown = FrameComparison(None, self._smoothed, self._display(), {p: "unknown" for p in PART_NAMES},
                                  {}, None, None)
        if student_keypoints is None:
            return unknown
        now = video_time_ms if student_time_ms is None else student_time_ms
        s_dirs, s_valid = pose_features(student_keypoints, student_world, cfg.use_3d, cfg.min_visibility)
        s_motion, s_mvalid = self._student_motion(s_dirs, s_valid, now, cfg.motion_delta_ms / playback_rate)

        times = self.teacher.times_ms
        lo = np.searchsorted(times, video_time_ms - cfg.lag_window_ms * playback_rate, side="left")
        hi = np.searchsorted(times, video_time_ms + cfg.lead_window_ms * playback_rate, side="right")
        if hi <= lo:
            return unknown

        t = self._t
        angles = angle_between(s_dirs, t.dirs[lo:hi])
        both = s_valid & t.valid[lo:hi]
        scores, parts = score_parts(angles, both, s_motion, s_mvalid, t.motion[lo:hi], t.mvalid[lo:hi], cfg)
        if not np.isfinite(scores).any():
            return unknown

        best = int(np.nanargmax(scores))
        score = float(scores[best])
        self._update_smoothing(score, now)
        return FrameComparison(
            score=score,
            smoothed_score=self._smoothed,
            display=self._display(),
            part_levels={p: level_for(parts[best, i], bool(both[best, i]), cfg) for i, p in enumerate(PART_NAMES)},
            part_scores={p: float(parts[best, i]) for i, p in enumerate(PART_NAMES) if both[best, i]},
            teacher_index=int(lo + best),
            lag_ms=float(video_time_ms - times[lo + best]),
        )

    def _display(self):
        return None if self._smoothed is None else display_score(self._smoothed, self.config)

    def _update_smoothing(self, score: float, time_ms: float):
        if self._smoothed is None or self._last_time is None:
            self._smoothed = score
        else:
            dt = max(0.0, (time_ms - self._last_time) / 1000)
            alpha = 1 - np.exp(-dt / self.config.smoothing_s) if self.config.smoothing_s > 0 else 1.0
            self._smoothed += alpha * (score - self._smoothed)
        self._last_time = time_ms


def compare_sequence(teacher: TeacherPoses, student_keypoints: np.ndarray, student_times_ms: np.ndarray,
                     student_world: np.ndarray | None = None, config: ScoringConfig | None = None,
                     offset_ms: float = 0.0) -> dict:
    """Score a whole recorded student performance against a teacher (used for offline evaluation).

    The student frame at time t is matched against teacher frames around t + offset_ms.
    Returns per-frame scores (NaN where not scorable), matched teacher indices and the mean score.
    """
    cfg = config or ScoringConfig()
    t = _TeacherFeatures(teacher, cfg)
    s_dirs, s_valid = pose_features(student_keypoints, student_world, cfg.use_3d, cfg.min_visibility)
    s_motion, s_mvalid = motion_features(s_dirs, s_valid, student_times_ms, cfg.motion_delta_ms)

    target = student_times_ms + offset_ms
    lo = np.searchsorted(teacher.times_ms, target - cfg.lag_window_ms, side="left")
    hi = np.searchsorted(teacher.times_ms, target + cfg.lead_window_ms, side="right")
    width = int((hi - lo).max()) if len(lo) else 0

    n_s, n_parts = s_dirs.shape[0], s_dirs.shape[1]
    per_frame = np.full(n_s, np.nan)
    best_idx = np.zeros(n_s, dtype=int)
    part_out = np.full((n_s, n_parts), np.nan)
    if width > 0:
        # Teacher frames in each student frame's window: (S, width) indices.
        idx = lo[:, None] + np.arange(width)[None]
        in_win = idx < hi[:, None]
        idx = np.clip(idx, 0, len(teacher.times_ms) - 1)

        angles = angle_between(s_dirs[:, None], t.dirs[idx])
        both = s_valid[:, None] & t.valid[idx] & in_win[..., None]
        scores, parts = score_parts(angles, both, s_motion[:, None], s_mvalid[:, None],
                                    t.motion[idx], t.mvalid[idx], cfg)
        scores = np.where(in_win, scores, np.nan)
        scorable = np.isfinite(scores).any(axis=1)
        b = np.argmax(np.where(np.isfinite(scores), scores, -1.0), axis=1)
        rows = np.arange(n_s)
        per_frame = np.where(scorable, scores[rows, b], np.nan)
        best_idx = idx[rows, b]
        part_out = np.where(both[rows, b] & scorable[:, None], parts[rows, b], np.nan)

    return {
        "per_frame": per_frame,
        "teacher_index": best_idx,
        "part_scores": part_out,  # (student frames, parts) score in [0, 1], NaN = not scored
        "mean_score": float(np.nanmean(per_frame)) if np.isfinite(per_frame).any() else float("nan"),
        "scored_fraction": float(np.isfinite(per_frame).mean()) if len(per_frame) else 0.0,
    }
