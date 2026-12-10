// JavaScript port of pose_detection/angles.py + pose_detection/compare.py.
// Settings come from data/library.json (exported from Python's ScoringConfig), so the website
// scores exactly like evaluate_scoring.py.
//
// Two checks per body part:
//   shape     the angle between the student's and the teacher's segment direction
//   movement  how the segment moved over the last motion_delta_ms: same direction, similar amount
// frame score = (1 - motion_weight) * mean shape + motion_weight * mean movement over moving parts

// MediaPipe landmark indices of left/right pairs, used to mirror a pose.
const LR_PAIRS = [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18],
  [19, 20], [21, 22], [23, 24], [25, 26], [27, 28], [29, 30], [31, 32]];
const MIRROR_INDEX = Array.from({ length: 33 }, (_, i) => i);
for (const [a, b] of LR_PAIRS) { MIRROR_INDEX[a] = b; MIRROR_INDEX[b] = a; }

/** A pose is an array of 33 {x, y, v}: x, y normalised to [0, 1], v = visibility. */
export function poseFromFlat(flat) {
  if (!flat) return null;
  const pose = new Array(33);
  for (let i = 0; i < 33; i++) pose[i] = { x: flat[3 * i], y: flat[3 * i + 1], v: flat[3 * i + 2] };
  return pose;
}

export function poseFromMediaPipe(landmarks) {
  return landmarks.map((l) => ({ x: l.x, y: l.y, v: l.visibility ?? 1 }));
}

/** Mirror image of a pose: x flips and left/right labels swap (what a student copying a screen does). */
export function mirrorPose(pose) {
  return MIRROR_INDEX.map((src) => ({ x: 1 - pose[src].x, y: pose[src].y, v: pose[src].v }));
}

function point(pose, ref) {
  if (ref === "mid_shoulder") return midpoint(pose[11], pose[12]);
  if (ref === "mid_hip") return midpoint(pose[23], pose[24]);
  return pose[ref];
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) };
}

/** Movement of each part between two feature sets: {motion: Float32Array(parts*2), valid: Uint8Array}. */
function motionBetween(now, past, n) {
  const motion = new Float32Array(n * 2);
  const valid = new Uint8Array(n);
  if (!past) return { motion, valid };
  for (let i = 0; i < n; i++) {
    if (now.valid[i] && past.valid[i]) {
      motion[2 * i] = now.dirs[2 * i] - past.dirs[2 * i];
      motion[2 * i + 1] = now.dirs[2 * i + 1] - past.dirs[2 * i + 1];
      valid[i] = 1;
    }
  }
  return { motion, valid };
}

export class Scorer {
  /**
   * @param {object} config     scoring settings from library.json
   * @param {object} bodyParts  name -> [from, to] landmark refs from library.json
   */
  constructor(config, bodyParts) {
    this.config = config;
    this.partNames = Object.keys(bodyParts);
    this.parts = Object.values(bodyParts);
    const weights = config.part_weights || {};
    this.weights = this.partNames.map((p) => weights[p] ?? 1);
    this.reset();
  }

  /**
   * Direction of every body part. Pixel aspect matters, so normalised coords are scaled by the
   * image size. Returns {dirs: Float32Array(parts*2), valid: Uint8Array(parts)}.
   */
  features(pose, width, height) {
    const n = this.parts.length;
    const dirs = new Float32Array(n * 2);
    const valid = new Uint8Array(n);
    if (!pose) return { dirs, valid };
    for (let i = 0; i < n; i++) {
      const a = point(pose, this.parts[i][0]);
      const b = point(pose, this.parts[i][1]);
      const dx = (b.x - a.x) * width;
      const dy = (b.y - a.y) * height;
      const len = Math.hypot(dx, dy);
      if (len > 1e-6 && Math.min(a.v, b.v) >= this.config.min_visibility) {
        dirs[2 * i] = dx / len;
        dirs[2 * i + 1] = dy / len;
        valid[i] = 1;
      }
    }
    return { dirs, valid };
  }

  /** Precompute teacher features and movement. teacher = {times_ms, frames (flat or null), width, height}. */
  setTeacher(teacher) {
    const n = this.parts.length;
    const times = teacher.times_ms;
    this.teacherTimes = times;
    const feats = teacher.frames.map((f) => this.features(poseFromFlat(f), teacher.width, teacher.height));
    const delta = this.config.motion_delta_ms;
    this.teacherFeatures = feats.map((f, i) => {
      const prev = lowerBound(times, times[i] - delta);
      const enough = times[i] - times[prev] >= 0.5 * delta;
      const { motion, valid: mvalid } = motionBetween(f, enough ? feats[prev] : null, n);
      return { ...f, motion, mvalid };
    });
    this.reset();
  }

  reset() {
    this.smoothed = null;
    this.lastTime = null;
    this.history = []; // student {time, dirs, valid}, for measuring movement
  }

  shapeScore(angleDeg) {
    const { full_marks_deg: full, zero_marks_deg: zero } = this.config;
    return Math.min(1, Math.max(0, (zero - angleDeg) / (zero - full)));
  }

  level(partScore) {
    if (partScore >= this.config.good_score) return "good";
    if (partScore >= this.config.close_score) return "close";
    return "wrong";
  }

  /** Shown score: raw score rescaled so display_floor -> 0 and display_ceiling -> 1. */
  display(raw) {
    if (raw === null || raw === undefined) return null;
    const { display_floor: lo, display_ceiling: hi } = this.config;
    return Math.min(1, Math.max(0, (raw - lo) / (hi - lo)));
  }

  /** Student movement over the last deltaMs of the student's own clock. */
  studentMotion(feat, nowMs, deltaMs) {
    this.history.push({ time: nowMs, dirs: feat.dirs, valid: feat.valid });
    while (this.history.length && nowMs - this.history[0].time > 2 * deltaMs) this.history.shift();
    const target = nowMs - deltaMs;
    const past = this.history.find((h) => h.time >= target);
    if (!past || nowMs - past.time < 0.5 * deltaMs) return motionBetween(feat, null, this.parts.length);
    return motionBetween(feat, past, this.parts.length);
  }

  /** Score the student against one teacher frame. */
  scoreAgainst(student, teacher) {
    const cfg = this.config;
    const n = this.parts.length;
    const mw = cfg.motion_weight;
    const floor = cfg.motion_floor;
    const partScores = new Array(n).fill(null);
    let shapeSum = 0, shapeW = 0, count = 0, moveSum = 0, moveW = 0, withHistory = 0;

    for (let i = 0; i < n; i++) {
      if (!student.valid[i] || !teacher.valid[i]) continue;
      const w = this.weights[i];
      const cos = student.dirs[2 * i] * teacher.dirs[2 * i] + student.dirs[2 * i + 1] * teacher.dirs[2 * i + 1];
      const shape = this.shapeScore((Math.acos(Math.min(1, Math.max(-1, cos))) * 180) / Math.PI);
      shapeSum += w * shape;
      shapeW += w;
      count++;
      partScores[i] = shape;

      if (student.mvalid[i]) withHistory++;
      if (mw > 0 && student.mvalid[i] && teacher.mvalid[i]) {
        const sx = student.motion[2 * i], sy = student.motion[2 * i + 1];
        const tx = teacher.motion[2 * i], ty = teacher.motion[2 * i + 1];
        const sMag = Math.hypot(sx, sy), tMag = Math.hypot(tx, ty);
        if (sMag > floor || tMag > floor) {
          let movement = 0;
          if (sMag > floor && tMag > floor) {
            const c = Math.min(1, Math.max(0, (sx * tx + sy * ty) / Math.max(sMag * tMag, 1e-9)));
            const ratio = Math.min(sMag, tMag) / Math.max(sMag, tMag, floor);
            movement = Math.pow(c, cfg.direction_power) * Math.pow(ratio, cfg.amount_power);
          }
          moveSum += w * movement;
          moveW += w;
          partScores[i] = (1 - mw) * shape + mw * movement;
        }
      }
    }
    // No movement history for the student yet (first moments): don't score rather than guess.
    if (count < cfg.min_parts || shapeW <= 0 || (mw > 0 && withHistory === 0)) return { score: null, partScores };
    const shapeMean = shapeSum / shapeW;
    const moveMean = moveW > 0 ? moveSum / moveW : 1;
    return { score: mw > 0 ? (1 - mw) * shapeMean + mw * moveMean : shapeMean, partScores };
  }

  /**
   * Compare the student's pose with the teacher around teacher-video time videoTimeMs.
   * nowMs is the student's own clock (webcam frame time). At slower playback (rate < 1) the
   * lag window shrinks and the student's movement is measured over a longer time.
   */
  compare(pose, width, height, videoTimeMs, rate = 1, nowMs = videoTimeMs) {
    const cfg = this.config;
    const feat = this.features(pose, width, height);
    const { motion, valid: mvalid } = this.studentMotion(feat, nowMs, cfg.motion_delta_ms / rate);
    const student = { ...feat, motion, mvalid };

    const lo = lowerBound(this.teacherTimes, videoTimeMs - cfg.lag_window_ms * rate);
    const hi = upperBound(this.teacherTimes, videoTimeMs + cfg.lead_window_ms * rate);
    let best = null, bestIdx = -1;
    for (let j = lo; j < hi; j++) {
      const r = this.scoreAgainst(student, this.teacherFeatures[j]);
      if (r.score !== null && (best === null || r.score > best.score)) { best = r; bestIdx = j; }
    }

    const levels = {};
    if (!best) {
      for (const name of this.partNames) levels[name] = "unknown";
      return { score: null, smoothed: this.smoothed, display: this.display(this.smoothed), levels, teacherIndex: null, lagMs: null };
    }
    this.partNames.forEach((name, i) => {
      levels[name] = best.partScores[i] === null ? "unknown" : this.level(best.partScores[i]);
    });
    this.updateSmoothing(best.score, nowMs);
    return {
      score: best.score,
      smoothed: this.smoothed,
      display: this.display(this.smoothed),
      levels,
      teacherIndex: bestIdx,
      lagMs: videoTimeMs - this.teacherTimes[bestIdx],
    };
  }

  updateSmoothing(score, timeMs) {
    if (this.smoothed === null || this.lastTime === null) {
      this.smoothed = score;
    } else {
      const dt = Math.max(0, (timeMs - this.lastTime) / 1000);
      const tau = this.config.smoothing_s;
      const alpha = tau > 0 ? 1 - Math.exp(-dt / tau) : 1;
      this.smoothed += alpha * (score - this.smoothed);
    }
    this.lastTime = timeMs;
  }
}

function lowerBound(arr, value) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < value) lo = mid + 1; else hi = mid; }
  return lo;
}

function upperBound(arr, value) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] <= value) lo = mid + 1; else hi = mid; }
  return lo;
}
