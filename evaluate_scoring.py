"""Check that the pose-comparison scoring behaves sensibly, using only the teacher library.

Each test uses library clips as "teacher" and "student":
  self            teacher vs itself                                -> ~100%
  delayed         teacher vs itself, student 300 ms behind         -> stays high (lag tolerance)
  mirrored        teacher vs its mirror image, mirror undone       -> ~100% (mirroring handled correctly)
  unmirrored      teacher vs its mirror image, mirror NOT undone   -> lower (left/right matters)
  same            different dancers, SAME choreography             -> high  (stand-in for a correct student)
  different       same genre & level, DIFFERENT choreography       -> lower (hard case: similar style and music)
  other_genre     same level, different genre                      -> lower
  standing_still  student holds the routine's first pose throughout -> low

Different dancers' clips aren't guaranteed to start at the same moment, so for pair tests the best
global time offset within +/- --max-offset seconds is searched (the same search for every test).

Examples:
  python evaluate_scoring.py
  python evaluate_scoring.py --compare-2d-3d
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pose_detection.angles import PART_NAMES, mirror_pose
from pose_detection.compare import ScoringConfig, TeacherPoses, compare_sequence, display_score

ORDER = ["self", "delayed", "mirrored", "unmirrored", "same", "different", "other_genre", "standing_still"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default="teachers/library.json")
    p.add_argument("--use-3d", action="store_true", help="score with 3D world directions")
    p.add_argument("--compare-2d-3d", action="store_true", help="run with both 2D and 3D and compare")
    p.add_argument("--max-offset", type=float, default=2.0, help="seconds searched for pair alignment")
    p.add_argument("--max-pairs", type=int, default=40, help="cap on pairs for the different/other_genre tests")
    p.add_argument("--output", default="outputs/scoring_eval.csv")
    return p.parse_args()


def best_offset(teacher, student, config, max_offset_s, step_ms=100):
    best = None
    for offset in np.arange(-max_offset_s * 1000, max_offset_s * 1000 + 1, step_ms):
        r = compare_sequence(teacher, student.keypoints, student.times_ms, student.world, config, offset)
        if np.isfinite(r["mean_score"]) and (best is None or r["mean_score"] > best[0]):
            best = (r["mean_score"], offset, np.nanmean(r["part_scores"], axis=0))
    return best or (np.nan, np.nan, np.full(len(PART_NAMES), np.nan))


def standing_still(clip: TeacherPoses) -> TeacherPoses:
    kp, world = clip.keypoints.copy(), clip.world.copy()
    kp[:], world[:] = kp[0], world[0]
    return TeacherPoses(clip.times_ms, kp, world, clip.fps, clip.width, clip.height)


def run(library, config, args, label):
    poses = {e["id"]: TeacherPoses.load(e["poses"]) for e in library}
    rows = []

    def add(test, a, b, score, offset=0.0, parts=None):
        row = {"method": label, "test": test, "teacher": a, "student": b, "score": score,
               "shown": display_score(score, config) if np.isfinite(score) else np.nan, "offset_ms": offset}
        if parts is not None:
            row.update({f"part_{p}": v for p, v in zip(PART_NAMES, parts)})
        rows.append(row)

    for e in library:
        t = poses[e["id"]]
        add("self", e["id"], e["id"], compare_sequence(t, t.keypoints, t.times_ms, t.world, config)["mean_score"])
        add("delayed", e["id"], e["id"],
            compare_sequence(t, t.keypoints, t.times_ms + 300, t.world, config)["mean_score"])
        m_kp, m_world = mirror_pose(t.keypoints, t.width, t.world)
        back_kp, back_world = mirror_pose(m_kp, t.width, m_world)  # mirror undone, as the website does
        add("mirrored", e["id"], e["id"], compare_sequence(t, back_kp, t.times_ms, back_world, config)["mean_score"])
        flipped, flipped_world = t.keypoints.copy(), t.world.copy()  # flipped image, labels not swapped
        flipped[..., 0] = t.width - flipped[..., 0]
        flipped_world[..., 0] *= -1
        add("unmirrored", e["id"], e["id"],
            compare_sequence(t, flipped, t.times_ms, flipped_world, config)["mean_score"])

    rng = np.random.default_rng(0)
    groups = {}
    for e in library:
        groups.setdefault((e["genre"], e["level"], e["choreo"]), []).append(e)
    same = [(a, b) for g in groups.values() for a, b in itertools.permutations(g, 2)]
    different = [(a, b) for a, b in itertools.permutations(library, 2)
                 if a["genre"] == b["genre"] and a["level"] == b["level"] and a["choreo"] != b["choreo"]]
    other = [(a, b) for a, b in itertools.permutations(library, 2)
             if a["genre"] != b["genre"] and a["level"] == b["level"]]
    rng.shuffle(different)
    rng.shuffle(other)
    still = [(e, e) for e in (library[i] for i in rng.choice(len(library), min(args.max_pairs, len(library)), replace=False))]

    for test, pairs in (("same", same), ("different", different[: args.max_pairs]),
                        ("other_genre", other[: args.max_pairs]), ("standing_still", still)):
        for a, b in pairs:
            student = standing_still(poses[b["id"]]) if test == "standing_still" else poses[b["id"]]
            score, offset, parts = best_offset(poses[a["id"]], student, config, args.max_offset)
            add(test, a["id"], b["id"], score, offset, parts)
        print(f"  [{label}] {test}: {len(pairs)} pairs done", flush=True)

    return pd.DataFrame(rows)


def auc(pos, neg):
    pos, neg = np.asarray(pos)[np.isfinite(pos)], np.asarray(neg)[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main():
    args = parse_args()
    library = json.loads(Path(args.library).read_text())
    print(f"Evaluating scoring on {len(library)} teacher clips")

    methods = [("2d", False), ("3d", True)] if args.compare_2d_3d else [("3d" if args.use_3d else "2d", args.use_3d)]
    results = pd.concat([run(library, ScoringConfig(use_3d=u), args, label) for label, u in methods])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)

    for method, df in results.groupby("method"):
        table = (df.groupby("test")[["score", "shown"]].agg(["mean", "min", "max"])
                 .reindex([t for t in ORDER if t in set(df.test)]))
        table.columns = [f"{a}_{b}" for a, b in table.columns]
        table["count"] = df.groupby("test").size()
        same = df.loc[df.test == "same", "score"]
        table["auc_vs_same"] = [auc(same, df.loc[df.test == t, "score"]) if t in ORDER[5:] else np.nan
                                for t in table.index]
        print(f"\n[{method}] raw score and score shown to the student, by test:")
        print(table.round(3).to_string())

        pairs = df[df.test.isin(["same", "different", "other_genre", "standing_still"])]
        per_part = pairs.groupby("test")[[f"part_{p}" for p in PART_NAMES]].mean().T
        per_part.index = PART_NAMES
        print(f"\n[{method}] mean score per body part:")
        print(per_part[[c for c in ORDER if c in per_part.columns]].round(2).to_string())

    print("\nAUC = chance that a correct student (same choreography) outscores the other case "
          "(1.0 = always, 0.5 = coin flip).")
    print(f"Details saved to {args.output}")


if __name__ == "__main__":
    main()
