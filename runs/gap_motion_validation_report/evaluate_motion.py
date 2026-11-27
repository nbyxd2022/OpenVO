"""Evaluate fixed gap-correction methods on identical retained frame times."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
for name in ("baseline", "frames", "timestamps", "truth", "output"):
    p.add_argument("--" + name, type=Path, required=True)
args = p.parse_args()

def read_trajectory(path):
    a = np.loadtxt(path, ndmin=2)
    assert a.shape[1] == 12 and np.isfinite(a).all()
    t = np.tile(np.eye(4), (len(a), 1, 1))
    t[:, :3] = a.reshape(-1, 3, 4)
    return t

frame_ids = np.loadtxt(args.frames, dtype=int)
ns = np.loadtxt(args.timestamps, dtype=np.int64)
targets = read_trajectory(args.truth)[frame_ids]
reference = np.linalg.solve(targets[0], targets)
ref_step = np.linalg.solve(reference[:-1], reference[1:])
gap = np.diff(ns) * 1e-9 >= .25
assert len(frame_ids) == len(ns)
out = args.output
with (out / "gap_diagnostics.csv").open() as file:
    rows = list(csv.DictReader(file))
active = [row for row in rows if float(row["weight"]) > 0]
report = {
    "first_frame": int(frame_ids[0]), "last_frame": int(frame_ids[-1]),
    "frames": len(ns), "long_gaps": int(gap.sum()),
    "eligible_gaps": len(rows), "weighted_gaps": len(active),
    "long_gap_s_range": [float(x) for x in np.quantile((np.diff(ns)*1e-9)[gap],[0,1])] if gap.any() else [],
    "max_additional_lookahead_s": max([float(r["lookahead_s"]) for r in active], default=0),
    "models": {},
}
paths = {"original": args.baseline}
for name in ("previous_velocity", "two_sided", "agreement_weighted"):
    paths[name] = out / (name + ".txt")
original_rotation = None
baseline_error = None
for name, path in paths.items():
    estimate = read_trajectory(path)
    assert estimate.shape == reference.shape
    estimate = np.linalg.solve(estimate[0], estimate)
    step = np.linalg.solve(estimate[:-1], estimate[1:])
    if original_rotation is None:
        original_rotation = step[:, :3, :3]
    else:
        np.testing.assert_allclose(step[:, :3, :3], original_rotation, atol=1e-8, rtol=0)
    d = np.linalg.solve(ref_step,step)
    error = np.linalg.norm(d[:, :3, 3],axis=1)
    if baseline_error is None:
        baseline_error = error
    position_error = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
    report["models"][name] = {
        "long_gap_translation_mean_m": float(error[gap].mean()) if gap.any() else None,
        "long_gap_translation_p90_m": float(np.quantile(error[gap], .90)) if gap.any() else None,
        "improved_long_gaps": int(np.sum((error + 1e-8 < baseline_error) & gap)),
        "worsened_long_gaps": int(np.sum((error > baseline_error + 1e-8) & gap)),
        "ATE_m": float(np.sqrt(np.mean(position_error**2))),
        "path_m": float(np.linalg.norm(np.diff(estimate[:, :3, 3], axis=0), axis=1).sum()),
    }
(out / "comparison.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
