"""Check metric-scale trajectories and motion missed by per-pair PnP."""
from pathlib import Path
import csv
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent.parent
work = root.parent
output = Path(__file__).resolve().parent
conditions = {
    "Street_01": (work / "Street_01", "street1.txt", "translation_units_matched",
                  "diagnostics/depth_units/M2DGR/OpenVO/model_ep-022"),
    "Street_02": (root, "street2.txt", "translation", "M2DGR/OpenVO/model_ep-022"),
}

def load_poses(path, n):
    poses = np.loadtxt(path)
    assert poses.shape == (n, 12) and np.isfinite(poses).all(), path
    poses = poses.reshape(-1, 3, 4)
    np.testing.assert_allclose(poses[0], np.eye(4)[:3], atol=1e-6)
    return poses

def norm(vectors):
    return np.linalg.norm(vectors, axis=1)

def align(source, target):
    centered = source - source.mean(0)
    u, _, vt = np.linalg.svd(centered.T @ (target - target.mean(0)))
    return centered @ u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt + target.mean(0)

def max_gap(mask):
    gaps = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(gaps[1::2] - gaps[::2], initial=0))

figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
report = {}
for (seq, (folder, gt_name, experiment, base)), (left, right) in zip(conditions.items(), axes):
    stamps = np.loadtxt(folder / "selected_ns.txt", dtype=np.int64)
    t = (stamps - stamps[0]) * 1e-9
    g = np.loadtxt(folder / gt_name)
    gt_t = g[:, 0] - stamps[0] * 1e-9
    assert gt_t[0] <= t[0] < t[-1] <= gt_t[-1] and np.all(np.diff(t) > 0)
    truth = np.stack([np.interp(t, gt_t, g[:,i] - g[0,i]) for i in (1,2,3)], axis=1)
    depth_paths = sorted((folder / "depth_5hz").glob("*.png"))
    assert [p.name for p in depth_paths] == [f"{i:06d}.png" for i in range(len(stamps))]
    calibration = (folder/"calibration.txt").read_text().split("lidar2camera:")[1]
    items = re.search(r"data:\s*\[([^\]]+)\]", calibration).group(1).replace(chr(0xff0c), ",")
    lever = np.linalg.inv(np.array([float(x) for x in items.split(",")]).reshape(4,4))[:,3]
    trajectories = folder / "experiment" / experiment
    with (trajectories / "steps.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(r["second"]) for r in rows] == list(range(1, len(stamps)))
    accepted = np.array([bool(row["pnp_m"]) for row in rows])
    gt_steps = norm(np.diff(truth, axis=0))
    _, _, basis = np.linalg.svd(truth - truth.mean(0), full_matrices=False)
    level = (truth - truth[0]) @ basis[:2].T
    left.plot(*level.T, color="black", label="RTK")
    previous_metrics = json.loads((trajectories / "metrics.json").read_text())
    report[seq] = {
        "reference_m": float(gt_steps.sum()),
        "reference_on_accepted_m": float(gt_steps[accepted].sum()),
        "reference_on_held_m": float(gt_steps[~accepted].sum()),
        "longest_hold_pairs": max_gap(~accepted),
        "accepted_pairs": int(accepted.sum()),
        "pairs": len(accepted),
    }
    variants = [
        ("OpenVO",folder/"experiment"/base/(seq+".txt"), "#a24b33"),
        ("PnP with hold",trajectories/"pnp_hold.txt", "#0c7780"),
        ("PnP with short keyframes",trajectories/"pnp_keyframe_hold.txt", "#7f63a1"),
    ]
    for label, path, color in variants:
        poses = load_poses(path, len(stamps))
        points = poses @ lever
        fitted = align(points, truth)
        err = norm(fitted - truth)
        steps = norm(np.diff(points, axis=0))
        np.testing.assert_allclose(np.mean(err**2)**0.5,previous_metrics[label]["ATE_m"], atol=1e-6)
        xt = (fitted - truth[0]) @ basis[:2].T
        left.plot(*xt.T, color=color,label=label)
        right.plot(t,err,color=color,label=label)
        report[seq][label] = {
            "accepted_path_m": float(steps[accepted].sum()),
            "failed_path_m": float(steps[~accepted].sum()),
            "ATE_m": float(np.mean(err**2)**0.5),
        }
    left.set(xlabel="Trajectory principal axis 1 (m)",ylabel="Axis 2 (m)",title=seq,aspect="equal")
    right.set(xlabel="Time (s)",ylabel="Position error (m)",title=seq+" after rigid alignment")
    for ax in (left,right):
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
figure.savefig(output / "aligned_comparison.png",dpi=160)
(output / "coverage_analysis.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
