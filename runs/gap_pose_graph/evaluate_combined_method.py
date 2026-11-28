"""Evaluate global cycle graph followed by local reanchored gap repair."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    error = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
    return float(np.sqrt(np.mean(np.square(error))))


def step_errors(poses, truth):
    estimate_steps = np.linalg.solve(poses[:-1], poses[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)
    trace = np.trace(residual[:, :3, :3], axis1=1, axis2=2)
    rotation = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    return translation, rotation


def aggregate(rows):
    methods = ("baseline", "graph", "combined")
    result = {"count": len(rows), "ATE": {}, "eligible_gaps": {}}
    for method in methods:
        values = np.asarray([row[f"ATE_{method}_m"] for row in rows])
        result["ATE"][method] = {
            "mean_m": float(values.mean()),
            "improved_vs_baseline": int(np.sum(
                values < np.asarray([row["ATE_baseline_m"] for row in rows]) - 1e-12
            )),
            "worsened_vs_baseline": int(np.sum(
                values > np.asarray([row["ATE_baseline_m"] for row in rows]) + 1e-12
            )),
        }
    baseline_ate = result["ATE"]["baseline"]["mean_m"]
    for method in ("graph", "combined"):
        result["ATE"][method]["relative_mean_improvement"] = float(
            (baseline_ate - result["ATE"][method]["mean_m"]) / baseline_ate
        )

    gap_count = sum(row["eligible_gap_count"] for row in rows)
    result["eligible_gaps"]["count"] = gap_count
    for error_name in ("translation_m", "rotation_deg"):
        result["eligible_gaps"][error_name] = {}
        for method in methods:
            total = sum(
                row[f"eligible_{method}_{error_name}_sum"] for row in rows
            )
            result["eligible_gaps"][error_name][method] = float(total / gap_count)
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--graph-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--masks", type=int, nargs="+", required=True)
parser.add_argument("--seed-start", type=int, default=20261127)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_cycle_graph import refine_cycle_graph  # noqa: E402
from refine_gap_translation import refine_gaps  # noqa: E402

configs = {
    "05": args.helpers / "gap_pose_guard_random/KITTI_05_405",
    "07": args.helpers / "gap_pose_guard_random/KITTI_07_700",
    "09": args.helpers / "gap_pose_guard_new_holdout/random_rgb/KITTI_09_600",
    "10": args.helpers / "gap_pose_guard_new_holdout/random_rgb/KITTI_10_400",
}

rows = []
for mask_id in args.masks:
    seed = args.seed_start + mask_id
    for sequence, sequence_root in configs.items():
        mask_root = sequence_root / f"mask_{mask_id:02d}_seed_{seed}"
        official_path = (
            mask_root / f"published/KITTI_X/OpenVO/model_ep-022/{sequence}.txt"
        )
        matches = list(args.graph_root.glob(
            f"validation_masks_*/mask_{mask_id:02d}/{sequence}/edges/"
            f"{sequence}_cycle_edges.npz"
        ))
        if len(matches) != 1:
            raise ValueError(
                f"Expected one edge cache for mask {mask_id} sequence {sequence}: {matches}"
            )
        cache = np.load(matches[0])
        pair_indices = cache["pair_indices"]
        predicted_edges = cache["predicted_edges"]
        kept = cache["kept_frames"].astype(int)
        skip_edges = np.asarray([
            transform
            for (_, _, stride, _), transform in zip(pair_indices, predicted_edges)
            if int(stride) == 2
        ])

        timestamps_s = np.loadtxt(mask_root / "timestamps_ns.txt", ndmin=1) * 1e-9
        baseline = load_poses(official_path)
        truth_all = load_poses(
            args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
        )
        truth = truth_all[kept]
        graph, graph_diagnostics = refine_cycle_graph(
            baseline, skip_edges, timestamps_s, 0.1
        )
        variants, gap_diagnostics = refine_gaps(
            graph,
            timestamps_s,
            nominal_period=0.1,
            recovery_s=0.5,
        )
        combined = variants["gap_guard_reanchored"]
        eligible = np.diff(kept) > 2

        row = {
            "mask_id": mask_id,
            "seed": seed,
            "sequence": sequence,
            "graph_accepted": graph_diagnostics["accepted"],
            "graph_coherence": graph_diagnostics["coherence"],
            "eligible_gap_count": int(eligible.sum()),
            "ATE_baseline_m": ate(baseline, truth),
            "ATE_graph_m": ate(graph, truth),
            "ATE_combined_m": ate(combined, truth),
            "gap_bridge_count": int(sum(item[-1] for item in gap_diagnostics)),
        }
        for method, poses in (
            ("baseline", baseline),
            ("graph", graph),
            ("combined", combined),
        ):
            translation, rotation = step_errors(poses, truth)
            row[f"eligible_{method}_translation_m_sum"] = float(
                translation[eligible].sum()
            )
            row[f"eligible_{method}_rotation_deg_sum"] = float(
                rotation[eligible].sum()
            )
        rows.append(row)
        print(json.dumps(row), flush=True)

report = {
    "protocol": {
        "graph": "published-protocol stride-2, weight 3, Cauchy 0.05 m, coherence >= 0.65",
        "local": "gap_guard_reanchored, 2.5 periods, 8 deg, recovery 0.5 s",
        "composition": "global graph followed by local reanchored repair",
    },
    "overall": aggregate(rows),
    "by_sequence": {
        sequence: aggregate([row for row in rows if row["sequence"] == sequence])
        for sequence in sorted(configs)
    },
    "rows": rows,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps({"overall": report["overall"], "by_sequence": report["by_sequence"]}, indent=2))
