"""Frozen validation on new straight/turning KITTI windows."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    error = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
    return float(np.sqrt(np.mean(np.square(error))))


def path_length(poses):
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())


def step_errors(poses, truth):
    estimate_steps = np.linalg.solve(poses[:-1], poses[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)
    trace = np.trace(residual[:, :3, :3], axis1=1, axis2=2)
    rotation = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    return translation, rotation


def run_logged(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def aggregate(rows):
    methods = (
        "baseline", "local", "ungated_graph", "gated_graph", "combined",
        "motion_aware", "directional_graph", "directional_combined",
    )
    if not rows:
        return {
            "count": 0,
            "graph_accepted": 0,
            "ATE": {},
            "eligible_gaps": {"count": 0},
        }
    baseline = np.asarray([row["ATE_baseline_m"] for row in rows])
    summary = {
        "count": len(rows),
        "graph_accepted": int(sum(row["graph_accepted"] for row in rows)),
        "ATE": {},
    }
    for method in methods:
        values = np.asarray([row[f"ATE_{method}_m"] for row in rows])
        entry = {
            "mean_m": float(values.mean()),
            "improved": int(np.sum(values < baseline - 1e-12)),
            "worsened": int(np.sum(values > baseline + 1e-12)),
        }
        if method != "baseline":
            entry["relative_mean_improvement"] = float(
                (baseline.mean() - values.mean()) / baseline.mean()
            )
        summary["ATE"][method] = entry

    gap_count = sum(row["eligible_gap_count"] for row in rows)
    summary["eligible_gaps"] = {"count": gap_count}
    if gap_count:
        for error_name in ("translation_m", "rotation_deg"):
            summary["eligible_gaps"][error_name] = {
                method: float(sum(
                    row[f"eligible_{method}_{error_name}_sum"] for row in rows
                ) / gap_count)
                for method in methods
            }
    return summary


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--kitti", type=Path, required=True)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--prepared", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--trajectory-root",
    type=Path,
    help="Export full clean trajectories as METHOD/SEQUENCE.txt for KITTI eval.",
)
parser.add_argument("--masks", type=int, default=5)
parser.add_argument("--seed-start", type=int, default=20261201)
parser.add_argument(
    "--max-samples",
    type=int,
    help="Stop after this many conditions; intended for end-to-end smoke tests.",
)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_cycle_graph import refine_cycle_graph  # noqa: E402
from refine_gap_translation import refine_gaps  # noqa: E402
from refine_motion_aware_graph import (  # noqa: E402
    DEFAULT_RELATIVE_GAP_DISAGREEMENT_THRESHOLD,
    DEFAULT_TURNING_P90_THRESHOLD_DEG_S,
    refine_motion_aware_graph,
)

selection = json.loads(args.selection.read_text())
rows = []
for sequence, sequence_values in selection["sequences"].items():
    full_times = np.loadtxt(
        args.kitti / f"sequences/{sequence}/times.txt", ndmin=1
    )
    truth_all = load_poses(
        args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
    )
    for motion, window in sequence_values["selected"].items():
        start, stop = window["start"], window["stop"]
        prepared_root = args.prepared / f"{sequence}_{motion}_{start}"
        source_rgb = prepared_root / f"input_rgb/sequences/{sequence}/image_2"
        source_depth = prepared_root / f"input_depth/sequences/{sequence}/image_2"
        for condition_index in range(-1, args.masks):
            clean = condition_index < 0
            condition = "clean" if clean else f"mask_{condition_index:02d}"
            # InferDataset uses the presence of "KITTI" in the image path to
            # apply the same crop as the official KITTI evaluation pipeline.
            condition_root = (
                args.output / f"KITTI_{sequence}_{motion}_{start}" / condition
            )
            input_rgb = condition_root / f"input_rgb/sequences/{sequence}/image_2"
            input_depth = condition_root / f"input_depth/sequences/{sequence}/image_2"
            input_rgb.mkdir(parents=True, exist_ok=True)
            input_depth.mkdir(parents=True, exist_ok=True)

            frames = np.arange(start, stop + 1)
            if clean:
                kept = frames
                removed = np.asarray([], dtype=int)
                seed = None
            else:
                seed = args.seed_start + condition_index
                rng = np.random.default_rng(seed)
                missing_counts = rng.permutation(np.repeat(np.arange(1, 6), 2))
                removed_list = []
                for block, count_value in enumerate(missing_counts):
                    count = int(count_value)
                    offset = int(rng.integers(2, 14 - count))
                    removed_list.extend(
                        (start + 15 * block + np.arange(offset, offset + count)).tolist()
                    )
                removed = np.asarray(removed_list, dtype=int)
                kept = frames[~np.isin(frames, removed)]
                if len(kept) != 121 or len(removed) != 30:
                    raise AssertionError("Random masks must retain 121 of 151 frames")

            for frame in kept:
                name = f"{frame:06d}.png"
                for source_folder, destination_folder in (
                    (source_rgb, input_rgb),
                    (source_depth, input_depth),
                ):
                    source = source_folder / name
                    link = destination_folder / name
                    if not source.is_file():
                        raise FileNotFoundError(source)
                    if not link.exists():
                        link.symlink_to(source.resolve())

            timestamps_s = full_times[kept] - full_times[kept[0]]
            np.savetxt(condition_root / "kept_frames.txt", kept, fmt="%d")
            np.savetxt(
                condition_root / "timestamps_ns.txt",
                np.rint(timestamps_s * 1e9).astype(np.int64),
                fmt="%d",
            )
            (condition_root / "condition.json").write_text(json.dumps({
                "condition": condition,
                "seed": seed,
                "removed_frames": removed.tolist(),
            }, indent=2))

            edges_dir = condition_root / "edges"
            edge_file = edges_dir / f"{sequence}_cycle_edges.npz"
            trajectory_file = edges_dir / f"{sequence}_adjacent_trajectory.txt"
            if not edge_file.is_file() or not trajectory_file.is_file():
                run_logged([
                    sys.executable,
                    str(args.repo / "runs/gap_pose_graph/run_cycle_probe.py"),
                    "--repo", str(args.repo),
                    "--helpers", str(args.helpers),
                    "--mask-root", str(condition_root),
                    "--seq", sequence,
                    "--truth", str(
                        args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
                    ),
                    "--intrinsics", str(args.intrinsics),
                    "--output", str(edges_dir),
                    "--max-stride", "2",
                    "--batch-size", "16",
                    "--decoder-protocol", "published",
                ], edges_dir / "run.log")

            cache = np.load(edge_file)
            pair_indices = cache["pair_indices"]
            predictions = cache["predicted_edges"]
            skip_edges = np.asarray([
                transform
                for (_, _, stride, _), transform in zip(pair_indices, predictions)
                if int(stride) == 2
            ])
            baseline = load_poses(trajectory_file)
            truth = truth_all[kept]
            gated_graph, graph_diagnostics = refine_cycle_graph(
                baseline, skip_edges, timestamps_s, 0.1
            )
            ungated_graph, _ = refine_cycle_graph(
                baseline,
                skip_edges,
                timestamps_s,
                0.1,
                coherence_threshold=1e-12,
            )
            local_variants, local_diagnostics = refine_gaps(
                baseline, timestamps_s, nominal_period=0.1, recovery_s=0.5
            )
            combined_variants, combined_diagnostics = refine_gaps(
                gated_graph, timestamps_s, nominal_period=0.1, recovery_s=0.5
            )
            motion_aware, motion_diagnostics = refine_motion_aware_graph(
                baseline,
                skip_edges,
                timestamps_s,
                nominal_period=0.1,
                gap_kwargs={"recovery_s": 0.5},
            )
            directional_graph, _ = refine_cycle_graph(
                baseline,
                skip_edges,
                timestamps_s,
                0.1,
                normal_gain=0.0,
            )
            directional_variants, _ = refine_gaps(
                directional_graph,
                timestamps_s,
                nominal_period=0.1,
                recovery_s=0.5,
            )
            variants = {
                "baseline": baseline,
                "local": local_variants["gap_guard_reanchored"],
                "ungated_graph": ungated_graph,
                "gated_graph": gated_graph,
                "combined": combined_variants["gap_guard_reanchored"],
                "motion_aware": motion_aware,
                "directional_graph": directional_graph,
                "directional_combined": directional_variants[
                    "gap_guard_reanchored"
                ],
            }
            if args.trajectory_root is not None:
                if not clean or motion != "full":
                    raise ValueError(
                        "--trajectory-root requires clean complete-sequence selections"
                    )
                for method, poses in variants.items():
                    method_root = args.trajectory_root / method
                    method_root.mkdir(parents=True, exist_ok=True)
                    np.savetxt(
                        method_root / f"{sequence}.txt",
                        poses[:, :3].reshape(-1, 12),
                    )
            eligible = np.diff(kept) > 2
            row = {
                "sequence": sequence,
                "motion": motion,
                "start": start,
                "condition": condition,
                "seed": seed,
                "frames": int(len(kept)),
                "eligible_gap_count": int(eligible.sum()),
                "graph_accepted": graph_diagnostics["accepted"],
                "graph_coherence": graph_diagnostics["coherence"],
                "local_bridge_count": int(sum(item[-1] for item in local_diagnostics)),
                "combined_bridge_count": int(sum(
                    item[-1] for item in combined_diagnostics
                )),
                "motion_selected_mode": motion_diagnostics["selected_mode"],
                "motion_risk_fallback": motion_diagnostics["risk_fallback"],
                "turning_p90_deg_s": motion_diagnostics["turning_p90_deg_s"],
                "relative_gap_disagreement_mean": motion_diagnostics[
                    "relative_gap_disagreement_mean"
                ],
                "truth_path_m": path_length(truth),
            }
            for method, poses in variants.items():
                row[f"ATE_{method}_m"] = ate(poses, truth)
                row[f"path_{method}_m"] = path_length(poses)
                translation, rotation = step_errors(poses, truth)
                row[f"eligible_{method}_translation_m_sum"] = float(
                    translation[eligible].sum()
                )
                row[f"eligible_{method}_rotation_deg_sum"] = float(
                    rotation[eligible].sum()
                )
            rows.append(row)
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "partial_report.json").write_text(json.dumps({
                "completed": len(rows), "rows": rows
            }, indent=2))
            print(json.dumps({
                "completed": len(rows),
                "sequence": sequence,
                "motion": motion,
                "condition": condition,
                "ATE_baseline_m": row["ATE_baseline_m"],
                "ATE_gated_graph_m": row["ATE_gated_graph_m"],
                "graph_accepted": row["graph_accepted"],
            }), flush=True)
            if args.max_samples is not None and len(rows) >= args.max_samples:
                print(
                    f"Smoke-test limit reached after {len(rows)} condition(s).",
                    flush=True,
                )
                raise SystemExit(0)

dropout_rows = [row for row in rows if row["condition"] != "clean"]
window_count = sum(
    len(values["selected"]) for values in selection["sequences"].values()
)
report = {
    "protocol": {
        "windows": window_count,
        "clean_conditions": window_count,
        "dropout_masks_per_window": args.masks,
        "parameters_frozen": True,
        "mask_seed_range": (
            [args.seed_start, args.seed_start + args.masks - 1]
            if args.masks
            else None
        ),
        "motion_aware_gate": {
            "logic": "turning_risk AND relative_gap_disagreement_risk",
            "turning_p90_threshold_deg_s": (
                DEFAULT_TURNING_P90_THRESHOLD_DEG_S
            ),
            "relative_gap_disagreement_threshold": (
                DEFAULT_RELATIVE_GAP_DISAGREEMENT_THRESHOLD
            ),
            "fallback": "local_gap_reanchor",
        },
        "directional_graph": {
            "normal_gain": 0.0,
            "tangent": "baseline two-frame chord in the source camera frame",
            "gate": "original cycle-coherence gate",
            "fallback": "local_gap_reanchor",
        },
    },
    "overall": aggregate(rows),
    "clean": aggregate([row for row in rows if row["condition"] == "clean"]),
    "dropout": aggregate(dropout_rows),
    "straight": aggregate([row for row in rows if row["motion"] == "straight"]),
    "turning": aggregate([row for row in rows if row["motion"] == "turning"]),
    "by_sequence": {
        sequence: aggregate([row for row in rows if row["sequence"] == sequence])
        for sequence in sorted(selection["sequences"])
    },
    "rows": rows,
}
(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps({
    key: report[key]
    for key in ("overall", "clean", "dropout", "straight", "turning", "by_sequence")
}, indent=2), flush=True)
