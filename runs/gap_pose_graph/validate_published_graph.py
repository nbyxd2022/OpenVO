"""Run the fixed published-protocol graph method on held-out random masks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def cycle_coherence(edge_file):
    cache = np.load(edge_file)
    pairs = cache["pair_indices"]
    transforms = cache["predicted_edges"]
    kept = cache["kept_frames"].astype(int)
    lookup = {
        (int(source), int(destination)): transform
        for (source, destination, _, _), transform in zip(pairs, transforms)
    }
    residuals = []
    for source in range(len(kept) - 2):
        if kept[source + 2] - kept[source] != 2:
            continue
        direct = lookup[(source, source + 2)]
        chain = lookup[(source, source + 1)] @ lookup[(source + 1, source + 2)]
        residuals.append(direct[:3, 3] - chain[:3, 3])
    residuals = np.asarray(residuals)
    return float(
        np.linalg.norm(residuals.mean(axis=0))
        / np.linalg.norm(residuals, axis=1).mean()
    )


def run_logged(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--masks", type=int, nargs="+", required=True)
parser.add_argument("--coherence-threshold", type=float, default=0.65)
parser.add_argument("--seed-start", type=int, default=20261127)
args = parser.parse_args()

intrinsics = args.helpers / "openvo_repro/priors/kitti_est_intrs.json"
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
        official = (
            mask_root
            / f"published/KITTI_X/OpenVO/model_ep-022/{sequence}.txt"
        )
        truth = args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
        result_root = args.output / f"mask_{mask_id:02d}" / sequence
        edges_dir = result_root / "edges"
        graph_dir = result_root / "graph"
        edge_file = edges_dir / f"{sequence}_cycle_edges.npz"
        graph_file = graph_dir / f"{sequence}_translation_graph.json"

        if not edge_file.is_file():
            run_logged(
                [
                    sys.executable,
                    str(args.repo / "runs/gap_pose_graph/run_cycle_probe.py"),
                    "--repo", str(args.repo),
                    "--helpers", str(args.helpers),
                    "--mask-root", str(mask_root),
                    "--seq", sequence,
                    "--truth", str(truth),
                    "--intrinsics", str(intrinsics),
                    "--output", str(edges_dir),
                    "--official-trajectory", str(official),
                    "--max-stride", "2",
                    "--batch-size", "16",
                    "--decoder-protocol", "published",
                ],
                edges_dir / "run.log",
            )
        if not graph_file.is_file():
            run_logged(
                [
                    sys.executable,
                    str(
                        args.repo
                        / "runs/gap_pose_graph/optimize_translation_graph.py"
                    ),
                    "--edges", str(edge_file),
                    "--truth", str(truth),
                    "--initial-trajectory", str(official),
                    "--output", str(graph_dir),
                    "--skip-strides", "2",
                    "--weights", "3",
                    "--robust-scales", "0.05",
                    "--calibrations", "none",
                ],
                graph_dir / "run.log",
            )

        coherence = cycle_coherence(edge_file)
        graph_report = json.loads(graph_file.read_text())
        baseline = graph_report["initial"]["ATE_m"]
        fixed = next(
            entry
            for entry in graph_report["sweep"]
            if entry["calibration"] == "none"
            and entry["skip_weight"] == 3.0
            and entry["robust_scale_m"] == 0.05
        )["ATE_m"]
        accepted = coherence >= args.coherence_threshold
        gated = fixed if accepted else baseline
        row = {
            "mask_id": mask_id,
            "seed": seed,
            "sequence": sequence,
            "coherence": coherence,
            "accepted": accepted,
            "ATE_baseline_m": baseline,
            "ATE_graph_m": fixed,
            "ATE_gated_m": gated,
            "graph_improvement_percent": 100.0 * (baseline - fixed) / baseline,
            "gated_improvement_percent": 100.0 * (baseline - gated) / baseline,
        }
        rows.append(row)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "partial_report.json").write_text(
            json.dumps({"rows": rows}, indent=2)
        )
        print(json.dumps(row), flush=True)

baseline = np.asarray([row["ATE_baseline_m"] for row in rows])
graph = np.asarray([row["ATE_graph_m"] for row in rows])
gated = np.asarray([row["ATE_gated_m"] for row in rows])
report = {
    "method": {
        "decoder_protocol": "published batch-coupled",
        "skip_stride": 2,
        "skip_weight": 3.0,
        "robust_scale_m": 0.05,
        "coherence_threshold": args.coherence_threshold,
    },
    "count": len(rows),
    "accepted": int(sum(row["accepted"] for row in rows)),
    "baseline_ATE_mean_m": float(baseline.mean()),
    "graph_ATE_mean_m": float(graph.mean()),
    "gated_ATE_mean_m": float(gated.mean()),
    "graph_improved": int(np.sum(graph < baseline)),
    "gated_improved": int(np.sum(gated < baseline)),
    "gated_worsened": int(np.sum(gated > baseline + 1e-12)),
    "relative_gated_mean_improvement": float(
        (baseline.mean() - gated.mean()) / baseline.mean()
    ),
    "rows": rows,
}
(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
