"""Run the complete clean and dropout evaluation on prepared color KITTI data."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], check=True)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--kitti", type=Path, required=True)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--prepared", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--workdir", type=Path, required=True)
parser.add_argument(
    "--base-seed",
    type=int,
    default=20271130,
    help="Pre-registered first seed for the held-out color dropout masks.",
)
args = parser.parse_args()

args.workdir.mkdir(parents=True, exist_ok=True)
clean_validation = args.workdir / "clean_validation"
clean_trajectories = args.workdir / "clean_trajectories"
clean_metrics = args.workdir / "clean_kitti_metrics.json"

run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/validate_nonoverlap_windows.py",
    "--repo", args.repo,
    "--helpers", args.helpers,
    "--kitti", args.kitti,
    "--selection", args.selection,
    "--prepared", args.prepared,
    "--intrinsics", args.intrinsics,
    "--output", clean_validation,
    "--trajectory-root", clean_trajectories,
    "--masks", "0",
])
run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/evaluate_full_kitti.py",
    "--repo", args.repo,
    "--ground-truth", args.repo / "odom-eval/dataset/kitti/gt_poses",
    "--trajectories", clean_trajectories,
    "--output", clean_metrics,
])

dropout = args.workdir / "dropout"
run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/run_full_dropout_pipeline.py",
    "--repo", args.repo,
    "--helpers", args.helpers,
    "--kitti", args.kitti,
    "--selection", args.selection,
    "--prepared", args.prepared,
    "--intrinsics", args.intrinsics,
    "--clean-metrics", clean_metrics,
    "--workdir", dropout,
    "--masks", "5",
    "--removed-fraction", "0.2",
    "--base-seed", str(args.base_seed),
])
run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/analyze_full_dropout.py",
    "--repo", args.repo,
    "--clean-metrics", clean_metrics,
    "--dropout-metrics", dropout / "dropout_kitti_metrics.json",
    "--validation-report", dropout / "validation/report.json",
    "--condition-trajectories", dropout / "condition_trajectories",
    "--output", dropout / "analysis",
])

print(json.dumps({
    "clean_metrics": str(clean_metrics),
    "clean_validation": str(clean_validation / "report.json"),
    "dropout_metrics": str(dropout / "dropout_kitti_metrics.json"),
    "dropout_validation": str(dropout / "validation/report.json"),
    "analysis": str(dropout / "analysis"),
    "dropout_base_seed": args.base_seed,
}, indent=2), flush=True)
