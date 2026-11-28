"""Run resumable full-KITTI dropout inference, evaluation, and reporting."""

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
parser.add_argument("--clean-metrics", type=Path, required=True)
parser.add_argument("--workdir", type=Path, required=True)
parser.add_argument("--masks", type=int, default=5)
parser.add_argument("--removed-fraction", type=float, default=0.2)
parser.add_argument("--base-seed", type=int, default=20270201)
args = parser.parse_args()

args.workdir.mkdir(parents=True, exist_ok=True)
manifest = args.workdir / "dropout_manifest.json"
if manifest.is_file():
    protocol = json.loads(manifest.read_text())["protocol"]
    expected = {
        "masks_per_sequence": args.masks,
        "removed_fraction": args.removed_fraction,
        "base_seed": args.base_seed,
    }
    if any(protocol[key] != value for key, value in expected.items()):
        raise ValueError(
            f"Existing frozen manifest does not match requested protocol: {protocol}"
        )
else:
    run([
        sys.executable,
        args.repo / "runs/gap_pose_graph/generate_full_dropout_protocol.py",
        "--repo", args.repo,
        "--selection", args.selection,
        "--output", manifest,
        "--masks", args.masks,
        "--removed-fraction", args.removed_fraction,
        "--base-seed", args.base_seed,
    ])

validation = args.workdir / "validation"
condition_trajectories = args.workdir / "condition_trajectories"
run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/validate_nonoverlap_windows.py",
    "--repo", args.repo,
    "--helpers", args.helpers,
    "--kitti", args.kitti,
    "--selection", args.selection,
    "--prepared", args.prepared,
    "--intrinsics", args.intrinsics,
    "--output", validation,
    "--dropout-manifest", manifest,
    "--condition-trajectory-root", condition_trajectories,
    "--skip-clean",
    "--masks", "0",
])

dropout_metrics = args.workdir / "dropout_kitti_metrics.json"
run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/evaluate_condition_kitti.py",
    "--repo", args.repo,
    "--condition-trajectories", condition_trajectories,
    "--output", dropout_metrics,
])
run([
    sys.executable,
    args.repo / "runs/gap_pose_graph/render_kitti_report.py",
    "--clean", args.clean_metrics,
    "--dropout", dropout_metrics,
    "--output", args.workdir / "full_kitti_report.md",
])
print(json.dumps({
    "manifest": str(manifest),
    "validation": str(validation / "report.json"),
    "dropout_metrics": str(dropout_metrics),
    "report": str(args.workdir / "full_kitti_report.md"),
}, indent=2), flush=True)
