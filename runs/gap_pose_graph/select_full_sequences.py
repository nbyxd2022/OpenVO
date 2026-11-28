"""Create a frozen selection file for complete KITTI odometry sequences."""

import argparse
import json
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--kitti", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--sequences",
    nargs="+",
    default=[f"{index:02d}" for index in range(11)],
)
args = parser.parse_args()

report = {
    "selection_protocol": {
        "selection": "complete sequence",
        "model_outputs_used": False,
        "ground_truth_used_for_selection": False,
    },
    "sequences": {},
}
for sequence in args.sequences:
    image_root = args.kitti / f"sequences/{sequence}/image_0"
    frames = sorted(image_root.glob("*.png"))
    if not frames:
        raise FileNotFoundError(image_root)
    expected = [f"{index:06d}.png" for index in range(len(frames))]
    if [path.name for path in frames] != expected:
        raise ValueError(f"KITTI {sequence} frames are not contiguous from zero")
    truth = np.loadtxt(
        args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt",
        ndmin=2,
    )
    times = np.loadtxt(
        args.kitti / f"sequences/{sequence}/times.txt",
        ndmin=1,
    )
    if len(truth) != len(frames) or len(times) != len(frames):
        raise ValueError(
            f"KITTI {sequence} count mismatch: "
            f"images={len(frames)}, poses={len(truth)}, times={len(times)}"
        )
    report["sequences"][sequence] = {
        "existing_windows": [],
        "selected": {
            "full": {
                "start": 0,
                "stop": len(frames) - 1,
                "frames": len(frames),
                "eligible": True,
            }
        },
    }

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps({
    sequence: values["selected"]["full"]["frames"]
    for sequence, values in report["sequences"].items()
}, indent=2))

