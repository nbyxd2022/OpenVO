"""Pre-register non-overlapping KITTI windows using ground-truth motion only."""

import argparse
import json
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def rotation_angle_deg(matrix):
    cosine = np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--count", type=int, default=151)
parser.add_argument("--minimum-path-m", type=float, default=50.0)
parser.add_argument(
    "--sequences",
    nargs="+",
    default=["05", "07", "09", "10"],
    help="KITTI sequences to include in this selection round.",
)
parser.add_argument(
    "--exclude-selection",
    type=Path,
    action="append",
    default=[],
    help="Previous selection JSON whose existing and selected windows are excluded.",
)
args = parser.parse_args()

existing = {
    "05": [(405, 555), (600, 750)],
    "07": [(0, 150), (700, 850)],
    "09": [(600, 750)],
    "10": [(400, 550)],
}
for selection_path in args.exclude_selection:
    previous = json.loads(selection_path.read_text())
    for sequence, values in previous["sequences"].items():
        occupied = existing.setdefault(sequence, [])
        for window in values.get("existing_windows", []):
            candidate = tuple(window)
            if candidate not in occupied:
                occupied.append(candidate)
        for window in values.get("selected", {}).values():
            candidate = (int(window["start"]), int(window["stop"]))
            if candidate not in occupied:
                occupied.append(candidate)

for occupied in existing.values():
    occupied.sort()

unknown_sequences = sorted(set(args.sequences) - set(existing))
if unknown_sequences:
    raise ValueError(f"Unknown KITTI sequences: {unknown_sequences}")
existing = {sequence: existing[sequence] for sequence in args.sequences}

report = {
    "selection_protocol": {
        "candidate_stride_frames": args.count,
        "window_frames": args.count,
        "minimum_path_m": args.minimum_path_m,
        "overlap_exclusion": "exclude candidates intersecting any historical window",
        "exclude_selection_files": [str(path) for path in args.exclude_selection],
        "selection": "minimum and maximum cumulative rotation among eligible candidates",
        "model_outputs_used": False,
    },
    "sequences": {},
}

for sequence, occupied_windows in existing.items():
    poses = load_poses(
        args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt"
    )
    candidates = []
    for start in range(0, len(poses) - args.count + 1, args.count):
        stop = start + args.count - 1
        if any(
            not (stop < occupied[0] or start > occupied[1])
            for occupied in occupied_windows
        ):
            continue
        window = poses[start:stop + 1]
        path_m = float(
            np.linalg.norm(np.diff(window[:, :3, 3], axis=0), axis=1).sum()
        )
        relative = np.linalg.solve(window[:-1], window[1:])
        rotation_deg = float(sum(
            rotation_angle_deg(transform[:3, :3]) for transform in relative
        ))
        candidates.append({
            "start": start,
            "stop": stop,
            "path_m": path_m,
            "cumulative_rotation_deg": rotation_deg,
            "rotation_deg_per_100m": 100.0 * rotation_deg / path_m,
            "eligible": path_m >= args.minimum_path_m,
        })
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if len(eligible) < 2:
        raise ValueError(f"Too few eligible windows for KITTI {sequence}")
    straight = min(eligible, key=lambda item: item["cumulative_rotation_deg"])
    turning = max(eligible, key=lambda item: item["cumulative_rotation_deg"])
    if straight["start"] == turning["start"]:
        raise AssertionError("Straight and turning windows must differ")
    report["sequences"][sequence] = {
        "existing_windows": [list(window) for window in occupied_windows],
        "selected": {"straight": straight, "turning": turning},
        "candidates": candidates,
    }

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps({
    sequence: values["selected"]
    for sequence, values in report["sequences"].items()
}, indent=2))
