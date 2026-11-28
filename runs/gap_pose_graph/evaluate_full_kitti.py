"""Run the repository's KITTI segment metrics on exported full trajectories."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--ground-truth", type=Path, required=True)
parser.add_argument("--trajectories", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "odom-eval"))
from kitti_odometry import KittiEvalOdom  # noqa: E402

results = {}
for method_root in sorted(path for path in args.trajectories.iterdir() if path.is_dir()):
    sequence_results = KittiEvalOdom().eval(
        str(args.ground_truth),
        str(method_root),
        alignment=None,
        seqs=None,
    )
    if not sequence_results:
        continue
    values = np.asarray(list(sequence_results.values()), dtype=float)
    results[method_root.name] = {
        "sequences": {
            sequence: {
                "translation_percent": metrics[0],
                "rotation_deg_per_100m": metrics[1],
                "ATE_m": metrics[2],
                "scale_error": metrics[3],
            }
            for sequence, metrics in sequence_results.items()
        },
        "mean_over_sequences": {
            "translation_percent": float(values[:, 0].mean()),
            "rotation_deg_per_100m": float(values[:, 1].mean()),
            "ATE_m": float(values[:, 2].mean()),
            "scale_error": float(values[:, 3].mean()),
        },
    }

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(results, indent=2))
print(json.dumps({
    method: values["mean_over_sequences"]
    for method, values in results.items()
}, indent=2))

