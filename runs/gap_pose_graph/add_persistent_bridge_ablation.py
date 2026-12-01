"""Add gap coverage and rotation-gate ablations to a cached recovery sweep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_poses(path: Path) -> np.ndarray:
    values = np.loadtxt(path, ndmin=2)
    if values.ndim != 2 or values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--validation-root", type=Path, required=True)
parser.add_argument("--validation-report", type=Path, required=True)
parser.add_argument("--sweep-root", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import refine_gaps  # noqa: E402

report = json.loads(args.validation_report.read_text())
selection = {
    (row["condition"], row["sequence"]): row["scale_selected_mode"]
    for row in report["rows"]
}
settings = {
    "all_gaps": {"gap_factor": 1.5, "rotation_bridge_min_deg": 8.0},
    "all_rotation": {"gap_factor": 2.5, "rotation_bridge_min_deg": 0.0},
    "all_gaps_all_rotation": {
        "gap_factor": 1.5,
        "rotation_bridge_min_deg": 0.0,
    },
}

counts = {}
for condition in sorted(args.source.glob("mask_*")):
    for baseline_path in sorted((condition / "baseline").glob("*.txt")):
        sequence = baseline_path.stem
        baseline = load_poses(baseline_path)
        use_graph = selection[(condition.name, sequence)] == (
            "scale_consistent_graph_plus_gap_reanchor"
        )
        selected = load_poses(
            condition / ("gated_graph" if use_graph else "baseline")
            / f"{sequence}.txt"
        )
        timestamps_ns = np.loadtxt(
            args.validation_root
            / f"KITTI_{sequence}_full_0"
            / condition.name
            / "timestamps_ns.txt",
            dtype=np.int64,
            ndmin=1,
        )
        time_s = (timestamps_ns - timestamps_ns[0]) * 1e-9
        for label, kwargs in settings.items():
            for prefix, source in (("baseline", baseline), ("selected", selected)):
                variants, diagnostics = refine_gaps(
                    source,
                    time_s,
                    nominal_period=0.1,
                    recovery_s=0.5,
                    **kwargs,
                )
                method = f"{prefix}_{label}"
                path = args.sweep_root / condition.name / method / f"{sequence}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(
                    path,
                    variants["gap_guard_6dof"][:, :3].reshape(-1, 12),
                )
                entry = counts.setdefault(method, {"bridges": 0, "rotation_bridges": 0})
                entry["bridges"] += len(diagnostics)
                entry["rotation_bridges"] += sum(int(row[-1]) for row in diagnostics)

metadata = {
    "purpose": "development ablation for gap coverage and rotation gating",
    "settings": settings,
    "counts": counts,
    "ground_truth_role": "evaluation only",
}
(args.sweep_root / "persistent_bridge_ablation.json").write_text(
    json.dumps(metadata, indent=2)
)
print(json.dumps(metadata, indent=2))
