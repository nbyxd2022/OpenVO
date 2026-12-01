"""Add persistent gap-bridge ablations directly on baseline OpenVO trajectories."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--sweep-root", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    from refine_gap_translation import refine_gaps

    outputs = {
        "baseline_full_carry": "gap_guard_6dof",
        "baseline_translation_carry": "gap_guard",
        "baseline_weighted_carry": "agreement_weighted",
    }
    for condition in sorted(args.source.glob("mask_*")):
        for baseline_path in sorted((condition / "baseline").glob("*.txt")):
            sequence = baseline_path.stem
            baseline = load_poses(baseline_path)
            timestamps_ns = np.loadtxt(
                args.validation_root
                / f"KITTI_{sequence}_full_0"
                / condition.name
                / "timestamps_ns.txt",
                dtype=np.int64,
                ndmin=1,
            )
            time_s = (timestamps_ns - timestamps_ns[0]) * 1e-9
            variants, _ = refine_gaps(
                baseline,
                time_s,
                nominal_period=0.1,
                recovery_s=0.5,
            )
            for method, variant in outputs.items():
                path = args.sweep_root / condition.name / method / f"{sequence}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(path, variants[variant][:, :3].reshape(-1, 12))

    metadata = {
        "purpose": "isolate persistent gap bridging directly on baseline OpenVO",
        "methods": outputs,
        "ground_truth_role": "evaluation only",
    }
    (args.sweep_root / "baseline_carry_ablation.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
