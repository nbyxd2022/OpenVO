"""Generate cached-trajectory candidates for redesigning the V1 gap recovery."""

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


def duration_label(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def save_poses(path: Path, poses: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, poses[:, :3].reshape(-1, 12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--condition-trajectories", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recovery-durations",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 5.0],
    )
    parser.add_argument("--nominal-hz", type=float, default=10.0)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be absent or empty")
    durations = sorted(set(args.recovery_durations))
    if not durations or any(not np.isfinite(value) or value <= 0 for value in durations):
        parser.error("recovery durations must be finite and positive")
    if not np.isfinite(args.nominal_hz) or args.nominal_hz <= 0:
        parser.error("--nominal-hz must be finite and positive")

    sys.path.insert(0, str(args.repo / "src"))
    from refine_gap_translation import _reanchor_guard, refine_gaps

    report = json.loads(args.validation_report.read_text())
    selection = {
        (row["condition"], row["sequence"]): row["scale_selected_mode"]
        for row in report["rows"]
    }
    expected = sum(
        len(list((condition / "ground_truth").glob("*.txt")))
        for condition in args.condition_trajectories.glob("mask_*")
    )
    if len(selection) != expected:
        raise ValueError(
            f"Validation report has {len(selection)} selections for {expected} conditions"
        )

    methods = ["baseline", "selected_input", "v1_reanchor_0p5"]
    methods += [f"full_reanchor_{duration_label(value)}" for value in durations]
    methods += [f"translation_reanchor_{duration_label(value)}" for value in durations]
    methods += [f"weighted_reanchor_{duration_label(value)}" for value in durations]
    methods += ["full_carry", "translation_carry", "weighted_carry"]
    methods = list(dict.fromkeys(methods))

    verification_errors = []
    selected_graph_count = 0
    bridge_count = 0
    condition_count = 0
    for condition in sorted(args.condition_trajectories.glob("mask_*")):
        output_condition = args.output / condition.name
        for truth_path in sorted((condition / "ground_truth").glob("*.txt")):
            sequence = truth_path.stem
            condition_count += 1
            baseline = load_poses(condition / "baseline" / f"{sequence}.txt")
            mode = selection[(condition.name, sequence)]
            use_graph = mode == "scale_consistent_graph_plus_gap_reanchor"
            selected = load_poses(
                condition / ("gated_graph" if use_graph else "baseline")
                / f"{sequence}.txt"
            )
            selected_graph_count += int(use_graph)
            archived = load_poses(
                condition / "scale_consistent" / f"{sequence}.txt"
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
            if not (len(baseline) == len(selected) == len(archived) == len(time_s)):
                raise ValueError(f"Length mismatch for {condition.name}/{sequence}")

            variants, diagnostics = refine_gaps(
                selected,
                time_s,
                nominal_period=1.0 / args.nominal_hz,
                recovery_s=0.5,
            )
            bridge_count += len(diagnostics)
            v1 = variants["gap_guard_reanchored"]
            verification_errors.append(float(np.max(np.abs(v1 - archived))))

            candidates = {
                "baseline": baseline,
                "selected_input": selected,
                "v1_reanchor_0p5": v1,
                "full_carry": variants["gap_guard_6dof"],
                "translation_carry": variants["gap_guard"],
                "weighted_carry": variants["agreement_weighted"],
            }
            for duration in durations:
                label = duration_label(duration)
                candidates[f"full_reanchor_{label}"] = _reanchor_guard(
                    selected,
                    variants["gap_guard_6dof"],
                    diagnostics,
                    time_s,
                    duration,
                )
                candidates[f"translation_reanchor_{label}"] = _reanchor_guard(
                    selected,
                    variants["gap_guard"],
                    diagnostics,
                    time_s,
                    duration,
                )
                candidates[f"weighted_reanchor_{label}"] = _reanchor_guard(
                    selected,
                    variants["agreement_weighted"],
                    diagnostics,
                    time_s,
                    duration,
                )
            for method, poses in candidates.items():
                save_poses(output_condition / method / f"{sequence}.txt", poses)

            save_poses(
                output_condition / "ground_truth" / f"{sequence}.txt",
                load_poses(truth_path),
            )
            kept = np.loadtxt(
                condition / "kept_frames" / f"{sequence}.txt",
                dtype=int,
                ndmin=1,
            )
            kept_path = output_condition / "kept_frames" / f"{sequence}.txt"
            kept_path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(kept_path, kept, fmt="%d")

    metadata = {
        "protocol": {
            "purpose": "V2 recovery-mechanism development sweep on cached V1 outputs",
            "ground_truth_role": "candidate evaluation only",
            "selection_input": (
                "gated_graph only when the frozen scale-consistency rule accepted it; "
                "otherwise baseline OpenVO"
            ),
            "recovery_durations_s": durations,
            "nominal_hz": args.nominal_hz,
            "methods": methods,
        },
        "conditions": condition_count,
        "selected_graph_conditions": selected_graph_count,
        "eligible_bridges": bridge_count,
        "verification": {
            "max_archived_v1_pose_abs_error": max(verification_errors),
        },
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
