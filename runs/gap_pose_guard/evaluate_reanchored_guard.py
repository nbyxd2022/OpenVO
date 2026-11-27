"""Evaluate drift-neutral GapGuard trajectories with smooth SE(3) re-anchoring."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from evaluate_coupled_bridge import (
    ate,
    load_poses,
    se3_exp,
    se3_log,
)


def reanchored_trajectory(
    direct,
    guarded,
    diagnostics,
    time_s,
    recovery_s,
    rotation_vector,
    rotation_matrix,
    skew,
):
    """Apply each guarded step, then decay its world-frame offset to zero."""
    direct_steps = np.linalg.solve(direct[:-1], direct[1:])
    guarded_steps = np.linalg.solve(guarded[:-1], guarded[1:])
    gap_indices = sorted(int(item[0]) for item in diagnostics)
    output = direct.copy()
    for position, gap_index in enumerate(gap_indices):
        # The preceding correction has rejoined the direct trajectory before
        # this gap, so the guarded gap step can be applied from the direct pose.
        gap_end = gap_index + 1
        output[gap_end] = output[gap_index] @ guarded_steps[gap_index]
        desired_time = time_s[gap_end] + recovery_s
        anchor = int(np.searchsorted(time_s, desired_time))
        anchor = min(anchor, len(direct) - 1)
        if position + 1 < len(gap_indices):
            anchor = min(anchor, gap_indices[position + 1])
        anchor = max(anchor, gap_end + 1)

        world_offset = output[gap_end] @ np.linalg.inv(direct[gap_end])
        offset_vector = se3_log(world_offset, rotation_vector, skew)
        duration = time_s[anchor] - time_s[gap_end]
        for index in range(gap_end, anchor + 1):
            fraction = (time_s[index] - time_s[gap_end]) / duration
            decayed = se3_exp(
                (1.0 - fraction) * offset_vector,
                rotation_matrix,
                skew,
            )
            output[index] = decayed @ direct[index]
    return output


def relative_errors(trajectory, truth, starts, ends, rotation_vector):
    translation = []
    rotation = []
    for start, end in zip(starts, ends):
        truth_relative = np.linalg.solve(truth[start], truth[end])
        estimate_relative = np.linalg.solve(trajectory[start], trajectory[end])
        residual = np.linalg.solve(truth_relative, estimate_relative)
        translation.append(np.linalg.norm(residual[:3, 3]))
        rotation.append(np.degrees(np.linalg.norm(rotation_vector(residual[:3, :3]))))
    return float(np.mean(translation)), float(np.mean(rotation))


def bootstrap_ci(values, rng, repetitions=20000):
    values = np.asarray(values)
    means = rng.choice(values, (repetitions, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--times", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recoveries", type=float, nargs="+", default=(0.5, 1.0, 2.0))
    parser.add_argument("--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 5.0, 10.0))
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    from refine_gap_translation import (
        _rotation_matrix,
        _rotation_vector,
        _skew,
        refine_gaps,
    )

    all_times = np.loadtxt(args.times, ndmin=1)
    all_truth = load_poses(args.truth)
    mask_results = []
    for mask_root in sorted(args.experiment_root.glob("mask_*_seed_*")):
        kept = np.loadtxt(mask_root / "kept_frames.txt", dtype=int, ndmin=1)
        direct = load_poses(
            mask_root / "published" / "KITTI_X" / "OpenVO"
            / "model_ep-022" / f"{args.seq}.txt"
        )
        time_s = all_times[kept] - all_times[kept[0]]
        truth = all_truth[kept]
        corrected, diagnostics = refine_gaps(direct, time_s, 0.1)
        global_guard = corrected["gap_guard_6dof"]
        gap_indices = {int(item[0]) for item in diagnostics}
        trajectories = {
            "direct": direct,
            "global_guard": global_guard,
        }
        for recovery in args.recoveries:
            trajectories[f"reanchor_{recovery}"] = reanchored_trajectory(
                direct,
                global_guard,
                diagnostics,
                time_s,
                recovery,
                _rotation_vector,
                _rotation_matrix,
                _skew,
            )

        result = {
            "mask_id": int(mask_root.name.split("_")[1]),
            "seed": int(mask_root.name.rsplit("_", 1)[-1]),
            "ATE_m": {name: ate(trajectory, truth) for name, trajectory in trajectories.items()},
            "horizons": {},
        }
        for horizon in args.horizons:
            starts = []
            ends = []
            for start in range(len(time_s) - 1):
                end = int(np.searchsorted(time_s, time_s[start] + horizon))
                if end >= len(time_s) or time_s[end] - time_s[start] > horizon + 0.15:
                    continue
                if any(start <= index < end for index in gap_indices):
                    starts.append(start)
                    ends.append(end)
            result["horizons"][str(horizon)] = {
                name: dict(zip(
                    ("translation_m", "rotation_deg"),
                    relative_errors(
                        trajectory, truth, starts, ends, _rotation_vector
                    ),
                ))
                for name, trajectory in trajectories.items()
            }
        mask_results.append(result)

    names = ["global_guard"] + [f"reanchor_{value}" for value in args.recoveries]
    rng = np.random.default_rng(813577)
    report = {
        "sequence": args.seq,
        "mask_count": len(mask_results),
        "recoveries_s": args.recoveries,
        "ATE": {},
        "horizons": {},
        "masks": mask_results,
    }
    direct_ate = np.asarray([item["ATE_m"]["direct"] for item in mask_results])
    for name in names:
        estimate = np.asarray([item["ATE_m"][name] for item in mask_results])
        improvement = direct_ate - estimate
        report["ATE"][name] = {
            "direct_mean_m": float(direct_ate.mean()),
            "estimate_mean_m": float(estimate.mean()),
            "mean_improvement_m": float(improvement.mean()),
            "mean_improvement_95ci_m": bootstrap_ci(improvement, rng),
            "improved_masks": int(np.sum(improvement > 0)),
            "worsened_masks": int(np.sum(improvement < 0)),
        }
    for horizon in args.horizons:
        key = str(horizon)
        report["horizons"][key] = {}
        for name in names:
            report["horizons"][key][name] = {}
            for error, unit in (("translation", "m"), ("rotation", "deg")):
                direct = np.asarray([
                    item["horizons"][key]["direct"][f"{error}_{unit}"]
                    for item in mask_results
                ])
                estimate = np.asarray([
                    item["horizons"][key][name][f"{error}_{unit}"]
                    for item in mask_results
                ])
                improvement = direct - estimate
                report["horizons"][key][name][error] = {
                    f"direct_mean_{unit}": float(direct.mean()),
                    f"estimate_mean_{unit}": float(estimate.mean()),
                    "relative_mean_improvement": float(improvement.mean() / direct.mean()),
                    f"mean_improvement_95ci_{unit}": bootstrap_ci(improvement, rng),
                    "improved_masks": int(np.sum(improvement > 0)),
                    "worsened_masks": int(np.sum(improvement < 0)),
                }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
