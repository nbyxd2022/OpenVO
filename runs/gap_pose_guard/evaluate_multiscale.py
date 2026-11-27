"""Evaluate GapGuard relative pose error over several elapsed-time horizons."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def bootstrap_ci(values, rng, repetitions=20000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, (repetitions, len(values)), replace=True)
    means = samples.mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--times", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--horizons", type=float, nargs="+", default=(0.5, 1.0, 2.0, 5.0, 10.0)
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    from refine_gap_translation import _rotation_vector, refine_gaps

    all_times = np.loadtxt(args.times, ndmin=1)
    all_truth = load_poses(args.truth)
    per_mask = []
    for mask_root in sorted(args.experiment_root.glob("mask_*_seed_*")):
        kept = np.loadtxt(mask_root / "kept_frames.txt", dtype=int, ndmin=1)
        observed = load_poses(
            mask_root / "published" / "KITTI_X" / "OpenVO"
            / "model_ep-022" / f"{args.seq}.txt"
        )
        time_s = all_times[kept] - all_times[kept[0]]
        truth = all_truth[kept]
        corrected, diagnostics = refine_gaps(observed, time_s, 0.1)
        guarded = corrected["gap_guard_6dof"]
        corrected_indices = {int(item[0]) for item in diagnostics}
        mask_result = {
            "mask_id": int(mask_root.name.split("_")[1]),
            "seed": int(mask_root.name.rsplit("_", 1)[-1]),
            "horizons": {},
        }
        for horizon in args.horizons:
            direct_translation = []
            guarded_translation = []
            direct_rotation = []
            guarded_rotation = []
            for start in range(len(time_s) - 1):
                end = int(np.searchsorted(time_s, time_s[start] + horizon))
                if end >= len(time_s):
                    continue
                if time_s[end] - time_s[start] > horizon + 0.15:
                    continue
                if not any(start <= index < end for index in corrected_indices):
                    continue
                truth_relative = np.linalg.solve(truth[start], truth[end])
                for trajectory, translation_errors, rotation_errors in (
                    (observed, direct_translation, direct_rotation),
                    (guarded, guarded_translation, guarded_rotation),
                ):
                    estimate_relative = np.linalg.solve(
                        trajectory[start], trajectory[end]
                    )
                    residual = np.linalg.solve(truth_relative, estimate_relative)
                    translation_errors.append(float(np.linalg.norm(residual[:3, 3])))
                    rotation_errors.append(float(np.degrees(
                        np.linalg.norm(_rotation_vector(residual[:3, :3]))
                    )))
            if direct_translation:
                mask_result["horizons"][str(horizon)] = {
                    "pair_count": len(direct_translation),
                    "direct_translation_m": float(np.mean(direct_translation)),
                    "guarded_translation_m": float(np.mean(guarded_translation)),
                    "direct_rotation_deg": float(np.mean(direct_rotation)),
                    "guarded_rotation_deg": float(np.mean(guarded_rotation)),
                }
        per_mask.append(mask_result)

    rng = np.random.default_rng(910473)
    report = {
        "sequence": args.seq,
        "mask_count": len(per_mask),
        "pair_selection": "elapsed-time windows containing at least one eligible gap",
        "horizons": {},
        "masks": per_mask,
    }
    for horizon in args.horizons:
        key = str(horizon)
        values = [mask["horizons"][key] for mask in per_mask if key in mask["horizons"]]
        result = {"mask_count": len(values), "pair_count": sum(v["pair_count"] for v in values)}
        for error_name, unit in (("translation", "m"), ("rotation", "deg")):
            direct = np.asarray([v[f"direct_{error_name}_{unit}"] for v in values])
            guarded = np.asarray([v[f"guarded_{error_name}_{unit}"] for v in values])
            improvement = direct - guarded
            result[error_name] = {
                f"direct_mean_{unit}": float(direct.mean()),
                f"guarded_mean_{unit}": float(guarded.mean()),
                f"mean_improvement_{unit}": float(improvement.mean()),
                "relative_mean_improvement": float(improvement.mean() / direct.mean()),
                f"mean_improvement_95ci_{unit}": bootstrap_ci(improvement, rng),
                "improved_masks": int(np.sum(improvement > 0)),
                "worsened_masks": int(np.sum(improvement < 0)),
            }
        report["horizons"][key] = result

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
