"""Calibrate and cross-validate uncertainty-aware long-gap translation fusion.

The OpenVO weights remain frozen.  For every eligible gap, the two hypotheses
are (1) OpenVO with its time-conditioning input clipped to the largest training
gap and (2) a coordinate-aligned trapezoidal velocity bridge.  Small,
non-negative variance models turn observable consistency signals into a smooth
inverse-variance fusion weight.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def rotation_error_deg(reference, estimate):
    residual = np.linalg.solve(reference[:, :3, :3], estimate[:, :3, :3])
    cosine = np.clip((np.trace(residual, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean_m": float(values.mean()),
        "median_m": float(np.median(values)),
        "p90_m": float(np.quantile(values, 0.9)),
    }


def fit_variance(rows):
    # Squared error is the target because the resulting predictions represent
    # candidate variances.  NNLS keeps every uncertainty contribution physical.
    x_model = np.asarray([row["model_features"] for row in rows])
    x_bridge = np.asarray([row["bridge_features"] for row in rows])
    y_model = np.square([row["clipped_error_m"] for row in rows])
    y_bridge = np.square([row["bridge_error_m"] for row in rows])
    model_coeff = nnls(x_model, y_model)[0]
    bridge_coeff = nnls(x_bridge, y_bridge)[0]
    return model_coeff, bridge_coeff


def predict_weights(rows, model_coeff, bridge_coeff):
    x_model = np.asarray([row["model_features"] for row in rows])
    x_bridge = np.asarray([row["bridge_features"] for row in rows])
    model_variance = np.maximum(x_model @ model_coeff, 1e-6)
    bridge_variance = np.maximum(x_bridge @ bridge_coeff, 1e-6)
    # The inverse-variance weight on the model candidate simplifies to the
    # opposite candidate's variance divided by the total variance.
    return bridge_variance / (model_variance + bridge_variance)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from refine_gap_translation import refine_gaps  # noqa: E402

settings = {
    "04": {
        "start": 0,
        "observed": args.work / "gap_length_sweep/results_corrected",
        "observed_name": "KITTI_04_missing_{missing}",
    },
    "05": {
        "start": 600,
        "observed": args.work / "gap_length_sweep/results_validation/05",
        "observed_name": "KITTI_05_600_missing_{missing}",
    },
    "07": {
        "start": 0,
        "observed": args.work / "gap_length_sweep/results_validation/07",
        "observed_name": "KITTI_07_0_missing_{missing}",
    },
}

rows = []
for sequence, setting in settings.items():
    truth_all = load_poses(args.repo / f"odom-eval/dataset/kitti/gt_poses/{sequence}.txt")
    for missing in range(1, 6):
        observed_root = setting["observed"] / setting["observed_name"].format(missing=missing)
        clipped_root = (
            args.work / f"gap_reliability_dev/clipped/{sequence}/"
            f"KITTI_{sequence}_{setting['start']}_missing_{missing}"
        )
        frames = np.loadtxt(observed_root / "kept_frames.txt", dtype=int, ndmin=1)
        timestamps = np.loadtxt(observed_root / "timestamps_ns.txt", dtype=np.int64, ndmin=1)
        time_s = (timestamps - timestamps[0]) * 1e-9
        observed = load_poses(
            observed_root / f"published/KITTI_X/OpenVO/model_ep-022/{sequence}.txt"
        )
        clipped = load_poses(
            clipped_root / f"published/KITTI_X/OpenVO/model_ep-022/{sequence}.txt"
        )
        bridge_outputs, diagnostics = refine_gaps(observed, time_s, 0.1)
        bridge = bridge_outputs["gap_guard"]
        diagnostic_by_step = {int(item[0]): item for item in diagnostics}

        observed_steps = np.linalg.solve(observed[:-1], observed[1:])
        clipped_steps = np.linalg.solve(clipped[:-1], clipped[1:])
        bridge_steps = np.linalg.solve(bridge[:-1], bridge[1:])
        truth = truth_all[frames]
        truth_steps = np.linalg.solve(truth[:-1], truth[1:])
        dropped = np.flatnonzero(np.diff(frames) > 1)
        for step_index in dropped:
            duration = time_s[step_index + 1] - time_s[step_index]
            diagnostic = diagnostic_by_step.get(int(step_index))
            if diagnostic is None:
                # One missing frame (~0.2 s) deliberately remains below the
                # 2.5-period activation threshold and is not a fusion sample.
                continue
            model_translation = clipped_steps[step_index, :3, 3]
            bridge_translation = bridge_steps[step_index, :3, 3]
            observed_translation = observed_steps[step_index, :3, 3]
            truth_translation = truth_steps[step_index, :3, 3]
            distance_scale = max(1.0, np.linalg.norm(bridge_translation))
            time_excess = max(0.0, duration - 0.25)
            time_sensitivity = (
                np.linalg.norm(observed_translation - model_translation) / distance_scale
            )
            velocity_disagreement = float(diagnostic[3])
            candidate_disagreement = (
                np.linalg.norm(model_translation - bridge_translation) / distance_scale
            )
            model_error = np.linalg.norm(model_translation - truth_translation)
            bridge_error = np.linalg.norm(bridge_translation - truth_translation)
            observed_error = np.linalg.norm(observed_translation - truth_translation)
            row = {
                "sequence": sequence,
                "missing": missing,
                "step_index": int(step_index),
                "start_frame": int(frames[step_index]),
                "end_frame": int(frames[step_index + 1]),
                "duration_s": float(duration),
                "time_excess_s": float(time_excess),
                "time_sensitivity": float(time_sensitivity),
                "velocity_disagreement": velocity_disagreement,
                "candidate_disagreement": float(candidate_disagreement),
                "observed_error_m": float(observed_error),
                "clipped_error_m": float(model_error),
                "bridge_error_m": float(bridge_error),
                # Normalized observable features keep calibration transferable
                # across vehicle speeds.  Interactions allow uncertainty to grow
                # with both extrapolation length and an unstable local signal.
                "model_features": [
                    1.0,
                    time_excess ** 2,
                    time_sensitivity ** 2,
                    candidate_disagreement ** 2,
                    (time_excess * candidate_disagreement) ** 2,
                ],
                "bridge_features": [
                    1.0,
                    (duration * velocity_disagreement) ** 2,
                    velocity_disagreement ** 2,
                ],
                "model_translation": model_translation.tolist(),
                "bridge_translation": bridge_translation.tolist(),
                "truth_translation": truth_translation.tolist(),
                "observed_rotation_error_deg": float(
                    rotation_error_deg(
                        truth_steps[step_index:step_index + 1],
                        observed_steps[step_index:step_index + 1],
                    )[0]
                ),
                "clipped_rotation_error_deg": float(
                    rotation_error_deg(
                        truth_steps[step_index:step_index + 1],
                        clipped_steps[step_index:step_index + 1],
                    )[0]
                ),
            }
            rows.append(row)

if not rows:
    raise RuntimeError("No eligible gaps found")

args.output_dir.mkdir(parents=True, exist_ok=True)
csv_fields = [
    key for key in rows[0]
    if key not in {"model_features", "bridge_features", "model_translation",
                   "bridge_translation", "truth_translation"}
]
with (args.output_dir / "gaps.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=csv_fields)
    writer.writeheader()
    writer.writerows({key: row[key] for key in csv_fields} for row in rows)


def evaluate(subset, model_coeff, bridge_coeff):
    weights = predict_weights(subset, model_coeff, bridge_coeff)
    model = np.asarray([row["model_translation"] for row in subset])
    bridge = np.asarray([row["bridge_translation"] for row in subset])
    truth = np.asarray([row["truth_translation"] for row in subset])
    fused = weights[:, None] * model + (1.0 - weights[:, None]) * bridge
    return {
        "count": len(subset),
        "observed": summarize([row["observed_error_m"] for row in subset]),
        "clipped": summarize([row["clipped_error_m"] for row in subset]),
        "bridge": summarize([row["bridge_error_m"] for row in subset]),
        "fused": summarize(np.linalg.norm(fused - truth, axis=1)),
        "model_weight": {
            "mean": float(weights.mean()),
            "min": float(weights.min()),
            "max": float(weights.max()),
        },
        "rotation_deg": {
            "observed_mean": float(np.mean([
                row["observed_rotation_error_deg"] for row in subset
            ])),
            "clipped_mean": float(np.mean([
                row["clipped_rotation_error_deg"] for row in subset
            ])),
        },
    }


model_coeff, bridge_coeff = fit_variance(rows)
report = {
    "method": "inverse-variance fusion of clipped-time OpenVO and kinematic bridge",
    "activation": "gap duration >= 2.5 nominal periods; one short step on each side",
    "training_time_support_s": 0.25,
    "samples": len(rows),
    "feature_names": {
        "model": ["bias", "time_excess^2", "time_sensitivity^2",
                  "candidate_disagreement^2",
                  "(time_excess*candidate_disagreement)^2"],
        "bridge": ["bias", "(duration*velocity_disagreement)^2",
                   "velocity_disagreement^2"],
    },
    "fit_all": {
        "model_coefficients": model_coeff.tolist(),
        "bridge_coefficients": bridge_coeff.tolist(),
        "metrics": evaluate(rows, model_coeff, bridge_coeff),
    },
    "leave_one_sequence_out": {},
    "by_gap_length": {},
}

for held_out in settings:
    train = [row for row in rows if row["sequence"] != held_out]
    test = [row for row in rows if row["sequence"] == held_out]
    fold_model, fold_bridge = fit_variance(train)
    report["leave_one_sequence_out"][held_out] = {
        "model_coefficients": fold_model.tolist(),
        "bridge_coefficients": fold_bridge.tolist(),
        "metrics": evaluate(test, fold_model, fold_bridge),
    }

for missing in range(2, 6):
    subset = [row for row in rows if row["missing"] == missing]
    report["by_gap_length"][str(missing)] = evaluate(
        subset, model_coeff, bridge_coeff
    )

(args.output_dir / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
