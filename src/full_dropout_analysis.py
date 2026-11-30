"""Statistical helpers for paired full-sequence dropout experiments."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


METRICS = (
    "translation_percent",
    "rotation_deg_per_100m",
    "ATE_m",
    "scale_error",
)

PRIMARY_METHODS = (
    "baseline",
    "local",
    "gated_graph",
    "combined",
    "scale_consistent",
    "directional_graph",
    "directional_combined",
)


def load_poses(path: Path) -> np.ndarray:
    values = np.loadtxt(path, ndmin=2)
    if values.ndim != 2 or values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def step_errors(poses: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if poses.shape != truth.shape or poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("Estimate and truth must have matching [N,4,4] shapes")
    estimate_steps = np.linalg.solve(poses[:-1], poses[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)
    trace = np.trace(residual[:, :3, :3], axis1=1, axis2=2)
    rotation = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    return translation, rotation


def extract_metric_cubes(
    report: dict, methods: Iterable[str] = PRIMARY_METHODS
) -> tuple[list[str], list[str], dict[str, dict[str, np.ndarray]]]:
    """Return METHOD/METRIC arrays indexed by [sequence, dropout condition]."""
    methods = tuple(methods)
    conditions = sorted(report.get("conditions", {}))
    if not conditions:
        raise ValueError("Dropout metric report has no conditions")
    first = report["conditions"][conditions[0]].get("methods", {})
    if "baseline" not in first:
        raise ValueError("Dropout metric report has no baseline")
    sequences = sorted(first["baseline"].get("sequences", {}))
    if not sequences:
        raise ValueError("Dropout metric report has no sequences")

    cubes: dict[str, dict[str, np.ndarray]] = {}
    for method in methods:
        cubes[method] = {
            metric: np.empty((len(sequences), len(conditions)), dtype=float)
            for metric in METRICS
        }
    for condition_index, condition in enumerate(conditions):
        condition_methods = report["conditions"][condition].get("methods", {})
        for method in methods:
            if method not in condition_methods:
                raise ValueError(f"Missing {method} in condition {condition}")
            sequence_values = condition_methods[method].get("sequences", {})
            if sorted(sequence_values) != sequences:
                raise ValueError(f"Sequence mismatch for {condition}/{method}")
            for sequence_index, sequence in enumerate(sequences):
                for metric in METRICS:
                    cubes[method][metric][sequence_index, condition_index] = float(
                        sequence_values[sequence][metric]
                    )
    if any(not np.isfinite(values).all()
           for method in cubes.values() for values in method.values()):
        raise ValueError("Dropout metrics must all be finite")
    return sequences, conditions, cubes


def extract_clean_arrays(
    report: dict, sequences: list[str], methods: Iterable[str] = PRIMARY_METHODS
) -> dict[str, dict[str, np.ndarray]]:
    result: dict[str, dict[str, np.ndarray]] = {}
    for method in methods:
        if method not in report:
            raise ValueError(f"Clean metric report is missing {method}")
        values = report[method].get("sequences", {})
        if sorted(values) != sequences:
            raise ValueError(f"Clean sequence mismatch for {method}")
        result[method] = {
            metric: np.asarray([values[sequence][metric] for sequence in sequences], dtype=float)
            for metric in METRICS
        }
    return result


def _interval(values: np.ndarray) -> list[float]:
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def hierarchical_paired_summary(
    baseline: np.ndarray,
    refined: np.ndarray,
    rng: np.random.Generator,
    repetitions: int,
) -> dict:
    """Paired sequence-then-mask bootstrap; positive differences are improvements."""
    baseline = np.asarray(baseline, dtype=float)
    refined = np.asarray(refined, dtype=float)
    if baseline.shape != refined.shape or baseline.ndim != 2:
        raise ValueError("Expected matched [sequence, mask] arrays")
    if repetitions < 100:
        raise ValueError("At least 100 bootstrap repetitions are required")
    sequence_count, mask_count = baseline.shape
    delta = baseline - refined
    sampled_sequences = rng.integers(
        0, sequence_count, size=(repetitions, sequence_count)
    )
    sampled_masks = rng.integers(
        0, mask_count, size=(repetitions, sequence_count, mask_count)
    )
    sampled_baseline = baseline[sampled_sequences[:, :, None], sampled_masks]
    sampled_delta = delta[sampled_sequences[:, :, None], sampled_masks]
    boot_delta = sampled_delta.mean(axis=(1, 2))
    bootstrap_denominator = sampled_baseline.mean(axis=(1, 2))
    valid_relative = np.abs(bootstrap_denominator) > np.finfo(float).eps
    boot_relative = boot_delta[valid_relative] / bootstrap_denominator[valid_relative]

    tolerance = 1e-12
    sequence_delta = delta.mean(axis=1)
    return {
        "sequence_count": int(sequence_count),
        "mask_count": int(mask_count),
        "condition_sequence_count": int(delta.size),
        "baseline_mean": float(baseline.mean()),
        "method_mean": float(refined.mean()),
        "mean_improvement": float(delta.mean()),
        "relative_reduction_of_mean": (
            float(delta.mean() / baseline.mean())
            if abs(baseline.mean()) > np.finfo(float).eps else None
        ),
        "mean_improvement_95ci": _interval(boot_delta),
        "relative_reduction_95ci": (
            _interval(boot_relative) if len(boot_relative) else [None, None]
        ),
        "condition_win_tie_loss": [
            int(np.sum(delta > tolerance)),
            int(np.sum(np.abs(delta) <= tolerance)),
            int(np.sum(delta < -tolerance)),
        ],
        "sequence_win_tie_loss": [
            int(np.sum(sequence_delta > tolerance)),
            int(np.sum(np.abs(sequence_delta) <= tolerance)),
            int(np.sum(sequence_delta < -tolerance)),
        ],
        "per_sequence_improvement": sequence_delta.tolist(),
    }


def degradation_comparison(
    clean_baseline: np.ndarray,
    dropout_baseline: np.ndarray,
    clean_method: np.ndarray,
    dropout_method: np.ndarray,
    rng: np.random.Generator,
    repetitions: int,
) -> dict:
    """Compare clean-to-dropout relative degradation with paired resampling."""
    clean_baseline = np.asarray(clean_baseline, dtype=float)
    clean_method = np.asarray(clean_method, dtype=float)
    dropout_baseline = np.asarray(dropout_baseline, dtype=float)
    dropout_method = np.asarray(dropout_method, dtype=float)
    if (
        dropout_baseline.shape != dropout_method.shape
        or dropout_baseline.ndim != 2
        or clean_baseline.shape != clean_method.shape
        or clean_baseline.shape != (dropout_baseline.shape[0],)
    ):
        raise ValueError("Clean and dropout arrays do not align")

    def degradation(clean: np.ndarray, dropout: np.ndarray) -> float:
        return float((dropout.mean() - clean.mean()) / clean.mean())

    baseline_value = degradation(clean_baseline, dropout_baseline)
    method_value = degradation(clean_method, dropout_method)
    sequence_count, mask_count = dropout_baseline.shape
    sampled_sequences = rng.integers(
        0, sequence_count, size=(repetitions, sequence_count)
    )
    sampled_masks = rng.integers(
        0, mask_count, size=(repetitions, sequence_count, mask_count)
    )
    base_clean = clean_baseline[sampled_sequences].mean(axis=1)
    method_clean = clean_method[sampled_sequences].mean(axis=1)
    base_dropout = dropout_baseline[
        sampled_sequences[:, :, None], sampled_masks
    ].mean(axis=(1, 2))
    method_dropout = dropout_method[
        sampled_sequences[:, :, None], sampled_masks
    ].mean(axis=(1, 2))
    base_values = (base_dropout - base_clean) / base_clean
    refined_values = (method_dropout - method_clean) / method_clean
    bootstrap_advantage = base_values - refined_values
    return {
        "baseline_relative_degradation": baseline_value,
        "method_relative_degradation": method_value,
        "degradation_advantage": baseline_value - method_value,
        "degradation_advantage_95ci": _interval(bootstrap_advantage),
    }


def collect_gap_records(
    trajectory_root: Path,
    methods: Iterable[str] = PRIMARY_METHODS,
    recovery_frames: int = 5,
) -> list[dict]:
    """Measure individual gap transitions and regular steps in their recovery horizon."""
    methods = tuple(methods)
    records = []
    condition_roots = sorted(path for path in trajectory_root.iterdir() if path.is_dir())
    for condition_root in condition_roots:
        truth_root = condition_root / "ground_truth"
        frame_root = condition_root / "kept_frames"
        sequences = sorted(path.stem for path in truth_root.glob("*.txt"))
        for sequence in sequences:
            kept = np.loadtxt(frame_root / f"{sequence}.txt", dtype=int, ndmin=1)
            truth = load_poses(truth_root / f"{sequence}.txt")
            if len(kept) != len(truth) or np.any(np.diff(kept) <= 0):
                raise ValueError(f"Invalid retained frames for {condition_root.name}/{sequence}")
            frame_steps = np.diff(kept)
            gap_indices = np.flatnonzero(frame_steps > 1)
            method_errors = {}
            for method in methods:
                poses = load_poses(condition_root / method / f"{sequence}.txt")
                method_errors[method] = step_errors(poses, truth)
            for gap_index in gap_indices:
                missing_frames = int(frame_steps[gap_index] - 1)
                destination_frame = int(kept[gap_index + 1])
                recovery_indices = np.asarray([
                    index
                    for index in range(gap_index + 1, len(frame_steps))
                    if kept[index] < destination_frame + recovery_frames
                    and frame_steps[index] == 1
                ], dtype=int)
                record = {
                    "condition": condition_root.name,
                    "sequence": sequence,
                    "missing_frames": missing_frames,
                    "source_frame": int(kept[gap_index]),
                    "destination_frame": destination_frame,
                    "recovery_regular_step_count": int(len(recovery_indices)),
                }
                for method in methods:
                    translation, rotation = method_errors[method]
                    record[f"gap_{method}_translation_m"] = float(translation[gap_index])
                    record[f"gap_{method}_rotation_deg"] = float(rotation[gap_index])
                    record[f"recovery_{method}_translation_m"] = (
                        float(translation[recovery_indices].mean())
                        if len(recovery_indices) else None
                    )
                    record[f"recovery_{method}_rotation_deg"] = (
                        float(rotation[recovery_indices].mean())
                        if len(recovery_indices) else None
                    )
                records.append(record)
    if not records:
        raise ValueError("No missing-frame gaps were found")
    return records


def gap_length_summary(records: list[dict], methods: Iterable[str]) -> list[dict]:
    """Aggregate gap-local errors by exact number of consecutively missing frames."""
    methods = tuple(methods)
    rows = []
    lengths = sorted({record["missing_frames"] for record in records})
    for missing_frames in [None, *lengths]:
        selected = [
            record for record in records
            if missing_frames is None or record["missing_frames"] == missing_frames
        ]
        for method in methods:
            row = {
                "missing_frames": "all" if missing_frames is None else missing_frames,
                "method": method,
                "gap_count": len(selected),
            }
            for error in ("translation_m", "rotation_deg"):
                values = np.asarray([
                    record[f"gap_{method}_{error}"] for record in selected
                ], dtype=float)
                baseline = np.asarray([
                    record[f"gap_baseline_{error}"] for record in selected
                ], dtype=float)
                row[f"gap_{error}_mean"] = float(values.mean())
                row[f"gap_{error}_median"] = float(np.median(values))
                row[f"gap_{error}_relative_reduction"] = float(
                    (baseline.mean() - values.mean()) / baseline.mean()
                ) if baseline.mean() else None
                recovery = [
                    record[f"recovery_{method}_{error}"] for record in selected
                    if record[f"recovery_{method}_{error}"] is not None
                ]
                row[f"recovery_{error}_mean"] = (
                    float(np.mean(recovery)) if recovery else None
                )
            rows.append(row)
    return rows


def gap_condition_matrices(
    records: list[dict], method: str, error: str
) -> tuple[list[str], list[str], np.ndarray]:
    """Return mean gap error per sequence/mask for hierarchical inference."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in records:
        grouped[(record["sequence"], record["condition"])].append(
            float(record[f"gap_{method}_{error}"])
        )
    sequences = sorted({key[0] for key in grouped})
    conditions = sorted({key[1] for key in grouped})
    matrix = np.empty((len(sequences), len(conditions)), dtype=float)
    for sequence_index, sequence in enumerate(sequences):
        for condition_index, condition in enumerate(conditions):
            values = grouped.get((sequence, condition))
            if not values:
                raise ValueError(f"No gaps for {sequence}/{condition}")
            matrix[sequence_index, condition_index] = np.mean(values)
    return sequences, conditions, matrix
