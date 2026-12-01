"""Diagnose V1 gap-bridge corrections before designing the frozen V2 rule."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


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


def recovery_anchor(
    gap_index: int,
    eligible_indices: list[int],
    position: int,
    time_s: np.ndarray,
    recovery_s: float,
) -> tuple[int, int]:
    """Reproduce the V1 nominal and eligible-gap-clipped recovery endpoints."""
    gap_end = gap_index + 1
    nominal = min(
        int(np.searchsorted(time_s, time_s[gap_end] + recovery_s)),
        len(time_s) - 1,
    )
    anchor = nominal
    if position + 1 < len(eligible_indices):
        anchor = min(anchor, eligible_indices[position + 1])
    anchor = max(anchor, gap_end + 1)
    return nominal, anchor


def _mean(values) -> float | None:
    values = np.asarray(list(values), dtype=float)
    return float(values.mean()) if len(values) else None


def _format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("No eligible bridges were diagnosed")

    def metric_summary(selected: list[dict]) -> dict:
        baseline_gap_t = _mean(row["gap_baseline_translation_m"] for row in selected)
        local_gap_t = _mean(row["gap_local_translation_m"] for row in selected)
        baseline_gap_r = _mean(row["gap_baseline_rotation_deg"] for row in selected)
        local_gap_r = _mean(row["gap_local_rotation_deg"] for row in selected)
        recovery_rows = [row for row in selected if row["recovery_step_count"]]
        baseline_recovery_t = _mean(
            row["recovery_baseline_translation_m"] for row in recovery_rows
        )
        local_recovery_t = _mean(
            row["recovery_local_translation_m"] for row in recovery_rows
        )
        baseline_recovery_r = _mean(
            row["recovery_baseline_rotation_deg"] for row in recovery_rows
        )
        local_recovery_r = _mean(
            row["recovery_local_rotation_deg"] for row in recovery_rows
        )

        def reduction(baseline, value):
            return (
                float((baseline - value) / baseline)
                if baseline not in (None, 0.0) and value is not None else None
            )

        return {
            "bridge_count": len(selected),
            "recovery_record_count": len(recovery_rows),
            "gap_translation_baseline_m": baseline_gap_t,
            "gap_translation_local_m": local_gap_t,
            "gap_translation_relative_reduction": reduction(
                baseline_gap_t, local_gap_t
            ),
            "gap_rotation_baseline_deg": baseline_gap_r,
            "gap_rotation_local_deg": local_gap_r,
            "gap_rotation_relative_reduction": reduction(
                baseline_gap_r, local_gap_r
            ),
            "recovery_translation_baseline_m": baseline_recovery_t,
            "recovery_translation_local_m": local_recovery_t,
            "recovery_translation_relative_reduction": reduction(
                baseline_recovery_t, local_recovery_t
            ),
            "recovery_rotation_baseline_deg": baseline_recovery_r,
            "recovery_rotation_local_deg": local_recovery_r,
            "recovery_rotation_relative_reduction": reduction(
                baseline_recovery_r, local_recovery_r
            ),
        }

    summary = {
        "overall": metric_summary(records),
        "crosses_ineligible_gap": metric_summary([
            row for row in records if row["crossed_ineligible_gap_count"] > 0
        ]),
        "does_not_cross_ineligible_gap": metric_summary([
            row for row in records if row["crossed_ineligible_gap_count"] == 0
        ]),
        "by_missing_frames": {},
    }
    for length in sorted({row["missing_frames"] for row in records}):
        summary["by_missing_frames"][str(length)] = metric_summary([
            row for row in records if row["missing_frames"] == length
        ])

    for field in (
        "velocity_agreement_weight",
        "relative_velocity_disagreement",
        "forecast_to_direct_distance_ratio",
        "normalized_gap_risk",
    ):
        values = np.asarray([row[field] for row in records], dtype=float)
        summary[f"{field}_quantiles"] = {
            str(quantile): float(np.quantile(values, quantile))
            for quantile in (0.0, 0.25, 0.5, 0.75, 1.0)
        }

    recovery_penalty = np.asarray([
        row["recovery_local_translation_m"]
        - row["recovery_baseline_translation_m"]
        for row in records if row["recovery_step_count"]
    ])
    correction = np.asarray([
        row["translation_correction_m"]
        for row in records if row["recovery_step_count"]
    ])
    if len(recovery_penalty) > 1 and np.std(recovery_penalty) and np.std(correction):
        summary["correction_recovery_penalty_pearson"] = float(
            np.corrcoef(correction, recovery_penalty)[0, 1]
        )
    else:
        summary["correction_recovery_penalty_pearson"] = None
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nominal-hz", type=float, default=10.0)
    parser.add_argument("--gap-factor", type=float, default=2.5)
    parser.add_argument("--rotation-bridge-min-deg", type=float, default=8.0)
    parser.add_argument("--recovery-s", type=float, default=0.5)
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo))
    from src.refine_gap_translation import refine_gaps

    if args.nominal_hz <= 0 or args.recovery_s <= 0:
        parser.error("nominal-hz and recovery-s must be positive")

    records = []
    verification_errors = []
    all_gap_count = 0
    ineligible_gap_count = 0
    condition_count = 0
    condition_roots = sorted(
        path for path in args.trajectory_root.iterdir()
        if path.is_dir() and path.name.startswith("mask_")
    )
    for condition_root in condition_roots:
        for truth_path in sorted((condition_root / "ground_truth").glob("*.txt")):
            condition_count += 1
            sequence = truth_path.stem
            kept = np.loadtxt(
                condition_root / "kept_frames" / f"{sequence}.txt",
                dtype=int,
                ndmin=1,
            )
            baseline = load_poses(
                condition_root / "baseline" / f"{sequence}.txt"
            )
            archived_local = load_poses(
                condition_root / "local" / f"{sequence}.txt"
            )
            truth = load_poses(truth_path)
            validation = (
                args.validation_root
                / f"KITTI_{sequence}_full_0"
                / condition_root.name
            )
            timestamps_ns = np.loadtxt(
                validation / "timestamps_ns.txt", dtype=np.int64, ndmin=1
            )
            if not (
                len(kept) == len(baseline) == len(archived_local)
                == len(truth) == len(timestamps_ns)
            ):
                raise ValueError(
                    f"Length mismatch for {condition_root.name}/{sequence}"
                )
            time_s = (timestamps_ns - timestamps_ns[0]) * 1e-9
            variants, diagnostics = refine_gaps(
                baseline,
                time_s,
                1.0 / args.nominal_hz,
                gap_factor=args.gap_factor,
                rotation_bridge_min_deg=args.rotation_bridge_min_deg,
                recovery_s=args.recovery_s,
            )
            recomputed_local = variants["gap_guard_reanchored"]
            verification_errors.append(float(np.max(
                np.abs(recomputed_local - archived_local)
            )))
            baseline_t, baseline_r = step_errors(baseline, truth)
            local_t, local_r = step_errors(recomputed_local, truth)
            frame_steps = np.diff(kept)
            all_gap_indices = np.flatnonzero(frame_steps > 1).astype(int)
            eligible_indices = [int(item[0]) for item in diagnostics]
            all_gap_count += len(all_gap_indices)
            ineligible_gap_count += len(all_gap_indices) - len(eligible_indices)

            for position, item in enumerate(diagnostics):
                (
                    gap_index,
                    _,
                    duration,
                    disagreement,
                    weight,
                    direct_distance,
                    forecast_distance,
                    gap_risk,
                    normalized_gap_risk,
                    lookahead_s,
                    rotation_forecast_deg,
                    rotation_disagreement_deg,
                    rotation_bridge_applied,
                ) = item
                gap_index = int(gap_index)
                nominal_anchor, actual_anchor = recovery_anchor(
                    gap_index,
                    eligible_indices,
                    position,
                    time_s,
                    args.recovery_s,
                )
                gap_end = gap_index + 1
                crossed = [
                    int(index) for index in all_gap_indices
                    if gap_end <= index < actual_anchor
                    and int(index) not in eligible_indices
                ]
                destination_frame = int(kept[gap_end])
                recovery_indices = np.asarray([
                    index
                    for index in range(gap_end, len(frame_steps))
                    if kept[index] < destination_frame + 5
                    and frame_steps[index] == 1
                ], dtype=int)

                def recovery_mean(values):
                    return (
                        float(values[recovery_indices].mean())
                        if len(recovery_indices) else None
                    )

                records.append({
                    "condition": condition_root.name,
                    "sequence": sequence,
                    "gap_index": gap_index,
                    "source_frame": int(kept[gap_index]),
                    "destination_frame": destination_frame,
                    "missing_frames": int(frame_steps[gap_index] - 1),
                    "gap_duration_s": float(duration),
                    "relative_velocity_disagreement": float(disagreement),
                    "velocity_agreement_weight": float(weight),
                    "direct_distance_m": float(direct_distance),
                    "forecast_distance_m": float(forecast_distance),
                    "forecast_to_direct_distance_ratio": float(
                        forecast_distance / max(direct_distance, 1e-12)
                    ),
                    "translation_correction_m": float(gap_risk),
                    "normalized_gap_risk": float(normalized_gap_risk),
                    "lookahead_s": float(lookahead_s),
                    "rotation_forecast_deg": float(rotation_forecast_deg),
                    "rotation_disagreement_deg": float(rotation_disagreement_deg),
                    "rotation_bridge_applied": int(rotation_bridge_applied),
                    "nominal_recovery_anchor": nominal_anchor,
                    "actual_recovery_anchor": actual_anchor,
                    "crossed_ineligible_gap_count": len(crossed),
                    "crossed_ineligible_gap_indices": ";".join(map(str, crossed)),
                    "recovery_step_count": int(len(recovery_indices)),
                    "gap_baseline_translation_m": float(baseline_t[gap_index]),
                    "gap_local_translation_m": float(local_t[gap_index]),
                    "gap_baseline_rotation_deg": float(baseline_r[gap_index]),
                    "gap_local_rotation_deg": float(local_r[gap_index]),
                    "recovery_baseline_translation_m": recovery_mean(baseline_t),
                    "recovery_local_translation_m": recovery_mean(local_t),
                    "recovery_baseline_rotation_deg": recovery_mean(baseline_r),
                    "recovery_local_rotation_deg": recovery_mean(local_r),
                })

    summary = summarize(records)
    summary["protocol"] = {
        "conditions": condition_count,
        "all_missing_blocks": all_gap_count,
        "eligible_bridges": len(records),
        "ineligible_missing_blocks": ineligible_gap_count,
        "nominal_hz": args.nominal_hz,
        "gap_factor": args.gap_factor,
        "recovery_s": args.recovery_s,
        "truth_use": "offline diagnosis only; never an online selection input",
    }
    summary["verification"] = {
        "condition_count": len(verification_errors),
        "max_archived_local_pose_abs_error": max(verification_errors),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "bridge_records.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))

    overall = summary["overall"]
    crossed = summary["crosses_ineligible_gap"]
    clean = summary["does_not_cross_ineligible_gap"]
    lines = [
        "# Gap bridge V2 diagnostic",
        "",
        "This diagnostic uses ground truth only for offline error attribution.",
        "No proposed online rule may use these errors or labels.",
        "",
        f"- Conditions: {condition_count}",
        f"- Missing blocks: {all_gap_count}",
        f"- V1-eligible bridges: {len(records)}",
        f"- Ineligible blocks: {ineligible_gap_count}",
        f"- Bridges whose reanchor crosses an ineligible gap: "
        f"{crossed['bridge_count']}",
        f"- Archived/recomputed maximum pose difference: "
        f"{summary['verification']['max_archived_local_pose_abs_error']:.3e}",
        "",
        "| Group | bridges | gap t reduction | recovery t reduction | "
        "gap r reduction | recovery r reduction |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, values in (
        ("all", overall),
        ("crosses ineligible gap", crossed),
        ("does not cross", clean),
    ):
        lines.append(
            f"| {label} | {values['bridge_count']} | "
            f"{_format_percent(values['gap_translation_relative_reduction'])} | "
            f"{_format_percent(values['recovery_translation_relative_reduction'])} | "
            f"{_format_percent(values['gap_rotation_relative_reduction'])} | "
            f"{_format_percent(values['recovery_rotation_relative_reduction'])} |"
        )
    lines.extend([
        "",
        f"Correction/recovery-translation-penalty Pearson correlation: "
        f"{summary['correction_recovery_penalty_pearson']}",
        "",
    ])
    (args.output / "report.md").write_text("\n".join(lines))
    print(json.dumps({
        "output": str(args.output),
        "conditions": condition_count,
        "records": len(records),
        "max_verification_error": max(verification_errors),
    }, indent=2))


if __name__ == "__main__":
    main()
