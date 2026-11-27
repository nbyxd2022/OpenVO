"""Evaluate coupled SE(3) gap bridges on cached random-drop trajectories.

This script performs no OpenVO forward passes.  It reuses the trajectories,
kept-frame lists, and timestamps produced by ``run_random_masks.py`` and
compares the frozen GapGuard v1 with two joint pose constructions:

* iterative transport: jointly refine the gap rotation and use that rotation
  when transporting the first post-gap velocity;
* body-twist bridge: average the two neighboring short-step twists in their
  camera/body coordinates and integrate the average once on SE(3).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def trajectory_from_steps(initial_pose, steps):
    trajectory = [initial_pose]
    for step in steps:
        trajectory.append(trajectory[-1] @ step)
    return np.stack(trajectory)


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    error = np.linalg.norm(
        estimate[:, :3, 3] - reference[:, :3, 3], axis=1
    )
    return float(np.sqrt(np.mean(np.square(error))))


def so3_left_jacobian(vector, skew):
    angle = np.linalg.norm(vector)
    matrix = skew(vector)
    if angle < 1e-7:
        return np.eye(3) + 0.5 * matrix + matrix @ matrix / 6.0
    angle_sq = angle * angle
    return (
        np.eye(3)
        + (1.0 - np.cos(angle)) / angle_sq * matrix
        + (angle - np.sin(angle)) / (angle_sq * angle) * matrix @ matrix
    )


def se3_log(transform, rotation_vector, skew):
    phi = rotation_vector(transform[:3, :3])
    rho = np.linalg.solve(so3_left_jacobian(phi, skew), transform[:3, 3])
    return np.concatenate((rho, phi))


def se3_exp(vector, rotation_matrix, skew):
    rho = vector[:3]
    phi = vector[3:]
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix(phi)
    transform[:3, 3] = so3_left_jacobian(phi, skew) @ rho
    return transform


def coupled_variants(
    poses,
    time_s,
    nominal_period,
    rotation_vector,
    rotation_matrix,
    skew,
    gap_factor=2.5,
    rotation_bridge_min_deg=8.0,
    iterations=8,
):
    intervals = np.diff(time_s)
    steps = np.linalg.solve(poses[:-1], poses[1:])
    variants = {
        name: steps.copy()
        for name in (
            "iterative_transport",
            "body_twist_selective",
            "body_twist_full",
        )
    }
    diagnostics = {}
    for index, duration in enumerate(intervals):
        if (
            index == 0
            or index == len(steps) - 1
            or duration < gap_factor * nominal_period
        ):
            continue
        if max(intervals[index - 1], intervals[index + 1]) > 1.5 * nominal_period:
            continue

        before_step = steps[index - 1]
        direct_step = steps[index]
        after_step = steps[index + 1]
        before_dt = intervals[index - 1]
        after_dt = intervals[index + 1]

        before_velocity = (
            before_step[:3, :3].T @ before_step[:3, 3] / before_dt
        )
        after_velocity_local = after_step[:3, 3] / after_dt
        before_omega = rotation_vector(before_step[:3, :3]) / before_dt
        after_omega_local = rotation_vector(after_step[:3, :3]) / after_dt

        rotation = direct_step[:3, :3]
        for _ in range(iterations):
            forecast_vector = duration * 0.5 * (
                before_omega + rotation @ after_omega_local
            )
            updated = rotation_matrix(forecast_vector)
            if np.linalg.norm(rotation_vector(rotation.T @ updated)) < 1e-10:
                rotation = updated
                break
            rotation = updated
        iterative_step = direct_step.copy()
        iterative_step[:3, 3] = duration * 0.5 * (
            before_velocity + rotation @ after_velocity_local
        )
        iterative_angle_deg = np.degrees(
            np.linalg.norm(rotation_vector(rotation))
        )
        if iterative_angle_deg > rotation_bridge_min_deg:
            iterative_step[:3, :3] = rotation
        variants["iterative_transport"][index] = iterative_step

        before_twist = se3_log(before_step, rotation_vector, skew) / before_dt
        after_twist = se3_log(after_step, rotation_vector, skew) / after_dt
        twist_step = se3_exp(
            duration * 0.5 * (before_twist + after_twist),
            rotation_matrix,
            skew,
        )
        selective_step = twist_step.copy()
        twist_angle_deg = np.degrees(
            np.linalg.norm(rotation_vector(twist_step[:3, :3]))
        )
        if twist_angle_deg <= rotation_bridge_min_deg:
            selective_step[:3, :3] = direct_step[:3, :3]
        variants["body_twist_selective"][index] = selective_step
        variants["body_twist_full"][index] = twist_step
        diagnostics[index] = {
            "iterative_rotation_deg": float(iterative_angle_deg),
            "twist_rotation_deg": float(twist_angle_deg),
        }

    trajectories = {
        name: trajectory_from_steps(poses[0], relative)
        for name, relative in variants.items()
    }
    return trajectories, diagnostics


def duration_ramp_trajectory(
    poses,
    target_trajectory,
    time_s,
    nominal_period,
    rotation_vector,
    rotation_matrix,
    skew,
    gap_factor=2.5,
):
    """Interpolate from OpenVO to the frozen bridge by temporal severity.

    The frozen method starts at ``gap_factor`` nominal periods.  The ramp is
    zero there and reaches one after one additional support-width, so for the
    10 Hz experiments 0.3, 0.4, and >=0.5 s gaps receive approximately 20%,
    60%, and 100% of the SE(3) correction, respectively.
    """
    intervals = np.diff(time_s)
    direct_steps = np.linalg.solve(poses[:-1], poses[1:])
    target_steps = np.linalg.solve(target_trajectory[:-1], target_trajectory[1:])
    output_steps = direct_steps.copy()
    support = gap_factor * nominal_period
    for index, duration in enumerate(intervals):
        if (
            index == 0
            or index == len(direct_steps) - 1
            or duration < support
        ):
            continue
        if max(intervals[index - 1], intervals[index + 1]) > 1.5 * nominal_period:
            continue
        alpha = float(np.clip((duration - support) / support, 0.0, 1.0))
        correction = np.linalg.solve(direct_steps[index], target_steps[index])
        output_steps[index] = direct_steps[index] @ se3_exp(
            alpha * se3_log(correction, rotation_vector, skew),
            rotation_matrix,
            skew,
        )
    return trajectory_from_steps(poses[0], output_steps)


def duration_ramp_translation_trajectory(
    poses,
    target_trajectory,
    time_s,
    nominal_period,
    gap_factor=2.5,
):
    """Ramp only translation while retaining the frozen rotation decision."""
    intervals = np.diff(time_s)
    direct_steps = np.linalg.solve(poses[:-1], poses[1:])
    target_steps = np.linalg.solve(target_trajectory[:-1], target_trajectory[1:])
    output_steps = direct_steps.copy()
    support = gap_factor * nominal_period
    for index, duration in enumerate(intervals):
        if (
            index == 0
            or index == len(direct_steps) - 1
            or duration < support
        ):
            continue
        if max(intervals[index - 1], intervals[index + 1]) > 1.5 * nominal_period:
            continue
        alpha = float(np.clip((duration - support) / support, 0.0, 1.0))
        output_steps[index, :3, 3] = (
            direct_steps[index, :3, 3]
            + alpha
            * (target_steps[index, :3, 3] - direct_steps[index, :3, 3])
        )
        output_steps[index, :3, :3] = target_steps[index, :3, :3]
    return trajectory_from_steps(poses[0], output_steps)


def summarize(rows, variant, direct_key, guarded_suffix):
    direct = np.asarray([row[direct_key] for row in rows])
    guarded_key = f"{variant}_{guarded_suffix}"
    guarded = np.asarray([row[guarded_key] for row in rows])
    improvement = direct - guarded
    return {
        "count": len(rows),
        "direct_mean": float(direct.mean()),
        "guarded_mean": float(guarded.mean()),
        "mean_improvement": float(improvement.mean()),
        "relative_mean_improvement": float(improvement.mean() / direct.mean()),
        "improved": int(np.sum(improvement > 1e-12)),
        "worsened": int(np.sum(improvement < -1e-12)),
        "unchanged": int(np.sum(np.abs(improvement) <= 1e-12)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--times", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    from refine_gap_translation import (  # pylint: disable=import-error
        _rotation_matrix,
        _rotation_vector,
        _skew,
        refine_gaps,
    )

    times = np.loadtxt(args.times, ndmin=1)
    truth_all = load_poses(args.truth)
    rows = []
    mask_metrics = []
    mask_roots = sorted(args.experiment_root.glob("mask_*_seed_*"))
    if not mask_roots:
        raise FileNotFoundError(f"No cached masks in {args.experiment_root}")

    variant_names = [
        "gap_guard_6dof",
        "duration_ramp_6dof",
        "duration_ramp_translation",
        "iterative_transport",
        "body_twist_selective",
        "body_twist_full",
    ]
    for mask_root in mask_roots:
        kept = np.loadtxt(mask_root / "kept_frames.txt", dtype=int, ndmin=1)
        observed = load_poses(
            mask_root
            / "published"
            / "KITTI_X"
            / "OpenVO"
            / "model_ep-022"
            / f"{args.seq}.txt"
        )
        timestamps_s = times[kept] - times[kept[0]]
        truth = truth_all[kept]
        frozen, frozen_diagnostics = refine_gaps(observed, timestamps_s, 0.1)
        coupled, coupled_diagnostics = coupled_variants(
            observed,
            timestamps_s,
            0.1,
            _rotation_vector,
            _rotation_matrix,
            _skew,
        )
        trajectories = {
            "direct": observed,
            "gap_guard_6dof": frozen["gap_guard_6dof"],
            **coupled,
        }
        trajectories["duration_ramp_6dof"] = duration_ramp_trajectory(
            observed,
            frozen["gap_guard_6dof"],
            timestamps_s,
            0.1,
            _rotation_vector,
            _rotation_matrix,
            _skew,
        )
        trajectories["duration_ramp_translation"] = (
            duration_ramp_translation_trajectory(
                observed,
                frozen["gap_guard_6dof"],
                timestamps_s,
                0.1,
            )
        )
        truth_steps = np.linalg.solve(truth[:-1], truth[1:])
        errors = {}
        for name, trajectory in trajectories.items():
            steps = np.linalg.solve(trajectory[:-1], trajectory[1:])
            residual = np.linalg.solve(truth_steps, steps)
            errors[name] = {
                "translation_m": np.linalg.norm(residual[:, :3, 3], axis=1),
                "rotation_deg": np.degrees(np.asarray([
                    np.linalg.norm(_rotation_vector(matrix))
                    for matrix in residual[:, :3, :3]
                ])),
            }

        frozen_applied = {int(item[0]): int(item[-1]) for item in frozen_diagnostics}
        mask_id = int(mask_root.name.split("_")[1])
        seed = int(mask_root.name.rsplit("_", 1)[-1])
        gap_indices = np.flatnonzero(np.diff(kept) > 1)
        for gap_index in gap_indices:
            row = {
                "mask_id": mask_id,
                "seed": seed,
                "gap_index": int(gap_index),
                "start_frame": int(kept[gap_index]),
                "end_frame": int(kept[gap_index + 1]),
                "missing_frames": int(kept[gap_index + 1] - kept[gap_index] - 1),
                "duration_s": float(timestamps_s[gap_index + 1] - timestamps_s[gap_index]),
                "rotation_bridge_applied": frozen_applied.get(int(gap_index), 0),
                "direct_translation_m": float(errors["direct"]["translation_m"][gap_index]),
                "direct_rotation_deg": float(errors["direct"]["rotation_deg"][gap_index]),
            }
            for name in variant_names:
                row[f"{name}_translation_m"] = float(
                    errors[name]["translation_m"][gap_index]
                )
                row[f"{name}_rotation_deg"] = float(
                    errors[name]["rotation_deg"][gap_index]
                )
            row.update(coupled_diagnostics.get(int(gap_index), {}))
            rows.append(row)

        metric = {
            "mask_id": mask_id,
            "seed": seed,
            "direct_ATE_m": ate(observed, truth),
        }
        for name in variant_names:
            metric[f"{name}_ATE_m"] = ate(trajectories[name], truth)
        mask_metrics.append(metric)

    eligible = [row for row in rows if row["missing_frames"] >= 2]
    report = {
        "sequence": args.seq,
        "mask_count": len(mask_roots),
        "eligible_gap_count": len(eligible),
        "variants": {},
        "by_missing_frames": {},
        "ATE": {},
    }
    for name in variant_names:
        report["variants"][name] = {
            "translation": summarize(
                eligible, name, "direct_translation_m", "translation_m"
            ),
            "rotation": summarize(
                eligible, name, "direct_rotation_deg", "rotation_deg"
            ),
        }
        direct_ate = np.asarray([item["direct_ATE_m"] for item in mask_metrics])
        guarded_ate = np.asarray([item[f"{name}_ATE_m"] for item in mask_metrics])
        improvement = direct_ate - guarded_ate
        report["ATE"][name] = {
            "direct_mean_m": float(direct_ate.mean()),
            "guarded_mean_m": float(guarded_ate.mean()),
            "mean_improvement_m": float(improvement.mean()),
            "improved_masks": int(np.sum(improvement > 0)),
            "worsened_masks": int(np.sum(improvement < 0)),
        }
    for missing in range(1, 6):
        selected = [row for row in rows if row["missing_frames"] == missing]
        report["by_missing_frames"][str(missing)] = {}
        for name in variant_names:
            report["by_missing_frames"][str(missing)][name] = {
                "translation": summarize(
                    selected, name, "direct_translation_m", "translation_m"
                ),
                "rotation": summarize(
                    selected, name, "direct_rotation_deg", "rotation_deg"
                ),
            }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.seq}_per_gap.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / f"{args.seq}_mask_metrics.json").write_text(
        json.dumps(mask_metrics, indent=2)
    )
    (args.output / f"{args.seq}_report.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
