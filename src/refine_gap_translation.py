"""Correct long-gap OpenVO translations using two neighboring short increments."""

import argparse
import csv
from pathlib import Path

import numpy as np


def _skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _rotation_vector(matrix):
    """SO(3) logarithm for the short rotations used by the gap bridge."""
    cosine = np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cosine)
    vee = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ])
    if angle < 1e-7:
        return 0.5 * vee
    if np.pi - angle < 1e-5:
        # This branch is not expected for adjacent driving frames, but keeps
        # the helper finite for a valid rotation close to 180 degrees.
        symmetric = 0.5 * (matrix + np.eye(3))
        axis = np.sqrt(np.maximum(np.diag(symmetric), 0.0))
        pivot = int(np.argmax(axis))
        if axis[pivot] < 1e-7:
            return np.zeros(3)
        for index in range(3):
            if index != pivot:
                axis[index] = symmetric[pivot, index] / axis[pivot]
        axis /= np.linalg.norm(axis)
        return angle * axis
    return angle * vee / (2.0 * np.sin(angle))


def _rotation_matrix(vector):
    """SO(3) exponential implemented with Rodrigues' formula."""
    angle = np.linalg.norm(vector)
    if angle < 1e-7:
        matrix = _skew(vector)
        return np.eye(3) + matrix + 0.5 * matrix @ matrix
    matrix = _skew(vector / angle)
    return np.eye(3) + np.sin(angle) * matrix + (1.0 - np.cos(angle)) * matrix @ matrix


def _so3_left_jacobian(vector):
    """SO(3) left Jacobian used by the SE(3) recovery interpolation."""
    angle = np.linalg.norm(vector)
    matrix = _skew(vector)
    if angle < 1e-7:
        return np.eye(3) + 0.5 * matrix + matrix @ matrix / 6.0
    angle_sq = angle * angle
    return (
        np.eye(3)
        + (1.0 - np.cos(angle)) / angle_sq * matrix
        + (angle - np.sin(angle)) / (angle_sq * angle) * matrix @ matrix
    )


def _se3_log(transform):
    rotation = _rotation_vector(transform[:3, :3])
    translation = np.linalg.solve(
        _so3_left_jacobian(rotation), transform[:3, 3]
    )
    return np.concatenate((translation, rotation))


def _se3_exp(vector):
    transform = np.eye(4)
    translation = vector[:3]
    rotation = vector[3:]
    transform[:3, :3] = _rotation_matrix(rotation)
    transform[:3, 3] = _so3_left_jacobian(rotation) @ translation
    return transform


def _reanchor_guard(direct, guarded, diagnostics, time_s, recovery_s):
    """Decay each gap correction and rejoin the direct OpenVO trajectory."""
    guarded_steps = np.linalg.solve(guarded[:-1], guarded[1:])
    gap_indices = sorted(int(item[0]) for item in diagnostics)
    output = direct.copy()
    for position, gap_index in enumerate(gap_indices):
        gap_end = gap_index + 1
        output[gap_end] = output[gap_index] @ guarded_steps[gap_index]
        anchor = int(np.searchsorted(time_s, time_s[gap_end] + recovery_s))
        anchor = min(anchor, len(direct) - 1)
        if position + 1 < len(gap_indices):
            anchor = min(anchor, gap_indices[position + 1])
        anchor = max(anchor, gap_end + 1)

        world_offset = output[gap_end] @ np.linalg.inv(direct[gap_end])
        offset_vector = _se3_log(world_offset)
        duration = time_s[anchor] - time_s[gap_end]
        for index in range(gap_end, anchor + 1):
            fraction = (time_s[index] - time_s[gap_end]) / duration
            output[index] = _se3_exp(
                (1.0 - fraction) * offset_vector
            ) @ direct[index]
    return output


def refine_gaps(
    poses,
    time_s,
    nominal_period,
    gap_factor=2.5,
    rotation_bridge_min_deg=8.0,
    recovery_s=0.5,
):
    """Return previous-velocity, two-sided, and agreement-weighted variants.

    Poses map each camera to a common world frame. The comparison uses the
    same eligible gaps for all variants, with a short increment on each side.
    """
    intervals = np.diff(time_s)
    if len(poses) != len(time_s) or np.any(~np.isfinite(intervals)) or np.any(intervals <= 0):
        raise ValueError("Expected one strictly increasing finite timestamp per pose")
    if not np.isfinite(nominal_period) or nominal_period <= 0:
        raise ValueError("The nominal frame period must be finite and positive")
    if not np.isfinite(gap_factor) or gap_factor <= 1:
        raise ValueError("The gap factor must be finite and greater than one")

    steps = np.linalg.solve(poses[:-1], poses[1:])
    if not np.isfinite(rotation_bridge_min_deg) or rotation_bridge_min_deg < 0:
        raise ValueError("The rotation bridge threshold must be finite and non-negative")
    if not np.isfinite(recovery_s) or recovery_s <= 0:
        raise ValueError("The recovery duration must be finite and positive")
    candidates = {
        name: steps.copy() for name in (
            "previous_velocity", "two_sided", "agreement_weighted", "gap_guard",
            "gap_guard_6dof",
        )
    }
    diagnostics = []
    for i in range(len(steps)):
        duration = intervals[i]
        if i == 0 or i == len(steps) - 1 or duration < gap_factor * nominal_period:
            continue
        if max(intervals[i - 1], intervals[i + 1]) > 1.5 * nominal_period:
            continue

        # Express both velocity measurements in the first camera of the gap.
        before = steps[i - 1, :3, :3].T @ steps[i - 1, :3, 3] / intervals[i - 1]
        after = steps[i, :3, :3] @ steps[i + 1, :3, 3] / intervals[i + 1]
        local_scale = max(1.0, 0.5 * (np.linalg.norm(before) + np.linalg.norm(after)))
        disagreement = np.linalg.norm(after - before) / local_scale
        weight = max(0.0, 1.0 - disagreement / 0.30)
        direct = steps[i, :3, 3]
        forecast = duration * 0.5 * (before + after)
        gap_risk = np.linalg.norm(direct - forecast)
        normalized_gap_risk = gap_risk / max(1.0, np.linalg.norm(forecast))
        candidates["previous_velocity"][i, :3, 3] = duration * before
        candidates["two_sided"][i, :3, 3] = forecast
        candidates["agreement_weighted"][i, :3, 3] = direct + weight * (forecast - direct)
        # Final frozen rule: eligible long gaps use the coordinate-aligned
        # bidirectional bridge. Other intervals retain the original OpenVO step.
        candidates["gap_guard"][i, :3, 3] = forecast
        candidates["gap_guard_6dof"][i, :3, 3] = forecast

        # The relative rotation vector of a short step is its average angular
        # velocity expressed in that step's start camera.  Express the first
        # post-gap angular velocity in the gap-start camera before averaging.
        before_omega = (
            _rotation_vector(steps[i - 1, :3, :3])
            / intervals[i - 1]
        )
        after_omega = (
            steps[i, :3, :3]
            @ _rotation_vector(steps[i + 1, :3, :3])
            / intervals[i + 1]
        )
        rotation_forecast_vector = duration * 0.5 * (before_omega + after_omega)
        rotation_forecast_deg = np.degrees(np.linalg.norm(rotation_forecast_vector))
        rotation_forecast = _rotation_matrix(rotation_forecast_vector)
        direct_rotation = steps[i, :3, :3]
        rotation_disagreement_deg = np.degrees(
            np.linalg.norm(_rotation_vector(direct_rotation.T @ rotation_forecast))
        )
        use_rotation_bridge = rotation_forecast_deg > rotation_bridge_min_deg
        if use_rotation_bridge:
            candidates["gap_guard_6dof"][i, :3, :3] = rotation_forecast
        diagnostics.append((i, i + 1, duration, disagreement, weight,
                            np.linalg.norm(direct), np.linalg.norm(forecast),
                            gap_risk, normalized_gap_risk, intervals[i + 1],
                            rotation_forecast_deg, rotation_disagreement_deg,
                            int(use_rotation_bridge)))

    output = {}
    for name, relative in candidates.items():
        trajectory = [poses[0]]
        for step in relative:
            trajectory.append(trajectory[-1] @ step)
        output[name] = np.stack(trajectory)
    output["gap_guard_reanchored"] = _reanchor_guard(
        poses,
        output["gap_guard_6dof"],
        diagnostics,
        time_s,
        recovery_s,
    )
    return output, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--timestamps-ns", type=Path, required=True)
    parser.add_argument("--nominal-hz", type=float, default=10.0)
    parser.add_argument("--gap-factor", type=float, default=2.5)
    parser.add_argument("--rotation-bridge-min-deg", type=float, default=8.0)
    parser.add_argument("--recovery-s", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not np.isfinite(args.nominal_hz) or args.nominal_hz <= 0:
        parser.error("--nominal-hz must be finite and positive")
    data = np.loadtxt(args.poses, ndmin=2)
    if data.shape[1] != 12 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Expected at least two finite KITTI 3x4 poses")
    timestamp = np.loadtxt(args.timestamps_ns, dtype=np.int64, ndmin=1)
    if timestamp.shape != (len(data),):
        raise ValueError("Expected one timestamp per pose")
    poses = np.tile(np.eye(4), (len(data), 1, 1))
    poses[:, :3] = data.reshape(-1, 3, 4)
    time_s = (timestamp - timestamp[0]) * 1e-9
    output, diagnostics = refine_gaps(
        poses,
        time_s,
        1.0 / args.nominal_hz,
        args.gap_factor,
        args.rotation_bridge_min_deg,
        args.recovery_s,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, trajectory in output.items():
        np.savetxt(args.output_dir / f"{label}.txt", trajectory[:, :3].reshape(-1, 12))
    with (args.output_dir / "gap_diagnostics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["start", "end", "gap_s", "relative_velocity_disagreement", "weight",
                         "openvo_distance_m", "two_sided_distance_m",
                         "direct_bridge_disagreement_m", "normalized_gap_risk",
                         "lookahead_s", "rotation_bridge_angle_deg",
                         "rotation_direct_bridge_disagreement_deg",
                         "rotation_bridge_applied"])
        writer.writerows(diagnostics)


if __name__ == "__main__":
    main()
