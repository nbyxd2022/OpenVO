"""Evaluate bidirectional depth-PnP constraints on cached OpenVO gaps."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluate_coupled_bridge import ate, load_poses, trajectory_from_steps


def rotation_error_deg(first, second, rotation_vector):
    return float(np.degrees(np.linalg.norm(rotation_vector(first.T @ second))))


def track_points(first_path, second_path):
    first = cv2.imread(str(first_path), cv2.IMREAD_GRAYSCALE)
    second = cv2.imread(str(second_path), cv2.IMREAD_GRAYSCALE)
    if first is None or second is None:
        raise FileNotFoundError(f"Could not read {first_path} or {second_path}")
    points = cv2.goodFeaturesToTrack(
        first, maxCorners=2000, qualityLevel=0.01, minDistance=8, blockSize=7
    )
    if points is None or len(points) < 30:
        return None, None
    forward, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        first, second, points, None,
        winSize=(31, 31), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        second, first, forward, None,
        winSize=(31, 31), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    points = points.reshape(-1, 2)
    forward = forward.reshape(-1, 2)
    valid = (
        forward_status.reshape(-1).astype(bool)
        & backward_status.reshape(-1).astype(bool)
        & (np.linalg.norm(points - backward.reshape(-1, 2), axis=1) <= 1.5)
    )
    return points[valid], forward[valid]


def unproject(points, depth, camera):
    height, width = depth.shape
    pixels = np.rint(points).astype(int)
    inside = (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    )
    values = np.zeros(len(points), dtype=float)
    values[inside] = depth[pixels[inside, 1], pixels[inside, 0]] / 256.0
    valid = inside & np.isfinite(values) & (values >= 1.0) & (values <= 100.0)
    fx, fy, cx, cy = camera
    selected = points[valid]
    z = values[valid]
    xyz = np.column_stack(((selected[:, 0] - cx) * z / fx,
                           (selected[:, 1] - cy) * z / fy,
                           z))
    return xyz.astype(np.float32), valid


def solve_pnp(object_points, image_points, camera_matrix):
    if len(object_points) < 20:
        return None
    success, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        object_points,
        image_points.astype(np.float32),
        camera_matrix,
        None,
        iterationsCount=200,
        reprojectionError=2.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 15:
        return None
    inlier_indices = inliers.reshape(-1)
    rotation_vector, translation = cv2.solvePnPRefineLM(
        object_points[inlier_indices],
        image_points[inlier_indices].astype(np.float32),
        camera_matrix,
        None,
        rotation_vector,
        translation,
    )
    rotation, _ = cv2.Rodrigues(rotation_vector)
    return rotation, translation.reshape(3), len(inlier_indices), len(object_points)


def estimate_bidirectional_pnp(
    first_rgb, second_rgb, first_depth_path, second_depth_path,
    camera, camera_matrix, rotation_vector,
):
    first_points, second_points = track_points(first_rgb, second_rgb)
    if first_points is None or len(first_points) < 30:
        return {"valid": False, "tracked": 0 if first_points is None else len(first_points)}
    first_depth = cv2.imread(str(first_depth_path), cv2.IMREAD_UNCHANGED)
    second_depth = cv2.imread(str(second_depth_path), cv2.IMREAD_UNCHANGED)
    if first_depth is None or second_depth is None:
        raise FileNotFoundError(f"Missing depth {first_depth_path} or {second_depth_path}")

    first_xyz, first_valid = unproject(first_points, first_depth, camera)
    forward = solve_pnp(first_xyz, second_points[first_valid], camera_matrix)
    second_xyz, second_valid = unproject(second_points, second_depth, camera)
    reverse = solve_pnp(second_xyz, first_points[second_valid], camera_matrix)
    if forward is None or reverse is None:
        return {"valid": False, "tracked": len(first_points)}

    rotation_12, translation_12, forward_inliers, forward_count = forward
    rotation_21, translation_21, reverse_inliers, reverse_count = reverse
    forward_relative = np.eye(4)
    forward_relative[:3, :3] = rotation_12.T
    forward_relative[:3, 3] = -rotation_12.T @ translation_12
    reverse_relative = np.eye(4)
    reverse_relative[:3, :3] = rotation_21
    reverse_relative[:3, 3] = translation_21

    rotation_cycle_deg = rotation_error_deg(
        forward_relative[:3, :3], reverse_relative[:3, :3], rotation_vector
    )
    translation_cycle_m = np.linalg.norm(
        forward_relative[:3, 3] - reverse_relative[:3, 3]
    )
    translation_scale = max(
        0.25,
        0.5 * (
            np.linalg.norm(forward_relative[:3, 3])
            + np.linalg.norm(reverse_relative[:3, 3])
        ),
    )
    translation_cycle_relative = float(translation_cycle_m / translation_scale)
    forward_ratio = float(forward_inliers / forward_count)
    reverse_ratio = float(reverse_inliers / reverse_count)
    valid = (
        forward_inliers >= 20
        and reverse_inliers >= 20
        and min(forward_ratio, reverse_ratio) >= 0.25
        and rotation_cycle_deg <= 2.0
        and translation_cycle_relative <= 0.50
    )

    # Average the two camera-2-to-camera-1 estimates.  The rotation midpoint
    # is sufficient here because the cycle gate admits only close estimates.
    delta = rotation_vector(
        forward_relative[:3, :3].T @ reverse_relative[:3, :3]
    )
    angle = np.linalg.norm(delta)
    if angle < 1e-10:
        midpoint_delta = np.eye(3)
    else:
        midpoint_delta, _ = cv2.Rodrigues(0.5 * delta)
    transform = np.eye(4)
    transform[:3, :3] = forward_relative[:3, :3] @ midpoint_delta
    transform[:3, 3] = 0.5 * (
        forward_relative[:3, 3] + reverse_relative[:3, 3]
    )
    return {
        "valid": bool(valid),
        "tracked": int(len(first_points)),
        "forward_inliers": int(forward_inliers),
        "reverse_inliers": int(reverse_inliers),
        "forward_inlier_ratio": forward_ratio,
        "reverse_inlier_ratio": reverse_ratio,
        "rotation_cycle_deg": float(rotation_cycle_deg),
        "translation_cycle_relative": translation_cycle_relative,
        "transform": transform,
    }


def summarize(rows, variant, suffix):
    direct = np.asarray([row[f"direct_{suffix}"] for row in rows])
    estimate = np.asarray([row[f"{variant}_{suffix}"] for row in rows])
    difference = direct - estimate
    return {
        "count": len(rows),
        "direct_mean": float(direct.mean()),
        "guarded_mean": float(estimate.mean()),
        "relative_mean_improvement": float(difference.mean() / direct.mean()),
        "improved": int(np.sum(difference > 1e-12)),
        "worsened": int(np.sum(difference < -1e-12)),
        "unchanged": int(np.sum(np.abs(difference) <= 1e-12)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--times", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo / "src"))
    from refine_gap_translation import _rotation_vector, refine_gaps

    camera = json.loads(args.intrinsics.read_text())[args.seq]
    fx, fy, cx, cy = camera
    camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    times = np.loadtxt(args.times, ndmin=1)
    truth_all = load_poses(args.truth)
    pnp_cache = {}
    rows = []
    mask_metrics = []
    variants = (
        "gap_guard_6dof",
        "pnp_translation",
        "pnp_pose",
        "pnp_gate",
        "pnp_pose_medium",
    )

    for mask_root in sorted(args.experiment_root.glob("mask_*_seed_*")):
        kept = np.loadtxt(mask_root / "kept_frames.txt", dtype=int, ndmin=1)
        observed = load_poses(
            mask_root / "published" / "KITTI_X" / "OpenVO"
            / "model_ep-022" / f"{args.seq}.txt"
        )
        timestamps_s = times[kept] - times[kept[0]]
        intervals = np.diff(timestamps_s)
        truth = truth_all[kept]
        frozen, _ = refine_gaps(observed, timestamps_s, 0.1)
        direct_steps = np.linalg.solve(observed[:-1], observed[1:])
        frozen_steps = np.linalg.solve(
            frozen["gap_guard_6dof"][:-1], frozen["gap_guard_6dof"][1:]
        )
        selected = {
            name: frozen_steps.copy()
            for name in variants if name != "gap_guard_6dof"
        }
        diagnostics = {}
        for index in np.flatnonzero(np.diff(kept) > 1):
            start, end = int(kept[index]), int(kept[index + 1])
            key = (start, end)
            if key not in pnp_cache:
                rgb_folder = args.rgb / "sequences" / args.seq / "image_2"
                depth_folder = args.depth / "sequences" / args.seq / "image_2"
                pnp_cache[key] = estimate_bidirectional_pnp(
                    rgb_folder / f"{start:06d}.png",
                    rgb_folder / f"{end:06d}.png",
                    depth_folder / f"{start:06d}.png",
                    depth_folder / f"{end:06d}.png",
                    camera,
                    camera_matrix,
                    _rotation_vector,
                )
            diagnostic = pnp_cache[key]
            diagnostics[index] = diagnostic
            eligible = (
                index > 0
                and index < len(direct_steps) - 1
                and intervals[index] >= 0.25
                and max(intervals[index - 1], intervals[index + 1]) <= 0.15
            )
            if not eligible or not diagnostic["valid"]:
                continue
            pnp_step = diagnostic["transform"]
            selected["pnp_translation"][index, :3, 3] = pnp_step[:3, 3]
            selected["pnp_pose"][index] = pnp_step
            if intervals[index] < 0.5:
                selected["pnp_pose_medium"][index] = pnp_step

            direct_translation_distance = np.linalg.norm(
                direct_steps[index, :3, 3] - pnp_step[:3, 3]
            )
            frozen_translation_distance = np.linalg.norm(
                frozen_steps[index, :3, 3] - pnp_step[:3, 3]
            )
            if direct_translation_distance < frozen_translation_distance:
                selected["pnp_gate"][index, :3, 3] = direct_steps[index, :3, 3]
            direct_rotation_distance = rotation_error_deg(
                direct_steps[index, :3, :3], pnp_step[:3, :3], _rotation_vector
            )
            frozen_rotation_distance = rotation_error_deg(
                frozen_steps[index, :3, :3], pnp_step[:3, :3], _rotation_vector
            )
            if direct_rotation_distance < frozen_rotation_distance:
                selected["pnp_gate"][index, :3, :3] = direct_steps[index, :3, :3]

        trajectories = {
            "direct": observed,
            "gap_guard_6dof": frozen["gap_guard_6dof"],
            **{name: trajectory_from_steps(observed[0], steps)
               for name, steps in selected.items()},
        }
        truth_steps = np.linalg.solve(truth[:-1], truth[1:])
        errors = {}
        for name, trajectory in trajectories.items():
            relative = np.linalg.solve(trajectory[:-1], trajectory[1:])
            residual = np.linalg.solve(truth_steps, relative)
            errors[name] = {
                "translation_m": np.linalg.norm(residual[:, :3, 3], axis=1),
                "rotation_deg": np.degrees(np.asarray([
                    np.linalg.norm(_rotation_vector(matrix))
                    for matrix in residual[:, :3, :3]
                ])),
            }

        mask_id = int(mask_root.name.split("_")[1])
        seed = int(mask_root.name.rsplit("_", 1)[-1])
        for index in np.flatnonzero(np.diff(kept) > 1):
            diagnostic = diagnostics[index]
            row = {
                "mask_id": mask_id,
                "seed": seed,
                "start_frame": int(kept[index]),
                "end_frame": int(kept[index + 1]),
                "missing_frames": int(kept[index + 1] - kept[index] - 1),
                "duration_s": float(intervals[index]),
                "pnp_valid": int(diagnostic["valid"]),
                "tracked": int(diagnostic.get("tracked", 0)),
                "forward_inliers": int(diagnostic.get("forward_inliers", 0)),
                "reverse_inliers": int(diagnostic.get("reverse_inliers", 0)),
                "rotation_cycle_deg": float(diagnostic.get("rotation_cycle_deg", np.nan)),
                "translation_cycle_relative": float(
                    diagnostic.get("translation_cycle_relative", np.nan)
                ),
                "direct_translation_m": float(errors["direct"]["translation_m"][index]),
                "direct_rotation_deg": float(errors["direct"]["rotation_deg"][index]),
            }
            for name in variants:
                row[f"{name}_translation_m"] = float(errors[name]["translation_m"][index])
                row[f"{name}_rotation_deg"] = float(errors[name]["rotation_deg"][index])
            rows.append(row)
        metric = {"mask_id": mask_id, "seed": seed, "direct_ATE_m": ate(observed, truth)}
        for name in variants:
            metric[f"{name}_ATE_m"] = ate(trajectories[name], truth)
        mask_metrics.append(metric)

    eligible_rows = [row for row in rows if row["missing_frames"] >= 2]
    report = {
        "sequence": args.seq,
        "mask_count": len(mask_metrics),
        "gap_count": len(rows),
        "pnp_valid_count": int(sum(row["pnp_valid"] for row in rows)),
        "variants": {}, "by_missing_frames": {}, "ATE": {},
    }
    for name in variants:
        report["variants"][name] = {
            "translation": summarize(eligible_rows, name, "translation_m"),
            "rotation": summarize(eligible_rows, name, "rotation_deg"),
        }
        direct_ate = np.asarray([item["direct_ATE_m"] for item in mask_metrics])
        estimate_ate = np.asarray([item[f"{name}_ATE_m"] for item in mask_metrics])
        difference = direct_ate - estimate_ate
        report["ATE"][name] = {
            "direct_mean_m": float(direct_ate.mean()),
            "guarded_mean_m": float(estimate_ate.mean()),
            "improved_masks": int(np.sum(difference > 0)),
            "worsened_masks": int(np.sum(difference < 0)),
        }
    for missing in range(1, 6):
        subset = [row for row in rows if row["missing_frames"] == missing]
        report["by_missing_frames"][str(missing)] = {
            name: {
                "translation": summarize(subset, name, "translation_m"),
                "rotation": summarize(subset, name, "rotation_deg"),
            } for name in variants
        }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.seq}_per_gap.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (args.output / f"{args.seq}_mask_metrics.json").write_text(json.dumps(mask_metrics, indent=2))
    (args.output / f"{args.seq}_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
