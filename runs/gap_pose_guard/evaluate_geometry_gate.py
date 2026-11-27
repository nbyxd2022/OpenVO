"""Evaluate an image-geometry gate for cached OpenVO gap corrections.

The selector never uses ground truth.  Sparse tracks between the two gap
endpoints estimate an essential matrix.  Its scale-free translation direction
and rotation are compared with the direct OpenVO step and the frozen GapGuard
step.  Metric translation magnitudes still come exclusively from OpenVO and
the temporal bridge.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluate_coupled_bridge import ate, load_poses, trajectory_from_steps


def angle_deg(first, second):
    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)
    if first_norm < 1e-9 or second_norm < 1e-9:
        return float("inf")
    cosine = np.clip(np.dot(first, second) / (first_norm * second_norm), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def estimate_geometry(first_path, second_path, camera_matrix):
    first = cv2.imread(str(first_path), cv2.IMREAD_GRAYSCALE)
    second = cv2.imread(str(second_path), cv2.IMREAD_GRAYSCALE)
    if first is None or second is None:
        raise FileNotFoundError(f"Could not read {first_path} or {second_path}")

    points = cv2.goodFeaturesToTrack(
        first,
        maxCorners=2000,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
    )
    if points is None or len(points) < 30:
        return {"valid": False, "detected": 0 if points is None else len(points)}
    second_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        first,
        second,
        points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    back_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        second,
        first,
        second_points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    forward_status = forward_status.reshape(-1).astype(bool)
    backward_status = backward_status.reshape(-1).astype(bool)
    forward_backward = np.linalg.norm(
        points.reshape(-1, 2) - back_points.reshape(-1, 2), axis=1
    )
    tracked = forward_status & backward_status & (forward_backward <= 1.5)
    first_points = points.reshape(-1, 2)[tracked]
    second_points = second_points.reshape(-1, 2)[tracked]
    if len(first_points) < 30:
        return {
            "valid": False,
            "detected": len(points),
            "tracked": len(first_points),
        }

    essential, ransac_mask = cv2.findEssentialMat(
        first_points,
        second_points,
        camera_matrix,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )
    if essential is None:
        return {
            "valid": False,
            "detected": len(points),
            "tracked": len(first_points),
        }

    candidates = np.asarray(essential).reshape(-1, 3, 3)
    best = None
    for candidate in candidates:
        count, rotation_cv, translation_cv, pose_mask = cv2.recoverPose(
            candidate,
            first_points,
            second_points,
            camera_matrix,
            mask=ransac_mask.copy(),
        )
        if best is None or count > best[0]:
            best = (count, rotation_cv, translation_cv.reshape(3), pose_mask)
    count, rotation_cv, translation_cv, _ = best
    relative_rotation = rotation_cv.T
    relative_translation = -relative_rotation @ translation_cv
    flow = np.linalg.norm(second_points - first_points, axis=1)
    inlier_ratio = float(count / len(first_points))
    median_flow = float(np.median(flow))
    valid = count >= 20 and inlier_ratio >= 0.20 and median_flow >= 1.0
    return {
        "valid": bool(valid),
        "detected": int(len(points)),
        "tracked": int(len(first_points)),
        "inliers": int(count),
        "inlier_ratio": inlier_ratio,
        "median_flow_px": median_flow,
        "rotation": relative_rotation,
        "translation": relative_translation,
    }


def summarize(rows, variant, suffix):
    direct = np.asarray([row[f"direct_{suffix}"] for row in rows])
    guarded = np.asarray([row[f"{variant}_{suffix}"] for row in rows])
    improvement = direct - guarded
    return {
        "count": len(rows),
        "direct_mean": float(direct.mean()),
        "guarded_mean": float(guarded.mean()),
        "relative_mean_improvement": float(improvement.mean() / direct.mean()),
        "improved": int(np.sum(improvement > 1e-12)),
        "worsened": int(np.sum(improvement < -1e-12)),
        "unchanged": int(np.sum(np.abs(improvement) <= 1e-12)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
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
    geometry_cache = {}
    rows = []
    mask_metrics = []
    variants = (
        "gap_guard_6dof",
        "geometry_translation_all",
        "geometry_translation_medium",
        "geometry_pose_medium",
        "geometry_direction_bridge_scale",
        "geometry_rotation_bridge_translation",
        "geometry_fused_bridge_scale",
    )

    for mask_root in sorted(args.experiment_root.glob("mask_*_seed_*")):
        kept = np.loadtxt(mask_root / "kept_frames.txt", dtype=int, ndmin=1)
        observed = load_poses(
            mask_root / "published" / "KITTI_X" / "OpenVO"
            / "model_ep-022" / f"{args.seq}.txt"
        )
        timestamps_s = times[kept] - times[kept[0]]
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
        gap_geometry = {}
        intervals = np.diff(timestamps_s)
        for index in np.flatnonzero(np.diff(kept) > 1):
            start = int(kept[index])
            end = int(kept[index + 1])
            key = (start, end)
            if key not in geometry_cache:
                folder = args.rgb / "sequences" / args.seq / "image_2"
                geometry_cache[key] = estimate_geometry(
                    folder / f"{start:06d}.png",
                    folder / f"{end:06d}.png",
                    camera_matrix,
                )
            geometry = geometry_cache[key]
            gap_geometry[index] = geometry
            duration = intervals[index]
            eligible = (
                index > 0
                and index < len(direct_steps) - 1
                and duration >= 0.25
                and max(intervals[index - 1], intervals[index + 1]) <= 0.15
            )
            if not eligible or not geometry["valid"]:
                continue
            direct_direction_error = angle_deg(
                direct_steps[index, :3, 3], geometry["translation"]
            )
            frozen_direction_error = angle_deg(
                frozen_steps[index, :3, 3], geometry["translation"]
            )
            use_direct_translation = direct_direction_error < frozen_direction_error
            for name in ("geometry_translation_all",):
                if use_direct_translation:
                    selected[name][index, :3, 3] = direct_steps[index, :3, 3]
            if duration < 0.5:
                for name in ("geometry_translation_medium", "geometry_pose_medium"):
                    if use_direct_translation:
                        selected[name][index, :3, 3] = direct_steps[index, :3, 3]
                direct_rotation_error = np.degrees(np.linalg.norm(_rotation_vector(
                    geometry["rotation"].T @ direct_steps[index, :3, :3]
                )))
                frozen_rotation_error = np.degrees(np.linalg.norm(_rotation_vector(
                    geometry["rotation"].T @ frozen_steps[index, :3, :3]
                )))
                if direct_rotation_error < frozen_rotation_error:
                    selected["geometry_pose_medium"][index, :3, :3] = (
                        direct_steps[index, :3, :3]
                    )

            geometry_direction = geometry["translation"] / np.linalg.norm(
                geometry["translation"]
            )
            bridge_distance = np.linalg.norm(frozen_steps[index, :3, 3])
            selected["geometry_direction_bridge_scale"][index, :3, 3] = (
                bridge_distance * geometry_direction
            )
            selected["geometry_rotation_bridge_translation"][index, :3, :3] = (
                geometry["rotation"]
            )
            selected["geometry_fused_bridge_scale"][index, :3, 3] = (
                bridge_distance * geometry_direction
            )
            selected["geometry_fused_bridge_scale"][index, :3, :3] = (
                geometry["rotation"]
            )

        trajectories = {
            "direct": observed,
            "gap_guard_6dof": frozen["gap_guard_6dof"],
            **{
                name: trajectory_from_steps(observed[0], steps)
                for name, steps in selected.items()
            },
        }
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

        mask_id = int(mask_root.name.split("_")[1])
        seed = int(mask_root.name.rsplit("_", 1)[-1])
        for index in np.flatnonzero(np.diff(kept) > 1):
            geometry = gap_geometry[index]
            row = {
                "mask_id": mask_id,
                "seed": seed,
                "start_frame": int(kept[index]),
                "end_frame": int(kept[index + 1]),
                "missing_frames": int(kept[index + 1] - kept[index] - 1),
                "duration_s": float(timestamps_s[index + 1] - timestamps_s[index]),
                "geometry_valid": int(geometry["valid"]),
                "tracked": int(geometry.get("tracked", 0)),
                "inliers": int(geometry.get("inliers", 0)),
                "inlier_ratio": float(geometry.get("inlier_ratio", 0.0)),
                "median_flow_px": float(geometry.get("median_flow_px", 0.0)),
                "direct_translation_m": float(errors["direct"]["translation_m"][index]),
                "direct_rotation_deg": float(errors["direct"]["rotation_deg"][index]),
            }
            if geometry["valid"]:
                row["direct_geometry_direction_deg"] = angle_deg(
                    direct_steps[index, :3, 3], geometry["translation"]
                )
                row["guard_geometry_direction_deg"] = angle_deg(
                    frozen_steps[index, :3, 3], geometry["translation"]
                )
            else:
                row["direct_geometry_direction_deg"] = float("nan")
                row["guard_geometry_direction_deg"] = float("nan")
            for name in variants:
                row[f"{name}_translation_m"] = float(
                    errors[name]["translation_m"][index]
                )
                row[f"{name}_rotation_deg"] = float(
                    errors[name]["rotation_deg"][index]
                )
            rows.append(row)

        metric = {"mask_id": mask_id, "seed": seed, "direct_ATE_m": ate(observed, truth)}
        for name in variants:
            metric[f"{name}_ATE_m"] = ate(trajectories[name], truth)
        mask_metrics.append(metric)

    eligible = [row for row in rows if row["missing_frames"] >= 2]
    report = {
        "sequence": args.seq,
        "mask_count": len(mask_metrics),
        "gap_count": len(rows),
        "geometry_valid_count": int(sum(row["geometry_valid"] for row in rows)),
        "variants": {},
        "by_missing_frames": {},
        "ATE": {},
    }
    for name in variants:
        report["variants"][name] = {
            "translation": summarize(eligible, name, "translation_m"),
            "rotation": summarize(eligible, name, "rotation_deg"),
        }
        direct_ate = np.asarray([item["direct_ATE_m"] for item in mask_metrics])
        guarded_ate = np.asarray([item[f"{name}_ATE_m"] for item in mask_metrics])
        difference = direct_ate - guarded_ate
        report["ATE"][name] = {
            "direct_mean_m": float(direct_ate.mean()),
            "guarded_mean_m": float(guarded_ate.mean()),
            "improved_masks": int(np.sum(difference > 0)),
            "worsened_masks": int(np.sum(difference < 0)),
        }
    for missing in range(1, 6):
        selected_rows = [row for row in rows if row["missing_frames"] == missing]
        report["by_missing_frames"][str(missing)] = {
            name: {
                "translation": summarize(selected_rows, name, "translation_m"),
                "rotation": summarize(selected_rows, name, "rotation_deg"),
            }
            for name in variants
        }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.seq}_per_gap.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / f"{args.seq}_mask_metrics.json").write_text(
        json.dumps(mask_metrics, indent=2)
    )
    (args.output / f"{args.seq}_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
