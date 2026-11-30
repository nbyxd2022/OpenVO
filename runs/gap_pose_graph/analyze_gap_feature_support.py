"""Measure sparse image support at every retained-frame dropout transition."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def track_pair(first_path, second_path, camera_matrix, max_corners):
    first = load_image(first_path)
    second = load_image(second_path)
    points = cv2.goodFeaturesToTrack(
        first,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
    )
    detected = 0 if points is None else len(points)
    result = {
        "detected": int(detected),
        "fb_tracked": 0,
        "essential_inliers": 0,
        "pose_inliers": 0,
        "inlier_ratio": 0.0,
        "median_flow_px": None,
        "p90_flow_px": None,
        "grid_coverage": 0.0,
        "geometry_valid": False,
    }
    if points is None or len(points) < 8:
        return result
    second_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        first,
        second,
        points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    if second_points is None:
        return result
    back_points, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        second,
        first,
        second_points,
        None,
        winSize=(31, 31),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    )
    if back_points is None:
        return result
    forward_status = forward_status.reshape(-1).astype(bool)
    backward_status = backward_status.reshape(-1).astype(bool)
    source = points.reshape(-1, 2)
    target = second_points.reshape(-1, 2)
    forward_backward = np.linalg.norm(source - back_points.reshape(-1, 2), axis=1)
    height, width = second.shape
    in_bounds = (
        (target[:, 0] >= 0)
        & (target[:, 0] < width)
        & (target[:, 1] >= 0)
        & (target[:, 1] < height)
    )
    tracked = forward_status & backward_status & in_bounds & (forward_backward <= 1.5)
    source = source[tracked]
    target = target[tracked]
    result["fb_tracked"] = int(len(source))
    if len(source):
        flow = np.linalg.norm(target - source, axis=1)
        result["median_flow_px"] = float(np.median(flow))
        result["p90_flow_px"] = float(np.quantile(flow, 0.9))
        grid_x = np.clip((target[:, 0] * 8 / width).astype(int), 0, 7)
        grid_y = np.clip((target[:, 1] * 4 / height).astype(int), 0, 3)
        result["grid_coverage"] = float(len(set(zip(grid_x, grid_y))) / 32.0)
    if len(source) < 8:
        return result
    essential, ransac_mask = cv2.findEssentialMat(
        source,
        target,
        camera_matrix,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )
    if essential is None or ransac_mask is None:
        return result
    result["essential_inliers"] = int(np.sum(ransac_mask.astype(bool)))
    best_count = 0
    for candidate in np.asarray(essential).reshape(-1, 3, 3):
        count, _, _, _ = cv2.recoverPose(
            candidate,
            source,
            target,
            camera_matrix,
            mask=ransac_mask.copy(),
        )
        best_count = max(best_count, int(count))
    result["pose_inliers"] = best_count
    result["inlier_ratio"] = float(best_count / len(source))
    result["geometry_valid"] = bool(
        best_count >= 20
        and result["inlier_ratio"] >= 0.20
        and result["median_flow_px"] is not None
        and result["median_flow_px"] >= 1.0
    )
    return result


def percentile(rows, field, quantile):
    values = [row[field] for row in rows if row[field] is not None]
    return float(np.quantile(values, quantile)) if values else None


def summarize(rows):
    return {
        "pairs": len(rows),
        "detected_median": percentile(rows, "detected", 0.5),
        "fb_tracked_median": percentile(rows, "fb_tracked", 0.5),
        "fb_tracked_p05": percentile(rows, "fb_tracked", 0.05),
        "fb_tracked_min": percentile(rows, "fb_tracked", 0.0),
        "pose_inliers_median": percentile(rows, "pose_inliers", 0.5),
        "pose_inliers_p05": percentile(rows, "pose_inliers", 0.05),
        "pose_inliers_min": percentile(rows, "pose_inliers", 0.0),
        "median_flow_px": percentile(rows, "median_flow_px", 0.5),
        "grid_coverage_median": percentile(rows, "grid_coverage", 0.5),
        "geometry_valid_fraction": float(np.mean([
            row["geometry_valid"] for row in rows
        ])),
        "fb_tracked_below_20": int(sum(row["fb_tracked"] < 20 for row in rows)),
        "fb_tracked_below_50": int(sum(row["fb_tracked"] < 50 for row in rows)),
        "pose_inliers_below_20": int(sum(row["pose_inliers"] < 20 for row in rows)),
        "baseline_translation_error_median": percentile(
            rows, "baseline_translation_error_m", 0.5
        ),
        "baseline_translation_error_p95": percentile(
            rows, "baseline_translation_error_m", 0.95
        ),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--condition-trajectories", type=Path, required=True)
parser.add_argument("--rgb", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--sequence", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--max-corners", type=int, default=2000)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from full_dropout_analysis import load_poses, step_errors  # noqa: E402

fx, fy, cx, cy = json.loads(args.intrinsics.read_text())[args.sequence]
camera_matrix = np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
rgb = args.rgb / f"sequences/{args.sequence}/image_2"
cache = {}
rows = []
for condition_root in sorted(args.condition_trajectories.glob("mask_*")):
    kept = np.loadtxt(
        condition_root / "kept_frames" / f"{args.sequence}.txt",
        dtype=int,
        ndmin=1,
    )
    truth = load_poses(condition_root / "ground_truth" / f"{args.sequence}.txt")
    method_errors = {}
    for method in ("baseline", "local", "directional_combined"):
        poses = load_poses(condition_root / method / f"{args.sequence}.txt")
        method_errors[method] = step_errors(poses, truth)
    for index, frame_delta in enumerate(np.diff(kept)):
        if frame_delta <= 1:
            continue
        source_frame = int(kept[index])
        destination_frame = int(kept[index + 1])
        key = (source_frame, destination_frame)
        if key not in cache:
            cache[key] = track_pair(
                rgb / f"{source_frame:06d}.png",
                rgb / f"{destination_frame:06d}.png",
                camera_matrix,
                args.max_corners,
            )
        row = {
            "condition": condition_root.name,
            "source_frame": source_frame,
            "destination_frame": destination_frame,
            "frame_delta": int(frame_delta),
            "missing_frames": int(frame_delta - 1),
            **cache[key],
        }
        for method, (translation, rotation) in method_errors.items():
            row[f"{method}_translation_error_m"] = float(translation[index])
            row[f"{method}_rotation_error_deg"] = float(rotation[index])
        rows.append(row)

args.output.mkdir(parents=True, exist_ok=True)
with (args.output / "pairs.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "protocol": {
        "sequence": args.sequence,
        "conditions": sorted({row["condition"] for row in rows}),
        "pairs": len(rows),
        "unique_pairs": len(cache),
        "max_corners": args.max_corners,
        "tracker": "Shi-Tomasi + pyramidal LK + <=1.5 px forward/backward error",
        "geometry": "essential matrix RANSAC + recoverPose cheirality inliers",
    },
    "overall": summarize(rows),
    "by_missing_frames": {
        str(length): summarize([
            row for row in rows if row["missing_frames"] == length
        ])
        for length in sorted({row["missing_frames"] for row in rows})
    },
    "by_condition": {
        condition: summarize([
            row for row in rows if row["condition"] == condition
        ])
        for condition in sorted({row["condition"] for row in rows})
    },
}
(args.output / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
