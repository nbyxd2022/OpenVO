"""Test whether image/depth reprojection can predict useful OpenVO skip edges.

This is a diagnostic probe, not the proposed method.  It scores the cached
direct i->i+2 translation against the composition of two adjacent predictions.
Both candidates use the adjacent-chain rotation so that the score tests exactly
the translation correction consumed by the current position graph.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def transform_errors(predicted, truth):
    residual = np.linalg.solve(truth, predicted)
    translation = np.linalg.norm(residual[:3, 3])
    trace = np.trace(residual[:3, :3])
    rotation = np.degrees(
        np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    )
    return float(translation), float(rotation)


def load_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def track_points(first_path, second_path, camera_matrix, max_corners):
    first = load_gray(first_path)
    second = load_gray(second_path)
    points = cv2.goodFeaturesToTrack(
        first,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=8,
        blockSize=7,
    )
    detected = 0 if points is None else len(points)
    if points is None or len(points) < 8:
        return first.shape, detected, np.empty((0, 2)), np.empty((0, 2))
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
        return first.shape, detected, np.empty((0, 2)), np.empty((0, 2))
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
        return first.shape, detected, np.empty((0, 2)), np.empty((0, 2))
    source = points.reshape(-1, 2)
    target = second_points.reshape(-1, 2)
    status = (
        forward_status.reshape(-1).astype(bool)
        & backward_status.reshape(-1).astype(bool)
    )
    height, width = second.shape
    status &= (
        (target[:, 0] >= 0)
        & (target[:, 0] < width)
        & (target[:, 1] >= 0)
        & (target[:, 1] < height)
        & (np.linalg.norm(source - back_points.reshape(-1, 2), axis=1) <= 1.5)
    )
    source = source[status]
    target = target[status]
    if len(source) < 8:
        return first.shape, detected, source, target
    essential, mask = cv2.findEssentialMat(
        source,
        target,
        camera_matrix,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0,
    )
    if essential is None or mask is None:
        return first.shape, detected, np.empty((0, 2)), np.empty((0, 2))
    inliers = mask.reshape(-1).astype(bool)
    return first.shape, detected, source[inliers], target[inliers]


def sample_depth(depth, points):
    x = np.clip(np.rint(points[:, 0]).astype(int), 0, depth.shape[1] - 1)
    y = np.clip(np.rint(points[:, 1]).astype(int), 0, depth.shape[0] - 1)
    return depth[y, x].astype(float) / 256.0


def reproject(source, depth_m, camera_matrix, transform, image_shape):
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    points = np.column_stack((
        (source[:, 0] - cx) * depth_m / fx,
        (source[:, 1] - cy) * depth_m / fy,
        depth_m,
    ))
    # Cached relative poses follow KITTI's inv(T_world_source) @ T_world_dest
    # convention and map destination-camera points into the source camera.
    # Row-vector form of the inverse is (X_source - t) @ R.
    destination = (points - transform[:3, 3]) @ transform[:3, :3]
    z = destination[:, 2]
    projected = np.column_stack((
        fx * destination[:, 0] / z + cx,
        fy * destination[:, 1] / z + cy,
    ))
    height, width = image_shape
    valid = (
        np.isfinite(projected).all(axis=1)
        & (z > 0.1)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    return projected, valid


def robust_score(residual):
    if not len(residual):
        return None
    return float(np.median(residual))


def score_pair(
    first_path,
    second_path,
    depth_path,
    camera_matrix,
    chain,
    direct,
    truth,
    max_corners,
    min_points,
    min_depth,
    max_depth,
):
    image_shape, detected, source, target = track_points(
        first_path, second_path, camera_matrix, max_corners
    )
    tracked = len(source)
    result = {
        "detected": int(detected),
        "essential_inliers": int(tracked),
        "depth_points": 0,
        "score_valid": False,
        "chain_reprojection_px": None,
        "direct_reprojection_px": None,
        "truth_reprojection_px": None,
        "score_margin": None,
        "relative_margin": None,
    }
    if tracked < min_points:
        return result
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.shape != image_shape:
        raise ValueError(f"Invalid depth image: {depth_path}")
    depth_m = sample_depth(depth, source)
    valid_depth = (
        np.isfinite(depth_m) & (depth_m >= min_depth) & (depth_m <= max_depth)
    )
    source = source[valid_depth]
    target = target[valid_depth]
    depth_m = depth_m[valid_depth]
    result["depth_points"] = int(len(source))
    if len(source) < min_points:
        return result

    # The graph preserves baseline rotations.  Replace only the translation of
    # the chain transform so the image score is aligned with the graph action.
    direct_translation = chain.copy()
    direct_translation[:3, 3] = direct[:3, 3]
    chain_pixels, chain_valid = reproject(
        source, depth_m, camera_matrix, chain, image_shape
    )
    direct_pixels, direct_valid = reproject(
        source, depth_m, camera_matrix, direct_translation, image_shape
    )
    truth_pixels, truth_valid = reproject(
        source, depth_m, camera_matrix, truth, image_shape
    )
    common = chain_valid & direct_valid & truth_valid
    result["depth_points"] = int(common.sum())
    if common.sum() < min_points:
        return result
    chain_residual = np.linalg.norm(chain_pixels[common] - target[common], axis=1)
    direct_residual = np.linalg.norm(
        direct_pixels[common] - target[common], axis=1
    )
    truth_residual = np.linalg.norm(truth_pixels[common] - target[common], axis=1)
    chain_score = robust_score(chain_residual)
    direct_score = robust_score(direct_residual)
    truth_score = robust_score(truth_residual)
    margin = direct_score - chain_score
    result.update({
        "score_valid": True,
        "chain_reprojection_px": chain_score,
        "direct_reprojection_px": direct_score,
        "truth_reprojection_px": truth_score,
        "score_margin": margin,
        "relative_margin": float(
            margin / max(chain_score + direct_score, 1e-9)
        ),
    })
    return result


def classification_summary(rows):
    valid = [row for row in rows if row["score_valid"]]
    if not valid:
        return {"count": len(rows), "valid": 0}
    truth = np.asarray([row["direct_translation_wins"] for row in valid])
    predicted = np.asarray([row["score_selects_direct"] for row in valid])
    chain_error = np.asarray([row["chain_translation_m"] for row in valid])
    direct_error = np.asarray([row["direct_translation_m"] for row in valid])
    selected_error = np.where(predicted, direct_error, chain_error)
    oracle_error = np.minimum(direct_error, chain_error)
    oracle_opportunity = chain_error.mean() - oracle_error.mean()
    positive_accuracy = float(np.mean(predicted[truth] == truth[truth])) if truth.any() else None
    negative_accuracy = float(np.mean(predicted[~truth] == truth[~truth])) if (~truth).any() else None
    balanced = (
        float((positive_accuracy + negative_accuracy) / 2.0)
        if positive_accuracy is not None and negative_accuracy is not None
        else None
    )
    return {
        "count": len(rows),
        "valid": len(valid),
        "coverage": float(len(valid) / len(rows)),
        "direct_truth_rate": float(truth.mean()),
        "direct_selection_rate": float(predicted.mean()),
        "accuracy": float(np.mean(predicted == truth)),
        "balanced_accuracy": balanced,
        "direct_winner_recall": positive_accuracy,
        "chain_winner_recall": negative_accuracy,
        "chain_translation_mean_m": float(chain_error.mean()),
        "direct_translation_mean_m": float(direct_error.mean()),
        "selected_translation_mean_m": float(selected_error.mean()),
        "oracle_translation_mean_m": float(oracle_error.mean()),
        "selected_reduction_vs_chain": float(
            (chain_error.mean() - selected_error.mean()) / chain_error.mean()
        ),
        "oracle_reduction_vs_chain": float(
            (chain_error.mean() - oracle_error.mean()) / chain_error.mean()
        ),
        "oracle_gap_recovered": (
            float(
                (chain_error.mean() - selected_error.mean())
                / oracle_opportunity
            )
            if oracle_opportunity > 1e-12 else None
        ),
        "median_absolute_relative_margin": float(np.median(np.abs([
            row["relative_margin"] for row in valid
        ]))),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--experiment-root", type=Path, required=True)
parser.add_argument("--prepared-root", type=Path, required=True)
parser.add_argument("--truth-root", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--sequences", nargs="+", default=["00", "01", "04", "07"])
parser.add_argument("--condition", default="mask_00")
parser.add_argument("--max-edges-per-sequence", type=int, default=300)
parser.add_argument("--max-corners", type=int, default=1200)
parser.add_argument("--min-points", type=int, default=20)
parser.add_argument("--min-depth", type=float, default=1.0)
parser.add_argument("--max-depth", type=float, default=120.0)
args = parser.parse_args()

intrinsics = json.loads(args.intrinsics.read_text())
rows = []
for sequence in args.sequences:
    cache_path = (
        args.experiment_root
        / "validation"
        / f"KITTI_{sequence}_full_0"
        / args.condition
        / "edges"
        / f"{sequence}_cycle_edges.npz"
    )
    with np.load(cache_path) as cache:
        pair_indices = cache["pair_indices"].copy()
        predicted_edges = cache["predicted_edges"].copy()
        kept = cache["kept_frames"].astype(int)
    lookup = {
        (int(source), int(destination)): transform
        for (source, destination, _, _), transform
        in zip(pair_indices, predicted_edges)
    }
    adjacent = np.asarray([
        lookup[(index, index + 1)] for index in range(len(kept) - 1)
    ])
    direct = np.asarray([
        lookup[(index, index + 2)] for index in range(len(kept) - 2)
    ])
    chain = adjacent[:-1] @ adjacent[1:]
    regular_indices = np.flatnonzero(kept[2:] - kept[:-2] == 2)
    if len(regular_indices) > args.max_edges_per_sequence:
        selected = np.linspace(
            0, len(regular_indices) - 1, args.max_edges_per_sequence
        ).round().astype(int)
        regular_indices = regular_indices[np.unique(selected)]

    fx, fy, cx, cy = intrinsics[sequence]
    camera_matrix = np.asarray([
        [fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]
    ])
    prepared = args.prepared_root / f"{sequence}_full_0"
    rgb = prepared / f"input_rgb/sequences/{sequence}/image_2"
    depth = prepared / f"input_depth/sequences/{sequence}/image_2"
    truth_all = load_poses(args.truth_root / f"{sequence}.txt")
    print(json.dumps({
        "sequence": sequence,
        "sampled_regular_edges": len(regular_indices),
    }), flush=True)
    for completed, index in enumerate(regular_indices, start=1):
        source_frame = int(kept[index])
        middle_frame = int(kept[index + 1])
        destination_frame = int(kept[index + 2])
        truth = np.linalg.solve(
            truth_all[source_frame], truth_all[destination_frame]
        )
        direct_t, direct_r = transform_errors(direct[index], truth)
        chain_t, chain_r = transform_errors(chain[index], truth)
        observation = score_pair(
            rgb / f"{source_frame:06d}.png",
            rgb / f"{destination_frame:06d}.png",
            depth / f"{source_frame:06d}.png",
            camera_matrix,
            chain[index],
            direct[index],
            truth,
            args.max_corners,
            args.min_points,
            args.min_depth,
            args.max_depth,
        )
        row = {
            "sequence": sequence,
            "condition": args.condition,
            "source_frame": source_frame,
            "middle_frame": middle_frame,
            "destination_frame": destination_frame,
            "direct_translation_m": direct_t,
            "chain_translation_m": chain_t,
            "direct_rotation_deg": direct_r,
            "chain_rotation_deg": chain_r,
            "direct_translation_wins": bool(direct_t < chain_t),
            **observation,
        }
        row["score_selects_direct"] = bool(
            row["score_valid"] and row["score_margin"] < 0
        )
        rows.append(row)
        if completed % 50 == 0 or completed == len(regular_indices):
            print(json.dumps({
                "sequence": sequence,
                "completed": completed,
                "total": len(regular_indices),
            }), flush=True)

args.output.mkdir(parents=True, exist_ok=True)
with (args.output / "pairs.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "protocol": {
        "diagnostic_only": True,
        "condition": args.condition,
        "sequences": args.sequences,
        "sampling": "uniform by trajectory index without ground truth",
        "max_edges_per_sequence": args.max_edges_per_sequence,
        "max_corners": args.max_corners,
        "tracker": "Shi-Tomasi + pyramidal LK + <=1.5 px FB + essential RANSAC",
        "depth": "Metric3Dv2 uint16 / 256 meters at source-frame points",
        "candidate_rotation": "adjacent-chain rotation for both translations",
        "score": "median reprojection residual in pixels",
        "prediction": "select direct when its reprojection score is lower",
    },
    "overall": classification_summary(rows),
    "by_sequence": {
        sequence: classification_summary([
            row for row in rows if row["sequence"] == sequence
        ])
        for sequence in args.sequences
    },
}
(args.output / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
