"""Refine a KITTI-format OpenVO trajectory using the rectified input images."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


def track_points(first, second):
    corners = cv2.goodFeaturesToTrack(first, 900, 0.01, 10, blockSize=5)
    if corners is None or len(corners) < 40:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty
    tracked, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, corners, None)
    returned, back_ok, _ = cv2.calcOpticalFlowPyrLK(second, first, tracked, None)
    valid = (ok.ravel() != 0) & (back_ok.ravel() != 0)
    valid &= np.linalg.norm((returned - corners)[:, 0], axis=1) <= 1.0
    p, q = corners[valid, 0], tracked[valid, 0]
    h, w = first.shape
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    return p[inside], q[inside]


def fit_rotation(p, q, camera, shape, *, regional=False):
    """Return rotation from camera j to camera i and positive-depth support."""
    h, w = shape
    if len(p) < (25 if regional else 40):
        return None, 0
    essential, mask = cv2.findEssentialMat(
        p, q, camera, method=cv2.RANSAC, prob=0.999, threshold=1.0
    )
    if essential is None or essential.shape != (3, 3):
        return None, 0
    count, rotation, _, support = cv2.recoverPose(essential, p, q, camera, mask=mask)
    inliers = p[support.ravel() != 0]
    cells = (inliers * [4 / w, 3 / h]).astype(int)
    if count < max(20 if regional else 35, 0.25 * len(p)):
        return None, count
    if len(np.unique(cells, axis=0)) < (3 if regional else 5):
        return None, count
    return rotation.T, count


def image_rotation(first, second, camera):
    p, q = track_points(first, second)
    rotation, count = fit_rotation(p, q, camera, first.shape)
    return rotation, len(p), count


def regional_weight(p, q, camera, shape):
    """Estimate reliability from two disjoint fits on the existing tracks."""
    left = p[:, 0] < shape[1] / 2
    rotations = []
    for region in (left, ~left):
        rotation, _ = fit_rotation(p[region], q[region], camera, shape, regional=True)
        if rotation is None:
            return 0.25, None
        rotations.append(rotation)
    angle = np.linalg.norm(cv2.Rodrigues(rotations[0].T @ rotations[1])[0])
    # A two-pixel angular discrepancy halves the contribution of geometry.
    angular_scale = np.arctan(2.0 / np.sqrt(camera[0, 0] * camera[1, 1]))
    return 1.0 / (1.0 + (angle / angular_scale) ** 2), np.rad2deg(angle)


def load_image(path, crop):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    if crop is None:
        return image
    x, y, w, h = crop
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError(f"Crop {crop} is outside {path} with shape {image.shape}")
    return image[y:y + h, x:x + w]


def refine(poses, images, camera, weight, crop=None, regional=False):
    output = [poses[0].copy()]
    diagnostics = []
    previous = load_image(images[0], crop)
    for i, path in enumerate(images[1:]):
        current = load_image(path, crop)
        if previous.shape != current.shape:
            raise ValueError(f"Image dimensions changed at {path}")
        step = np.linalg.solve(poses[i], poses[i + 1])
        p, q = track_points(previous, current)
        visual, inliers = fit_rotation(p, q, camera, previous.shape)
        accepted = False
        angle = None
        region_angle = None
        applied_weight = 0.0
        if visual is not None:
            residual = cv2.Rodrigues(step[:3, :3].T @ visual)[0]
            angle = np.rad2deg(np.linalg.norm(residual))
            if angle <= 5.0:
                applied_weight = weight
                if regional:
                    applied_weight, region_angle = regional_weight(p, q, camera, previous.shape)
                step[:3, :3] = step[:3, :3] @ cv2.Rodrigues(applied_weight * residual)[0]
                accepted = True
        output.append(output[-1] @ step)
        row = (i, i + 1, len(p), inliers, angle, int(accepted))
        diagnostics.append(row + (region_angle, applied_weight) if regional else row)
        previous = current
    return np.stack(output), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True, help="OpenVO camera-to-world poses")
    parser.add_argument("--images", type=Path, required=True, help="Numbered consecutive KITTI PNGs")
    parser.add_argument("--intrinsics", type=Path, required=True, help="Estimated intrinsics JSON")
    parser.add_argument("--seq", required=True)
    parser.add_argument("--output", type=Path, required=True)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weight", type=float, default=0.5)
    weights.add_argument("--regional-weight", action="store_true",
                         help="Weight geometry using the disagreement of left and right image fits")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="Use only this rectangle of the original image")
    args = parser.parse_args()
    if not 0 <= args.weight <= 1:
        parser.error("--weight must be in [0, 1]")
    if args.output.resolve() == args.poses.resolve():
        parser.error("Choose a separate output to preserve the input poses")
    data = np.loadtxt(args.poses, ndmin=2)
    if data.shape[1] != 12 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Expected at least two finite KITTI 3x4 poses")
    images = sorted(args.images.glob("*.png"))
    if [p.name for p in images] != [f"{i:06d}.png" for i in range(len(data))]:
        raise ValueError("Input poses and consecutive zero-based PNG indices must match")
    fx, fy, cx, cy = json.loads(args.intrinsics.read_text())[args.seq]
    if args.crop:
        cx -= args.crop[0]
        cy -= args.crop[1]
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    if not np.isfinite(camera).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid camera intrinsics")
    poses = np.tile(np.eye(4), (len(data), 1, 1))
    poses[:, :3] = data.reshape(-1, 3, 4)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    start = time.perf_counter()
    output, rows = refine(poses, images, camera, args.weight, args.crop, args.regional_weight)
    elapsed = time.perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, output[:, :3].reshape(-1, 12), fmt="%.12g")
    with args.output.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file)
        columns = ["first", "second", "tracks", "inliers", "disagreement_deg", "accepted"]
        if args.regional_weight:
            columns.extend(["regional_disagreement_deg", "geometry_weight"])
        writer.writerow(columns)
        writer.writerows(rows)
    print(f"{sum(row[5] for row in rows)}/{len(rows)} rotations accepted in {elapsed:.2f} s")


if __name__ == "__main__":
    main()
