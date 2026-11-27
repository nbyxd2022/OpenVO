"""Evaluate monocular depth PnP and translation fallback on an OpenVO sequence."""

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from refine_rotation import load_image, track_points


def pnp_transform(first, second, depth, camera):
    points, matched = track_points(first, second)
    u, v = np.rint(points).astype(np.int32).T
    z = depth[v, u]
    valid = (z >= 0.35) & (z <= 30.0)
    count = int(valid.sum())
    if count < 40:
        return None, count, 0

    rays = np.linalg.solve(camera, np.c_[points[valid], np.ones(count)].T).T
    xyz = rays * z[valid, None]
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz, matched[valid], camera, None, iterationsCount=150,
        reprojectionError=1.0, flags=cv2.SOLVEPNP_EPNP,
    )
    support = len(inliers) if inliers is not None else 0
    if not success or support < max(35, 0.5 * count):
        return None, count, support

    # PnP maps 3D points from the first camera into the second.
    rotation = cv2.Rodrigues(rvec)[0].T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -(rotation @ tvec[:, 0])
    return transform, count, support


def run(poses, images, depths, camera, depth_units, max_keyframe_gap=3):
    paths = {
        label: [poses[0].copy()]
        for label in ("pnp_hold", "pnp_translation_openvo_fallback", "pnp_translation_scaled_fallback")
    }
    keyframe_path = [poses[0].copy()]
    keyframe_index = 0
    recent_frames = deque(maxlen=max_keyframe_gap)
    rows = []
    recent_scales = deque(maxlen=9)
    first = load_image(images[0], None)
    for i, (image_path, depth_path) in enumerate(zip(images[1:], depths)):
        second = load_image(image_path, None)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.shape != first.shape:
            raise ValueError(f"Expected a uint16 depth map matching the image at {depth_path}")
        if first.shape != second.shape:
            raise ValueError(f"Image dimensions changed at {image_path}")
        depth_m = depth / depth_units
        geometry, points, inliers = pnp_transform(first, second, depth_m, camera)
        recent_frames.append((first, depth_m))
        first = second
        network = np.linalg.solve(poses[i], poses[i + 1])
        displacement = np.linalg.norm(network[:3, 3])
        mixed = network.copy()
        scaled = network.copy()
        if geometry is None:
            geometry_only = np.eye(4)
            fallback_scale = float(np.median(recent_scales)) if len(recent_scales) >= 3 else 1.0
            scaled[:3, 3] *= fallback_scale
            geometry_m = None
        else:
            geometry_only = geometry
            mixed[:3, 3] = geometry[:3, 3]
            scaled[:3, 3] = geometry[:3, 3]
            geometry_m = np.linalg.norm(geometry[:3, 3])
            if displacement >= 0.05:
                recent_scales.append(geometry_m / displacement)
            fallback_scale = None
        for sequence, step in zip(paths.values(), (geometry_only, mixed, scaled)):
            sequence.append(sequence[-1] @ step)
        gap = i + 1 - keyframe_index
        from_keyframe = geometry
        if gap > 1:
            anchor_image, anchor_depth = recent_frames[-gap]
            from_keyframe, _, _ = pnp_transform(anchor_image, second, anchor_depth, camera)
        used_gap = 0
        if from_keyframe is not None:
            keyframe_pose = keyframe_path[keyframe_index] @ from_keyframe
            used_gap = gap
        elif geometry is not None:
            keyframe_pose = keyframe_path[-1] @ geometry
            used_gap = 1
        else:
            keyframe_pose = keyframe_path[-1]
        keyframe_path.append(keyframe_pose)
        if used_gap or gap == max_keyframe_gap:
            keyframe_index = i + 1
        rows.append((i, i + 1, points, inliers, displacement, geometry_m, fallback_scale, used_gap))
    paths["pnp_keyframe_hold"] = keyframe_path
    return paths, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--depths", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--seq", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
    parser.add_argument("--max-keyframe-gap", type=int, default=3)
    args = parser.parse_args()
    if not np.isfinite(args.depth_units_per_meter) or args.depth_units_per_meter <= 0:
        parser.error("Depth units per meter must be finite and positive")
    if args.max_keyframe_gap < 1:
        parser.error("Maximum keyframe gap must be positive")
    data = np.loadtxt(args.poses, ndmin=2)
    if data.shape[1] != 12 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("Expected at least two finite KITTI 3x4 poses")
    names = [f"{i:06d}.png" for i in range(len(data))]
    images = sorted(args.images.glob("*.png"))
    depths = sorted(args.depths.glob("*.png"))
    if [path.name for path in images] != names or [path.name for path in depths] != names:
        raise ValueError("Image and depth filenames must match the zero-based pose indices")
    fx, fy, cx, cy = json.loads(args.intrinsics.read_text())[args.seq]
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    if not np.isfinite(camera).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid camera intrinsics")
    poses = np.tile(np.eye(4), (len(data), 1, 1))
    poses[:, :3] = data.reshape(-1, 3, 4)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    start = time.perf_counter()
    paths, rows = run(
        poses, images, depths, camera, args.depth_units_per_meter, args.max_keyframe_gap
    )
    elapsed = time.perf_counter() - start
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, path in paths.items():
        np.savetxt(args.output_dir / f"{label}.txt", np.stack(path)[:, :3].reshape(-1, 12))
    with (args.output_dir / "steps.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["first", "second", "points", "inliers", "openvo_m", "pnp_m",
                         "fallback_scale", "keyframe_gap"])
        writer.writerows(rows)
    accepted = sum(row[5] is not None for row in rows)
    print(f"PnP passed on {accepted}/{len(rows)} frame pairs in {elapsed:.2f} s")


if __name__ == "__main__":
    main()
