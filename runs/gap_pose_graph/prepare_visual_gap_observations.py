"""Extract four-frame LK tracks on existing images/depth, without neural inference.

Requires OpenCV in the execution environment. No installation is performed.
Images must already be undistorted, equal size, and use the supplied K.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def four_frame_tracks(images, camera, cv2):
    a, b, c, d = images
    points = cv2.goodFeaturesToTrack(b, maxCorners=1600, qualityLevel=.01, minDistance=8, blockSize=7)
    empty = np.empty((0, 2))
    if points is None:
        return empty, empty, empty, empty
    options = dict(winSize=(31, 31), maxLevel=4,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01))

    def track(first, second, source):
        target, status, _ = cv2.calcOpticalFlowPyrLK(first, second, source, None, **options)
        if target is None:
            return source.copy(), np.zeros(len(source), dtype=bool)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(second, first, target, None, **options)
        if back is None:
            return target, np.zeros(len(source), dtype=bool)
        good = status.ravel().astype(bool) & reverse.ravel().astype(bool)
        good &= np.linalg.norm(source.reshape(-1, 2) - back.reshape(-1, 2), axis=1) <= 1.5
        xy = target.reshape(-1, 2)
        good &= np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy < np.array(second.shape[::-1]))).all(axis=1)
        return target, good

    pa, valid_a = track(b, a, points)
    pc, valid_c = track(b, c, points)
    valid = valid_a & valid_c
    points, pa, pc = points[valid], pa[valid], pc[valid]
    if len(points) < 8:
        return empty, empty, empty, empty
    pd, valid_d = track(c, d, pc)
    points, pa, pc, pd = [x[valid_d].reshape(-1, 2) for x in (points, pa, pc, pd)]
    if len(points) < 8:
        return empty, empty, empty, empty
    cv2.setRNGSeed(0)
    essential, mask = cv2.findEssentialMat(points, pc, camera, method=cv2.RANSAC, prob=.999, threshold=1.)
    if essential is None or mask is None:
        return empty, empty, empty, empty
    keep = mask.ravel().astype(bool)
    return points[keep], pa[keep], pc[keep], pd[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Retained original frame IDs")
    parser.add_argument("--timestamps-ns", type=Path, required=True)
    parser.add_argument("--rgb-dir", type=Path, required=True, help="Contains six-digit PNG frame filenames")
    parser.add_argument("--depth-dir", type=Path, required=True, help="Contains same-name depth images")
    parser.add_argument("--camera-matrix", type=Path, required=True, help="3x3 text matrix at the image resolution")
    parser.add_argument("--depth-units-per-meter", type=float, required=True, help="Explicit units for z-depth; no guessed scale")
    parser.add_argument("--nominal-hz", type=float, default=10.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    for value in (args.nominal_hz, args.depth_units_per_meter):
        if not np.isfinite(value) or value <= 0:
            parser.error("Rate and depth units must be finite and positive")
    try:
        import cv2
    except ImportError:
        parser.error("OpenCV is unavailable; run this exporter in the existing server environment with cv2")
    frames = np.loadtxt(args.frames, dtype=int, ndmin=1)
    ns = np.loadtxt(args.timestamps_ns, dtype=np.int64, ndmin=1)
    camera = np.loadtxt(args.camera_matrix)
    if len(frames) != len(ns) or len(frames) < 4 or np.any(np.diff(frames) <= 0) or np.any(np.diff(ns) <= 0):
        raise ValueError("Frames/timestamps must be aligned and strictly increasing")
    if camera.shape != (3, 3) or not np.isfinite(camera).all() or camera[0, 0] <= 0 or camera[1, 1] <= 0 or not np.allclose(camera[2], [0, 0, 1]):
        raise ValueError("Expected a finite pinhole K matrix")
    dt = np.diff(ns) * 1e-9
    gaps = np.flatnonzero(dt >= 1.5 / args.nominal_hz)
    args.output.mkdir(parents=True)
    observations, skipped, hashes = [], [], {}
    for i in gaps:
        if i == 0 or i + 1 == len(dt) or max(dt[i - 1], dt[i + 1]) > 1.5 / args.nominal_hz:
            skipped.append({"gap_index": int(i), "reason": "unsupported_neighbors"})
            continue
        paths = [args.rgb_dir / f"{frame:06d}.png" for frame in frames[i - 1:i + 3]]
        images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
        if any(image is None for image in images) or any(image.shape != images[0].shape for image in images):
            raise ValueError(f"Missing or inconsistent image shape at gap {i}")
        depth_path = args.depth_dir / f"{frames[i]:06d}.png"
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.shape != images[1].shape:
            raise ValueError(f"Invalid source z-depth: {depth_path}")
        source, previous, target, following = four_frame_tracks(images, camera, cv2)
        ix = np.rint(source).astype(int)
        ix[:, 0] = np.clip(ix[:, 0], 0, depth.shape[1] - 1)
        ix[:, 1] = np.clip(ix[:, 1], 0, depth.shape[0] - 1)
        depths_m = depth[ix[:, 1], ix[:, 0]].astype(float) / args.depth_units_per_meter
        name = f"gap_{i:06d}.npz"
        np.savez_compressed(args.output / name, source_uv=source, previous_uv=previous,
                            target_uv=target, next_uv=following, depth_source_m=depths_m,
                            K=camera, image_size_hw=np.array(images[1].shape),
                            timestamps_ns=ns[i - 1:i + 3], frame_ids=frames[i - 1:i + 3])
        observations.append({"gap_index": int(i), "path": name, "tracks": len(source)})
        for path in paths + [depth_path]:
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (args.frames, args.timestamps_ns, args.camera_matrix):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"schema": "openvo.visual_gap.v1", "observations": observations, "skipped": skipped,
                "source_sha256": hashes, "depth_units_per_meter": args.depth_units_per_meter,
                "opencv_version": cv2.__version__, "nominal_hz": args.nominal_hz}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"gaps": len(gaps), "exported": len(observations), "unsupported": len(skipped)}))


if __name__ == "__main__":
    main()
