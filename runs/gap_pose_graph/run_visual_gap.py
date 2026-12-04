"""Apply experimental visual residuals to an already bridged KITTI trajectory."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.refine_visual_gap import refine_visual_trajectory


def load_observations(manifest_path, timestamps_ns):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "openvo.visual_gap.v1":
        raise ValueError("Unsupported observation manifest schema")
    observations, hashes = {}, {}
    for row in manifest["observations"]:
        i = row["gap_index"]
        if not isinstance(i, int) or not 1 <= i < len(timestamps_ns) - 2 or i in observations:
            raise ValueError("Duplicate or out-of-range gap index")
        path = manifest_path.parent / row["path"]
        with np.load(path, allow_pickle=False) as cache:
            if not np.array_equal(cache["timestamps_ns"], timestamps_ns[i - 1:i + 3]):
                raise ValueError(f"Stale observation timestamps: {path}")
            observations[i] = {key: cache[key].copy() for key in (
                "source_uv", "previous_uv", "target_uv", "next_uv", "depth_source_m", "K", "image_size_hw",
            )}
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return observations, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True, help="Simple SE(3) or full V2 output; NOT raw OpenVO")
    parser.add_argument("--timestamps-ns", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--nominal-hz", type=float, default=10.)
    parser.add_argument("--mode", choices=("joint", "rotation_only", "length_only"), default="joint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not np.isfinite(args.nominal_hz) or args.nominal_hz <= 0:
        parser.error("Use a new output directory and finite positive nominal-hz")
    values = np.loadtxt(args.poses, ndmin=2)
    if values.shape[1] != 12:
        raise ValueError("Expected KITTI 3x4 poses")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    ns = np.loadtxt(args.timestamps_ns, dtype=np.int64, ndmin=1)
    if len(ns) != len(poses) or len(ns) < 2:
        raise ValueError("Expected one timestamp per pose")
    obs, hashes = load_observations(args.observations, ns)
    times = (ns - ns[0]) * 1e-9
    gaps = set(np.flatnonzero(np.diff(times) >= 1.5 / args.nominal_hz))
    if set(obs) - gaps:
        raise ValueError("Observation cache contains non-gap intervals")
    output, rows = refine_visual_trajectory(poses, times, 1. / args.nominal_hz, obs, mode=args.mode)
    args.output.mkdir(parents=True)
    np.savetxt(args.output / "refined.txt", output[:, :3].reshape(-1, 12))
    hashes.update({str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.poses, args.timestamps_ns, args.observations)})
    report = {"method": "experimental four-frame visual gap residual", "training": False,
              "ground_truth_used": False, "lookahead_retained_steps": 1,
              "gap_count": len(rows), "accepted_count": sum(row["accepted"] for row in rows),
              "nominal_hz": args.nominal_hz, "mode": args.mode, "source_sha256": hashes, "gaps": rows}
    (args.output / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({key: report[key] for key in ("gap_count", "accepted_count")}))


if __name__ == "__main__":
    main()
