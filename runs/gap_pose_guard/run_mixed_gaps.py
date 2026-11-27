"""Run a balanced, irregular mixed-gap OpenVO experiment on one KITTI window."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def save_poses(path, poses):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, poses[:, :3].reshape(-1, 12))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", required=True)
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--rgb", type=Path, required=True)
parser.add_argument("--depth", type=Path, required=True)
parser.add_argument("--times", type=Path, required=True)
parser.add_argument("--truth", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
args = parser.parse_args()

sys.path.insert(0, str(args.helpers / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from my_inference_utils import InferenceVO_Util  # noqa: E402
from refine_gap_translation import _rotation_vector, refine_gaps  # noqa: E402

# Ten 15-frame blocks contain two gaps of every missing-frame length.  Starts
# vary within each block, so duration and spatial location both change.  This
# literal protocol is independent of model output and remains exactly replayable.
missing_counts = [1, 4, 2, 5, 3, 1, 5, 2, 4, 3]
missing_starts = [7, 5, 9, 4, 8, 5, 7, 4, 8, 5]
blocks = len(missing_counts)
frames = np.arange(args.start, args.start + 15 * blocks + 1)
removed = []
gap_specs = []
for block, (count, offset) in enumerate(zip(missing_counts, missing_starts)):
    if offset <= 0 or offset + count >= 14:
        raise AssertionError("Every synthetic gap must retain short neighbors")
    block_removed = args.start + 15 * block + np.arange(offset, offset + count)
    removed.extend(block_removed.tolist())
    gap_specs.append({
        "block": block,
        "missing_frames": count,
        "removed_frames": block_removed.tolist(),
    })
kept = frames[~np.isin(frames, removed)]
if len(kept) != 121 or len(removed) != 30:
    raise AssertionError("The balanced protocol must retain 121 of 151 frames")

key = "KITTI_X"
rgb_root = args.output / "input_rgb"
depth_root = args.output / "input_depth"
for kind, source, destination in (
    ("rgb", args.rgb, rgb_root),
    ("depth", args.depth, depth_root),
):
    folder = destination / "sequences" / args.seq / "image_2"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in kept:
        target = source / "sequences" / args.seq / "image_2" / f"{frame:06d}.png"
        if not target.is_file():
            raise FileNotFoundError(f"Missing {kind}: {target}")
        link = folder / target.name
        if not link.exists():
            link.symlink_to(target.resolve())

times = np.loadtxt(args.times, ndmin=1)
timestamps_s = times[kept] - times[kept[0]]
timestamps_ns = np.rint(timestamps_s * 1e9).astype(np.int64)
timestamp_file = args.output / "timestamps_ns.txt"
np.savetxt(timestamp_file, timestamps_ns, fmt="%d")
np.savetxt(args.output / "kept_frames.txt", kept, fmt="%d")
(args.output / "pattern.json").write_text(json.dumps(gap_specs, indent=2))

cameras = json.loads(args.intrinsics.read_text())
weights = args.repo / "model_ep-022.pt"
options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    independent_pair_decoding=False,
    max_time_condition_s=None,
    frame_timestamps_ns={key: {args.seq: str(timestamp_file)}},
)
worker = InferenceVO_Util(options, str(args.output), str(args.output), str(weights), [])
worker.scheduler = [(
    {key: [args.seq]},
    {key: str(rgb_root)},
    {key: str(depth_root)},
    {key: {args.seq: cameras[args.seq]}},
)]
destination = args.output / "published"
target_dir = destination / key / args.repo.name / weights.stem
target_dir.mkdir(parents=True, exist_ok=True)
worker.save_path = str(destination)
worker.runVO(0, 1)

observed = load_poses(target_dir / f"{args.seq}.txt")
corrected, diagnostics = refine_gaps(observed, timestamps_s, 0.1)
for name, trajectory in corrected.items():
    save_poses(args.output / "correction" / f"{name}.txt", trajectory)

truth = load_poses(args.truth)[kept]
truth_steps = np.linalg.solve(truth[:-1], truth[1:])
gap_stride = np.diff(kept)
gap = gap_stride > 1


def metrics(estimate, mask):
    estimate_steps = np.linalg.solve(estimate[:-1], estimate[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)[mask]
    rotation = np.degrees(np.asarray([
        np.linalg.norm(_rotation_vector(matrix)) for matrix in residual[:, :3, :3]
    ]))[mask]
    estimate_aligned = np.linalg.solve(estimate[0], estimate)
    truth_aligned = np.linalg.solve(truth[0], truth)
    position = np.linalg.norm(
        estimate_aligned[:, :3, 3] - truth_aligned[:, :3, 3], axis=1
    )
    return {
        "count": int(mask.sum()),
        "translation_mean_m": float(translation.mean()),
        "translation_p90_m": float(np.quantile(translation, 0.9)),
        "rotation_mean_deg": float(rotation.mean()),
        "rotation_p90_deg": float(np.quantile(rotation, 0.9)),
        "ATE_m": float(np.sqrt(np.mean(np.square(position)))),
    }


report = {
    "sequence": args.seq,
    "start": args.start,
    "retained_frames": len(kept),
    "removed_frames": len(removed),
    "translation_trigger_periods": 2.5,
    "rotation_bridge_min_deg": 8.0,
    "rotation_bridge_count": int(sum(item[-1] for item in diagnostics)),
    "all_gaps": {},
    "by_missing_frames": {},
}
variants = {
    "observed_openvo": observed,
    "translation_guard": corrected["gap_guard"],
    "pose_guard_6dof": corrected["gap_guard_6dof"],
}
for name, trajectory in variants.items():
    report["all_gaps"][name] = metrics(trajectory, gap)
for missing in range(1, 6):
    mask = gap_stride == missing + 1
    report["by_missing_frames"][str(missing)] = {
        name: metrics(trajectory, mask) for name, trajectory in variants.items()
    }

(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
