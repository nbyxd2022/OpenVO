"""Sweep burst-gap lengths with published and independent OpenVO decoding."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(path)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def save_poses(path, poses):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, poses[:, :3].reshape(-1, 12))


def metrics(estimate, truth, gap):
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    estimated_steps = np.linalg.solve(estimate[:-1], estimate[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    delta = np.linalg.solve(truth_steps, estimated_steps)
    local_error = np.linalg.norm(delta[:, :3, 3], axis=1)
    position_error = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "long_gap_translation_mean_m": float(local_error[gap].mean()),
        "long_gap_translation_p90_m": float(np.quantile(local_error[gap], 0.9)),
        "ATE_m": float(np.sqrt(np.mean(position_error ** 2))),
        "path_m": float(np.linalg.norm(np.diff(estimate[:, :3, 3], axis=0), axis=1).sum()),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", default="04")
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--blocks", type=int, default=18)
parser.add_argument("--rgb", type=Path, required=True)
parser.add_argument("--depth", type=Path, required=True)
parser.add_argument("--times", type=Path, required=True)
parser.add_argument("--truth", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--repo", type=Path, default=Path.home() / "OpenVO")
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
parser.add_argument("--published-only", action="store_true")
parser.add_argument("--max-time-condition-s", type=float)
args = parser.parse_args()

sys.path.insert(0, str(args.helpers / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from my_inference_utils import InferenceVO_Util  # noqa: E402
from refine_gap_translation import refine_gaps  # noqa: E402

key = "KITTI_X"
times = np.loadtxt(args.times, ndmin=1)
truth_all = load_poses(args.truth)
stop = args.start + 15 * args.blocks
frames = np.arange(args.start, stop + 1)
if args.start < 0 or stop >= min(len(times), len(truth_all)):
    raise ValueError("Selected development window is unavailable")
intrinsics = json.loads(args.intrinsics.read_text())[args.seq]
weights = args.repo / "model_ep-022.pt"
options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    independent_pair_decoding=False,
    max_time_condition_s=args.max_time_condition_s,
)
worker = InferenceVO_Util(options, str(args.output), str(args.output), str(weights), [])
report = {"seq": args.seq, "start": args.start,
          "max_time_condition_s": args.max_time_condition_s,
          "source_frames": len(frames), "gap_lengths": {}}

for missing in range(1, 6):
    first = 8 - missing // 2
    removed_offsets = np.arange(first, first + missing)
    relative_frames = frames - args.start
    kept = frames[~np.isin(relative_frames % 15, removed_offsets)]
    gap_frames = np.diff(kept)
    gap = gap_frames > 1
    if int(gap.sum()) != args.blocks or gap_frames[gap][0] != missing + 1:
        raise AssertionError("Unexpected gap construction")
    # InferDataset selects the published KITTI crop from the literal dataset
    # marker in the path, matching the upstream inference convention.
    root = args.output / f"KITTI_{args.seq}_{args.start}_missing_{missing}"
    rgb_root = root / "rgb"
    depth_root = root / "depth"
    if "KITTI" not in str(rgb_root):
        raise AssertionError("KITTI preprocessing requires a KITTI-marked path")
    for kind, source, destination in (
        ("rgb", args.rgb, rgb_root),
        ("depth", args.depth, depth_root),
    ):
        folder = destination / "sequences" / args.seq / "image_2"
        folder.mkdir(parents=True, exist_ok=True)
        for frame in kept:
            target = source / "sequences" / args.seq / "image_2" / f"{frame:06d}.png"
            if not target.is_file():
                raise FileNotFoundError(target)
            link = folder / target.name
            if not link.exists():
                link.symlink_to(target.resolve())
    timestamps_s = times[kept] - times[kept[0]]
    timestamps_ns = np.rint(timestamps_s * 1e9).astype(np.int64)
    timestamp_file = root / "timestamps_ns.txt"
    np.savetxt(timestamp_file, timestamps_ns, fmt="%d")
    np.savetxt(root / "kept_frames.txt", kept, fmt="%d")
    options.frame_timestamps_ns = {key: {args.seq: str(timestamp_file)}}
    schedule = [(
        {key: [args.seq]},
        {key: str(rgb_root)},
        {key: str(depth_root)},
        {key: {args.seq: intrinsics}},
    )]
    entry = {
        "missing_frames_per_gap": missing,
        "gap_frame_stride": missing + 1,
        "gap_duration_s_range": [float(np.diff(timestamps_s)[gap].min()),
                                 float(np.diff(timestamps_s)[gap].max())],
        "retained_frames": len(kept),
        "decoders": {},
    }
    decoder_modes = (("published", False),) if args.published_only else (
        ("published", False), ("independent", True)
    )
    for label, independent in decoder_modes:
        options.independent_pair_decoding = independent
        destination = root / label
        target_dir = destination / key / args.repo.name / weights.stem
        target_dir.mkdir(parents=True, exist_ok=True)
        worker.scheduler = schedule
        worker.save_path = str(destination)
        worker.runVO(0, 1)
        baseline = load_poses(target_dir / f"{args.seq}.txt")
        corrected, diagnostics = refine_gaps(baseline, timestamps_s, 0.1, gap_factor=1.5)
        correction_dir = destination / "correction"
        for name, trajectory in corrected.items():
            save_poses(correction_dir / f"{name}.txt", trajectory)
        truth = truth_all[kept]
        decoder_metrics = {"direct": metrics(baseline, truth, gap)}
        for name, trajectory in corrected.items():
            decoder_metrics[name] = metrics(trajectory, truth, gap)
        decoder_metrics["eligible_gaps"] = len(diagnostics)
        entry["decoders"][label] = decoder_metrics
    report["gap_lengths"][str(missing)] = entry
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({str(missing): entry}, indent=2), flush=True)

print(json.dumps(report, indent=2))
