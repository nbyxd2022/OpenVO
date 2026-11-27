"""Measure OpenVO translation sensitivity to DataLoader batch boundaries."""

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


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", default="05")
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--truth", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--repo", type=Path, default=Path.home() / "OpenVO")
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
args = parser.parse_args()

sys.path.insert(0, str(args.helpers / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from my_inference_utils import InferenceVO_Util  # noqa: E402

key = "KITTI_X"
source = args.source.resolve()
frames = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
timestamps = np.loadtxt(source / "observed/timestamps_ns.txt", dtype=np.int64, ndmin=1)
gap = np.diff(timestamps) * 1e-9 >= 0.25
truth = load_poses(args.truth)[frames]
truth = np.linalg.solve(truth[0], truth)
truth_steps = np.linalg.solve(truth[:-1], truth[1:])
intrinsics = json.loads(args.intrinsics.read_text())[args.seq]
weights = args.repo / "model_ep-022.pt"
options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    frame_timestamps_ns={key: {args.seq: str(source / "observed/timestamps_ns.txt")}},
    independent_pair_decoding=False,
    inference_batch_size=16,
)
schedule = [(
    {key: [args.seq]},
    {key: str(source / "rgb")},
    {key: str(source / "depth")},
    {key: {args.seq: intrinsics}},
)]
worker = InferenceVO_Util(options, str(source), str(args.output), str(weights), schedule)
report = {"seq": args.seq, "frames": len(frames), "long_gaps": int(gap.sum()), "batch_sizes": {}}
step_translations = {}
for batch_size in (1, 2, 4, 8, 16):
    options.inference_batch_size = batch_size
    destination = args.output / f"batch_{batch_size}"
    target = destination / key / args.repo.name / weights.stem
    target.mkdir(parents=True, exist_ok=True)
    worker.save_path = str(destination)
    worker.scheduler = schedule
    worker.runVO(0, 1)
    estimate = load_poses(target / f"{args.seq}.txt")
    estimate = np.linalg.solve(estimate[0], estimate)
    steps = np.linalg.solve(estimate[:-1], estimate[1:])
    step_translations[str(batch_size)] = steps[:, :3, 3].tolist()
    delta = np.linalg.solve(truth_steps, steps)
    local_error = np.linalg.norm(delta[:, :3, 3], axis=1)
    position_error = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    report["batch_sizes"][str(batch_size)] = {
        "all_step_translation_mean_m": float(local_error.mean()),
        "long_gap_translation_mean_m": float(local_error[gap].mean()),
        "ATE_m": float(np.sqrt(np.mean(position_error ** 2))),
        "path_m": float(np.linalg.norm(np.diff(estimate[:, :3, 3], axis=0), axis=1).sum()),
    }

translations = np.stack([np.asarray(step_translations[str(size)])
                         for size in (1, 2, 4, 8, 16)])
center = translations.mean(axis=0)
spread = np.sqrt(np.mean(np.sum((translations - center) ** 2, axis=2), axis=0))
report["cross_batch_translation_spread"] = {
    "all_step_mean_m": float(spread.mean()),
    "all_step_p90_m": float(np.quantile(spread, 0.9)),
    "long_gap_mean_m": float(spread[gap].mean()),
    "long_gap_p90_m": float(np.quantile(spread[gap], 0.9)),
}
(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
