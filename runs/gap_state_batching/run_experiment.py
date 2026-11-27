"""Compare fixed and time-gap-aligned OpenVO recurrent batch boundaries."""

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


def evaluate(estimate, truth, gap):
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    estimate_steps = np.linalg.solve(estimate[:-1], estimate[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    local = np.linalg.norm(residual[:, :3, 3], axis=1)
    position = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "all_step_translation_mean_m": float(local.mean()),
        "long_gap_translation_mean_m": float(local[gap].mean()),
        "long_gap_translation_p90_m": float(np.quantile(local[gap], 0.9)),
        "ATE_m": float(np.sqrt(np.mean(position ** 2))),
        "path_m": float(np.linalg.norm(np.diff(estimate[:, :3, 3], axis=0), axis=1).sum()),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
args = parser.parse_args()

sys.path.insert(0, str(args.work / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from my_inference_utils import InferenceVO_Util  # noqa: E402

key = "KITTI_X"
weights = args.repo / "model_ep-022.pt"
cameras = json.loads(args.intrinsics.read_text())
options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    independent_pair_decoding=False,
    inference_batch_size=16,
    inference_batch_policy="fixed",
    gap_nominal_hz=10.0,
    gap_factor=2.5,
)
worker = InferenceVO_Util(options, str(args.work), str(args.output), str(weights), [])
settings = {"04": (0, 18), "05": (600, 10), "07": (0, 10)}
report = {}
for seq, (start, blocks) in settings.items():
    source = args.work / f"roads_gap_patterns/KITTI_{seq}_{start}_{blocks}/burst"
    frames = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
    timestamps = np.loadtxt(source / "observed/timestamps_ns.txt", dtype=np.int64, ndmin=1)
    gap = np.diff(timestamps) * 1e-9 >= 0.25
    truth = load_poses(args.repo / f"odom-eval/dataset/kitti/gt_poses/{seq}.txt")[frames]
    options.frame_timestamps_ns = {key: {seq: str(source / "observed/timestamps_ns.txt")}}
    schedule = [(
        {key: [seq]},
        {key: str(source / "rgb")},
        {key: str(source / "depth")},
        {key: {seq: cameras[seq]}},
    )]
    entry = {}
    for policy in ("fixed", "gap_end", "gap_start"):
        options.inference_batch_policy = policy
        destination = args.output / seq / policy
        target = destination / key / args.repo.name / weights.stem
        target.mkdir(parents=True, exist_ok=True)
        worker.scheduler = schedule
        worker.save_path = str(destination)
        worker.runVO(0, 1)
        estimate = load_poses(target / f"{seq}.txt")
        entry[policy] = evaluate(estimate, truth, gap)
    report[seq] = entry
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(seq, json.dumps(entry, indent=2), flush=True)

print(json.dumps(report, indent=2))
