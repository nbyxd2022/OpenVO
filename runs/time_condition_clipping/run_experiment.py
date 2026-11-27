"""Decouple OpenVO time conditioning from observed-time displacement scaling."""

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


def rotation_errors(reference, estimate):
    delta = np.einsum("nij,njk->nik", reference.transpose(0, 2, 1), estimate)
    cosine = np.clip((np.trace(delta, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def evaluate(estimate, truth, gap):
    estimate = np.linalg.solve(estimate[0], estimate)
    truth = np.linalg.solve(truth[0], truth)
    estimate_steps = np.linalg.solve(estimate[:-1], estimate[1:])
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(truth_steps, estimate_steps)
    translation = np.linalg.norm(residual[:, :3, 3], axis=1)
    rotation = rotation_errors(truth_steps[:, :3, :3], estimate_steps[:, :3, :3])
    position = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "long_gap_translation_mean_m": float(translation[gap].mean()),
        "long_gap_translation_p90_m": float(np.quantile(translation[gap], 0.9)),
        "long_gap_rotation_mean_deg": float(rotation[gap].mean()),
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
from refine_gap_translation import refine_gaps  # noqa: E402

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
    max_time_condition_s=None,
)
worker = InferenceVO_Util(options, str(args.work), str(args.output), str(weights), [])
settings = {"04": (0, 18), "05": (600, 10), "07": (0, 10)}
conditions = {
    "observed": None,
    "clip_250ms": 0.25,
    "clip_167ms": 1.0 / 6.0,
    "clip_100ms": 0.1,
}
report = {
    "description": "Time embedding is clipped while velocity-to-displacement scaling uses observed dt",
    "conditions": conditions,
    "sequences": {},
}
for seq, (start, blocks) in settings.items():
    source = args.work / f"roads_gap_patterns/KITTI_{seq}_{start}_{blocks}/burst"
    frames = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
    timestamp = np.loadtxt(source / "observed/timestamps_ns.txt", dtype=np.int64, ndmin=1)
    time_s = (timestamp - timestamp[0]) * 1e-9
    gap = np.diff(time_s) >= 0.25
    truth = load_poses(args.repo / f"odom-eval/dataset/kitti/gt_poses/{seq}.txt")[frames]
    options.frame_timestamps_ns = {key: {seq: str(source / "observed/timestamps_ns.txt")}}
    schedule = [(
        {key: [seq]},
        {key: str(source / "rgb")},
        {key: str(source / "depth")},
        {key: {seq: cameras[seq]}},
    )]
    sequence_report = {}
    for label, maximum in conditions.items():
        options.max_time_condition_s = maximum
        destination = args.output / seq / label
        target = destination / key / args.repo.name / weights.stem
        target.mkdir(parents=True, exist_ok=True)
        worker.scheduler = schedule
        worker.save_path = str(destination)
        worker.runVO(0, 1)
        estimate = load_poses(target / f"{seq}.txt")
        corrected = refine_gaps(estimate, time_s, 0.1)[0]["gap_guard"]
        sequence_report[label] = {
            "direct": evaluate(estimate, truth, gap),
            "gap_guard": evaluate(corrected, truth, gap),
        }
    report["sequences"][seq] = sequence_report
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(seq, json.dumps(sequence_report, indent=2), flush=True)

print(json.dumps(report, indent=2))
