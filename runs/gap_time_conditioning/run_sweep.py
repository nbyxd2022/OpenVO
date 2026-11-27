"""Probe OpenVO time conditioning on identical long-gap image pairs.

Each physical gap is repeated once per candidate time condition.  The repeated
pairs are packed into one synthetic sequence so the model is loaded only once.
Only the even-numbered relative steps are evaluated; intervening steps merely
connect independent pairs and cannot affect OpenVO's pairwise prediction.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI 3x4 poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def rotation_error_deg(reference, estimate):
    delta = reference.T @ estimate
    cosine = np.clip((np.trace(delta) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", required=True)
parser.add_argument("--source", type=Path, required=True,
                    help="Burst-pattern directory containing rgb, depth, kept_frames.txt, observed timestamps")
parser.add_argument("--truth", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--repo", type=Path, default=Path.home() / "OpenVO")
parser.add_argument("--helpers", type=Path, required=True,
                    help="Directory containing openvo_repro/run_kitti.py")
parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
parser.add_argument("--independent-pair-decoding", action="store_true")
args = parser.parse_args()

sys.path.insert(0, str(args.helpers / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from my_inference_utils import InferenceVO_Util  # noqa: E402

key = "KITTI_X"
source = args.source.resolve()
output = args.output.resolve()
experiment = output / f"KITTI_{args.seq}_identical_pairs"
rgb_root = experiment / "rgb"
depth_root = experiment / "depth"
rgb_dest = rgb_root / "sequences" / args.seq / "image_2"
depth_dest = depth_root / "sequences" / args.seq / "image_2"
for folder in (rgb_dest, depth_dest):
    folder.mkdir(parents=True, exist_ok=True)

kept = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
observed_ns = np.loadtxt(source / "observed/timestamps_ns.txt", dtype=np.int64, ndmin=1)
if kept.shape != observed_ns.shape or np.any(np.diff(observed_ns) <= 0):
    raise ValueError("Retained frames and timestamps must have matching increasing entries")
observed_dt = np.diff(observed_ns) * 1e-9
gap_indexes = np.flatnonzero(observed_dt >= 0.25)
if not len(gap_indexes):
    raise ValueError("No intervals of at least 0.25 s were found")

conditions = [
    ("12hz", 1.0 / 12.0),
    ("10hz", 0.1),
    ("8hz", 0.125),
    ("6hz", 1.0 / 6.0),
    ("5hz", 0.2),
    ("4hz", 0.25),
    ("3hz", 1.0 / 3.0),
    ("observed", None),
]

pair_map = []
image_number = 0
source_roots = {
    "rgb": source / "rgb/sequences" / args.seq / "image_2",
    "depth": source / "depth/sequences" / args.seq / "image_2",
}
dest_roots = {"rgb": rgb_dest, "depth": depth_dest}
intervals = []
for gap_index in gap_indexes:
    frame_a = int(kept[gap_index])
    frame_b = int(kept[gap_index + 1])
    actual_dt = float(observed_dt[gap_index])
    for label, fixed_dt in conditions:
        dt = actual_dt if fixed_dt is None else fixed_dt
        first_image = image_number
        for frame in (frame_a, frame_b):
            for kind in ("rgb", "depth"):
                target = source_roots[kind] / f"{frame:06d}.png"
                if not target.is_file():
                    raise FileNotFoundError(target)
                link = dest_roots[kind] / f"{image_number:06d}.png"
                if link.exists() or link.is_symlink():
                    if link.resolve() != target.resolve():
                        raise ValueError(f"Stale link {link} points to {link.resolve()}")
                else:
                    link.symlink_to(target)
            image_number += 1
        pair_map.append({
            "relative_step_index": first_image,
            "gap_index": int(gap_index),
            "frame_a": frame_a,
            "frame_b": frame_b,
            "condition": label,
            "condition_dt_s": dt,
            "observed_dt_s": actual_dt,
        })
        intervals.append(dt)
        if len(pair_map) != len(gap_indexes) * len(conditions):
            intervals.append(0.1)

if len(intervals) != image_number - 1:
    raise AssertionError("Synthetic timestamp construction failed")
timestamps_s = np.r_[0.0, np.cumsum(intervals)]
timestamp_file = experiment / "timestamps_ns.txt"
np.savetxt(timestamp_file, np.rint(timestamps_s * 1e9).astype(np.int64), fmt="%d")
(experiment / "pair_map.json").write_text(json.dumps(pair_map, indent=2))

intrinsics = json.loads(args.intrinsics.read_text())[args.seq]
scene = {key: [args.seq]}
options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    frame_timestamps_ns={key: {args.seq: str(timestamp_file)}},
    independent_pair_decoding=args.independent_pair_decoding,
)
weights = args.repo / "model_ep-022.pt"
schedule = [(scene, {key: str(rgb_root)}, {key: str(depth_root)},
             {key: {args.seq: intrinsics}})]
variant = "independent" if args.independent_pair_decoding else "published"
prediction_root = experiment / ("prediction_" + variant)
target_dir = prediction_root / key / args.repo.name / weights.stem
target_dir.mkdir(parents=True, exist_ok=True)
worker = InferenceVO_Util(options, str(experiment), str(prediction_root), str(weights), schedule)
worker.runVO(0, 1)

estimate = load_poses(target_dir / f"{args.seq}.txt")
truth = load_poses(args.truth)
if len(estimate) != image_number:
    raise ValueError(f"Expected {image_number} synthetic poses, got {len(estimate)}")
predicted_steps = np.linalg.solve(estimate[:-1], estimate[1:])

rows = []
for pair in pair_map:
    predicted = predicted_steps[pair["relative_step_index"]]
    reference = np.linalg.solve(truth[pair["frame_a"]], truth[pair["frame_b"]])
    vector_error = predicted[:3, 3] - reference[:3, 3]
    ref_norm = float(np.linalg.norm(reference[:3, 3]))
    pred_norm = float(np.linalg.norm(predicted[:3, 3]))
    denom = max(ref_norm * pred_norm, 1e-12)
    direction_cosine = float(np.clip(np.dot(reference[:3, 3], predicted[:3, 3]) / denom, -1.0, 1.0))
    rows.append({
        **pair,
        "translation_error_m": float(np.linalg.norm(vector_error)),
        "translation_reference_m": ref_norm,
        "translation_prediction_m": pred_norm,
        "translation_norm_bias_m": pred_norm - ref_norm,
        "translation_direction_error_deg": float(np.degrees(np.arccos(direction_cosine))),
        "rotation_error_deg": rotation_error_deg(reference[:3, :3], predicted[:3, :3]),
    })

report = {
    "seq": args.seq,
    "gaps": len(gap_indexes),
    "conditions": {},
    "pairs": rows,
}
for label, _ in conditions:
    selected = [row for row in rows if row["condition"] == label]
    errors = np.array([row["translation_error_m"] for row in selected])
    biases = np.array([row["translation_norm_bias_m"] for row in selected])
    directions = np.array([row["translation_direction_error_deg"] for row in selected])
    report["conditions"][label] = {
        "translation_error_mean_m": float(errors.mean()),
        "translation_error_p90_m": float(np.quantile(errors, 0.9)),
        "translation_norm_bias_mean_m": float(biases.mean()),
        "translation_direction_error_mean_deg": float(directions.mean()),
        "best_gap_count": 0,
    }
for gap_index in gap_indexes:
    selected = [row for row in rows if row["gap_index"] == int(gap_index)]
    best = min(selected, key=lambda row: row["translation_error_m"])
    report["conditions"][best["condition"]]["best_gap_count"] += 1

(output / f"{args.seq}_time_sweep_{variant}.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report["conditions"], indent=2))
