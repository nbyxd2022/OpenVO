"""Repeated balanced random-gap evaluation for the frozen OpenVO GapGuard."""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    position = np.linalg.norm(estimate[:, :3, 3] - reference[:, :3, 3], axis=1)
    return float(np.sqrt(np.mean(np.square(position))))


def bootstrap_mean_ci(values, rng, repetitions=20000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True)
    means = samples.mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_summary(rows, direct_key, guarded_key, rng):
    direct = np.asarray([row[direct_key] for row in rows])
    guarded = np.asarray([row[guarded_key] for row in rows])
    difference = direct - guarded
    per_mask = []
    for mask_id in sorted({row["mask_id"] for row in rows}):
        selected = [row for row in rows if row["mask_id"] == mask_id]
        per_mask.append(np.mean([
            row[direct_key] - row[guarded_key] for row in selected
        ]))
    tolerance = 1e-12
    return {
        "count": len(rows),
        "direct_mean": float(direct.mean()),
        "guarded_mean": float(guarded.mean()),
        "direct_p90": float(np.quantile(direct, 0.9)),
        "guarded_p90": float(np.quantile(guarded, 0.9)),
        "mean_improvement": float(difference.mean()),
        "relative_mean_improvement": float(difference.mean() / direct.mean()),
        "mask_mean_improvement_95ci": bootstrap_mean_ci(per_mask, rng),
        "improved": int(np.sum(difference > tolerance)),
        "worsened": int(np.sum(difference < -tolerance)),
        "unchanged": int(np.sum(np.abs(difference) <= tolerance)),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", required=True)
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--masks", type=int, default=20)
parser.add_argument("--seed-start", type=int, default=20261127)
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

if args.masks < 2:
    parser.error("At least two masks are required for interval estimation")

sys.path.insert(0, str(args.helpers / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from my_inference_utils import InferenceVO_Util  # noqa: E402
from refine_gap_translation import _rotation_vector, refine_gaps  # noqa: E402

args.output.mkdir(parents=True, exist_ok=True)
key = "KITTI_X"
times = np.loadtxt(args.times, ndmin=1)
truth_all = load_poses(args.truth)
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
)
worker = InferenceVO_Util(options, str(args.output), str(args.output), str(weights), [])

base_missing_counts = np.repeat(np.arange(1, 6), 2)
all_gap_rows = []
mask_reports = []
for mask_id in range(args.masks):
    seed = args.seed_start + mask_id
    rng = np.random.default_rng(seed)
    missing_counts = rng.permutation(base_missing_counts)
    frames = np.arange(args.start, args.start + 151)
    removed = []
    specifications = []
    for block, count_value in enumerate(missing_counts):
        count = int(count_value)
        # Retain two samples before the gap and two after it so the frozen
        # bidirectional short-step bridge is always evaluable.
        offset = int(rng.integers(2, 14 - count))
        block_removed = args.start + 15 * block + np.arange(offset, offset + count)
        removed.extend(block_removed.tolist())
        specifications.append({
            "block": block,
            "missing_frames": count,
            "removed_frames": block_removed.tolist(),
        })
    kept = frames[~np.isin(frames, removed)]
    if len(kept) != 121 or len(removed) != 30:
        raise AssertionError("Every mask must retain 121 of 151 frames")

    mask_root = args.output / f"mask_{mask_id:02d}_seed_{seed}"
    rgb_root = mask_root / "input_rgb"
    depth_root = mask_root / "input_depth"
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

    timestamps_s = times[kept] - times[kept[0]]
    timestamps_ns = np.rint(timestamps_s * 1e9).astype(np.int64)
    timestamp_file = mask_root / "timestamps_ns.txt"
    np.savetxt(timestamp_file, timestamps_ns, fmt="%d")
    np.savetxt(mask_root / "kept_frames.txt", kept, fmt="%d")
    (mask_root / "pattern.json").write_text(json.dumps(specifications, indent=2))
    options.frame_timestamps_ns = {key: {args.seq: str(timestamp_file)}}
    destination = mask_root / "published"
    target_dir = destination / key / args.repo.name / weights.stem
    trajectory_path = target_dir / f"{args.seq}.txt"
    if not trajectory_path.is_file():
        target_dir.mkdir(parents=True, exist_ok=True)
        worker.scheduler = [(
            {key: [args.seq]},
            {key: str(rgb_root)},
            {key: str(depth_root)},
            {key: {args.seq: cameras[args.seq]}},
        )]
        worker.save_path = str(destination)
        worker.runVO(0, 1)

    observed = load_poses(trajectory_path)
    corrected, diagnostics = refine_gaps(observed, timestamps_s, 0.1)
    translation_guard = corrected["gap_guard"]
    pose_guard = corrected["gap_guard_6dof"]
    truth = truth_all[kept]
    truth_steps = np.linalg.solve(truth[:-1], truth[1:])
    variants = {
        "direct": observed,
        "translation": translation_guard,
        "pose": pose_guard,
    }
    step_errors = {}
    for name, poses in variants.items():
        steps = np.linalg.solve(poses[:-1], poses[1:])
        residual = np.linalg.solve(truth_steps, steps)
        step_errors[name] = {
            "translation": np.linalg.norm(residual[:, :3, 3], axis=1),
            "rotation": np.degrees(np.asarray([
                np.linalg.norm(_rotation_vector(matrix))
                for matrix in residual[:, :3, :3]
            ])),
        }
    applied = {int(item[0]): bool(item[-1]) for item in diagnostics}
    gap_indices = np.flatnonzero(np.diff(kept) > 1)
    for gap_index in gap_indices:
        all_gap_rows.append({
            "mask_id": mask_id,
            "seed": seed,
            "start_frame": int(kept[gap_index]),
            "end_frame": int(kept[gap_index + 1]),
            "missing_frames": int(kept[gap_index + 1] - kept[gap_index] - 1),
            "duration_s": float(timestamps_s[gap_index + 1] - timestamps_s[gap_index]),
            "rotation_bridge_applied": int(applied.get(int(gap_index), False)),
            "direct_translation_m": float(step_errors["direct"]["translation"][gap_index]),
            "guarded_translation_m": float(step_errors["pose"]["translation"][gap_index]),
            "direct_rotation_deg": float(step_errors["direct"]["rotation"][gap_index]),
            "guarded_rotation_deg": float(step_errors["pose"]["rotation"][gap_index]),
        })
    mask_reports.append({
        "mask_id": mask_id,
        "seed": seed,
        "rotation_bridge_count": int(sum(item[-1] for item in diagnostics)),
        "ATE_direct_m": ate(observed, truth),
        "ATE_translation_guard_m": ate(translation_guard, truth),
        "ATE_pose_guard_m": ate(pose_guard, truth),
    })
    partial = {
        "sequence": args.seq,
        "start": args.start,
        "completed_masks": len(mask_reports),
        "masks": mask_reports,
    }
    (args.output / "partial_report.json").write_text(json.dumps(partial, indent=2))
    print(f"Completed {args.seq} mask {mask_id + 1}/{args.masks}", flush=True)

with (args.output / "per_gap.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(all_gap_rows[0]))
    writer.writeheader()
    writer.writerows(all_gap_rows)

summary_rng = np.random.default_rng(731993)
eligible_rows = [row for row in all_gap_rows if row["missing_frames"] >= 2]
report = {
    "sequence": args.seq,
    "start": args.start,
    "mask_count": args.masks,
    "seed_range": [args.seed_start, args.seed_start + args.masks - 1],
    "frames_per_mask": 121,
    "gaps_per_mask": 10,
    "translation_trigger_periods": 2.5,
    "rotation_bridge_min_deg": 8.0,
    "all_gaps": {
        "translation": paired_summary(
            all_gap_rows, "direct_translation_m", "guarded_translation_m", summary_rng
        ),
        "rotation": paired_summary(
            all_gap_rows, "direct_rotation_deg", "guarded_rotation_deg", summary_rng
        ),
    },
    "eligible_gaps": {
        "translation": paired_summary(
            eligible_rows, "direct_translation_m", "guarded_translation_m", summary_rng
        ),
        "rotation": paired_summary(
            eligible_rows, "direct_rotation_deg", "guarded_rotation_deg", summary_rng
        ),
    },
    "by_missing_frames": {},
    "ATE": {},
    "masks": mask_reports,
}
for missing in range(1, 6):
    rows = [row for row in all_gap_rows if row["missing_frames"] == missing]
    report["by_missing_frames"][str(missing)] = {
        "translation": paired_summary(
            rows, "direct_translation_m", "guarded_translation_m", summary_rng
        ),
        "rotation": paired_summary(
            rows, "direct_rotation_deg", "guarded_rotation_deg", summary_rng
        ),
    }

for guarded_key, label in (
    ("ATE_translation_guard_m", "translation_guard"),
    ("ATE_pose_guard_m", "pose_guard_6dof"),
):
    direct = np.asarray([item["ATE_direct_m"] for item in mask_reports])
    guarded = np.asarray([item[guarded_key] for item in mask_reports])
    improvement = direct - guarded
    report["ATE"][label] = {
        "direct_mean_m": float(direct.mean()),
        "guarded_mean_m": float(guarded.mean()),
        "direct_p90_m": float(np.quantile(direct, 0.9)),
        "guarded_p90_m": float(np.quantile(guarded, 0.9)),
        "mean_improvement_m": float(improvement.mean()),
        "mean_improvement_95ci_m": bootstrap_mean_ci(improvement, summary_rng),
        "improved_masks": int(np.sum(improvement > 0)),
        "worsened_masks": int(np.sum(improvement < 0)),
    }

(args.output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
