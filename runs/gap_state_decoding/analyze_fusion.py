"""Evaluate ground-truth-free consensus rules for long-gap translation candidates."""

import argparse
import json
from pathlib import Path

import numpy as np


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(path)
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def rebuild(first, steps):
    poses = [first]
    for step in steps:
        poses.append(poses[-1] @ step)
    return np.stack(poses)


def medoid(vectors):
    distances = np.linalg.norm(vectors[:, None] - vectors[None, :], axis=2)
    return vectors[np.argmin(distances.sum(axis=1))]


def closest_pair_midpoint(vectors):
    distances = np.linalg.norm(vectors[:, None] - vectors[None, :], axis=2)
    distances += np.eye(len(vectors)) * 1e10
    a, b = np.unravel_index(np.argmin(distances), distances.shape)
    return 0.5 * (vectors[a] + vectors[b])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

settings = {"04": (0, 18), "05": (600, 10), "07": (0, 10)}
report = {}
for seq, (start, blocks) in settings.items():
    source = args.work / f"roads_gap_patterns/KITTI_{seq}_{start}_{blocks}/burst"
    published = load_poses(source / f"observed/KITTI_X/OpenVO/model_ep-022/{seq}.txt")
    published_kinematic = load_poses(args.work / f"gap_motion_ablations/{seq}_burst/two_sided.txt")
    independent_root = args.work / f"gap_state_decoding/results/{seq}"
    independent = load_poses(independent_root / f"KITTI_X/OpenVO/model_ep-022/{seq}.txt")
    independent_kinematic = load_poses(independent_root / "correction/two_sided.txt")
    frames = np.loadtxt(source / "kept_frames.txt", dtype=int, ndmin=1)
    truth_all = load_poses(args.repo / f"odom-eval/dataset/kitti/gt_poses/{seq}.txt")
    truth = truth_all[frames]
    truth = np.linalg.solve(truth[0], truth)
    reference_steps = np.linalg.solve(truth[:-1], truth[1:])
    gap = np.diff(frames) > 1

    trajectories = {
        "published_direct": published,
        "published_kinematic": published_kinematic,
        "independent_direct": independent,
        "independent_kinematic": independent_kinematic,
    }
    steps = {name: np.linalg.solve(value[:-1], value[1:])
             for name, value in trajectories.items()}
    base_steps = steps["published_direct"].copy()
    candidates = []
    for i in range(len(base_steps)):
        rotation_map = published[i, :3, :3].T @ independent[i, :3, :3]
        candidates.append(np.stack([
            steps["published_direct"][i, :3, 3],
            rotation_map @ steps["independent_direct"][i, :3, 3],
            steps["published_kinematic"][i, :3, 3],
            rotation_map @ steps["independent_kinematic"][i, :3, 3],
        ]))
    candidates = np.stack(candidates)

    rules = {
        "published_direct": lambda c: c[0],
        "independent_direct": lambda c: c[1],
        "published_kinematic": lambda c: c[2],
        "independent_kinematic": lambda c: c[3],
        "direct_mean": lambda c: c[:2].mean(axis=0),
        "kinematic_mean": lambda c: c[2:].mean(axis=0),
        "all_mean": lambda c: c.mean(axis=0),
        "component_median": lambda c: np.median(c, axis=0),
        "medoid": medoid,
        "closest_pair_midpoint": closest_pair_midpoint,
        "pair_spread_selector": lambda c: (
            c[:2].mean(axis=0)
            if np.linalg.norm(c[0] - c[1]) <= np.linalg.norm(c[2] - c[3])
            else c[2:].mean(axis=0)
        ),
        "decoder_consistency_selector": lambda c: (
            0.5 * (c[0] + c[2])
            if np.linalg.norm(c[0] - c[2]) <= np.linalg.norm(c[1] - c[3])
            else 0.5 * (c[1] + c[3])
        ),
    }
    seq_report = {"gaps": int(gap.sum()), "models": {}}
    for name, rule in rules.items():
        hybrid_steps = base_steps.copy()
        for i in np.flatnonzero(gap):
            hybrid_steps[i, :3, 3] = rule(candidates[i])
        estimate = rebuild(published[0], hybrid_steps)
        estimate = np.linalg.solve(estimate[0], estimate)
        relative_error = np.linalg.solve(reference_steps, hybrid_steps)
        translation_error = np.linalg.norm(relative_error[:, :3, 3], axis=1)
        position_error = np.linalg.norm(estimate[:, :3, 3] - truth[:, :3, 3], axis=1)
        seq_report["models"][name] = {
            "long_gap_translation_mean_m": float(translation_error[gap].mean()),
            "long_gap_translation_p90_m": float(np.quantile(translation_error[gap], 0.9)),
            "ATE_m": float(np.sqrt(np.mean(position_error ** 2))),
        }

    oracle_steps = base_steps.copy()
    oracle_counts = [0, 0, 0, 0]
    for i in np.flatnonzero(gap):
        errors = np.linalg.norm(candidates[i] - reference_steps[i, :3, 3], axis=1)
        choice = int(np.argmin(errors))
        oracle_counts[choice] += 1
        oracle_steps[i, :3, 3] = candidates[i, choice]
    oracle = rebuild(published[0], oracle_steps)
    oracle = np.linalg.solve(oracle[0], oracle)
    oracle_rel = np.linalg.solve(reference_steps, oracle_steps)
    oracle_err = np.linalg.norm(oracle_rel[:, :3, 3], axis=1)
    oracle_position = np.linalg.norm(oracle[:, :3, 3] - truth[:, :3, 3], axis=1)
    seq_report["oracle_candidate"] = {
        "long_gap_translation_mean_m": float(oracle_err[gap].mean()),
        "ATE_m": float(np.sqrt(np.mean(oracle_position ** 2))),
        "choice_counts": dict(zip([
            "published_direct", "independent_direct",
            "published_kinematic", "independent_kinematic",
        ], oracle_counts)),
    }
    report[seq] = seq_report

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
