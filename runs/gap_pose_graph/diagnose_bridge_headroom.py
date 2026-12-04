"""CPU-only error attribution relative to the simple persistent SE(3) bridge.

Oracle interventions use ground truth and are diagnostics, NEVER inference.
Defaults to six archived development windows; --condition-trajectories uses
server exports and their matching validation timestamps/edge caches.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "odom-eval"))
from kitti_odometry import KittiEvalOdom
from src.refine_gap_translation import _rotation_vector, _se3_exp, _se3_log
from src.refine_tgsc_vo import refine_persistent_gap_bridge, refine_tgsc_vo
from src.full_dropout_analysis import extract_metric_cubes, hierarchical_paired_summary


def load_poses(path):
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 12 or not np.isfinite(data).all() or len(data) < 3:
        raise ValueError(f"Invalid KITTI trajectory: {path}")
    poses = np.tile(np.eye(4), (len(data), 1, 1))
    poses[:, :3] = data.reshape(-1, 3, 4)
    return poses


def accumulate(steps, origin):
    result = [origin.copy()]
    for step in steps:
        result.append(result[-1] @ step)
    return np.asarray(result)


def motion_controls(poses, time_s, bridge, diagnostics):
    """Stronger kinematic baselines, not claimed as new visual information.

    The twist control assumes neighboring body velocities are comparable
    (vehicle-mounted camera); it is exact for constant body twist. Both controls
    keep V2's 8-degree rotation threshold and one-retained-step lookahead.
    """
    steps = np.linalg.solve(poses[:-1], poses[1:])
    bridged_steps = np.linalg.solve(bridge[:-1], bridge[1:])
    weighted, twist = bridged_steps.copy(), bridged_steps.copy()
    dt = np.diff(time_s)
    for row in diagnostics:
        i = int(row[0])
        # Velocities are averaged over intervals, hence observed at midpoints.
        after_weight = (dt[i - 1] + dt[i]) / (dt[i - 1] + 2 * dt[i] + dt[i + 1])
        before = steps[i - 1, :3, :3].T @ steps[i - 1, :3, 3] / dt[i - 1]
        after = steps[i, :3, :3] @ steps[i + 1, :3, 3] / dt[i + 1]
        weighted[i, :3, 3] = dt[i] * ((1 - after_weight) * before + after_weight * after)
        velocity = ((1 - after_weight) * _se3_log(steps[i - 1]) / dt[i - 1]
                    + after_weight * _se3_log(steps[i + 1]) / dt[i + 1])
        forecast = _se3_exp(dt[i] * velocity)
        twist[i, :3, 3] = forecast[:3, 3]
        # Start from the original rotation so the control's own threshold is used.
        twist[i, :3, :3] = steps[i, :3, :3]
        if np.degrees(np.linalg.norm(velocity[3:] * dt[i])) > 8.0:
            twist[i, :3, :3] = forecast[:3, :3]
    return {"motion_time_weighted": accumulate(weighted, poses[0]),
            "motion_constant_twist": accumulate(twist, poses[0])}


def interventions(estimate, truth, gap_mask, eligible_mask):
    """Replace one component at a time, keeping all other relative steps fixed."""
    steps = np.linalg.solve(estimate[:-1], estimate[1:])
    target = np.linalg.solve(truth[:-1], truth[1:])
    result = {}
    for scope, mask in (("gap", gap_mask), ("eligible_gap", eligible_mask),
                        ("regular", ~gap_mask)):
        for component in ("rotation", "translation", "direction", "magnitude", "se3"):
            edited = steps.copy()
            if component in ("rotation", "se3"):
                edited[mask, :3, :3] = target[mask, :3, :3]
            if component in ("translation", "se3"):
                edited[mask, :3, 3] = target[mask, :3, 3]
            if component == "direction":
                norm = np.linalg.norm(target[:, :3, 3], axis=1)
                usable = mask & (norm > 1e-9)
                edited[usable, :3, 3] = target[usable, :3, 3] * (
                    np.linalg.norm(steps[usable, :3, 3], axis=1) / norm[usable]
                )[:, None]
            if component == "magnitude":
                norm = np.linalg.norm(steps[:, :3, 3], axis=1)
                usable = mask & (norm > 1e-9)
                edited[usable, :3, 3] *= (
                    np.linalg.norm(target[usable, :3, 3], axis=1) / norm[usable]
                )[:, None]
            result[f"oracle_{scope}_{component}"] = accumulate(edited, estimate[0])
    return result


def metrics(poses, truth, gap_mask):
    poses = np.linalg.solve(poses[0], poses)
    truth = np.linalg.solve(truth[0], truth)
    steps = np.linalg.solve(poses[:-1], poses[1:])
    target = np.linalg.solve(truth[:-1], truth[1:])
    residual = np.linalg.solve(target, steps)
    errors = KittiEvalOdom().calc_sequence_errors(
        dict(enumerate(truth)), dict(enumerate(poses))
    )
    return {
        "ATE_m": float(np.sqrt(np.mean(np.sum((poses[:, :3, 3] - truth[:, :3, 3])**2, axis=1)))),
        "t_rel_percent": float(np.mean([x[2] for x in errors]) * 100) if errors else None,
        "r_rel_deg_per_100m": float(np.degrees(np.mean([x[1] for x in errors])) * 100) if errors else None,
        "segment_count": len(errors),
        "gap_translation_m": float(np.linalg.norm(residual[gap_mask, :3, 3], axis=1).mean()) if gap_mask.any() else None,
        "gap_rotation_deg": float(np.mean([np.degrees(np.linalg.norm(_rotation_vector(r))) for r in residual[gap_mask, :3, :3]])) if gap_mask.any() else None,
    }


def archived_cases():
    for seq in ("04", "05", "07"):
        for pattern in ("scattered", "burst"):
            if seq == "04":
                root = REPO / "runs/dashcam_drop_patterns_04_report"
                baseline = root / f"{pattern}_observed.txt"
                frames = root / f"{pattern}_frames.txt"
                timestamps = root / f"{pattern}_observed_timestamps_ns.txt"
            else:
                root = REPO / "runs/gap_motion_validation_report" / seq / pattern
                baseline, frames = root / "observed.txt", root / "kept_frames.txt"
                timestamps = root / "observed_timestamps_ns.txt"
            yield f"{seq}_{pattern}", baseline, frames, timestamps, REPO / f"odom-eval/dataset/kitti/gt_poses/{seq}.txt", None, False


def cached_cases(trajectory_root, validation_root):
    found = False
    for condition in sorted(trajectory_root.glob("mask_*")):
        baselines = sorted((condition / "baseline").glob("*.txt"))
        expected = {p.stem for p in (condition / "ground_truth").glob("*.txt")}
        if not expected or {p.stem for p in baselines} != expected:
            raise ValueError(f"Missing or mismatched baseline/truth sequences: {condition}")
        for baseline in baselines:
            found = True
            seq = baseline.stem
            cache_root = validation_root / f"KITTI_{seq}_full_0" / condition.name
            cache_paths = list(cache_root.rglob(f"{seq}_cycle_edges.npz"))
            if len(cache_paths) != 1:
                raise ValueError(f"Expected exactly one edge cache under {cache_root}")
            yield f"{seq}_{condition.name}", baseline, condition / "kept_frames" / f"{seq}.txt", cache_root / "timestamps_ns.txt", condition / "ground_truth" / f"{seq}.txt", cache_paths[0], True
    if not found:
        raise ValueError("No cached conditions found")


def load_skip_edges(path, kept, time_s):
    with np.load(path, allow_pickle=False) as cache:
        if not np.array_equal(cache["kept_frames"], kept):
            raise ValueError(f"Stale frame selection: {path}")
        pairs, edges = cache["pair_indices"], cache["predicted_edges"]
        if pairs.ndim != 2 or pairs.shape[1] != 4 or edges.shape != (len(pairs), 4, 4):
            raise ValueError(f"Malformed edge cache: {path}")
        lookup = {}
        for pair, edge in zip(pairs, edges):
            first, last, stride = pair[:3].astype(int)
            if not np.array_equal(pair[:3], [first, last, stride]) or not 0 <= first < last < len(kept) or last - first != stride:
                raise ValueError(f"Invalid edge index: {path}")
            if not np.isclose(pair[3], time_s[last] - time_s[first], rtol=1e-6, atol=1e-7):
                raise ValueError(f"Stale edge timestamps: {path}")
            if (first, last) in lookup:
                raise ValueError(f"Duplicate edge: {path}")
            lookup[first, last] = edge.copy()
        return np.asarray([lookup[i, i + 2] for i in range(len(kept) - 2)])


def archived_evidence():
    """Compare against the motion baseline, not against uncorrected OpenVO."""
    path = REPO / "runs/gap_pose_graph/full_kitti_color_results_v1/v2_development/gap_recovery_v2_mechanism_metrics.json"
    data = json.loads(path.read_text())
    _, _, cubes = extract_metric_cubes(data, ("baseline_all_gaps", "selected_all_gaps"))
    paired = {
        metric: hierarchical_paired_summary(
            cubes["baseline_all_gaps"][metric], cubes["selected_all_gaps"][metric],
            np.random.default_rng(20261204), 20000,
        ) for metric in ("translation_percent", "rotation_deg_per_100m", "ATE_m", "scale_error")
    }
    edge_path = REPO / "runs/gap_pose_graph/full_kitti_dropout_results/analysis/cross_edge_oracle/edges.csv.gz"
    with gzip.open(edge_path, "rt") as file:
        records = list(csv.DictReader(file))
    edges = {}
    for group, regular in (("regular", "True"), ("contains_gap", "False")):
        rows = [row for row in records if row["regular"] == regular]
        edges[group] = {"count": len(rows)}
        for label, unit in (("translation", "m"), ("rotation", "deg")):
            chain = np.array([float(row[f"chain_{label}_{unit}"]) for row in rows])
            direct = np.array([float(row[f"direct_{label}_{unit}"]) for row in rows])
            edges[group][label] = {
                "unit": unit, "chain_mean": float(chain.mean()),
                "direct_mean": float(direct.mean()),
                "direct_win_fraction": float((direct < chain).mean()),
                "oracle_reduction_vs_chain": float(1 - np.minimum(chain, direct).mean() / chain.mean()),
            }
    return {
        "incremental_comparison": paired,
        "bootstrap_seed": 20261204, "bootstrap_repetitions": 20000,
        "selection_warning": "V2 development masks were used to select the method; these intervals do not establish held-out gains.",
        "older_mixed_input_edge_oracle": edges,
        "edge_warning": "Different older mixed-input experiment; comparison is raw skip versus adjacent chain, NOT versus the motion bridge. It is not an upper bound for new features or a calibrated learned estimator.",
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, edge_path)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition-trajectories", type=Path)
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.condition_trajectories) != bool(args.validation_root):
        parser.error("Both server paths must be supplied together")
    if args.output.exists():
        parser.error("Use a new output directory")
    cases = cached_cases(args.condition_trajectories, args.validation_root) if args.condition_trajectories else archived_cases()
    rows = []
    provenance = []
    for name, pose_path, frames_path, time_path, truth_path, cache_path, sparse in cases:
        poses = load_poses(pose_path)
        kept = np.loadtxt(frames_path, dtype=int, ndmin=1)
        ns = np.loadtxt(time_path, dtype=np.int64, ndmin=1)
        time_s = (ns - ns[0]) * 1e-9
        truth = load_poses(truth_path)
        if not sparse:
            truth = truth[kept]
        if len(kept) != len(poses) or truth.shape != poses.shape or len(ns) != len(poses) or np.any(np.diff(kept) <= 0):
            raise ValueError(f"Mismatched case: {name}")
        simple, diagnostics = refine_persistent_gap_bridge(poses, time_s, 0.1)
        gaps = np.diff(time_s) >= 0.15
        eligible = np.zeros(len(gaps), dtype=bool)
        eligible[[int(row[0]) for row in diagnostics]] = True
        variants = {"baseline": poses, "simple_se3": simple}
        variants.update(motion_controls(poses, time_s, simple, diagnostics))
        attribution_input = simple
        if cache_path:
            skip = load_skip_edges(cache_path, kept, time_s)
            v2, _ = refine_tgsc_vo(poses, skip, time_s, 0.1)
            variants["tgsc_v2"] = v2
            attribution_input = v2
        variants.update(interventions(attribution_input, truth, gaps, eligible))
        for method, trajectory in variants.items():
            rows.append({"case": name, "method": method, "gap_count": int(gaps.sum()), "eligible_gap_count": int(eligible.sum()), **metrics(trajectory, truth, gaps)})
        sources = [pose_path, frames_path, time_path, truth_path] + ([cache_path] if cache_path else [])
        provenance.append({"case": name, "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    if not rows:
        raise ValueError("No cases evaluated")
    metric_names = ("ATE_m", "t_rel_percent", "r_rel_deg_per_100m", "gap_translation_m", "gap_rotation_deg")
    means = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [row for row in rows if row["method"] == method]
        means[method] = {"cases": len(selected)}
        for key in metric_names:
            values = [row[key] for row in selected if row[key] is not None]
            means[method][key] = float(np.mean(values)) if values else None
            means[method][f"{key}_valid_cases"] = len(values)
    report = {"purpose": "development diagnosis, not held-out performance", "oracle_warning": "GT component interventions are not deployable or guaranteed global upper bounds; error cancellation can make global metrics worse.", "attribution_reference": "tgsc_v2" if args.condition_trajectories else "simple_se3", "aggregation": "equal condition/window weight; overlapping sequences are not independent", "sources": provenance, "mean": means, "rows": rows, "archived_evidence": archived_evidence()}
    args.output.mkdir(parents=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({"report": str(args.output / "report.json"), "means": {
        key: value for key, value in means.items() if not key.startswith("oracle_")
    }}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
