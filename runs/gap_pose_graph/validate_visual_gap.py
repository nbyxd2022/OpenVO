"""Synthetic mechanism checks for visual gap refinement; NOT KITTI results."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.refine_gap_translation import _rotation_matrix, _rotation_vector
from src.refine_visual_gap import project, refine_visual_gap


def make_scene(seed=0, scenario="static"):
    rng = np.random.default_rng(seed)
    camera = np.array([[500., 0., 400.], [0., 500., 240.], [0., 0., 1.]])
    uv = rng.uniform([80, 70], [720, 410], size=(240, 2))
    if scenario == "poor_coverage":
        uv = rng.uniform([350, 210], [390, 235], size=(240, 2))
    depth = rng.uniform(6, 22, size=len(uv))
    if scenario == "low_parallax":
        depth *= 1000
    points = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(camera).T * depth[:, None]
    previous, following, truth = [np.eye(4) for _ in range(3)]
    previous[:3, 3] = [.15, .01, .30]
    following[:3, 3] = [.08, -.01, .35]
    previous[:3, :3] = _rotation_matrix(np.radians([.1, .5, -.1]))
    following[:3, :3] = _rotation_matrix(np.radians([.2, .8, .1]))
    truth[:3, 3] = [.35, .02, 1.4]
    truth[:3, :3] = _rotation_matrix(np.radians([.8, 3., -.3]))
    bridge = truth.copy()
    bridge[:3, 3] *= .8
    bridge[:3, :3] = truth[:3, :3] @ _rotation_matrix(np.radians([.7, -1.3, .4]))
    if scenario == "perfect_bridge":
        bridge = truth.copy()
    in_a = points @ previous[:3, :3].T + previous[:3, 3]
    in_c = (points - truth[:3, 3]) @ truth[:3, :3]
    in_d = (in_c - following[:3, 3]) @ following[:3, :3]
    a, _ = project(in_a, camera)
    c, _ = project(in_c, camera)
    d, _ = project(in_d, camera)
    for xy in (a, c, d):
        xy += rng.normal(0, .15, xy.shape)
    measured_depth = depth.copy()
    if scenario == "depth_scale_bias":
        measured_depth *= 1.4
    if scenario == "inconsistent_depth":
        measured_depth *= rng.uniform(.4, 2.5, size=len(depth))
    if scenario == "outliers":
        ids = rng.choice(len(uv), size=48, replace=False)
        c[ids] += rng.uniform(-35, 35, (len(ids), 2))
        d[ids] += rng.uniform(-35, 35, (len(ids), 2))
    if scenario == "coherent_dynamic":
        # All visible points move together after B. Consistent reprojection can
        # then support a WRONG camera motion; keep this failure in the report.
        apparent = truth.copy()
        apparent[:3, 3] *= .7
        dynamic_c = (points - apparent[:3, 3]) @ apparent[:3, :3]
        dynamic_d = (dynamic_c - following[:3, 3]) @ following[:3, :3]
        c = project(dynamic_c, camera)[0] + rng.normal(0, .15, c.shape)
        d = project(dynamic_d, camera)[0] + rng.normal(0, .15, d.shape)
    if scenario == "regular_scale_bias":
        # Visual data were generated before these neighboring odometry errors.
        # The metric gauge is inherited from the neighbors; it is not observable
        # from monocular reprojection even when every visual check passes.
        previous[:3, 3] *= 1.1
        following[:3, 3] *= 1.1
        bridge[:3, 3] = truth[:3, 3] * .95
    obs = {"source_uv": uv, "previous_uv": a, "target_uv": c, "next_uv": d,
           "depth_source_m": measured_depth, "K": camera, "image_size_hw": np.array([480, 800])}
    return bridge, previous, following, obs, truth


def errors(estimate, truth):
    return {"translation_m": float(np.linalg.norm(estimate[:3, 3] - truth[:3, 3])),
            "rotation_deg": float(np.degrees(np.linalg.norm(_rotation_vector(truth[:3, :3].T @ estimate[:3, :3]))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--mode", choices=("joint", "rotation_only", "length_only"), default="joint")
    args = parser.parse_args()
    if args.output.exists() or args.seeds < 1:
        parser.error("Use a new output directory and positive seed count")
    rows = []
    for scenario in ("static", "depth_scale_bias", "outliers", "poor_coverage", "low_parallax", "inconsistent_depth", "perfect_bridge", "coherent_dynamic", "regular_scale_bias"):
        for seed in range(args.seeds):
            bridge, previous, following, obs, truth = make_scene(seed, scenario)
            start = time.perf_counter()
            output, diagnostic = refine_visual_gap(bridge, previous, following, obs, mode=args.mode)
            rows.append({"scenario": scenario, "seed": seed, "runtime_ms": 1000 * (time.perf_counter() - start),
                         "before": errors(bridge, truth), "after": errors(output, truth), "diagnostic": diagnostic})
    summary = {}
    for scenario in dict.fromkeys(row["scenario"] for row in rows):
        selected = [row for row in rows if row["scenario"] == scenario]
        summary[scenario] = {"cases": len(selected), "accepted": sum(row["diagnostic"]["accepted"] for row in selected),
                             "reasons": dict(Counter(row["diagnostic"]["reason"] for row in selected))}
        for side in ("before", "after"):
            summary[scenario][side] = {metric: float(np.mean([row[side][metric] for row in selected])) for metric in ("translation_m", "rotation_deg")}
    args.output.mkdir(parents=True)
    report = {"data": "synthetic four-frame pinhole tracks, not real images or KITTI", "training": False, "mode": args.mode,
              "ground_truth": "scene generation and evaluation only; not supplied to the optimizer", "summary": summary, "rows": rows}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
