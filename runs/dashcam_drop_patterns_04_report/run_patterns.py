"""Compare equal-rate scattered and burst frame drops with fixed OpenVO weights."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", default="04")
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--blocks", type=int, default=18)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--priors", type=Path, required=True)
parser.add_argument("--times", type=Path, required=True)
parser.add_argument("--gt", type=Path, required=True)
parser.add_argument("--full-prediction", type=Path)
parser.add_argument("--depth-units-per-meter", type=float, default=200.0)
args = parser.parse_args()

root = Path(__file__).resolve().parent
repo = Path.home() / "OpenVO"
sys.path.insert(0, str(root.parent / "openvo_repro"))
from run_kitti import inference_options
from my_inference_utils import InferenceVO_Util

def load_poses(file):
    values = np.loadtxt(file, ndmin=2)
    assert values.shape[1] == 12 and np.isfinite(values).all()
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses

seq = args.seq
key = "KITTI_X"
timestamps = np.loadtxt(args.times, ndmin=1)
all_truth = load_poses(args.gt)
stop = args.start + 15 * args.blocks
if args.start < 0 or args.blocks < 1 or stop >= min(len(timestamps), len(all_truth)):
    parser.error("The selected window must contain all evaluation blocks and their final frame")
frames = np.arange(args.start, stop + 1)
anchors = frames[::15]
relative_indexes = frames - frames[0]
assert np.all(np.diff(timestamps[frames]) > 0)
intrinsics = json.loads((args.priors / "kitti_est_intrs.json").read_text())
weights = repo / "model_ep-022.pt"

def results(prediction, truth, gap):
    assert prediction.shape == truth.shape
    prediction = np.linalg.solve(prediction[0], prediction)
    truth = np.linalg.solve(truth[0], truth)
    p_rel = np.linalg.solve(prediction[:-1], prediction[1:])
    t_rel = np.linalg.solve(truth[:-1], truth[1:])
    err = np.linalg.solve(t_rel, p_rel)
    pos_error = np.linalg.norm(prediction[:, :3, 3] - truth[:, :3, 3], axis=1)
    return {
        "ATE_m": float(np.sqrt(np.mean(pos_error**2))),
        "translation_m_by_gap": {
            int(g): {
                "pairs": int((gap == g).sum()),
                "mean_m": float(np.linalg.norm(err[gap == g, :3, 3], axis=1).mean()),
            }
            for g in np.unique(gap)
        },
    }

base = root / ("KITTI_" + seq + "_" + str(args.start) + "_" + str(args.blocks))
base.mkdir(exist_ok=True)
options = SimpleNamespace(**inference_options(), n_processors=0,
                          pretrained_flownet_path=str(repo), inference_data={},
                          depth_units_per_meter=args.depth_units_per_meter)
worker = InferenceVO_Util(options, str(root), str(base), str(weights), [])
report = {
    "seq": seq, "first_frame": int(frames[0]), "last_frame": int(frames[-1]),
    "source_frames": len(frames), "blocks": args.blocks, "block_length_frames": 15,
    "common_anchor_frames": anchors.tolist(), "patterns": {},
}
for label, removed in {"scattered": [4, 8, 12], "burst": [7, 8, 9]}.items():
    kept = frames[~np.isin(relative_indexes % 15, removed)]
    loc = base / label
    assert np.all(np.isin(anchors, kept)) and len(frames) - len(kept) == 3 * args.blocks
    roots = {}
    for name, source in {"rgb": args.data, "depth": args.priors / "depth_est_intrs"}.items():
        paths = loc / name / "sequences" / seq / "image_2"
        paths.mkdir(parents=True, exist_ok=True)
        for i in kept:
            filename = f"{i:06}.png"
            target = source.resolve() / "sequences" / seq / "image_2" / filename
            assert target.is_file(), target
            link = paths / filename
            if not link.exists():
                link.symlink_to(target)
        assert sorted(p.name for p in paths.glob("*.png")) == [f"{i:06}.png" for i in kept]
        roots[name] = {key: str(loc / name)}
    np.savetxt(loc / "kept_frames.txt", kept, fmt="%d")
    real_time = timestamps[kept] - timestamps[kept[0]]
    sample_times = {"observed": real_time, "fixed_10hz": np.arange(len(kept)) * 0.1}
    observed_to_anchors = np.searchsorted(kept, anchors)
    job = ({key: [seq]}, roots["rgb"], roots["depth"], {key: intrinsics})
    data = {
        "retained_frames": len(kept), "removed_frames": len(frames) - len(kept),
        "max_gap_s": float(np.diff(real_time).max()), "runs": {},
    }
    for run, t in sample_times.items():
        variant = loc / run
        target = variant / key / repo.name / weights.stem
        target.mkdir(parents=True, exist_ok=True)
        stampfile = variant / "timestamps_ns.txt"
        np.savetxt(stampfile, np.rint(t * 1e9).astype(np.int64), fmt="%d")
        options.frame_timestamps_ns = {key: {seq: str(stampfile)}}
        worker.scheduler = [job]
        worker.save_path = str(variant)
        worker.runVO(0, 1)
        estimate = load_poses(target / f"{seq}.txt")
        data["runs"][run] = {
            "retained": results(estimate, all_truth[kept], np.diff(kept)),
            "common_anchors": results(estimate[observed_to_anchors], all_truth[anchors], np.diff(anchors)),
        }
    report["patterns"][label] = data
if args.full_prediction:
    full = load_poses(args.full_prediction)
    assert len(full) == len(all_truth)
    report["full_at_common_anchors"] = results(full[anchors], all_truth[anchors], np.diff(anchors))
(base / "metrics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
