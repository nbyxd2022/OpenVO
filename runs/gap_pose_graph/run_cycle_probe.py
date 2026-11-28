"""Probe whether frozen OpenVO skip edges contain useful global constraints.

The released translation LSTM treats a two-dimensional feature tensor as one
unbatched sequence.  Arbitrary graph edges therefore cannot safely share the
published batch protocol.  This experiment decodes every edge as an independent
one-step sequence while keeping all pretrained weights frozen.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def load_poses(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 12 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite KITTI poses in {path}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3] = values.reshape(-1, 3, 4)
    return poses


def rotation_error_deg(matrices):
    trace = np.trace(matrices[:, :3, :3], axis1=1, axis2=2)
    cosine = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def edge_errors(predicted, truth):
    residual = np.linalg.solve(truth, predicted)
    return (
        np.linalg.norm(residual[:, :3, 3], axis=1),
        rotation_error_deg(residual),
    )


def rankdata(values):
    """Return average ranks without depending on scipy."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def correlation(left, right, rank=False):
    left = rankdata(left) if rank else np.asarray(left, dtype=float)
    right = rankdata(right) if rank else np.asarray(right, dtype=float)
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def ate(poses, truth):
    estimate = np.linalg.solve(poses[0], poses)
    reference = np.linalg.solve(truth[0], truth)
    distance = np.linalg.norm(
        estimate[:, :3, 3] - reference[:, :3, 3], axis=1
    )
    return float(np.sqrt(np.mean(np.square(distance))))


def path_length(poses):
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())


def accumulate(edges):
    poses = [np.eye(4)]
    for edge in edges:
        poses.append(poses[-1] @ edge)
    return np.asarray(poses)


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--mask-root", type=Path, required=True)
parser.add_argument("--seq", required=True)
parser.add_argument("--truth", type=Path, required=True)
parser.add_argument("--intrinsics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--official-trajectory", type=Path)
parser.add_argument("--max-stride", type=int, default=3, choices=(2, 3, 4))
parser.add_argument("--batch-size", type=int, default=4, choices=range(1, 17))
parser.add_argument(
    "--decoder-protocol",
    choices=("independent", "published"),
    default="independent",
    help="One-step edges or the released batch-coupled LSTM protocol",
)
parser.add_argument("--depth-units-per-meter", type=float, default=256.0)
args = parser.parse_args()

sys.path.insert(0, str(args.helpers / "openvo_repro"))
from run_kitti import inference_options  # noqa: E402

sys.path.insert(0, str(args.repo / "src"))
from dataset import InferDataset  # noqa: E402
from fisher.fisher_utils import vmf_loss as fisher_NLL  # noqa: E402
from my_inference_utils import InferenceVO_Util, inv_symlog  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
import torch  # noqa: E402

if args.max_stride < 2:
    parser.error("max-stride must include at least one skip edge")

kept = np.loadtxt(args.mask_root / "kept_frames.txt", dtype=int, ndmin=1)
timestamps_ns = np.loadtxt(
    args.mask_root / "timestamps_ns.txt", dtype=np.int64, ndmin=1
)
if len(kept) != len(timestamps_ns) or np.any(np.diff(timestamps_ns) <= 0):
    raise ValueError("kept_frames and timestamps must be aligned and increasing")

rgb_folder = args.mask_root / "input_rgb" / "sequences" / args.seq / "image_2"
depth_folder = args.mask_root / "input_depth" / "sequences" / args.seq / "image_2"
camera = json.loads(args.intrinsics.read_text())[args.seq]

pair_indices = []
image_pairs = []
depth_pairs = []
frequencies = []
for stride in range(1, args.max_stride + 1):
    for source in range(len(kept) - stride):
        destination = source + stride
        first = f"{kept[source]:06d}.png"
        second = f"{kept[destination]:06d}.png"
        rgb_pair = [str(rgb_folder / first), str(rgb_folder / second)]
        depth_pair = [str(depth_folder / first), str(depth_folder / second)]
        if not all(Path(path).is_file() for path in rgb_pair + depth_pair):
            raise FileNotFoundError(rgb_pair + depth_pair)
        duration_s = (timestamps_ns[destination] - timestamps_ns[source]) * 1e-9
        pair_indices.append((source, destination, stride, duration_s))
        image_pairs.append(rgb_pair)
        depth_pairs.append(depth_pair)
        frequencies.append(1.0 / duration_s)

frame = pd.DataFrame({
    "imgs_paths": image_pairs,
    "intrinsics": [camera] * len(pair_indices),
    "depth_paths": depth_pairs,
    "time_freqs": frequencies,
    "scene_poses": [0] * len(pair_indices),
})
dataset = InferDataset(
    frame,
    (inference_options()["img_h"], inference_options()["img_w"]),
    depth_units_per_meter=args.depth_units_per_meter,
)
loader_options = dict(dataset=dataset, num_workers=0, pin_memory=True)
if args.decoder_protocol == "published":
    # Never let a recurrent batch mix adjacent and skip-edge streams.
    batches = []
    offset = 0
    for stride in range(1, args.max_stride + 1):
        count = len(kept) - stride
        batches.extend([
            list(range(start, min(start + args.batch_size, offset + count)))
            for start in range(offset, offset + count, args.batch_size)
        ])
        offset += count
    loader = DataLoader(batch_sampler=batches, **loader_options)
else:
    loader = DataLoader(
        batch_size=args.batch_size,
        shuffle=False,
        **loader_options,
    )

options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    independent_pair_decoding=args.decoder_protocol == "independent",
    max_time_condition_s=None,
)
weights = args.repo / "model_ep-022.pt"
worker = InferenceVO_Util(
    options, str(args.mask_root), str(args.output), str(weights), []
)
model = worker.model

predicted_edges = []
torch.cuda.reset_peak_memory_stats()
start_time = time.perf_counter()
with torch.no_grad():
    for batch in loader:
        _, x, intrs, intrs_map, depth0, depth1, depth3d, time_freqs, _ = batch
        tensors = [x, intrs, intrs_map, depth0, depth1, depth3d, time_freqs]
        tensors = [value.cuda(non_blocking=True) for value in tensors]
        x, intrs, intrs_map, depth0, depth1, depth3d, time_freqs = tensors
        predicted_p, predicted_r = model(
            x, intrs, intrs_map, depth0, depth1, depth3d, time_freqs
        )
        rotations = fisher_NLL(predicted_r, None, overreg=1.025)
        if options.velocity_target:
            predicted_p[:, :3] = inv_symlog(predicted_p[:, :3]) / time_freqs[:, None]
        translations = predicted_p[:, :3].cpu().numpy()
        rotations = rotations.cpu().numpy()
        for translation, rotation in zip(translations, rotations):
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation
            predicted_edges.append(transform)
torch.cuda.synchronize()
elapsed_s = time.perf_counter() - start_time
predicted_edges = np.asarray(predicted_edges)
if predicted_edges.shape != (len(pair_indices), 4, 4):
    raise AssertionError("Model output and requested graph edges do not align")

truth_all = load_poses(args.truth)
truth = truth_all[kept]
edge_lookup = {
    (source, destination): predicted_edges[index]
    for index, (source, destination, _, _) in enumerate(pair_indices)
}

adjacent = np.asarray([edge_lookup[(index, index + 1)] for index in range(len(kept) - 1)])
independent_trajectory = accumulate(adjacent)
args.output.mkdir(parents=True, exist_ok=True)
np.savetxt(
    args.output / f"{args.seq}_adjacent_trajectory.txt",
    independent_trajectory[:, :3].reshape(-1, 12),
)
report = {
    "sequence": args.seq,
    "frames": int(len(kept)),
    "edges": int(len(predicted_edges)),
    "max_stride": args.max_stride,
    "decoder_protocol": args.decoder_protocol,
    "runtime_s": elapsed_s,
    "peak_pytorch_gib": float(torch.cuda.max_memory_allocated() / 1024 ** 3),
    "independent_adjacent": {
        "ATE_m": ate(independent_trajectory, truth),
        "path_m": path_length(independent_trajectory),
    },
    "truth_path_m": path_length(truth),
    "strides": {},
}

if args.official_trajectory is not None:
    official = load_poses(args.official_trajectory)
    if len(official) != len(kept):
        raise ValueError("Official trajectory length does not match mask")
    report["published_batch16_adjacent"] = {
        "ATE_m": ate(official, truth),
        "path_m": path_length(official),
    }

for stride in range(2, args.max_stride + 1):
    direct = []
    chain = []
    truth_edges = []
    contains_gap = []
    for source in range(len(kept) - stride):
        destination = source + stride
        direct.append(edge_lookup[(source, destination)])
        composed = np.eye(4)
        for index in range(source, destination):
            composed = composed @ edge_lookup[(index, index + 1)]
        chain.append(composed)
        truth_edges.append(np.linalg.solve(truth[source], truth[destination]))
        contains_gap.append(bool(np.any(np.diff(kept[source:destination + 1]) > 1)))
    direct = np.asarray(direct)
    chain = np.asarray(chain)
    truth_edges = np.asarray(truth_edges)
    contains_gap = np.asarray(contains_gap)
    direct_t, direct_r = edge_errors(direct, truth_edges)
    chain_t, chain_r = edge_errors(chain, truth_edges)
    cycle = np.linalg.solve(direct, chain)
    cycle_t = np.linalg.norm(cycle[:, :3, 3], axis=1)
    cycle_r = rotation_error_deg(cycle)

    stride_report = {
        "direct_translation_m": summarize(direct_t),
        "chain_translation_m": summarize(chain_t),
        "direct_rotation_deg": summarize(direct_r),
        "chain_rotation_deg": summarize(chain_r),
        "cycle_translation_m": summarize(cycle_t),
        "cycle_rotation_deg": summarize(cycle_r),
        "direct_translation_win_rate": float(np.mean(direct_t < chain_t)),
        "direct_rotation_win_rate": float(np.mean(direct_r < chain_r)),
        "cycle_to_chain_translation_pearson": correlation(cycle_t, chain_t),
        "cycle_to_chain_translation_spearman": correlation(cycle_t, chain_t, rank=True),
        "cycle_to_chain_rotation_spearman": correlation(cycle_r, chain_r, rank=True),
        "cycle_to_worst_translation_spearman": correlation(
            cycle_t, np.maximum(direct_t, chain_t), rank=True
        ),
    }
    for name, selected in (
        ("contains_gap", contains_gap),
        ("regular", ~contains_gap),
    ):
        if np.any(selected):
            stride_report[name] = {
                "count": int(selected.sum()),
                "direct_translation_mean_m": float(direct_t[selected].mean()),
                "chain_translation_mean_m": float(chain_t[selected].mean()),
                "direct_translation_win_rate": float(
                    np.mean(direct_t[selected] < chain_t[selected])
                ),
                "cycle_translation_mean_m": float(cycle_t[selected].mean()),
                "cycle_to_chain_translation_spearman": correlation(
                    cycle_t[selected], chain_t[selected], rank=True
                ),
            }
    report["strides"][str(stride)] = stride_report

np.savez_compressed(
    args.output / f"{args.seq}_cycle_edges.npz",
    pair_indices=np.asarray(pair_indices),
    predicted_edges=predicted_edges,
    kept_frames=kept,
)
(args.output / f"{args.seq}_cycle_probe.json").write_text(
    json.dumps(report, indent=2)
)
print(json.dumps(report, indent=2), flush=True)
