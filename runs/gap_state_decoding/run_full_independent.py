"""Run an existing dropped-frame sequence with batch-independent translation decoding."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", required=True)
parser.add_argument("--source", type=Path, required=True)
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
output = args.output.resolve()
timestamp_file = source / "observed/timestamps_ns.txt"
intrinsics = json.loads(args.intrinsics.read_text())[args.seq]
weights = args.repo / "model_ep-022.pt"
options = SimpleNamespace(
    **inference_options(),
    n_processors=0,
    pretrained_flownet_path=str(args.repo),
    inference_data={},
    depth_units_per_meter=args.depth_units_per_meter,
    frame_timestamps_ns={key: {args.seq: str(timestamp_file)}},
    independent_pair_decoding=True,
)
scene = {key: [args.seq]}
schedule = [(
    scene,
    {key: str(source / "rgb")},
    {key: str(source / "depth")},
    {key: {args.seq: intrinsics}},
)]
target = output / key / args.repo.name / weights.stem
target.mkdir(parents=True, exist_ok=True)
worker = InferenceVO_Util(options, str(source), str(output), str(weights), schedule)
worker.runVO(0, 1)
print(target / f"{args.seq}.txt")
