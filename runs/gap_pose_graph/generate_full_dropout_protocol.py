"""Pre-register deterministic irregular-dropout masks for full KITTI sequences."""

import argparse
import json
import sys
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--masks", type=int, default=5)
parser.add_argument("--removed-fraction", type=float, default=0.2)
parser.add_argument("--base-seed", type=int, default=20270201)
parser.add_argument("--min-block", type=int, default=1)
parser.add_argument("--max-block", type=int, default=5)
args = parser.parse_args()

sys.path.insert(0, str(args.repo / "src"))
from dropout_protocol import build_full_sequence_manifest  # noqa: E402

selection = json.loads(args.selection.read_text())
frame_counts = {}
for sequence, values in selection["sequences"].items():
    full = values["selected"].get("full")
    if full is None or full["start"] != 0 or full["stop"] != full["frames"] - 1:
        raise ValueError(f"Selection for {sequence} is not a complete sequence")
    frame_counts[sequence] = int(full["frames"])

manifest = build_full_sequence_manifest(
    frame_counts,
    masks=args.masks,
    removed_fraction=args.removed_fraction,
    base_seed=args.base_seed,
    min_block=args.min_block,
    max_block=args.max_block,
)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(manifest, indent=2))
print(json.dumps({
    "output": str(args.output),
    "sequences": len(frame_counts),
    "conditions": sum(
        len(values["conditions"]) for values in manifest["sequences"].values()
    ),
    "protocol": manifest["protocol"],
}, indent=2))
