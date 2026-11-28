"""Prepare RGB and Metric3Dv2 depth for pre-registered KITTI windows."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--kitti-gray", type=Path, required=True)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--camera-file", type=Path, required=True)
args = parser.parse_args()

sys.path[:0] = [
    str(args.helpers / "campus/Street_01/prep"),
    str(args.repo / "processor"),
    str(args.repo / "processor/Metric3D"),
]
from depth_processor import Depth_Processor, metric3d_vit_large  # noqa: E402

selection = json.loads(args.selection.read_text())
cameras = json.loads(args.camera_file.read_text())

windows = []
for sequence, values in selection["sequences"].items():
    for motion, selected in values["selected"].items():
        windows.append((sequence, motion, selected["start"], selected["stop"]))

model = None
processor = None
for sequence, motion, start, stop in windows:
    window_root = args.output / f"{sequence}_{motion}_{start}"
    source_view = window_root / "source"
    input_view = window_root / f"input_rgb/sequences/{sequence}/image_2"
    depth_cache = window_root / "depth_cache"
    depth_view = window_root / f"input_depth/sequences/{sequence}/image_2"
    for folder in (source_view, input_view, depth_cache, depth_view):
        folder.mkdir(parents=True, exist_ok=True)

    use_color = sequence in ("05", "07")
    source_root = (
        args.helpers / f"priors/sequences/{sequence}/image_2"
        if use_color
        else args.kitti_gray / f"sequences/{sequence}/image_0"
    )
    for frame in range(start, stop + 1):
        name = f"{frame:06d}.png"
        source = source_root / name
        if not source.is_file():
            raise FileNotFoundError(source)
        processing_link = source_view / name
        if not processing_link.exists():
            processing_link.symlink_to(source.resolve())
        input_path = input_view / name
        if use_color:
            if not input_path.exists():
                input_path.symlink_to(source.resolve())
        elif not input_path.is_file():
            image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Could not read {source}")
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if not cv2.imwrite(str(input_path), image):
                raise OSError(f"Could not write {input_path}")

    def valid_depth(path):
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        return depth is not None and depth.dtype.name == "uint16" and depth.max() > 0

    count = stop - start + 1
    cached = [depth_cache / f"{index:06d}.png" for index in range(count)]
    if not all(valid_depth(path) for path in cached):
        if processor is None:
            model = metric3d_vit_large()
            state = torch.load(
                args.repo / "weights/Metric3D/metric_depth_vit_large_800k.pth",
                map_location="cpu",
            )["model_state_dict"]
            missing, unexpected = model.load_state_dict(state, strict=False)
            if set(missing) > {"depth_model.encoder.mask_token"} or unexpected:
                raise RuntimeError((missing, unexpected))
            processor = SimpleNamespace(depth_model=model.cuda().eval())
            del state
        with torch.inference_mode():
            Depth_Processor.process_depth(
                processor, str(source_view), cameras[sequence], str(depth_cache)
            )

    for index, frame in enumerate(range(start, stop + 1)):
        path = cached[index]
        if not valid_depth(path):
            raise ValueError(f"Invalid depth: {path}")
        link = depth_view / f"{frame:06d}.png"
        if not link.exists():
            link.symlink_to(path.resolve())

    metadata = {
        "sequence": sequence,
        "motion": motion,
        "start": start,
        "stop": stop,
        "frames": count,
        "source_camera": "image_2" if use_color else "image_0 expanded to BGR",
        "depth_units_per_meter": 256.0,
    }
    (window_root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)

print(f"Prepared {len(windows)} non-overlapping windows", flush=True)
