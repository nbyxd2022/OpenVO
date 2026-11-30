"""Prepare RGB and Metric3Dv2 depth for pre-registered KITTI windows."""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--helpers", type=Path, required=True)
parser.add_argument("--kitti-gray", type=Path, required=True)
parser.add_argument(
    "--color-root",
    type=Path,
    help="Root containing sequences/XX/image_2; defaults to HELPERS/priors",
)
parser.add_argument(
    "--require-color",
    action="store_true",
    help="Fail instead of silently expanding image_0 when color is incomplete",
)
parser.add_argument("--selection", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--camera-file", type=Path, required=True)
args = parser.parse_args()

args.repo = args.repo.resolve()
os.chdir(args.repo)
os.environ["PWD"] = str(args.repo)
sys.path[:0] = [
    str(args.helpers / "campus/Street_01/prep"),
    str(args.repo),
    str(args.repo / "processor"),
    str(args.repo / "processor/Metric3D"),
]
from depth_processor import Depth_Processor, metric3d_vit_large  # noqa: E402

selection = json.loads(args.selection.read_text())
cameras = json.loads(args.camera_file.read_text())
color_root = args.color_root or args.helpers / "priors"


def has_color_signal(folder, start, stop):
    """Reject grayscale data merely stored as a three-channel image."""
    for frame in sorted({start, (start + stop) // 2, stop}):
        image = cv2.imread(str(folder / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] < 3:
            continue
        if np.any(image[:, :, 0] != image[:, :, 1]) or np.any(
            image[:, :, 0] != image[:, :, 2]
        ):
            return True
    return False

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

    color_view = color_root / f"sequences/{sequence}/image_2"
    missing_color = next(
        (
            color_view / f"{frame:06d}.png"
            for frame in range(start, stop + 1)
            if not (color_view / f"{frame:06d}.png").is_file()
        ),
        None,
    )
    use_color = missing_color is None and has_color_signal(color_view, start, stop)
    if args.require_color and not use_color:
        reason = (
            f"missing frame {missing_color}"
            if missing_color is not None
            else "sampled image_2 frames contain no chromatic signal"
        )
        raise ValueError(f"KITTI {sequence} genuine color is required: {reason}")
    source_root = (
        color_view
        if use_color
        else args.kitti_gray / f"sequences/{sequence}/image_0"
    )
    for frame in range(start, stop + 1):
        name = f"{frame:06d}.png"
        source = source_root / name
        if not source.is_file():
            raise FileNotFoundError(source)
        processing_link = source_view / name
        if processing_link.exists() and processing_link.resolve() != source.resolve():
            raise ValueError(f"Stale source link: {processing_link}")
        if not processing_link.exists():
            processing_link.symlink_to(source.resolve())
        input_path = input_view / name
        if use_color:
            if input_path.exists() and input_path.resolve() != source.resolve():
                raise ValueError(f"Stale color input: {input_path}")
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
        "source_root": str(source_root.resolve()),
        "genuine_color_required": args.require_color,
        "depth_units_per_meter": 256.0,
    }
    (window_root / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)

print(f"Prepared {len(windows)} non-overlapping windows", flush=True)
