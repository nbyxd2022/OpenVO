"""Prepare Metric3Dv2 depth for a selected KITTI odometry window."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from depth_processor import Depth_Processor, metric3d_vit_large


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seq", required=True)
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--count", type=int, default=151)
parser.add_argument("--rgb-root", type=Path, required=True)
parser.add_argument(
    "--source-camera",
    choices=("image_0", "image_1", "image_2", "image_3"),
    default="image_2",
    help="KITTI source camera folder; output is always exposed as image_2",
)
parser.add_argument(
    "--expand-grayscale",
    action="store_true",
    help="materialize single-channel inputs as three identical channels",
)
parser.add_argument("--camera-file", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

if args.start < 0 or args.count < 2:
    parser.error("Expected a non-negative start and at least two frames")
cameras = json.loads(args.camera_file.read_text())
if args.seq not in cameras:
    raise KeyError(f"No estimated intrinsics for KITTI {args.seq}")

images = args.output / "rgb"
input_images = (
    args.output / "input_rgb/sequences" / args.seq / "image_2"
)
cache = args.output / "depth_cache"
destination = args.output / "priors/depth_est_intrs/sequences" / args.seq / "image_2"
for folder in (images, input_images, cache, destination):
    folder.mkdir(parents=True, exist_ok=True)

for frame in range(args.start, args.start + args.count):
    name = f"{frame:06d}.png"
    source = args.rgb_root / "sequences" / args.seq / args.source_camera / name
    if not source.is_file():
        raise FileNotFoundError(source)
    link = images / name
    if not link.exists():
        link.symlink_to(source.resolve())
    input_link = input_images / name
    if args.expand_grayscale:
        if input_link.is_symlink():
            input_link.unlink()
        if not input_link.is_file():
            image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Could not read RGB source: {source}")
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected one or three channels in {source}")
            if not cv2.imwrite(str(input_link), image):
                raise OSError(f"Could not write expanded RGB image: {input_link}")
    elif not input_link.exists():
        input_link.symlink_to(source.resolve())


def valid_depth(path):
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return depth is not None and depth.dtype.name == "uint16" and depth.max() > 0


cached = [cache / f"{index:06d}.png" for index in range(args.count)]
if not all(valid_depth(path) for path in cached):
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
            processor, str(images), cameras[args.seq], str(cache)
        )

for index, frame in enumerate(range(args.start, args.start + args.count)):
    path = cached[index]
    if not valid_depth(path):
        raise ValueError(f"Invalid depth output: {path}")
    link = destination / f"{frame:06d}.png"
    if not link.exists():
        link.symlink_to(path.resolve())

print(f"Prepared KITTI {args.seq} frames {args.start}--{args.start + args.count - 1}")
