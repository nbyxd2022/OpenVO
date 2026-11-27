"""Generate Metric3Dv2 depth for the pre-registered KITTI 07 frames 700--850."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from depth_processor import Depth_Processor, metric3d_vit_large


root = Path(__file__).resolve().parent
work = root.parent
repo = Path.home() / "OpenVO"
seq = "07"
start = 700
count = 151
images = root / "rgb_07_700"
cache = root / "depth_07_700"
priors = root / "priors"
destination = priors / "depth_est_intrs/sequences" / seq / "image_2"
for folder in (images, cache, destination):
    folder.mkdir(parents=True, exist_ok=True)

camera_file = work / "openvo_repro/priors/kitti_est_intrs.json"
cameras = json.loads(camera_file.read_text())
(priors / camera_file.name).write_text(camera_file.read_text())
for frame in range(start, start + count):
    name = f"{frame:06d}.png"
    source = work / "priors/sequences" / seq / "image_2" / name
    if not source.is_file():
        raise FileNotFoundError(source)
    link = images / name
    if not link.exists():
        link.symlink_to(source)

model = metric3d_vit_large()
state = torch.load(repo / "weights/Metric3D/metric_depth_vit_large_800k.pth",
                   map_location="cpu")["model_state_dict"]
missing, unexpected = model.load_state_dict(state, strict=False)
if set(missing) > {"depth_model.encoder.mask_token"} or unexpected:
    raise RuntimeError((missing, unexpected))
processor = SimpleNamespace(depth_model=model.cuda().eval())
del state
with torch.inference_mode():
    Depth_Processor.process_depth(processor, str(images), cameras[seq], str(cache))

for index, frame in enumerate(range(start, start + count)):
    path = cache / f"{index:06d}.png"
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype.name != "uint16" or depth.max() <= 0:
        raise ValueError(path)
    link = destination / f"{frame:06d}.png"
    if not link.exists():
        link.symlink_to(path)
print("Prepared", seq, start, start + count - 1)
