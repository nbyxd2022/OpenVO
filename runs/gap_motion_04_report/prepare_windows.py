"""Generate depth for the pre-selected KITTI 05 and 07 validation windows."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from depth_processor import Depth_Processor, metric3d_vit_large

root = Path(__file__).resolve().parent
work = root.parent
priors = root / "priors"
priors.mkdir(exist_ok=True)
cal = work / "openvo_repro/priors/kitti_est_intrs.json"
cameras = json.loads(cal.read_text())
(priors / cal.name).write_text(cal.read_text())
model = metric3d_vit_large()
state = torch.load("weights/Metric3D/metric_depth_vit_large_800k.pth", map_location="cpu")["model_state_dict"]
missing, unexpected = model.load_state_dict(state, strict=False)
assert set(missing) <= {"depth_model.encoder.mask_token"} and not unexpected
processor = SimpleNamespace(depth_model=model.cuda().eval())
del state
for seq, start in (("05", 600), ("07", 0)):
    images = root / ("rgb_" + seq)
    cache = root / ("depth_" + seq)
    dest = priors / "depth_est_intrs/sequences" / seq / "image_2"
    for folder in (images, cache, dest):
        folder.mkdir(parents=True, exist_ok=True)
    for i in range(start, start + 151):
        name = f"{i:06d}.png"
        source = work / "priors/sequences" / seq / "image_2" / name
        assert source.is_file()
        if not (images / name).exists():
            (images / name).symlink_to(source)
    with torch.inference_mode():
        Depth_Processor.process_depth(processor, str(images), cameras[seq], str(cache))
    for j in range(151):
        path = cache / f"{j:06d}.png"
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        assert depth is not None and depth.dtype.name == "uint16" and depth.max() > 0, path
        link = dest / f"{start + j:06d}.png"
        if not link.exists():
            link.symlink_to(path)
    print("Prepared", seq, start, start+150, flush=True)
