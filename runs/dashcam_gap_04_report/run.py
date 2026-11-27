"""Evaluate the unmodified OpenVO forward pass on road video with simulated drops."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np

root = Path(__file__).resolve().parent
work = root.parent
repo = Path.home() / "OpenVO"
sys.path.insert(0, str(work / "openvo_repro"))
from run_kitti import inference_options
from my_inference_utils import InferenceVO_Util

seq = "04"
key = "KITTI_X"
raw_t = np.loadtxt(Path.home() / "ov_ws/datasets/kitti/dataset/sequences/04/times.txt")
frame_ids = np.arange(len(raw_t))
kept = frame_ids[~np.isin(frame_ids % 29, [5, 14, 15, 23, 24, 25])]
assert len(kept) > 2 and kept[0] == 0 and kept[-1] == len(raw_t)-1
depth_src = work / "openvo_repro/priors/depth_est_intrs"
rgb_src = work / "priors"
for dest, source in [(root/"KITTI_rgb",rgb_src), (root/"KITTI_depth",depth_src)]:
    view = dest/"sequences"/seq/"image_2"
    view.mkdir(parents=True, exist_ok=True)
    for index in kept:
        image = f"{index:06d}.png"
        target = source/"sequences"/seq/"image_2"/image
        assert target.exists()
        if not (view/image).exists():
            (view/image).symlink_to(target)
time_s = raw_t[kept] - raw_t[kept[0]]
np.savetxt(root/"kept_frames.txt",kept,fmt="%d")
timestamps = root/"timestamps_ns.txt"
job = ({key:[seq]},
       {key:str(root/"KITTI_rgb")},
       {key:str(root/"KITTI_depth")},
       {key:json.loads((work/"openvo_repro/priors/kitti_est_intrs.json").read_text())})
args = SimpleNamespace(**inference_options(),n_processors=0,
                       pretrained_flownet_path=str(repo),inference_data={},
                       frame_timestamps_ns={key:{seq:str(timestamps)}})
weights = repo/"model_ep-022.pt"
worker = InferenceVO_Util(args,str(root),str(root),str(weights),[job])
for label, clock in {
    "observed":time_s,
    "fixed_10hz":np.arange(len(kept)) / 10.,
    "fixed_average_hz":np.linspace(0,time_s[-1],len(kept)),
}.items():
    np.savetxt(timestamps,np.rint(clock*1e9).astype("int64"),fmt="%d")
    path=root/label
    pred=path/key/repo.name/weights.stem
    pred.mkdir(parents=True,exist_ok=True)
    worker.save_path=str(path)
    worker.runVO(0,1)
