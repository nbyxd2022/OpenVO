"""Measure the checkpoint's raw translation on identical and real frame pairs."""
from pathlib import Path
import json
import time
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import torch

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root.parents[1] / 'openvo_repro'))

from run_kitti import inference_options
from dataset import InferDataset
from my_inference_utils import InferenceVO_Util
from torch.utils.data import DataLoader

repo = Path.home() / 'OpenVO'
options = SimpleNamespace(**inference_options(), n_processors=0,
                          pretrained_flownet_path=str(repo), inference_data={})
assert options.velocity_target is False
worker = InferenceVO_Util(options, str(root), str(out), str(repo / 'model_ep-022.pt'), [])
stamps = np.loadtxt(root / 'selected_ns.txt', dtype=np.int64)
freq = 1e9 / np.diff(stamps)
camera = json.loads((root / 'estimated.json').read_text())['Street_01']
img = [str(root / 'rgb_5hz' / f'{i:06d}.png') for i in range(len(stamps))]
dep = [str(root / 'depth_5hz' / f'{i:06d}.png') for i in range(len(stamps))]

def predict(label, first, second, hz, batch_size=16, intr=camera, depths=dep, destination=out):
    frame_pairs = list(zip(first, second))
    table = pd.DataFrame({
        'imgs_paths': [(img[i], img[j]) for i, j in frame_pairs],
        'depth_paths': [(depths[i], depths[j]) for i, j in frame_pairs],
        'intrinsics': [intr] * len(first), 'time_freqs': np.broadcast_to(hz, (len(first),)),
        'scene_poses': np.zeros(len(first)),
    })
    data = InferDataset(table, (options.img_h, options.img_w))
    result = []
    start = time.perf_counter()
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=batch_size):
            translation, _ = worker.model(*(tensor.cuda() for tensor in batch[1:-1]))
            result.append(translation[:, :3].cpu().numpy())
    result = np.concatenate(result)
    np.save(destination / (label + '.npy'), result)
    print(label, 'frames', len(result), 'raw_path_m', float(np.linalg.norm(result, axis=1).sum()),
          'seconds', round(time.perf_counter() - start, 2), flush=True)
    return result

first = np.arange(len(freq))
second = first + 1

import torch.nn.functional as F
import model.vomodelpp as model
dest = root / 'experiment/paper_check'
for stride in (2,3):
    starts = np.arange(0,len(freq),stride)
    ends = starts+stride
    true_hz = 1e9/(stamps[ends]-stamps[starts])
    predict(f'gap_{stride}x',starts,ends,true_hz,destination=dest)

def subpixel_projection(first, second, flow, intrinsics):
    h,w=first.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device=first.device),torch.arange(w,device=first.device),indexing='ij')
    u=x+flow[:,0]
    v=y+flow[:,1]
    fx,fy,cx,cy=intrinsics[:,:,None,None].unbind(1)
    grid=torch.stack((2*u/(w-1)-1,2*v/(h-1)-1),dim=-1)
    warped=F.grid_sample(second[:,None],grid,align_corners=True)[:,0]
    a=torch.stack(((x-cx)*first/fx,(y-cy)*first/fy,first),dim=1)
    b=torch.stack(((u-cx)*warped/fx,(v-cy)*warped/fy,warped),dim=1)
    mask=(u>=0)&(u<=w-1)&(v>=0)&(v<=h-1)&(first>0)&(warped>0)
    return torch.where(mask[:,None],b-a,0.),1

flat=torch.ones(1,8,10)
flow=torch.zeros(1,2,8,10)
flow[:,0]=0.25
k=torch.tensor([[10.,10.,5.,4.]])
old,_=model.project_depth_map_batch(flat,flat,flow,k)
new,_=subpixel_projection(flat,flat,flow,k)
torch.testing.assert_close(old[...,1:-1,1:-1],torch.zeros_like(old[...,1:-1,1:-1]),atol=1e-6,rtol=0)
torch.testing.assert_close(new[:,0,1:-1,1:-1],torch.full_like(new[:,0,1:-1,1:-1],0.025))
model.project_depth_map_batch=subpixel_projection
predict('subpixel_projection',first,second,freq,destination=dest)
