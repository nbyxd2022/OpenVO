from pathlib import Path
from types import SimpleNamespace
import sys,json,os
import cv2
import numpy as np
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--diagnostic',choices=['calibrated_K','depth_units'])
mode=parser.parse_args().diagnostic
r=Path(__file__).resolve().parent
work=r.parents[1]
sys.path.insert(0,str(work/'openvo_repro'))
from run_kitti import inference_options
from my_inference_utils import InferenceVO_Util
from dataset import get_infer_data_info
seq='Street_02'
key='M2DGR'
k=json.loads((r/'estimated.json').read_text())
depth_name='depth_5hz'
prior_root=r/'priors'
if mode=='calibrated_K':
    import yaml
    section=(r/'calibration.txt').read_text().split('projection_parameters:')[1]
    d=yaml.safe_load(section)
    k={seq:[d[a] for a in ('fx','fy','cx','cy')]}
elif mode=='depth_units':
    depth_name='depth_200'
    prior_root=r/'priors_200'
    (r/depth_name).mkdir(exist_ok=True)
    for path in sorted((r/'depth_5hz').glob('*.png')):
        image=cv2.imread(str(path),-1)
        assert cv2.imwrite(str(r/depth_name/path.name),np.rint(image*(200./256.)).astype(np.uint16))

ts=np.loadtxt(r/'selected_ns.txt',dtype=np.int64)
for i in range(len(ts)):
    name=f'{i:06d}.png'
    d=cv2.imread(str(r/depth_name/name),-1)
    assert d is not None and d.dtype==np.uint16 and d.shape==(480,640) and d.max()>0,name
for loc,folder in [(r/'input','rgb_5hz'),(prior_root,depth_name)]:
    scene=loc/'sequences'/seq
    scene.mkdir(parents=True,exist_ok=True)
    link=scene/'image_2'
    if not link.exists(): link.symlink_to(r/folder)
repo=Path.home()/'OpenVO'
weights=repo/'model_ep-022.pt'
out=r/'experiment'
if mode: out=out/'diagnostics'/mode
target=out/key/repo.name/weights.stem
target.mkdir(parents=True,exist_ok=True)
args=SimpleNamespace(**inference_options(),n_processors=0,pretrained_flownet_path=str(repo),inference_data={},depth_units_per_meter=256.0,frame_timestamps_ns={key:{seq:str(r/'selected_ns.txt')}})
job=({key:[seq]},{key:str(r/'input')},{key:str(prior_root)},{key:k})
df=get_infer_data_info(args,*job)
np.testing.assert_allclose(df.time_freqs,1e9/np.diff(ts))
assert len(df)==len(ts)-1
print('pair frequencies',df.time_freqs.min(),df.time_freqs.max(),flush=True)
worker=InferenceVO_Util(args,str(r),str(out),str(weights),[job])
worker.runVO(0,1)
a=np.loadtxt(target/(seq+'.txt'));assert a.shape==(len(ts),12) and np.isfinite(a).all()
print(target, a.shape)
