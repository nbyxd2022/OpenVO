from pathlib import Path
import json
import cv2
import numpy as np

root=Path(__file__).resolve().parent
work=root.parent
prior_caches={ 'ours':root/'priors','author':work/'openvo_repro/priors' }
k={name:json.loads((base/'kitti_est_intrs.json').read_text())['04'] for name,base in prior_caches.items()}
a=prior_caches['author']/'depth_est_intrs/sequences/04/image_2'
b=prior_caches['ours']/'depth_est_intrs/sequences/04/image_2'
files=sorted(a.glob('*.png'))
assert len(files)==271
ratio=[]
relative_mae=[]
npixels=0
for file in files:
    x=cv2.imread(str(file),-1)
    y=cv2.imread(str(b/file.name),-1)
    assert x.dtype==y.dtype==np.uint16 and x.shape==y.shape
    valid=(x>0)&(y>0)
    npixels+=int(valid.sum())
    ratio.append(float(np.median(y[valid]/x[valid])))
    relative_mae.append(float(np.median(np.abs(y[valid].astype(float)-x[valid])/x[valid])))
base=work/'runs/04_271frames_encoder16'
outputs={'author_inputs':base}
for name in ('priors','replace_K','replace_depth'):
    outputs[name]=root/'runs'/name/base.name
normalized = root/'runs/normalized'/base.name
if (normalized/'metrics.json').is_file(): outputs['normalized'] = normalized
direct = root/'runs/direct_256'/base.name
if (direct/'metrics.json').is_file(): outputs['direct_256'] = direct
suffix='KITTI_X/OpenVO/model_ep-022/04.txt'
def xyz(filename):
    return np.loadtxt(filename).reshape(-1,3,4)[:,:,3]
ref=xyz(work.parent/'OpenVO'/'results/KITTI_X/openvo_nusc_gt/model_ep-022/04.txt')
report={'camera_parameters':k,'K_delta_px':(np.array(k['ours'])-k['author']).tolist(),
        'depth_joint_valid_pixels':npixels,
        'median_frame_generated_to_author_depth_ratio':float(np.median(ratio)),
        'median_frame_relative_abs_pixel_difference':float(np.median(relative_mae)),
        'runs':{}}
for name,path in outputs.items():
    pred=xyz(path/suffix)
    assert pred.shape==ref.shape
    metrics=json.loads((path/'metrics.json').read_text())
    metrics['trajectory_rmse_vs_author_output_m']=float(np.mean(np.sum((pred-ref)**2,axis=1))**.5)
    metrics['path_m']=float(np.linalg.norm(np.diff(pred,axis=0),axis=1).sum())
    report['runs'][name]=metrics
(root/'summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
