import sys
import json
from pathlib import Path
import numpy as np

seq = sys.argv[1]
repo = Path.home() / 'OpenVO'
sys.path.insert(0, str(repo/'odom-eval'))
from kitti_odometry import KittiEvalOdom
root = Path('regional_trial')
gt = repo/'odom-eval/dataset/kitti/gt_poses'
base = repo/'results/KITTI_X/openvo_nusc_gt/model_ep-022'
if seq == '04':
    base = Path('runs/04_271frames_encoder16/KITTI_X/OpenVO/model_ep-022')

def positions(directory):
    a = np.loadtxt(directory/(seq+'.txt')).reshape(-1, 3, 4)
    assert np.isfinite(a).all()
    return a[:, :, 3]

truth = positions(gt)
report = {}
for label, d in [('openvo', base), ('fixed_50',Path('rotation_trial/fused')), ('fixed_100',Path('rotation_trial/geometry_rotation')), ('adaptive',root/'adaptive'), ('mean_weight',root/'mean_weight')]:
    if not (d/(seq+'.txt')).exists():
        continue
    pred = positions(d)
    assert pred.shape == truth.shape
    vals = KittiEvalOdom().eval(str(gt)+'/',str(d),alignment=None,seqs=[seq])[seq]
    row = dict(zip(('t_percent','rotation_deg_per_100m','ate_m','ase'),map(float,vals)))
    row['end_error_m'] = float(np.linalg.norm(pred[-1]-truth[-1]))
    row['length_m'] = float(np.linalg.norm(np.diff(pred,axis=0),axis=1).sum())
    report[label] = row
print(json.dumps(report,indent=2))
(root/(seq+'.json')).write_text(json.dumps(report,indent=2))
