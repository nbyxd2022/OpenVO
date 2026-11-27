import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

seq=sys.argv[1]
repo=Path.home()/'OpenVO'
root=Path('regional_trial')
def steps(path):
    data=np.loadtxt(path).reshape(-1,3,4)
    rotations=data[:,:,:3]
    return np.linalg.solve(rotations[:-1],rotations[1:])
def angles(a,b):
    return np.degrees([np.linalg.norm(cv2.Rodrigues(x.T@y)[0]) for x,y in zip(a,b)])
base=repo/f'results/KITTI_X/openvo_nusc_gt/model_ep-022/{seq}.txt'
if seq=='04':
    base=Path('runs/04_271frames_encoder16/KITTI_X/OpenVO/model_ep-022/04.txt')
gt=steps(repo/f'odom-eval/dataset/kitti/gt_poses/{seq}.txt')
trace=pd.read_csv(root/f'adaptive/{seq}.csv')
trace['net_error_deg']=angles(steps(base),gt)
trace['geo_error_deg']=angles(steps(Path(f'rotation_trial/geometry_rotation/{seq}.txt')),gt)
trace['advantage_deg']=trace.net_error_deg-trace.geo_error_deg
gated=trace[trace.accepted==1]
both=gated.dropna(subset=['regional_disagreement_deg'])
def describe(df):
    return dict(n=len(df),geo_wins=float((df.advantage_deg>0).mean()),mean_advantage_deg=float(df.advantage_deg.mean()),median_geo_err_deg=float(df.geo_error_deg.median()),median_net_err_deg=float(df.net_error_deg.median()))
report=dict(seq=seq,accepted=len(gated),region_valid=len(both),mean_gate_weight=float(gated.geometry_weight.mean()),all=describe(gated),quartiles=[])
for _, group in both.groupby(pd.qcut(both.regional_disagreement_deg,4),observed=True):
    report['quartiles'].append(dict(upper_disagreement_deg=float(group.regional_disagreement_deg.max()),**describe(group)))
report['spearman_spread_vs_geo_error']=float(both.regional_disagreement_deg.rank().corr(both.geo_error_deg.rank()))
report['spearman_spread_vs_geo_advantage']=float(both.regional_disagreement_deg.rank().corr(both.advantage_deg.rank()))
(root/f'{seq}_signal.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report,indent=2))
