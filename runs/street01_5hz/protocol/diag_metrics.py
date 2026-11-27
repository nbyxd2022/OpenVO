from pathlib import Path
import json
import numpy as np
from scipy.linalg import orthogonal_procrustes
r=Path(__file__).resolve().parent
out=r/'experiment'
t=np.loadtxt(r/'selected_ns.txt')*1e-9; gt=np.loadtxt(r/'street1.txt')
truth=np.stack([np.interp(t,gt[:,0],gt[:,i]-gt[0,i]) for i in (1,2,3)],axis=1)
import re
vals=re.search(r'data:\s*\[([^\]]+)\]',(r/'calibration.txt').read_text().split('lidar2camera:')[1]).group(1)
lever=np.linalg.inv(np.array([float(a) for a in vals.replace(chr(0xff0c),',').split(',')]).reshape(4,4))[:,3]
report={}
for mode in ('published','depth_units','calibrated_K'):
    folder=out if mode=='published' else out/'diagnostics'/mode
    p=np.loadtxt(folder/'M2DGR/OpenVO/model_ep-022/Street_01.txt').reshape(-1,3,4)
    pos=p@lever
    x=pos-pos.mean(0); y=truth-truth.mean(0)
    u,_,vt=np.linalg.svd(x.T@y)
    sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt)
    report[mode]={'length_m':float(np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()),'ATE_m':float(np.mean(np.sum((x@u@sign@vt-y)**2,axis=1))**0.5)}
np.testing.assert_allclose(report['published']['ATE_m'],json.loads((out/'metrics.json').read_text())['OpenVO']['ATE_m'])
(out/'diagnostics/metrics.json').write_text(json.dumps(report,indent=2))
print(report)
