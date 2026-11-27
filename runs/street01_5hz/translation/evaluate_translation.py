"""Evaluate full Street_01 trajectories against the common RTK reference."""
import csv
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
root = out.parents[1]
stamps = np.loadtxt(root/'selected_ns.txt', dtype=np.int64)
t = (stamps-stamps[0])*1e-9
reference = np.loadtxt(root/'street1.txt')
reference_t = reference[:,0]-stamps[0]*1e-9
assert reference_t[0] <= t[0] <= t[-1] <= reference_t[-1]
g = np.array([np.interp(t,reference_t,reference[:,i]-reference[0,i]) for i in (1,2,3)]).T
calibration = (root/'calibration.txt').read_text().split('lidar2camera:')[1]
record = re.search(r'data:\s*\[([^\]]+)\]',calibration).group(1).replace(chr(0xff0c),',')
lidar_in_camera = np.linalg.inv(np.array([float(x) for x in record.split(',')]).reshape(4,4))[:,3]
distance = lambda xyz: np.linalg.norm(np.diff(xyz,axis=0),axis=1)
def position_rmse(xyz):
    x, y = xyz-xyz.mean(0), g-g.mean(0)
    u, _, vt = np.linalg.svd(x.T@y)
    sign = np.diag([1.,1.,np.linalg.det(u@vt)])
    residual = x@u@sign@vt-y
    return float(np.mean(np.sum(residual**2,axis=1))**0.5)

with (out/'steps.csv').open() as f:
    diagnostic = list(csv.DictReader(f))
accepted = np.array([bool(row['pnp_m']) for row in diagnostic])
report = {'rtk_path_m':float(distance(g).sum()),
          'frames':int(len(stamps)), 'pnp_accepted_pairs':int(accepted.sum()),
          'fallback_on_moving_pairs':int(np.sum(~accepted & (distance(g)/np.diff(t) >= .05)))}
keyframe_gaps = np.array([int(row['keyframe_gap']) for row in diagnostic])
report['keyframe_recovered_failed_pairs'] = int(np.sum(~accepted & (keyframe_gaps > 0)))
report['keyframe_accepted_pairs'] = int(np.sum(keyframe_gaps > 0))
gt_chord = np.linalg.norm(g[5:]-g[:-5],axis=1)
fig,ax=plt.subplots(figsize=(8,4.4),constrained_layout=True)
ax.plot(t,np.r_[0,np.cumsum(distance(g))],label='RTK reference',color='black')
paths = {
    'OpenVO':root/'experiment/M2DGR/OpenVO/model_ep-022/Street_01.txt',
    'PnP with hold':out/'pnp_hold.txt',
    'PnP with OpenVO fallback':out/'pnp_translation_openvo_fallback.txt',
    'PnP with scaled fallback':out/'pnp_translation_scaled_fallback.txt',
    'PnP with short keyframes':out/'pnp_keyframe_hold.txt',
}
for label,path in paths.items():
    poses=np.loadtxt(path).reshape(-1,3,4)
    assert len(poses)==len(stamps) and np.isfinite(poses).all()
    xyz = poses@lidar_in_camera
    step = distance(xyz)
    report[label] = {
        'ATE_m':position_rmse(xyz), 'path_m':float(step.sum()),
        '1s_displacement_MAE_m':float(np.abs(np.linalg.norm(xyz[5:]-xyz[:-5],axis=1)-gt_chord).mean()),
        'path_on_failed_pairs_m':float(step[~accepted].sum()),
    }
    ax.plot(t,np.r_[0,np.cumsum(step)],label=label)
report['rtk_path_on_failed_pairs_m']=float(distance(g)[~accepted].sum())
ax.set(xlabel='Time (s)',ylabel='Accumulated distance (m)',title='Street_01 | full-sequence translation controls')
ax.grid(alpha=.2)
ax.legend()
fig.savefig(out/'comparison.png',dpi=160)
(out/'metrics.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
