from pathlib import Path
import csv,json,re
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
out=root/'experiment'
ns=np.loadtxt(root/'selected_ns.txt',dtype=np.int64)
t=ns*1e-9
gt=np.loadtxt(root/'street1.txt')
assert np.all(np.diff(gt[:,0])>0) and gt[0,0]<=t[0] and t[-1]<=gt[-1,0]
truth=np.stack([np.interp(t,gt[:,0],gt[:,i]-gt[0,i]) for i in (1,2,3)],axis=1)
att=Slerp(gt[:,0]-gt[0,0],Rotation.from_quat(gt[:,4:8]))(t-gt[0,0])
def angles(rot):
    return np.degrees((rot[:-5].inv()*rot[5:]).magnitude())
true_angles=angles(att)
cal=(root/'calibration.txt').read_text().split('lidar2camera:',1)[1]
values=re.search(r'data:\s*\[([^\]]+)\]',cal).group(1)
T_lidar_camera=np.array([float(x) for x in values.replace(chr(0xff0c),',').split(',')]).reshape(4,4)
np.testing.assert_allclose(np.linalg.det(T_lidar_camera[:3,:3]),1.,atol=1e-6)
T_camera_lidar=np.linalg.inv(T_lidar_camera)
def steps(x): return np.linalg.norm(np.diff(x,axis=0),axis=1)
def align(x,y):
    xc=x-x.mean(0);yc=y-y.mean(0)
    u,_,vt=np.linalg.svd(xc.T@yc)
    s=np.eye(3);s[-1,-1]=np.linalg.det(u@vt)
    return xc@u@s@vt+y.mean(0)
metrics={'n':len(ns),'duration_s':float(t[-1]-t[0]),'reference_length_m':float(steps(truth).sum()),'reference_displacement_m':float(np.linalg.norm(truth[-1]-truth[0])), 'estimated_intrinsics':json.loads((root/'estimated.json').read_text()),'alignment':'Per trajectory SE(3), unit scale; predicted LiDAR origin, RTK receiver approximated by LiDAR origin.'}
fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
ax.plot(t-t[0],np.r_[0,np.cumsum(steps(truth))],color='black',label='RTK')
for name,p,color in [('OpenVO',out/'M2DGR/OpenVO/model_ep-022/Street_01.txt','#b56539'),('fixed_50',out/'fused.txt','#147c83')]:
    a=np.loadtxt(p).reshape(-1,3,4)
    assert len(a)==len(ns) and np.isfinite(a).all()
    x=(a@T_camera_lidar)[:,:,3]
    aligned=align(x,truth)
    err=np.linalg.norm(aligned-truth,axis=1)
    chord=lambda z: np.linalg.norm(z[5:]-z[:-5],axis=1)
    camera_err=align(a[:,:,3],truth)-truth
    metrics[name]={'ATE_m':float(np.mean(err**2)**0.5),'aligned_endpoint_error_m':float(err[-1]),'path_length_m':float(steps(x).sum()),'one_second_chord_MAE_m':float(np.abs(chord(x)-chord(truth)).mean()),'one_second_rotation_magnitude_MAE_deg':float(np.abs(angles(Rotation.from_matrix(a[:,:,:3]))-true_angles).mean()),'uncorrected_camera_position_proxy_RMSE_m':float(np.mean(np.sum(camera_err**2,axis=1))**0.5)}
    ax.plot(t-t[0],np.r_[0,np.cumsum(steps(x))],color=color,label=name)
    bx.plot(t-t[0],err,color=color,label=name)
with (out/'fused.csv').open() as f: rows=list(csv.DictReader(f))
metrics['accepted_pairs']=sum(int(row['accepted']) for row in rows)
metrics['pairs']=len(rows)
tracks=np.array([int(row['tracks']) for row in rows])
inliers=np.array([int(row['inliers']) for row in rows])
metrics['median_tracks']=float(np.median(tracks))
metrics['median_pose_inliers']=float(np.median(inliers))
metrics['below_support_threshold']=int(np.sum(inliers<np.maximum(35,0.25*tracks)))
metrics['rotation_disagreement_gt5deg']=sum(float(row['disagreement_deg'] or 0)>5 for row in rows)

for a in (ax,bx): a.set_xlabel('Image time (s)');a.grid(alpha=.2);a.legend(fontsize=8)
ax.set_ylabel('Accumulated distance (m)');bx.set_ylabel('Position error after rigid alignment (m)')
fig.suptitle('M2DGR-plus Street_01 | frozen OpenVO, 5 Hz')
fig.savefig(out/'comparison.png',dpi=160)
(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
