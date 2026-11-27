"""Check meter-scale PnP using only RGB and OpenVO's visual priors."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0,str(Path.home()/'OpenVO/src'))
from refine_rotation import track_points

cv2.setNumThreads(2)
cv2.setRNGSeed(0)
fx,fy,cx,cy = json.loads((root/'estimated.json').read_text())['Street_01']
k = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
k_inv = np.linalg.inv(k)
ns = np.loadtxt(root/'selected_ns.txt',dtype=np.int64)
seconds=(ns-ns[0])*1e-9
gt = np.loadtxt(root/'street1.txt')
xyz=np.array([np.interp(seconds,gt[:,0]-ns[0]*1e-9,gt[:,j]-gt[0,j]) for j in range(1,4)]).T
g = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
net = np.linalg.norm(np.load(root/'experiment/audit/observed.npy'),axis=1)
first=cv2.imread(str(root/'rgb_5hz/000000.png'),0)
result=[]
for i in range(len(net)):
    second=cv2.imread(str(root/'rgb_5hz'/f'{i+1:06d}.png'),0)
    p,q=track_points(first,second)
    first=second
    depth=cv2.imread(str(root/'depth_5hz'/f'{i:06d}.png'),-1)/256.
    u,v=np.rint(p).astype(np.int32).T
    z=depth[v,u]
    keep=(z>=0.35)&(z<=30.)
    if keep.sum()<40:
        continue
    points=(np.c_[p[keep],np.ones(keep.sum())]@k_inv.T)*z[keep,None]
    ok,_,tr,inliers=cv2.solvePnPRansac(points,q[keep],k,None,iterationsCount=150,
                                      reprojectionError=1.,flags=cv2.SOLVEPNP_EPNP)
    if ok and len(inliers)>=max(35,0.5*keep.sum()):
        result.append((i,float(np.linalg.norm(tr))))
indexes=np.array([i for i,_ in result],dtype=int)
pnp=np.array([d for _,d in result])
mae=lambda x,y: float(np.mean(np.abs(x-y)))
report={'accepted_pairs':len(indexes), 'all_pairs':len(net),
        'accepted_distance_m': {'mono_pnp':float(pnp.sum()),'rtk':float(g[indexes].sum()), 'openvo':float(net[indexes].sum())},
        'accepted_pair_distance_mae_m':{'mono_pnp':mae(pnp,g[indexes]), 'openvo':mae(net[indexes],g[indexes])}}
(out/'mono_pnp.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
