import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path.home()/'OpenVO/src'))
import refine_translation as module
rng=np.random.default_rng(23)
k=np.array([[560.,0,320],[0,560.,240],[0,0,1.]])
x,y=np.meshgrid(np.arange(100,560,30),np.arange(100,400,30))
p=np.c_[x.ravel(),y.ravel()].astype(np.float32)
z=rng.uniform(2.,9.,len(p))
depth=np.zeros((480,640))
depth[p[:,1].astype(int),p[:,0].astype(int)]=z
xyz=np.linalg.solve(k,np.c_[p,np.ones(len(p))].T).T*z[:,None]
rvec=np.array([.01,-.03,.02])
tvec=np.array([.03,-.01,-.08])
q,_=cv2.projectPoints(xyz,rvec,tvec,k,None)
module.track_points=lambda first,second: (p,q[:,0].astype(np.float32))
pose,points,inliers=module.pnp_transform(None,None,depth,k)
expected=np.eye(4)
expected[:3,:3]=cv2.Rodrigues(rvec)[0]
expected[:3,3]=tvec
np.testing.assert_allclose(pose,np.linalg.inv(expected),atol=1e-6)
assert points==inliers==len(p)
assert module.pnp_transform(None,None,np.zeros_like(depth),k)[0] is None
print('Metric PnP direction and all-invalid depth checks passed.')
