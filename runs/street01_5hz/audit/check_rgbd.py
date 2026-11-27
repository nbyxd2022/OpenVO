"""An independent RGB-D check of the recorded camera motion, not model input."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
import rosbag
import yaml

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(Path.home() / 'OpenVO/src'))
from refine_rotation import track_points

cv2.setNumThreads(2)
stamps = np.loadtxt(root / 'selected_ns.txt', dtype=np.int64)
cal = yaml.safe_load((root / 'calibration.txt').read_text().split('projection_parameters:')[1])
k = np.array([[cal['fx'],0,cal['cx']], [0,cal['fy'],cal['cy']], [0,0,1.]])
k_inv = np.linalg.inv(k)
values = {}
topic = '/camera/aligned_depth_to_color/image_raw'
with rosbag.Bag(str(root / 'street1.bag')) as bag:
    for _, msg, _ in bag.read_messages(topics=[topic]):
        t = msg.header.stamp.to_nsec()
        at = int(np.searchsorted(stamps, t))
        candidates = range(max(0, at-1), min(len(stamps), at+1))
        i = min(candidates, key=lambda i: abs(int(stamps[i])-t))
        dt = abs(int(stamps[i])-t)
        if dt > 20000000 or (i in values and dt >= values[i][0]):
            continue
        assert msg.encoding in ('16UC1', 'mono16') and (msg.width,msg.height)==(640,480)
        dtype = '>u2' if msg.is_bigendian else '<u2'
        pixels = np.frombuffer(msg.data,dtype=dtype).reshape(msg.height,msg.step//2)[:, :msg.width]
        values[i] = (dt, pixels.astype(np.float32)*0.001)

gt = np.loadtxt(root / 'street1.txt')
dt = (stamps-stamps[0])*1e-9
gt_t = gt[:,0]-stamps[0]*1e-9
g = np.stack([np.interp(dt, gt_t, gt[:,i]-gt[0,i]) for i in (1,2,3)],axis=1)
p = np.loadtxt(root/'experiment/M2DGR/OpenVO/model_ep-022/Street_01.txt').reshape(-1,3,4)[:,:,3]
success = []
ratios = []
first = cv2.imread(str(root/'rgb_5hz/000000.png'),0)
for i in range(len(stamps)-1):
    current = cv2.imread(str(root/'rgb_5hz'/f'{i+1:06d}.png'),0)
    if i in values:
        _, depth = values[i]
        estimated = cv2.imread(str(root/'depth_5hz'/f'{i:06d}.png'),-1)/256.
        valid = (depth >= 0.35) & (depth <= 4.0)
        if valid.sum() >= 500:
            ratios.append(float(np.median(estimated[valid]/depth[valid])))
        a,b=track_points(first,current)
        u,v=np.rint(a).astype(np.int32).T
        z=depth[v,u]
        keep=(z>=.35)&(z<=4.)
        if keep.sum() >= 40:
            x=(np.c_[a[keep], np.ones(keep.sum())] @ k_inv.T)*z[keep,None]
            ok,_,translation,inliers=cv2.solvePnPRansac(x,b[keep],k,None,
                iterationsCount=150,reprojectionError=1.0,flags=cv2.SOLVEPNP_EPNP)
            if ok and len(inliers)>=max(35,0.5*keep.sum()):
                success.append((i,float(np.linalg.norm(translation))))
    first = current

pairs = np.array([i for i,_ in success],dtype=int)
stats = {
  'matched_depth':len(values),
  'median_rgb_depth_gap_ms':float(np.median([v[0] for v in values.values()])*1e-6),
  'median_per_frame_estimated_to_sensor_depth_ratio':float(np.median(ratios)),
  'depth_ratio_frames':len(ratios),
  'accepted_pnp_pairs':len(pairs),
  'pnp_distance_m':sum(v for _,v in success),
  'rtk_distance_on_accepted_pairs_m':float(np.linalg.norm(g[pairs+1]-g[pairs],axis=1).sum()),
  'openvo_distance_on_accepted_pairs_m':float(np.linalg.norm(p[pairs+1]-p[pairs],axis=1).sum()),
}
(out/'rgbd.json').write_text(json.dumps(stats,indent=2))
for condition in ('globally_rescaled', 'sensor_hybrid'):
    folder = root / condition
    folder.mkdir(exist_ok=True)
    for i in range(len(stamps)):
        name = f'{i:06d}.png'
        predicted = cv2.imread(str(root/'depth_5hz'/name),-1) / (
            256. * stats['median_per_frame_estimated_to_sensor_depth_ratio'])
        if i in values and condition == 'sensor_hybrid':
            measured = values[i][1]
            mask = (measured >= .35) & (measured <= 4.)
            predicted[mask] = measured[mask]
        encoded = np.clip(np.rint(predicted*200.),0,65535).astype(np.uint16)
        assert cv2.imwrite(str(folder/name),encoded)

print(json.dumps(stats,indent=2))
