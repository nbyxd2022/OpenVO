from pathlib import Path
import json
import sys
import numpy as np

repo = Path.home() / 'OpenVO'
sys.path.insert(0, str(repo / 'data'))
from nusc_scene_map import nusc_scene_map

out = Path(__file__).resolve().parent
root = out.parents[1]
gt = np.loadtxt(root / 'street1.txt')
ns = np.loadtxt(root / 'selected_ns.txt', dtype=np.int64)
seconds = (ns - ns[0]) * 1e-9
truth = np.array([np.interp(seconds, gt[:,0]-ns[0]*1e-9, gt[:,k]-gt[0,k]) for k in range(1,4)]).T
target = np.linalg.norm(np.diff(truth,axis=0),axis=1)
motion_threshold = 0.05
def stats(distance, duration):
    active = distance > motion_threshold * duration
    return {'pairs':len(distance), 'moving_pairs':int(active.sum()),
            'distance_m_q10_q50_q90':np.quantile(distance,[.1,.5,.9]).tolist(),
            'moving_distance_m_q10_q50_q90':np.quantile(distance[active],[.1,.5,.9]).tolist(),
            'moving_speed_mps_q10_q50_q90':np.quantile(distance[active]/np.broadcast_to(duration,distance.shape)[active],[.1,.5,.9]).tolist(),
            'fraction_between_0.05_and_0.5_mps':float(np.mean(active & (distance <= .5*duration)))}
scenes = nusc_scene_map['singapore-onenorth']
by_gap = {1:[],2:[],3:[]}
used = []
for scene in scenes:
    path = repo / 'poses/NUSC' / f'{scene}.npy'
    if not path.is_file():
        continue
    labels = np.load(path)
    assert labels.shape[1] == 15
    assert np.max(np.abs(np.linalg.det(labels[:,6:].reshape(-1,3,3))-1.)) < .001
    world = [np.zeros(3)]
    rotation = np.eye(3)
    for row in labels:
        world.append(world[-1] + rotation @ row[:3])
        rotation = rotation @ row[6:].reshape(3,3)
    world = np.array(world)
    for gap in by_gap:
        by_gap[gap].append(np.linalg.norm(world[gap:]-world[:-gap],axis=1))
    used.append(scene)
assert len(used) == len(scenes)
stats_out = {'training_like_labels':len(used), 'street01':stats(target,np.diff(seconds))}
for gap, distances in by_gap.items():
    stats_out['nuScenes_%dHz'%(12//gap)] = stats(np.concatenate(distances),gap/12)
(out / 'motion.json').write_text(json.dumps(stats_out,indent=2))
print(json.dumps(stats_out,indent=2))
