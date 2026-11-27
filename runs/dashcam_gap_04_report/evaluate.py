from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parent
work=root.parent
repo=Path.home()/"OpenVO"
kept=np.loadtxt(root/"kept_frames.txt",dtype=int)
camera_t=np.loadtxt(Path.home()/"ov_ws/datasets/kitti/dataset/sequences/04/times.txt")
def poses(p):
    data=np.loadtxt(p).reshape(-1,3,4)
    t=np.tile(np.eye(4),(len(data),1,1))
    t[:,:3]=data
    return t
gt=poses(repo/"odom-eval/dataset/kitti/gt_poses/04.txt")[kept]
suffix=Path("KITTI_X/OpenVO/model_ep-022/04.txt")
truth=np.linalg.solve(gt[0],gt)
truth_rel=np.linalg.solve(truth[:-1],truth[1:])
limits=np.diff(kept)
report=dict(original_frames=len(camera_t), retained_frames=len(kept),
            duration_s=float(camera_t[kept[-1]]-camera_t[kept[0]]),
            gaps_frames={str(i):int((limits==i).sum()) for i in np.unique(limits)},
            dt_range_s=[float(x) for x in np.quantile(np.diff(camera_t[kept]),[0,1])], runs={})
paths = {label:poses(root/label/suffix) for label in ("observed","fixed_10hz","fixed_average_hz")}
paths["full_input_reference"] = poses(work/"runs/04_271frames_encoder16"/suffix)[kept]
distance=lambda x: float(np.linalg.norm(np.diff(x[:,:3,3],axis=0),axis=1).sum())
report["matched_reference_path_m"]=distance(truth)
for label,p in paths.items():
    assert p.shape==truth.shape and np.isfinite(p).all()
    p=np.linalg.solve(p[0],p)
    rel=np.linalg.solve(p[:-1],p[1:])
    e=np.linalg.solve(truth_rel,rel)
    err=np.linalg.norm(e[:,:3,3],axis=1)
    r=np.degrees(np.arccos(np.clip((np.trace(e[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
    report["runs"][label]=dict(ATE_m=float(np.sqrt(np.mean(np.sum((p[:,:3,3]-truth[:,:3,3])**2,axis=1)))),
      path_m=distance(p), skipped_pair_translation_mae_m=float(err[limits>1].mean()),
      skipped_pair_rotation_mae_deg=float(r[limits>1].mean()),
      per_gap_translation_mae_m={str(i):float(err[limits==i].mean()) for i in np.unique(limits)})
(root/"metrics.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
