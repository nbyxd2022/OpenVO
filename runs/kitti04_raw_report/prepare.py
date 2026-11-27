from pathlib import Path
import json
import time
import numpy as np
from depth_processor import Depth_Processor

root=Path(__file__).resolve().parent
rgb=root.parent/'priors/sequences/04/image_2'
depth=root/'priors/depth_est_intrs/sequences/04/image_2'
depth.mkdir(parents=True,exist_ok=True)
rgb_names=sorted(rgb.glob('*.png'))
assert len(rgb_names)==271
preprocessor=Depth_Processor(str(root))
start=time.perf_counter()
intrinsics=preprocessor.process_intrinsic(str(rgb))
assert np.isfinite(intrinsics).all() and min(intrinsics[:2])>0
(root/'priors/kitti_est_intrs.json').write_text(json.dumps({'04':intrinsics},indent=2))
print('own K',intrinsics,'seconds',round(time.perf_counter()-start,2),flush=True)
start=time.perf_counter()
preprocessor.process_depth(str(rgb),intrinsics,str(depth))
assert sorted(p.name for p in depth.glob('*.png')) == [p.name for p in rgb_names]
print('depth seconds',round(time.perf_counter()-start,2),flush=True)
