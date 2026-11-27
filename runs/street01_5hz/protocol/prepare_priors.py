from pathlib import Path
import json
import numpy as np
from depth_processor import Depth_Processor
root=Path(__file__).resolve().parent
rgb=root/'rgb_5hz'
depth=root/'depth_5hz'
prefix=root/'calibration_prefix'
for d in (rgb,depth,prefix): d.mkdir(exist_ok=True)
frames=sorted((root/'rgb').glob('*.png'))
ts=np.loadtxt(root/'image_ns.txt',dtype=np.int64)
assert len(frames)==len(ts)==795 and np.all(np.diff(ts)>0)
for i,path in enumerate(frames[::3]):
    for directory in ([rgb,prefix] if i<16 else [rgb]):
        dest=directory/f'{i:06d}.png'
        if not dest.exists(): dest.symlink_to(path)
np.savetxt(root/'selected_ns.txt',ts[::3],fmt='%d')
d=Depth_Processor(root=str(root))
intr=d.process_intrinsic(str(prefix))
assert np.isfinite(intr).all() and min(intr[:2])>0
(root/'estimated.json').write_text(json.dumps({'Street_01':intr}))
print('estimated intrinsics',intr,flush=True)
d.process_depth(str(rgb),intr,str(depth))
