from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parent
source=root/'priors'
target=root/'normalized'
depth='depth_est_intrs/sequences/04/image_2'
(target/depth).mkdir(parents=True,exist_ok=True)
calibration=target/'kitti_est_intrs.json'
if not calibration.exists():
    calibration.symlink_to(source/calibration.name)
for path in sorted((source/depth).glob('*.png')):
    values=cv2.imread(str(path),-1)
    assert values.dtype==np.uint16
    encoded=np.rint(values.astype(np.float32)*(200./256.)).astype(np.uint16)
    assert cv2.imwrite(str(target/depth/path.name),encoded)
