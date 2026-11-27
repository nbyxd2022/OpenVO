from pathlib import Path
import json
import cv2
import numpy as np
import rosbag

out = Path(__file__).resolve().parent
root = out.parents[1]
rgb_topic = '/camera/color/image_raw'
odom_topic = '/odom'
depth_topic = '/camera/aligned_depth_to_color/image_raw'
rgb = []
receipt = []
odom = []
depth = []
with rosbag.Bag(str(root / 'street1.bag')) as bag:
    for topic, message, arrival in bag.read_messages(topics=[rgb_topic, odom_topic, depth_topic]):
        header = message.header.stamp.to_nsec()
        if topic == rgb_topic:
            if len(rgb) % 150 == 0:
                raw = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
                raw = raw[:, :message.width * 3].reshape(message.height, message.width, 3)
                assert message.encoding == 'rgb8'
                img = cv2.imread(str(root / 'rgb' / f'{len(rgb):06d}.png'))
                np.testing.assert_array_equal(raw, img[:, :, ::-1])
            rgb.append(header)
            receipt.append(arrival.to_nsec())
        elif topic == odom_topic:
            p = message.pose.pose.position
            odom.append((header, p.x, p.y, p.z))
        elif topic == depth_topic:
            depth.append(header)
rgb = np.array(rgb, dtype=np.int64)
selected = np.loadtxt(root / 'selected_ns.txt', dtype=np.int64)
np.testing.assert_array_equal(rgb[::3], selected)
dt = (selected - selected[0]) * 1e-9
gt = np.loadtxt(root / 'street1.txt')
gt_t = gt[:, 0] - selected[0]*1e-9
gt_xyz = np.stack([np.interp(dt, gt_t, gt[:, i] - gt[0, i]) for i in range(1, 4)], axis=1)
odom = np.array(odom)
assert np.all(np.diff(odom[:, 0]) >= 0)
overlap = (selected >= odom[0, 0]) & (selected <= odom[-1, 0])
assert overlap.sum() > 2
print('odom overlap', overlap.sum(), 'out of', len(selected))
odom_xyz = np.stack([np.interp(dt, (odom[:, 0] - selected[0]) * 1e-9, odom[:, i]) for i in range(1, 4)], axis=1)
length = lambda x: float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())
camera = np.loadtxt(root / 'experiment/M2DGR/OpenVO/model_ep-022/Street_01.txt').reshape(-1,3,4)[:, :, 3]
gt_steps = np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1)
pred_steps = np.linalg.norm(np.diff(camera, axis=0), axis=1)
speed = gt_steps / np.diff(dt)
strata = {}
for label, mask in [('near_stop', speed < 0.05), ('moving', speed >= 0.05)]:
    strata[label] = {'n_pairs': int(mask.sum()), 'gt_m': float(gt_steps[mask].sum()),
                     'camera_m': float(pred_steps[mask].sum())}
report = {'gt_path_m': length(gt_xyz), 'wheel_odom_path_m': length(odom_xyz[overlap]),
          'rtk_path_during_odom_overlap_m': length(gt_xyz[overlap]),
          'wheel_odom_overlap_frames': int(overlap.sum()),
          'camera_path_m': length(camera), 'camera_net_displacement_m': float(np.linalg.norm(camera[-1] - camera[0])),
          'gt_net_displacement_m': float(np.linalg.norm(gt_xyz[-1] - gt_xyz[0])),
          'timestamp_checks': {'images': len(rgb), 'selected': len(selected),
                               'header_vs_record_max_abs_s': float(np.abs(rgb - np.array(receipt)).max() * 1e-9),
                               'sensor_depth_images': len(depth)},
          'split_at_gt_0.05_mps': strata}
(out / 'input_checks.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
