"""Measure the checkpoint's raw translation on identical and real frame pairs."""
from pathlib import Path
import json
import time
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import torch

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root.parents[1] / 'openvo_repro'))

from run_kitti import inference_options
from dataset import InferDataset
from my_inference_utils import InferenceVO_Util
from torch.utils.data import DataLoader

repo = Path.home() / 'OpenVO'
options = SimpleNamespace(**inference_options(), n_processors=0,
                          pretrained_flownet_path=str(repo), inference_data={})
assert options.velocity_target is False
worker = InferenceVO_Util(options, str(root), str(out), str(repo / 'model_ep-022.pt'), [])
stamps = np.loadtxt(root / 'selected_ns.txt', dtype=np.int64)
freq = 1e9 / np.diff(stamps)
camera = json.loads((root / 'estimated.json').read_text())['Street_01']
img = [str(root / 'rgb_5hz' / f'{i:06d}.png') for i in range(len(stamps))]
dep = [str(root / 'depth_5hz' / f'{i:06d}.png') for i in range(len(stamps))]

def predict(label, first, second, hz, batch_size=16, intr=camera, depths=dep):
    frame_pairs = list(zip(first, second))
    table = pd.DataFrame({
        'imgs_paths': [(img[i], img[j]) for i, j in frame_pairs],
        'depth_paths': [(depths[i], depths[j]) for i, j in frame_pairs],
        'intrinsics': [intr] * len(first), 'time_freqs': np.broadcast_to(hz, (len(first),)),
        'scene_poses': np.zeros(len(first)),
    })
    data = InferDataset(table, (options.img_h, options.img_w))
    result = []
    start = time.perf_counter()
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=batch_size):
            translation, _ = worker.model(*(tensor.cuda() for tensor in batch[1:-1]))
            result.append(translation[:, :3].cpu().numpy())
    result = np.concatenate(result)
    np.save(out / (label + '.npy'), result)
    print(label, 'frames', len(result), 'raw_path_m', float(np.linalg.norm(result, axis=1).sum()),
          'seconds', round(time.perf_counter() - start, 2), flush=True)
    return result

first = np.arange(len(freq))
second = first + 1
if '--depth-controls' in sys.argv:
    import yaml
    cal = yaml.safe_load((root / 'calibration.txt').read_text().split('projection_parameters:')[1])
    calibrated = [cal[key] for key in ('fx', 'fy', 'cx', 'cy')]
    for label in ('globally_rescaled', 'sensor_hybrid'):
        depth_paths = [str(root / label / f'{i:06d}.png') for i in range(len(stamps))]
        predict(label, first, second, freq, intr=calibrated, depths=depth_paths)
    sys.exit(0)

static = np.repeat([0, 35, 90, 180], 16)
predict('identical_5hz', static, static, 5.0)
actual = predict('observed', first, second, freq)
poses = np.loadtxt(root / 'experiment/M2DGR/OpenVO/model_ep-022/Street_01.txt').reshape(-1, 3, 4)
original = np.linalg.solve(poses[:-1, :3, :3], np.diff(poses[:, :, 3], axis=0)[..., None])[..., 0]
np.testing.assert_allclose(actual, original, rtol=0, atol=3e-4)
predict('nominal_5hz', first, second, 5.0)
predict('nominal_4hz', first, second, 4.0)
predict('nominal_6hz', first, second, 6.0)
predict('batch_1', first, second, freq, batch_size=1)
import yaml
cal = yaml.safe_load((root / 'calibration.txt').read_text().split('projection_parameters:')[1])
corrected_depth = [str(root / 'depth_200' / f'{i:06d}.png') for i in range(len(stamps))]
predict('calibrated_k_and_depth_units', first, second, freq,
        intr=[cal[a] for a in ('fx', 'fy', 'cx', 'cy')], depths=corrected_depth)
