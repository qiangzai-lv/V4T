"""Precompute the original ScanNet point-cloud normalization for all first views.

Run python -m tools.dataset_converters.prepare_scannet200_scales from V4T.
"""
import argparse
import json
import pickle
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from igdet.camera_alignment import load_axis_aligned_points
from igdet.embodiedscan_geometry import SCALE_VERSION, frame_signature
from igdet.joint_scan import scan_scene


@njit(nogil=True)
def mean_distances(points, transforms):
    # Same inverse rigid transform and mean norm as IGDet._resolve_scene_geometry.
    scales = np.empty(len(transforms), np.float32)
    for i, m in enumerate(transforms):
        total = 0.
        for x, y, z in points:
            a = m[0, 0]*x + m[0, 1]*y + m[0, 2]*z + m[0, 3]
            b = m[1, 0]*x + m[1, 1]*y + m[1, 2]*z + m[1, 3]
            c = m[2, 0]*x + m[2, 1]*y + m[2, 2]*z + m[2, 3]
            total += np.sqrt(a*a + b*b + c*c)
        scales[i] = total / len(points)
    return scales


def prepare(raw, root):
    scene = scan_scene(raw)
    key = scene['sample_idx']
    poses = np.asarray(raw['lidar2cam'], dtype=np.float64)
    align = np.asarray(raw['axis_align_matrix'], dtype=np.float32)
    points = load_axis_aligned_points(root / 'points' / (Path(key).name + '.bin'),
                                      raw.get('num_pts_feats', 6), align)
    transforms = np.linalg.inv(align.astype(np.float64) @ poses.astype(np.float32).astype(np.float64))
    scales = mean_distances(points, transforms)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f'Invalid point scale for {key}')
    return key, dict(frame_signature=frame_signature(scene, poses), scales=scales.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/ScanNet_processed_v2'))
    parser.add_argument('--output', type=Path, default=Path('data/embodiedscan/joint200/scannet200'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / 'scannet200'
        stage.mkdir()
        for split in ('train', 'val'):
            name = f'scannet200_infos_{split}_mvod.pkl'
            # Keep native annotation and scales together in a portable bundle.
            shutil.copyfile(args.root / 'scannet200' / name, stage / name)
            with (stage / name).open('rb') as f:
                data = pickle.load(f)['data_list']
            with ThreadPoolExecutor(args.workers) as pool:
                entries = dict(pool.map(partial(prepare, root=args.root), data))
            if len(entries) != len(data):
                raise ValueError('Duplicate ScanNet scenes')
            path = stage / f'scannet200_scales_{split}.json'
            path.write_text(json.dumps(dict(version=SCALE_VERSION, scenes=entries),
                                       allow_nan=False))
            print(split, len(entries), flush=True)
        stage.rename(args.output)


if __name__ == '__main__':
    main()
