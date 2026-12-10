"""Prepare EmbodiedScan scales from calibrated RGB-D via python -m.

Run from the V4T root:
    python -m tools.dataset_converters.prepare_embodiedscan_scales
"""

import argparse
import json
import os
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image

from igdet.embodiedscan_geometry import (
    DEPTH_DIVISORS, SCALE_VERSION, camera_intrinsics, camera_scales,
    frame_signature, unproject_depth)


def prepare_scene(scene, data_root, depth_views, max_points):
    scene_id = scene['sample_idx']
    divisor = DEPTH_DIVISORS[scene_id.split('/')[0]]
    frames = scene['images']
    poses = np.asarray([frame['cam2global'] for frame in frames], dtype=np.float64)
    if (poses.shape != (len(frames), 4, 4) or not len(frames)
            or not np.isfinite(poses).all()):
        raise ValueError(f'{scene_id}: missing or invalid camera poses')

    preferred = np.linspace(0, len(frames) - 1, min(depth_views, len(frames)),
                            dtype=np.int64)
    selected = set(preferred)
    remaining = (i for i in range(len(frames)) if i not in selected)
    clouds = []
    per_view_budget = max(1, max_points // depth_views)
    for i in chain(preferred, remaining):
        frame = frames[i]
        try:
            with Image.open(data_root / frame['depth_path']) as image:
                depth = np.asarray(image)
            if depth.ndim != 2:
                raise ValueError('expected a single-channel depth map')
            intrinsic = camera_intrinsics(scene, frame, depth=True)
            points = unproject_depth(depth, intrinsic, poses[i], divisor)
            if not len(points):
                points = unproject_depth(depth, intrinsic, poses[i], divisor, stride=1)
        except (OSError, ValueError) as error:
            raise ValueError(f'{scene_id}: cannot use {frame["depth_path"]}: {error}') from error
        if len(points):
            ids = np.linspace(0, len(points) - 1, min(len(points), per_view_budget),
                              dtype=np.int64)
            clouds.append(points[ids])
        if len(clouds) == min(depth_views, len(frames)):
            break

    if not clouds:
        raise ValueError(f'{scene_id}: no valid metric depth points')
    scales = camera_scales(np.concatenate(clouds), poses[:, :3, 3])
    return scene_id, dict(frame_signature=frame_signature(scene, poses),
                          scales=scales.tolist(), depth_views=len(clouds))


def prepare_split(data_root, ann_file, output_file, depth_views, max_points, workers):
    with ann_file.open('rb') as stream:
        annotations = pickle.load(stream)
    scenes = annotations['data_list']
    prepare = partial(prepare_scene, data_root=data_root, depth_views=depth_views,
                      max_points=max_points)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        entries = {}
        for i, (scene_id, entry) in enumerate(executor.map(prepare, scenes), 1):
            if scene_id in entries:
                raise ValueError(f'duplicate scene ID: {scene_id}')
            entries[scene_id] = entry
            if i % 250 == 0:
                print(f'{ann_file.stem}: {i:,}/{len(scenes):,} scene scales', flush=True)
    payload = dict(version=SCALE_VERSION, depth_views=depth_views,
                   max_points=max_points, scenes=entries)
    with tempfile.NamedTemporaryFile(mode='w', dir=output_file.parent,
                                     encoding='utf-8', delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, allow_nan=False, separators=(',', ':'))
            os.fchmod(stream.fileno(), ann_file.stat().st_mode & 0o666)
            stream.close()
            temp.replace(output_file)
        finally:
            temp.unlink(missing_ok=True)
    print(f'{output_file}: {len(entries):,} scenes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--ann-dir', type=Path,
                        help='Defaults to full_prepared_aabb inside the data root.')
    parser.add_argument('--output-dir', type=Path, help='Defaults to the annotation directory.')
    splits = ('train', 'val', 'test')
    parser.add_argument('--splits', nargs='+', choices=splits, default=splits)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--depth-views', type=int, default=8)
    parser.add_argument('--max-points', type=int, default=4096)
    args = parser.parse_args()
    if not (args.workers >= 1 and args.max_points >= args.depth_views >= 1):
        parser.error('expected workers >= 1 and max-points >= depth-views >= 1')
    ann_dir = args.ann_dir or args.data_root / 'full_prepared_aabb'
    output_dir = args.output_dir or ann_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in dict.fromkeys(args.splits):
        prepare_split(args.data_root, ann_dir / f'embodiedscan_infos_{split}.pkl',
                      output_dir / f'embodiedscan_scales_{split}.json',
                      args.depth_views, args.max_points, args.workers)


if __name__ == '__main__':
    main()
