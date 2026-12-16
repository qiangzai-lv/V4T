"""Prepare HouseCat6D scene AABBs and calibrated reference scales for Joint246."""
import argparse
import json
import pickle
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from igdet.embodiedscan_geometry import (
    DEPTH_DIVISORS, SCALE_VERSION, camera_intrinsics, camera_scales, frame_signature,
    unproject_depth)
from igdet.housecat6d_classes import (
    HOUSE_CATEGORIES, HOUSE_LABELS, HOUSE_SCENES, JOINT246_CLASSES, house_label)


def rigid_pose(path, *, tolerance=1e-5):
    pose = np.loadtxt(path)
    if pose.shape != (4, 4):
        raise ValueError(f'Invalid pose shape: {path}')
    rotation = pose[:3, :3]
    if (not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1]) or
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=tolerance, rtol=0) or
            abs(np.linalg.det(rotation) - 1) > tolerance):
        raise ValueError(f'Invalid rigid transform: {path}')
    return pose


def mesh_aabb(path, pose):
    # OBJ vertices and translations are already in metres. Rotate the mesh,
    # not the corners of its local bounding box.
    with path.open('rb') as stream:
        vertices = np.loadtxt((row for row in stream if row.startswith(b'v ')),
                              usecols=(1, 2, 3), ndmin=2)
    xyz = vertices @ pose[:3, :3].T + pose[:3, 3]
    lo, hi = xyz.min(0), xyz.max(0)
    if not np.isfinite(xyz).all() or not np.all(hi > lo):
        raise ValueError(f'Invalid mesh: {path}')
    return np.r_[(lo + hi) / 2, hi - lo].tolist()


def instances(root, scene):
    objects = []
    for line in (scene / 'meta.txt').read_text().splitlines():
        if not line.strip():
            continue
        index, category, model = line.split()
        category = int(category)
        label = house_label(category, model)
        if Path(model).name != model:
            raise ValueError(f'Unexpected model name: {model}')
        # Two scene03 object rotations deviate from orthogonality by < 1e-3.
        # Keep the released values, which agree with the per-frame labels.
        pose = rigid_pose(scene / 'obj_pose_final' / (model + '.txt'), tolerance=1e-3)
        mesh = root / 'obj_models_small_size_final' / HOUSE_CATEGORIES[category - 1]
        objects.append(dict(instance_id=int(index), model_id=model, category_id=category,
                            object2world=pose, bbox_label_3d=label,
                            bbox_3d=mesh_aabb(mesh / (model + '.obj'), pose)))
    if (not objects or len({x['instance_id'] for x in objects}) != len(objects)
            or len({x['model_id'] for x in objects}) != len(objects)):
        raise ValueError(f'{scene}: empty or duplicated instance metadata')
    return objects


def convert_scene(name, root):
    prefix = Path('housecat6d') / name
    scene = root / prefix
    rgb = sorted(p.stem for p in (scene / 'rgb').glob('*.png'))
    if (len(rgb) < 64 or set(rgb) != {p.stem for p in (scene / 'depth').glob('*.png')}
            or set(rgb) != {p.stem for p in (scene / 'camera_pose').glob('*.txt')}):
        raise ValueError(f'{name}: insufficient or mismatched RGB-D views and poses')
    frames = [dict(frame_id=int(key), img_path=str(prefix / 'rgb' / (key + '.png')),
                   depth_path=str(prefix / 'depth' / (key + '.png')),
                   cam2global=rigid_pose(scene / 'camera_pose' / (key + '.txt')))
              for key in rgb]
    raw = dict(sample_idx=str(prefix), axis_align_matrix=np.eye(4), images=frames,
               cam2img=np.loadtxt(scene / 'intrinsics.txt'),
               instances=instances(root / 'housecat6d', scene))
    intrinsic = camera_intrinsics(raw, frames[0])
    poses = np.stack([frame['cam2global'] for frame in frames])
    clouds, ids = [], []
    # Use the same point budget as GraspClutter6D, spread over the trajectory.
    for i in np.rint(np.linspace(0, len(frames) - 1, 8)).astype(int):
        frame = frames[i]
        depth = cv2.imread(str(root / frame['depth_path']), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f"Invalid depth: {frame['depth_path']}")
        xyz = unproject_depth(depth, intrinsic, frame['cam2global'], DEPTH_DIVISORS['housecat6d'])
        if not len(xyz):
            raise ValueError(f"Empty depth: {frame['depth_path']}")
        clouds.append(xyz[np.linspace(0, len(xyz) - 1, min(512, len(xyz)), dtype=int)])
        ids.append(frame['frame_id'])
    scales = camera_scales(np.concatenate(clouds), poses[:, :3, 3])
    return raw, dict(frame_signature=frame_signature(raw, poses),
                     depth_frame_ids=ids, scales=scales.tolist())


def convert(root, output, workers):
    if output.exists():
        raise FileExistsError(output)
    categories = {name: i for i, name in enumerate(JOINT246_CLASSES)}
    metadata = dict(categories=categories)
    mapping, summary = {}, {}
    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, ThreadPoolExecutor(workers) as pool:
        dest = Path(tmp)
        for split, names in HOUSE_SCENES.items():
            rows, entries, counts = [], {}, Counter()
            for raw, entry in pool.map(partial(convert_scene, root=root), names):
                rows.append(raw)
                entries[raw['sample_idx']] = entry
                for obj in raw['instances']:
                    model, label = obj['model_id'], obj['bbox_label_3d']
                    item = dict(split=split, label=label, name=JOINT246_CLASSES[label])
                    if mapping.setdefault(model, item) != item:
                        raise ValueError(f'Model crosses splits or changes category: {model}')
                    counts[label] += 1
            if split == 'train' and set(counts) != HOUSE_LABELS:
                raise ValueError('Missing HouseCat6D training classes')
            summary[split] = dict(scenes=len(rows), boxes=sum(counts.values()),
                                  views=sum(len(x['images']) for x in rows),
                                  counts={JOINT246_CLASSES[k]: counts[k] for k in sorted(counts)})
            print(split, summary[split], flush=True)
            with (dest / f'house_infos_{split}.pkl').open('wb') as f:
                pickle.dump(dict(metainfo=metadata, data_list=rows), f)
            (dest / f'house_scales_{split}.json').write_text(json.dumps(
                dict(version=SCALE_VERSION, scenes=entries), allow_nan=False))
        if len(mapping) != 194:
            raise ValueError(f'Expected 194 distinct models, got {len(mapping)}')
        for name, data in [('mapping', mapping), ('splits', HOUSE_SCENES), ('summary', summary)]:
            (dest / f'{name}.json').write_text(json.dumps(data, indent=2))
        dest.chmod(0o755)
        dest.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    convert(args.data_root, args.output or args.data_root / 'joint246', args.workers)
