"""Convert GraspClutter6D to calibrated scene-level Joint243 AABBs (metres)."""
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
from PIL import Image
from scipy.spatial import ConvexHull

from igdet.embodiedscan_geometry import (
    SCALE_VERSION, camera_intrinsics, camera_scales, frame_signature, unproject_depth)
from igdet.graspclutter6d_classes import GRASP_LABELS, JOINT243_CLASSES

SPLITS = Path(__file__).with_name('graspclutter6d_splits.txt')
CATEGORIES = {name: i for i, name in enumerate(JOINT243_CLASSES)}


def split_manifest():
    # Frozen detection protocol. No dependency on an optimizer or RNG at runtime.
    splits = {k: [] for k in ('train', 'val', 'test')}
    for line in SPLITS.read_text().splitlines():
        split, scene = line.split()
        splits[split].append(scene)
    if ([len(ids) for ids in splits.values()] != [800, 100, 100] or
            set().union(*splits.values()) != {f'{i:06d}' for i in range(1000)}):
        raise ValueError('Expected a disjoint 800/100/100 scene partition')
    return splits


def mesh_vertices(path):
    # The released PLYs are ASCII. Skip faces and texture attributes.
    with path.open('rb') as stream:
        header = []
        for line in stream:
            if line.strip() == b'end_header':
                break
            header.append(line.split())
        if [b'format', b'ascii', b'1.0'] not in header:
            raise ValueError(f'{path}: expected ASCII PLY')
        n = next(int(row[2]) for row in header if row[:2] == [b'element', b'vertex'])
        props = [row[-1] for row in header if row[:1] == [b'property']]
        if props[:3] != [b'x', b'y', b'z']:
            raise ValueError(f'{path}: expected XYZ first')
        xyz = np.loadtxt(stream, max_rows=n, usecols=(0, 1, 2)) / 1000.
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError(f'{path}: invalid vertices')
    # A linear functional takes its extrema on the convex hull.
    return xyz[ConvexHull(xyz).vertices]


def transform(record, suffix):
    matrix = np.eye(4)
    matrix[:3, :3] = np.reshape(record['cam_R_' + suffix], (3, 3))
    matrix[:3, 3] = np.reshape(record['cam_t_' + suffix], 3) / 1000.
    return matrix


def consensus(cameras, objects):
    """Keep a real rigid pose from the majority, preserving repeated model IDs."""
    ids = [obj['obj_id'] for obj in objects[0]]
    if not ids or any([obj['obj_id'] for obj in row] != ids for row in objects):
        raise ValueError('Inconsistent object count or instance order')
    # Despite its w2c name, the released camera transform maps camera to world.
    poses = np.stack([transform(cam, 'w2c') for cam in cameras])
    obj_poses = np.array([[transform(obj, 'm2c') for obj in row] for row in objects])
    for transforms in (poses, obj_poses):
        r = transforms[..., :3, :3]
        if (not np.isfinite(transforms).all() or
                np.max(np.abs(r.swapaxes(-1, -2) @ r - np.eye(3))) > 1e-3 or
                np.min(np.linalg.det(r)) < .999):
            raise ValueError('Invalid rigid transform')
    world = poses[:, None] @ obj_poses
    errors = np.abs(world - np.median(world, axis=0)).max(axis=(1, 2, 3))
    keep = errors <= 1e-5
    if keep.sum() <= len(poses) // 2:
        raise ValueError('No consistent majority of world poses')
    return ids, poses, world[errors.argmin()], keep


def instance(index, model, pose, vertices):
    xyz = vertices @ pose[:3, :3].T + pose[:3, 3]
    lo, hi = xyz.min(0), xyz.max(0)
    if not np.all(hi > lo):
        raise ValueError(f'Invalid mesh extent for model {model}')
    return dict(instance_id=index, model_id=model, object2world=pose,
                bbox_label_3d=GRASP_LABELS[model],
                bbox_3d=np.r_[(lo + hi) / 2, hi - lo].tolist())


def scales(raw, root):
    # Two positions per sensor, 512 points per depth map regardless of resolution.
    frames = raw['images']
    clouds, selected = [], []
    for i, pos in enumerate(np.linspace(0, 12, 8)):
        sensor = [f for f in frames if (f['frame_id'] - 1) % 4 == i % 4]
        frame = min(sensor, key=lambda f: abs((f['frame_id'] - 1) // 4 - pos))
        path = root / frame['depth_path']
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f'Invalid depth: {path}')
        points = unproject_depth(depth, frame['cam2img'], frame['cam2global'],
                                 divisor=1000. / frame['depth_scale'])
        if not len(points):
            raise ValueError(f'No valid depth: {path}')
        selected.append(frame['frame_id'])
        clouds.append(points[np.linspace(0, len(points) - 1, min(512, len(points)), dtype=int)])
    poses = np.stack([f['cam2global'] for f in frames])
    return dict(frame_signature=frame_signature(raw, poses), depth_frame_ids=selected,
                scales=camera_scales(np.concatenate(clouds), poses[:, :3, 3]).tolist())


def convert_scene(scene, root, meshes):
    prefix = Path('graspclutter6d/scenes') / scene
    folder = root / prefix
    cameras, objects, visibility = [
        json.loads((folder / f'scene_{key}.json').read_bytes())
        for key in ('camera', 'gt', 'gt_info')]
    # The extra zero/negative JSON entries have no corresponding RGB-D frames.
    keys = [str(i) for i in range(1, 53)]
    ids, poses, world, keep = consensus([cameras[k] for k in keys], [objects[k] for k in keys])
    raw = dict(sample_idx=f'graspclutter6d/{scene}', axis_align_matrix=np.eye(4),
               instances=[instance(i, m, world[i], meshes[m]) for i, m in enumerate(ids)],
               images=[])
    excluded = {}
    for i, key in enumerate(keys):
        if not keep[i] or len(visibility[key]) != len(ids):
            excluded[key] = 'pose' if not keep[i] else 'visibility'
            continue
        cam = cameras[key]
        scale = float(cam['depth_scale'])
        if scale not in (1., .1):
            raise ValueError(f'{scene}/{key}: unsupported depth scale {scale}')
        paths = [prefix / kind / f'{int(key):06d}.png' for kind in ('rgb', 'depth')]
        with Image.open(root / paths[0]) as rgb, Image.open(root / paths[1]) as depth:
            if rgb.mode != 'RGB' or rgb.size != depth.size:
                raise ValueError(f'{scene}/{key}: mismatched RGB-D images')
            # In particular 000398/000038 contains 8-bit, non-metric depth.
            if depth.mode not in ('I;16', 'I'):
                excluded[key] = 'depth_format'
                continue
        frame = dict(frame_id=int(key), img_path=str(paths[0]), depth_path=str(paths[1]),
                     cam2global=poses[i], cam2img=np.reshape(cam['cam_K'], (3, 3)),
                     depth_scale=scale)
        camera_intrinsics(raw, frame)
        raw['images'].append(frame)
    if len(raw['images']) < 40:
        raise ValueError(f'{scene}: fewer than 40 valid RGB-D views')
    return raw, scales(raw, root), excluded


def convert(root, output, workers):
    if output.exists():
        raise FileExistsError(output)
    splits = split_manifest()
    models = root / 'graspclutter6d/models'
    if not models.is_dir():
        raise FileNotFoundError(f'Expected GraspClutter6D under {models.parent}')
    if set(GRASP_LABELS) != set(range(1, 201)) or len(CATEGORIES) != 243:
        raise ValueError('Unexpected GraspClutter6D vocabulary')
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as pool:
        paths = [models / f'obj_{i:06d}.ply' for i in GRASP_LABELS]
        meshes = dict(zip(GRASP_LABELS, pool.map(mesh_vertices, paths)))
    print(f'Read {len(meshes)} meshes', flush=True)
    groups, summary, excluded = {}, {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, ThreadPoolExecutor(workers) as pool:
        dest = Path(tmp)
        for split, scenes in splits.items():
            rows, entries, counts = [], {}, Counter()
            process = partial(convert_scene, root=root, meshes=meshes)
            for i, (raw, entry, skipped) in enumerate(pool.map(process, scenes), 1):
                key = raw['sample_idx']
                group = tuple(sorted(x['model_id'] for x in raw['instances']))
                if groups.setdefault(group, split) != split:
                    raise ValueError(f'{key}: model multiset occurs in multiple splits')
                counts.update(group)
                rows.append(raw)
                entries[key] = entry
                if skipped:
                    excluded[key] = skipped
                if i % 100 == 0:
                    print(split, i, flush=True)
            if set(counts) != set(GRASP_LABELS):
                raise ValueError(f'{split}: incomplete model coverage')
            summary[split] = dict(scenes=len(rows), boxes=sum(counts.values()),
                                  views=sum(len(x['images']) for x in rows), models=counts)
            with (dest / f'grasp_infos_{split}.pkl').open('wb') as stream:
                pickle.dump(dict(metainfo=dict(categories=CATEGORIES), data_list=rows), stream)
            (dest / f'grasp_scales_{split}.json').write_text(json.dumps(
                dict(version=SCALE_VERSION, scenes=entries), allow_nan=False))
        for name, data in [('splits', splits), ('summary', summary), ('excluded_frames', excluded),
                           ('mapping', {k: JOINT243_CLASSES[v] for k, v in GRASP_LABELS.items()})]:
            (dest / f'{name}.json').write_text(json.dumps(data, indent=2))
        dest.chmod(0o755)
        dest.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    convert(args.data_root, args.output or args.data_root / 'joint243', args.workers)
