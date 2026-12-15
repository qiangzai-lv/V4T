"""Build train/val AABBs from official 3RScan only.

Run from V4T: python -m tools.dataset_converters.three_rscan_native
Root contains official 3RScan.json and 3rscan/<uuid>/{sequence,*.ply,*.json}.
Only the native RGB-D frames, calibration, mesh and training names are used.
"""
import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from igdet.embodiedscan_geometry import SCALE_VERSION
from igdet.scannet200_classes import CLASS_NAMES, JOINT_CLASSES as CLASSES
from .audit_3rscan import read_mesh
from .prepare_embodiedscan_scales import prepare_scene

LABELS = {name: i for i, name in enumerate(CLASSES)}
IGNORE = {'wall', 'floor', 'ceiling', 'object', 'item', 'clutter'}
# Explicit native aliases. Unresolved names never become generic object positives.
ALIASES = {
    'rug': 'carpet', 'sofa': 'couch', 'sofa couch': 'couch',
    'bath cabinet': 'bathroom cabinet', 'shoes': 'shoe', 'puf': 'ottoman',
    'side table': 'end table', 'bedside table': 'nightstand',
    'showcase': 'cabinet', 'cupboard': 'cabinet', 'hanging cabinet': 'cabinet',
    'dining chair': 'chair', 'desk chair': 'office chair', 'chairs': 'chair',
    'folding chair': 'folded chair', 'couch table': 'coffee table',
    'boxes': 'box', 'storage box': 'box', 'wood box': 'box',
    'beverage crate': 'crate', 'kitchen towel': 'towel', 'table lamp': 'lamp',
    'floor lamp': 'lamp', 'coffee machine': 'coffee maker', 'books': 'book',
    'garbage bin': 'trash bin', 'shelves': 'shelf', 'shelf unit': 'shelf',
    'washing basket': 'laundry basket', 'recycle bin': 'recycling bin',
    'bar stool': 'stool', 'drying machine': 'clothes dryer', 'stair': 'stairs',
    'office table': 'desk', 'balcony door': 'door', 'bottles': 'bottle',
    'exhaust hood': 'range hood', 'kitchen hood': 'range hood',
    'plants': 'plant', 'computer desk': 'desk', 'washbasin': 'sink',
    'socket': 'power outlet', 'cups': 'cup', 'bath counter': 'bathroom counter',
    'door mat': 'mat', 'teddy bear': 'stuffed animal', 'painting': 'picture',
    'commode': 'dresser', 'heater': 'radiator', 'pc': 'computer tower',
}
DEPTH_VIEWS, MAX_POINTS = 8, 4096


def build_mapping(counts):
    """Freeze the source vocabulary before examining validation data."""
    mapping = {}
    for name in sorted(counts):
        target = ALIASES.get(name, name)
        mapping[name] = target if name not in IGNORE and target in LABELS else None
    return mapping


def splits(metadata):
    result = {'train': [], 'val': []}
    seen = set()
    for group in metadata:
        if group['type'] == 'test':
            continue
        split = {'train': 'train', 'validation': 'val'}[group['type']]
        for item in [group, *group['scans']]:
            uid = item['reference']
            if uid in seen:
                raise ValueError(f'Duplicate scan {uid}')
            seen.add(uid)
            result[split].append((uid, group['reference']))
    return result


def alignment(groups):
    """Native Z is up. Rotate about Z to align the dominant wall with X."""
    matrix = np.eye(4)
    walls = [g['obb'] for g in groups if g['label'] == 'wall']
    if walls:
        wall = max(walls, key=lambda w: max(w['axesLengths'][::2]))
        row = 0 if wall['axesLengths'][0] >= wall['axesLengths'][2] else 2
        axis = np.asarray(wall['normalizedAxes']).reshape(3, 3)[row, :2]
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
            raise ValueError('Invalid native wall axis')
        c, s = axis / np.linalg.norm(axis)
        matrix[:2, :2] = [[c, s], [-s, c]]
    return matrix


def instance_boxes(xyz, ids, groups, matrix):
    points = xyz @ matrix[:3, :3].T + matrix[:3, 3]
    order = np.argsort(ids)
    keys, starts = np.unique(ids[order], return_index=True)
    lo = np.minimum.reduceat(points[order], starts, axis=0)
    hi = np.maximum.reduceat(points[order], starts, axis=0)
    bounds = dict(zip(keys, np.column_stack(((lo + hi) / 2, hi - lo))))
    records = []
    for group in groups:
        oid, name = group['objectId'], group['label']
        box = bounds.get(oid)
        reason = ('missing_vertices' if box is None else
                  'degenerate' if np.any(box[3:] <= 0) else '')
        records.append((oid, name, None if reason else box.tolist(), reason))
    return records


def read_sequence(root, scene):
    seq = root / scene / 'sequence'
    info = dict(line.strip().split(' = ', 1) for line in
                (seq / '_info.txt').read_text().splitlines() if ' = ' in line)

    def calibration(key):
        return np.fromstring(info['m_calibration' + key], sep=' ').reshape(4, 4)

    if (float(info['m_depthShift']) != 1000 or
            not all(np.allclose(calibration(k + 'Extrinsic'), np.eye(4))
                    for k in ('Color', 'Depth'))):
        raise ValueError(f'{scene}: unsupported RGB-D calibration')
    files = {p.name for p in seq.iterdir()}
    images, empty_rgb = [], []
    for i in range(int(info['m_frames.size'])):
        base = f'frame-{i:06d}'
        rgb, depth = base + '.color.jpg', base + '.depth.pgm'
        if rgb not in files or depth not in files:
            raise ValueError(f'{scene}: missing RGB-D frame {i}')
        # A zero-byte JPEG can also appear in packed_v1. Drop the entire
        # view before computing scales and the RGB-D calibration signature.
        if not (seq / rgb).stat().st_size:
            empty_rgb.append(rgb)
            continue
        pose = np.fromstring((seq / (base + '.pose.txt')).read_text(), sep=' ').reshape(4, 4)
        images.append(dict(img_path=f'{scene}/sequence/{rgb}',
                           depth_path=f'{scene}/sequence/{depth}', cam2global=pose))
    if not images:
        raise ValueError(f'{scene}: no nonempty RGB frames')
    if empty_rgb:
        print(f'{scene}: skipped empty frames {empty_rgb}', flush=True)
    poses = np.stack([f['cam2global'] for f in images])
    rot = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1]) or
            not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rot), 1, atol=1e-4)):
        raise ValueError(f'{scene}: invalid native poses')
    return dict(sample_idx=scene, images=images, cam2img=calibration('ColorIntrinsic'),
                depth_cam2img=calibration('DepthIntrinsic'))


def convert(task):
    root, uid, reference = task
    scene = '3rscan/' + uid
    xyz, ids, groups = read_mesh(root / scene)
    align = alignment(groups)
    records = instance_boxes(xyz, ids, groups, align)
    raw = read_sequence(root, scene)
    raw.update(axis_align_matrix=align, reference_id=reference)
    _, scales = prepare_scene(raw, root, DEPTH_VIEWS, MAX_POINTS)
    return raw, records, scales


def generate(root, output, workers):
    if output.exists():
        raise FileExistsError(output)
    partitions = splits(json.loads((root / '3RScan.json').read_text()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        with ProcessPoolExecutor(workers) as pool:
            write_splits(pool, root, partitions, stage)
        stage.rename(output)


def write_splits(pool, root, partitions, stage):
    summary = {}
    for split in ('train', 'val'):
        tasks = [(root, uid, ref) for uid, ref in partitions[split]]
        converted = []
        for i, result in enumerate(pool.map(convert, tasks), 1):
            converted.append(result)
            if i % 100 == 0:
                print(split, i, '/', len(tasks), flush=True)
        if split == 'train':
            counts = Counter(name for _, records, _ in converted
                             for _, name, _, _ in records)
            mapping = build_mapping(counts)
            (stage / 'mapping.json').write_text(json.dumps(mapping, indent=2))
        data, scales, reasons = [], {}, Counter()
        labels, rooms = Counter(), defaultdict(set)
        with (stage / f'instances_{split}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['scene', 'object_id', 'source', 'target', 'status'])
            for raw, records, scale in converted:
                scene = raw['sample_idx']
                scales[scene] = scale
                raw['instances'] = []
                for oid, name, box, reason in records:
                    target = mapping.get(name)
                    if not target:
                        reason = reason or ('unseen' if name not in mapping else 'ignored')
                    if not reason:
                        raw['instances'].append(dict(bbox_3d=box, bbox_label_3d=LABELS[target],
                                                     instance_id=oid, native_label=name))
                        labels[target] += 1
                        rooms[target].add(raw['reference_id'])
                    reasons[reason or 'kept'] += 1
                    writer.writerow([scene, oid, name, target, reason or 'kept'])
                data.append(raw)
        if split == 'train':
            for name in CLASSES[len(CLASS_NAMES):]:
                if labels[name] < 50 or len(rooms[name]) < 10:
                    raise ValueError(f'{name}: insufficient training support')
        with (stage / f'3rscan_infos_{split}.pkl').open('wb') as f:
            pickle.dump(dict(metainfo=dict(categories=LABELS, classes=CLASSES),
                             data_list=data), f, protocol=4)
        payload = dict(version=SCALE_VERSION, depth_views=DEPTH_VIEWS,
                       max_points=MAX_POINTS, scenes=scales)
        (stage / f'3rscan_scales_{split}.json').write_text(json.dumps(payload, allow_nan=False))
        summary[split] = dict(scans=len(data), rooms=len({r for _, r in partitions[split]}),
                              frames=sum(len(a['images']) for a in data),
                              empty=[a['sample_idx'] for a in data if not a['instances']],
                              classes=len(labels), counts=labels, status=reasons,
                              class_rooms={k: len(v) for k, v in rooms.items()})
        print(split, len(data), reasons, flush=True)
    (stage / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--output', type=Path, default=Path('data/embodiedscan/joint200/3rscan_native_aabb'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    generate(args.root, args.output, args.workers)
