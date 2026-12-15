"""Build ScanNet200 AABBs from SOLE and preserve the original MVOD cameras.

Run from the repo root: python -m tools.dataset_converters.scannet200_to_mvod
"""
import argparse
import csv
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from igdet.scannet200_classes import CLASS_NAMES, DETECTION_CLASSES, ID_TO_LABEL


def extract_boxes(points, alignment):
    """Return all instance geometry before filtering to the detection vocabulary."""
    if points.ndim != 2 or points.shape[1] != 12 or not len(points):
        raise ValueError('Expected a nonempty SOLE [N, 12] array')
    if alignment.shape != (4, 4) or not np.isfinite(alignment).all():
        raise ValueError('Invalid axis alignment')
    if not np.isfinite(points[:, :3]).all():
        raise ValueError('Non-finite mesh coordinates')
    labels = points[:, 10:12]
    if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError('Invalid semantic or instance IDs')
    # Instance 0 is valid. Negative IDs indicate unassigned vertices.
    idx = np.flatnonzero(labels[:, 1] >= 0)
    idx = idx[np.argsort(labels[idx, 1], kind='stable')]
    if not len(idx):
        raise ValueError('No annotated vertices')
    semantic, instance = labels[idx].astype(np.int64).T
    starts = np.flatnonzero(np.r_[True, np.diff(instance) != 0])
    raw_ids = semantic[starts]
    if not np.array_equal(np.repeat(raw_ids, np.diff(np.r_[starts, len(idx)])), semantic):
        raise ValueError('Inconsistent semantics within an instance')
    xyz = points[idx, :3] @ alignment[:3, :3].T + alignment[:3, 3]
    low = np.minimum.reduceat(xyz, starts, axis=0)
    high = np.maximum.reduceat(xyz, starts, axis=0)
    boxes = np.column_stack(((low + high) / 2, high - low))
    if not np.isfinite(boxes).all():
        raise ValueError('Invalid aligned boxes')
    return instance[starts], raw_ids, boxes


def compare_geometry(original, boxes, keep):
    """One-to-one geometry check, including instances outside the new vocabulary."""
    if not original:
        return 0, 0
    old = np.array([obj['bbox_3d'] for obj in original])
    errors = np.abs(old[:, None] - boxes[None]).max(axis=2)
    # Maximize matches within 1 mm, using actual errors to break ties.
    rows, cols = linear_sum_assignment(np.where(errors <= 0.001, errors, 1.0))
    matched = errors[rows, cols] <= 0.001
    return int(matched.sum()), int(keep[cols[matched]].sum())


def convert_scene(scene, path, n_points):
    points = np.load(path, allow_pickle=False)
    if len(points) != n_points:
        raise ValueError(f'{path}: vertex count disagrees with SOLE database')
    ids, raw, boxes = extract_boxes(points, np.asarray(scene['axis_align_matrix']))
    selected = np.isin(raw, list(ID_TO_LABEL))
    keep = selected & (boxes[:, 3:] > 0).all(axis=1)
    objects = [dict(bbox_3d=box.tolist(), bbox_label_3d=ID_TO_LABEL[label],
                    instance_id=int(idx))
               for idx, label, box in zip(ids[keep], raw[keep], boxes[keep])]
    original = scene['instances']
    matched, retained = compare_geometry(original, boxes, keep)
    if matched != len(original):
        raise ValueError(f'{path}: only {matched}/{len(original)} original boxes '
                         'matched within 1 mm before class filtering')
    stats = dict(vertices=len(points), raw_instances=len(ids),
                 wall_floor=int(np.isin(raw, [1, 3]).sum()),
                 outside_vocabulary=int((~selected & ~np.isin(raw, [1, 3])).sum()),
                 degenerate=int((selected & ~keep).sum()), boxes=len(objects),
                 original=len(original), matched=matched, retained=retained)
    return dict(scene, instances=objects), stats


def read_manifest(sole, split):
    with (sole / f'{split}_database.yaml').open() as f:
        records = yaml.safe_load(f)
    counts = {}
    for item in records:
        name = Path(item['filepath']).stem
        if name in counts:
            raise ValueError(f'Duplicate SOLE scene {name}')
        counts[name] = item['file_len']
    return counts


def generate(root, sole, output, workers):
    with (sole / 'label_database.yaml').open() as f:
        names = {idx: info['name'] for idx, info in yaml.safe_load(f).items()}
    expected = {i: name for i, name, _ in DETECTION_CLASSES}
    if names != {**expected, 1: 'wall', 3: 'floor'}:
        raise ValueError('SOLE labels do not match ScanNet200')
    categories = {name: i for i, name in enumerate(CLASS_NAMES)}
    summary, class_counts, scene_rows = {}, {}, []
    rooms = set()
    for split, folder, size in [('train', 'train', 1201), ('val', 'validation', 312),
                                ('test', None, 100)]:
        with (root / f'scannet_infos_{split}_mvod.pkl').open('rb') as f:
            source = pickle.load(f)
        scenes = source['data_list']
        ids = [Path(s['img_paths'][0]).parent.name for s in scenes]
        split_rooms = {name.split('_')[0] for name in ids}
        if len(ids) != size or len(set(ids)) != size or rooms & split_rooms:
            raise ValueError(f'{split}: invalid split size, duplicate or overlapping rooms')
        rooms.update(split_rooms)
        if folder:
            manifest = read_manifest(sole, folder)
            if {'scene' + name for name in manifest} != set(ids):
                raise ValueError(f'{split}: SOLE and MVOD scene sets differ')
            paths = [sole / folder / (name[5:] + '.npy') for name in ids]
            with ThreadPoolExecutor(workers) as pool:
                results = pool.map(convert_scene, scenes, paths,
                                   [manifest[p.stem] for p in paths])
                scenes, stats = zip(*results)
            scene_rows.extend(dict(split=split, scene_id=name, **row)
                              for name, row in zip(ids, stats))
            counts = np.bincount([o['bbox_label_3d'] for s in scenes
                                  for o in s['instances']], minlength=len(categories))
            class_counts[split] = counts
            totals = {k: sum(row[k] for row in stats) for k in stats[0]}
            density = [row['boxes'] for row in stats]
            summary[split] = dict(scans=size, classes=int((counts > 0).sum()),
                                  empty=density.count(0), max_boxes=max(density),
                                  over_256=sum(n > 256 for n in density), **totals)
            print(split, summary[split], flush=True)
        elif any(s['instances'] for s in scenes):
            raise ValueError('Expected unlabeled public test data')
        else:
            summary[split] = dict(scans=size, labeled=False)
        meta = dict(source['metainfo'], categories=categories, dataset='scannet200')
        with (output / f'scannet200_infos_{split}_mvod.pkl').open('wb') as f:
            pickle.dump(dict(metainfo=meta, data_list=list(scenes)), f, protocol=4)

    with (output / 'scene_statistics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(scene_rows[0]))
        writer.writeheader()
        writer.writerows(scene_rows)
    with (output / 'class_counts.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['label', 'raw_id', 'category', 'group', 'train', 'val'])
        for i, row in enumerate(DETECTION_CLASSES):
            writer.writerow([i, *row, class_counts['train'][i], class_counts['val'][i]])
    (output / 'conversion_report.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default='data/ScanNet_processed_v2')
    parser.add_argument('--sole', type=Path, default='data/SOLE/processed/scannet200')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    dest = args.root / 'scannet200'
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite {dest}')
    with TemporaryDirectory(dir=args.root) as tmp:
        generate(args.root, args.sole, Path(tmp), args.workers)
        Path(tmp).rename(dest)


if __name__ == '__main__':
    main()
