"""Build a separate V2 detection annotation directory from V1, from the V4T root.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m tools.dataset_converters.clean_embodiedscan_v2

Audit all annotated 3RScan splits against native mesh instances. Never
relabel or drop a box based on a mesh mismatch. Only remove unobservable
3RScan training targets and exact duplicate ScanNet detection targets.
Original row numbers in reports are zero-based V1 indices, not bbox_id.
"""
import argparse
import csv
import json
import pickle
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from igdet.embodiedscan_classes import EMBODIEDSCAN_CLASSES
from igdet.embodiedscan_geometry import SCALE_VERSION, frame_signature
from .audit_3rscan import DEPTH_PAD, MESH_PAD, MIN_JACCARD, audit_scene
from .clean_embodiedscan_mp3d import COPIES, TRAIN, sha256, visible_rows


def duplicate_rows(scene, detection_ids):
    """Map later exact duplicates to their first occurrence in this scene."""
    first, duplicates = {}, {}
    for i, obj in enumerate(scene['instances']):
        label = obj['bbox_label_3d']
        if label not in detection_ids:
            continue
        box = np.asarray(obj['bbox_3d_obb'], dtype=float)
        if box.shape != (9,) or not np.isfinite(box).all() or (box[3:6] <= 0).any():
            raise ValueError(f"Invalid ScanNet OBB: {scene['sample_idx']}, {i}")
        original = first.setdefault((label, tuple(box)), i)
        if original != i:
            if not np.array_equal(obj['bbox_3d'], scene['instances'][original]['bbox_3d']):
                raise ValueError('Identical OBBs have different AABBs')
            duplicates[i] = original
    return duplicates


def remap(scene, changes):
    """None excludes a never-visible row. An integer merges into an earlier row."""
    objects = scene['instances']
    has_vis = any('visible_instance_ids' in f for f in scene['images'])
    seen = visible_rows(scene) if has_vis else set()
    for i, target in changes.items():
        if not 0 <= i < len(objects):
            raise ValueError('Invalid source row')
        if target is None:
            if not has_vis or i in seen:
                raise ValueError('Cannot remove a visible or unaudited instance')
        elif not 0 <= target < i or target in changes:
            raise ValueError('Invalid duplicate target')
    keep = [i for i in range(len(objects)) if i not in changes]
    new = {old: i for i, old in enumerate(keep)}
    mapping = [new.get(changes.get(i, i)) for i in range(len(objects))]
    scene['instances'] = [objects[i] for i in keep]
    if has_vis:
        for f in scene['images']:
            f['visible_instance_ids'] = list(dict.fromkeys(
                mapping[i] for i in f['visible_instance_ids']))
        visible_rows(scene)
    return mapping


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def audit_split(root, split, data, workers):
    categories = {v: k for k, v in data['metainfo']['categories'].items()}
    scans = [s for s in data['data_list'] if s['sample_idx'].startswith('3rscan/')]
    if not scans or len({s['sample_idx'] for s in scans}) != len(scans):
        raise ValueError(f'{split}: empty or repeated 3RScan scenes')
    boxes, native, scenes = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(audit_scene, root, split, s, categories, EMBODIEDSCAN_CLASSES)
                 for s in scans]
        for i, task in enumerate(tasks, 1):
            a, b, summary = task.result()
            boxes.extend(a)
            native.extend(b)
            scenes.append(summary)
            if i % 100 == 0 or i == len(scans):
                print(f'{split} {i}/{len(scans)} scenes, {len(boxes)} boxes', flush=True)
    return boxes, native, scenes


def clean_train(data, audit):
    labels = {data['metainfo']['categories'][n]: n for n in EMBODIEDSCAN_CLASSES}
    by_scene = {}
    for r in audit:
        if r['split'] == 'train' and r['action'] == 'exclude':
            by_scene.setdefault(r['scene'], {})[r['row']] = None
    changes, mappings, empty = [], {}, []
    before, after = Counter(), Counter()
    seen = set()
    for s in data['data_list']:
        sid = s['sample_idx']
        if sid in seen:
            raise ValueError(f'Duplicate scene: {sid}')
        seen.add(sid)
        edits = {}
        if sid.startswith('scannet/'):
            edits = duplicate_rows(s, labels)
        elif sid.startswith('3rscan/'):
            edits = by_scene.get(sid, {})
        old = Counter(labels[o['bbox_label_3d']] for o in s['instances']
                      if o['bbox_label_3d'] in labels)
        before.update(old)
        if edits:
            for i, target in edits.items():
                obj = s['instances'][i]
                changes.append(dict(scene=sid, row=i, bbox_id=obj['bbox_id'],
                                    category=labels[obj['bbox_label_3d']], merge_to_row=target,
                                    reason='outside_all_views' if target is None else 'exact_obb'))
            mappings[sid] = remap(s, edits)
        new = Counter(labels[o['bbox_label_3d']] for o in s['instances']
                      if o['bbox_label_3d'] in labels)
        after.update(new)
        if old and not new:
            empty.append(sid)
    if before.keys() != after.keys() or sum(before.values()) - sum(after.values()) != len(changes):
        raise ValueError('Unexpected class loss or instance count mismatch')
    summary = dict(train_before=sum(before.values()), train_after=sum(after.values()),
                   classes=len(after), changed_scenes=len(mappings), newly_empty=empty,
                   actions=dict(Counter(c['reason'] for c in changes)),
                   removed_per_class=dict(before - after))
    return mappings, changes, summary


def generate(root, source, output, workers):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {output}')
    reference = json.loads((source / 'summary.json').read_text())
    hashes = {name: sha256(source / name) for name in (TRAIN, *COPIES)}
    expected = {**reference['source_sha256'], TRAIN: reference['clean_train_sha256']}
    if hashes != expected:
        raise ValueError('V1 input hashes do not match its manifest')
    boxes, native, scans = [], [], []
    for split in ('val', 'train'):
        with (source / f'embodiedscan_infos_{split}.pkl').open('rb') as f:
            data = pickle.load(f)
        scales = json.loads((source / f'embodiedscan_scales_{split}.json').read_text())
        if scales['version'] != SCALE_VERSION:
            raise ValueError('Unexpected scale version')
        for s in data['data_list']:
            sid = s['sample_idx']
            if sid.startswith('3rscan/'):
                poses = [f['cam2global'] for f in s['images']]
                if frame_signature(s, poses) != scales['scenes'][sid]['frame_signature']:
                    raise ValueError(f'Stale camera calibration: {sid}')
        a, b, c = audit_split(root, split, data, workers)
        boxes.extend(a)
        native.extend(b)
        scans.extend(c)
        if split == 'train':
            # No validation records participate in the train cleaning decisions.
            train_data = data
            mappings, changes, summary = clean_train(train_data, a)
        del data
    summary.update(source=str(source.resolve()), source_sha256=hashes,
                   audit=dict(mesh_padding_m=MESH_PAD, depth_padding_m=DEPTH_PAD,
                              min_vertex_jaccard=MIN_JACCARD, scenes=len(scans),
                              es_instances=len(boxes), native_instances=len(native)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'annotations'
        stage.mkdir()
        for name in COPIES:
            shutil.copyfile(source / name, stage / name)
            if sha256(stage / name) != hashes[name]:
                raise ValueError(f'Copy mismatch: {name}')
        if sha256(source / TRAIN) != hashes[TRAIN]:
            raise ValueError('V1 changed while auditing')
        with (stage / TRAIN).open('wb') as f:
            pickle.dump(train_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        summary['clean_train_sha256'] = sha256(stage / TRAIN)
        for name, rows in [('3rscan_boxes', boxes), ('3rscan_native', native),
                           ('3rscan_scenes', scans), ('changes', changes)]:
            write_csv(stage / f'{name}.csv', rows)
        for name, value in [('summary', summary), ('old_to_new', mappings)]:
            (stage / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')
        stage.rename(output)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    generate(args.data_root,
             args.input_dir or args.data_root / 'full_prepared_aabb_mp3d_clean_v1',
             args.output_dir or args.data_root / 'full_prepared_aabb_clean_v2',
             args.workers)
