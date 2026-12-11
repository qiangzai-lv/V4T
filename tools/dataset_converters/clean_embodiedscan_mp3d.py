"""Offline, train-only Matterport3D region coverage audit and AABB cleanup.

From the V4T root, run
    OPENBLAS_NUM_THREADS=1 python -m tools.dataset_converters.clean_embodiedscan_mp3d

Use trusted V4T pickles only. No prior audit files are needed. Only remove
unobserved training targets with corroborating depth in other regions.
Images can belong to multiple regions, so never infer a destination region.

For the 284 detection classes, check all locally unlisted objects against
full-resolution depth (OBB expanded by 3 cm on each face). Reject a target
only with zero local hits and >=100 hits in each of >=2 distinct images
exclusive to other regions of the same training building. These images can
share a panorama. A height difference alone never triggers an exclusion.

The new directory includes byte copies of val/test and every scale file.
audit.csv uses zero-based source rows. old_to_new.json maps rows in edited
regions to their new indices (null for exclusions). Use the source PKL for
restoration or for tasks such as grounding that reference the full label set.
"""

import argparse
import csv
import hashlib
import itertools
import json
import pickle
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from igdet.embodiedscan_classes import EMBODIEDSCAN_CLASSES
from igdet.embodiedscan_geometry import (DEPTH_DIVISORS, SCALE_VERSION,
                                         camera_intrinsics, frame_signature)

TRAIN = 'embodiedscan_infos_train.pkl'
SCALES = 'embodiedscan_scales_train.json'
COPIES = (SCALES, 'embodiedscan_scales_val.json', 'embodiedscan_scales_test.json',
          'embodiedscan_infos_val.pkl', 'embodiedscan_infos_test.pkl')
WIDTH, HEIGHT = 1280, 1024
CORNERS = np.array(list(itertools.product((-1., 1.), repeat=3)))
PADDING = .03
MAX_VIEWS = 24
MIN_POINTS = 100
MIN_IMAGES = 2


def visible_rows(scene):
    n = len(scene['instances'])
    seen = set()
    if not scene['images']:
        raise ValueError(f"{scene['sample_idx']}: no images")
    for frame in scene['images']:
        ids = frame['visible_instance_ids']
        if (len(set(ids)) != len(ids)
                or any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in ids)):
            raise ValueError(f"{scene['sample_idx']}: invalid visibility indices")
        seen.update(ids)
    return seen


@njit(nogil=True, cache=True)
def count_pixels(depth, matrix, offset, half, left, top, right, bottom, divisor):
    # Map (pixel_x * z, pixel_y * z, z) straight into the OBB frame.
    total = 0
    for y in range(top, bottom):
        for x in range(left, right):
            z = depth[y, x] / divisor
            if not .05 <= z <= 20.:
                continue
            for k in range(3):
                p = (matrix[k, 0] * x + matrix[k, 1] * y + matrix[k, 2]) * z + offset[k]
                if abs(p) > half[k]:
                    break
            else:
                total += 1
    return total


def measure_views(root, frames, poses, intrinsics, jobs):
    """Group projected OBBs by image so each depth map is decoded once per pass."""
    peaks = Counter()
    support = defaultdict(list)
    for j, targets in jobs.items():
        frame = frames[j]
        path = root / frame['depth_path']
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape != (HEIGHT, WIDTH) or depth.dtype != np.uint16:
            raise ValueError(f'Bad Matterport3D depth map: {path}')
        inv_k = np.linalg.inv(intrinsics[j])
        for key, align, center, rotation, half, bounds in targets:
            pose = align @ poses[j]
            matrix = rotation.T @ pose[:3, :3] @ inv_k
            offset = rotation.T @ (pose[:3, 3] - center)
            count = count_pixels(depth, matrix, offset, half, *bounds,
                                 DEPTH_DIVISORS['matterport3d'])
            peaks[key] = max(peaks[key], count)
            if count >= MIN_POINTS:
                support[key].append((j, count))
    return peaks, support


def schedule(jobs, key, scene, row, ids, inverse, intrinsics):
    """Conservative pixel bounds, including boxes intersecting the camera plane."""
    box = np.asarray(scene['instances'][row]['bbox_3d_obb'], dtype=float)
    if box.shape != (9,) or not np.isfinite(box).all() or (box[3:6] <= 0).any():
        raise ValueError(f'Invalid OBB: {key}')
    align = np.asarray(scene['axis_align_matrix'])
    center = box[:3]
    rotation = Rotation.from_euler('ZXY', box[6:]).as_matrix()
    half = box[3:6] / 2 + PADDING
    corners = (CORNERS * half) @ rotation.T + center
    ext = inverse[ids] @ np.linalg.inv(align)
    xyz = corners @ ext[:, :3, :3].transpose(0, 2, 1) + ext[:, None, :3, 3]
    projections = xyz @ intrinsics[ids].transpose(0, 2, 1)
    for j, uvw in zip(ids, projections):
        if uvw[:, 2].max() <= 0:
            continue
        bounds = (0, 0, WIDTH, HEIGHT)
        if uvw[:, 2].min() > 0:
            xy = uvw[:, :2] / uvw[:, 2:]
            left, top = np.maximum(0, np.floor(xy.min(0)))
            right, bottom = np.minimum([WIDTH, HEIGHT], np.ceil(xy.max(0)) + 1)
            if right <= left or bottom <= top:
                continue
            bounds = tuple(map(int, (left, top, right, bottom)))
        jobs[j].append((key, align, center, rotation, half, bounds))


def external_views(center, inverse, intrinsics, local):
    xyz = inverse[:, :3, :3] @ center + inverse[:, :3, 3]
    uvw = (intrinsics @ xyz[..., None])[..., 0]
    xy = uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-6)
    valid = ((xyz[:, 2] > .2) & (xyz[:, 2] <= 8)
             & ((xy >= 0) & (xy < [WIDTH, HEIGHT])).all(axis=1))
    valid[local] = False
    ids = np.flatnonzero(valid)
    middle = np.array([WIDTH, HEIGHT]) / 2
    rank = np.linalg.norm(xyz[ids], axis=1) + 2 * np.linalg.norm(
        (xy[ids] - middle) / middle, axis=1)
    return ids[np.argsort(rank)[:MAX_VIEWS]]


def audit_house(root, scenes, labels):
    # Group only records from one training building. A shared image is one view.
    frames, poses, intrinsics, regions = [], [], [], []
    index, local, targets = {}, {}, {}
    for scene in scenes:
        sid = scene['sample_idx']
        align = np.asarray(scene['axis_align_matrix'])
        if (align.shape != (4, 4) or not np.isfinite(align).all()
                or not np.allclose(align[3], [0, 0, 0, 1])):
            raise ValueError(f'Invalid axis alignment: {sid}')
        seen = visible_rows(scene)
        local[sid] = []
        for f in scene['images']:
            path = f['img_path']
            if any(Path(f[k]).parts[:2] != tuple(sid.split('/')[:2])
                   for k in ('img_path', 'depth_path')):
                raise ValueError(f'Frame outside building: {path}')
            pose = np.asarray(f['cam2global'], dtype=float)
            k = camera_intrinsics(scene, f, depth=True)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError(f'Invalid camera pose: {path}')
            if path not in index:
                index[path] = len(frames)
                frames.append(f)
                poses.append(pose)
                intrinsics.append(k)
                regions.append([])
            j = index[path]
            if (frames[j]['depth_path'] != f['depth_path']
                    or not np.array_equal(poses[j], pose)
                    or not np.array_equal(intrinsics[j], k)):
                raise ValueError(f'Inconsistent shared view: {path}')
            local[sid].append(j)
            regions[j].append(sid)
        for i, obj in enumerate(scene['instances']):
            if i not in seen and obj['bbox_label_3d'] in labels:
                targets[sid, i] = scene
    if not targets:
        return []
    poses, intrinsics = np.stack(poses), np.stack(intrinsics)
    inverse = np.linalg.inv(poses)
    jobs = defaultdict(list)
    for (sid, i), scene in targets.items():
        schedule(jobs, (sid, i), scene, i, local[sid], inverse, intrinsics)
    peaks, _ = measure_views(root, frames, poses, intrinsics, jobs)
    jobs.clear()
    tested = Counter()
    for key, scene in targets.items():
        if peaks[key]:
            continue
        sid, i = key
        box = scene['instances'][i]['bbox_3d_obb']
        center = np.linalg.solve(scene['axis_align_matrix'], np.r_[box[:3], 1.])
        ids = external_views(center[:3], inverse, intrinsics, local[sid])
        tested[key] = len(ids)
        schedule(jobs, key, scene, i, ids, inverse, intrinsics)
    external_peak, support = measure_views(root, frames, poses, intrinsics, jobs)
    audit = []
    for key, scene in targets.items():
        sid, i = key
        obj = scene['instances'][i]
        hits = sorted(support[key], key=lambda x: -x[1])
        action = 'keep_local_depth' if peaks[key] else 'keep_insufficient_evidence'
        if not peaks[key] and len(hits) >= MIN_IMAGES:
            action = 'exclude'
        audit.append(dict(scene=sid, row=i, bbox_id=obj['bbox_id'],
                          category=labels[obj['bbox_label_3d']], action=action,
                          local_frames=len(local[sid]), local_peak=peaks[key],
                          external_tested=tested[key], external_peak=external_peak[key],
                          external_support=len(hits),
                          evidence=[dict(image=frames[j]['img_path'], points=n,
                                         regions=regions[j]) for j, n in hits]))
    return audit


def apply_exclusions(scene, rows):
    """Preserve IDs and order. Visibility entries refer to rows, not bbox_id."""
    if not scene['sample_idx'].startswith('matterport3d/'):
        raise ValueError('Only Matterport3D regions may be edited')
    objects = scene['instances']
    if not rows <= set(range(len(objects))) or rows & visible_rows(scene):
        raise ValueError(f"{scene['sample_idx']}: invalid or visible exclusion")
    kept = [i for i in range(len(objects)) if i not in rows]
    mapping = {old: new for new, old in enumerate(kept)}
    scene['instances'] = [objects[i] for i in kept]
    for f in scene['images']:
        f['visible_instance_ids'] = [mapping[i] for i in f['visible_instance_ids']]
    return [mapping.get(i) for i in range(len(objects))]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def generate(root, source, output, workers):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing to replace {output}')
    checksums = {name: sha256(source / name) for name in (TRAIN, *COPIES)}
    with (source / TRAIN).open('rb') as f:
        data = pickle.load(f)
    with (source / SCALES).open() as f:
        scales = json.load(f)
    if scales['version'] != SCALE_VERSION:
        raise ValueError('Unexpected scale file version')
    labels = {data['metainfo']['categories'][name]: name for name in EMBODIEDSCAN_CLASSES}
    houses = defaultdict(list)
    by_id = {}
    for scene in data['data_list']:
        sid = scene['sample_idx']
        if sid in by_id:
            raise ValueError(f'Duplicate scene: {sid}')
        by_id[sid] = scene
        if sid.startswith('matterport3d/'):
            entry = scales['scenes'][sid]
            poses = [f['cam2global'] for f in scene['images']]
            if entry['frame_signature'] != frame_signature(scene, poses):
                raise ValueError(f'Stale calibration: {sid}')
            houses[sid.split('/')[1]].append(scene)
    if not houses:
        raise ValueError('No Matterport3D training regions')
    print(f'Checking {len(houses)} training buildings', flush=True)
    audit = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(audit_house, root, scenes, labels)
                 for scenes in houses.values()]
        for i, task in enumerate(as_completed(tasks), 1):
            audit.extend(task.result())
            if i % 5 == 0 or i == len(tasks):
                print(f'{i}/{len(tasks)} buildings, {len(audit)} candidates', flush=True)

    audit.sort(key=lambda r: (r['scene'], r['row']))
    excluded = defaultdict(set)
    for record in audit:
        if record['action'] == 'exclude':
            excluded[record['scene']].add(record['row'])

    def counts(scene):
        return Counter(labels[o['bbox_label_3d']] for o in scene['instances']
                       if o['bbox_label_3d'] in labels)

    before, after = Counter(), Counter()
    remaps, emptied = {}, []
    for sid, scene in by_id.items():
        original = counts(scene)
        before.update(original)
        if sid in excluded:
            remaps[sid] = apply_exclusions(scene, excluded[sid])
            if original and not counts(scene):
                emptied.append(sid)
        after.update(counts(scene))
    lost = before.keys() - after.keys()
    if lost:
        raise ValueError(f'Unexpected loss of all training instances: {sorted(lost)}')
    summary = dict(source=str(source.resolve()), source_sha256=checksums,
                   rule=dict(padding_m=PADDING, max_external_images=MAX_VIEWS,
                             min_points=MIN_POINTS, min_images=MIN_IMAGES,
                             local_visible_frames=0, local_depth_points=0),
                   train_before=sum(before.values()), train_after=sum(after.values()),
                   classes_before=len(before), classes_after=len(after),
                   actions=dict(Counter(r['action'] for r in audit)),
                   changed_regions=len(remaps), newly_empty=emptied,
                   removed_per_category=dict((before - after).most_common()))
    # Publish only a complete, independently usable set of files.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'annotations'
        stage.mkdir()
        with (stage / TRAIN).open('wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        for name in COPIES:
            shutil.copyfile(source / name, stage / name)
            if sha256(stage / name) != checksums[name]:
                raise ValueError(f'Copy mismatch: {name}')
        if sha256(source / TRAIN) != checksums[TRAIN]:
            raise ValueError('Training annotations changed during cleanup')
        summary['clean_train_sha256'] = sha256(stage / TRAIN)
        for name, value in [('summary', summary), ('old_to_new', remaps)]:
            (stage / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')
        with (stage / 'audit.csv').open('w', encoding='utf-8-sig', newline='') as f:
            if audit:
                writer = csv.DictWriter(f, fieldnames=list(audit[0]))
                writer.writeheader()
                for record in audit:
                    writer.writerow(dict(record, evidence=json.dumps(record['evidence'])))
        stage.rename(output)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    root = args.data_root
    source = args.input_dir or root / 'full_prepared_aabb'
    output = args.output_dir or root / 'full_prepared_aabb_mp3d_clean_v1'
    cv2.setNumThreads(1)
    generate(root, source, output, args.workers)


if __name__ == '__main__':
    main()
