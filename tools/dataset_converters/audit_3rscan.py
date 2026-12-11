"""3RScan instance-mesh checks for the V2 offline detection converter.

PLY objectId joins semseg.v2.json within one scan. Neither objectId nor
bbox_id is a cross-dataset correspondence. All point metrics use mesh
vertices, including unlabelled and structural vertices in the denominator.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

CORNERS = np.array(list(itertools.product((-.5, .5), repeat=3)))
MESH_PAD = .02
DEPTH_PAD = .03
MIN_JACCARD = .10


def read_mesh(directory):
    """Read the original labelled mesh vertex block, not the textured OBJ."""
    path = directory / 'labels.instances.annotated.v2.ply'
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply' or stream.readline().strip() != b'format ascii 1.0':
            raise ValueError(f'Expected ASCII PLY: {path}')
        count, properties, in_vertices = 0, [], False
        for line in stream:
            tokens = line.split()
            if tokens == [b'end_header']:
                break
            if tokens[:1] == [b'element']:
                in_vertices = tokens[1] == b'vertex'
                if in_vertices:
                    count = int(tokens[2])
            elif in_vertices and tokens[:1] == [b'property']:
                properties.append(tokens[-1])
        if count <= 0:
            raise ValueError(f'No vertices: {path}')
        columns = [properties.index(k) for k in (b'x', b'y', b'z', b'objectId')]
        values = np.loadtxt(stream, usecols=columns, max_rows=count, ndmin=2)
    ids = values[:, 3]
    if (len(values) != count or not np.isfinite(values).all()
            or (ids < 0).any() or (ids > 65535).any() or (ids != np.floor(ids)).any()):
        raise ValueError(f'Invalid mesh vertices: {path}')
    groups = json.loads((directory / 'semseg.v2.json').read_text())['segGroups']
    group_ids = [g['objectId'] for g in groups]
    if len(set(group_ids)) != len(groups) or any(i < 0 or i > 65535 for i in group_ids):
        raise ValueError(f'Invalid or repeated objectId: {directory}')
    return values[:, :3], ids.astype(int), groups


def canonical(name):
    name = name.lower().strip()
    return 'couch' if name == 'sofa' else name


def match_instances(scores, names, native_names):
    """Maximize total vertex Jaccard, disallowing sub-threshold edges first."""
    eligible = np.equal.outer([canonical(n) for n in names],
                              [canonical(n) for n in native_names])
    weights = np.where(eligible & (scores >= MIN_JACCARD), scores, 0.)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {i: j for i, j in zip(rows, cols) if weights[i, j] > 0}


def mesh_metrics(scene, directory, names):
    vertices, ids, groups = read_mesh(directory)
    align = np.asarray(scene['axis_align_matrix'])
    vertices = vertices @ align[:3, :3].T + align[:3, 3]
    axes = vertices.T.copy()
    native_ids = np.array([g['objectId'] for g in groups], dtype=int)
    names_raw = [g['label'] for g in groups]
    bins = max(int(ids.max()), int(native_ids.max(initial=0))) + 1
    totals = np.bincount(ids, minlength=bins)[native_ids]
    centers = np.array([g['obb']['centroid'] for g in groups]).reshape(-1, 3)
    centers = centers @ align[:3, :3].T + align[:3, 3]
    instances = scene['instances']
    hits = np.zeros((len(instances), len(groups)), dtype=int)
    aabb_hits = np.zeros_like(hits)
    rows = []
    for i, obj in enumerate(instances):
        b = np.asarray(obj['bbox_3d_obb'], dtype=float)
        a = np.asarray(obj['bbox_3d'], dtype=float)
        if (b.shape != (9,) or a.shape != (6,) or not np.isfinite(b).all()
                or not np.isfinite(a).all() or (b[3:6] <= 0).any()):
            raise ValueError(f'Invalid box: {directory}, {i}')
        rot = Rotation.from_euler('ZXY', b[6:]).as_matrix()
        expected = np.r_[b[:3], np.abs(rot) @ b[3:6]]
        if not np.allclose(expected, a, atol=1e-6, rtol=0):
            raise ValueError(f'OBB/AABB mismatch: {directory}, {i}')
        half = b[3:6] / 2 + MESH_PAD
        outer = np.abs(rot) @ half
        # Prefilter in world axes. A padded OBB can exceed the padded AABB.
        where = np.flatnonzero((np.abs(axes[0] - b[0]) <= outer[0])
                               & (np.abs(axes[1] - b[1]) <= outer[1])
                               & (np.abs(axes[2] - b[2]) <= outer[2]))
        delta = vertices[where] - b[:3]
        in_obb = where[(np.abs(delta @ rot) <= half).all(1)]
        in_aabb = where[(np.abs(delta) <= a[3:] / 2 + MESH_PAD).all(1)]
        hits[i] = np.bincount(ids[in_obb], minlength=bins)[native_ids]
        aabb_hits[i] = np.bincount(ids[in_aabb], minlength=bins)[native_ids]
        rows.append(dict(row=i, bbox_id=obj['bbox_id'], category=names[i],
                         obb_vertices=len(in_obb), aabb_vertices=len(in_aabb)))
    unions = totals[None, :] + np.array([r['obb_vertices'] for r in rows])[:, None] - hits
    scores = hits / np.maximum(unions, 1)
    matches = match_instances(scores, names, names_raw)
    for i, row in enumerate(rows):
        best = int(scores[i].argmax()) if hits[i].any() else None
        j = matches.get(i)
        row.update(best_native_id=None, best_native_label=None, best_jaccard=None,
                   matched_id=None, matched_label=None, native_vertices=None,
                   jaccard=None, coverage_obb=None, purity_obb=None,
                   coverage_aabb=None, purity_aabb=None, center_delta_m=None)
        if best is not None:
            row.update(best_native_id=native_ids[best], best_native_label=names_raw[best],
                       best_jaccard=scores[i, best])
        if j is not None:
            center = instances[i]['bbox_3d_obb'][:3]
            row.update(matched_id=native_ids[j], matched_label=names_raw[j],
                       native_vertices=totals[j], jaccard=scores[i, j],
                       coverage_obb=hits[i, j] / totals[j],
                       purity_obb=hits[i, j] / row['obb_vertices'],
                       coverage_aabb=aabb_hits[i, j] / totals[j],
                       purity_aabb=(aabb_hits[i, j] / row['aabb_vertices']
                                    if row['aabb_vertices'] else None),
                       center_delta_m=np.linalg.norm(centers[j] - center))
        row['native_candidates'] = int((scores[i] >= MIN_JACCARD).sum())
    inverse = {j: i for i, j in matches.items()}
    native = [dict(native_id=g['objectId'], native_label=g['label'],
                   vertices=totals[j], matched_row=inverse.get(j),
                   es_candidates=int((scores[:, j] >= MIN_JACCARD).sum()))
              for j, g in enumerate(groups)]
    return rows, native, len(vertices)


def outside_rgb(corners, k, width, height):
    """Reject only when all corners lie beyond the same plane, with 2 px slack."""
    u, v, z = (corners @ k.T).T
    return ((z <= 0).all() or (u < -2 * z).all() or (v < -2 * z).all()
            or (u > (width + 2) * z).all() or (v > (height + 2) * z).all())


def check_trajectory(root, scene, rows):
    """Check every RGB frustum and every nonzero depth pixel for unseen targets."""
    from igdet.embodiedscan_geometry import DEPTH_DIVISORS, camera_intrinsics
    poses = np.stack([f['cam2global'] for f in scene['images']])
    if (poses.shape[1:] != (4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[:, 3, :], [0, 0, 0, 1])):
        raise ValueError(f"Invalid camera trajectory: {scene['sample_idx']}")
    poses = np.asarray(scene['axis_align_matrix']) @ poses
    boxes = []
    for row in rows:
        obj = scene['instances'][row['row']]
        a, b = np.asarray(obj['bbox_3d']), np.asarray(obj['bbox_3d_obb'])
        boxes.append((a[:3] + CORNERS * a[3:], b[:3],
                      Rotation.from_euler('ZXY', b[6:]).as_matrix(), b[3:6] / 2 + DEPTH_PAD))
        row.update(possible_rgb_frames=0, peak_depth_points=0)
    for f, pose, inv in zip(scene['images'], poses, np.linalg.inv(poses)):
        k = camera_intrinsics(scene, f)
        kd = camera_intrinsics(scene, f, depth=True)
        with Image.open(root / f['img_path']) as im:
            width, height = im.size
        d = cv2.imread(str(root / f['depth_path']), cv2.IMREAD_UNCHANGED)
        if d is None or d.dtype != np.uint16 or d.shape != (172, 224):
            raise ValueError(f"Invalid depth image: {f['depth_path']}")
        v, u = np.nonzero(d)
        z = d[v, u] / DEPTH_DIVISORS['3rscan']
        camera = np.stack((u * z, v * z, z), axis=1) @ np.linalg.inv(kd).T
        points = camera @ pose[:3, :3].T + pose[:3, 3]
        for row, (corners, center, rot, half) in zip(rows, boxes):
            xyz = corners @ inv[:3, :3].T + inv[:3, 3]
            if not outside_rgb(xyz, k, width, height):
                row['possible_rgb_frames'] += 1
            local = (points - center) @ rot
            n = int((np.abs(local) <= half).all(1).sum())
            row['peak_depth_points'] = max(row['peak_depth_points'], n)


def audit_scene(root, split, scene, categories, detection):
    from .clean_embodiedscan_mp3d import visible_rows
    sid = scene['sample_idx']
    directory = root / sid
    visible_rows(scene)
    align = np.asarray(scene['axis_align_matrix'])
    if (align.shape != (4, 4) or not np.isfinite(align).all()
            or not np.allclose(align[3], [0, 0, 0, 1])
            or not np.allclose(align[:3, :3].T @ align[:3, :3], np.eye(3), atol=1e-5)):
        raise ValueError(f'Invalid axis alignment: {sid}')
    frames = scene['images']
    for f in (frames[0], frames[-1]):
        pose_file = directory / 'sequence' / (Path(f['img_path']).name.split('.')[0] + '.pose.txt')
        if not np.allclose(np.loadtxt(pose_file), f['cam2global'], atol=1e-4, rtol=0):
            raise ValueError(f'Pose mismatch: {pose_file}')
    names = [categories[obj['bbox_label_3d']] for obj in scene['instances']]
    rows, native, vertices = mesh_metrics(scene, directory, names)
    visible = Counter(i for f in frames for i in f['visible_instance_ids'])
    for row in rows:
        row.update(split=split, scene=sid, detection=row['category'] in detection,
                   frames=len(frames), visible_frames=visible[row['row']],
                   possible_rgb_frames=None, peak_depth_points=None)
    for obj in native:
        obj.update(split=split, scene=sid)
    unseen = [r for r in rows if r['detection'] and not r['visible_frames']]
    if unseen:
        check_trajectory(root, scene, unseen)
    for r in rows:
        r['outside_all_views'] = (r['possible_rgb_frames'] == 0 and r['peak_depth_points'] == 0)
        r['action'] = 'exclude' if split == 'train' and r['outside_all_views'] else 'keep'
    summary = dict(split=split, scene=sid, vertices=vertices,
                   native_instances=len(native), es_instances=len(rows),
                   matched=sum(r['matched_id'] is not None for r in rows),
                   unseen=len(unseen), excluded=sum(r['action'] == 'exclude' for r in rows))
    return rows, native, summary
