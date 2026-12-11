"""Export one EmbodiedScan source per process, from the V4T repository root.

    python tools/misc/visualize_embodiedscan_aabb.py scannet

Repeat for 3rscan and matterport3d. By default each scene gets its PLY,
three overview images and matched RGB / PLY camera projections. Use
--projections-only for RGB overlays alone. Run with source "gallery" to index.
"""
import argparse
import colorsys
import csv
import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# Load the CPU-only geometry helpers without initializing the detector or NPU.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'igdet'))
from embodiedscan_geometry import DEPTH_DIVISORS, camera_intrinsics, unproject_depth
from embodiedscan_ply import CORNERS, EDGES, write_ply

cv2.setNumThreads(1)
CONTEXT = {'wall', 'floor', 'ceiling', 'object'}
VIEWS = [('top', -90, 90), ('oblique_1', -52, 34), ('oblique_2', 128, 34)]
WIDTH, HEIGHT = 1600, 1200
FILES = ['scene.ply', *(name + '.jpg' for name, _, _ in VIEWS), 'scene.json']


def class_color(name, label):
    if name in CONTEXT:
        return {'wall': (118, 153, 180), 'floor': (111, 163, 146),
                'ceiling': (151, 139, 176), 'object': (176, 180, 186)}[name]
    rgb = colorsys.hsv_to_rgb((label * .61803398875) % 1., .72, 1.)
    return tuple(round(channel * 255) for channel in rgb)


def native_cloud(root, source, sid):
    if source == 'scannet':
        raw = np.fromfile(root / source / 'points' / (sid + '.bin'), '<f4').reshape(-1, 6)
        return raw[:, :3], raw[:, 3:].clip(0, 255).astype(np.uint8), 'scannet_bin'
    folder = root / source / sid
    # 3RScan's refined OBJ stores interleaved vertex, normal and UV triplets.
    # The annotated PLY has semantic palette colors instead of texture colors.
    obj = (folder / 'mesh.refined.v2.obj').read_bytes()
    if (folder / 'mesh.refined_1.png').exists():
        raise ValueError('multiple texture atlases')
    records = obj.split(b'\nusemtl ', 1)[0].split(b'\nf ', 1)[0]
    records = records[records.index(b'\nv ') + 3:].replace(b'\nv ', b'\n')
    records = records.replace(b'\nvn ', b' ').replace(b'\nvt ', b' ')
    vertices = np.loadtxt(records.splitlines(), dtype=np.float32, usecols=(0, 1, 2, 6, 7))
    texture = cv2.imread(str(folder / 'mesh.refined_0.png'))
    if texture is None:
        raise ValueError('no texture')
    h, w = texture.shape[:2]
    # Some original OBJs contain uninitialized UVs. Retain their geometry
    # and use neutral gray rather than indexing an unrelated texture pixel.
    uv = vertices[:, 3:5]
    valid = ((uv >= 0) & (uv <= 1)).all(axis=1)
    u = np.floor(uv[valid, 0] * w).astype(int).clip(0, w - 1)
    v = np.floor((1 - uv[valid, 1]) * h).astype(int).clip(0, h - 1)
    rgb = np.full((len(vertices), 3), 128, np.uint8)
    rgb[valid] = texture[v, u, ::-1]
    return vertices[:, :3], rgb, '3rscan_textured_mesh'


def selected_views(scene, limit):
    """Spread camera centers and viewing directions across the region."""
    frames = scene['images']
    if len(frames) <= limit:
        return list(range(len(frames)))
    poses = np.asarray([f['cam2global'] for f in frames])
    centers = poses[:, :3, 3]
    features = np.column_stack((centers, 2. * poses[:, :3, 2]))
    selected = []
    distances = np.full(len(poses), np.inf)
    index = int(np.argmin(np.linalg.norm(centers - np.median(centers, axis=0), axis=1)))
    for _ in range(limit):
        selected.append(index)
        delta = features - features[index]
        distances = np.minimum(distances, np.einsum('ij,ij->i', delta, delta))
        distances[selected] = -1
        index = int(distances.argmax())
    return selected


def depth_cloud(root, scene, source, limit):
    frames = scene['images']
    indices = selected_views(scene, limit)
    points, colors, used = [], [], []
    for idx in indices:
        frame = frames[idx]
        depth = cv2.imread(str(root / frame['depth_path']), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2:
            raise ValueError(f"invalid depth {frame['depth_path']}")
        k = camera_intrinsics(scene, frame, depth=True)
        divisor = DEPTH_DIVISORS[source]
        stride = max(1, round(np.sqrt(depth.size / max(12000, 130000 // len(indices)))))
        camera = unproject_depth(depth, k, np.eye(4), divisor, stride=stride)
        if not len(camera):
            camera = unproject_depth(depth, k, np.eye(4), divisor, stride=1)
        if not len(camera):
            continue
        rgb = cv2.imread(str(root / frame['img_path']), cv2.IMREAD_REDUCED_COLOR_2)
        if rgb is None:
            raise ValueError(f"invalid RGB {frame['img_path']}")
        image = camera @ camera_intrinsics(scene, frame).T
        uv = np.floor(image[:, :2] / image[:, 2:] / 2).astype(int)
        valid = ((uv >= 0) & (uv < [rgb.shape[1], rgb.shape[0]])).all(axis=1)
        if not np.any(valid):
            continue
        uv = uv[valid]
        pose = np.asarray(frame['cam2global'])
        points.append((camera[valid] @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32))
        colors.append(rgb[uv[:, 1], uv[:, 0], ::-1])
        used.append(idx)
    if not points:
        if limit < len(frames):
            return depth_cloud(root, scene, source, len(frames))
        raise ValueError('no valid RGB-D points')
    return np.concatenate(points), np.concatenate(colors), used


def cloud(root, scene, limit):
    source, sid = scene['sample_idx'].split('/', 1)
    used, fallback = [], ''
    if source != 'matterport3d':
        try:
            xyz, rgb, mode = native_cloud(root, source, sid)
        except (OSError, ValueError) as exc:
            fallback = str(exc)
    if source == 'matterport3d' or fallback:
        xyz, rgb, used = depth_cloud(root, scene, source, limit)
        mode = 'rgbd'
    align = np.asarray(scene['axis_align_matrix'], dtype=np.float32)
    xyz = xyz @ align[:3, :3].T + align[:3, 3]
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('empty or nonfinite cloud')
    if mode == 'rgbd':
        # Keep one representative vertex per occupied 1.5 cm voxel.
        voxel = np.floor(xyz / .015).astype(np.int64)
        voxel -= voxel.min(axis=0)
        keys = np.ravel_multi_index(voxel.T, voxel.max(axis=0) + 1)
        idx = np.unique(keys, return_index=True)[1]
        if len(idx) > 200000:
            idx = np.random.default_rng(42).choice(idx, 200000, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    return xyz, rgb, dict(cloud=mode, view_indices=used, fallback=fallback)


def annotation(scene, labels):
    rows = []
    for i, box in enumerate(scene.get('instances', [])):
        category = int(box['bbox_label_3d'])
        name = labels[category]
        rows.append(dict(row=i, bbox_id=int(box['bbox_id']), label=category, name=name,
                         rgb=list(class_color(name, category)), aabb=list(map(float, box['bbox_3d']))))
    b = np.asarray([r['aabb'] for r in rows], np.float32).reshape(-1, 6)
    if not np.isfinite(b).all() or (b[:, 3:] <= 0).any():
        raise ValueError('bad AABB')
    return rows, b[:, None, :3] + CORNERS * b[:, None, 3:]


def label_boxes(canvas, pixels, rows, top=58, bottom=32):
    height, width = canvas.shape[:2]
    occupied = np.zeros(((height + 7) // 8, (width + 7) // 8), dtype=bool)
    # The row number is unique even when the source bbox_id is reused.
    for i in sorted(range(len(rows)), key=lambda j: np.ptp(pixels[j], axis=0).prod()):
        row = rows[i]
        if row['name'] in CONTEXT:
            continue
        label = f"{row['row']} {row['name']}"
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)
        w, h = w + 12, h + base + 7
        lo, hi = pixels[i].min(0), pixels[i].max(0)
        anchor = (lo[0] + hi[0]) // 2
        for x, y in ((anchor - w // 2, lo[1] - h), (anchor - w // 2, hi[1]),
                     (lo[0], lo[1]), (hi[0] - w, hi[1] - h),
                     (anchor - w // 2, (lo[1] + hi[1] - h) // 2)):
            x = min(max(6, int(x)), width - w - 6)
            y = min(max(top, int(y)), height - h - bottom)
            area = occupied[y//8:(y+h)//8+1, x//8:(x+w)//8+1]
            if area.any():
                continue
            area[:] = True
            cv2.rectangle(canvas, (x, y), (x+w, y+h), (14, 19, 29), -1)
            cv2.line(canvas, (x+2, y+2), (x+2, y+h-2), row['rgb'], 3)
            cv2.putText(canvas, label, (x+7, y+h-6), cv2.FONT_HERSHEY_SIMPLEX, .48,
                        (252, 252, 252), 1, cv2.LINE_AA)
            break


def render(path, view, xyz, rgb, rows, corners, caption):
    name, azimuth, elevation = view
    a, e = np.radians([azimuth, elevation])
    axes = np.array([[-np.sin(a), np.cos(a), 0],
                     [np.sin(e)*np.cos(a), np.sin(e)*np.sin(a), -np.cos(e)],
                     [np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)]], np.float32)
    projected = xyz @ axes.T
    xy = projected[:, :2]
    bound = np.quantile(xy, [.004, .996], axis=0)
    box_xy = corners @ axes[:2].T
    if len(rows):
        box_min, box_max = box_xy.min(axis=(0, 1)), box_xy.max(axis=(0, 1))
        # Matterport views also see adjacent rooms. Focus on the annotated region.
        margin = np.maximum((box_max - box_min) * .12, .6)
        bound[0] = np.minimum(box_min, np.maximum(box_min - margin, bound[0]))
        bound[1] = np.maximum(box_max, np.minimum(box_max + margin, bound[1]))
    scale = np.min([WIDTH - 100, HEIGHT - 160] / np.maximum(bound[1] - bound[0], .3))
    shift = [WIDTH / 2, HEIGHT / 2 + 16] - bound.mean(axis=0) * scale
    pixels = np.rint(xy * scale + shift).astype(np.int32)
    valid = ((pixels[:, 0] >= 0) & (pixels[:, 0] < WIDTH) &
             (pixels[:, 1] >= 55) & (pixels[:, 1] < HEIGHT - 26))
    z = projected[valid, 2]
    addr = pixels[valid, 1] * WIDTH + pixels[valid, 0]
    # Draw the closest point at each pixel and expand sparse point splats.
    zbuf = np.full(WIDTH * HEIGHT, -np.inf, np.float32)
    np.maximum.at(zbuf, addr, z)
    keep = z >= zbuf[addr]
    canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    canvas.reshape(-1, 3)[addr[keep]] = rgb[valid][keep]
    radius = 4 if len(xyz) < 85000 else 3
    cv2.dilate(canvas, np.ones((radius, radius), np.uint8), dst=canvas)
    cv2.addWeighted(canvas, .79, canvas, 0., 13, dst=canvas)
    region = np.rint(box_xy * scale + shift).astype(np.int32)
    for i in sorted(range(len(rows)), key=lambda j: rows[j]['name'] not in CONTEXT):
        row = rows[i]
        lines = region[i][EDGES] if name != 'top' else [region[i, [0, 2, 6, 4, 0]]]
        weight = 1 if row['name'] in CONTEXT else 2
        cv2.polylines(canvas, lines, False, row['rgb'], weight, cv2.LINE_AA)
    label_boxes(canvas, region, rows)
    cv2.rectangle(canvas, (0, 0), (WIDTH, 53), (23, 30, 43), -1)
    cv2.putText(canvas, caption, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .67, (232, 240, 249), 1, cv2.LINE_AA)
    title = 'TOP  +Y up' if name == 'top' else f'AZ {azimuth}  /  EL {elevation}'
    cv2.putText(canvas, title, (WIDTH-227, 35), cv2.FONT_HERSHEY_SIMPLEX, .61, (123, 215, 225), 1, cv2.LINE_AA)
    metres = min((.05, .1, .2, .5, 1, 2, 5, 10, 20), key=lambda m: abs(np.log(m * scale / 125)))
    length = int(round(metres * scale))
    cv2.line(canvas, (20, HEIGHT-14), (20+length, HEIGHT-14), (225, 232, 242), 2)
    cv2.putText(canvas, f'{metres:g} m', (30+length, HEIGHT-8), cv2.FONT_HERSHEY_SIMPLEX,
                .52, (225, 232, 242), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise IOError(path)


def project_edges(corners, cam2aligned, intrinsic, image_shape, near=.05):
    """Clip all box edges at the near plane and then at the RGB image boundary."""
    height, width = image_shape
    extrinsic = np.linalg.inv(cam2aligned)
    camera = corners @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    edges = camera[:, EDGES, :]
    box_ids, line_ids = np.nonzero(edges[..., 2].max(axis=2) >= near)
    lines = edges[box_ids, line_ids]
    outside, end = np.nonzero(lines[..., 2] < near)
    p = lines[outside, end]
    delta = lines[outside, 1 - end] - p
    lines[outside, end] = p + delta * ((near - p[:, 2]) / delta[:, 2])[:, None]
    projected = lines @ intrinsic.T
    xy = projected[..., :2] / projected[..., 2:]
    # Reject common out-of-frame segments before clipping individual edges.
    keep = ((xy.max(axis=1) >= -.5) & (xy.min(axis=1) < [width - .5, height - .5])).all(axis=1)
    pixels = np.rint(xy[keep]).clip(-2**28, 2**28).astype(np.int32)
    result = {}
    for i, (a, b) in zip(box_ids[keep], pixels.tolist()):
        ok, start, finish = cv2.clipLine((0, 0, width, height), a, b)
        if ok:
            result.setdefault(int(i), []).append((start, finish))
    return result


def read_surface(path):
    """Read only the surface vertices, excluding the densely sampled box edges."""
    from plyfile import PlyData

    vertices = PlyData.read(path)['vertex'].data
    surface = vertices[vertices['box_row'] == -1]
    xyz = np.column_stack([surface[key] for key in ('x', 'y', 'z')])
    rgb = np.column_stack([surface[key] for key in ('red', 'green', 'blue')])
    return xyz, rgb


def project_surface(surface, pose, intrinsic, height, width):
    """Rasterize aligned PLY points at the RGB resolution with nearest-depth splats."""
    xyz, colors = surface
    extrinsic = np.linalg.inv(pose)
    camera = xyz @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    front = np.flatnonzero(camera[:, 2] >= .05)
    pixels = camera[front] @ intrinsic.T
    xy = np.rint(pixels[:, :2] / pixels[:, 2:])
    inside = ((xy >= 0) & (xy < [width, height])).all(axis=1)
    ids = front[inside]
    xy = xy[inside].astype(np.int32)
    # Larger ranks are nearer. Max pooling over ranks keeps the nearest point's
    # RGB triple intact even when splats overlap.
    order = np.argsort(camera[ids, 2])[::-1]
    x, y = xy[order].T
    ranks = np.zeros((height, width), np.float32)
    np.maximum.at(ranks, (y, x), np.arange(1, len(ids) + 1, dtype=np.float32))
    size = 5 if len(ids) > 30000 else 9
    cv2.dilate(ranks, np.ones((size, size), np.uint8), dst=ranks)
    palette = np.empty((len(ids) + 1, 3), np.uint8)
    palette[0] = (14, 18, 24)
    palette[1:] = colors[ids[order]]
    return np.take(palette, ranks.astype(np.int32), axis=0, mode='clip'), len(ids)


def draw_frame(root, scene, index, rows, corners, output, surface=None, rgb_frame=None):
    frame = scene['images'][index]
    path = root / frame['img_path']
    pose = np.asarray(scene['axis_align_matrix']) @ np.asarray(frame['cam2global'])
    intrinsic = camera_intrinsics(scene, frame)
    if surface is None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f'cannot read RGB frame {path}')
        height, width = bgr.shape[:2]
        canvas = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        height, width = rgb_frame['height'], rgb_frame['width']
        canvas, point_count = project_surface(surface, pose, intrinsic, height, width)
    # Visibility is defined in the original instance row order, not by bbox_id.
    visible = frame.get('visible_instance_ids')
    ids = list(range(len(rows))) if visible is None else list(map(int, visible))
    if any(i < 0 or i >= len(rows) for i in ids):
        raise ValueError(f'invalid visible row for {path}')
    lines = project_edges(corners[ids], pose, intrinsic, (height, width))
    projected = {ids[i]: np.asarray(segments, np.int32) for i, segments in lines.items()}
    for i in sorted(projected, key=lambda j: rows[j]['name'] not in CONTEXT):
        color = rows[i]['rgb']
        weight = 1 if rows[i]['name'] in CONTEXT else 2
        cv2.polylines(canvas, projected[i], False, color, weight, cv2.LINE_AA)
    label_boxes(canvas, [p.reshape(-1, 2) for p in projected.values()],
                [rows[i] for i in projected], top=5, bottom=5)
    filename = f'{index:06d}.jpg'
    if not cv2.imwrite(str(output / filename), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise IOError(output / filename)
    result = dict(index=index, file=filename, img_path=frame['img_path'], width=width, height=height,
                  visibility='official' if visible is not None else 'frustum', rows=sorted(projected))
    if surface is not None:
        if result != rgb_frame:
            raise ValueError(f'inconsistent RGB and PLY frame projections for {path}')
        result['points_in_view'] = point_count
    return result


def export_frames(args, split, scene, labels, dest, *, from_ply=False):
    frames = scene['images']
    count = len(frames) if args.projection_frames == 'all' else min(len(frames), args.projection_frames)
    indices = np.rint(np.linspace(0, len(frames) - 1, count)).astype(int).tolist()
    kind = 'ply' if from_ply else 'rgb'
    folder = dest / f'{kind}_{args.projection_frames}'
    rows, corners = annotation(scene, labels)
    # Invalidate projections after edits to boxes, visibility, poses or intrinsics.
    signature = hashlib.sha256(json.dumps(rows, sort_keys=True).encode())
    signature.update(np.asarray(scene['axis_align_matrix'], '<f8').tobytes())
    for i in indices:
        frame = frames[i]
        signature.update(frame['img_path'].encode())
        signature.update(np.asarray(frame['cam2global'], '<f8').tobytes())
        signature.update(camera_intrinsics(scene, frame).astype('<f8').tobytes())
        signature.update(str(frame.get('visible_instance_ids')).encode())
    if from_ply:
        stat = (dest / 'scene.ply').stat()
        signature.update(f'{stat.st_size}/{stat.st_mtime_ns}'.encode())
    signature = signature.hexdigest()
    if (folder / 'frames.json').is_file():
        with (folder / 'frames.json').open() as f:
            previous = json.load(f)
        if (previous.get('signature') == signature and
                [v['index'] for v in previous['frames']] == indices and
                all((folder / v['file']).is_file() for v in previous['frames'])):
            return previous['summary']
    dest.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f'.{kind}-', dir=dest))
    try:
        surface, rgb_frames = None, {}
        if from_ply:
            surface = read_surface(dest / 'scene.ply')
            with (dest / f'rgb_{args.projection_frames}' / 'frames.json').open() as f:
                rgb_frames = {v['index']: v for v in json.load(f)['frames']}
        projections = [draw_frame(args.data_root, scene, i, rows, corners, tmp,
                                  surface, rgb_frames.get(i)) for i in indices]
        status = 'unpublished' if 'instances' not in scene else ('annotated' if rows else 'empty')
        summary = dict(scene=scene['sample_idx'], split=split, status=status, boxes=len(rows),
                       frame_count=len(frames), indices=indices, projected=[len(p['rows']) for p in projections],
                       directory=str(dest.relative_to(args.output)))
        with (tmp / 'frames.json').open('w') as f:
            json.dump(dict(summary=summary, boxes=rows, frames=projections, signature=signature),
                      f, allow_nan=False)
        os.chmod(tmp, 0o755)
        if folder.exists():
            for v in projections:
                (tmp / v['file']).replace(folder / v['file'])
            (tmp / 'frames.json').replace(folder / 'frames.json')
        else:
            tmp.rename(folder)
        return summary
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def export(args, split, scene, labels):
    source, sid = scene['sample_idx'].split('/', 1)
    dest = args.output / source / split / sid
    if args.projection_frames:
        summary = export_frames(args, split, scene, labels, dest)
        if args.projections_only:
            return summary
    summary = export_cloud(args, split, scene, labels, dest)
    if args.projection_frames:
        export_frames(args, split, scene, labels, dest, from_ply=True)
    return summary


def export_cloud(args, split, scene, labels, dest):
    rows, corners = annotation(scene, labels)
    if dest.exists() and all((dest / name).is_file() for name in FILES):
        with (dest / 'scene.json').open() as f:
            previous = json.load(f)
        if previous['boxes'] == rows:
            return previous['summary']
    dest.parent.mkdir(parents=True, exist_ok=True)
    xyz, rgb, meta = cloud(args.data_root, scene, args.depth_views)
    status = 'unpublished' if 'instances' not in scene else ('annotated' if rows else 'empty')
    caption = f"{scene['sample_idx']}  /  {split}  /  "
    caption += 'GT unavailable' if status == 'unpublished' else f'{len(rows)} AABBs'
    tmp = Path(tempfile.mkdtemp(prefix='.render-', dir=dest.parent))
    try:
        count = write_ply(tmp / 'scene.ply', xyz, rgb, rows, corners)
        # Remove the roof from the preview only, retaining the full PLY.
        ceilings = [r['aabb'][2] - r['aabb'][5] / 2 for r in rows if r['name'] == 'ceiling']
        roof = np.quantile(xyz[:, 2], .995)
        cutoff = max(ceilings) - .06 if ceilings else roof - .10
        visible = xyz[:, 2] <= cutoff
        if visible.sum() > len(xyz) * .40:
            preview_xyz, preview_rgb = xyz[visible], rgb[visible]
        else:
            preview_xyz, preview_rgb = xyz, rgb
        for view in VIEWS:
            render(tmp / (view[0] + '.jpg'), view, preview_xyz, preview_rgb, rows, corners, caption)
        summary = dict(scene=scene['sample_idx'], split=split, status=status, boxes=len(rows),
                       points=len(xyz), vertices=count, cloud=meta['cloud'], frames=len(meta['view_indices']),
                       directory=str(dest.relative_to(args.output)))
        with (tmp / 'scene.json').open('w') as f:
            json.dump(dict(summary=summary, boxes=rows, **meta), f, allow_nan=False)
        os.chmod(tmp, 0o755)
        if dest.exists():
            for name in FILES:
                (tmp / name).replace(dest / name)
        else:
            tmp.rename(dest)
        return summary
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def build_gallery(args):
    folder = f'rgb_{args.projection_frames}'
    records = []
    for source in DEPTH_DIVISORS:
        for split in dict.fromkeys(args.splits):
            base = args.output / source / split
            pattern = '*/*' if source == 'matterport3d' else '*'
            for path in sorted(base.glob(f'{pattern}/{folder}/frames.json')):
                with path.open() as f:
                    metadata = json.load(f)
                summary = metadata['summary']
                dest = path.parents[1]
                cloud_metadata = dest / f'ply_{args.projection_frames}' / 'frames.json'
                points = []
                if cloud_metadata.is_file():
                    with cloud_metadata.open() as f:
                        cloud_frames = json.load(f)['frames']
                    if [v['index'] for v in cloud_frames] != summary['indices']:
                        raise ValueError(f'{dest}: mismatched PLY and RGB frames')
                    points = [v['points_in_view'] for v in cloud_frames]
                records.append([summary['directory'], summary['status'], summary['boxes'],
                                summary['frame_count'], summary['indices'],
                                [len(frame['rows']) for frame in metadata['frames']],
                                all((dest / name).is_file() for name in FILES), points])
    if not records:
        raise ValueError(f'no {folder} projections found under {args.output}')
    template = Path(__file__).with_name('embodiedscan_rgb.html').read_text(encoding='utf-8')
    html = template.replace('__FOLDER__', folder).replace(
        '__SCENES__', json.dumps(records, separators=(',', ':')).replace('<', r'\u003c'))
    output = args.output / f'{folder}.html'
    output.write_text(html, encoding='utf-8')
    if args.projection_frames == 10:
        (args.output / 'index.html').write_text(html, encoding='utf-8')
    print(f'{output}: {len(records)} scenes, {sum(len(record[4]) for record in records)} frames')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=(*DEPTH_DIVISORS, 'gallery'))
    parser.add_argument('--data-root', type=Path, default=Path('data/embodiedscan'))
    parser.add_argument('--output', type=Path, default=Path('work_dirs/embodiedscan_full_prepared_aabb_vis'))
    parser.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val', 'test'])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--depth-views', type=int, default=32)
    parser.add_argument('--projection-frames', default='10', metavar='N|all',
                        help='Uniform RGB frames per scene, 0 disables overlays, all selects every frame')
    parser.add_argument('--projections-only', action='store_true', help='Skip point clouds and 3D previews')
    args = parser.parse_args()
    if args.projection_frames != 'all':
        if not args.projection_frames.isdecimal():
            parser.error('projection-frames must be a nonnegative integer or all')
        args.projection_frames = int(args.projection_frames)
    if not args.projection_frames and (args.projections_only or args.source == 'gallery'):
        parser.error('RGB export requires a positive count or all')
    if min(args.depth_views, args.threads) <= 0:
        parser.error('depth-views and threads must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.source == 'gallery':
        build_gallery(args)
        return
    start = time.monotonic()
    print(f'pid={os.getpid()} source={args.source} threads={args.threads}', flush=True)
    failures = []
    for split in dict.fromkeys(args.splits):
        path = args.data_root / 'full_prepared_aabb' / f'embodiedscan_infos_{split}.pkl'
        with path.open('rb') as f:
            data = pickle.load(f)
        labels = {int(v): k for k, v in data['metainfo']['categories'].items()}
        scenes = [s for s in data['data_list'] if s['sample_idx'].startswith(args.source + '/')][:args.limit]
        del data
        assert len({s['sample_idx'] for s in scenes}) == len(scenes)
        print(f'{split}: {len(scenes)} scenes', flush=True)
        results = []
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            jobs = {pool.submit(export, args, split, s, labels): s['sample_idx'] for s in scenes}
            for i, job in enumerate(as_completed(jobs), 1):
                try:
                    results.append(job.result())
                except Exception:
                    failures.append(jobs[job])
                    print('ERROR', jobs[job], traceback.format_exc(), flush=True)
                if i % 25 == 0 or i == len(scenes):
                    print(f'{split} {i}/{len(scenes)} ok={len(results)} errors={len(failures)} '
                          f'elapsed={time.monotonic()-start:.1f}s', flush=True)
        if results:
            filename = f'{split}_rgb_{args.projection_frames}.csv' if args.projections_only else f'{split}.csv'
            index = args.output / args.source / filename
            with index.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(sorted(results, key=lambda result: result['scene']))
        del jobs, scenes
    if failures:
        raise SystemExit(f'Failed: {failures}')
    print('DONE', args.source, flush=True)


if __name__ == '__main__':
    main()
