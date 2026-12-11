"""CPU renderers for aligned EmbodiedScan AABBs and calibrated RGB views."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .embodiedscan_geometry import DEPTH_DIVISORS, camera_intrinsics, unproject_depth


_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
          (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_GT = (33, 213, 95)
_PRED = (255, 146, 55)
_ANCHOR = (71, 158, 245)
_TEXT = (246, 248, 252)
_BACKGROUND = (22, 27, 34)


def project_box_edges(corners, cam2aligned, intrinsic, image_shape, near=.05):
    """Project AABB edges, clipping in camera depth before the image window."""
    aligned_to_cam = np.linalg.inv(cam2aligned)
    camera = corners @ aligned_to_cam[:3, :3].T + aligned_to_cam[:3, 3]
    height, width = image_shape
    for start, end in _EDGES:
        p, q = camera[[start, end]]
        if not np.isfinite([p, q]).all() or max(p[2], q[2]) < near:
            continue
        if p[2] < near:
            p = p + (q - p) * ((near - p[2]) / (q[2] - p[2]))
        if q[2] < near:
            q = q + (p - q) * ((near - q[2]) / (p[2] - q[2]))
        pixels = np.stack((p, q)) @ intrinsic.T
        xy = np.rint(pixels[:, :2] / pixels[:, 2:]).clip(-2**28, 2**28)
        ok, first, second = cv2.clipLine((0, 0, width, height),
                                         *map(tuple, xy.astype(int).tolist()))
        if ok:
            yield first, second


def _draw_rgb_boxes(rgb, corners, labels, cam2aligned, intrinsic, color):
    for box, label in zip(corners, labels):
        edges = list(project_box_edges(box, cam2aligned, intrinsic, rgb.shape[:2]))
        if edges:
            for start, end in edges:
                cv2.line(rgb, start, end, color, 1, cv2.LINE_AA)
            x, y = min((pt for edge in edges for pt in edge), key=lambda pt: pt[1])
            cv2.putText(rgb, label, (x, max(y-2, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        .3, color, 1, cv2.LINE_AA)


def _bev(gt, pred, anchors, points, depth_views):
    height, width = 520, 710
    canvas = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    reference = gt.reshape(-1, 3) if len(gt) else pred.reshape(-1, 3)
    if not len(reference):
        reference = points if len(points) else anchors
    if not len(reference):
        reference = np.zeros((1, 3))
    low, high = reference[:, :2].min(0), reference[:, :2].max(0)
    center = (low + high) / 2
    span = np.maximum(high - low, 1.)
    scale = min((width-60) / span[0], (height-85) / span[1]) * .85

    def pixels(xy):
        return np.rint((xy - center) * [scale, -scale] + [width/2, height/2+12])

    def visible_pixels(xyz):
        xy = pixels(xyz[:, :2])
        keep = ((xy >= [0, 36]) & (xy < [width, height-4])).all(1)
        return xy[keep].astype(int)

    xy = visible_pixels(points)
    canvas[xy[:, 1], xy[:, 0]] = (91, 100, 111)
    for x, y in visible_pixels(anchors):
        cv2.circle(canvas, (x, y), 1, _ANCHOR, -1)
    for boxes, color in ((gt, _GT), (pred, _PRED)):
        for box in boxes:
            # AABB bottom corners have indices 0, 3, 7, 4.
            xy = pixels(box[[0, 3, 7, 4], :2]).clip(-2**28, 2**28).astype(np.int32)
            cv2.polylines(canvas, [xy], True, color, 2, cv2.LINE_AA)
    canvas[:36] = _BACKGROUND
    cv2.putText(canvas, 'Aligned XY (m)', (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                .56, _TEXT, 1, cv2.LINE_AA)
    for x, text, color in ((174, 'GT', _GT), (232, 'Prediction', _PRED),
                           (352, 'Query anchors', _ANCHOR),
                           (490, f'Sensor depth ({depth_views} views)', (162, 170, 181))):
        cv2.putText(canvas, text, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    bar = min(1., (width/3) / scale)
    cv2.line(canvas, (14, height-16), (14+round(bar*scale), height-16), _TEXT, 2)
    cv2.putText(canvas, f'{bar:.2g} m', (14, height-25), cv2.FONT_HERSHEY_SIMPLEX,
                .4, _TEXT, 1, cv2.LINE_AA)
    return canvas


def render_embodiedscan_detections(inputs, sample, classes, anchors, *,
                                  num_views, score_thr, max_predictions,
                                  raw_scene=None, data_root=None):
    """Build RGB projection and BEV image summaries from one validation sample."""
    gt = sample.eval_ann_info
    pred = sample.pred_instances_3d
    scores = pred.scores_3d.detach().cpu().numpy()
    keep = np.argsort(-scores, kind='stable')
    keep = keep[scores[keep] >= score_thr][:max_predictions]
    gt_corners = gt['gt_bboxes_3d'].to('cpu').corners.numpy().reshape(-1, 8, 3)
    pred_corners = pred.bboxes_3d.to('cpu').corners.numpy().reshape(-1, 8, 3)[keep]
    gt_labels = [classes[int(i)] for i in gt['gt_labels_3d']]
    pred_ids = pred.labels_3d.detach().cpu().numpy()[keep]
    pred_labels = [f'{classes[int(i)]} {score:.2f}' for i, score in zip(pred_ids, scores[keep])]
    images = inputs['img']
    align = np.asarray(inputs['axis_align_matrix'], dtype=np.float64)
    positions = sample.metainfo['view_indices']
    selected = np.rint(np.linspace(0, len(images)-1, min(num_views, len(images)))).astype(int)
    poses = align @ np.asarray(inputs['view_cam2world'], dtype=np.float64)
    rows = []
    for view in selected:
        height, width = map(int, inputs['view_img_shapes'][view])
        bgr = images[view, :, :height, :width].permute(1, 2, 0).cpu().numpy()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        intrinsic = np.asarray(inputs['view_intrinsics'][view], dtype=np.float64)
        cam2aligned = poses[view]
        panels = []
        for corners, labels, color, title in ((gt_corners, gt_labels, _GT, 'Ground truth'),
                                             (pred_corners, pred_labels, _PRED, 'Prediction')):
            panel = rgb.copy()
            _draw_rgb_boxes(panel, corners, labels, cam2aligned, intrinsic, color)
            header = np.full((23, width, 3), _BACKGROUND, dtype=np.uint8)
            text = f'{title} | Frame {int(positions[view])}'
            cv2.putText(header, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
            panels.append(np.concatenate((header, panel)))
        rows.append(np.concatenate(panels, axis=1))
    # The RGB preview samples a few views. BEV compares the anchors with
    # sensor measurements from the entire set of views used by the model.
    depth_points = []
    if raw_scene is not None:
        source = raw_scene['sample_idx'].split('/', 1)[0]
        for view, position in enumerate(positions):
            frame = raw_scene['images'][int(position)]
            path = Path(data_root) / frame['depth_path']
            if path.is_file():
                with Image.open(path) as depth:
                    depth_points.append(unproject_depth(
                        np.asarray(depth), camera_intrinsics(raw_scene, frame, depth=True),
                        poses[view], DEPTH_DIVISORS[source]))
    width = max(row.shape[1] for row in rows)
    rgb_boxes = np.concatenate([np.pad(row, ((0, 0), (0, width-row.shape[1]), (0, 0)))
                                for row in rows])
    points = np.concatenate(depth_points) if depth_points else np.empty((0, 3))
    return {'rgb_boxes': rgb_boxes,
            'bev': _bev(gt_corners, pred_corners, anchors, points, len(depth_points))}


def export_scannet_validation_ply(directory, raw_scene, data_root, sample, classes):
    """Save aligned sensor points and every box passed to the validation metric."""
    import json
    from .embodiedscan_ply import CORNERS, write_ply

    source, scene = raw_scene['sample_idx'].split('/')
    if source != 'scannet':
        raise ValueError(f'ScanNet point cloud required for {scene}')
    points = np.fromfile(Path(data_root) / source / 'points' / f'{scene}.bin',
                         dtype='<f4').reshape(-1, 6)
    align = np.asarray(raw_scene['axis_align_matrix'], dtype=np.float32)
    xyz = points[:, :3] @ align[:3, :3].T + align[:3, 3]
    rgb = points[:, 3:6].clip(0, 255).astype(np.uint8)
    gt, pred = sample.eval_ann_info, sample.pred_instances_3d
    manifest = {'scene': raw_scene['sample_idx'], 'surface_points': len(xyz)}
    for kind, boxes, labels, scores, color in (
            ('gt', gt['gt_bboxes_3d'], gt['gt_labels_3d'], None, _GT),
            ('pred', pred.bboxes_3d, pred.labels_3d.cpu(), pred.scores_3d.cpu(), _PRED)):
        boxes = boxes.to('cpu')
        centers, sizes = boxes.gravity_center.numpy(), boxes.dims.numpy()
        rows = []
        for i, label in enumerate(labels):
            row = dict(row=i, class_id=int(label), category=classes[int(label)],
                       center=centers[i].tolist(), size=sizes[i].tolist(), rgb=color)
            if scores is not None:
                row['score'] = float(scores[i])
            rows.append(row)
        corners = centers[:, None, :] + CORNERS * sizes[:, None, :]
        tmp = directory / f'{kind}.ply.tmp'
        write_ply(tmp, xyz, rgb, rows, corners)
        tmp.replace(directory / f'{kind}.ply')
        manifest[kind] = rows
    tmp = directory / 'scene.json.tmp'
    tmp.write_text(json.dumps(manifest), encoding='utf-8')
    tmp.replace(directory / 'scene.json')
