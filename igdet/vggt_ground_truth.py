from pathlib import Path

import cv2
import numpy as np
from mmcv.transforms import BaseTransform

from mmdet3d.registry import TRANSFORMS


def as_homogeneous(matrix, name='matrix'):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.concatenate(
            [matrix, np.array([[0.0, 0.0, 0.0, 1.0]])], axis=0)
    if matrix.shape != (4, 4):
        raise ValueError(f'{name} must have shape [3, 4] or [4, 4]')
    if not np.isfinite(matrix).all():
        raise ValueError(f'{name} contains non-finite values')
    return matrix


def transform_points(points, transform):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must have shape [N, 3]')
    transform = as_homogeneous(transform, 'transform')
    return points @ transform[:3, :3].T + transform[:3, 3]


def mean_point_distance(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('scale points must have shape [N, 3]')
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError('scale point cloud has no finite points')
    scale = float(np.linalg.norm(points, axis=1).mean())
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError(f'invalid VGGT GT scale: {scale}')
    return scale


def normalize_cameras_to_first_frame(points_aligned, selected_c2w_aligned):
    """Use the first camera as the origin and normalize by mean point distance."""
    c2w = np.asarray(selected_c2w_aligned, dtype=np.float64)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or len(c2w) == 0:
        raise ValueError('selected_c2w_aligned must have shape [V, 4, 4]')
    if not np.isfinite(c2w).all():
        raise ValueError('selected_c2w_aligned contains non-finite values')

    first_w2c = np.linalg.inv(c2w[0])
    scale = mean_point_distance(transform_points(points_aligned, first_w2c))

    normalized_extrinsics = []
    for camera_to_world in c2w:
        relative_w2c = np.linalg.inv(camera_to_world) @ c2w[0]
        relative_w2c[:3, 3] /= scale
        normalized_extrinsics.append(relative_w2c[:3])
    return np.asarray(normalized_extrinsics, dtype=np.float32), np.float32(scale)


def load_and_resize_depth(path, output_shape, depth_scale=1000.0):
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError('depth_scale must be finite and positive')
    height, width = map(int, output_shape)
    if height <= 0 or width <= 0:
        raise ValueError('output_shape must contain positive height and width')
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f'Could not read depth map: {path}')
    if depth.ndim != 2:
        raise ValueError(f'Depth map must be single-channel: {path}')
    if depth.shape != (height, width):
        depth = cv2.resize(
            depth, (width, height), interpolation=cv2.INTER_NEAREST)
    return depth.astype(np.float32) / float(depth_scale)


def build_vggt_ground_truth(raw_points, axis_align_matrix, selected_c2w,
                            depths_metric, max_depth=30.0):
    """Build normalized camera targets and a valid-depth mask for one scene."""
    if not np.isfinite(max_depth) or max_depth <= 0:
        raise ValueError('max_depth must be finite and positive')
    axis_align = as_homogeneous(axis_align_matrix, 'axis_align_matrix')
    selected_c2w = np.asarray(selected_c2w, dtype=np.float64)
    if (selected_c2w.ndim != 3 or selected_c2w.shape[1:] != (4, 4)
            or len(selected_c2w) == 0):
        raise ValueError('selected_c2w must have shape [V, 4, 4]')
    if len(selected_c2w) != len(depths_metric):
        raise ValueError('selected cameras and depth maps must share V')

    points_aligned = transform_points(raw_points, axis_align)
    c2w_aligned = axis_align @ selected_c2w
    extrinsics_vggt, scale = normalize_cameras_to_first_frame(
        points_aligned, c2w_aligned)

    depths_metric = np.asarray(depths_metric, dtype=np.float32)
    valid_depth = (
        np.isfinite(depths_metric)
        & (depths_metric > 0)
        & (depths_metric < max_depth))
    return {
        'gt_depth_valid_masks': valid_depth,
        'gt_extrinsics_vggt': extrinsics_vggt,
        'vggt_gt_scale': scale,
    }


@TRANSFORMS.register_module()
class BuildVGGTGroundTruth(BaseTransform):

    def __init__(self, points_root, num_point_features=6,
                 max_depth=30.0):
        if num_point_features < 3:
            raise ValueError('num_point_features must be at least 3')
        self.points_root = Path(points_root)
        self.num_point_features = int(num_point_features)
        self.max_depth = float(max_depth)

    def transform(self, results):
        scene_id = results.get('scene_id')
        if not scene_id:
            image_paths = results.get('img_path', [])
            if not image_paths:
                raise ValueError('Cannot determine scene id for VGGT GT')
            scene_id = Path(image_paths[0]).parent.name
        point_path = self.points_root / f'{scene_id}.bin'
        raw = np.fromfile(point_path, dtype=np.float32)
        if raw.size == 0 or raw.size % self.num_point_features:
            raise ValueError(f'Unexpected point cloud shape in {point_path}')
        raw_points = raw.reshape(-1, self.num_point_features)[:, :3]

        targets = build_vggt_ground_truth(
            raw_points=raw_points,
            axis_align_matrix=results['axis_align_matrix'],
            selected_c2w=results['gt_c2w_metric'],
            depths_metric=results['gt_depths_metric'],
            max_depth=self.max_depth)
        results.update(targets)
        results['scene_id'] = str(scene_id)
        return results
