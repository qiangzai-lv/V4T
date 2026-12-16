"""Calibration and scene scale helpers shared by preparation and the dataset."""

import hashlib

import numpy as np


DEPTH_DIVISORS = {'scannet': 1000., '3rscan': 1000., 'matterport3d': 4000.,
                  'housecat6d': 1000.}
SCALE_VERSION = 1


def camera_intrinsics(scene, frame, *, depth=False):
    keys = ('depth_cam2img', 'cam2img') if depth else ('cam2img',)
    for key in keys:
        value = frame.get(key, scene.get(key))
        if value is not None:
            matrix = np.asarray(value, dtype=np.float64)
            if matrix.shape in ((3, 3), (4, 4)):
                matrix = matrix[:3, :3]
                if (np.isfinite(matrix).all()
                        and (matrix.diagonal()[:2] > 0).all()
                        and np.allclose(matrix[2], [0, 0, 1], atol=1e-5, rtol=0)):
                    return matrix
            raise ValueError(f'{scene["sample_idx"]}: invalid {key} for {frame["img_path"]}')
    raise ValueError(f'{scene["sample_idx"]}: missing intrinsics for {frame["img_path"]}')


def frame_signature(scene, poses):
    """Identify the view order and RGB-D calibration used to prepare scales."""
    digest = hashlib.sha256(np.asarray(poses, dtype='<f8').tobytes())
    for item in (scene, *scene['images']):
        for key in ('img_path', 'depth_path', 'depth_cam2img', 'cam2img'):
            value = item.get(key)
            if isinstance(value, str):
                digest.update(value.encode('utf-8'))
            elif value is not None:
                digest.update(np.asarray(value, dtype='<f8').tobytes())
            digest.update(b'\0')
        # Older datasets use a constant unit per source. Preserve their hashes.
        if 'depth_scale' in item:
            digest.update(b'depth_scale=')
            digest.update(np.asarray(item['depth_scale'], dtype='<f8').tobytes())
    return digest.hexdigest()


def unproject_depth(depth, intrinsic, c2w, divisor, stride=12):
    """Sample metric depth points in the original scene world frame."""
    depth_m = np.asarray(depth)[::stride, ::stride].astype(np.float64) / divisor
    v, u = np.nonzero(np.isfinite(depth_m) & (depth_m >= 0.05) & (depth_m <= 20.))
    pixels = np.column_stack((u * stride, v * stride, np.ones(len(u))))
    camera = (pixels @ np.linalg.inv(intrinsic).T) * depth_m[v, u, None]
    return camera @ c2w[:3, :3].T + c2w[:3, 3]


def camera_scales(points, centers):
    """Mean distance from a scene point set to each potential reference camera."""
    points = np.asarray(points, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    # Bound CPU memory for scenes with a long camera sequence.
    scales = []
    for start in range(0, len(centers), 32):
        offsets = points[None] - centers[start:start + 32, None]
        sq_distances = np.einsum('ijk,ijk->ij', offsets, offsets)
        scales.extend(np.sqrt(sq_distances).mean(axis=1))
    scales = np.asarray(scales, dtype=np.float32)
    if not np.isfinite(scales).all() or (scales <= 1e-8).any():
        raise ValueError('scene scales must be finite and positive')
    return scales
