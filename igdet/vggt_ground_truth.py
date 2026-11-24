import numpy as np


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
