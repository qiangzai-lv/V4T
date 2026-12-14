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


def sample_farthest_points(points, num_samples, attention=None,
                           distance_weight=0.8, *, fast_sampling=False):
    """Sample XYZ deterministically, optionally favoring salient points."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('FPS points must have shape [N, 3]')
    if num_samples <= 0:
        raise ValueError('FPS sample count must be positive')
    finite = np.isfinite(points).all(axis=1)
    if attention is not None:
        attention = np.asarray(attention, dtype=np.float32)
        if attention.shape != finite.shape or not np.isfinite(attention[finite]).all():
            raise ValueError('FPS attention must supply a finite score for each point')
        if not np.isfinite(distance_weight) or distance_weight < 0:
            raise ValueError('FPS distance weight must be finite and non-negative')
        attention = attention[finite]
    points = points[finite]
    if len(points) == 0:
        raise ValueError('FPS point cloud has no finite points')

    centroid = points.mean(axis=0)
    _, first_indices = np.unique(points, axis=0, return_index=True)
    first_indices.sort()
    points = points[first_indices]
    if attention is not None:
        attention = attention[first_indices]
        span = np.ptp(attention)
        attention = (attention - attention.min()) / span if span > 0 else None
    if attention is None:
        delta = points - centroid
        current = np.einsum('ij,ij->i', delta, delta).argmin()
    else:
        current = attention.argmax()
    distances = np.full(len(points), np.inf, dtype=np.float32)
    indices = np.empty(min(num_samples, len(points)), dtype=np.intp)
    if fast_sampling:
        # Contiguous coordinate arrays let NumPy vectorize across candidates.
        xyz = np.ascontiguousarray(points.T)
        delta = np.empty_like(xyz)
    for i in range(len(indices)):
        indices[i] = current
        if fast_sampling:
            np.subtract(xyz, xyz[:, current:current + 1], out=delta)
            np.square(delta, out=delta)
            # Keep the original float32 x, y, z accumulation order.
            squared = delta[0] + delta[1] + delta[2]
        else:
            delta = points - points[current]
            squared = np.einsum('ij,ij->i', delta, delta)
        np.minimum(distances, squared, out=distances)
        distances[current] = -1.
        if attention is None:
            current = distances.argmax()
        else:
            distance = np.sqrt(np.maximum(distances, 0.))
            priority = attention + distance_weight * distance / max(distance.max(), 1e-8)
            priority[distances < 0] = -np.inf
            current = priority.argmax()

    # Sparse clouds cycle through the selected points to keep Q slots.
    return points[np.resize(indices, num_samples)]
