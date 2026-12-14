import numpy as np
import torch
from torch.nn import functional as F

from .camera_alignment import unproject_sampled_depth_map
from .vggt_ground_truth import mean_point_distance, sample_farthest_points


def estimate_trajectory_scale(predicted_centers, calibrated_centers):
    """Estimate meters per predicted unit when usable camera baselines exist."""
    pairs = np.triu_indices(len(predicted_centers), k=1)
    predicted = np.linalg.norm(
        predicted_centers[pairs[0]] - predicted_centers[pairs[1]], axis=-1)
    calibrated = np.linalg.norm(
        calibrated_centers[pairs[0]] - calibrated_centers[pairs[1]], axis=-1)
    valid = (calibrated >= 0.05) & (predicted >= 1e-6)
    if not valid.any():
        return None
    scale = np.exp(np.median(np.log(calibrated[valid]) - np.log(predicted[valid])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid metric reconstruction scale')
    return float(scale)


def metric_reconstruction_cameras(predicted_w2c, calibrated_cam2world, *,
                                  allow_unscaled=False):
    """Express predicted cameras in the first view, using meters when possible."""
    predicted = predicted_w2c.detach().cpu().numpy().astype(np.float64)
    calibrated = calibrated_cam2world.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(predicted).all() or not np.isfinite(calibrated).all():
        raise ValueError('camera trajectories must be finite')
    rotation, translation = predicted[..., :3], predicted[..., 3:]
    predicted_centers = (-rotation.swapaxes(-1, -2) @ translation).squeeze(-1)
    scale = estimate_trajectory_scale(predicted_centers, calibrated[:, :3, 3])
    if scale is None and not allow_unscaled:
        raise ValueError('predicted and calibrated trajectories have no usable baselines')
    relative_rotation = rotation @ rotation[0].T
    relative_translation = translation - relative_rotation @ translation[0]
    if scale is not None:
        relative_translation *= scale
    relative_w2c = np.concatenate((relative_rotation, relative_translation), axis=-1)
    return predicted_w2c.new_tensor(relative_w2c, dtype=torch.float32), scale


def _valid_depth_samples(samples):
    return (np.isfinite(samples[..., :5]).all(axis=-1) &
            (samples[..., 3] > 0) & (samples[..., 4] > 0))


def fuse_reconstruction_candidates(sampled, confidence_quantile=0.2,
                                   voxel_size=0.05, max_candidates=32768,
                                   *, fast_sampling=False):
    """Filter and voxelize XYZ, metric depth, confidence and optional attention."""
    by_view = []
    for view in sampled:
        view = view.reshape(-1, view.shape[-1])
        view = view[_valid_depth_samples(view)]
        if len(view):
            cutoff = np.quantile(view[:, 4], confidence_quantile)
            by_view.append(view[view[:, 4] >= cutoff])
    if not by_view:
        raise ValueError('reconstruction has no finite positive-depth candidates')
    candidates = np.concatenate(by_view)
    points = candidates[:, :3]
    voxels = np.floor(points.astype(np.float64) / voxel_size)
    # Pack three signed 21-bit coordinates in lexicographic order. Fall back
    # before casting if any coordinate would overflow its field.
    if fast_sampling and voxels.min() >= -(1 << 20) and voxels.max() < (1 << 20):
        x, y, z = (voxels.astype(np.int64) + (1 << 20)).T
        keys = (x << 42) | (y << 21) | z
        _, voxel_ids = np.unique(keys, return_inverse=True)
    else:
        _, voxel_ids = np.unique(voxels, axis=0, return_inverse=True)
    voxel_ids = voxel_ids.reshape(-1)
    if fast_sampling:
        # Confidence is positive. Break ties by the first input index, just
        # like the stable sort, without sorting all candidates a second time.
        confidence = candidates[:, 4]
        best = np.zeros(voxel_ids.max() + 1, dtype=confidence.dtype)
        np.maximum.at(best, voxel_ids, confidence)
        winners = np.flatnonzero(confidence == best[voxel_ids])
        representatives = np.full(len(best), len(candidates), dtype=np.intp)
        np.minimum.at(representatives, voxel_ids[winners], winners)
    else:
        by_confidence = np.argsort(-candidates[:, 4], kind='stable')
        _, first = np.unique(voxel_ids[by_confidence], return_index=True)
        representatives = by_confidence[first]
    # Raster order distributes the budget over the ordered source views.
    keep = np.argsort(representatives)
    if len(keep) > max_candidates:
        keep = keep[np.linspace(0, len(keep) - 1, max_candidates, dtype=np.intp)]

    attention = None
    if candidates.shape[1] == 6:
        scores = candidates[:, 5]
        if not np.isfinite(scores).all():
            raise ValueError('reconstruction attention contains non-finite values')
        attention = (np.bincount(voxel_ids, weights=scores) /
                     np.bincount(voxel_ids))[keep].astype(np.float32)
    return points[representatives[keep]], attention


@torch.no_grad()
def sample_reconstruction_centers(depth, confidence, predicted_w2c,
                                  predicted_intrinsics, calibrated_cam2world,
                                  view_shapes, num_queries, patch_attention=None,
                                  *, scene_scale=None, fast_sampling=False):
    """Return metric anchors in the first-camera coordinate convention."""
    if not torch.isfinite(predicted_intrinsics).all() or (
            predicted_intrinsics[..., (0, 1), (0, 1)] <= 0).any():
        raise ValueError('invalid predicted camera intrinsics')
    relative_w2c, scale = metric_reconstruction_cameras(
        predicted_w2c, calibrated_cam2world, allow_unscaled=scene_scale is not None)
    stride = 4
    height, width = depth.shape[-2:]
    view_shapes = view_shapes.to(device=depth.device)
    ys = torch.arange(0, height, stride, device=depth.device)
    xs = torch.arange(0, width, stride, device=depth.device)
    valid = (ys[None, :, None] < view_shapes[:, 0, None, None]) & (
        xs[None, None, :] < view_shapes[:, 1, None, None])
    reconstruction_depth = depth if scale is None else depth * scale
    points, sampled_depth = unproject_sampled_depth_map(
        reconstruction_depth[None], relative_w2c[None], predicted_intrinsics[None], stride)
    confidence = confidence[:, ::stride, ::stride].masked_fill(~valid, 0.)
    fields = [points[0], sampled_depth[0, ..., None], confidence[..., None]]
    if patch_attention is not None:
        weights = F.interpolate(patch_attention[:, None].float(), (height, width),
                                mode='bilinear', align_corners=False)
        fields.append(weights[:, 0, ::stride, ::stride, None])
    sampled = torch.cat(fields, dim=-1).cpu().numpy()
    if scale is None:
        # Match the calibrated RGB-D mean radius before metric voxelization.
        valid_points = sampled[_valid_depth_samples(sampled), :3]
        if not len(valid_points):
            raise ValueError('reconstruction has no finite positive-depth candidates')
        scene_scale = float(scene_scale)
        if not np.isfinite(scene_scale) or scene_scale <= 0:
            raise ValueError('invalid metric scene scale for reconstruction without baselines')
        sampled[..., :4] *= scene_scale / mean_point_distance(valid_points)
    candidates, attention = fuse_reconstruction_candidates(
        sampled, fast_sampling=fast_sampling)
    return sample_farthest_points(candidates, num_queries, attention=attention,
                                  fast_sampling=fast_sampling)
