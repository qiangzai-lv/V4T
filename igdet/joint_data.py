"""Scene-wide RGB sampling and sparse RGB-D supervision for ScanNet."""

from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.structures import BaseDataElement
from mmdet3d.registry import TRANSFORMS

from data.augmentation import get_image_augmentation
from data.query_sampling import sample_queries
from data.track_util import build_tracks_by_depth
from .multiview_pipeline import MultiViewPipeline
from .formating import PackNeRFDetInputs


def sample_crop(probability, min_scale, max_offset):
    # Exact 4:3 integer crop on the registered ScanNet depth canvas.
    if np.random.random() >= probability:
        return 0, 0, 640, 480
    units = round(np.random.uniform(min_scale, 1.0) * 160)
    w, h = units * 4, units * 3

    def origin(full, size):
        margin = full - size
        return int(
            np.clip(round(margin / 2 + full * np.random.uniform(-max_offset, max_offset)), 0, margin)
        )

    return origin(640, w), origin(480, h), w, h


def crop_intrinsics(k, original_hw, crop, size):
    # Convert OpenCV integer centres to corner-origin coordinates once.
    # Both projection and query UV then use (x + .5) / width.
    x, y, w, h = crop
    out = k.copy()
    out[:2, 2] += 0.5
    out[:2] *= (np.array([640, 480]) / original_hw[::-1])[:, None]
    out[:2, 2] -= (x, y)
    out[:2] *= (np.array(size) / [w, h])[:, None]
    return out


def select_views(indices, poses, k, ref_points, num_global, num_overlap):
    """Indices into encoder order. Stratify by time, then rank by frustum overlap."""
    ordered = np.argsort(indices[1:]) + 1
    global_ids = [np.random.choice(group) for group in np.array_split(ordered, num_global)]
    selected = [0, *global_ids]
    remaining = np.setdiff1d(ordered, selected)
    relative = np.linalg.inv(poses[remaining]) @ poses[0]
    points = ref_points[::12, ::12].reshape(-1, 3)
    points = points[points[:, 2] > 0]
    projected = points @ relative[:, :3, :3].transpose(0, 2, 1) + relative[:, None, :3, 3]
    pixel = projected @ k[remaining].transpose(0, 2, 1)
    uv = pixel[..., :2] / pixel[..., 2:].clip(min=1e-5)
    score = ((pixel[..., 2] > 0) & (uv >= 0).all(-1) & (uv < ref_points.shape[1::-1]).all(-1)).sum(-1)
    baseline = np.linalg.norm(relative[:, :3, 3], axis=1)
    score = score * np.minimum(baseline / 0.1, 1.0)
    # Random tie breaking also provides fallback if the reference has no overlap.
    rank = np.argsort(-score - np.random.rand(len(score)) * 1e-4)
    return np.array(selected + remaining[rank[:num_overlap]].tolist(), dtype=np.int64)


def sparse_targets(results, crop, size, num_global, num_overlap, sampling):
    paths = [Path(p) for p in results['img_path']]
    folder = paths[0].parent / 'depth'
    shift = float((folder / 'depth_shift.txt').read_text())
    if not np.isfinite(shift) or shift <= 0:
        raise ValueError(f'Invalid depth scale in {folder}')
    x, y, w, h = crop

    def load(i):
        path = folder / (paths[i].stem + '.png')
        d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if d is None or d.shape != (480, 640):
            raise ValueError(f'Invalid depth image {path}')
        d[d == 65535] = 0
        return (
            cv2.resize(d[y : y + h, x : x + w], size, interpolation=cv2.INTER_NEAREST_EXACT).astype(
                np.float32
            )
            / shift
        )

    poses = results['view_cam2world'].astype(np.float32)
    k = results['view_intrinsics']
    u, v = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    pixels = np.stack([u + 0.5, v + 0.5, np.ones_like(v)], -1).astype(np.float32)

    def unproject(i, depth):
        return (pixels @ np.linalg.inv(k[i]).T) * depth[..., None]

    first = load(0)
    ids = select_views(results['view_indices'], poses, k, unproject(0, first), num_global, num_overlap)
    depths = np.stack([first] + [load(i) for i in ids[1:]])
    to_ref = np.linalg.inv(poses[0]) @ poses
    to_ref[0] = np.eye(4)
    points = np.stack(
        [unproject(i, d) @ to_ref[i, :3, :3].T + to_ref[i, :3, 3] for i, d in zip(ids, depths)]
    )
    mask = depths > 1e-3
    extrinsics = np.linalg.inv(to_ref)[:, :3].copy()
    tracks, visible = build_tracks_by_depth(
        *map(torch.from_numpy, (extrinsics[ids], k[ids], points, depths, mask))
    )
    # One first-camera scale for all cameras and all valid pixels, before sampling.
    scale = np.linalg.norm(points[mask], axis=-1).mean() if mask.any() else 0.0
    if not np.isfinite(scale) or scale <= 0 or mask.sum() <= 100:
        raise ValueError(f'Invalid reconstruction geometry in {folder}')
    extrinsics[:, :, 3] /= scale
    targets = sample_queries(
        dict(
            world_points=torch.from_numpy(points / scale),
            depths=torch.from_numpy(depths / scale),
            point_masks=torch.from_numpy(mask),
            tracks=tracks,
            track_vis_mask=visible,
        ),
        **sampling,
    )
    return BaseDataElement(
        **targets,
        ids=torch.from_numpy(ids),
        extrinsics=torch.from_numpy(extrinsics),
        scale=torch.tensor(scale),
    )


@TRANSFORMS.register_module()
class JointScanNetViews(MultiViewPipeline):
    def __init__(
        self,
        n_images,
        loading,
        size=(512, 384),
        crop=None,
        photo=None,
        shared_prob=0.95,
        reconstruction=None,
    ):
        super().__init__([dict(type='LoadImageFromFile')], n_images, loading, load_cameras=True)
        self.size, self.crop, self.reconstruction = tuple(size), crop, reconstruction
        self.photo = get_image_augmentation(**photo) if photo else None
        self.shared_prob = shared_prob
        if (
            reconstruction
            and n_images < 1 + reconstruction['num_global'] + reconstruction['num_overlap']
        ):
            raise ValueError('Insufficient encoder views')

    def transform(self, results):
        results = super().transform(results)
        crop = sample_crop(**self.crop) if self.crop else (0, 0, 640, 480)
        x, y, w, h = crop
        for i, image in enumerate(results['img']):
            results['view_intrinsics'][i] = crop_intrinsics(
                results['view_intrinsics'][i], image.shape[:2], crop, self.size
            )
            aligned = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
            results['img'][i] = cv2.resize(
                aligned[y : y + h, x : x + w], self.size, interpolation=cv2.INTER_AREA
            )
        results['lidar2img']['intrinsic'] = results['view_intrinsics'][0].copy()
        results['view_scale_factors'] = [
            (self.size[0] * 640 / (ow * w), self.size[1] * 480 / (oh * h))
            for oh, ow in results['view_ori_shapes']
        ]
        results['scale_factor'] = results['view_scale_factors'][0]
        results['crop_offset'] = (x * self.size[0] / w, y * self.size[1] / h)
        results['img_shape'] = self.size[::-1]
        results['view_img_shapes'] = [self.size[::-1]] * self.n_images
        if self.reconstruction:
            results['recon'] = sparse_targets(results, crop, self.size, **self.reconstruction)
        if self.photo:
            rgb = torch.from_numpy(np.stack(results['img'])).permute(0, 3, 1, 2).flip(1).float() / 255
            if np.random.rand() < self.shared_prob:
                rgb = self.photo(rgb)
            else:
                rgb = torch.stack([self.photo(frame) for frame in rgb])
            bgr = rgb.clamp(0, 1).mul_(255).round_().byte().flip(1)
            results['img'] = list(bgr.permute(0, 2, 3, 1).numpy())
        return results


@TRANSFORMS.register_module()
class PackJointInputs(PackNeRFDetInputs):
    def pack_single_results(self, results):
        packed = super().pack_single_results(results)
        if 'recon' in results:
            packed['data_samples'].recon = results['recon']
        return packed
