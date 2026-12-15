"""Sample first-camera-frame XYZ targets from an already normalized ScanNet clip."""
import numpy as np
import torch

from .composed_dataset import ComposedDataset


def boundary_pairs(depth, valid, threshold, count):
    """Sample disjoint valid horizontal/vertical depth jumps, covering coarse cells."""
    h, w = depth.shape
    ids = np.arange(h * w).reshape(h, w)
    edges = []
    for a, b in [(ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])]:
        d0, d1 = depth.flat[a], depth.flat[b]
        jump = abs(d0 - d1) > threshold * np.minimum(d0, d1)
        keep = valid.flat[a] & valid.flat[b] & jump
        edges.append(np.stack([a[keep], b[keep]], axis=1))
    edges = np.concatenate(edges)
    np.random.shuffle(edges)
    y, x = divmod(edges[:, 0], w)
    cells = (y * 6 // h) * 8 + x * 8 // w
    first = np.unique(cells, return_index=True)[1]
    rest = np.ones(len(edges), bool)
    rest[first] = False
    np.random.shuffle(first)
    chosen = []
    used = set()
    for i in np.r_[first, np.flatnonzero(rest)]:
        if len(chosen) >= count:
            break
        a, b = edges[i]
        if a not in used and b not in used:
            chosen.extend((a, b))
            used.update((a, b))
    return chosen


def sample_queries(sample, grid=(16, 22), boundary=96, tracks=64, threshold=0.05):
    """Fixed slots per view. Only slots with a visible track in both views form positive pairs."""
    depths = sample['depths'].numpy()
    masks = sample['point_masks'].numpy()
    t, h, w = depths.shape
    rows, cols = grid
    uniform = rows * cols
    n = uniform + boundary + tracks
    if min(rows, cols, tracks) < 1 or boundary < 0 or boundary % 2 or threshold <= 0:
        raise ValueError('Expected positive grid/tracks/threshold and an even boundary budget')
    ids = np.full((t, n), -1, dtype=np.int64)
    kind = np.zeros_like(ids)
    # The baseline floors tracks at loss time. Check the resulting pixel itself too.
    positions = sample['tracks'].numpy()
    visible = sample['track_vis_mask'].numpy().copy()
    visible &= np.isfinite(positions).all(-1)
    x, y = np.floor(np.where(visible[..., None], positions, 0)).astype(np.int64).transpose(2, 0, 1)
    visible &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    flat = np.where(visible, y * w + x, 0)
    visible &= np.take_along_axis(masks.reshape(t, -1), flat, axis=1)
    candidates = np.flatnonzero(visible[0] & (visible.sum(0) >= 2))
    used = np.zeros((t, h * w), dtype=bool)
    slot = 0
    for k in np.random.permutation(candidates):
        views = visible[:, k] & ~used[np.arange(t), flat[:, k]]
        if not views[0] or views.sum() < 2:
            continue
        ids[views, n - tracks + slot] = flat[views, k]
        used[views, flat[views, k]] = True
        slot += 1
        if slot == tracks:
            break
    track_mask = ids[:, -tracks:] >= 0
    kind[:, -tracks:] = 2 * track_mask
    valid = np.zeros_like(ids, dtype=bool)
    for i in range(t):
        available = masks[i].reshape(-1) & ~used[i]
        if boundary:
            pairs = boundary_pairs(depths[i], available.reshape(h, w), threshold, boundary)
            ids[i, uniform:uniform + len(pairs)] = pairs
            kind[i, uniform:uniform + len(pairs)] = 1
            available[pairs] = False
        # Random minimum per cell gives each remaining valid pixel equal chance in its cell.
        pixels = np.flatnonzero(available)
        yy, xx = divmod(pixels, w)
        cell = (yy * rows // h) * cols + xx * cols // w
        scores = np.random.random(len(pixels))
        minima = np.full(uniform, np.inf)
        np.minimum.at(minima, cell, scores)
        picked = scores == minima[cell]
        ids[i, cell[picked]] = pixels[picked]
        missing = np.flatnonzero(ids[i] < 0)
        remaining = pixels[~picked]
        if len(missing):
            extra = np.random.choice(remaining, min(len(remaining), len(missing)), replace=False)
            ids[i, missing[:len(extra)]] = extra
        valid[i] = ids[i] >= 0
    # If a view has fewer than n valid pixels, keep padding masked out of all losses.
    safe = torch.from_numpy(ids.clip(min=0))
    xy = torch.stack((safe % w, safe // w), dim=-1)
    uv = (xy.float() + 0.5) / torch.tensor([w, h])
    index = (torch.arange(t)[:, None], xy[..., 1], xy[..., 0])
    depth = sample['depths']
    mask = sample['point_masks']
    depth_mean = (depth * mask).sum((-1, -2)) / mask.sum((-1, -2)).clamp_min(1)
    return dict(query_uv=uv, query_xyz=sample['world_points'][index], query_depth=depth[index],
                query_valid=torch.from_numpy(valid), query_type=torch.from_numpy(kind),
                query_tracks=torch.from_numpy(track_mask), depth_mean=depth_mean)


class QueryDataset(ComposedDataset):
    def __init__(self, dataset_configs, common_config, sampling):
        super().__init__(dataset_configs, common_config)
        self.sampling = dict(sampling)

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        sample.update(sample_queries(sample, **self.sampling))
        # GT has already been normalized over all valid pixels by ComposedDataset.
        for key in ('tracks', 'track_vis_mask', 'world_points', 'point_masks', 'depths'):
            del sample[key]
        return sample
