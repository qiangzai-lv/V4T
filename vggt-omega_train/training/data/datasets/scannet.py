"""Read the V4T ScanNet training split without converting RGB-D to EXR."""
import pickle
import random
from pathlib import Path

import cv2
import numpy as np

from data.base_dataset import BaseDataset


def sample_indices(count, num_views):
    window = min(count, random.choices([60, 200, count], weights=[4, 4, 2])[0])
    start = random.randrange(count - window + 1)
    return sorted(random.sample(range(start, start + window), num_views))


def resize_rgb(image, intrinsic, shape):
    h, w = shape
    sy, sx = h / image.shape[0], w / image.shape[1]
    k = intrinsic.copy()
    k[:2] *= np.array([[sx], [sy]], dtype=k.dtype)
    k[:2, 2] += (np.array([sx, sy]) - 1) / 2
    if image.shape[:2] != shape:
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    return image, k


class ScanNetDataset(BaseDataset):
    def __init__(self, common_conf, data_root):
        super().__init__(common_conf)
        self.root = Path(data_root)
        self.training = common_conf.training
        self.edge_rtol_thres = 0
        with (self.root / 'scannet_infos_train_mvod.pkl').open('rb') as f:
            scans = pickle.load(f)['data_list']
        self.scans = []
        for scan in scans:
            paths = scan['img_paths']
            # Despite the PKL key, the stored matrices are camera-to-world.
            poses = np.asarray(scan['lidar2cam'])
            if len(paths) != len(poses) or not np.isfinite(poses).all():
                raise ValueError(paths[0])
            self.scans.append((paths, np.asarray(scan['cam2img'], np.float32)[:3, :3],
                               np.linalg.inv(poses)[:, :3].astype(np.float32)))
        self.sequence_list_len = len(self.scans)
        self.shifts = {}

    def __len__(self):
        # An integer number of repeats for uniform scene probabilities.
        return self.sequence_list_len * 6

    def get_data(self, seq_index, img_per_seq, aspect_ratio):
        cv2.setNumThreads(1)
        paths, k, poses = self.scans[seq_index % self.sequence_list_len]
        folder = (self.root / paths[0]).parent
        if folder not in self.shifts:
            self.shifts[folder] = float((folder / 'depth/depth_shift.txt').read_text())
        shift = self.shifts[folder]
        if not np.isfinite(shift) or shift <= 0:
            raise ValueError(folder)
        shape = self.get_target_shape(aspect_ratio)
        shared = (self.sample_preprocess_params()
                  if random.random() < self.same_preprocess_ratio else None)
        keys = ('images', 'depths', 'extrinsics', 'intrinsics', 'world_points')
        batch = {key: [] for key in keys}
        for i in sample_indices(len(paths), img_per_seq):
            path = self.root / paths[i]
            image = cv2.imread(str(path))
            depth = cv2.imread(str(folder / 'depth' / (path.stem + '.png')), -1)
            if image is None or depth is None or depth.ndim != 2:
                raise ValueError(path)
            depth = depth.astype(np.float32)
            depth[depth == 65535] = 0
            depth /= shift
            image, intr = resize_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), k, depth.shape)
            sample = self.process_one_image(
                image, depth, poses[i].copy(), intr, shape, filepath=str(path),
                preprocess_params=shared or self.sample_preprocess_params(),
                seq_name=folder.name, frame_idx=i)
            if tuple(sample[0].shape[:2]) != tuple(shape) or (sample[1] > 0).sum() < 100:
                raise ValueError(f'Invalid processed frame {path}')
            for key, value in zip(keys, sample, strict=True):
                batch[key].append(value)
        return dict(batch, dataset='scannet', seq_name=folder.name, is_synthetic=False)
