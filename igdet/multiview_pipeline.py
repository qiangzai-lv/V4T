from pathlib import Path

import numpy as np
from mmcv.transforms import BaseTransform, Compose

from mmdet3d.registry import TRANSFORMS


def read_pose_matrix(file_path):

    try:
        with open(file_path, 'r') as file:
            lines = file.readlines()

        matrix = [list(map(float, line.strip().split())) for line in lines]

        pose_matrix = np.array(matrix)

        if pose_matrix.shape != (4, 4):
            raise ValueError("The input file does not contain a valid 4x4 pose matrix.")

        return pose_matrix

    except Exception as e:
        print(f"Error reading pose matrix: {e}")
        return None


@TRANSFORMS.register_module()
class LoadFirstFramePose(BaseTransform):
    def transform(self, results: dict) -> dict:
        first_img_path = results['img_path'][0]
        pose_matrix = read_pose_matrix(str(Path(first_img_path).with_suffix('.txt')))
        if pose_matrix is None:
            raise ValueError(f'Could not load first-frame pose for {first_img_path}')

        results['pose_matrix'] = pose_matrix.astype(np.float32)
        return results


@TRANSFORMS.register_module()
class MultiViewPipeline(BaseTransform):

    def __init__(self,
                 transforms: dict,
                 n_images: int,
                 loading: str = 'random',
                 load_cameras: bool = False,
                 allow_fewer_views: bool = False):
        if n_images <= 0:
            raise ValueError('n_images must be positive')
        if loading not in ('random', 'uniform'):
            raise ValueError(
                f'Unsupported view loading strategy: {loading}')

        self.transforms = Compose(transforms)
        self.n_images = n_images
        self.loading = loading
        self.load_cameras = load_cameras
        self.allow_fewer_views = allow_fewer_views

    def _select_view_indices(self, num_views: int) -> np.ndarray:
        if num_views <= 0:
            raise ValueError('A scene must contain at least one image')

        count = min(num_views, self.n_images) if self.allow_fewer_views else self.n_images
        if self.loading == 'random':
            return np.random.choice(
                num_views, count, replace=count > num_views)

        return np.rint(
            np.linspace(0, num_views - 1, count)).astype(np.int64)

    def transform(self, results: dict) -> dict:
        ids = self._select_view_indices(len(results['img_info']))
        imgs = []
        extrinsics = []
        src_img_paths = []
        view_ori_shapes = []
        view_img_shapes = []
        view_scale_factors = []
        if self.load_cameras:
            intrinsics = np.asarray(results['lidar2img']['intrinsic'],
                                    dtype=np.float32)
            shared = intrinsics.shape in ((3, 3), (4, 4))
            per_view = intrinsics.shape in ((len(results['img_info']), 3, 3),
                                           (len(results['img_info']), 4, 4))
            if not (shared or per_view):
                raise ValueError(
                    'Expected shared RGB intrinsics or one 3x3/4x4 matrix per image')
            view_cam2world = []
            view_intrinsics = []
        frame_metadata = {}
        for i in ids:
            view_index = int(i)
            frame = results['img_info'][view_index]
            img_path = frame['filename']
            frame_results = self.transforms(dict(img_path=img_path))
            if frame_results is None:
                raise RuntimeError(f'Failed to load image: {img_path}')

            imgs.append(frame_results['img'])
            src_img_paths.append(img_path)
            view_ori_shapes.append(tuple(frame_results['ori_shape'][:2]))
            view_img_shapes.append(tuple(frame_results['img_shape'][:2]))
            scale_factor = frame_results.get('scale_factor')
            if scale_factor is None:
                ori_height, ori_width = frame_results['ori_shape'][:2]
                new_height, new_width = frame_results['img_shape'][:2]
                scale_factor = (
                    new_width / ori_width, new_height / ori_height)
            view_scale_factors.append(tuple(scale_factor[:4]))
            if self.load_cameras:
                view_cam2world.append(frame['cam2world'])
                sx, sy = scale_factor[:2]
                resize = np.array([sx, sy, 1.], dtype=np.float32)
                intrinsic = intrinsics if shared else intrinsics[view_index]
                view_intrinsics.append(intrinsic[:3, :3] * resize[:, None])
            extrinsics.append(
                results['lidar2img']['extrinsic'][view_index])
            frame_metadata = {
                key: value for key, value in frame_results.items()
                if key not in ('img', 'img_info', 'img_path')
            }

        results.update(frame_metadata)
        results['img'] = imgs
        results['img_path'] = src_img_paths
        results['view_indices'] = np.asarray(ids, dtype=np.int64)
        results['view_ori_shapes'] = view_ori_shapes
        results['view_img_shapes'] = view_img_shapes
        results['view_scale_factors'] = view_scale_factors
        if self.load_cameras:
            results['view_cam2world'] = np.asarray(view_cam2world,
                                                   dtype=np.float32)
            results['view_intrinsics'] = np.stack(view_intrinsics)
            if per_view:
                results['lidar2img']['intrinsic'] = intrinsics[ids]
            first_frame = results['img_info'][int(ids[0])]
            if 'vggt_gt_scale' in first_frame:
                results['vggt_gt_scale'] = np.asarray(first_frame['vggt_gt_scale'],
                                                     dtype=np.float32)
        results['lidar2img']['extrinsic'] = extrinsics
        return results
