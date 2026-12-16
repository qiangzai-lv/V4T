import json
import os
import zlib
from functools import partial
from pathlib import Path

import mmcv
import numpy as np
from mmcv.transforms import BaseTransform, Compose, LoadImageFromFile

from mmdet3d.registry import TRANSFORMS


class SceneTarReader:
    """Read selected RGB images from one mounted packed_v1 archive per sample."""

    def __init__(self, root, mode, image_root, cache_cfg=None):
        if mode not in ('full', 'pread'):
            raise ValueError(f'Unsupported TAR read mode: {mode}')
        self.cache = None
        if cache_cfg is not None:
            from .scene_tar_cache import SceneTarCache
            if mode != 'full':
                raise ValueError('Local TAR cache requires full mode')
            self.cache = SceneTarCache(**cache_cfg)
        self.root = Path(root)
        self.image_root = Path(image_root)
        self.mode = mode
        manifest = json.loads((self.root / 'manifest.json').read_bytes())
        if manifest['version'] != 1:
            raise ValueError(f'Unsupported TAR manifest in {root}')
        self.scenes = manifest['scenes']

    def read(self, scene, filenames):
        meta = self.scenes[scene]
        archive = Path(meta['tar'])
        if archive.is_absolute() or '..' in archive.parts or str(archive) != scene + '.tar':
            raise ValueError(f'Invalid archive path for {scene}: {archive}')
        source = self.root / archive
        extract = partial(self._extract, scene, filenames, meta, archive)
        if self.cache is not None:
            return self.cache.read(source, meta, extract)
        with source.open('rb', buffering=0) as stream:
            return extract(memoryview(stream.read()) if self.mode == 'full' else stream)

    def _extract(self, scene, filenames, meta, archive, stream):
        offset, size = meta['index_offset'], meta['index_size']
        if isinstance(stream, memoryview):
            length = len(stream)

            def read_at(start, count):
                return stream[start:start + count]
        else:
            fd = stream.fileno()
            length = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)

            def read_at(start, count):
                return os.pread(fd, count, start)

        if length != meta['bytes'] or not (0 < offset < offset + size <= length):
            raise ValueError(f'Invalid TAR or index size: {archive}')

        index = json.loads(bytes(read_at(offset, size)))
        if index['version'] != 1 or index['scene'] != scene:
            raise ValueError(f'Mismatched TAR index: {archive}')
        keys = [Path(name).relative_to(self.image_root).as_posix()
                for name in filenames]
        # Sort physical reads only. Keep random order and repeated views.
        images = [None] * len(keys)
        requests = [(index['images'][key], i) for i, key in enumerate(keys)]
        for (start, count, crc), i in sorted(requests):
            # Include the USTAR header in the same read. A swapped index
            # entry can have a valid CRC but belong to another camera.
            if not 512 <= start < start + count <= offset - 512:
                raise ValueError(f'Invalid TAR entry: {archive}: {keys[i]}')
            entry = memoryview(read_at(start - 512, count + 512))
            if bytes(entry[:100]).rstrip(b'\0') != keys[i].encode():
                raise ValueError(f'Mismatched TAR path: {archive}: {keys[i]}')
            jpeg = entry[512:]
            if len(jpeg) != count or zlib.crc32(jpeg) != crc:
                raise ValueError(f'Corrupt TAR entry: {archive}: {keys[i]}')
            images[i] = jpeg
        return images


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
                 allow_fewer_views: bool = False,
                 tar_cfg=None,
                 unpacked_sources=()):
        if n_images <= 0:
            raise ValueError('n_images must be positive')
        if loading not in ('random', 'uniform'):
            raise ValueError(
                f'Unsupported view loading strategy: {loading}')

        self.transforms = Compose(transforms)
        self.tar_reader = None
        if tar_cfg is not None:
            loader = self.transforms.transforms[0]
            if type(loader) is not LoadImageFromFile or loader.ignore_empty:
                raise ValueError('TAR mode requires LoadImageFromFile as the first transform')
            self.image_loader = self.transforms.transforms.pop(0)
            self.tar_reader = SceneTarReader(**tar_cfg)
            # Fall back only for a wholly absent, explicitly allowed source.
            # Partial manifests and corrupt entries must still fail loudly.
            packed = {key.partition('/')[0] for key in self.tar_reader.scenes}
            self.unpacked_sources = set(unpacked_sources) - packed
        self.n_images = n_images
        self.loading = loading
        self.load_cameras = load_cameras
        self.allow_fewer_views = allow_fewer_views

    def _select_view_indices(self, num_views: int, allow_fewer_views=False) -> np.ndarray:
        if num_views <= 0:
            raise ValueError('A scene must contain at least one image')

        count = self.n_images
        if self.allow_fewer_views or allow_fewer_views:
            count = min(num_views, count)
        if self.loading == 'random':
            return np.random.choice(
                num_views, count, replace=count > num_views)

        return np.rint(
            np.linspace(0, num_views - 1, count)).astype(np.int64)

    def transform(self, results: dict) -> dict:
        ids = self._select_view_indices(
            len(results['img_info']), results.get('allow_fewer_views', False))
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
        jpegs = None
        if (self.tar_reader is not None and
                results['scene_id'].partition('/')[0] not in self.unpacked_sources):
            jpegs = self.tar_reader.read(
                results['scene_id'], [results['img_info'][int(i)]['filename'] for i in ids])
        frame_metadata = {}
        for position, i in enumerate(ids):
            view_index = int(i)
            frame = results['img_info'][view_index]
            img_path = frame['filename']
            inputs = dict(img_path=img_path)
            if jpegs is not None:
                loader = self.image_loader
                img = mmcv.imfrombytes(jpegs[position], flag=loader.color_type,
                                       backend=loader.imdecode_backend)
                if img is None:
                    raise ValueError(f'Failed to decode TAR image: {img_path}')
                if loader.to_float32:
                    img = img.astype(np.float32)
                inputs.update(img=img, img_shape=img.shape[:2], ori_shape=img.shape[:2])
            elif self.tar_reader is not None:
                inputs = self.image_loader(inputs)
            frame_results = self.transforms(inputs)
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
