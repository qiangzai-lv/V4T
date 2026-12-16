import json
from pathlib import Path

import numpy as np
from mmengine.dataset import BaseDataset
from mmengine.fileio import load

from mmdet3d.registry import DATASETS
from mmdet3d.structures import DepthInstance3DBoxes, get_box_type

from .embodiedscan_classes import EMBODIEDSCAN_CLASSES
from .embodiedscan_geometry import SCALE_VERSION, camera_intrinsics, frame_signature


@DATASETS.register_module()
class MultiViewEmbodiedScanAABBDataset(BaseDataset):
    """Scene-wise EmbodiedScan detection with calibrated RGB and aligned AABBs."""

    METAINFO = dict(classes=EMBODIEDSCAN_CLASSES, box_type_3d='Depth')

    def __init__(self, *, data_root, ann_file, scale_file, load_eval_anns=True,
                 filter_empty_gt=True, **kwargs):
        self.scale_file = Path(data_root) / scale_file
        self.load_eval_anns = load_eval_anns
        self.filter_empty_gt = filter_empty_gt
        self.box_type_3d, self.box_mode_3d = get_box_type('Depth')
        super().__init__(data_root=data_root, ann_file=ann_file, **kwargs)

    def load_data_list(self):
        return self._load_calibrated(load(self.ann_file), self.scale_file,
                                     tuple(self._metainfo['classes']))

    def _load_calibrated(self, annotations, scale_file, classes):
        """Parse one source using its own calibration file and label prefix."""
        categories = annotations['metainfo']['categories']
        if len(set(classes)) != len(classes) or not set(classes).issubset(categories):
            raise ValueError('class names must be unique entries in EmbodiedScan categories')
        label_mapping = {int(categories[name]): i for i, name in enumerate(classes)}
        with scale_file.open(encoding='utf-8') as stream:
            scales = json.load(stream)
        if scales['version'] != SCALE_VERSION:
            raise ValueError(f'{scale_file}: unsupported EmbodiedScan scale format')

        data_list = []
        for raw in annotations['data_list']:
            scene_id = raw['sample_idx']
            try:
                entry = scales['scenes'][scene_id]
            except KeyError as error:
                raise ValueError(f'{scene_id}: missing scales in {scale_file}') from error
            info = self._parse_scene(raw, entry)
            if not self.test_mode or self.load_eval_anns:
                anno = self._parse_annotations(raw, label_mapping)
                info['ann_info'] = anno
                if self.test_mode:
                    info['eval_ann_info'] = anno
            data_list.append(info)
        return data_list

    def filter_data(self):
        if self.test_mode:
            return self.data_list
        if self.filter_empty_gt:
            self.data_list = [info for info in self.data_list
                              if len(info['ann_info']['gt_labels_3d'])]
        # BaseDataset applies indices after filtering. Count the same subset
        # before serialization, using the labels already mapped to model IDs.
        selected = self.data_list
        if self._indices is not None:
            selected = self._get_unserialized_subset(self._indices)
        if selected:
            labels = np.concatenate([info['ann_info']['gt_labels_3d'] for info in selected])
            counts = tuple(np.bincount(labels, minlength=len(self._metainfo['classes'])).tolist())
            for info in selected:
                info['train_class_counts'] = counts
        return self.data_list

    def _parse_scene(self, raw, entry):
        scene_id = raw['sample_idx']
        frames = raw['images']
        poses = np.asarray([frame['cam2global'] for frame in frames], dtype=np.float64)
        align = np.asarray(raw['axis_align_matrix'], dtype=np.float64)
        if (not frames or poses.shape != (len(frames), 4, 4)
                or not np.isfinite(poses).all()):
            raise ValueError(f'{scene_id}: invalid camera poses')
        if align.shape != (4, 4) or not np.isfinite(align).all():
            raise ValueError(f'{scene_id}: invalid axis_align_matrix')
        if entry['frame_signature'] != frame_signature(raw, poses):
            raise ValueError(
                f'{scene_id}: camera calibration or frame order changed; regenerate scales')
        scales = np.asarray(entry['scales'], dtype=np.float32)
        if scales.shape != (len(frames),) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(f'{scene_id}: expected one finite positive scale per frame')

        if 'cam2img' in raw and all('cam2img' not in frame for frame in frames):
            intrinsics = camera_intrinsics(raw, frames[0]).astype(np.float32)
        else:
            intrinsics = np.asarray([camera_intrinsics(raw, frame) for frame in frames],
                                    dtype=np.float32)
        images = [
            dict(filename=str(Path(self.data_root) / frame['img_path']),
                 cam2world=pose, vggt_gt_scale=scale)
            for frame, pose, scale in zip(frames, poses.astype(np.float32), scales)
        ]
        return dict(sample_idx=scene_id, scene_id=scene_id, img_info=images,
                    axis_align_matrix=align.astype(np.float32),
                    box_type_3d=self.box_type_3d, box_mode_3d=self.box_mode_3d,
                    lidar2img=dict(intrinsic=intrinsics,
                                   extrinsic=np.linalg.inv(align @ poses).astype(np.float32)))

    @staticmethod
    def _parse_annotations(raw, label_mapping):
        instances = raw.get('instances')
        if instances is None:
            raise ValueError(f'{raw["sample_idx"]}: no annotations; '
                             'set load_eval_anns=False for inference')
        boxes, labels = [], []
        for instance in instances:
            label = label_mapping.get(instance['bbox_label_3d'])
            if label is not None:
                boxes.append(instance['bbox_3d'])
                labels.append(label)
        boxes = (np.asarray(boxes, dtype=np.float32) if boxes
                 else np.empty((0, 6), dtype=np.float32))
        if (boxes.shape != (len(labels), 6) or not np.isfinite(boxes).all()
                or (boxes[:, 3:] <= 0).any()):
            raise ValueError(f'{raw["sample_idx"]}: expected finite 6D AABBs with positive sizes')
        bboxes = DepthInstance3DBoxes(boxes, box_dim=6, with_yaw=False, origin=(.5, .5, .5))
        return dict(gt_bboxes_3d=bboxes, gt_labels_3d=np.asarray(labels, dtype=np.int64))
