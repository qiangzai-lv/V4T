"""ScanNet200 + native 3RScan with optional tabletop detection sources."""
import json
from pathlib import Path

import numpy as np
from mmengine.fileio import load

from mmdet3d.registry import DATASETS, METRICS

from .embodiedscan_geometry import SCALE_VERSION
from .embodiedscan_multiview_dataset import MultiViewEmbodiedScanAABBDataset
from .graspclutter6d_classes import GRASP_LABELS, GRASP_MODELS, JOINT243_CLASSES
from .housecat6d_classes import HOUSE_LABELS, HOUSE_SCENES, JOINT246_CLASSES, house_label
from .scannet200 import ScanNet200Metric
from .scannet200_classes import CLASS_NAMES, JOINT_CLASSES


def scan_scene(raw):
    """Normalize MVOD metadata without changing frame order or native C2W."""
    paths, poses = raw['img_paths'], raw['lidar2cam']
    if not paths or len(paths) != len(poses):
        raise ValueError('ScanNet RGB and camera counts differ')
    name = Path(paths[0]).parent.name
    images = [dict(img_path='scannet/' + path, cam2global=pose)
              for path, pose in zip(paths, poses)]
    return dict(sample_idx='scannet/' + name, images=images,
                axis_align_matrix=raw['axis_align_matrix'], cam2img=raw['cam2img'],
                instances=raw['instances'])


@DATASETS.register_module()
class JointScanDataset(MultiViewEmbodiedScanAABBDataset):
    """Share the calibrated multi-view parser and compute counts after the union."""

    METAINFO = dict(classes=JOINT_CLASSES, box_type_3d='Depth')

    def __init__(self, *, scan_ann_file, scan_scale_file, mapping_file,
                 grasp_split=None, grasp_only=False, house_split=None,
                 house_repeat=1, **kwargs):
        if grasp_split not in (None, 'train', 'val', 'test'):
            raise ValueError(f'Invalid GraspClutter6D split: {grasp_split}')
        if grasp_only and grasp_split is None:
            raise ValueError('grasp_only requires grasp_split')
        if house_split is not None and (house_split != grasp_split or grasp_only):
            raise ValueError('Joint246 requires matching HouseCat6D and GraspClutter6D splits')
        if type(house_repeat) is not int or house_repeat < 1:
            raise ValueError('house_repeat must be a positive integer')
        if house_repeat != 1 and (house_split != 'train' or kwargs.get('test_mode')):
            raise ValueError('HouseCat6D repetition is training-only')
        self.house_split = house_split
        self.house_repeat = house_repeat
        self.grasp_split = grasp_split
        self.grasp_only = grasp_only
        self.scan_ann_file = scan_ann_file
        self.scan_scale_file = scan_scale_file
        self.mapping_file = mapping_file
        super().__init__(**kwargs)

    def load_data_list(self):
        classes = JOINT243_CLASSES if self.grasp_split else JOINT_CLASSES
        if self.house_split:
            classes = JOINT246_CLASSES
        if tuple(self._metainfo['classes']) != classes:
            raise ValueError('Unexpected joint class order')
        root = Path(self.data_root)
        grasp, house = [], []
        if self.grasp_split:
            if not self.test_mode and self.grasp_split != 'train':
                raise ValueError('Held-out GraspClutter6D scenes cannot be used for training')
            grasp = self._load_grasp(root / 'joint243', len(classes))
            if self.grasp_only:
                return grasp
            if self.house_split:
                house = self._load_house(root / 'joint246')
                if self.house_split == 'test':
                    return grasp + house
        mapping = json.loads((root / self.mapping_file).read_text())
        targets = set(mapping.values()) - {None}
        # Training vocabulary only, never infer supervision from a scene's GT.
        native_ids = tuple(sorted(JOINT_CLASSES.index(name) for name in targets))
        # Native annotations have the original 200-class prefix.
        native = self._load_calibrated(load(self.ann_file), self.scale_file, JOINT_CLASSES)
        self._set_source(native, '3rscan', native_ids, len(classes))
        raw = load(root / self.scan_ann_file)
        categories = {name: i for i, name in enumerate(CLASS_NAMES)}
        if raw['metainfo']['categories'] != categories:
            raise ValueError('Unexpected ScanNet200 categories')
        scales = json.loads((root / self.scan_scale_file).read_text())
        if scales['version'] != SCALE_VERSION:
            raise ValueError('Unexpected ScanNet200 scale version')
        scan = []
        labels = {i: i for i in range(len(CLASS_NAMES))}
        for item in raw['data_list']:
            scene = scan_scene(item)
            if any(obj['bbox_label_3d'] not in labels for obj in scene['instances']):
                raise ValueError(f"{scene['sample_idx']}: unknown ScanNet200 label")
            info = self._parse_scene(scene, scales['scenes'][scene['sample_idx']])
            if not self.test_mode or self.load_eval_anns:
                info['ann_info'] = self._parse_annotations(scene, labels)
                if self.test_mode:
                    info['eval_ann_info'] = info['ann_info']
            scan.append(info)
        self._set_source(scan, 'scannet', tuple(labels), len(classes))
        # Repeat before BaseDataset serialization. Each fetch runs fresh view
        # sampling, and train_class_counts reflects the effective mixture.
        return scan + native + grasp + house * self.house_repeat

    def _load_house(self, folder):
        raw = load(folder / f'house_infos_{self.house_split}.pkl')
        classes = JOINT246_CLASSES
        if raw['metainfo']['categories'] != {k: i for i, k in enumerate(classes)}:
            raise ValueError('Unexpected HouseCat6D category IDs')
        expected = [f'housecat6d/{name}' for name in HOUSE_SCENES[self.house_split]]
        if [row['sample_idx'] for row in raw['data_list']] != expected:
            raise ValueError('Unexpected HouseCat6D split or scene order')
        for scene in raw['data_list']:
            for obj in scene['instances']:
                if obj['bbox_label_3d'] != house_label(obj['category_id'], obj['model_id']):
                    raise ValueError(f"{scene['sample_idx']}: incorrect model-to-class mapping")
        scales = folder / f'house_scales_{self.house_split}.json'
        infos = self._load_calibrated(raw, scales, classes)
        self._set_source(infos, 'housecat6d', HOUSE_LABELS, len(classes))
        return infos

    def _load_grasp(self, folder, num_classes):
        raw = load(folder / f'grasp_infos_{self.grasp_split}.pkl')
        classes = JOINT243_CLASSES
        if raw['metainfo']['categories'] != {k: i for i, k in enumerate(classes)}:
            raise ValueError('Unexpected GraspClutter6D category IDs')
        for scene in raw['data_list']:
            for obj in scene['instances']:
                if obj['bbox_label_3d'] != GRASP_LABELS[obj['model_id']]:
                    raise ValueError(f"{scene['sample_idx']}: incorrect model-to-class mapping")
        scales = folder / f'grasp_scales_{self.grasp_split}.json'
        infos = self._load_calibrated(raw, scales, classes)
        self._set_source(infos, 'graspclutter6d', set(GRASP_LABELS.values()), num_classes)
        # Only these scenes cap uniform evaluation at the available RGB views.
        for info in infos:
            info['allow_fewer_views'] = True
        return infos

    @staticmethod
    def _set_source(infos, source, valid_ids, num_classes=len(JOINT_CLASSES)):
        mask = tuple(i in valid_ids for i in range(num_classes))
        for info in infos:
            if not info['scene_id'].startswith(source + '/'):
                raise ValueError(f'Expected {source} scene')
            if 'ann_info' in info and not set(info['ann_info']['gt_labels_3d']) <= set(valid_ids):
                raise ValueError('GT outside the source vocabulary')
            info['valid_class_mask'] = mask
            if 'eval_ann_info' in info:
                info['eval_ann_info']['source'] = source


@METRICS.register_module()
class JointScanMetric(ScanNet200Metric):
    """Split after distributed collection so sampler padding is removed first."""

    default_prefix = 'joint_scan'

    def compute_metrics(self, results):
        metrics = {}
        sources = ('scannet', '3rscan', 'graspclutter6d')
        for source in (*sources, 'housecat6d'):
            subset = [(gt, pred) for gt, pred in results if gt['source'] == source]
            if subset:
                values = super().compute_metrics(subset)
                if source == 'graspclutter6d':
                    self._add_grasp_groups(values)
                metrics.update({f'{source}/{k}': v for k, v in values.items()})
        for iou in self.iou_thr:
            key = f'mAP_{iou:.2f}'
            values = [metrics[f'{src}/{key}'] for src in sources
                      if f'{src}/{key}' in metrics]
            if len(values) == 3:
                metrics[f'indoor/{key}'] = float(np.mean(values[:2]))
            # Keep Joint243 checkpoint selection comparable. Only two
            # HouseCat6D validation scenes are available.
            if f'housecat6d/{key}' in metrics:
                combined = values + [metrics[f'housecat6d/{key}']]
                metrics[f'all_sources/{key}'] = float(np.mean(combined))
                if len(values) != 3:
                    values = combined
            metrics[key] = float(np.mean(values))
        return metrics

    def _add_grasp_groups(self, values):
        groups = {
            'shared': [c for c in GRASP_MODELS if c in JOINT_CLASSES],
            'added': [c for c in GRASP_MODELS if c not in JOINT_CLASSES],
            'single_model': [c for c, ids in GRASP_MODELS.items() if len(ids) == 1],
        }
        for group, names in groups.items():
            for iou in self.iou_thr:
                keys = [f'{name}_AP_{iou:.2f}' for name in names]
                scores = [values[key] for key in keys if key in values]
                if scores:
                    values[f'{group}_mAP_{iou:.2f}'] = float(np.mean(scores))
