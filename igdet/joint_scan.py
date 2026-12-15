"""ScanNet200 + native 3RScan, with one fixed detector label space."""
import json
from pathlib import Path

import numpy as np
from mmengine.fileio import load

from mmdet3d.registry import DATASETS, METRICS

from .embodiedscan_geometry import SCALE_VERSION
from .embodiedscan_multiview_dataset import MultiViewEmbodiedScanAABBDataset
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

    def __init__(self, *, scan_ann_file, scan_scale_file, mapping_file, **kwargs):
        self.scan_ann_file = scan_ann_file
        self.scan_scale_file = scan_scale_file
        self.mapping_file = mapping_file
        super().__init__(**kwargs)

    def load_data_list(self):
        if tuple(self._metainfo['classes']) != JOINT_CLASSES:
            raise ValueError('Unexpected joint class order')
        root = Path(self.data_root)
        mapping = json.loads((root / self.mapping_file).read_text())
        targets = set(mapping.values()) - {None}
        # Training vocabulary only, never infer supervision from a scene's GT.
        native_ids = tuple(sorted(JOINT_CLASSES.index(name) for name in targets))
        native = super().load_data_list()
        self._set_source(native, '3rscan', native_ids)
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
        self._set_source(scan, 'scannet', tuple(labels))
        return scan + native

    @staticmethod
    def _set_source(infos, source, valid_ids):
        mask = tuple(i in valid_ids for i in range(len(JOINT_CLASSES)))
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
        for source in ('scannet', '3rscan'):
            subset = [(gt, pred) for gt, pred in results if gt['source'] == source]
            if subset:
                values = super().compute_metrics(subset)
                metrics.update({f'{source}/{k}': v for k, v in values.items()})
        for iou in self.iou_thr:
            key = f'mAP_{iou:.2f}'
            metrics[key] = float(np.mean([v for k, v in metrics.items()
                                         if k.endswith('/' + key)]))
        return metrics
