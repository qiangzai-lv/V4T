"""Multi-view ScanNet200 detection using aligned, scene-level boxes."""
import numpy as np

from mmdet3d.registry import DATASETS, METRICS

from .embodiedscan_aabb_metric import EmbodiedScanAABBMetric
from .scannet200_classes import CLASS_NAMES, DETECTION_CLASSES
from .scannet_multiview_dataset import MultiViewScanNetDataset


@DATASETS.register_module()
class MultiViewScanNet200Dataset(MultiViewScanNetDataset):
    METAINFO = dict(classes=CLASS_NAMES)

    def load_data_list(self):
        scenes = super().load_data_list()
        categories = {name: i for i, name in enumerate(CLASS_NAMES)}
        if self._metainfo.get('categories') != categories:
            raise ValueError(f'{self.ann_file}: unexpected ScanNet200 category IDs')
        return scenes


@METRICS.register_module()
class ScanNet200Metric(EmbodiedScanAABBMetric):
    """Report group AP over classes with GT after distributed collection."""

    default_prefix = 'scannet200'

    def compute_metrics(self, results):
        metrics = super().compute_metrics(results)
        for group in ('head', 'common', 'tail'):
            for iou in self.iou_thr:
                keys = [f'{name}_AP_{iou:.2f}' for _, name, freq in
                        DETECTION_CLASSES if freq == group]
                values = [metrics[key] for key in keys if key in metrics]
                if values:
                    metrics[f'{group}_mAP_{iou:.2f}'] = float(np.mean(values))
        return metrics
