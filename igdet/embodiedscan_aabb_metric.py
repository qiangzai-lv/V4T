import numpy as np
import torch

from mmdet3d.evaluation.metrics import IndoorMetric
from mmdet3d.registry import METRICS


@METRICS.register_module()
class EmbodiedScanAABBMetric(IndoorMetric):
    """Indoor AABB metrics averaged over classes with GT in the evaluated set."""

    default_prefix = 'embodiedscan_aabb'

    def compute_metrics(self, results):
        supported = {int(label) for anno, _ in results for label in anno['gt_labels_3d']}
        if not supported:
            return {f'm{metric}_{iou:.2f}': 0.0 for metric in ('AP', 'AR')
                    for iou in self.iou_thr}

        # Compute the support after distributed collection. A prediction on an
        # empty scene still counts as an FP for a class present elsewhere.
        labels = np.array(sorted(supported))
        filtered = []
        for anno, pred in results:
            keep = torch.from_numpy(np.isin(pred['labels_3d'].cpu().numpy(), labels))
            filtered.append((anno, {key: pred[key][keep]
                                    for key in ('bboxes_3d', 'scores_3d', 'labels_3d')}))
        return super().compute_metrics(filtered)
