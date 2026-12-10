"""Validation-only inspection of query coverage and box quality."""

import json
from pathlib import Path

import torch
from mmengine.dist import get_rank
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from mmdet3d.registry import HOOKS
from mmdet3d.structures.ops.iou3d_calculator import axis_aligned_bbox_overlaps_3d

from .camera_alignment import denormalize_vggt_boxes


def _bounds(centers, sizes):
    return torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)


def _box_stats(centers, sizes, gt_centers, gt_sizes, labels=None, gt_labels=None):
    overlaps = axis_aligned_bbox_overlaps_3d(
        _bounds(centers, sizes), _bounds(gt_centers, gt_sizes))
    best = overlaps.max(dim=0).values
    stats = dict(mean_best_iou=float(best.mean()),
                 median_nearest_center_m=float(torch.cdist(centers, gt_centers)
                                               .min(dim=0).values.median()),
                 median_box_edge_m=float(sizes.median()))
    if labels is not None:
        class_best = overlaps.masked_fill(labels[:, None] != gt_labels[None, :], 0)
        class_best = class_best.max(dim=0).values
    for threshold in (0.25, 0.50):
        stats[f'matched_geometry_{threshold:.2f}'] = int((best >= threshold).sum())
        if labels is not None:
            stats[f'matched_class_{threshold:.2f}'] = int((class_best >= threshold).sum())
    return stats


@HOOKS.register_module()
class OverfitQueryDiagnosticsHook(Hook):
    """Record metrics from the real validation pass without changing predictions."""

    def before_val_epoch(self, runner):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        self.records = []
        self.handles = [
            model.decoder.register_forward_pre_hook(self._capture_anchors),
            model.bbox_head.register_forward_hook(self._capture_head),
            *(layer.register_forward_pre_hook(self._capture_visibility)
              for layer in model.decoder.layers),
        ]

    def _capture_anchors(self, module, args):
        self.anchors = args[2].detach()
        self.num_visible = []

    def _capture_visibility(self, module, args):
        self.num_visible.append(args[-1].any(dim=-1).sum(dim=1))

    def _capture_head(self, module, args, output):
        inputs = args[1]
        self.initial_centers, self.initial_sizes = denormalize_vggt_boxes(
            self.anchors, args[3], inputs['pose_matrix'],
            inputs['axis_align_matrix'], inputs['vggt_gt_scale'])
        self.predictions = module._align_detection_outputs(output, inputs)

    @torch.no_grad()
    def after_val_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        for i, sample in enumerate(outputs):
            gt = sample.eval_ann_info
            if not len(gt['gt_labels_3d']):
                continue
            gt_centers = gt['gt_bboxes_3d'].gravity_center.cpu()
            gt_sizes = gt['gt_bboxes_3d'].dims.cpu()
            gt_labels = torch.as_tensor(gt['gt_labels_3d']).cpu()
            stages = []
            stages.append(_box_stats(self.initial_centers[i].cpu(), self.initial_sizes[i].cpu(),
                                     gt_centers, gt_sizes))
            for ctr, sizes, logits in zip(
                    self.predictions['center_preds'], self.predictions['size_preds'],
                    self.predictions['cls_preds']):
                centers = ctr[i].T.cpu()
                dims = sizes[i].T.cpu()
                labels = logits[i].argmax(dim=0).cpu()
                stages.append(_box_stats(centers, dims, gt_centers, gt_sizes, labels, gt_labels))
            stages[-1]['median_gt_edge_m'] = float(gt_sizes.median())
            # Feed ground-truth centers or sizes to the final geometry metric
            # separately to see how each error affects recall.
            same_center_iou = torch.minimum(dims[:, None], gt_sizes).prod(dim=-1)
            same_center_iou /= (dims.prod(dim=-1)[:, None] + gt_sizes.prod(dim=-1)
                                - same_center_iou).clamp_min(1e-8)
            gap = (centers[:, None] - gt_centers).abs()
            same_size_intersection = (gt_sizes - gap).clamp_min(0).prod(dim=-1)
            same_size_iou = same_size_intersection / (
                2 * gt_sizes.prod(dim=-1) - same_size_intersection).clamp_min(1e-8)
            for threshold in (0.25, 0.50):
                key = f'{threshold:.2f}'
                stages[-1][f'matched_with_perfect_center_{key}'] = int(
                    (same_center_iou.max(dim=0).values >= threshold).sum())
                stages[-1][f'matched_with_perfect_size_{key}'] = int(
                    (same_size_iou.max(dim=0).values >= threshold).sum())
            self.records.append(dict(
                scene=sample.metainfo['scene_id'], gt=len(gt_labels), num_queries=len(centers),
                visible_queries_by_layer=[int(n[i]) for n in self.num_visible], stages=stages))

    def after_val_epoch(self, runner, metrics=None):
        for handle in self.handles:
            handle.remove()
        output_dir = Path(runner.work_dir) / 'query_diagnostics'
        output_dir.mkdir(exist_ok=True)
        output = output_dir / f'epoch_{runner.epoch:03d}_rank_{get_rank():02d}.json'
        output.write_text(json.dumps(self.records, indent=2) + '\n', encoding='utf-8')
