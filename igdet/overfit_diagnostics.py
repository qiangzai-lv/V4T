"""Validation-only inspection of query coverage and box quality."""

import json
from pathlib import Path

import cv2
import torch
from mmengine.dist import barrier, get_rank, get_world_size
from mmengine.fileio import load
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from mmdet3d.registry import HOOKS
from mmdet3d.structures.ops.iou3d_calculator import axis_aligned_bbox_overlaps_3d

from .camera_alignment import denormalize_vggt_boxes
from .embodiedscan_visualization import (export_scannet_validation_ply,
                                         render_embodiedscan_detections)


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


def summarize_query_diagnostics(records):
    """Reduce per-scene counts after dropping distributed sampler padding."""
    unique = {}
    for record in records:
        unique.setdefault(record['scene'], record)
    groups = {'all': list(unique.values())}
    for scene, record in unique.items():
        if '/' in scene:
            groups.setdefault(scene.split('/', 1)[0], []).append(record)

    scalars = {}
    for source, rows in groups.items():
        if not rows:
            continue
        prefix = f'query/{source}'
        gt = sum(row['gt'] for row in rows)
        queries = sum(row['num_queries'] for row in rows)
        for layer, first in enumerate(rows[0]['stages']):
            name = 'initial' if layer == 0 else f'decoder_{layer-1}'
            for key in first:
                if key.startswith('matched_'):
                    count = sum(row['stages'][layer][key] for row in rows)
                    scalars[f'{prefix}/{name}/recall_{key.removeprefix("matched_")}'] = count / gt
        for layer in range(len(rows[0]['visible_queries_by_layer'])):
            visible = sum(row['visible_queries_by_layer'][layer] for row in rows)
            scalars[f'{prefix}/decoder_{layer}/visible_query_fraction'] = visible / queries
    return scalars


@HOOKS.register_module()
class OverfitQueryDiagnosticsHook(Hook):
    """Record metrics from the real validation pass without changing predictions."""

    def __init__(self, tensorboard_stats=False, visualization_scenes=(),
                 num_views=3, score_thr=.01, max_predictions=40, export_scannet_ply=False):
        self.tensorboard_stats = tensorboard_stats
        self.visualization_scenes = tuple(visualization_scenes)
        self.num_views = num_views
        self.score_thr = score_thr
        self.max_predictions = max_predictions
        self.export_scannet_ply = export_scannet_ply
        self.raw_scenes = None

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
            if sample.metainfo['scene_id'] in self.visualization_scenes:
                self._save_previews(runner, data_batch, i, sample)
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

    def _preview_directory(self, runner, rank, scene):
        return (Path(runner.log_dir) / 'val_previews' / f'epoch_{runner.epoch:03d}'
                / f'rank_{rank:02d}' / scene)

    def _save_previews(self, runner, data_batch, batch_index, sample):
        scene = sample.metainfo['scene_id']
        try:
            dataset = runner.val_dataloader.dataset
            if self.raw_scenes is None:
                annotations = load(dataset.ann_file)
                self.raw_scenes = {row['sample_idx']: row for row in annotations['data_list']
                                   if row['sample_idx'] in self.visualization_scenes}
            inputs = {key: values[batch_index] for key, values in data_batch['inputs'].items()}
            images = render_embodiedscan_detections(
                inputs, sample, dataset.metainfo['classes'],
                self.initial_centers[batch_index].detach().cpu().numpy(),
                num_views=self.num_views, score_thr=self.score_thr,
                max_predictions=self.max_predictions,
                raw_scene=self.raw_scenes.get(scene), data_root=dataset.data_root)
            directory = self._preview_directory(runner, get_rank(), scene)
            directory.mkdir(parents=True, exist_ok=True)
            for tag, rgb in images.items():
                if not cv2.imwrite(str(directory / f'{tag}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError(f'Could not save preview {tag}')
            if self.export_scannet_ply and scene.startswith('scannet/'):
                export_scannet_validation_ply(directory, self.raw_scenes[scene],
                                              dataset.data_root, sample, dataset.metainfo['classes'])
        except Exception:
            runner.logger.warning('TensorBoard preview failed for %s', scene, exc_info=True)

    def _publish_previews(self, runner):
        if not self.visualization_scenes:
            return
        writer = runner.visualizer.get_backend('TensorboardVisBackend')
        for scene in self.visualization_scenes:
            for tag in ('rgb_boxes', 'bev'):
                for rank in range(get_world_size()):
                    path = self._preview_directory(runner, rank, scene) / f'{tag}.png'
                    if path.is_file():
                        bgr = cv2.imread(str(path))
                        if bgr is not None:
                            writer.add_image(f'detection/{scene}/{tag}',
                                             cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                             step=runner.epoch)
                            break

    def after_val_epoch(self, runner, metrics=None):
        for handle in self.handles:
            handle.remove()
        output_dir = Path(runner.work_dir) / 'query_diagnostics'
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / f'epoch_{runner.epoch:03d}_rank_{get_rank():02d}.json'
        output.write_text(json.dumps(self.records, indent=2) + '\n', encoding='utf-8')
        if self.tensorboard_stats or self.visualization_scenes:
            # Every rank publishes its files before rank zero reads them.
            barrier()
            if get_rank() == 0:
                try:
                    if self.tensorboard_stats:
                        records = []
                        for rank in range(get_world_size()):
                            path = output_dir / f'epoch_{runner.epoch:03d}_rank_{rank:02d}.json'
                            records.extend(json.loads(path.read_text(encoding='utf-8')))
                        runner.visualizer.add_scalars(summarize_query_diagnostics(records),
                                                       step=runner.epoch)
                    self._publish_previews(runner)
                except Exception:
                    runner.logger.warning('Could not publish TensorBoard diagnostics', exc_info=True)
