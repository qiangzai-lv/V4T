"""CPU regression checks for mixed-source supervision and evaluation."""
from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.config import Config, ConfigDict
from mmengine.logging import MMLogger

from mmdet3d.structures import DepthInstance3DBoxes
from tools.dataset_converters.prepare_scannet200_scales import mean_distances
from .igdet_head import IGDetHead
from .joint_scan import JointScanDataset, JointScanMetric, scan_scene
from .scannet200_classes import CLASS_NAMES, JOINT_CLASSES
from .vggt_ground_truth import mean_point_distance, transform_points


def test_joint_config(monkeypatch):
    monkeypatch.setenv('V4T_TAR_ROOT', '/obs/packed')
    monkeypatch.setenv('V4T_TAR_CACHE_ROOT', '/local/cache')
    monkeypatch.setenv('V4T_TAR_CACHE_GB', '1024')
    monkeypatch.setenv('V4T_TAR_READ_MODE', 'full')
    path = Path(__file__).parents[1] / 'configs/igdet/igdet_scannet200_3rscan_qwen3_06b.py'
    cfg = Config.fromfile(path)
    assert cfg.class_names == JOINT_CLASSES == CLASS_NAMES + ('carpet', 'vase')
    assert cfg.model.bbox_head.text_classifier.class_names == JOINT_CLASSES
    assert cfg.model.bbox_head.n_classes == 200
    assert cfg.val_dataloader == cfg.test_dataloader
    for dataset, views in [(cfg.train_dataloader.dataset.dataset, 40),
                           (cfg.val_dataloader.dataset, 64)]:
        pipe = dataset.pipeline[1]
        assert pipe.tar_cfg.cache_cfg.max_bytes == 1 << 40
        assert pipe.n_images == views
        assert dataset.type == 'JointScanDataset'


def test_scan_cameras_and_point_scales():
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[1, :3, 3] = [0.5, -3, 0.1]
    poses[1, :2, :2] = [[0, -1], [1, 0]]
    paths = ['posed_images/scene0000_00/00001.jpg', 'posed_images/scene0000_00/00002.jpg']
    raw = dict(img_paths=paths, lidar2cam=poses, axis_align_matrix=np.eye(4),
               cam2img=np.eye(4), instances=[])
    scene = scan_scene(raw)
    assert scene['sample_idx'] == 'scannet/scene0000_00'
    assert [f['img_path'] for f in scene['images']] == ['scannet/' + p for p in paths]
    points = np.arange(30, dtype=np.float32).reshape(-1, 3)
    transforms = np.linalg.inv(poses)
    expected = [mean_point_distance(transform_points(points, t)) for t in transforms]
    np.testing.assert_array_equal(mean_distances(points, transforms), np.float32(expected))
    with pytest.raises(ValueError, match='counts differ'):
        scan_scene(dict(raw, img_paths=paths[:1]))


def test_source_mask_does_not_depend_on_scene_gt():
    info = dict(scene_id='3rscan/scene', ann_info=dict(gt_labels_3d=[0]))
    JointScanDataset._set_source([info], '3rscan', (0, 198))
    assert info['valid_class_mask'][198] and not info['valid_class_mask'][1]
    with pytest.raises(ValueError, match='outside'):
        JointScanDataset._set_source([info], '3rscan', (1,))


def test_focal_mask_and_prediction():
    head = IGDetHead(n_classes=200, n_levels=1, n_channels=32, n_reg_outs=6,
                     pts_assign_threshold=27, pts_center_threshold=18, if_v2_head=True,
                     test_cfg=ConfigDict(nms_pre=1000, score_thr=.01, iou_thr=.5))
    mask = (True,) * 198 + (False, False)
    meta = dict(valid_class_mask=mask, box_type_3d=DepthInstance3DBoxes)
    boxes = DepthInstance3DBoxes(torch.tensor([[0., 0., 0., 1., 1., 1.]]),
                                 box_dim=6, with_yaw=False)
    scores = torch.randn(200, 4, requires_grad=True)
    _, _, loss, _ = head._loss_by_feat_single(
        torch.zeros(3, 4), torch.ones(3, 4), torch.zeros(3, 4), scores, meta,
        boxes, torch.tensor([1]), None, (torch.tensor([0]), torch.tensor([0])), 1.)
    expected = head.cls_loss(scores[:198].T, torch.tensor([1, 198, 198, 198]),
                             avg_factor=1.) * head.loss_weights['cls_loss']
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert scores.grad[198:].count_nonzero() == 0
    assert scores.grad[:198].count_nonzero() > 0
    logits = torch.zeros(200, 1)
    logits[199], logits[1] = 10., 3.
    result = head._predict_by_feat_single(
        [torch.zeros(3, 1)], [torch.ones(3, 1)], [logits], meta, None, None)
    assert result.labels_3d.tolist() == [1]


def test_metric_averages_sources_after_collection():
    MMLogger.get_instance('test_joint_scan')
    metric = JointScanMetric()
    metric.dataset_meta = dict(classes=JOINT_CLASSES)
    results = []
    for source, error in [('scannet', 0.), ('3rscan', 5.)]:
        gt = torch.tensor([[0., 0., 0., 1., 1., 1.]])
        pred = gt.clone()
        pred[:, 0] += error
        results.append((dict(source=source, gt_labels_3d=np.array([0]),
                             gt_bboxes_3d=DepthInstance3DBoxes(gt, box_dim=6, with_yaw=False)),
                        dict(labels_3d=torch.tensor([0]), scores_3d=torch.ones(1),
                             bboxes_3d=DepthInstance3DBoxes(pred, box_dim=6, with_yaw=False))))
    metrics = metric.compute_metrics(results)
    assert metrics['scannet/mAP_0.25'] == pytest.approx(1.)
    assert metrics['3rscan/mAP_0.25'] == 0.
    assert metrics['mAP_0.25'] == pytest.approx(.5)
