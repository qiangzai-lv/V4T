"""Regression tests for the Joint243 protocol without dataset or NPU dependencies."""
from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.logging import MMLogger
from mmdet3d.structures import DepthInstance3DBoxes

from tools.dataset_converters.graspclutter6d import consensus, instance, split_manifest
from .embodiedscan_geometry import frame_signature
from .graspclutter6d_classes import GRASP_LABELS, GRASP_MODELS, JOINT243_CLASSES
from .joint_scan import JointScanDataset, JointScanMetric
from .multiview_pipeline import MultiViewPipeline
from .scannet200_classes import JOINT_CLASSES


def test_manifest_and_labels():
    splits = split_manifest()
    assert [len(v) for v in splits.values()] == [800, 100, 100]
    assert len(set().union(*splits.values())) == 1000
    assert len(JOINT243_CLASSES) == len(set(JOINT243_CLASSES)) == 243
    assert JOINT243_CLASSES[:200] == JOINT_CLASSES
    assert sorted(i for ids in GRASP_MODELS.values() for i in ids) == list(range(1, 201))
    assert len(set(GRASP_LABELS.values())) == 61
    assert GRASP_LABELS[1] == 200 and GRASP_LABELS[196] == 242
    assert GRASP_LABELS[125] == JOINT243_CLASSES.index('remote control')
    assert GRASP_LABELS[97] == JOINT_CLASSES.index('box')


def test_config_and_view_caps(monkeypatch):
    monkeypatch.setenv('V4T_TAR_ROOT', '/packed')
    monkeypatch.setenv('V4T_TAR_CACHE_ROOT', '/cache')
    cfg = Config.fromfile(Path(__file__).parents[1] / 'configs/igdet/igdet_joint243_qwen3_06b.py')
    assert cfg.model.bbox_head.n_classes == 243
    assert cfg.model.bbox_head.text_classifier.class_names == JOINT243_CLASSES
    assert cfg.model.query_init == 'recon_attn_fps' and cfg.model.fast_recon_sampling
    assert cfg.model.num_queries == 512 and cfg.model.bbox_head.gt_repeat_num == 1
    assert cfg.train_dataloader.dataset.times == 6
    for split, dataset in [('train', cfg.train_dataloader.dataset.dataset),
                           ('val', cfg.val_dataloader.dataset),
                           ('test', cfg.test_dataloader.dataset)]:
        assert dataset.grasp_split == split and dataset.metainfo.classes == JOINT243_CLASSES
        assert dataset.get('grasp_only', False) == (split == 'test')
        assert dataset.pipeline[1].tar_cfg.cache_cfg.root == '/cache'
        assert dataset.pipeline[1].n_images == (40 if split == 'train' else 64)
    pipe = MultiViewPipeline([], 64, loading='uniform')
    np.testing.assert_array_equal(pipe._select_view_indices(47, True), np.arange(47))
    assert len(pipe._select_view_indices(1)) == 64


def test_pose_consensus_and_mesh_box():
    cams, objects = [], []
    for j in range(5):
        cams.append(dict(cam_R_w2c=np.eye(3).flatten(), cam_t_w2c=[j * 100, 0, 0]))
        objects.append([dict(obj_id=3, cam_R_m2c=np.eye(3),
                             cam_t_m2c=[x - j * 100, 0, 1000]) for x in (100, 200)])
    objects[0][0]['cam_t_m2c'][0] += 10
    ids, _, world, valid = consensus(cams, objects)
    assert ids == [3, 3] and valid.tolist() == [False, True, True, True, True]
    np.testing.assert_allclose(world[:, 0, 3], [.1, .2])
    result = instance(0, 3, world[0], np.array([[0, 0, 0], [.1, .2, .3]]))
    np.testing.assert_allclose(result['bbox_3d'], [.15, .1, 1.15, .1, .2, .3])
    objects[-1].pop()
    with pytest.raises(ValueError, match='order'):
        consensus(cams, objects)


def test_scale_signature_and_noncontiguous_supervision():
    raw = dict(images=[dict(img_path='a.png', depth_scale=.1)])
    signature = frame_signature(raw, [np.eye(4)])
    raw['images'][0]['depth_scale'] = 1.
    assert frame_signature(raw, [np.eye(4)]) != signature
    info = dict(scene_id='graspclutter6d/000000', ann_info=dict(gt_labels_3d=[200]),
                eval_ann_info={})
    JointScanDataset._set_source([info], 'graspclutter6d', set(GRASP_LABELS.values()), 243)
    mask = info['valid_class_mask']
    assert len(mask) == 243 and sum(mask) == 61 and mask[242] and mask[20] and not mask[0]
    assert info['eval_ann_info']['source'] == 'graspclutter6d'


def test_metrics_do_not_average_indoor_twice():
    MMLogger.get_instance('joint243')
    metric = JointScanMetric()
    metric.dataset_meta = dict(classes=JOINT243_CLASSES)
    rows = []
    for source, cls, error in [('scannet', 0, 0.), ('3rscan', 0, 0.),
                               ('graspclutter6d', 242, 2.)]:
        def box(x):
            return DepthInstance3DBoxes(torch.tensor([[x, 0., 0., 1., 1., 1.]]),
                                        box_dim=6, with_yaw=False)
        rows.append((dict(source=source, gt_labels_3d=np.array([cls]), gt_bboxes_3d=box(0.)),
                     dict(labels_3d=torch.tensor([cls]), scores_3d=torch.ones(1),
                          bboxes_3d=box(error))))
    result = metric.compute_metrics(rows)
    assert result['indoor/mAP_0.25'] == 1.
    assert result['graspclutter6d/mAP_0.25'] == 0.
    assert result['graspclutter6d/added_mAP_0.25'] == 0.
    assert result['graspclutter6d/single_model_mAP_0.25'] == 0.
    assert result['mAP_0.25'] == pytest.approx(2/3)
    assert metric.compute_metrics(rows[2:])['mAP_0.25'] == 0.


def test_unpacked_source_with_indoor_tar(tmp_path):
    import cv2
    from mmcv.transforms import LoadImageFromFile
    (tmp_path / 'manifest.json').write_text('{"version":1,"scenes":{"scannet/abc":{}}}')
    path = tmp_path / 'frame.png'
    pixels = np.full((11, 17, 3), (12, 31, 56), np.uint8)
    assert cv2.imwrite(str(path), pixels)
    pipe = MultiViewPipeline([LoadImageFromFile()], 1, loading='uniform',
                             tar_cfg=dict(root=tmp_path, image_root=tmp_path, mode='pread'),
                             unpacked_sources=('graspclutter6d',))
    sample = dict(scene_id='graspclutter6d/000012', img_info=[dict(filename=str(path))],
                  lidar2img=dict(extrinsic=[np.eye(4)]))
    np.testing.assert_array_equal(pipe(sample.copy())['img'][0], pixels)
    with pytest.raises(KeyError):
        pipe(dict(sample, scene_id='scannet/missing'))


def test_sparse_class_gradients():
    from mmengine.config import ConfigDict
    from .igdet_head import IGDetHead
    head = IGDetHead(n_classes=243, n_levels=1, n_channels=32, n_reg_outs=6,
                     pts_assign_threshold=27, pts_center_threshold=18, if_v2_head=True,
                     test_cfg=ConfigDict(nms_pre=1000, score_thr=.01, iou_thr=.5))
    mask = torch.tensor([i in set(GRASP_LABELS.values()) for i in range(243)])
    meta = dict(valid_class_mask=mask.tolist(), box_type_3d=DepthInstance3DBoxes)
    boxes = DepthInstance3DBoxes(torch.tensor([[0., 0., 0., 1., 1., 1.]]),
                                 box_dim=6, with_yaw=False)
    scores = torch.zeros(243, 4, requires_grad=True)
    _, _, loss, _ = head._loss_by_feat_single(
        torch.zeros(3, 4), torch.ones(3, 4), torch.zeros(3, 4), scores, meta,
        boxes, torch.tensor([242]), None, (torch.tensor([0]), torch.tensor([0])), 1.)
    loss.backward()
    assert scores.grad[~mask].count_nonzero() == 0
    assert scores.grad[242, 0] < 0 and scores.grad[20, 0] > 0


def test_full_vocabulary_and_source_mask_before_argmax():
    from mmengine.config import ConfigDict
    from .igdet_head import IGDetHead
    head = IGDetHead(n_classes=243, n_levels=1, n_channels=32, n_reg_outs=6,
                     pts_assign_threshold=27, pts_center_threshold=18, if_v2_head=True,
                     test_cfg=ConfigDict(nms_pre=1000, score_thr=.01, iou_thr=.5))
    scores = torch.full((243, 1), -20.)
    scores[0], scores[242] = 8., 5.
    meta = dict(box_type_3d=DepthInstance3DBoxes)

    def predict():
        result = head._predict_by_feat_single(
            [torch.zeros(3, 1)], [torch.ones(3, 1)], [scores], meta, None, None)
        return result.labels_3d.tolist()

    assert predict() == [0]
    valid = set(GRASP_LABELS.values())
    meta['valid_class_mask'] = [i in valid for i in range(243)]
    assert predict() == [242]
