"""CPU regression checks for HouseCat6D and mixed-source Joint246 runs."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.logging import MMLogger
from mmdet3d.structures import DepthInstance3DBoxes

from tools.dataset_converters.housecat6d import mesh_aabb, rigid_pose
from .embodiedscan_geometry import SCALE_VERSION
from .graspclutter6d_classes import JOINT243_CLASSES
from .housecat6d_classes import HOUSE_LABELS, HOUSE_SCENES, JOINT246_CLASSES, house_label
from .joint_scan import JointScanDataset, JointScanMetric
from .scannet200_classes import CLASS_NAMES


def test_house_vocabulary():
    assert JOINT246_CLASSES[:243] == JOINT243_CLASSES
    assert JOINT246_CLASSES[243:] == ('teapot', 'drinking glass', 'beverage can')
    assert HOUSE_LABELS == {20, 51, 53, 100, 136, 155, 201, 204, 217, 228, 243, 244, 245}
    assert [len(v) for v in HOUSE_SCENES.values()] == [34, 2, 5]
    assert len(set().union(*HOUSE_SCENES.values())) == 41
    assert house_label(1, 'box-kleenex') == 136
    assert house_label(2, 'bottle-evian_frozen') == 155
    assert house_label(3, 'can-corn') == 201
    assert house_label(3, 'can-fanta') == 245
    assert house_label(10, 'tube-wasabi') == 217
    with pytest.raises(ValueError):
        house_label(4, 'glass-cocktail')


def test_rotated_mesh_and_pose_checks(tmp_path):
    mesh = tmp_path / 'shape.obj'
    mesh.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\n')
    transform = np.eye(4)
    q = np.sqrt(.5)
    transform[:2, :2] = [[q, -q], [q, q]]
    transform[:3, 3] = [1, 2, 3]
    np.testing.assert_allclose(mesh_aabb(mesh, transform), [1, 2+q/2, 3.5, 2*q, q, 1])
    pose = tmp_path / 'pose.txt'
    transform[2, 2] = 1.0003
    np.savetxt(pose, transform)
    with pytest.raises(ValueError):
        rigid_pose(pose)
    np.testing.assert_equal(rigid_pose(pose, tolerance=1e-3), transform)
    transform[2, 2] = -1
    np.savetxt(pose, transform)
    with pytest.raises(ValueError):
        rigid_pose(pose, tolerance=1e-3)


def test_house_config_and_repetition(monkeypatch):
    monkeypatch.setenv('V4T_TAR_ROOT', '/packed')
    monkeypatch.setenv('V4T_TAR_READ_MODE', 'full')
    monkeypatch.setenv('V4T_TAR_CACHE_ROOT', '/cache')
    cfg = Config.fromfile(Path(__file__).parents[1] / 'configs/igdet/igdet_joint246_qwen3_06b.py')
    assert cfg.model.bbox_head.n_classes == 246
    assert cfg.model.bbox_head.text_classifier.class_names == JOINT246_CLASSES
    assert cfg.model.query_init == 'recon_attn_fps' and cfg.model.num_queries == 512
    assert cfg.default_hooks.checkpoint.save_best == ['joint_scan/mAP_0.25']
    assert cfg.train_dataloader.dataset.times == 6
    for split, dataset in [('train', cfg.train_dataloader.dataset.dataset),
                           ('val', cfg.val_dataloader.dataset), ('test', cfg.test_dataloader.dataset)]:
        assert dataset.grasp_split == dataset.house_split == split
        assert dataset.get('house_repeat', 1) == (3 if split == 'train' else 1)
        assert dataset.metainfo.classes == JOINT246_CLASSES
        pipe = dataset.pipeline[1]
        assert pipe.n_images == (40 if split == 'train' else 64)
        assert pipe.tar_cfg.cache_cfg.root == '/cache'
        assert 'housecat6d' in pipe.unpacked_sources
        assert not dataset.get('grasp_only', False)


@pytest.mark.parametrize('kwargs', [
    dict(grasp_split='test', house_split='train'),
    dict(grasp_split='val', house_split='val', house_repeat=3, test_mode=True),
    dict(grasp_split='train', house_split='train', house_repeat=0),
    dict(grasp_split='train', house_split='train', house_repeat=True),
    dict(grasp_split='test', house_split='test', grasp_only=True),
    dict(grasp_split='test', house_split='test'),
])
def test_no_split_leakage(kwargs):
    with pytest.raises(ValueError):
        JointScanDataset(data_root='.', ann_file='none', scale_file='none',
                         scan_ann_file='none', scan_scale_file='none', mapping_file='none',
                         metainfo=dict(classes=JOINT246_CLASSES), **kwargs)


def test_repeated_house_samples_and_class_counts(tmp_path, monkeypatch):
    # Small empty indoor fixtures exercise the actual serialized training dataset.
    categories = {name: i for i, name in enumerate(CLASS_NAMES)}
    (tmp_path / 'scan.json').write_text(json.dumps(
        dict(metainfo=dict(categories=categories), data_list=[])))
    (tmp_path / 'scale.json').write_text(json.dumps(dict(version=SCALE_VERSION)))
    (tmp_path / 'empty.json').write_text('{}')

    def row(scene, label):
        return dict(scene_id=scene, ann_info=dict(gt_labels_3d=np.array([label])))

    monkeypatch.setattr(JointScanDataset, '_load_calibrated', lambda *args: [])
    monkeypatch.setattr(JointScanDataset, '_load_grasp',
                        lambda *args: [row('graspclutter6d/000000', 201)])
    monkeypatch.setattr(JointScanDataset, '_load_house',
                        lambda *args: [row('housecat6d/scene01', 245)])
    ds = JointScanDataset(data_root=str(tmp_path), metainfo=dict(classes=JOINT246_CLASSES),
                          ann_file='empty.json', mapping_file='empty.json', scale_file='scale.json',
                          scan_ann_file='scan.json', scan_scale_file='scale.json',
                          grasp_split='train', house_split='train', house_repeat=3)
    assert [ds.get_data_info(i)['scene_id'] for i in range(len(ds))] == [
        'graspclutter6d/000000', *(['housecat6d/scene01'] * 3)]
    counts = ds.get_data_info(0)['train_class_counts']
    assert len(counts) == 246 and counts[201] == 1 and counts[245] == 3


def test_mixed_metrics_keep_joint243_checkpoint_score():
    MMLogger.get_instance('joint246')
    metric = JointScanMetric()
    metric.dataset_meta = dict(classes=JOINT246_CLASSES)

    def box(x):
        return DepthInstance3DBoxes(torch.tensor([[x, 0., 0., 1., 1., 1.]]),
                                    box_dim=6, with_yaw=False)
    rows = []
    for src, cls in [('scannet', 0), ('3rscan', 0), ('graspclutter6d', 200), ('housecat6d', 245)]:
        rows.append((dict(source=src, gt_labels_3d=np.array([cls]), gt_bboxes_3d=box(0.)),
                     dict(labels_3d=torch.tensor([cls]), scores_3d=torch.ones(1),
                          bboxes_3d=box(2. if src == 'housecat6d' else 0.))))
    result = metric.compute_metrics(rows)
    assert result['mAP_0.25'] == 1.
    assert result['indoor/mAP_0.25'] == 1.
    assert result['housecat6d/mAP_0.25'] == 0.
    assert result['all_sources/mAP_0.25'] == .75
    assert metric.compute_metrics(rows[2:])['mAP_0.25'] == .5
