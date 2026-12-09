import pickle
from pathlib import Path
from types import SimpleNamespace

import mmcv
import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import DefaultScope

from mmdet3d.registry import DATASETS, MODELS

from .camera_alignment import denormalize_vggt_boxes
from .geometry_attention import project_queries_to_views
from .igdet import IGDet
from .multiview_pipeline import MultiViewPipeline


def test_scannet_pipeline_pairs_calibration_with_sampled_images(tmp_path, monkeypatch):
    config_path = Path(__file__).resolve().parents[1] / 'configs/igdet'
    base = Config.fromfile(config_path / 'igdet_scannet.py')
    assert base.val_dataloader.dataset.pipeline[1].load_cameras

    paths = ['scene/00000.jpg', 'scene/00001.jpg']
    (tmp_path / 'scene').mkdir()
    for path, shape in zip(paths, [(968, 1296), (480, 640)]):
        mmcv.imwrite(np.zeros((*shape, 3), dtype=np.uint8), str(tmp_path / path))
    cam2world = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    cam2world[:, 0, 3] = [1., 2.]
    intrinsic = np.eye(4, dtype=np.float32)
    intrinsic[0, :3] = [700., 0., 320.]
    intrinsic[1, :3] = [0., 600., 240.]
    row = dict(img_paths=paths, lidar2cam=cam2world, cam2img=intrinsic,
               axis_align_matrix=np.eye(4, dtype=np.float32), instances=[])
    ann_file = tmp_path / 'scene.pkl'
    with ann_file.open('wb') as handle:
        pickle.dump(dict(metainfo={}, data_list=[row]), handle)

    order = np.array([1, 0, 1])
    monkeypatch.setattr(MultiViewPipeline, '_select_view_indices',
                        lambda self, num_views: order)
    dataset_cfg = dict(base.train_dataloader.dataset.dataset,
                       data_root=str(tmp_path), ann_file=str(ann_file),
                       filter_empty_gt=False)
    with DefaultScope.overwrite_default_scope('mmdet3d'):
        sample = DATASETS.build(dataset_cfg)[0]
        preprocessor = MODELS.build(base.model.data_preprocessor)
    metadata = sample['data_samples'].metainfo
    assert metadata['img_path'] == [str(tmp_path / paths[i]) for i in order]
    batch = preprocessor(pseudo_collate([sample]))['inputs']
    torch.testing.assert_close(batch['view_cam2world'][0],
                               torch.from_numpy(cam2world[order]))
    assert batch['imgs'].shape == (1, 3, 3, 240, 320)
    assert batch['view_img_shapes'].tolist() == [[[240, 320], [239, 320], [240, 320]]]
    scale = torch.tensor([[.5, .5, 1.], [320 / 1296, 239 / 968, 1.], [.5, .5, 1.]])
    expected = torch.from_numpy(intrinsic[:3, :3]) * scale[..., None]
    torch.testing.assert_close(batch['view_intrinsics'][0], expected)


class _CameraInputs:
    _build_projection_cameras = IGDet._build_projection_cameras
    _resolve_vggt_gt_scale = IGDet._resolve_vggt_gt_scale


def _camera_inputs():
    poses = torch.eye(4).expand(2, 2, 4, 4).clone()
    poses[0, 0, :3, :3] = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
    poses[0, 1, :3, :3] = torch.tensor([[0., 0, 1], [0., 1, 0], [-1., 0, 0]])
    poses[..., :3, 3] = torch.tensor([[[2., 1, 0], [1., 3, 2]],
                                       [[5., -1, 0], [2., 1, 3]]])
    return dict(imgs=torch.empty(2, 2, 3, 4, 4), view_cam2world=poses,
                view_intrinsics=torch.eye(3).expand(2, 2, 3, 3).clone(),
                view_img_shapes=torch.full((2, 2, 2), 4),
                vggt_gt_scale=torch.tensor([2., 4.]))


def test_relative_cameras_and_box_output_share_reference_pose():
    inputs = _camera_inputs()
    samples = [SimpleNamespace(metainfo={}) for _ in range(2)]
    extrinsics, intrinsics, _ = _CameraInputs()._build_projection_cameras(inputs, samples)
    poses = inputs['view_cam2world']
    scale = inputs['vggt_gt_scale']
    expected = torch.linalg.inv(poses) @ poses[:, :1]
    torch.testing.assert_close(extrinsics[:, 0], torch.eye(4)[:3].expand(2, 3, 4))
    torch.testing.assert_close(extrinsics[..., :3], expected[..., :3, :3])
    torch.testing.assert_close(extrinsics[..., 3] * scale[:, None, None],
                               expected[..., :3, 3])
    torch.testing.assert_close(inputs['pose_matrix'], poses[:, 0])

    query = torch.tensor([[[0.6, -0.3, 1.]], [[2., 2., 2.]]])
    normalized_uv, _ = project_queries_to_views(query, extrinsics, intrinsics, (4, 4))
    metric_uv, _ = project_queries_to_views(
        query * scale[:, None, None], expected[..., :3, :], intrinsics, (4, 4))
    torch.testing.assert_close(normalized_uv, metric_uv)

    axis_align = torch.eye(4).expand(2, 4, 4).clone()
    axis_align[:, :3, 3] = torch.tensor([1., 2., 3.])
    centers, sizes = denormalize_vggt_boxes(
        query, torch.ones_like(query), inputs['pose_matrix'], axis_align, scale)
    expected_pose = axis_align @ poses[:, 0]
    metric_query = query[:, 0] * scale[:, None]
    rotated = (expected_pose[:, :3, :3] @ metric_query[..., None]).squeeze(-1)
    expected_centers = (rotated + expected_pose[:, :3, 3]).unsqueeze(1)
    torch.testing.assert_close(centers, expected_centers)
    torch.testing.assert_close(sizes, scale[:, None, None].expand_as(query))


@pytest.mark.parametrize(('key', 'index', 'value'), [
    ('view_cam2world', (0, 1, 0, 0), 2.),
    ('view_intrinsics', (0, 1, 2, 0), 1.),
    ('view_img_shapes', (0, 1, 0), 5),
])
def test_invalid_calibration_reports_view(key, index, value):
    inputs = _camera_inputs()
    inputs[key][index] = value
    samples = [SimpleNamespace(metainfo=dict(scene_id='scene0000_00'))]
    with pytest.raises(ValueError, match='scene0000_00: invalid camera calibration for view 1'):
        _CameraInputs()._build_projection_cameras(inputs, samples)


def test_projection_uses_valid_view_bounds_and_padded_reference_coordinates():
    query = torch.tensor([[[2., 2., 1.], [6., 5., 1.], [8., 6., 1.],
                           [9., 2., 1.], [2., 2., -1.]]])
    extrinsics = torch.eye(4)[:3].expand(1, 2, 3, 4)
    intrinsics = torch.eye(3).expand(1, 2, 3, 3)
    shapes = torch.tensor([[[5, 7], [7, 9]]])
    refs, visible = project_queries_to_views(query, extrinsics, intrinsics,
                                             (8, 10), shapes)
    assert visible.tolist() == [[[True, True], [False, True], [False, True],
                                 [False, False], [False, False]]]
    torch.testing.assert_close(refs[0, 1, 1], torch.tensor([.6, .625]))
