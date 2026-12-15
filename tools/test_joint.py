"""CPU regression tests. Run with bash tools/joint.sh tools/test_joint.py."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import DATASETS
from igdet.joint_data import sample_crop, crop_intrinsics
from igdet.vggt_ground_truth import sample_farthest_points
from igdet.camera_alignment import load_axis_aligned_points
from igdet.geometry_attention import project_queries_to_views
from igdet.joint import fuse_views, select_scene
from vggt_omega.models.omega_query import to_camera
from losses.query_loss import project_uv


class TestJoint(unittest.TestCase):
    def test_projection(self):
        original = np.array([[1160.0, 0, 639], [0, 1158, 470], [0, 0, 1.0]])
        xyz = np.array([0.12, -0.24, 1.3])
        pixel = (original @ xyz)[:2] / xyz[2]
        for _ in range(100):
            crop = sample_crop(1.0, 0.95, 0.01)
            x, y, w, h = crop
            self.assertTrue(w >= 608 and w * 3 == h * 4 and 0 <= x <= 640 - w and 0 <= y <= 480 - h)
            self.assertLessEqual(abs(x + w / 2 - 320), 6)
            k = crop_intrinsics(original, (968, 1296), crop, (512, 384))
            expected = ((pixel + 0.5) * [640 / 1296, 480 / 968] - [x, y]) * [512 / w, 384 / h]
            np.testing.assert_allclose((k @ xyz)[:2] / xyz[2], expected)

    def test_mask(self):
        views = torch.randn(2, 4, 3, 7, requires_grad=True)
        mask = torch.zeros(2, 3, 4, dtype=torch.bool)
        mask[:, 1, 2] = True
        out = fuse_views(views, mask, torch.rand(2, 3, 7))
        torch.testing.assert_close(out[:, 1], views[:, 2, 1])
        self.assertEqual(out[:, 0].abs().sum(), 0)
        out.sum().backward()
        self.assertTrue(torch.isfinite(views.grad).all())
        self.assertEqual(views.grad[:, 0].abs().sum(), 0)

    def test_select(self):
        v = torch.arange(8.0).requires_grad_()
        frames = v.view(2, 4, 1)
        scene = dict(
            images=frames, pose_enc=frames, extrinsics=frames, memory=(v, (v,), None, None, None)
        )
        subset = select_scene(scene, torch.tensor([[0, 2], [0, 1]]))
        self.assertEqual(subset['images'].flatten().tolist(), [0, 2, 4, 5])
        subset['memory'][1][0].sum().backward()
        self.assertEqual(v.grad.tolist(), [1, 0, 1, 0, 1, 1, 0, 0])

    def test_scannet(self):
        init_default_scope('mmdet3d')
        cfg = Config.fromfile('configs/igdet/igdet_scannet_joint.py')
        self.assertEqual(cfg.train_dataloader.dataset.type, 'MultiViewScanNetDataset')
        self.assertNotIn('times', cfg.train_dataloader.dataset)
        self.assertEqual(cfg.train_cfg.val_interval, 1)
        ds = DATASETS.build(cfg.train_dataloader.dataset)
        for crop in [(0, 0, 640, 480), (20, 10, 608, 456)]:
            with patch('igdet.joint_data.sample_crop', return_value=crop):
                np.random.seed(123)
                torch.manual_seed(123)
                item = ds[0]
            inputs = item['inputs']
            sample = item['data_samples']
            r = sample.recon
            if crop[0] == 0:
                ids = sample.view_indices
                points = load_axis_aligned_points(
                    Path(cfg.gt_points_dir) / Path(sample.lidar_path).name,
                    sample.metainfo.get('num_pts_feats', 6),
                    inputs['axis_align_matrix'].numpy(),
                )
                fps = torch.from_numpy(sample_farthest_points(points, 256))
            np.testing.assert_array_equal(ids, sample.view_indices)
            to_camera_mat = torch.linalg.inv(
                inputs['axis_align_matrix'].float() @ inputs['view_cam2world']
            )
            for label, centers in [
                ('box', sample.gt_instances_3d.bboxes_3d.gravity_center),
                ('fps', fps),
            ]:
                _, visible = project_queries_to_views(
                    centers[None], to_camera_mat[None], inputs['view_intrinsics'][None], (384, 512)
                )
                print(label, 'in frustum', visible.any(-1).sum().item(), '/', len(centers))
            self.assertEqual(inputs['img'].shape, (40, 3, 384, 512))
            self.assertEqual(r.query_uv.shape, (10, 512, 2))
            self.assertEqual(r.ids[0], 0)
            self.assertEqual(len(set(r.ids.tolist())), 10)
            self.assertTrue(r.query_tracks.any())
            local = to_camera(r.query_xyz, r.extrinsics[r.ids])
            valid = r.query_valid
            uv = project_uv(local, inputs['view_intrinsics'][r.ids], 384, 512)
            torch.testing.assert_close(uv[valid], r.query_uv[valid], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(local[..., 2][valid], r.query_depth[valid], atol=1e-5, rtol=1e-5)
            print(
                'crop',
                crop,
                'track pairs',
                (r.query_tracks[1:] & r.query_tracks[0]).sum().item(),
                'max uv error',
                (uv - r.query_uv)[valid].abs().max().item(),
            )
        val = DATASETS.build(cfg.val_dataloader.dataset)
        item = val[0]
        self.assertEqual(item['inputs']['img'].shape, (64, 3, 384, 512))
        self.assertNotIn('recon', item['data_samples'])
        self.assertTrue(np.all(np.diff(item['data_samples'].view_indices) > 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
