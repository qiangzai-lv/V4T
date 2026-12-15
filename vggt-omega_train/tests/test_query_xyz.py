"""Run from training/ with ../, training/ and optional dependencies on PYTHONPATH."""
import unittest

import numpy as np
import torch
from hydra.utils import instantiate

from data.query_sampling import sample_queries
from launch import load_config
from losses.query_loss import project_uv
from vggt_omega.models.heads.query_xyz import QueryHead, rgb_patches
from vggt_omega.models.omega_query import OmegaQueryXYZ, pixel_grid, to_camera
from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding


class TestSampling(unittest.TestCase):
    def setUp(self):
        np.random.seed(18)
        t, h, w = 4, 96, 128
        depth = torch.ones(t, h, w)
        depth[..., w // 2:] = 2
        depth[:, 5:10] = 0
        xy = torch.stack([torch.arange(80) + 10, torch.arange(80) + 11], -1)
        self.sample = dict(depths=depth, point_masks=depth > 0,
                           world_points=torch.randn(t, h, w, 3),
                           tracks=xy.float()[None].repeat(t, 1, 1),
                           track_vis_mask=torch.ones(t, 80, dtype=torch.bool))

    def test_budget_pairs_uniqueness_and_slots(self):
        s = self.sample
        s['track_vis_mask'][2] = False
        q = sample_queries(s)
        self.assertEqual(tuple(q['query_uv'].shape), (4, 512, 2))
        self.assertTrue(q['query_valid'].all())
        self.assertEqual(q['query_tracks'].sum(), 3 * 64)
        self.assertTrue((q['query_type'][2, -64:] == 0).all())
        torch.testing.assert_close(q['query_uv'][0, -64:], q['query_uv'][1, -64:])
        for i in range(4):
            uv = q['query_uv'][i]
            self.assertEqual(uv.unique(dim=0).shape[0], 512)
            x, y = (uv * torch.tensor([128, 96])).long().T
            torch.testing.assert_close(q['query_xyz'][i], s['world_points'][i, y, x])
            self.assertTrue((q['query_depth'][i] > 0).all())
            pairs = q['query_depth'][i, 352:448].view(-1, 2)
            self.assertTrue((pairs[:, 1] - pairs[:, 0] == 1).all())

    def test_holes_no_fake_edge_or_correspondence(self):
        s = self.sample
        s['depths'][s['point_masks']] = 1
        s['track_vis_mask'].zero_()
        q = sample_queries(s)
        self.assertEqual(q['query_type'].sum(), 0)
        self.assertTrue(q['query_valid'].all())
        s['point_masks'][1] = False
        self.assertFalse(sample_queries(s)['query_valid'][1].any())


class TestGeometry(unittest.TestCase):
    def test_projection_and_patches(self):
        images = torch.arange(48).float().reshape(1, 3, 4, 4)
        uv = pixel_grid(4, 4, 'cpu')
        patches = rgb_patches(images, uv[0], 3).view(16, 3, 3, 3)
        torch.testing.assert_close(patches[:, :, 1, 1], images[0].flatten(1).T)
        torch.testing.assert_close(patches[0, :, 0, 0], images[0, :, 0, 0])
        ext = torch.eye(3, 4).reshape(1, 1, 3, 4)
        ext[..., 2, 3] = 2
        points = torch.tensor([[[[1., 2., -1.]]]])
        local = to_camera(points, ext)
        self.assertEqual(local[..., 2].item(), 1.)
        torch.testing.assert_close(project_uv(local, torch.eye(3), 4, 4),
                                   torch.tensor([[[[.25, .5]]]]))

    def test_loss_and_warmup(self):
        cfg = load_config('scannet_query_xyz')
        loss = instantiate(cfg.loss)
        n = 512
        ext = torch.eye(3, 4)[None, None].repeat(1, 2, 1, 1)
        ext[:, 1, 0, 3] = .1
        k = torch.tensor([[16., 0., 16.], [0., 16., 8.], [0., 0., 1.]])[None, None].repeat(1, 2, 1, 1)
        uv = pixel_grid(16, 32, 'cpu').expand(1, 2, n, 2)
        local = torch.cat([(uv - .5) * torch.tensor([2., 1.]), torch.ones(1, 2, n, 1)], -1)
        xyz = local - ext[:, :, None, :, 3]
        batch = dict(images=torch.zeros(1, 2, 3, 16, 32), intrinsics=k, extrinsics=ext,
                     query_depth=local[..., 2], query_xyz=xyz, query_uv=uv, depth_mean=torch.ones(1, 2),
                     valid_seq_mask=torch.tensor([True]), depth_train_mask=torch.tensor([True]),
                     query_tracks=torch.ones(1, 2, 64, dtype=torch.bool),
                     query_valid=torch.ones(1, 2, n, dtype=torch.bool))
        pose = extri_intri_to_pose_encoding(ext, k, (16, 32))
        pred = dict(pose_enc=pose, pose_enc_list=[pose], camera_points=local, world_points=xyz,
                    depth=local[..., 2:], depth_conf=torch.ones_like(local[..., 2:]))
        out = loss(pred, batch, .3)
        for key in ['loss_point', 'loss_depth', 'loss_uv', 'loss_consistency']:
            self.assertAlmostEqual(float(out[key]), 0., places=6)
        pose[..., 7:] *= .8
        pose.requires_grad_()
        self.assertLess(float(loss(pred, batch, .09)['loss_uv']), 1e-8)
        loss(pred, batch, .1)['loss_uv'].backward()
        self.assertGreater(pose.grad[..., 7:].abs().sum(), 0)
        pred['depth'] = -torch.ones_like(pred['depth'], requires_grad=True)
        neg = loss(pred, batch, .5)
        self.assertTrue(neg['loss_objective'].isfinite())
        self.assertLess(torch.autograd.grad(neg['loss_depth'], pred['depth'])[0].max(), 0)
        batch['query_tracks'].zero_()
        self.assertEqual(loss(pred, batch, .5)['consistency_valid_count'], 0)


class TestDecoder(unittest.TestCase):
    def test_single_view_and_dense_chunking(self):
        torch.manual_seed(4)
        model = OmegaQueryXYZ.__new__(OmegaQueryXYZ)
        torch.nn.Module.__init__(model)
        model.query_head = QueryHead(torch.nn.LayerNorm(32), dim=32, ffn_dim=64, input_dim=32, layers=1)
        maps = [torch.randn(2, 3, 13, 32)] * 24
        memory = model.query_head.prepare(maps, 1, torch.randn(2, 3, 32), (3, 4))
        scene = dict(images=torch.rand(2, 3, 3, 5, 7), memory=memory, pose_enc=torch.rand(2, 3, 9),
                     extrinsics=torch.eye(3, 4).expand(2, 3, -1, -1))
        uv = pixel_grid(5, 7, 'cpu').expand(2, 3, -1, -1)
        full = model.decode_queries(scene, uv)
        view = model.decode_view(scene, 1, uv[:, 1])
        for key in full:
            torch.testing.assert_close(view[key], full[key][:, 1])
        chunked = model.predict_dense(scene, chunk_size=8)
        for key in ('depth', 'depth_conf'):
            self.assertFalse(chunked[key].requires_grad)
            torch.testing.assert_close(chunked[key].flatten(2, 3), full[key])

    def test_independence_and_gradients(self):
        torch.manual_seed(1)
        head = QueryHead(torch.nn.LayerNorm(32), dim=32, ffn_dim=64, input_dim=32, layers=2)
        features = [None] * 24
        for i in head.levels:
            features[i] = torch.randn(1, 2, 49, 32, requires_grad=True)
        img = torch.rand(2, 3, 24, 32)
        cam = torch.randn(1, 2, 32, requires_grad=True)
        memory = head.prepare(features, 1, cam, (6, 8))
        uv = torch.rand(2, 15, 2)
        xyz, _ = head(img, memory, uv)
        reordered = head(img, memory, uv[:, [3, 2, 1]])[0]
        torch.testing.assert_close(reordered, xyz[:, [3, 2, 1]], atol=1e-6, rtol=1e-5)
        xyz[0].sum().backward()
        for i in head.levels:
            self.assertEqual(features[i].grad[0, 1].abs().sum(), 0)
            self.assertGreater(features[i].grad[0, 0].abs().sum(), 0)
        self.assertGreater(cam.grad[0, 0].abs().sum(), 0)
        self.assertEqual(cam.grad[0, 1].abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
