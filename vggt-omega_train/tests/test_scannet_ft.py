"""Run from training/ with ../ and training/ on PYTHONPATH."""
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data.datasets.scannet import resize_rgb, sample_indices
from eval.scannet import group_depth, record
from scripts.export_lora import restore
from launch import load_config
from train_utils.lora import LoRALinear, inject, merged_state_dict, warmup_cosine
from vggt_omega.models import VGGTOmega
from vggt_omega.models.layers.attention import LinearKMaskedBias


class TestScanNet(unittest.TestCase):
    def test_sampling_and_intrinsics(self):
        random.seed(42)
        for n in range(4, 17):
            idx = sample_indices(326, n)
            self.assertEqual(len(set(idx)), n)
            self.assertTrue(0 <= min(idx) <= max(idx) < 326)
        k = np.array([[600., 0, 639.5], [0, 600., 479.5], [0, 0, 1]])
        image = np.zeros((960, 1280, 3), np.uint8)
        out, intr = resize_rgb(image, k, (480, 640))
        np.testing.assert_allclose(intr, [[300, 0, 319.5], [0, 300, 239.5], [0, 0, 1]])
        np.testing.assert_array_equal(resize_rgb(out, intr, out.shape[:2])[1], intr)

    def test_group_scale(self):
        d = np.ones((2, 8, 8))
        np.testing.assert_allclose(group_depth(d * 2, d), (0, 0))
        self.assertGreater(min(group_depth(d * np.array([2, 3])[:, None, None], d)), 0)

    def test_adapters(self):
        layer = LinearKMaskedBias(16, 48)
        layer.requires_grad_(False)
        lora = LoRALinear(layer, 8, 16, 0)
        x = torch.randn(4, 16)
        torch.testing.assert_close(layer(x), lora(x))
        optimizer = torch.optim.SGD(lora.parameters(), lr=.01)
        for _ in range(2):
            optimizer.zero_grad()
            lora(x).square().mean().backward()
            optimizer.step()
        self.assertIsNone(layer.weight.grad)
        for branch in [lora.lora_a, lora.lora_b]:
            self.assertGreater(branch.weight.grad.norm().item(), 0)
        plain = nn.Sequential(LinearKMaskedBias(16, 48))
        plain.load_state_dict(merged_state_dict(nn.Sequential(lora)), strict=True)
        torch.testing.assert_close(plain(x), lora(x))

    def test_best_checkpoint(self):
        model = nn.Linear(3, 2)
        model.bias.requires_grad_(False)
        model.ft_config = {'lora': {'rank': 4, 'alpha': 31}}
        scores = {'GroupAbsRel': .1, 'AbsRel': .08, 'AUC@3': 20.}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'validation'
            out.mkdir()
            record(out, model, 0, scores)
            best = out.parent / 'best_geometry.pt'
            self.assertFalse(best.exists())
            record(out, model, 1, scores)
            record(out, model, 2, dict(scores, GroupAbsRel=.2))
            data = torch.load(best, weights_only=True)
            self.assertEqual(data['step'], 1)
            self.assertEqual(data['ft_config'], model.ft_config)
            self.assertEqual(set(data['trainable']), {'weight'})
            restore(model, data)
            with self.assertRaises(ValueError):
                restore(model, {'trainable': {}})

    def test_training_config(self):
        cfg = load_config('scannet_lora_ft')
        self.assertEqual(list(cfg.data.train.dataset.dataset_configs), ['scannet'])
        with torch.device('meta'):
            model = VGGTOmega()
            inject(model.aggregator, **cfg.model.lora)
        self.assertEqual(sum(isinstance(m, LoRALinear) for m in model.modules()), 32)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 236682281)
        for k, p in model.named_parameters():
            self.assertEqual(p.requires_grad, '.lora_' in k or k.startswith(('camera_head.', 'dense_head.')))
        sched = warmup_cosine(1e-4)
        self.assertAlmostEqual(sched(0), 1e-6)
        self.assertAlmostEqual(sched(.05), 1e-4)


if __name__ == '__main__':
    unittest.main()
