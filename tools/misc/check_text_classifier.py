"""Run from the repo root with python -m tools.misc.check_text_classifier."""
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.structures import InstanceData

from igdet.text_contrastive_head import load_text_embeddings
from mmdet3d.registry import MODELS
from mmdet3d.structures import DepthInstance3DBoxes
from mmdet3d.utils import register_all_modules


def main():
    torch.manual_seed(42)
    register_all_modules()
    cfg = Config.fromfile('configs/igdet/igdet_scannet_qwen3_06b.py')
    head = MODELS.build(cfg.model.bbox_head)
    text = head.text_embeddings
    assert text.shape == (18, 1024) and not text.requires_grad
    torch.testing.assert_close(text.norm(dim=1), torch.ones(18))
    assert len({id(h.visual_proj.weight) for h in head.semcls_heads}) == 6
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'shuffled.pth'
        torch.save(dict(class_names=cfg.class_names[::-1], embeddings=text), path)
        try:
            load_text_embeddings(path, cfg.class_names, 1024)
        except ValueError as exc:
            assert 'class order' in str(exc)
        else:
            raise AssertionError('Shuffled labels must be rejected')

    x = [torch.randn(2, 512, 32, requires_grad=True) for _ in range(6)]
    centers = [torch.rand(2, 32, 3) for _ in x]
    preds = head(x, {}, centers, torch.ones(2, 32, 3))
    for layer, scores, features in zip(head.semcls_heads, preds['cls_preds'], x):
        assert scores.shape == (2, 18, 32)
        projection = layer.visual_proj(features.transpose(1, 2))
        cosine = torch.nn.functional.cosine_similarity(
            projection[:, None], text[None, :, None], dim=-1)
        torch.testing.assert_close(scores, cosine / 0.07 + layer.bias)
    # An empty scene and a scene with two instances of the same class.
    targets = [InstanceData(
        bboxes_3d=DepthInstance3DBoxes(torch.ones(n, 6), box_dim=6, with_yaw=False),
        labels_3d=torch.full((n,), 2, dtype=torch.long)) for n in (0, 2)]
    losses = head.loss_by_feat(
        preds['center_preds'], preds['size_preds'], preds['size_log_preds'],
        preds['cls_preds'], head.loss_layer_ids, targets, [{}, {}], [None, None])
    assert len(losses) == 24
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    for param in head.semcls_heads.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
    assert text.grad is None
    restored = MODELS.build(cfg.model.bbox_head)
    restored.text_embeddings.zero_()
    restored.load_state_dict(head.state_dict(), strict=True)
    torch.testing.assert_close(restored.text_embeddings, text)
    print('Passed text alignment, loss, gradient and checkpoint checks')


if __name__ == '__main__':
    main()
