"""Run one real ScanNet batch through separate and joint backward passes."""

import argparse
import random
import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.optim import build_optim_wrapper
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS, DATASETS


def check_checkpoint(path):
    from mmengine.runner import Runner
    from train_utils.query_model import load_query_checkpoint

    cfg = Config.fromfile('configs/igdet/igdet_scannet_joint.py')
    cfg.work_dir = 'work_dirs/joint_val_smoke'
    # These three scans jointly cover all 18 classes. IndoorMetric divides
    # by zero if a predicted class has no GT anywhere in the validation set.
    cfg.val_dataloader.dataset.indices = [160, 4, 0]
    cfg.val_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.custom_hooks[0].update(scenes=1, groups=1)
    cfg.load_from = path
    # Standalone val has no before_train hook to initialize checkpoint writing.
    cfg.default_hooks.checkpoint = None
    runner = Runner.from_cfg(cfg)
    omega = load_query_checkpoint(path)
    scores = runner.val()
    for key in ('mAP_0.25', 'mAP_0.50', 'recon/AbsRel', 'recon/AUC@30'):
        assert np.isfinite(scores[key]), key
        print('validated', key, scores[key])
    for name, param in runner.model.vggt_encoder.named_parameters():
        if param.requires_grad:
            torch.testing.assert_close(param.cpu(), omega.get_parameter(name), rtol=0, atol=0)
    print('checkpoint reload parity passed')


def run(args):
    cfg = Config.fromfile('configs/igdet/igdet_scannet_joint.py')
    init_default_scope('mmdet3d')
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    data = cfg.train_dataloader.dataset
    data.pipeline[1].n_images = args.views
    data.pipeline[1].size = (args.width, args.width * 3 // 4)
    ds = DATASETS.build(data)
    sample = ds[args.index]
    print('sample', sample['inputs']['img'].shape, sample['data_samples'].recon.ids)
    model = MODELS.build(cfg.model).to(args.device).train()
    print('model ready', sum(p.numel() for p in model.parameters() if p.requires_grad))
    optim = build_optim_wrapper(model, cfg.optim_wrapper)
    batch = model.data_preprocessor(pseudo_collate([sample]), training=True)

    def loss():
        return model.loss(batch['inputs'], batch['data_samples'])

    metrics = loss()
    print('initial', {k: v.item() for k, v in metrics.items()})
    groups = dict(
        lora='vggt_encoder.aggregator.',
        decoder='vggt_encoder.query_head.layers.',
        projection='vggt_encoder.query_head.projections.',
        camera='vggt_encoder.camera_head.',
        xyz='vggt_encoder.query_head.xyz.',
        detection='bbox_head.',
        self_attn='self_attn.',
    )
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]

    def norm(prefix):
        values = [
            p.grad.detach().float().norm()
            for name, p in named
            if name.startswith(prefix) and p.grad is not None
        ]
        return torch.stack(values).norm().item() if values else 0.0

    def report(key):
        norms = {group: norm(prefix) for group, prefix in groups.items()}
        print('grad', key, norms)
        for group, value in norms.items():
            isolated = (key == 'det' and group in ('camera', 'xyz')) or (
                key == 'recon' and group in ('detection', 'self_attn')
            )
            assert np.isfinite(value) and (value == 0 if isolated else value > 0), (key, group, value)

    shared = {}
    for task in ('det', 'recon'):
        optim.zero_grad()
        metrics['loss_' + task].backward(retain_graph=True)
        report(task)
        for group in ('lora', 'decoder', 'projection'):
            grad = torch.cat(
                [
                    p.grad.detach().flatten()
                    for name, p in named
                    if name.startswith(groups[group]) and p.grad is not None
                ]
            )
            if task == 'det':
                shared[group] = grad
            else:
                cosine = torch.nn.functional.cosine_similarity(shared[group], grad, dim=0)
                print('gradient cosine', group, cosine.item())
    del shared, grad
    optim.zero_grad()
    for step in range(args.steps):
        if step:
            metrics = loss()
        total, _ = model.parse_losses(metrics)
        torch.testing.assert_close(total, metrics['loss_det'] + metrics['loss_recon'])
        total.backward()
        if step == 0:
            report('joint')
            unused = [name for name, p in named if p.grad is None]
            print('unused', unused)
            assert not unused
        before_clip = torch.nn.utils.get_total_norm(
            [p.grad for _, p in named if p.grad is not None], error_if_nonfinite=True
        )
        print(
            'step',
            step,
            *(
                round(metrics[k].item(), 5)
                for k in (
                    'loss_det',
                    'loss_recon',
                    'rec_abs_rel',
                    'rec_d1',
                    'rec_camera',
                    'rec_consistency_valid_count',
                )
            ),
            'norm',
            before_clip.item()
        )
        optim.step()
        optim.zero_grad()
    with torch.no_grad():
        model.progress = 0.2
        model.eval()
        scene = model.encode_scene(batch['inputs'])
        rec = model.reconstruct(scene, batch['inputs'], batch['data_samples'])
        assert torch.isfinite(rec['loss_objective'])
        print('predicted focal eval', rec['loss_objective'].item(), rec['abs_rel'].item())
        del scene
        predictions = model.predict(batch['inputs'], batch['data_samples'])
        print('detection boxes', len(predictions[0].pred_instances_3d))
    if args.device == 'npu':
        print('peak GB', torch.npu.max_memory_allocated() / 1e9)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='npu')
    parser.add_argument('--views', type=int, default=40)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--checkpoint', help='Validate a trusted joint checkpoint instead of fitting')
    args = parser.parse_args()
    if args.checkpoint:
        check_checkpoint(args.checkpoint)
    else:
        run(args)
