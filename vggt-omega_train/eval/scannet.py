"""Fixed ScanNet validation, with equal scene weights and disjoint 10-frame groups."""
import csv
import json
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from eval.metrics import depth_metrics, pose_errors, pose_metrics, resize_depth
from train_utils.checkpoint import robust_torch_save
from train_utils.general import get_amp_type
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera


def val_groups(root, scenes, groups, seed):
    with (root / 'scannet_infos_val_mvod.pkl').open('rb') as f:
        scans = {Path(x['img_paths'][0]).parent.name: x['img_paths']
                 for x in pickle.load(f)['data_list']}
    rooms = {}
    for scan in sorted(scans):
        rooms.setdefault(scan.split('_')[0], []).append(scan)
    rng = np.random.default_rng(seed)
    selected = (sorted(scans) if scenes is None else
                sorted(rooms[r][0] for r in rng.choice(sorted(rooms), scenes, replace=False)))
    result = {}
    for scene in selected:
        paths = scans[scene]
        # Each scene keeps the same frames in the small and full validation runs.
        random = np.random.default_rng([seed, *map(int, scene[5:].split('_'))])
        for j, idx in enumerate(random.choice(len(paths), (groups, 10), replace=False)):
            result[f'{scene}/group{j}'] = sorted(paths[i] for i in idx)
    return result


def group_depth(pred, gt):
    valid = (gt > .1) & (gt < 100)
    if (valid.sum((1, 2)) < 10).any() or not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError('Invalid validation depth')
    ratios = gt / np.maximum(pred, 1e-8)
    scales = [np.median(r[m]) for r, m in zip(ratios, valid)]
    scale = np.median(ratios[valid])
    errors = [np.mean(np.abs(p[m] * scale / g[m] - 1)) for p, g, m in zip(pred, gt, valid)]
    return float(np.mean(errors)), float(np.std(np.log(scales)))


@torch.no_grad()
def evaluate_group(model, paths, device, dtype):
    images = load_and_preprocess_images([str(p) for p in paths], mode='max_size',
                                        image_resolution=512, patch_size=16)
    with torch.autocast(device.type, dtype=dtype):
        pred = model(images.to(device))
    poses, _ = encoding_to_camera(pred['pose_enc'], images.shape[-2:])
    shift = float((paths[0].parent / 'depth/depth_shift.txt').read_text())
    gt = []
    for p in paths:
        with Image.open(p.parent / 'depth' / (p.stem + '.png')) as im:
            gt.append(np.array(im, dtype=np.float32))
    gt = np.stack(gt)
    gt[gt == 65535] = 0
    gt /= shift
    raw = pred['depth'][0, ..., 0].float().cpu().numpy()
    extra = {}
    if hasattr(model, 'query_head'):
        if not np.isfinite(raw).all():
            raise ValueError('Non-finite query depth')
        extra['NonPositivePct'] = 100 * float((raw <= 0).mean())
        # Keep every pixel in the metric, including failed (behind-camera) queries.
        raw = np.maximum(raw, 1e-6)
    depth = resize_depth(raw, gt.shape[-2:])
    shared, drift = group_depth(depth, gt)
    metrics = depth_metrics(depth, gt)
    w2c = np.linalg.inv(np.stack([np.loadtxt(p.with_suffix('.txt')) for p in paths]))
    rot, trans = pose_errors(poses[0].float().cpu().numpy(), w2c)
    if not np.isfinite(rot + trans).all():
        raise ValueError(paths)
    return dict(AbsRel=metrics['AbsRel'], delta125=100 * metrics['delta125'],
                **pose_metrics(rot, trans), GroupAbsRel=shared, ScaleDrift=drift, **extra)


def record(out, model, step, metrics):
    path = out / 'metrics.csv'
    rows = []
    if path.exists():
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if int(r['step']) < step]
    if step > 0:
        candidates = [r for r in rows if int(r['step']) > 0]
        for name, key, sign in [('geometry', 'GroupAbsRel', 1), ('depth', 'AbsRel', 1),
                                ('pose', 'AUC@3', -1)]:
            if all(sign * metrics[key] < sign * float(r[key]) for r in candidates):
                state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
                robust_torch_save({'step': step, 'metrics': metrics, 'trainable': state,
                                   'ft_config': model.ft_config},
                                  str(out.parent / f'best_{name}.pt'))
    with path.with_suffix('.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', *metrics])
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(dict(step=step, **metrics))
    path.with_suffix('.tmp').replace(path)


def validate(trainer):
    root = Path(trainer.data_conf.scannet.scannet.data_root)
    out = Path(trainer.checkpoint_conf.save_dir).parent / 'validation'
    groups = val_groups(root, **trainer.validation)
    manifest = out / 'frames.json'
    if manifest.exists() and json.loads(manifest.read_text()) != groups:
        raise ValueError('Validation frames changed. Use a new exp_name.')
    model = trainer.model.module
    model.eval()
    dtype = get_amp_type(trainer.optim_conf.amp.amp_dtype)
    keys = ['AbsRel', 'delta125', 'AUC@3', 'AUC@30', 'GroupAbsRel', 'ScaleDrift']
    if hasattr(model, 'query_head'):
        keys.append('NonPositivePct')
    values = np.zeros((len(groups), len(keys)), dtype=np.float32)
    for i, paths in enumerate(groups.values()):
        if i % dist.get_world_size() == trainer.rank:
            result = evaluate_group(model, [root / p for p in paths], trainer.device, dtype)
            values[i] = [result[k] for k in keys]
    scores = torch.from_numpy(values).to(trainer.device)
    dist.all_reduce(scores)
    step = trainer.steps['train']
    if trainer.rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            manifest.with_suffix('.tmp').write_text(json.dumps(groups, indent=2))
            manifest.with_suffix('.tmp').replace(manifest)
        values = scores.cpu().numpy()
        metrics = dict(zip(keys, map(float, values.mean(0))))
        if not np.isfinite(values).all():
            raise ValueError('Invalid validation scores')
        logging.info('Val step %s: %s', step, metrics)
        trainer.tb_writer.log_dict({f'Val/{k}': v for k, v in metrics.items()}, step)
        record(out, model, step, metrics)
        (out / f'groups_{step}.json').write_text(json.dumps(dict(zip(groups, values.tolist()))))
    dist.barrier()
    trainer.model.train()


def main():
    """Evaluate a merged checkpoint on Val-312 or a recorded ScanNet manifest."""
    import argparse
    from vggt_omega.models import VGGTOmega

    parser = argparse.ArgumentParser()
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, default=Path('../../data/ScanNet_processed_v2'))
    parser.add_argument('--frames', type=Path)
    parser.add_argument('--query-xyz', action='store_true',
                        help='Load a trusted Query XYZ best or full training checkpoint')
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--amp', choices=['float16', 'bfloat16'], default='float16')
    args = parser.parse_args()
    if args.device.startswith('npu'):
        cards = os.getenv('ASCEND_RT_VISIBLE_DEVICES', '').split(',')
        if not all(c in {'1', '3', '4', '5', '6', '7'} for c in cards):
            parser.error('Set ASCEND_RT_VISIBLE_DEVICES to available cards excluding 0 and 2')
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    groups = (json.loads(args.frames.read_text()) if args.frames
              else val_groups(args.root, None, 3, 42))
    if args.query_xyz:
        from train_utils.query_model import load_query_checkpoint
        model = load_query_checkpoint(args.weights)
    else:
        with torch.device('meta'):
            model = VGGTOmega(autocast=False)
        model.load_state_dict(torch.load(args.weights, weights_only=True, map_location='cpu'),
                              strict=True, assign=True)
    device = torch.device(args.device)
    model.to(device).eval()
    results = {}
    for key, paths in groups.items():
        if len(paths) != 10:
            raise ValueError(f'Expected 10 views for {key}')
        results[key] = evaluate_group(model, [args.root / p for p in paths],
                                      device, get_amp_type(args.amp))
        print(key, results[key], flush=True)
    averages = {k: float(np.mean([r[k] for r in results.values()]))
                for k in next(iter(results.values()))}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(weights=str(args.weights), amp=args.amp,
                                           metrics=averages, frames=groups, groups=results),
                                      indent=2, allow_nan=False))
    print(averages)


if __name__ == '__main__':
    main()
