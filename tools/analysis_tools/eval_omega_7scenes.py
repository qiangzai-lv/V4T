"""Evaluate Omega 1B on 5 disjoint groups per 7-Scenes test sequence."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'third_party/vggt-omega'
sys.path[:0] = [str(REPO / 'eval'), str(REPO)]
from metrics import crop_depth, depth_metrics, pose_errors, pose_metrics, resize_depth
from model import Predictor

DATA = ROOT / 'data/7Scenes'
WEIGHTS = ROOT / 'data/pretrain/vggt_omega_1b_512.pt'


def frames():
    rng = np.random.default_rng(42)
    sequences = json.loads((DATA / 'test_sequences.json').read_text())
    return {f'{seq}/group{j}': sorted(group.tolist())
            for seq, n in sorted(sequences.items())
            for j, group in enumerate(rng.choice(n, (5, 10), replace=False))}


def load_gt(paths):
    depth, cameras = [], []
    for p in paths:
        with Image.open(p.replace('.color.png', '.depth.png')) as image:
            mm = np.array(image)
        mm[mm == 65535] = 0
        depth.append(mm.astype(np.float32) / 1000)
        cameras.append(np.loadtxt(p.replace('.color.png', '.pose.txt')))
    depth = np.stack(depth)
    poses = np.linalg.inv(np.stack(cameras))
    if not np.isfinite(poses).all() or (depth > .1).sum((1, 2)).min() < 10:
        raise ValueError(paths)
    return depth, poses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='npu:2')
    parser.add_argument('--output', type=Path, default=ROOT / 'work_dirs/omega_7scenes_1b')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    groups = frames()
    frame_file = out / 'frames.json'
    if frame_file.exists() and json.loads(frame_file.read_text()) != groups:
        raise ValueError('Sampling changed; use a fresh output directory')
    frame_file.write_text(json.dumps(groups, indent=2))
    if not args.metrics_only:
        if args.device.startswith('npu'):
            import torch_npu
            torch.npu.set_device(args.device)
        predictor = Predictor(str(WEIGHTS), args.device)
        if args.device.startswith('npu'):
            predictor.model.autocast = False
            encoder = predictor.model.aggregator
            encoder.forward = torch.autocast('npu', dtype=torch.float16)(encoder.forward)
    results = {}
    for key, indices in groups.items():
        seq = key.rsplit('/', 1)[0]
        paths = [str(DATA / seq / f'frame-{i:06d}.color.png') for i in indices]
        gt, w2c = load_gt(paths)
        file = out / (key + '.npz')
        if args.metrics_only:
            with np.load(file) as data:
                pred, poses, crop = data['depth'], data['poses'], data['crop']
        else:
            pred, poses, crop = predictor.predict(paths)
            file.parent.mkdir(exist_ok=True, parents=True)
            np.savez(file, depth=pred, poses=poses, crop=crop)
        if pred.shape != (10, 384, 512) or not np.isfinite(pred).all():
            raise ValueError((key, pred.shape))
        gt = crop_depth(gt, crop)
        depth = depth_metrics(resize_depth(pred, gt.shape[-2:]), gt)
        rot, trans = pose_errors(poses, w2c)
        if not np.isfinite(rot + trans).all() or len(rot) != 45:
            raise ValueError(key)
        results[key] = dict(AbsRel=depth['AbsRel'], delta125=100*depth['delta125'],
                            **pose_metrics(rot, trans))
        print(key, results[key], flush=True)
        if args.smoke:
            print('GT checks', depth_metrics(gt, gt), pose_metrics(*pose_errors(w2c, w2c)))
            return

    def mean(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    def aggregate(level):
        names = sorted({'/'.join(k.split('/')[:level]) for k in results})
        return {s: mean([v for k, v in results.items() if k.startswith(s + '/')])
                for s in names}

    scenes = aggregate(1)
    report = dict(checkpoint=WEIGHTS.name, groups=results, sequences=aggregate(2),
                  scenes=scenes, sequence_mean=mean(list(results.values())),
                  scene_mean=mean(list(scenes.values())))
    (out / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report['sequence_mean'], report['scene_mean'])


if __name__ == '__main__':
    main()
