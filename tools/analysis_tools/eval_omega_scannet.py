"""ScanNet Test-50: Omega depth and relative pose, 5 disjoint 10-view groups."""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/ScanNet_processed_v2'
WEIGHTS = ROOT / 'data/pretrain/vggt_omega_1b_512.pt'
REPO = ROOT / 'third_party/vggt-omega'
sys.path[:0] = [str(REPO / 'eval'), str(REPO)]
from metrics import crop_depth, depth_metrics, pose_errors, pose_metrics, resize_depth
from model import Predictor


def sample():
    with (DATA / 'scannet_infos_test_mvod.pkl').open('rb') as f:
        scans = {Path(s['img_paths'][0]).parent.name: s['img_paths']
                 for s in pickle.load(f)['data_list']}
    iggt = {p.name for p in (ROOT / 'data/IGGT_Benchmark/processed_scannet_eval').glob('scene*')}
    if len(scans) != 100 or len(iggt) != 10 or not iggt <= scans.keys():
        raise ValueError('Expected 100 Test scans including all 10 IGGT scenes')
    extra = np.random.default_rng(42).choice(sorted(scans.keys() - iggt), 40, replace=False)
    selected = iggt.union(extra.tolist())
    rng = np.random.default_rng(42)
    groups = {}
    for scene, paths in sorted(scans.items()):
        # Draw for every scene to preserve the earlier Test-100 audit samples.
        indices = rng.choice(len(paths), (5, 10), replace=False)
        if scene in selected:
            for j, group in enumerate(indices):
                groups[f'{scene}/group{j}'] = sorted(paths[i] for i in group)
    return groups, iggt


def predict(device):
    if device.startswith('npu'):
        import torch_npu
        torch.npu.set_device(device)
    predictor = Predictor(str(WEIGHTS), device)
    if device.startswith('npu'):
        predictor.model.autocast = False
        encoder = predictor.model.aggregator
        encoder.forward = torch.autocast('npu', dtype=torch.float16)(encoder.forward)
    return predictor


def load_gt(paths):
    scale = float((paths[0].parent / 'depth/depth_shift.txt').read_text())
    depths, cameras = [], []
    for p in paths:
        with Image.open(p.parent / 'depth' / (p.stem + '.png')) as im:
            depth = np.array(im, dtype=np.float32)
        depth[depth == 65535] = 0
        depths.append(depth / scale)
        cameras.append(np.loadtxt(p.with_suffix('.txt')))
    return np.stack(depths), np.linalg.inv(np.stack(cameras))


def evaluate(paths, file):
    target, w2c = load_gt(paths)
    with np.load(file) as data:
        pred, poses, crop = data['depth'], data['poses'], data['crop']
        if data['frames'].tolist() != [p.stem for p in paths]:
            raise ValueError(f'Frame mismatch: {file}')
    target = crop_depth(target, crop)
    if pred.shape != (10, 384, 512) or not np.isfinite(pred).all():
        raise ValueError(file)
    if ((target > .1) & (target < 100)).sum((1, 2)).min() < 10:
        raise ValueError(f'Invalid GT: {file}')
    depth = depth_metrics(resize_depth(pred, target.shape[-2:]), target)
    rot, trans = pose_errors(poses, w2c)
    if len(rot) != 45 or not np.isfinite(rot + trans).all():
        raise ValueError(file)
    return dict(AbsRel=depth['AbsRel'], delta125=100 * depth['delta125'],
                **pose_metrics(rot, trans))


def summarize(out, groups, iggt):
    def mean(rows):
        return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}

    results = {key: json.loads((out / (key + '.json')).read_text()) for key in groups}
    names = sorted({key.split('/')[0] for key in groups})
    scenes = {s: mean([results[f'{s}/group{j}'] for j in range(5)]) for s in names}
    rounds = {j: mean([results[f'{s}/group{j}'] for s in names]) for j in range(5)}
    summary = {
        'all50': mean(list(scenes.values())),
        'iggt10_resampled': mean([v for s, v in scenes.items() if s in iggt]),
        'extra40': mean([v for s, v in scenes.items() if s not in iggt]),
    }
    for label, table in [('groups', results), ('scenes', scenes), ('rounds', rounds),
                         ('summary', summary)]:
        with (out / f'{label}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([label, 'subset', *summary['all50']])
            for key, row in table.items():
                subset = ''
                if label in ('groups', 'scenes'):
                    subset = 'iggt10_resampled' if key.split('/')[0] in iggt else 'extra40'
                writer.writerow([key, subset, *(row[k] for k in summary['all50'])])
    report = dict(checkpoint=WEIGHTS.name, seed=42, iggt_scenes=sorted(iggt),
                  frames=sum(map(len, groups.values())), pose_pairs=len(groups) * 45,
                  summary=summary, scenes=scenes, rounds=rounds, groups=results)
    (out / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--output', type=Path, default=ROOT / 'work_dirs/omega_scannet50_1b')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--summarize', action='store_true',
                        help='Merge all completed shards without running inference')
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error('Invalid shard')
    groups, iggt = sample()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    manifest = out / 'frames.json'
    if manifest.exists() and json.loads(manifest.read_text()) != groups:
        raise ValueError('Sampling changed; use a new output directory')
    if args.summarize:
        if not manifest.exists():
            raise FileNotFoundError(manifest)
        summarize(out, groups, iggt)
        return
    if args.shard == 0:
        tmp = manifest.with_suffix('.tmp')
        tmp.write_text(json.dumps(groups, indent=2))
        tmp.replace(manifest)
    model = None
    for i, (key, frames) in enumerate(groups.items()):
        if (i // 5) % args.num_shards != args.shard:
            continue
        file = out / (key + '.npz')
        paths = [DATA / p for p in frames]
        if not (args.resume and file.exists()):
            if model is None:
                model = predict(args.device)
            depth, poses, crop = model.predict(list(map(str, paths)))
            file.parent.mkdir(exist_ok=True, parents=True)
            tmp = file.with_suffix('.tmp.npz')
            np.savez(tmp, depth=depth, poses=poses, crop=crop, frames=[p.stem for p in paths])
            tmp.replace(file)
        result = evaluate(paths, file)
        file.with_suffix('.json').write_text(json.dumps(result, allow_nan=False))
        print(key, result, flush=True)
    if args.num_shards == 1:
        summarize(out, groups, iggt)


if __name__ == '__main__':
    main()
