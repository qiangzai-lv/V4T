"""Evaluate VGGT or VGGT-Omega depth with the IGGT ScanNet demo protocol.

Run from the repository root with
python -m tools.analysis_tools.eval_iggt_scannet --device npu:0
"""
import argparse
import csv
import inspect
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from third_party.IGGT_official.iggt.metrics import SceneEvaluator


# Official processed_scannet_eval at a50c50a. Check for incomplete downloads.
SCENES = {'scene0707_00': 9, 'scene0708_00': 12, 'scene0709_00': 11,
          'scene0710_00': 11, 'scene0711_00': 8, 'scene0713_00': 12,
          'scene0719_00': 12, 'scene0720_00': 12, 'scene0721_00': 11,
          'scene0740_00': 9}
METRICS = ('absrel', 'inliers103')


def scene_paths(scene):
    images = sorted((scene / 'images').glob('*.jpg'))
    ids = [p.stem for p in images]
    if len(ids) != SCENES[scene.name]:
        raise ValueError(f'Unexpected image count in {scene}: {len(ids)}')
    for folder, pattern in [('gt_depth', '*.png'), ('gt_cam', '*.npz')]:
        if sorted(p.stem for p in (scene / folder).glob(pattern)) != ids:
            raise ValueError(f'Frame mismatch in {scene / folder}')
    return images


def load_image(path, size=(504, 336)):
    # IGGT load_fn.py, mode=resize, without a torchvision dependency.
    with Image.open(path) as image:
        rgb = image.convert('RGB').resize(size, Image.Resampling.BICUBIC)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)


def load_depth(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError(f'Expected uint16 depth in {path}')
    depth = raw.astype(np.float32) / 1000
    # demo.py: threshold_depth_map(max_percentile=99, min_percentile=-1)
    cutoff = np.nanpercentile(depth, 99)
    if cutoff > 0:
        depth[depth > cutoff] = 0
    if not depth.any():
        raise ValueError(f'No valid depth in {path}')
    return depth


# ScanNet benchmark source images are all 640x480. Only 576x384 is
# intentionally stretched; the remaining sizes use the upstream loader.
SWEEP = {
    'max_size_512': ('max_size', 512, (512, 384)),
    'balanced_512': ('balanced', 512, (592, 448)),
    'max_size_320': ('max_size', 320, (320, 240)),
    'fixed_576x384': ('fixed', None, (576, 384)),
    'max_size_576': ('max_size', 576, (576, 432)),
    'max_size_640': ('max_size', 640, (640, 480)),
}


def sweep_images(paths, setting):
    from vggt_omega.utils.load_fn import load_and_preprocess_images

    mode, resolution, size = SWEEP[setting]
    if mode == 'fixed':
        return torch.stack([load_image(p, size) for p in paths])
    images = load_and_preprocess_images(
        paths, mode=mode, image_resolution=resolution, patch_size=16)
    if tuple(images.shape[-2:]) != size[::-1]:
        raise ValueError(f'Unexpected {setting} batch shape {images.shape}')
    return images


@torch.inference_mode()
def predict(model, paths, device, pad_width, *, vggt=False, setting=None):
    if setting:
        images = sweep_images(paths, setting)
    else:
        images = torch.stack([load_image(p) for p in paths])
    # For Omega, direct IGGT input gives 31 complete 16px patches (496 columns).
    # The optional padded run retains the right edge without stretching it.
    if pad_width:
        images = F.pad(images, (4, 4, 0, 0), mode='replicate')
    images = images.to(device)
    if vggt:
        # VGGT.forward disables only CUDA autocast for its heads. Keep the
        # depth head in FP32 also on Ascend and skip the unused output heads.
        images = images.unsqueeze(0)
        with torch.autocast(images.device.type, dtype=torch.float16,
                            enabled=images.device.type != 'cpu'):
            tokens, start = model.aggregator(images)
        depth, _ = model.depth_head(tokens, images=images, patch_start_idx=start)
    else:
        depth = model(images)['depth']
    depth = depth[0, :, :, :, 0].cpu().numpy()
    if pad_width:
        depth = depth[:, :, 4:-4]
    expected = (len(paths), 336, 504 if vggt or pad_width else 496)
    if setting:
        expected = (len(paths), *images.shape[-2:])
    if depth.shape != expected or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError(f'Invalid prediction for {paths[0]} with shape {depth.shape}')
    return depth


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default='data/IGGT_Benchmark/processed_scannet_eval')
    parser.add_argument('--model', choices=['omega', 'omega-official', 'vggt'], default='omega')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--save-depth', action='store_true')
    parser.add_argument('--pad-width', action='store_true',
                        help='Pad to 512 before inference and crop back to 504')
    parser.add_argument('--resolution-sweep', action='store_true',
                        help='Run the official Omega ScanNet resolution comparison')
    args = parser.parse_args()
    if args.resolution_sweep and (args.model != 'omega-official' or args.pad_width):
        parser.error('Resolution sweep requires --model omega-official without padding')
    vggt = args.model == 'vggt'
    if vggt and args.pad_width:
        parser.error('--pad-width is only for Omega. VGGT uses 14-pixel patches.')
    if args.weights is None:
        args.weights = Path('data/pretrain') / (
            'VGGT-1B/model.pt' if vggt else 'vggt_omega_1b_512.pt')
    if args.output is None:
        variant = {'omega': 'omega_512', 'omega-official': 'omega_official_512',
                   'vggt': 'vggt_1b'}[args.model]
        if args.pad_width:
            variant += '_pad'
        args.output = Path('work_dirs') / ('iggt_scannet_' + variant)
    if args.device.startswith('npu'):
        import torch_npu  # noqa: F401
        torch.npu.set_device(args.device)
    inputs = {name: scene_paths(args.root / name) for name in SCENES}
    if vggt:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'third_party/vggt'))
        from vggt.models.vggt import VGGT
        model = VGGT()
    else:
        root = Path(__file__).resolve().parents[2]
        if args.model == 'omega-official':
            root = root / 'third_party/vggt-omega'
        sys.path.insert(0, str(root))
        from vggt_omega.models import VGGTOmega
        source = Path(inspect.getfile(VGGTOmega)).resolve()
        if source != (root / 'vggt_omega/models/vggt_omega.py').resolve():
            raise RuntimeError(f'Unexpected VGGT-Omega implementation: {source}')
        print(f'Using {source}', flush=True)
        if args.model == 'omega-official' and not args.device.startswith('cuda'):
            # Official forward hardcodes CUDA AMP. Match the local precision
            # policy on Ascend while preserving the official forward and heads.
            model = VGGTOmega(autocast=False)
            if args.device.startswith('npu'):
                model.aggregator.forward = torch.autocast(
                    'npu', dtype=torch.float16)(model.aggregator.forward)
        else:
            model = VGGTOmega()
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True))
    model.to(args.device).eval()
    evaluator = SceneEvaluator(depth_alignment='median', depth_clip_range=(0.1, 100.0))
    if args.resolution_sweep:
        for setting in SWEEP:
            evaluate(args, model, inputs, evaluator, args.output / setting, setting)
    else:
        evaluate(args, model, inputs, evaluator, args.output)


def evaluate(args, model, inputs, evaluator, output, setting=None):
    output.mkdir(parents=True, exist_ok=True)
    print(f'Evaluating {output}', flush=True)
    scenes, frames = [], []
    for name, paths in inputs.items():
        prediction = predict(model, paths, args.device, args.pad_width,
                             vggt=args.model == 'vggt', setting=setting)
        gt = np.stack([load_depth(args.root / name / 'gt_depth' / f'{p.stem}.png')
                       for p in paths])
        result = evaluator.evaluate_scene({'gt_depth': gt}, {'depth': prediction})
        for path, scores in zip(paths, result['depth_metrics']['per_frame']):
            if not all(np.isfinite(scores[k]) for k in METRICS):
                raise ValueError(f'Invalid depth metrics for {path}')
            keys = (*METRICS, 'scaling_factor', 'valid_pixels')
            frames.append(dict(scene=name, frame=path.stem,
                               **{k: scores[k] for k in keys}))
        row = dict(scene=name, frames=len(paths),
                   **{k: float(result['summary']['depth'][k]) for k in METRICS})
        print(row, flush=True)
        scenes.append(row)
        if args.save_depth:
            np.save(output / f'{name}.npy', prediction)
    summary = dict(model=args.model, weights=str(args.weights), device=args.device, scenes=len(scenes),
                   frames=len(frames), pad_width=args.pad_width,
                   scene_mean=average(scenes), frame_mean=average(frames))
    if setting:
        mode, resolution, size = SWEEP[setting]
        summary.update(mode=mode, image_resolution=resolution, size_wh=size,
                       tokens_per_view=(size[0] // 16) * (size[1] // 16))
    write_csv(output / 'scenes.csv', scenes)
    write_csv(output / 'frames.csv', frames)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(summary)


if __name__ == '__main__':
    main()
