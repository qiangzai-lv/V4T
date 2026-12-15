"""NPU latency, peak live tensor memory and sparse/dense agreement on a fixed ScanNet group."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import time

import torch

from train_utils.query_model import load_query_checkpoint
from vggt_omega.models.omega_query import pixel_grid
from vggt_omega.utils.load_fn import load_and_preprocess_images


def profile(name, fn, repeat):
    result = fn()
    torch.npu.synchronize()
    del result
    times = []
    torch.npu.reset_peak_memory_stats()
    for _ in range(repeat):
        torch.npu.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.npu.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        del result
    print(json.dumps(dict(stage=name, ms=times, median_ms=median(times),
                          peak_GiB=torch.npu.max_memory_allocated() / 2**30)), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('frames', type=Path)
    parser.add_argument('--root', type=Path, default=Path('../../data/ScanNet_processed_v2'))
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if os.getenv('ASCEND_RT_VISIBLE_DEVICES') not in {'1', '3', '4', '5', '6', '7'}:
        parser.error('Choose one available NPU excluding 0 and 2')
    import torch_npu  # noqa: F401
    torch.npu.set_device(0)
    key, paths = next(iter(json.loads(args.frames.read_text()).items()))
    images = load_and_preprocess_images([str(args.root / p) for p in paths],
                                        mode='max_size', image_resolution=512, patch_size=16).to('npu:0')
    model = load_query_checkpoint(args.checkpoint).eval().to('npu:0')
    print(key, images.shape, 'parameters', sum(p.numel() for p in model.parameters()), flush=True)
    h, w = images.shape[-2:]
    grid = pixel_grid(h, w, images.device)
    indices = torch.randperm(h * w, generator=torch.Generator().manual_seed(42))[:512].to(images.device)
    uv = grid.index_select(2, indices).expand(1, len(paths), -1, -1)
    with torch.autocast('npu', dtype=torch.bfloat16):
        profile('encode_with_camera_and_memory', lambda: model.encode(images), args.repeat)
        scene = model.encode(images)
        profile('sparse_512_per_view', lambda: model.decode_queries(scene, uv), args.repeat)
        sparse = model.decode_queries(scene, uv)
        single = model.decode_view(scene, 0, uv[:, 0])
        torch.testing.assert_close(single['world_points'], sparse['world_points'][:, 0],
                                   atol=0.005, rtol=0.005)
        profile('dense_all_pixels', lambda: model.predict_dense(scene), args.repeat)
        dense = model.predict_dense(scene)
        for k in ('depth', 'depth_conf'):
            selected = dense[k].flatten(2, 3).index_select(2, indices)
            err = (selected - sparse[k]).abs()
            print(k, 'max_abs', err.max().item(), 'mean_abs', err.mean().item(), flush=True)
            torch.testing.assert_close(selected, sparse[k], atol=0.005, rtol=0.005)
        print('raw nonpositive %', (dense['depth'] <= 0).float().mean().item() * 100)


if __name__ == '__main__':
    main()
