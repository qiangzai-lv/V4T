"""Merge an Omega training checkpoint for strict V4T / Omega inference loading."""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'training')]
from train_utils.checkpoint import robust_torch_save
from train_utils.lora import build_model, merged_state_dict
from vggt_omega.models import VGGTOmega


def restore(model, checkpoint):
    if 'trainable' in checkpoint:
        weights = checkpoint['trainable']
        expected = {k for k, v in model.named_parameters() if v.requires_grad}
        if expected != set(weights):
            raise ValueError(f'Unexpected or missing weights: {set(weights) ^ expected}')
        model.load_state_dict(weights, strict=False)
    else:
        model.load_state_dict(checkpoint['model'], strict=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source, dest = args.checkpoint.resolve(), args.output.resolve()
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    cfg = checkpoint['ft_config']
    if dest in (source, Path(cfg['weights']).resolve()):
        parser.error('Choose a separate destination for the merged weights')
    model = build_model(**cfg)
    restore(model, checkpoint)
    del checkpoint
    state = merged_state_dict(model)
    with torch.device('meta'):
        plain = VGGTOmega()
    plain.load_state_dict(state, strict=True, assign=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    robust_torch_save(state, str(dest))
    print(f'Merged {len(state)} tensors into {dest}')


if __name__ == '__main__':
    main()
