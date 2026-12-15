"""Initialize from a trusted, full Omega ScanNet checkpoint (including its LoRA)."""
from pathlib import Path

import torch

from train_utils.lora import inject
from vggt_omega.models import VGGTOmega
from vggt_omega.models.omega_query import OmegaQueryXYZ


def build_query_model(weights, lora, decoder, chunk_size=4096, **kwargs):
    weights = Path(weights).resolve()
    lora = dict(lora, block_indices=list(lora['block_indices']))
    with torch.device('meta'):
        dense = VGGTOmega(**kwargs)
        inject(dense.aggregator, **lora)
    # Full local training snapshots contain OmegaConf objects in the optimizer.
    checkpoint = torch.load(weights, map_location='cpu', weights_only=False, mmap=True)
    if checkpoint['ft_config']['lora'] != lora:
        raise ValueError('Dense checkpoint and query LoRA settings must agree')
    dense.load_state_dict(checkpoint['model'], strict=True, assign=True)
    model = OmegaQueryXYZ(dense, dict(decoder), chunk_size)
    model.ft_config = dict(weights=str(weights), lora=lora, decoder=dict(decoder),
                           chunk_size=chunk_size, **kwargs)
    return model


def load_query_checkpoint(path):
    """Load a trusted full or best query checkpoint, only best weights require the original dense file."""
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    if 'joint_query_config' in state:
        state = dict(ft_config=state['joint_query_config'], model={
            k.removeprefix('vggt_encoder.'): v for k, v in state['state_dict'].items()
            if k.startswith('vggt_encoder.')})
    cfg = dict(state['ft_config'])
    if 'trainable' in state:
        model = build_query_model(**cfg)
        expected = {k for k, p in model.named_parameters() if p.requires_grad}
        if set(state['trainable']) != expected:
            raise ValueError('Unexpected trainable keys')
        model.load_state_dict(state['trainable'], strict=False)
    else:
        cfg.pop('weights')
        decoder, chunk = cfg.pop('decoder'), cfg.pop('chunk_size')
        lora = cfg.pop('lora')
        with torch.device('meta'):
            dense = VGGTOmega(**cfg)
            inject(dense.aggregator, **lora)
            model = OmegaQueryXYZ(dense, decoder, chunk)
        model.load_state_dict(state['model'], strict=True, assign=True)
    model.ft_config = state['ft_config']
    return model
