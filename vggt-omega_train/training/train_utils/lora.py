"""V4T-compatible low-rank updates for the two Omega attention branches."""
from pathlib import Path

import torch
from fvcore.common.param_scheduler import (
    CompositeParamScheduler, CosineParamScheduler, LinearParamScheduler,
)
from torch import nn
from torch.nn import functional as F

from vggt_omega.models import VGGTOmega


def warmup_cosine(peak):
    low = peak / 100
    return CompositeParamScheduler(
        [LinearParamScheduler(low, peak), CosineParamScheduler(peak, low)],
        [0.05, 0.95], ['rescaled', 'rescaled'])


class LoRALinear(nn.Module):
    """Keep original weight/bias keys, including Omega's masked K bias."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        if hasattr(base, 'bias_mask'):
            self.register_buffer('bias_mask', base.bias_mask)
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(self.in_features, rank, bias=False).to(base.weight)
        self.lora_b = nn.Linear(rank, self.out_features, bias=False).to(base.weight)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        bias = self.bias
        if bias is not None and hasattr(self, 'bias_mask'):
            bias = bias * self.bias_mask.to(bias.dtype)
        return F.linear(x, self.weight, bias) + self.lora_b(
            self.lora_a(self.dropout(x))) * self.scaling


def inject(aggregator, block_indices, rank, alpha, dropout, checkpoint_start_block):
    if rank <= 0 or alpha <= 0 or not block_indices or len(set(block_indices)) != len(block_indices):
        raise ValueError('Invalid LoRA settings')
    aggregator.requires_grad_(False)
    aggregator.checkpoint_start_block = checkpoint_start_block
    for branch in (aggregator.frame_blocks, aggregator.inter_frame_blocks):
        for i in block_indices:
            if not 0 <= i < len(branch):
                raise ValueError(i)
            attn = branch[i].attn
            for name in ('qkv', 'proj'):
                layer = getattr(attn, name)
                if not isinstance(layer, nn.Linear):
                    raise TypeError(name)
                setattr(attn, name, LoRALinear(layer, rank, alpha, dropout))


def build_model(weights, lora, **kwargs):
    # Load strictly before wrapping and before the optimizer captures the parameters.
    with torch.device("meta"):
        model = VGGTOmega(**kwargs)
    state = torch.load(Path(weights), map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('model', state), strict=True, assign=True)
    lora = dict(lora, block_indices=list(lora["block_indices"]))
    model.ft_config = dict(weights=str(Path(weights).resolve()), lora=lora, **kwargs)
    inject(model.aggregator, **lora)
    return model


def merged_state_dict(model):
    """Return a plain CPU Omega state without modifying the training graph."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            a = state.pop(name + '.lora_a.weight').float()
            b = state.pop(name + '.lora_b.weight').float()
            w = state[name + '.weight']
            state[name + '.weight'] = torch.addmm(w.float(), b, a, alpha=layer.scaling).to(w.dtype)
    return state
