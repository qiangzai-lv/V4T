"""Classify object queries against frozen, ordered text embeddings."""
import math

import torch
import torch.nn.functional as F
from torch import nn


def load_text_embeddings(embedding_path, class_names, text_dim):
    cache = torch.load(embedding_path, map_location='cpu', weights_only=True)
    if list(cache['class_names']) != list(class_names):
        raise ValueError('Text class order must match the dataset class_names')
    embeddings = cache['embeddings'].detach().float()
    if embeddings.shape != (len(class_names), text_dim):
        raise ValueError(f'Unexpected text embedding shape {embeddings.shape}')
    norms = embeddings.norm(dim=-1)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError('Text embeddings must be finite and nonzero')
    return F.normalize(embeddings, dim=-1)


class TextContrastiveHead(nn.Module):
    """Project [B, D, Q] queries and return [B, C, Q] sigmoid logits."""

    def __init__(self, visual_dim, text_dim, temperature=0.07, prior_prob=0.01):
        super().__init__()
        self.visual_proj = nn.Linear(visual_dim, text_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)))
        self.bias = nn.Parameter(torch.tensor(math.log(prior_prob / (1 - prior_prob))))

    def forward(self, feature, text_embeddings):
        visual = self.visual_proj(feature.transpose(1, 2))
        with torch.autocast(device_type=visual.device.type, enabled=False):
            visual = F.normalize(visual.float(), dim=-1)
            similarity = F.linear(visual, text_embeddings.float())
            scale = self.logit_scale.clamp(max=math.log(100)).exp()
            return (similarity * scale + self.bias).transpose(1, 2)
