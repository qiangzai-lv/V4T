"""Independent single-view deformable queries. Views are folded into the batch."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .utils import create_uv_grid, position_grid_to_embed


def rgb_patches(images, uv, size):
    """Sample pixel-centred patches without replicating an entire image per point."""
    n, _, h, w = images.shape
    axis = torch.arange(size, device=uv.device, dtype=torch.float32) - size // 2
    dy, dx = torch.meshgrid(axis, axis, indexing='ij')
    offsets = torch.stack((dx / w, dy / h), -1).reshape(1, 1, -1, 2)
    grid = (uv[:, :, None] + offsets) * 2 - 1
    patches = F.grid_sample(images.float(), grid, padding_mode='border', align_corners=False)
    return patches.transpose(1, 2).reshape(n, uv.shape[1], -1)


class QueryLayer(nn.Module):
    def __init__(self, dim, heads, points, ffn_dim):
        super().__init__()
        self.heads, self.points = heads, points
        self.norm = nn.LayerNorm(dim)
        self.offsets = nn.Linear(dim, heads * 4 * points * 2)
        self.weights = nn.Linear(dim, heads * 4 * points)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, ffn_dim),
                                 nn.GELU(), nn.Linear(ffn_dim, dim))
        # Radial initialization as in MMCV multi-scale deformable attention.
        angle = torch.arange(heads) * (2 * math.pi / heads)
        unit = torch.stack([angle.cos(), angle.sin()], -1)
        unit = unit / unit.abs().amax(-1, keepdim=True)
        grid = unit[:, None, None, :] * torch.arange(1, points + 1)[:, None]
        nn.init.zeros_(self.offsets.weight)
        with torch.no_grad():
            self.offsets.bias.copy_(grid.expand(heads, 4, points, 2).flatten())
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def project(self, memory):
        return self.value(memory).unflatten(-1, (self.heads, -1)).float().contiguous()

    def attend(self, q, pos, uv, value, shapes, starts, wh):
        from mmcv.ops.multi_scale_deform_attn import (
            MultiScaleDeformableAttnFunction, multi_scale_deformable_attn_pytorch,
        )
        n, count, _ = q.shape
        z = self.norm(q) + pos
        shape = (n, count, self.heads, 4, self.points)
        offsets = self.offsets(z).float().reshape(*shape, 2)
        scores = self.weights(z).float().reshape(*shape[:3], -1).softmax(-1).view(shape)
        # Same (u,v) in all four independent, equal-resolution feature maps.
        points = uv[:, :, None, None, None] + offsets / wh
        with torch.autocast(device_type=q.device.type, enabled=False):
            if q.device.type == 'cpu':
                result = multi_scale_deformable_attn_pytorch(value, shapes, points, scores)
            else:
                result = MultiScaleDeformableAttnFunction.apply(value, shapes, starts, points, scores, 64)
        return self.out(result)

    def forward(self, q, pos, uv, value, shapes, starts, wh):
        q = q + self.attend(q, pos, uv, value, shapes, starts, wh)
        return q + self.ffn(q)


class QueryHead(nn.Module):
    levels = (4, 11, 17, 23)

    def __init__(self, norm, dim=512, heads=4, points=4, layers=6, ffn_dim=2048,
                 patch=9, bands=8, input_dim=2048):
        super().__init__()
        if patch % 2 != 1 or dim % heads or min(patch, layers, points, bands) < 1:
            raise ValueError('Invalid query decoder configuration')
        self.patch, self.bands = patch, bands
        self.norm = norm
        self.projections = nn.ModuleList(nn.Linear(input_dim, dim) for _ in self.levels)
        self.camera = nn.Linear(input_dim, dim)
        self.rgb = nn.Linear(3 * patch**2, dim)
        self.content_norm = nn.LayerNorm(dim)
        self.position = nn.Sequential(nn.Linear(4 * bands, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(QueryLayer(dim, heads, points, ffn_dim) for _ in range(layers))
        self.final_norm = nn.LayerNorm(dim)
        self.xyz = nn.Linear(dim, 3)
        self.confidence = nn.Linear(dim, 1)
        nn.init.normal_(self.xyz.weight, std=0.002)
        nn.init.zeros_(self.xyz.bias)
        with torch.no_grad():
            self.xyz.bias[2] = 1.0
        nn.init.zeros_(self.confidence.weight)
        nn.init.constant_(self.confidence.bias, math.log(0.05))

    def prepare(self, features, start, camera, grid_hw):
        h, w = grid_hw
        grid = create_uv_grid(w, h, dtype=torch.float32, device=camera.device)
        pe = position_grid_to_embed(grid, camera.shape[-1]).reshape(1, h * w, -1)
        maps = []
        for idx, proj in zip(self.levels, self.projections):
            x = features[idx][:, :, start:].flatten(0, 1)
            maps.append(proj(self.norm(x.float()) + 0.1 * pe))
        memory = torch.cat(maps, dim=1)
        # Project each level's packed memory only once, also for chunked inference.
        values = tuple(layer.project(memory) for layer in self.layers)
        shapes = torch.tensor([[h, w]] * 4, device=camera.device, dtype=torch.long)
        starts = torch.arange(4, device=camera.device) * (h * w)
        wh = camera.new_tensor([w, h])
        return self.camera(camera.flatten(0, 1))[:, None], values, shapes, starts, wh

    def forward(self, images, memory, uv):
        camera, values, shapes, starts, wh = memory
        uv = uv.float()
        patches = rgb_patches(images, uv, self.patch)
        q = self.content_norm(self.rgb(patches) + camera)
        freq = math.pi * (2.0 ** torch.arange(self.bands, device=uv.device, dtype=torch.float32))
        phase = (uv[..., None] * freq).flatten(-2)
        pos = self.position(torch.cat([phase.sin(), phase.cos()], -1))
        for layer, value in zip(self.layers, values):
            q = layer(q, pos, uv, value, shapes, starts, wh)
        with torch.autocast(device_type=uv.device.type, enabled=False):
            z = self.final_norm(q.float())
            return self.xyz(z), 1 + self.confidence(z).clamp(max=12).exp()
