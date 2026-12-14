import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import MultiScaleDeformableAttention


def project_queries_to_views(query_xyz, extrinsics, intrinsics, image_shape,
                             view_img_shapes=None):
    with torch.autocast(device_type=query_xyz.device.type, enabled=False):
        rotation = extrinsics[..., :3, :3].float()
        translation = extrinsics[..., :3, 3].float()
        camera_points = torch.einsum(
            'bvij,bqj->bvqi', rotation, query_xyz.float()) + translation[:, :, None]
        depth = camera_points[..., 2]
        pixels = torch.einsum('bvij,bvqj->bvqi', intrinsics.float(), camera_points)
        pixels = pixels[..., :2] / depth[..., None].clamp_min(1e-5)

        height, width = image_shape
        canvas_wh = pixels.new_tensor([width, height])
        reference_points = pixels / canvas_wh
        # References address padded features, while visibility uses real pixels.
        valid_wh = (canvas_wh if view_img_shapes is None else
                    view_img_shapes.flip(-1).unsqueeze(-2))
        visible = (depth > 1e-5) & torch.isfinite(pixels).all(dim=-1)
        visible &= ((pixels >= 0) & (pixels < valid_wh)).all(dim=-1)
    return reference_points.permute(0, 2, 1, 3), visible.permute(0, 2, 1)


class ProjectedDeformableCrossAttention(nn.Module):

    def __init__(self, embed_dims, num_heads, num_feature_levels,
                 num_points, dropout=0.0):
        super().__init__()
        self.num_feature_levels = num_feature_levels
        self.deformable_attn = MultiScaleDeformableAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_levels=num_feature_levels,
            num_points=num_points,
            dropout=dropout,
            batch_first=True)

    def forward(self, query, query_pos, feature_maps, reference_points,
                view_mask):
        batch_size, num_queries, channels = query.shape
        num_views = reference_points.shape[2]
        if len(feature_maps) != self.num_feature_levels:
            raise ValueError(
                f'Expected {self.num_feature_levels} feature levels, '
                f'got {len(feature_maps)}')

        value_levels = []
        spatial_shapes = []
        for feature_map in feature_maps:
            _, views, feature_channels, height, width = feature_map.shape
            if views != num_views or feature_channels != channels:
                raise ValueError(
                    'Feature-map views or channels do not match the queries')
            value_levels.append(
                feature_map.permute(0, 1, 3, 4, 2).reshape(
                    batch_size * num_views, height * width, channels))
            spatial_shapes.append((height, width))

        value = torch.cat(value_levels, dim=1).contiguous()
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=query.device)
        level_start_index = torch.cat([
            spatial_shapes.new_zeros(1),
            spatial_shapes.prod(dim=1).cumsum(dim=0)[:-1]
        ])

        query_per_view = query[:, None].expand(
            -1, num_views, -1, -1).reshape(
                batch_size * num_views, num_queries, channels)
        query_pos_per_view = query_pos[:, None].expand(
            -1, num_views, -1, -1).reshape_as(query_per_view)
        reference_per_view = reference_points.permute(0, 2, 1, 3).reshape(
            batch_size * num_views, num_queries, 1, 2)
        reference_per_view = reference_per_view.nan_to_num(0.5).clamp(0., 1.)
        reference_per_view = reference_per_view.expand(
            -1, -1, self.num_feature_levels, -1)

        output_dtype = query.dtype
        with torch.autocast(device_type=query.device.type, enabled=False):
            attended = self.deformable_attn(
                query=query_per_view.float(),
                value=value.float(),
                identity=torch.zeros_like(
                    query_per_view, dtype=torch.float32),
                query_pos=query_pos_per_view.float(),
                reference_points=reference_per_view.float(),
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index)
        attended = attended.to(output_dtype).reshape(
            batch_size, num_views, num_queries, channels)

        valid_views = view_mask.permute(0, 2, 1)
        attended = attended * valid_views[..., None]
        view_query = (query + query_pos)[:, None]
        view_scores = (view_query * attended).sum(dim=-1) / math.sqrt(channels)
        view_scores = view_scores.masked_fill(~valid_views, -torch.inf)
        # Scene queries can start outside every camera. Skip all-masked softmax.
        view_scores = torch.where(valid_views.any(dim=1, keepdim=True),
                                  view_scores, 0.)
        view_weights = view_scores.softmax(dim=1)
        return (view_weights[..., None] * attended).sum(dim=1)


def mean_fused_memory(feature_maps, image_shape, view_img_shapes):
    """Average aligned VGGT levels once, then flatten in view, row, column order."""
    shape = feature_maps[0].shape
    if any(level.shape != shape for level in feature_maps):
        raise ValueError('Mean fusion requires aligned feature maps of equal shape')
    fused = sum(feature_maps[1:], feature_maps[0]) / len(feature_maps)
    batch, views, channels, rows, cols = shape
    memory = fused.permute(0, 1, 3, 4, 2).reshape(batch, -1, channels)
    if view_img_shapes is None:
        return memory, None

    # Mask only fully padded patches. Partial boundary patches contain valid pixels.
    height, width = image_shape
    y = torch.arange(rows, device=memory.device) * height
    x = torch.arange(cols, device=memory.device) * width
    pad_y = y >= view_img_shapes[..., 0, None] * rows
    pad_x = x >= view_img_shapes[..., 1, None] * cols
    padding_mask = pad_y.unsqueeze(-1) | pad_x.unsqueeze(-2)
    return memory, padding_mask.flatten(1)


class GeometryAwareDecoderLayer(nn.Module):

    def __init__(self, embed_dims, num_heads, feedforward_channels,
                 num_feature_levels, num_points, dropout=0.0, global_attn=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.global_attn = global_attn
        if global_attn:
            self.cross_attn = nn.MultiheadAttention(
                embed_dims, num_heads, dropout=dropout, batch_first=True)
        else:
            self.cross_attn = ProjectedDeformableCrossAttention(
                embed_dims, num_heads, num_feature_levels, num_points, dropout)
        self.linear1 = nn.Linear(embed_dims, feedforward_channels)
        self.linear2 = nn.Linear(feedforward_channels, embed_dims)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, query_pos, feature_maps, reference_points=None,
                view_mask=None, *, padding_mask=None):
        query_norm = self.norm1(query)
        self_attended = self.self_attn(
            query_norm + query_pos,
            query_norm + query_pos,
            query_norm,
            need_weights=False)[0]
        query = query + self.dropout(self_attended)

        if self.global_attn:
            cross_attended = self.cross_attn(
                self.norm2(query) + query_pos, feature_maps, feature_maps,
                key_padding_mask=padding_mask, need_weights=False)[0]
        else:
            cross_attended = self.cross_attn(
                self.norm2(query), query_pos, feature_maps, reference_points,
                view_mask)
        query = query + self.dropout(cross_attended)

        ffn = self.linear2(self.dropout(F.gelu(self.linear1(self.norm3(query)))))
        return query + self.dropout(ffn)


class GeometryAwareDeformableDecoder(nn.Module):

    def __init__(self, embed_dims, num_layers, num_heads,
                 feedforward_channels, num_feature_levels, num_points=4,
                 dropout=0.0, cross_attn_type='projected_deformable'):
        super().__init__()
        if cross_attn_type not in ('projected_deformable', 'global'):
            raise ValueError(f'Unsupported cross_attn_type: {cross_attn_type}')
        self.global_attn = cross_attn_type == 'global'
        self.layers = nn.ModuleList([
            GeometryAwareDecoderLayer(
                embed_dims, num_heads, feedforward_channels,
                num_feature_levels, num_points, dropout, self.global_attn)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dims)

    def forward(self, query, feature_maps, query_xyz, extrinsics, intrinsics,
                image_shape,
                position_embedding, query_projection, center_branches,
                view_img_shapes=None):
        if len(center_branches) != len(self.layers):
            raise ValueError(
                'Each decoder layer requires one center regression branch')

        if self.global_attn:
            memory, padding_mask = mean_fused_memory(
                feature_maps, image_shape, view_img_shapes)

        intermediate = []
        intermediate_references = []
        for layer_id, layer in enumerate(self.layers):
            query_pos = query_projection(
                position_embedding(query_xyz, input_range=None)).transpose(1, 2)
            if self.global_attn:
                query = layer(query, query_pos, memory, padding_mask=padding_mask)
            else:
                image_references, view_mask = project_queries_to_views(
                    query_xyz, extrinsics, intrinsics, image_shape, view_img_shapes)
                query = layer(
                    query, query_pos, feature_maps, image_references, view_mask)
            output = self.norm(query)

            center_delta = center_branches[layer_id](
                output.transpose(1, 2)).transpose(1, 2)
            refined_query_xyz = query_xyz + center_delta

            intermediate.append(output.transpose(1, 2))
            intermediate_references.append(refined_query_xyz)
            query_xyz = refined_query_xyz.detach()

        return intermediate, intermediate_references
