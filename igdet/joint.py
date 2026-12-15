"""V4T scene detection with Omega's sparse XYZ decoder and camera supervision."""

import math
from pathlib import Path

import torch
from torch import nn
from mmengine.hooks import Hook
from mmengine.dist import all_reduce, get_dist_info
from mmengine.model import is_model_wrapper
from mmdet3d.registry import HOOKS, MODELS

from losses.query_loss import QueryLoss
from train_utils.query_model import load_query_checkpoint
from .geometry_attention import project_queries_to_views
from .igdet import IGDet


@HOOKS.register_module()
class JointProgressHook(Hook):
    # Add recon metrics before RuntimeInfoHook publishes them to TensorBoard.
    priority = 5

    def __init__(self, root, scenes=30, groups=3, seed=42):
        self.root = Path(root)
        self.validation = dict(scenes=scenes, groups=groups, seed=seed)
        self.groups = None

    @torch.no_grad()
    def after_val_epoch(self, runner, metrics=None):
        from eval.scannet import evaluate_group, val_groups

        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        device = next(model.parameters()).device
        if self.groups is None:
            self.groups = val_groups(self.root, **self.validation)
        rank, world = get_dist_info()
        keys = ['AbsRel', 'delta125', 'AUC@3', 'AUC@30', 'GroupAbsRel', 'ScaleDrift', 'NonPositivePct']
        scores = torch.zeros(len(self.groups), len(keys))
        for i, paths in enumerate(self.groups.values()):
            if i % world == rank:
                result = evaluate_group(
                    model.vggt_encoder, [self.root / p for p in paths], device, torch.bfloat16
                )
                scores[i] = torch.tensor([result[k] for k in keys])
        scores = scores.to(device)
        all_reduce(scores)
        if not torch.isfinite(scores).all():
            raise ValueError('Non-finite reconstruction validation scores')
        metrics.update({f'recon/{key}': value for key, value in zip(keys, scores.mean(0).tolist())})

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        model.progress = runner.iter / runner.max_iters

    def before_save_checkpoint(self, runner, checkpoint):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        checkpoint['joint_query_config'] = model.vggt_encoder.ft_config


def query_loss(warmup):
    regression = dict(
        weight=5.0,
        abs_l1_loss_ratio=1.0,
        rel_l1_loss_ratio=0.2,
        max_pixel_loss=100.0,
        min_valid_pts=100,
    )
    return QueryLoss(
        normalize_gt='global',
        intrinsics_warmup_ratio=warmup,
        reprojection_weight=1.0,
        camera=dict(
            weight=5.0,
            weight_trans=2.0,
            weight_rot=1.0,
            weight_focal=1.0,
            normalize_trans_by_gt_scale=True,
            weight_pairwise=1.0,
        ),
        depth=dict(
            **regression,
            use_conf_loss=True,
            conf_alpha=0.2,
            add_separate_reg_loss=True,
            separate_reg_loss_weight=1.0,
            apply_aux_loss_to_synthetic_only=True,
        ),
        point=regression,
        track=dict(weight=5.0, max_pixel_loss=1000.0, min_valid_pixels=13),
    )


def fuse_views(attended, visible, query):
    valid = visible.transpose(1, 2)
    attended = attended.masked_fill(~valid[..., None], 0.0)
    scores = (query[:, None] * attended).sum(-1) / math.sqrt(query.size(-1))
    scores = scores.masked_fill(~valid, -torch.inf)
    scores = torch.where(valid.any(1, keepdim=True), scores, 0.0)
    return (scores.softmax(1)[..., None] * attended).sum(1)


def select_scene(scene, ids):
    """Keep encoder context and first-frame coordinates, gather only source rows."""
    b, t = scene['images'].shape[:2]
    index = (ids + torch.arange(b, device=ids.device)[:, None] * t).flatten()
    camera, values, shapes, starts, wh = scene['memory']
    memory = (
        camera.index_select(0, index),
        tuple(v.index_select(0, index) for v in values),
        shapes,
        starts,
        wh,
    )
    return dict(
        memory=memory,
        **{
            key: scene[key].flatten(0, 1).index_select(0, index).unflatten(0, (b, -1))
            for key in ('images', 'pose_enc', 'extrinsics')
        },
    )


@MODELS.register_module()
class JointIGDet(IGDet):
    def __init__(self, recon_weight=1.0, intrinsics_warmup_ratio=0.1, **kwargs):
        super().__init__(**kwargs)
        self.recon_weight = recon_weight
        self.progress = 0.0
        self.criterion = query_loss(intrinsics_warmup_ratio)

    def _init_backbone_decoder(self, checkpoint, lora, dim, cfg, points):
        if self.query_init != 'fps' or lora:
            raise ValueError('Joint detection requires GT FPS and checkpoint LoRA')
        self.vggt_encoder = load_query_checkpoint(checkpoint)
        self.vggt_lora_enabled = True
        layers = self.vggt_encoder.query_head.layers
        if (
            len(layers),
            layers[0].heads,
            layers[0].points,
            layers[0].value.in_features,
            layers[0].ffn[1].out_features,
        ) != (cfg['dec_nlayers'], cfg['dec_nhead'], points, dim, cfg['dec_ffn_dim']):
            raise ValueError('Detection and XYZ decoder shapes disagree')
        self.self_attn = nn.ModuleList(
            nn.MultiheadAttention(dim, cfg['dec_nhead'], dropout=cfg['dec_dropout'], batch_first=True)
            for _ in layers
        )
        self.self_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in layers)
        self.det_norm = nn.LayerNorm(dim)

    def _configure_vggt_trainability(self, training):
        # Checkpoint loader freezes the base and enables LoRA, camera and XYZ.
        self.vggt_encoder.train(training)

    def encode_scene(self, inputs):
        images = inputs['imgs'].float() / 255.0
        with torch.autocast(
            images.device.type, dtype=torch.bfloat16, enabled=images.device.type != 'cpu'
        ):
            return self.vggt_encoder.encode(images)

    def detect(self, scene, inputs, samples):
        extr, k, shapes, anchors = self._build_projection_cameras(inputs, samples)
        images = scene['images']
        b, t = images.shape[:2]
        q, xyz, sizes = self._initial_queries(b, anchors)
        _, values, grids, starts, wh = scene['memory']
        features, centers = [], []
        for i, layer in enumerate(self.vggt_encoder.query_head.layers):
            pos = self.query_projection(self.pos_embedding(xyz, input_range=None)).transpose(1, 2)
            z = self.self_norm[i](q)
            q = q + self.self_attn[i](z + pos, z + pos, z, need_weights=False)[0]
            uv, visible = project_queries_to_views(xyz, extr, k, images.shape[-2:], shapes)
            uv = uv.transpose(1, 2).flatten(0, 1).nan_to_num(0.5).clamp(0, 1)

            def expand(x):
                return x[:, None].expand(-1, t, -1, -1).flatten(0, 1)

            attended = layer.attend(expand(q), expand(pos), uv, values[i], grids, starts, wh)
            q = q + fuse_views(attended.unflatten(0, (b, t)), visible, q + pos)
            q = q + layer.ffn(q)
            feature = self.det_norm(q).transpose(1, 2)
            features.append(feature)
            centers.append(xyz + self.bbox_head.center_heads[i](feature).transpose(1, 2))
            xyz = centers[-1].detach()
        return features, centers, sizes

    def _decode_scene(self, batch_inputs_dict, batch_data_samples):
        return self.detect(self.encode_scene(batch_inputs_dict), batch_inputs_dict, batch_data_samples)

    def reconstruct(self, scene, inputs, samples):
        batch = {
            key: torch.stack([sample.recon.get(key) for sample in samples])
            for key in samples[0].recon.keys()
        }
        subset = select_scene(scene, batch['ids'])
        with torch.autocast(
            scene['images'].device.type,
            dtype=torch.bfloat16,
            enabled=scene['images'].device.type != 'cpu',
        ):
            pred = self.vggt_encoder.decode_queries(subset, batch['query_uv'])
        pose = scene['pose_enc']
        pred.update(pose_enc=pose, pose_enc_list=[pose])
        valid = torch.ones(len(samples), device=pose.device, dtype=torch.bool)
        batch.update(
            images=scene['images'],
            intrinsics=inputs['view_intrinsics'],
            valid_seq_mask=valid,
            depth_train_mask=valid,
        )
        return self.criterion(pred, batch, self.progress)

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        scene = self.encode_scene(batch_inputs_dict)
        features, centers, sizes = self.detect(scene, batch_inputs_dict, batch_data_samples)
        det = self.bbox_head.loss(
            features,
            batch_data_samples,
            batch_inputs_dict,
            refined_query_xyz=centers,
            initial_query_sizes=sizes,
            **kwargs,
        )
        rec = self.reconstruct(scene, batch_inputs_dict, batch_data_samples)
        # MMEngine adds every key containing "loss". Log components only as metrics.
        out = dict(loss_det=sum(det.values()), loss_recon=rec.pop('loss_objective') * self.recon_weight)
        for prefix, metrics in [('det', det), ('rec', rec)]:
            for key, value in metrics.items():
                name = key.replace('loss_', '').replace('_loss', '')
                out[f'{prefix}_{name}'] = value.detach().float()
        return out
