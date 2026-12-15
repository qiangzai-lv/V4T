import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.detectors import Base3DDetector
from mmdet3d.registry import MODELS
from mmdet3d.structures.det3d_data_sample import SampleList
from mmdet3d.utils import ConfigType, OptConfigType
from igdet.camera_alignment import load_axis_aligned_points
from igdet.detr3_models.helpers import GenericMLP
from igdet.detr3_models.position_embedding import PositionEmbeddingCoordsSine
from igdet.device import autocast
from igdet.feature_projection import VGGTFeatureProjector
from igdet.geometry_attention import GeometryAwareDeformableDecoder
from igdet.reconstruction_queries import sample_reconstruction_centers
from igdet.vggt_ground_truth import (
    mean_point_distance, sample_farthest_points, transform_points)
from igdet.vggt_lora import (
    configure_vggt_lora, enable_lora_parameters,
    log_vggt_lora_summary, vggt_feature_grad_context)
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera


def initialize_query_embeddings(num_queries: int, token_dim: int) -> torch.Tensor:
    """Initialize distinct content queries with Xavier variance and no RNG."""
    if token_dim < 2 or not 0 < num_queries <= 2 * (token_dim - 1):
        raise ValueError('Expected token_dim >= 2 and 0 < num_queries <= 2 * (token_dim - 1)')
    # The non-constant DCT rows are orthogonal with zero mean and variance 1/2.
    num_modes = min(num_queries, token_dim - 1)
    frequencies = torch.arange(1, num_modes + 1, dtype=torch.float64)[:, None]
    channels = torch.arange(token_dim, dtype=torch.float64) + 0.5
    values = torch.cos((math.pi / token_dim) * frequencies * channels)
    if num_queries > num_modes:
        # Opposite modes retain the same variance and stay distinct after LayerNorm.
        values = torch.cat((values, -values[:num_queries - num_modes]), dim=0)
    return values.float().mul_(math.sqrt(4.0 / (num_queries + token_dim)))


@MODELS.register_module()
class IGDet(Base3DDetector):
    def __init__(
            self,
            bbox_head: ConfigType,
            decoder_cfg: ConfigType,
            vggt_omega_checkpoint: str,
            gt_points_dir: str | None,
            train_cfg: OptConfigType = None,
            test_cfg: OptConfigType = None,
            data_preprocessor: OptConfigType = None,
            init_cfg: OptConfigType = None,
            num_queries: int = 256,
            token_dim: int = 512,
            position_embedding: str = 'fourier',
            vggt_lora_cfg: OptConfigType = None,
            deformable_num_points: int = 4,
            query_init: str = 'learned',
            fast_recon_sampling: bool = False):
        if query_init not in ('learned', 'fps', 'recon_fps', 'recon_attn_fps'):
            raise ValueError(f'Unsupported query initialization: {query_init}')
        if query_init.startswith('recon_') and (vggt_lora_cfg or {}).get('enabled', False):
            raise ValueError('Reconstruction queries require frozen VGGT without LoRA')
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.bbox_head = MODELS.build(dict(
            bbox_head, train_cfg=train_cfg, test_cfg=test_cfg))
        self.query_embedding = nn.Parameter(
            initialize_query_embeddings(num_queries, token_dim))
        self.initial_center_head = nn.Linear(token_dim, 3)
        self.initial_log_size_head = nn.Linear(token_dim, 3)
        self.query_init = query_init
        self.fast_recon_sampling = fast_recon_sampling
        if query_init != 'learned':
            self.initial_center_head.requires_grad_(False)

        self._init_backbone_decoder(vggt_omega_checkpoint, vggt_lora_cfg,
                                    token_dim, decoder_cfg, deformable_num_points)
        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=token_dim, pos_type=position_embedding, normalize=False)
        self.query_projection = GenericMLP(
            input_dim=token_dim, hidden_dims=[token_dim], output_dim=token_dim,
            use_conv=True, output_use_activation=True, hidden_use_bias=True)
        self.gt_points_dir = Path(gt_points_dir) if gt_points_dir is not None else None
        self._vggt_gt_scale_cache = {}
        self._fps_anchor_cache = {}

    def _init_backbone_decoder(self, vggt_omega_checkpoint, vggt_lora_cfg,
                               token_dim, decoder_cfg, deformable_num_points):
        # The frozen Camera Head is used only for reconstruction queries.
        self.vggt_encoder = VGGTOmega()
        self.vggt_encoder.load_state_dict(torch.load(
            vggt_omega_checkpoint, map_location='cpu', weights_only=True))
        dense_head = self.vggt_encoder.dense_head
        if dense_head is None:
            raise ValueError('Feature projection requires the VGGT dense head')

        lora_summary = configure_vggt_lora(
            self.vggt_encoder.aggregator, vggt_lora_cfg)
        log_vggt_lora_summary(lora_summary, vggt_lora_cfg)
        self.vggt_lora_enabled = bool(lora_summary.replaced_modules)
        self._configure_vggt_trainability(self.training)

        self.feature_projector = VGGTFeatureProjector(
            dense_head=dense_head,
            dim_in=dense_head.norm.normalized_shape[0],
            out_channels=[token_dim] * len(dense_head.intermediate_layer_idx))
        self.decoder = GeometryAwareDeformableDecoder(
            embed_dims=token_dim,
            num_layers=decoder_cfg['dec_nlayers'],
            num_heads=decoder_cfg['dec_nhead'],
            feedforward_channels=decoder_cfg['dec_ffn_dim'],
            num_feature_levels=len(dense_head.intermediate_layer_idx),
            num_points=deformable_num_points,
            dropout=decoder_cfg['dec_dropout'])

    def _configure_vggt_trainability(self, training):
        self.vggt_encoder.requires_grad_(False)
        self.vggt_encoder.eval()
        if self.vggt_lora_enabled:
            enable_lora_parameters(self.vggt_encoder.aggregator)
            self.vggt_encoder.aggregator.train(training)

    def train(self, mode=True):
        super().train(mode)
        self._configure_vggt_trainability(mode)
        return self

    def extract_feat(self, batch_inputs_dict: dict, *, return_patch_attention=False):
        images = batch_inputs_dict['imgs'].float().div(255.0)
        keep_graph = self.training and self.vggt_lora_enabled
        with vggt_feature_grad_context(keep_graph), autocast(images.device):
            if return_patch_attention:
                tokens, patch_start, attention = self.vggt_encoder.aggregator(
                    images, return_patch_attention=True)
                return tokens, patch_start, images, attention
            tokens, patch_start = self.vggt_encoder.aggregator(images)
        return tokens, patch_start, images

    @staticmethod
    def _matrix_item(value, batch_index):
        if isinstance(value, torch.Tensor):
            matrix = value if value.ndim == 2 else value[batch_index]
            return matrix.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return value if value.ndim == 2 else value[batch_index]
        matrix = value[batch_index]
        if isinstance(matrix, torch.Tensor):
            matrix = matrix.detach().cpu().numpy()
        return np.asarray(matrix)

    @torch.no_grad()
    def _resolve_scene_geometry(self, batch_inputs_dict, batch_data_samples,
                                reference):
        """Resolve scale and map cached scene anchors into the first view."""
        use_fps = self.query_init == 'fps'
        provided = batch_inputs_dict.get('vggt_gt_scale')
        if provided is not None:
            provided = torch.as_tensor(
                provided, device=reference.device,
                dtype=torch.float32).reshape(-1)
            if provided.shape != (len(batch_data_samples),):
                raise ValueError('vggt_gt_scale must have shape [B]')
            if not torch.isfinite(provided).all() or (provided <= 0).any():
                raise ValueError('vggt_gt_scale must be finite and positive')
            if not use_fps:
                return provided, None

        scales = []
        centers_first = []
        for batch_index, data_sample in enumerate(batch_data_samples):
            metadata = data_sample.metainfo
            if 'lidar_path' not in metadata:
                raise ValueError(f'{metadata.get("scene_id", batch_index)}: '
                                 'expected vggt_gt_scale or lidar_path')
            lidar_path = Path(metadata['lidar_path'])
            if not lidar_path.is_absolute():
                if self.gt_points_dir is None:
                    raise ValueError('A relative lidar_path requires gt_points_dir')
                lidar_path = self.gt_points_dir / lidar_path.name
            num_point_features = int(metadata.get('num_pts_feats', 6))
            first_frame_pose = self._matrix_item(
                batch_inputs_dict['pose_matrix'], batch_index).astype(np.float64)
            axis_align = self._matrix_item(
                batch_inputs_dict['axis_align_matrix'], batch_index).astype(
                    np.float64)
            first_c2w_aligned = axis_align @ first_frame_pose
            scene_key = (lidar_path, num_point_features, axis_align.tobytes())
            scale_key = (scene_key, first_c2w_aligned.tobytes())
            need_scale = (provided is None and
                          scale_key not in self._vggt_gt_scale_cache)
            need_anchors = use_fps and scene_key not in self._fps_anchor_cache
            if need_scale or need_anchors:
                points_aligned = load_axis_aligned_points(
                    lidar_path, num_point_features, axis_align)
            if need_scale or use_fps:
                aligned_to_first = np.linalg.inv(first_c2w_aligned)
            if need_scale:
                points_first = transform_points(points_aligned, aligned_to_first)
                self._vggt_gt_scale_cache[scale_key] = mean_point_distance(
                    points_first)
            if provided is None:
                scales.append(self._vggt_gt_scale_cache[scale_key])

            if need_anchors:
                self._fps_anchor_cache[scene_key] = sample_farthest_points(
                    points_aligned, self.query_embedding.shape[0])
            if use_fps:
                centers_first.append(transform_points(
                    self._fps_anchor_cache[scene_key], aligned_to_first))

        scale = (provided if provided is not None else
                 reference.new_tensor(scales, dtype=torch.float32))
        if not use_fps:
            return scale, None
        centers = reference.new_tensor(
            np.stack(centers_first), dtype=torch.float32)
        return scale, centers / scale[:, None, None]

    @torch.no_grad()
    def _build_projection_cameras(self, batch_inputs_dict, batch_data_samples):
        images = batch_inputs_dict['imgs']
        batch_size, num_views = images.shape[:2]
        if num_views == 0:
            raise ValueError('At least one calibrated view is required')
        shapes = {
            'view_cam2world': (batch_size, num_views, 4, 4),
            'view_intrinsics': (batch_size, num_views, 3, 3),
            'view_img_shapes': (batch_size, num_views, 2),
        }
        cameras = {}
        for key, shape in shapes.items():
            value = batch_inputs_dict[key]
            if value.shape != shape:
                raise ValueError(
                    f'{key} must have shape {shape}, got {tuple(value.shape)}')
            cameras[key] = value.to(device=images.device, dtype=torch.float32)
        cam2world = cameras['view_cam2world']
        intrinsics = cameras['view_intrinsics']
        view_shapes = cameras['view_img_shapes']

        with torch.autocast(device_type=images.device.type, enabled=False):
            rotation = cam2world[..., :3, :3]
            world_to_cam = rotation.transpose(-1, -2)
            gram = world_to_cam @ rotation
            identity = torch.eye(3, device=images.device, dtype=rotation.dtype)
            handedness = (torch.cross(rotation[..., 0], rotation[..., 1], dim=-1)
                          * rotation[..., 2]).sum(dim=-1)
            valid = torch.isfinite(cam2world).all(dim=(-2, -1))
            valid &= ((cam2world[..., 3, :] - cam2world.new_tensor([0, 0, 0, 1]))
                      .abs().amax(dim=-1) <= 1e-3)
            valid &= (gram - identity).abs().amax(dim=(-2, -1)) <= 1e-3
            valid &= (handedness - 1.).abs() <= 1e-3
            valid &= torch.isfinite(intrinsics).all(dim=(-2, -1))
            valid &= (intrinsics[..., 0, 0] > 0) & (intrinsics[..., 1, 1] > 0)
            valid &= ((intrinsics[..., 2, :] - intrinsics.new_tensor([0, 0, 1]))
                      .abs().amax(dim=-1) <= 1e-5)
            valid &= ((view_shapes > 0) & (view_shapes <= view_shapes.new_tensor(
                images.shape[-2:]))).all(dim=-1)
            if not valid.all():
                batch_id, view_id = (~valid).nonzero()[0].tolist()
                scene = batch_data_samples[batch_id].metainfo.get(
                    'scene_id', batch_id)
                raise ValueError(f'{scene}: invalid camera calibration for view {view_id}')

            # The head and scene scale use the same reference pose as projection.
            batch_inputs_dict['pose_matrix'] = cam2world[:, 0]
            scale, fps_centers = self._resolve_scene_geometry(
                batch_inputs_dict, batch_data_samples, images)
            batch_inputs_dict['vggt_gt_scale'] = scale
            relative_rotation = world_to_cam @ rotation[:, :1]
            centers = cam2world[..., :3, 3:]
            relative_translation = world_to_cam @ (centers[:, :1] - centers)
            relative_translation = relative_translation / scale.view(-1, 1, 1, 1)
            extrinsics = torch.cat((relative_rotation, relative_translation), dim=-1)
        return extrinsics, intrinsics, view_shapes, fps_centers

    def _initial_queries(self, batch_size, fps_centers=None):
        query = self.query_embedding
        normalized = F.layer_norm(query, (query.shape[-1],))
        centers = fps_centers
        if centers is None:
            centers = self.initial_center_head(normalized).float()
            centers = centers.unsqueeze(0).expand(batch_size, -1, -1)
        log_sizes = self.initial_log_size_head(normalized).float()
        sizes = log_sizes.clamp(*self.bbox_head.size_logit_range).exp()
        return (query.unsqueeze(0).expand(batch_size, -1, -1), centers,
                sizes.unsqueeze(0).expand(batch_size, -1, -1))

    @torch.no_grad()
    def _resolve_reconstructed_queries(self, inputs, samples):
        attention = None
        if self.query_init == 'recon_attn_fps':
            tokens, patch_start, images, attention = self.extract_feat(
                inputs, return_patch_attention=True)
        else:
            tokens, patch_start, images = self.extract_feat(inputs)

        anchors = []
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose = self.vggt_encoder.camera_head(tokens, patch_token_start=patch_start)
            predicted_w2c, predicted_intrinsics = encoding_to_camera(
                pose, images.shape[-2:])
            depth, confidence = self.vggt_encoder.dense_head(
                tokens, images=images, patch_token_start=patch_start)
            for i, sample in enumerate(samples):
                try:
                    anchors.append(sample_reconstruction_centers(
                        depth[i, ..., 0], confidence[i], predicted_w2c[i],
                        predicted_intrinsics[i], inputs['view_cam2world'][i],
                        inputs['view_img_shapes'][i], self.query_embedding.shape[0],
                        patch_attention=attention[i] if attention is not None else None,
                        scene_scale=inputs['vggt_gt_scale'][i],
                        fast_sampling=self.fast_recon_sampling))
                except ValueError as error:
                    scene = sample.metainfo.get('scene_id', i)
                    raise ValueError(f'{scene}: {error}') from error

        centers = images.new_tensor(np.stack(anchors), dtype=torch.float32)
        centers = centers / inputs['vggt_gt_scale'][:, None, None]
        return tokens, patch_start, images, centers

    def _decode_scene(self, batch_inputs_dict, batch_data_samples):
        (extrinsics, intrinsics, view_shapes,
         fps_centers) = self._build_projection_cameras(
             batch_inputs_dict, batch_data_samples)
        if self.query_init.startswith('recon_'):
            tokens, patch_start, images, fps_centers = self._resolve_reconstructed_queries(
                batch_inputs_dict, batch_data_samples)
        else:
            tokens, patch_start, images = self.extract_feat(batch_inputs_dict)
        feature_maps = self.feature_projector(tokens, images, patch_start)
        query, centers, sizes = self._initial_queries(images.shape[0], fps_centers)
        features, refined_centers = self.decoder(
            query.to(feature_maps[0].dtype), feature_maps, centers,
            extrinsics, intrinsics, images.shape[-2:], self.pos_embedding,
            self.query_projection, self.bbox_head.center_heads,
            view_img_shapes=view_shapes)
        return features, refined_centers, sizes

    def loss(self, batch_inputs_dict: dict, batch_data_samples: SampleList,
             **kwargs) -> dict:
        features, centers, sizes = self._decode_scene(
            batch_inputs_dict, batch_data_samples)
        detection_losses = self.bbox_head.loss(
            features, batch_data_samples, batch_inputs_dict,
            refined_query_xyz=centers, initial_query_sizes=sizes, **kwargs)
        return {f'igdet_{name}': value for name, value in detection_losses.items()}

    def predict(self, batch_inputs_dict: dict, batch_data_samples: SampleList,
                **kwargs) -> SampleList:
        features, centers, sizes = self._decode_scene(
            batch_inputs_dict, batch_data_samples)
        predictions = self.bbox_head.predict(
            features, batch_data_samples, batch_inputs_dict,
            refined_query_xyz=centers, initial_query_sizes=sizes, **kwargs)
        return self.add_pred_to_datasample(batch_data_samples, predictions)

    def _forward(self, batch_inputs_dict: dict,
                 batch_data_samples: SampleList) -> dict:
        features, centers, sizes = self._decode_scene(
            batch_inputs_dict, batch_data_samples)
        return self.bbox_head(
            features, batch_inputs_dict, refined_query_xyz=centers,
            initial_query_sizes=sizes)
