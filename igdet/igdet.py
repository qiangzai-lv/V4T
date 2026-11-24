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
from igdet.vggt_camera_loss import (
    VGGT_CAMERA_LOSS_DEFAULTS, compute_vggt_camera_loss)
from igdet.vggt_ground_truth import mean_point_distance, transform_points
from igdet.vggt_lora import (
    configure_vggt_lora, enable_lora_parameters,
    log_vggt_lora_summary, vggt_feature_grad_context)
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.pose_enc import encoding_to_camera


def initialize_query_embeddings(num_queries: int, token_dim: int) -> torch.Tensor:
    """Initialize distinct content queries with Xavier variance and no RNG."""
    if not 0 < num_queries < token_dim:
        raise ValueError('Expected 0 < num_queries < token_dim')
    # The non-constant DCT rows are orthogonal with zero mean and variance 1/2.
    frequencies = torch.arange(1, num_queries + 1, dtype=torch.float64)[:, None]
    channels = torch.arange(token_dim, dtype=torch.float64) + 0.5
    values = torch.cos((math.pi / token_dim) * frequencies * channels)
    return values.float().mul_(math.sqrt(4.0 / (num_queries + token_dim)))


@MODELS.register_module()
class IGDet(Base3DDetector):
    def __init__(
            self,
            bbox_head: ConfigType,
            decoder_cfg: ConfigType,
            vggt_omega_checkpoint: str,
            gt_points_dir: str,
            train_cfg: OptConfigType = None,
            test_cfg: OptConfigType = None,
            data_preprocessor: OptConfigType = None,
            init_cfg: OptConfigType = None,
            num_queries: int = 256,
            token_dim: int = 512,
            position_embedding: str = 'fourier',
            vggt_lora_cfg: OptConfigType = None,
            deformable_num_points: int = 4,
            supervise_camera_head: bool = False,
            camera_loss_cfg: OptConfigType = None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.bbox_head = MODELS.build(dict(
            bbox_head, train_cfg=train_cfg, test_cfg=test_cfg))
        self.query_embedding = nn.Parameter(
            initialize_query_embeddings(num_queries, token_dim))
        self.initial_center_head = nn.Linear(token_dim, 3)
        self.initial_log_size_head = nn.Linear(token_dim, 3)

        self.vggt_encoder = VGGTOmega()
        self.vggt_encoder.load_state_dict(torch.load(
            vggt_omega_checkpoint, map_location='cpu', weights_only=True))
        dense_head = self.vggt_encoder.dense_head
        if self.vggt_encoder.camera_head is None or dense_head is None:
            raise ValueError('VGGT camera and dense heads are required')

        self.supervise_camera_head = bool(supervise_camera_head)
        self.camera_loss_cfg = dict(VGGT_CAMERA_LOSS_DEFAULTS)
        if camera_loss_cfg is not None:
            unknown_keys = set(camera_loss_cfg) - set(self.camera_loss_cfg)
            if unknown_keys:
                raise ValueError(f'Unknown camera_loss_cfg keys: {sorted(unknown_keys)}')
            self.camera_loss_cfg.update(camera_loss_cfg)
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
        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=token_dim, pos_type=position_embedding, normalize=False)
        self.query_projection = GenericMLP(
            input_dim=token_dim, hidden_dims=[token_dim], output_dim=token_dim,
            use_conv=True, output_use_activation=True, hidden_use_bias=True)
        self.gt_points_dir = Path(gt_points_dir)
        self._vggt_gt_scale_cache = {}

    def _configure_vggt_trainability(self, training):
        self.vggt_encoder.requires_grad_(False)
        self.vggt_encoder.eval()
        if self.vggt_lora_enabled:
            enable_lora_parameters(self.vggt_encoder.aggregator)
            self.vggt_encoder.aggregator.train(training)
        camera_head = self.vggt_encoder.camera_head
        camera_head.requires_grad_(self.supervise_camera_head)
        camera_head.train(training and self.supervise_camera_head)

    def train(self, mode=True):
        super().train(mode)
        self._configure_vggt_trainability(mode)
        return self

    def extract_feat(self, batch_inputs_dict: dict):
        images = batch_inputs_dict['imgs'].float().div(255.0)
        keep_graph = self.training and self.vggt_lora_enabled
        with vggt_feature_grad_context(keep_graph), autocast(images.device):
            tokens, patch_start = self.vggt_encoder.aggregator(images)
        return tokens, patch_start, images

    def _load_axis_aligned_gt_points(self, metadata):
        lidar_path = Path(metadata['lidar_path'])
        if not lidar_path.is_absolute():
            lidar_path = self.gt_points_dir / lidar_path.name
        axis_align_matrix = metadata['axis_align_matrix']
        if isinstance(axis_align_matrix, torch.Tensor):
            axis_align_matrix = axis_align_matrix.detach().cpu().numpy()
        points = load_axis_aligned_points(
            lidar_path, int(metadata.get('num_pts_feats', 6)),
            axis_align_matrix)
        return lidar_path, points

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
    def _resolve_vggt_gt_scale(self, batch_inputs_dict, batch_data_samples,
                               reference):
        provided = batch_inputs_dict.get('vggt_gt_scale')
        if provided is not None:
            scales = torch.as_tensor(
                provided, device=reference.device,
                dtype=torch.float32).reshape(-1)
            if scales.shape != (len(batch_data_samples),):
                raise ValueError('vggt_gt_scale must have shape [B]')
            if not torch.isfinite(scales).all() or (scales <= 0).any():
                raise ValueError('vggt_gt_scale must be finite and positive')
            return scales

        scales = []
        for batch_index, data_sample in enumerate(batch_data_samples):
            metadata = data_sample.metainfo
            lidar_path, points_aligned = self._load_axis_aligned_gt_points(
                metadata)
            first_frame_pose = self._matrix_item(
                batch_inputs_dict['pose_matrix'], batch_index).astype(np.float64)
            axis_align = self._matrix_item(
                batch_inputs_dict['axis_align_matrix'], batch_index).astype(
                    np.float64)
            first_c2w_aligned = axis_align @ first_frame_pose
            cache_key = (
                str(lidar_path), first_c2w_aligned.astype(np.float32).tobytes())
            if cache_key not in self._vggt_gt_scale_cache:
                points_first = transform_points(
                    points_aligned, np.linalg.inv(first_c2w_aligned))
                self._vggt_gt_scale_cache[cache_key] = mean_point_distance(
                    points_first)
            scales.append(self._vggt_gt_scale_cache[cache_key])
        return reference.new_tensor(scales, dtype=torch.float32)

    def _build_projection_cameras(self, tokens, patch_start, images):
        cached_tokens = [token.contiguous() if token is not None else None
                         for token in tokens]
        camera_grad_enabled = (self.supervise_camera_head and self.training
                               and torch.is_grad_enabled())
        with torch.set_grad_enabled(camera_grad_enabled), autocast(
                images.device, enabled=False):
            pose_encoding = self.vggt_encoder.camera_head(
                cached_tokens, patch_token_start=patch_start)
        with torch.no_grad(), autocast(images.device, enabled=False):
            extrinsics, intrinsics = encoding_to_camera(
                pose_encoding.detach(), images.shape[-2:])
        if not torch.isfinite(intrinsics).all():
            raise FloatingPointError('VGGT intrinsics contain non-finite values')
        return extrinsics, intrinsics, pose_encoding

    def _initial_queries(self, batch_size):
        query = self.query_embedding
        normalized = F.layer_norm(query, (query.shape[-1],))
        centers = self.initial_center_head(normalized).float()
        log_sizes = self.initial_log_size_head(normalized).float()
        sizes = log_sizes.clamp(*self.bbox_head.size_logit_range).exp()
        return tuple(value.unsqueeze(0).expand(batch_size, -1, -1)
                     for value in (query, centers, sizes))

    def _decode_scene(self, batch_inputs_dict, batch_data_samples):
        tokens, patch_start, images = self.extract_feat(batch_inputs_dict)
        feature_maps = self.feature_projector(tokens, images, patch_start)
        extrinsics, intrinsics, pose_encoding = self._build_projection_cameras(
            tokens, patch_start, images)
        batch_inputs_dict['vggt_gt_scale'] = self._resolve_vggt_gt_scale(
            batch_inputs_dict, batch_data_samples, images)
        query, centers, sizes = self._initial_queries(images.shape[0])
        features, refined_centers = self.decoder(
            query.to(feature_maps[0].dtype), feature_maps, centers,
            extrinsics, intrinsics, images.shape[-2:], self.pos_embedding,
            self.query_projection, self.bbox_head.center_heads)
        return features, refined_centers, sizes, pose_encoding, images.shape[-2:]

    def loss(self, batch_inputs_dict: dict, batch_data_samples: SampleList,
             **kwargs) -> dict:
        features, centers, sizes, pose_encoding, image_shape = self._decode_scene(
            batch_inputs_dict, batch_data_samples)
        losses = {}
        if self.supervise_camera_head:
            losses.update(compute_vggt_camera_loss(
                pose_encoding, batch_inputs_dict['gt_extrinsics_vggt'],
                batch_inputs_dict['gt_intrinsics'],
                batch_inputs_dict['gt_depth_valid_masks'], image_shape,
                **self.camera_loss_cfg))
        detection_losses = self.bbox_head.loss(
            features, batch_data_samples, batch_inputs_dict,
            refined_query_xyz=centers, initial_query_sizes=sizes, **kwargs)
        losses.update({f'igdet_{name}': value
                       for name, value in detection_losses.items()})
        return losses

    def predict(self, batch_inputs_dict: dict, batch_data_samples: SampleList,
                **kwargs) -> SampleList:
        features, centers, sizes, _, _ = self._decode_scene(
            batch_inputs_dict, batch_data_samples)
        predictions = self.bbox_head.predict(
            features, batch_data_samples, batch_inputs_dict,
            refined_query_xyz=centers, initial_query_sizes=sizes, **kwargs)
        return self.add_pred_to_datasample(batch_data_samples, predictions)

    def _forward(self, batch_inputs_dict: dict,
                 batch_data_samples: SampleList) -> dict:
        features, centers, sizes, _, _ = self._decode_scene(
            batch_inputs_dict, batch_data_samples)
        return self.bbox_head(
            features, batch_inputs_dict, refined_query_xyz=centers,
            initial_query_sizes=sizes)
