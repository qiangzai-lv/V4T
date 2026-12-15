"""Omega supervision on normalized sparse GT, with an explicit reprojection term."""
import torch
from torch.nn import functional as F

from losses.base_loss.camera import compute_camera_loss
from losses.base_loss.depth import _clamp_regression_loss_with_positive_tail_gradient
from losses.loss import MultitaskLoss
from vggt_omega.utils.pose_enc import encoding_to_camera


def masked_mean(x, mask, minimum=1):
    count = mask.sum()
    total = torch.where(mask, x, 0.).sum()
    return total / count.clamp_min(1) * (count >= minimum)


def regression_weights(cfg, target, mean):
    inverse = target.clamp_min(0.1 * mean[..., None]).add(1e-6).reciprocal().clamp(.1, 10)
    return cfg['abs_l1_loss_ratio'] + cfg['rel_l1_loss_ratio'] * inverse


def project_uv(local, k, height, width):
    # Negative Z is still supervised by signed depth and XYZ. Projection is
    # only meaningful for points in front of the camera.
    pixels = local @ k.transpose(-1, -2)
    return pixels[..., :2] / local[..., 2:].clamp_min(.01) / local.new_tensor([width, height])


class QueryLoss(MultitaskLoss):
    def __init__(self, reprojection_weight, **kwargs):
        super().__init__(**kwargs)
        self.reprojection_weight = reprojection_weight
        if self.normalize_predictions or self.normalize_gt != 'global':
            raise ValueError('QueryDataset supplies globally normalized GT')
        if not (self.depth['use_conf_loss'] and self.depth['add_separate_reg_loss']
                and self.depth['apply_aux_loss_to_synthetic_only']):
            raise ValueError('Expected ScanNet confidence and separate regression settings')

    def forward(self, predictions, batch, schedule_progress):
        out = compute_camera_loss(predictions, batch, pairwise_loss_fn=self.pairwise_loss,
                                  **self.camera)
        seq = batch['valid_seq_mask'] & batch['depth_train_mask']
        valid = batch['query_valid'] & seq[:, None, None]
        target, mean = batch['query_depth'], batch['depth_mean']
        depth = predictions['depth'].squeeze(-1)
        conf = predictions['depth_conf'].squeeze(-1)
        cfg = self.depth
        minimum = cfg['min_valid_pts'] + 1
        diff = depth - target
        error = diff.abs() * regression_weights(cfg, target, mean)
        reg = _clamp_regression_loss_with_positive_tail_gradient(error, diff, cfg['max_pixel_loss'])
        conf_error = cfg.get('conf_gamma', 1.) * error * conf - cfg['conf_alpha'] * conf.log()
        out['loss_conf_depth'] = masked_mean(conf_error.clamp_max(cfg['max_pixel_loss']), valid, minimum)
        out['loss_reg_depth'] = masked_mean(reg, valid, minimum)
        out['loss_depth'] = out['loss_conf_depth'] + cfg['separate_reg_loss_weight'] * out['loss_reg_depth']

        xyz_error = predictions['world_points'] - batch['query_xyz']
        weights = regression_weights(self.point, target, mean)
        point = (xyz_error.abs() * weights[..., None]).clamp_max(self.point['max_pixel_loss'])
        out['loss_point'] = masked_mean(point.mean(-1), valid, self.point['min_valid_pts'] + 1)

        tracks = batch['query_tracks']
        slots = tracks.shape[-1]
        tracked = tracks & valid[..., -slots:]
        pairs = tracked[:, 1:] & tracked[:, :1]
        residual = xyz_error[..., -slots:, :]
        delta = (residual[:, 1:] - residual[:, :1]).abs().clamp_max(self.track['max_pixel_loss'])
        out['consistency_valid_count'] = pairs.sum()
        out['loss_consistency'] = masked_mean(delta.mean(-1), pairs, self.track['min_valid_pixels'])

        h, w = batch['images'].shape[-2:]
        k = batch['intrinsics']
        if schedule_progress >= self.intrinsics_warmup_ratio:
            _, predicted = encoding_to_camera(predictions['pose_enc'], (h, w))
            k = torch.cat([predicted[..., :2], k[..., 2:]], dim=-1)
        if 'ids' in batch:
            # Camera loss covers the full scene. Only decoded views have UV targets.
            k = k.gather(1, batch['ids'][..., None, None].expand(-1, -1, 3, 3))
        uv = project_uv(predictions['camera_points'], k, h, w)
        uv_error = F.smooth_l1_loss(uv, batch['query_uv'], reduction='none').mean(-1)
        out['loss_uv'] = masked_mean(uv_error, valid & (depth > .01))
        out['loss_objective'] = (self.camera_weight * out['loss_camera']
                                 + self.depth_weight * out['loss_depth']
                                 + self.point_weight * out['loss_point']
                                 + self.track_weight * out['loss_consistency']
                                 + self.reprojection_weight * out['loss_uv'])
        with torch.no_grad():
            out['nonpositive_ratio'] = masked_mean((depth <= 0).float(), valid)
            out['abs_rel'] = masked_mean(diff.abs() / target.clamp_min(1e-6), valid)
            out['d1'] = masked_mean(((depth > target / 1.25) & (depth < target * 1.25)).float(), valid)
        return out
