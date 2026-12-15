"""Omega with direct, independent first-camera XYZ queries."""
import torch
from torch import nn

from vggt_omega.utils.pose_enc import encoding_to_camera
from .heads.query_xyz import QueryHead


def pixel_grid(h, w, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    return torch.stack(((x + 0.5) / w, (y + 0.5) / h), -1).reshape(1, 1, h * w, 2)


def to_camera(xyz, extrinsics):
    return xyz @ extrinsics[..., :3, :3].transpose(-1, -2) + extrinsics[..., None, :3, 3]


class OmegaQueryXYZ(nn.Module):
    def __init__(self, omega, decoder, chunk_size=4096):
        super().__init__()
        self.aggregator = omega.aggregator
        self.camera_head = omega.camera_head
        self.query_head = QueryHead(omega.dense_head.norm, **decoder)
        self.chunk_size = chunk_size

    def encode(self, images):
        if images.ndim == 4:
            images = images.unsqueeze(0)
        h, w = images.shape[-2:]
        ps = self.aggregator.patch_size
        if h % ps or w % ps:
            raise ValueError('Input size must be divisible by the patch size')
        tokens, start = self.aggregator(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose, camera = self.camera_head(tokens, start, return_tokens=True)
            extrinsics, _ = encoding_to_camera(pose, (h, w), build_intrinsics=False)
        memory = self.query_head.prepare(tokens, start, camera, (h // ps, w // ps))
        return dict(images=images, memory=memory, pose_enc=pose, extrinsics=extrinsics)

    def decode_queries(self, scene, uv):
        """UV [B,T,Q,2] in [0,1], pixel centres at ((x+.5)/W, (y+.5)/H)."""
        images = scene['images']
        b, t = images.shape[:2]
        if uv.ndim != 4 or uv.shape[:2] != (b, t) or uv.shape[-1] != 2 or not uv.shape[2]:
            raise ValueError('Expected [B,T,Q,2] source view queries')
        xyz, conf = self.query_head(images.flatten(0, 1), scene['memory'], uv.flatten(0, 1))
        xyz = xyz.view(b, t, -1, 3)
        with torch.autocast(device_type=images.device.type, enabled=False):
            local = to_camera(xyz, scene['extrinsics'])
        return dict(world_points=xyz, camera_points=local, depth=local[..., 2:],
                    depth_conf=conf.view(b, t, -1, 1), pose_enc=scene['pose_enc'])

    def decode_view(self, scene, frame_idx, uv):
        """Query just one view of a previously encoded clip with [B,Q,2] UV."""
        t = scene['images'].shape[1]
        if not 0 <= frame_idx < t:
            raise IndexError(frame_idx)
        camera, values, shapes, starts, wh = scene['memory']
        select = slice(frame_idx, None, t)
        memory = (camera[select], tuple(v[select].contiguous() for v in values), shapes, starts, wh)
        view = {key: scene[key][:, frame_idx:frame_idx + 1]
                for key in ('images', 'pose_enc', 'extrinsics')}
        out = self.decode_queries(dict(view, memory=memory), uv[:, None])
        return {key: value[:, 0] for key, value in out.items()}

    @torch.no_grad()
    def predict_dense(self, scene, chunk_size=None):
        """Only materialize full depth/confidence. Raw signed Z stays available."""
        images = scene['images']
        b, t, _, h, w = images.shape
        grid = pixel_grid(h, w, images.device).expand(b, t, -1, -1)
        parts = {'depth': [], 'depth_conf': []}
        for uv in grid.split(chunk_size or self.chunk_size, dim=2):
            out = self.decode_queries(scene, uv)
            for key in parts:
                parts[key].append(out[key].contiguous())
        return dict(pose_enc=scene['pose_enc'], **{
            key: torch.cat(xs, 2).view(b, t, h, w, 1) for key, xs in parts.items()
        })

    def forward(self, images, query_uv=None):
        if self.training and query_uv is None:
            raise ValueError('Sparse training requires query_uv')
        scene = self.encode(images)
        if query_uv is None:
            return self.predict_dense(scene)
        return self.decode_queries(scene, query_uv)
