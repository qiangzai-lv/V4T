_base_ = ['./igdet_scannet_recon_attn_fps_local.py']

# A3: global attention over the mean of the aligned VGGT feature levels.
model = dict(decoder_cfg=dict(cross_attn_type='global'))
