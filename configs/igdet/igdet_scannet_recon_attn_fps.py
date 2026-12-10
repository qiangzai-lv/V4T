_base_ = ['./igdet_scannet.py']

model = dict(
    query_init='recon_attn_fps',
    vggt_lora_cfg=dict(enabled=False, gradient_checkpointing=False),
)
