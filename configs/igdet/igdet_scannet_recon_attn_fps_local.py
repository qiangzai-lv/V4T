_base_ = ['./igdet_scannet.py']

model = dict(
    query_init='recon_attn_fps',
    fast_recon_sampling=True,
    bbox_head=dict(batch_pos_reduction=True),
    vggt_lora_cfg=dict(enabled=False, gradient_checkpointing=False),
)

# Gather via HCCL to avoid temporary result files on the shared filesystem.
val_evaluator = dict(collect_device='npu')
test_evaluator = val_evaluator
