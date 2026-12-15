_base_ = ['./igdet_scannet.py']

custom_imports = dict(imports=['igdet.joint_data', 'igdet.joint'])
model = dict(
    type='JointIGDet',
    query_init='fps',
    vggt_omega_checkpoint='work_dirs/vggt_omega_scannet_query_xyz/checkpoints/checkpoint_27.pt',
    vggt_lora_cfg=None,  # LoRA configuration and adapters come from the snapshot.
    decoder_cfg=dict(dec_ffn_dim=2048),
    bbox_head=dict(batch_pos_reduction=True),
    recon_weight=1.,
    intrinsics_warmup_ratio=.1)

train_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(type='JointScanNetViews', n_images=40, loading='random', size=(512, 384),
         crop=dict(probability=.5, min_scale=.95, max_offset=.01),
         photo=dict(color_jitter=dict(brightness=.4, contrast=.4, saturation=.3,
                                      hue=.05, p=.8),
                    gray_scale=True, gau_blur=False, jpeg_compression=.1,
                    low_res_blur=.05, low_res_blur_min_ratio=.75),
         shared_prob=.95,
         reconstruction=dict(num_global=5, num_overlap=4,
                             sampling=dict(grid=(16, 22), boundary=96, tracks=64, threshold=.05))),
    dict(type='PackJointInputs', keys=_base_.collect_keys)]
test_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(type='JointScanNetViews', n_images=64, loading='uniform', size=(512, 384)),
    dict(type='PackJointInputs', keys=_base_.collect_keys)]
train_dataloader = dict(
    dataset=dict(_base_.train_dataloader.dataset.dataset, _delete_=True, pipeline=train_pipeline),
    prefetch_factor=1)
train_cfg = dict(val_interval=1)
val_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_dataloader = val_dataloader
val_evaluator = dict(collect_device='npu')
test_evaluator = val_evaluator
optim_wrapper = dict(paramwise_cfg=dict(custom_keys={
    'vggt_encoder.aggregator': dict(lr_mult=.04),
    'vggt_encoder.camera_head': dict(lr_mult=.012),
    'vggt_encoder.query_head': dict(lr_mult=.04),
    'vggt_encoder.query_head.xyz': dict(lr_mult=.02),
}))
custom_hooks = [dict(type='JointProgressHook', root=_base_.data_root)]
visualizer = dict(type='Visualizer', vis_backends=[dict(type='LocalVisBackend'),
                                                   dict(type='TensorboardVisBackend')])
env_cfg = dict(mp_cfg=dict(mp_start_method='spawn'))
