_base_ = ['./igdet_embodiedscan_aabb_selected97.py']

# 24 ScanNet and 24 3RScan scenes, with the same 40 frames for train and eval.
subset_dir = 'overfit_aabb/selected97_48scenes'
predict_pipeline = [
    dict(type='MultiViewPipeline', n_images=40, loading='uniform',
         load_cameras=True, allow_fewer_views=False,
         transforms=_base_.image_transforms),
    dict(type='PackNeRFDetInputs', keys=_base_.collect_keys),
]
train_pipeline = [dict(type='LoadAnnotations3D')] + predict_pipeline
test_pipeline = train_pipeline
overfit_dataset = dict(
    ann_file=f'{subset_dir}/embodiedscan_infos_overfit.pkl',
    scale_file=f'{subset_dir}/embodiedscan_scales_overfit.json',
    pipeline=train_pipeline)
# Use each fixed-view scene once per epoch, without the full-training wrapper.
train_dataloader = dict(dataset=dict(
    _base_.train_dataloader.dataset.dataset, _delete_=True, **overfit_dataset))
val_dataloader = dict(dataset=overfit_dataset)
test_dataloader = val_dataloader

randomness = dict(seed=1477175747)
train_cfg = dict(max_epochs=100, val_interval=10)
default_hooks = dict(
    checkpoint=dict(interval=10, save_best=None),
    logger=dict(interval=1))
custom_imports = dict(imports=['igdet', 'igdet.overfit_diagnostics'],
                      allow_failed_imports=False)
custom_hooks = [dict(
    type='OverfitQueryDiagnosticsHook',
    tensorboard_stats=True,
    export_scannet_ply=True,
    visualization_scenes=(
        'scannet/scene0101_01',
        'scannet/scene0419_01',
        'scannet/scene0479_01',
        '3rscan/a38a57d8-8a91-2e91-9237-0f8c220feef5',
        '3rscan/ddc73793-765b-241a-9ecd-b0cebb7cf916',
        '3rscan/c12890d8-d3df-2d0d-87cc-da303a47b893'))]
