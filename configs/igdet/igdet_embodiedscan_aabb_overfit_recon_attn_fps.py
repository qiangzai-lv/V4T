_base_ = ['./igdet_embodiedscan_aabb.py']

work_dir = 'work_dirs/overfit_embodiedscan_aabb_recon_attn_fps'
subset_dir = 'overfit_aabb/overfit_embodiedscan_aabb_8npu_20261209_194041'
randomness = dict(seed=1477175747)

overfit_dataset = dict(
    ann_file=f'{subset_dir}/embodiedscan_infos_overfit.pkl',
    scale_file=f'{subset_dir}/embodiedscan_scales_overfit.json')

train_dataloader = dict(dataset=overfit_dataset)
val_dataloader = dict(dataset=overfit_dataset)
test_dataloader = val_dataloader

train_cfg = dict(max_epochs=100, val_interval=10)
default_hooks = dict(checkpoint=dict(interval=10, save_best=None))
custom_imports = dict(imports=['igdet', 'igdet.overfit_diagnostics'],
                      allow_failed_imports=False)
custom_hooks = [dict(type='OverfitQueryDiagnosticsHook')]
