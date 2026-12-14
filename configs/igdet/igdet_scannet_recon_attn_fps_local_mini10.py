_base_ = ['./igdet_scannet_recon_attn_fps_local.py']

subset_dir = 'subsets/mini10_seed42'
train_dataloader = dict(dataset=dict(
    dataset=dict(ann_file=f'{subset_dir}/scannet_infos_train_mvod.pkl')))
val_dataloader = dict(dataset=dict(
    ann_file=f'{subset_dir}/scannet_infos_val_mvod.pkl'))
test_dataloader = val_dataloader

randomness = dict(seed=42)
train_cfg = dict(val_interval=5)
default_hooks = dict(
    checkpoint=dict(interval=10, max_keep_ckpts=2),
    logger=dict(interval=5))
