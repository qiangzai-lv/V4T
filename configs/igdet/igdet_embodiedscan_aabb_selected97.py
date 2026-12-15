_base_ = ['./igdet_scannet_recon_attn_fps.py']

import os

from igdet.embodiedscan_classes import SELECTED97_CLASSES

data_root = 'data/embodiedscan'
# Opt in with a mounted packed_v1 directory. Use full for OBS, pread for SFS.
tar_root = os.getenv('V4T_TAR_ROOT')
tar_read_mode = os.getenv('V4T_TAR_READ_MODE', 'full')
tar_cfg = (dict(root=tar_root, mode=tar_read_mode, image_root=data_root)
           if tar_root else None)
cache_root = os.getenv('V4T_TAR_CACHE_ROOT')
if tar_cfg and tar_read_mode == 'full' and cache_root:
    tar_cfg['cache_cfg'] = dict(
        root=cache_root,
        max_bytes=int(os.getenv('V4T_TAR_CACHE_GB', '96')) << 30,
        reserve_bytes=int(os.getenv('V4T_TAR_CACHE_RESERVE_GB', '20')) << 30)
ann_dir = 'full_prepared_aabb_selected97_scannet_3rscan'
dataset_type = 'MultiViewEmbodiedScanAABBDataset'
class_names = SELECTED97_CLASSES

model = dict(
    gt_points_dir=None,
    num_queries=900,
    bbox_head=dict(n_classes=len(class_names), gt_repeat_num=1,
                   class_aware_repeat=dict(max_repeat=4, min_iou=0.1),
                   size_logit_range=(-10., 5.)))

collect_keys = _base_.collect_keys + ['vggt_gt_scale']
image_transforms = [
    dict(type='LoadImageFromFile', color_type='color_ignore_orientation'),
    dict(type='Resize', scale=(320, 240), keep_ratio=True, interpolation='bicubic'),
]
train_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(type='MultiViewPipeline', n_images=40, load_cameras=True,
         allow_fewer_views=True, loading='random', transforms=image_transforms,
         tar_cfg=tar_cfg),
    dict(type='PackNeRFDetInputs', keys=collect_keys),
]
predict_pipeline = [
    dict(type='MultiViewPipeline', n_images=64, load_cameras=True,
         allow_fewer_views=True, loading='uniform', transforms=image_transforms,
         tar_cfg=tar_cfg),
    dict(type='PackNeRFDetInputs', keys=collect_keys),
]
test_pipeline = [dict(type='LoadAnnotations3D')] + predict_pipeline

train_dataloader = dict(dataset=dict(
    _delete_=True, type='RepeatDataset', times=6,
    dataset=dict(
        type=dataset_type, data_root=data_root,
        metainfo=dict(classes=class_names),
        ann_file=f'{ann_dir}/embodiedscan_infos_train.pkl',
        scale_file=f'{ann_dir}/embodiedscan_scales_train.json',
        pipeline=train_pipeline, test_mode=False, filter_empty_gt=True)))
val_dataloader = dict(dataset=dict(
    _delete_=True, type=dataset_type, data_root=data_root,
    metainfo=dict(classes=class_names),
    ann_file=f'{ann_dir}/embodiedscan_infos_val.pkl',
    scale_file=f'{ann_dir}/embodiedscan_scales_val.json',
    pipeline=test_pipeline, test_mode=True, load_eval_anns=True,
    filter_empty_gt=False))
# The public test split has no GT. Keep local evaluation on validation.
test_dataloader = val_dataloader

val_evaluator = dict(type='EmbodiedScanAABBMetric', iou_thr=[0.25, 0.5])
test_evaluator = val_evaluator
default_hooks = dict(checkpoint=dict(save_best=['embodiedscan_aabb/mAP_0.25']))
visualizer = dict(type='Visualizer', vis_backends=[
    dict(type='LocalVisBackend'), dict(type='TensorboardVisBackend')])
