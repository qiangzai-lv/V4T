_base_ = ['./igdet_scannet200_qwen3_06b.py']

import os

from igdet.scannet200_classes import JOINT_CLASSES

custom_imports = dict(imports=['igdet.joint_scan'], allow_failed_imports=False)
class_names = JOINT_CLASSES
dataset_type = 'JointScanDataset'
data_root = os.getenv('V4T_DATA_ROOT', 'data/embodiedscan')
model = dict(
    gt_points_dir=None,
    bbox_head=dict(
        n_classes=len(class_names),
        text_classifier=dict(
            embedding_path='data/pretrain/text_embeddings/scannet200_3rscan_qwen3_0.6b_1024.pth',
            class_names=class_names)))

# A single packed_v1 manifest serves both scannet/<scene> and 3rscan/<uuid>.
tar_root = os.getenv('V4T_TAR_ROOT')
tar_mode = os.getenv('V4T_TAR_READ_MODE', 'full')
cache_root = os.getenv('V4T_TAR_CACHE_ROOT')
tar_cfg = dict(root=tar_root, image_root=data_root, mode=tar_mode) if tar_root else None
if tar_cfg and tar_mode == 'full' and cache_root:
    tar_cfg['cache_cfg'] = dict(
        root=cache_root,
        max_bytes=int(os.getenv('V4T_TAR_CACHE_GB', '96')) << 30,
        reserve_bytes=int(os.getenv('V4T_TAR_CACHE_RESERVE_GB', '20')) << 30)

collect_keys = _base_.collect_keys + ['vggt_gt_scale']
image_transforms = [
    dict(type='LoadImageFromFile', color_type='color_ignore_orientation'),
    dict(type='Resize', scale=(320, 240), keep_ratio=True, interpolation='bicubic'),
]
train_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(type='MultiViewPipeline', n_images=40, loading='random', load_cameras=True,
         transforms=image_transforms, tar_cfg=tar_cfg),
    dict(type='PackNeRFDetInputs', keys=collect_keys),
]
test_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(type='MultiViewPipeline', n_images=64, loading='uniform', load_cameras=True,
         transforms=image_transforms, tar_cfg=tar_cfg),
    dict(type='PackNeRFDetInputs', keys=collect_keys),
]
common = dict(type=dataset_type, data_root=data_root, metainfo=dict(classes=class_names),
              mapping_file='joint200/3rscan_native_aabb/mapping.json')
train_dataloader = dict(dataset=dict(
    _delete_=True, type='RepeatDataset', times=6,
    dataset=dict(**common, pipeline=train_pipeline,
                 scan_ann_file='joint200/scannet200/scannet200_infos_train_mvod.pkl',
                 scan_scale_file='joint200/scannet200/scannet200_scales_train.json',
                 ann_file='joint200/3rscan_native_aabb/3rscan_infos_train.pkl',
                 scale_file='joint200/3rscan_native_aabb/3rscan_scales_train.json')))
val_dataloader = dict(dataset=dict(
    **common, _delete_=True, pipeline=test_pipeline, test_mode=True,
    scan_ann_file='joint200/scannet200/scannet200_infos_val_mvod.pkl',
    scan_scale_file='joint200/scannet200/scannet200_scales_val.json',
    ann_file='joint200/3rscan_native_aabb/3rscan_infos_val.pkl',
    scale_file='joint200/3rscan_native_aabb/3rscan_scales_val.json'))
test_dataloader = val_dataloader
val_evaluator = dict(type='JointScanMetric')
test_evaluator = val_evaluator
default_hooks = dict(checkpoint=dict(save_best=['joint_scan/mAP_0.25']))
param_scheduler = [
    dict(type='LinearLR', start_factor=0.05, by_epoch=False, begin=0, end=9),
    *_base_.param_scheduler,
]
