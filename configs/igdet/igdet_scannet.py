_base_ = ['../_base_/default_runtime.py']

import torch
try:
    import torch_npu  # noqa: F401
    _dist_backend_ = 'hccl' if torch.npu.is_available() else 'nccl'
except ImportError:
    _dist_backend_ = 'nccl'
env_cfg = dict(dist_cfg=dict(backend=_dist_backend_))

custom_imports = dict(imports=['igdet'], allow_failed_imports=False)

data_root = 'data/ScanNet_processed_v2'
gt_points_dir = f'{data_root}/points'
vggt_omega_checkpoint = 'data/pretrain/vggt_omega_1b_512.pt'

_token_dim_ = 512
_decoder_layer_num = 4
model = dict(
    type='IGDet',
    vggt_omega_checkpoint=vggt_omega_checkpoint,
    vggt_lora_cfg=dict(
        enabled=True,
        block_indices=[3, 4, 10, 11, 16, 17, 22, 23],
        branches=['frame_blocks', 'inter_frame_blocks'],
        target_modules=['attn.qkv', 'attn.proj'],
        rank=8,
        alpha=16,
        dropout=0.0,
        gradient_checkpointing=True,
        checkpoint_start_block=3),
    data_preprocessor=dict(
        type='IGDetDataPreprocessor',
        bgr_to_rgb=True,
        pad_size_divisor=16,
        pad_value=0),
    decoder_cfg=dict(
        dec_nhead=4,
        dec_ffn_dim=_token_dim_,
        dec_dropout=0.1,
        dec_nlayers=_decoder_layer_num
    ),
    deformable_num_points=4,
    gt_points_dir=gt_points_dir,
    supervise_camera_head=True,
    camera_loss_cfg=dict(
        weight=5.0,
        loss_type='l1',
        gamma=0.6,
        weight_trans=1.0,
        weight_rot=1.0,
        weight_focal=0.5,
        min_valid_points=100),
    bbox_head=dict(
        type='IGDetHead',
        n_classes=18,
        n_levels=_decoder_layer_num,
        n_channels=_token_dim_,
        n_reg_outs=6,
        pts_assign_threshold=27,
        pts_center_threshold=18,
        mlp_dropout=0.3,
        cls_loss=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        matcher_cost_weights=dict(
            cls=2.0,
            center=1.0,
            size=1.0,
            giou=2.0
        ),
        loss_weights=dict(
            center_loss=2.0,
            size_loss=1.0,
            cls_loss=2.0,
            iou_loss=2.0
        ),
        if_v2_head=True,
        matcher='repeated_hungarian',
        gt_repeat_num=5,
        size_logit_range=(-5.0, 5.0),
        loss_layer_ids=list(range(_decoder_layer_num))
    ),
    num_queries=256,
    token_dim=_token_dim_,
    train_cfg=dict(),
    test_cfg=dict(nms_pre=1000, iou_thr=.25, score_thr=.01)
)

# dataset
dataset_type = 'MultiViewScanNetDataset'

class_names = [
    'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window', 'bookshelf',
    'picture', 'counter', 'desk', 'curtain', 'refrigerator', 'showercurtrain',
    'toilet', 'sink', 'bathtub', 'garbagebin'
]

train_collect_keys = [
    'img', 'gt_bboxes_3d', 'gt_labels_3d', 'pose_matrix', 'axis_align_matrix',
    'gt_depth_valid_masks', 'gt_extrinsics_vggt', 'gt_intrinsics', 'vggt_gt_scale'
]

test_collect_keys = [
    'img', 'gt_bboxes_3d', 'gt_labels_3d', 'pose_matrix',
    'axis_align_matrix'
]

train_input_modality = dict(
    use_camera=True,
    use_depth=True,
    use_lidar=False,
    use_neuralrecon_depth=False,
    use_ray=False)

test_input_modality = dict(
    use_camera=True,
    use_depth=False,
    use_lidar=False,
    use_neuralrecon_depth=False,
    use_ray=False)

train_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(
        type='MultiViewPipeline',
        n_images=40,
        transforms=[
            dict(type='LoadImageFromFile', file_client_args=dict(backend='disk')),
            dict(type='Resize', scale=(320, 240), keep_ratio=True, interpolation='bicubic'),
        ],
        loading='random',
        depth_scale=1000.0
    ),
    dict(
        type='BuildVGGTGroundTruth',
        points_root=gt_points_dir,
        num_point_features=6,
        max_depth=30.0),
    dict(type='LoadFirstFramePose'),
    dict(type='PackNeRFDetInputs', keys=train_collect_keys)
]

test_pipeline = [
    dict(type='LoadAnnotations3D'),
    dict(
        type='MultiViewPipeline',
        n_images=128,
        transforms=[
            dict(type='LoadImageFromFile', file_client_args=dict(backend='disk')),
            dict(type='Resize', scale=(320, 240), keep_ratio=True, interpolation='bicubic'),
        ],
        loading='uniform'
    ),
    dict(type='LoadFirstFramePose'),
    dict(type='PackNeRFDetInputs', keys=test_collect_keys)
]

train_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='RepeatDataset',
        times=6,
        dataset=dict(
            type=dataset_type,
            data_root=data_root,
            ann_file='scannet_infos_train_mvod.pkl',
            pipeline=train_pipeline,
            modality=train_input_modality,
            test_mode=False,
            filter_empty_gt=True,
            box_type_3d='Depth',
            metainfo=dict(classes=class_names))))

backend_args = None

val_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MultiViewScanNetDataset',
        data_root=data_root,
        ann_file='scannet_infos_val_mvod.pkl',
        modality=test_input_modality,
        load_eval_anns=True,
        filter_empty_gt=False,
        box_type_3d='Depth',
        metainfo=dict(classes=class_names),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(type='IndoorMetric', iou_thr=[0.25, 0.5])
test_evaluator = val_evaluator

# train cfg
_warm_epoch = 0
_max_epoch = 200
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=_max_epoch, val_interval=2)
test_cfg = dict()
val_cfg = dict()

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=2.5e-4,
        weight_decay=1e-4
    ),
    clip_grad=dict(max_norm=35., norm_type=2)
)

param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=_max_epoch - 1,  # max_epochs - 1
        eta_min=1e-6,
        by_epoch=True,
        begin=_warm_epoch,
        end=_max_epoch
    )
]

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', save_best=['mAP_0.25'], rule='greater', interval=2, max_keep_ckpts=4),
    logger=dict(type='LoggerHook', interval=10)
)

find_unused_parameters = True
