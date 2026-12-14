_base_ = ['./igdet_scannet_recon_attn_fps_local.py']

from igdet.scannet200_classes import CLASS_NAMES

class_names = CLASS_NAMES
dataset_type = 'MultiViewScanNet200Dataset'
model = dict(bbox_head=dict(n_classes=len(class_names), gt_repeat_num=1))

train_dataloader = dict(dataset=dict(dataset=dict(
    type=dataset_type, metainfo=dict(classes=class_names),
    ann_file='scannet200/scannet200_infos_train_mvod.pkl')))
val_dataloader = dict(dataset=dict(
    type=dataset_type, metainfo=dict(classes=class_names),
    ann_file='scannet200/scannet200_infos_val_mvod.pkl'))
# As in the ScanNet18 baseline, local test evaluates the labeled validation split.
test_dataloader = val_dataloader

val_evaluator = dict(type='ScanNet200Metric')
test_evaluator = val_evaluator
default_hooks = dict(checkpoint=dict(save_best=['scannet200/mAP_0.25']))
