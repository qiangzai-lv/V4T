_base_ = ['./igdet_scannet200_3rscan_qwen3_06b.py']

from igdet.graspclutter6d_classes import JOINT243_CLASSES

class_names = JOINT243_CLASSES
model = dict(bbox_head=dict(
    n_classes=len(class_names),
    text_classifier=dict(
        embedding_path='data/pretrain/text_embeddings/joint243_qwen3_0.6b_1024.pth',
        class_names=class_names)))

# Existing two-source TAR manifests can still serve the indoor datasets.
train_pipeline = _base_.train_pipeline
test_pipeline = _base_.test_pipeline
train_pipeline[1]['unpacked_sources'] = ('graspclutter6d',)
test_pipeline[1]['unpacked_sources'] = ('graspclutter6d',)

# The indoor validation splits remain untouched. Test only the held-out
# GraspClutter6D scenes, not a second copy of the indoor validation set.
train_dataloader = dict(dataset=dict(dataset=dict(
    metainfo=dict(classes=class_names), grasp_split='train', pipeline=train_pipeline)))
val_dataloader = dict(dataset=dict(
    metainfo=dict(classes=class_names), grasp_split='val', pipeline=test_pipeline))
test_dataloader = dict(dataset=dict(
    metainfo=dict(classes=class_names), grasp_split='test', grasp_only=True,
    pipeline=test_pipeline))
