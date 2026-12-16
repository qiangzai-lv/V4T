_base_ = ['./igdet_joint243_qwen3_06b.py']

from igdet.housecat6d_classes import JOINT246_CLASSES

class_names = JOINT246_CLASSES
model = dict(bbox_head=dict(
    n_classes=len(class_names),
    text_classifier=dict(
        embedding_path='data/pretrain/text_embeddings/joint246_qwen3_0.6b_1024.pth',
        class_names=class_names)))

# Allow existing manifests to serve packed sources alongside HouseCat6D PNGs.
train_pipeline = _base_.train_pipeline
test_pipeline = _base_.test_pipeline
train_pipeline[1]['unpacked_sources'] = ('graspclutter6d', 'housecat6d')
test_pipeline[1]['unpacked_sources'] = ('graspclutter6d', 'housecat6d')

# The outer RepeatDataset still repeats the entire mixture six times.
train_dataloader = dict(dataset=dict(dataset=dict(
    metainfo=dict(classes=class_names), house_split='train', house_repeat=3,
    pipeline=train_pipeline)))
val_dataloader = dict(dataset=dict(
    metainfo=dict(classes=class_names), house_split='val', pipeline=test_pipeline))
test_dataloader = dict(dataset=dict(
    metainfo=dict(classes=class_names), house_split='test', grasp_only=False,
    pipeline=test_pipeline))
