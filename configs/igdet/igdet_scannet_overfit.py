_base_ = ['./igdet_scannet.py']

# Indices in scannet_infos_train_mvod.pkl. The 48 scans cover all 18 classes
# and give six scenes per rank with eight ranks.
overfit_scene_indices = dict(
    scene0515_01=18,
    scene0673_04=68,
    scene0517_02=101,
    scene0101_00=168,
    scene0392_01=217,
    scene0521_00=268,
    scene0279_01=368,
    scene0419_00=379,
    scene0181_01=396,
    scene0477_01=474,
    scene0276_01=597,
    scene0640_02=726,
    scene0547_01=761,
    scene0000_00=827,
    scene0590_00=929,
    scene0054_00=1090,
    scene0416_01=1167,
    scene0642_01=1188,
    scene0448_01=148,
    scene0509_02=162,
    scene0092_03=211,
    scene0166_02=237,
    scene0220_02=485,
    scene0570_02=513,
    scene0247_01=534,
    scene0250_01=539,
    scene0336_00=559,
    scene0603_00=567,
    scene0137_01=583,
    scene0270_02=587,
    scene0698_00=601,
    scene0051_01=604,
    scene0116_01=631,
    scene0296_01=642,
    scene0040_01=654,
    scene0335_00=717,
    scene0676_01=755,
    scene0394_00=845,
    scene0679_00=867,
    scene0472_02=999,
    scene0576_00=1017,
    scene0487_00=1028,
    scene0341_00=1043,
    scene0516_00=1081,
    scene0529_00=1103,
    scene0539_00=1125,
    scene0540_02=1130,
    scene0340_00=1135,
)

# Reuse the training transforms with fixed views so the first camera matches.
train_pipeline = [
    _base_.train_pipeline[0],
    dict(_base_.train_pipeline[1], loading='uniform'),
    *_base_.train_pipeline[2:],
]
test_pipeline = train_pipeline

_overfit_dataset = dict(
    _base_.train_dataloader.dataset.dataset,
    indices=list(overfit_scene_indices.values()),
    filter_empty_gt=False,
    pipeline=train_pipeline,
)
train_dataloader = dict(
    num_workers=2,
    sampler=dict(shuffle=False),
    dataset=dict(_overfit_dataset, _delete_=True),
)
val_dataloader = dict(
    num_workers=2,
    dataset=dict(
        _overfit_dataset, _delete_=True, test_mode=True, load_eval_anns=True),
)
test_dataloader = val_dataloader

randomness = dict(seed=42)
_max_epoch = 60
_val_interval = 5
train_cfg = dict(max_epochs=_max_epoch, val_interval=_val_interval)
param_scheduler = [
    dict(_base_.param_scheduler[0], T_max=_max_epoch - 1, end=_max_epoch),
]
default_hooks = dict(
    logger=dict(interval=6),
    checkpoint=dict(interval=_val_interval, max_keep_ckpts=2),
)
