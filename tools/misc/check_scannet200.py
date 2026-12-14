"""Check all converted PKLs, load real views and test the ScanNet200 metric.

Run from the repository root with python -m tools.misc.check_scannet200.
"""
import pickle
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config

from igdet.scannet200_classes import CLASS_NAMES, DETECTION_CLASSES
from mmdet3d.registry import DATASETS, METRICS
from mmdet3d.structures import DepthInstance3DBoxes
from mmdet3d.utils import register_all_modules


def check_split(root, split):
    with (root / f'scannet_infos_{split}_mvod.pkl').open('rb') as f:
        source = pickle.load(f)['data_list']
    with (root / 'scannet200' / f'scannet200_infos_{split}_mvod.pkl').open('rb') as f:
        target = pickle.load(f)
    assert target['metainfo']['categories'] == dict(zip(CLASS_NAMES, range(198)))
    assert len(source) == len(target['data_list'])
    counts = np.zeros(198, dtype=int)
    for old, new in zip(source, target['data_list']):
        assert old.keys() == new.keys()
        for key in old.keys() - {'instances'}:
            np.testing.assert_array_equal(old[key], new[key], err_msg=old['img_paths'][0])
        instances = new['instances']
        assert len({obj['instance_id'] for obj in instances}) == len(instances)
        for obj in instances:
            box = np.asarray(obj['bbox_3d'])
            assert box.shape == (6,) and np.isfinite(box).all() and (box[3:] > 0).all()
            label = obj['bbox_label_3d']
            assert 0 <= label < 198
            counts[label] += 1
    if split == 'test':
        assert not counts.any()
    print(split, len(source), 'scans,', counts.sum(), 'boxes,',
          np.count_nonzero(counts), 'supported classes')
    return counts


def check_metric(cfg):
    metric = METRICS.build(cfg.val_evaluator)
    metric.dataset_meta = dict(classes=CLASS_NAMES)
    assert f'{metric.prefix}/mAP_0.25' in cfg.default_hooks.checkpoint.save_best
    groups = ('head', 'common', 'tail')
    labels = [next(i for i, row in enumerate(DETECTION_CLASSES) if row[2] == group)
              for group in groups]
    boxes = DepthInstance3DBoxes(torch.ones(3, 6), box_dim=6, with_yaw=False)
    gt = dict(gt_labels_3d=np.array(labels), gt_bboxes_3d=boxes)
    # Miss one supported class and predict one class with no GT in this split.
    unsupported = next(i for i in range(198) if i not in labels)
    pred = dict(labels_3d=torch.tensor(labels[:2] + [unsupported]),
                scores_3d=torch.ones(3), bboxes_3d=boxes)
    scores = metric.compute_metrics([(gt, pred)])
    for threshold in ('0.25', '0.50'):
        np.testing.assert_allclose(scores[f'mAP_{threshold}'], 2 / 3)
        for group, expected in zip(groups, (1., 1., 0.)):
            assert scores[f'{group}_mAP_{threshold}'] == expected


def main():
    register_all_modules()
    cfg = Config.fromfile('configs/igdet/igdet_scannet200.py')
    check_metric(cfg)
    for split, spec in [('train', cfg.train_dataloader.dataset.dataset),
                        ('val', cfg.val_dataloader.dataset), ('test', None)]:
        counts = check_split(Path(cfg.data_root), split)
        if spec is None:
            continue
        dataset = DATASETS.build(spec)
        np.testing.assert_array_equal(dataset.num_ins_per_cat, counts)
        sample = dataset[0]['data_samples']
        gt = sample.gt_instances_3d
        assert len(gt.labels_3d) == len(gt.bboxes_3d)
        assert ((gt.labels_3d >= 0) & (gt.labels_3d < 198)).all()
        print(split, 'loaded', sample.metainfo['scene_id'], 'with', len(gt.labels_3d), 'boxes')
        del dataset
    print('ScanNet200 checks passed')


if __name__ == '__main__':
    main()
