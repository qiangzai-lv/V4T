"""Export the ScanNet and 3RScan annotations used by the IGDet configs.

Run from the repository root with
    python -m tools.dataset_converters.filter_embodiedscan_sources
The original annotations, camera calibration and class IDs are preserved.
"""
import csv
import json
import pickle
import tempfile
from collections import Counter
from pathlib import Path


SOURCES = ('scannet', '3rscan')


def filter_split(data, scales):
    """Keep complete scenes and their corresponding camera scales in order."""
    scenes = [s for s in data['data_list']
              if s['sample_idx'].split('/')[0] in SOURCES]
    selected = {}
    for scene in scenes:
        sid = scene['sample_idx']
        entry = scales['scenes'][sid]
        if sid in selected or len(scene['images']) != len(entry['scales']):
            raise ValueError(f'Duplicate scene or inconsistent frame count: {sid}')
        selected[sid] = entry
    if not scenes:
        raise ValueError('No ScanNet or 3RScan scenes found')
    return dict(data, data_list=scenes), dict(scales, scenes=selected)


def export(source, output, splits):
    if output.exists():
        raise FileExistsError(output)
    stats = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'annotations'
        stage.mkdir()
        for split in splits:
            ann = f'embodiedscan_infos_{split}.pkl'
            scale = f'embodiedscan_scales_{split}.json'
            with (source / ann).open('rb') as stream:
                data = pickle.load(stream)
            scales = json.loads((source / scale).read_text())
            data, scales = filter_split(data, scales)
            with (stage / ann).open('wb') as stream:
                pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
            (stage / scale).write_text(json.dumps(scales, separators=(',', ':')))
            scenes = data['data_list']
            print(output.name, split, Counter(s['sample_idx'].split('/')[0]
                                               for s in scenes), flush=True)
            if split != 'test':
                counts, coverage = Counter(), Counter()
                for scene in scenes:
                    labels = [obj['bbox_label_3d'] for obj in scene['instances']]
                    counts.update(labels)
                    coverage.update(set(labels))
                stats[split] = counts, coverage
            if split == 'overfit':
                with (stage / 'scenes.csv').open('w', encoding='utf-8-sig', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['scene', 'frames', 'classes', 'instances'])
                    for s in scenes:
                        labels = [b['bbox_label_3d'] for b in s['instances']]
                        writer.writerow([s['sample_idx'], len(s['images']), len(set(labels)),
                                         len(labels)])
            categories = data['metainfo']['categories']
            del data, scales, scenes
        with (stage / 'class_counts.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['class_id', 'category', *(
                f'{split}_{key}' for split in stats for key in ('instances', 'scenes'))])
            for name, label in sorted(categories.items(), key=lambda item: item[1]):
                writer.writerow([label, name, *(c[label] for pair in stats.values() for c in pair)])
        stage.rename(output)


if __name__ == '__main__':
    root = Path('data/embodiedscan')
    for name in ('full_prepared_aabb_selected97', 'full_prepared_aabb'):
        export(root / name, root / f'{name}_scannet_3rscan', ('train', 'val', 'test'))
    subsets = root / 'overfit_aabb'
    export(subsets / 'selected97_72scenes', subsets / 'selected97_48scenes', ('overfit',))
