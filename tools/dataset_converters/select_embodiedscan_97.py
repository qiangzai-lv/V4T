"""Export the Selected-97 detection task from trusted V2 annotations.

From the repository root:
    python -m tools.dataset_converters.select_embodiedscan_97

Rows carry their zero-based V2 row and raw category ID. Merging labels never
merges physical instances. The public test split stays unlabelled.
"""
import argparse
import csv
import json
import pickle
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from igdet.embodiedscan_classes import (EMBODIEDSCAN_CLASSES, SELECTED97_CLASSES,
                                       SELECTED97_MERGES)
from igdet.embodiedscan_geometry import SCALE_VERSION, frame_signature
from .clean_embodiedscan_mp3d import TRAIN, sha256, visible_rows


def make_mapping(categories):
    """Resolve names through raw metadata, including the non-detection IDs."""
    targets = {name: i for i, name in enumerate(SELECTED97_CLASSES)}
    if len(targets) != 97 or not set(EMBODIEDSCAN_CLASSES) <= categories.keys():
        raise ValueError('Expected the full EmbodiedScan category dictionary')
    if len(set(categories.values())) != len(categories):
        raise ValueError('Duplicate source label ID')
    mapping = {raw: targets.get(SELECTED97_MERGES.get(name, name))
               for name, raw in categories.items()}
    return targets, mapping


def select_scene(scene, mapping):
    """Filter GT in source order, preserving bbox IDs and frame order."""
    objects = scene['instances']
    frames = scene['images']
    if any('visible_instance_ids' in frame for frame in frames):
        visible_rows(scene)
    rows, selected = {}, []
    for i, obj in enumerate(objects):
        raw = obj['bbox_label_3d']
        label = mapping[raw]
        if label is not None:
            rows[i] = len(selected)
            selected.append(dict(obj, bbox_label_3d=label, v2_bbox_label_3d=raw,
                                 v2_instance_index=i))
    scene['instances'] = selected
    for frame in frames:
        if 'visible_instance_ids' in frame:
            frame['visible_instance_ids'] = [
                rows[i] for i in frame['visible_instance_ids'] if i in rows]


def convert_split(data, split, scales):
    meta = data['metainfo']
    categories = meta['categories']
    targets, mapping = make_mapping(categories)
    names = {raw: name for name, raw in categories.items()}
    if scales['version'] != SCALE_VERSION:
        raise ValueError('Unsupported camera scale version')
    counts, scenes, merged = Counter(), Counter(), Counter()
    seen = set()
    nonempty = 0
    for scene in data['data_list']:
        sid = scene['sample_idx']
        if sid in seen:
            raise ValueError(f'Duplicate scene: {sid}')
        seen.add(sid)
        poses = [frame['cam2global'] for frame in scene['images']]
        entry = scales['scenes'][sid]
        if (not poses or len(poses) != len(entry['scales'])
                or frame_signature(scene, poses) != entry['frame_signature']):
            raise ValueError(f'Camera or scale mismatch: {sid}')
        if split == 'test':
            if 'instances' in scene:
                raise ValueError(f'Expected unlabelled test split: {sid}')
            continue
        select_scene(scene, mapping)
        labels = [obj['bbox_label_3d'] for obj in scene['instances']]
        counts.update(labels)
        scenes.update(set(labels))
        nonempty += bool(labels)
        for obj in scene['instances']:
            source = names[obj['v2_bbox_label_3d']]
            if source in SELECTED97_MERGES:
                merged[source] += 1
    meta['categories'] = targets
    summary = dict(scenes=len(seen), labelled=split != 'test')
    if split != 'test':
        summary.update(nonempty=nonempty, instances=sum(counts.values()),
                       classes=len(counts), merged=dict(merged))
    return summary, counts, scenes


def generate(source, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {output}')
    reference = json.loads((source / 'summary.json').read_text())
    hashes = {**reference['source_sha256'], TRAIN: reference['clean_train_sha256']}
    summary = dict(source=str(source.resolve()), source_sha256=hashes,
                   output_sha256={}, splits={}, merges=SELECTED97_MERGES)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'annotations'
        stage.mkdir()
        stats = {}
        for split in ('train', 'val', 'test'):
            ann = f'embodiedscan_infos_{split}.pkl'
            scale = f'embodiedscan_scales_{split}.json'
            shutil.copyfile(source / scale, stage / scale)
            if sha256(stage / scale) != hashes[scale] or sha256(source / ann) != hashes[ann]:
                raise ValueError(f'{split}: V2 input checksum mismatch')
            with (source / ann).open('rb') as f:
                data = pickle.load(f)
            categories = data['metainfo']['categories']
            if split == 'train':
                summary['v2_categories'] = categories
                summary['categories'], summary['v2_to_selected97'] = make_mapping(categories)
            elif categories != summary['v2_categories']:
                raise ValueError(f'{split}: inconsistent V2 category metadata')
            scales = json.loads((stage / scale).read_text())
            results, counts, scenes = convert_split(data, split, scales)
            summary['splits'][split] = results
            stats[split] = counts, scenes
            with (stage / ann).open('wb') as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            del data
            summary['output_sha256'][ann] = sha256(stage / ann)
            summary['output_sha256'][scale] = hashes[scale]
            print(split, results, flush=True)
        with (stage / 'class_counts.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['class_id', 'category', 'train_instances', 'train_scenes',
                             'val_instances', 'val_scenes'])
            for i, name in enumerate(SELECTED97_CLASSES):
                writer.writerow([i, name, *(v[i] for v in (*stats['train'], *stats['val']))])
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        stage.rename(output)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path('data/embodiedscan')
    parser.add_argument('--input-dir', type=Path, default=root / 'full_prepared_aabb_clean_v2')
    parser.add_argument('--output-dir', type=Path, default=root / 'full_prepared_aabb_selected97')
    args = parser.parse_args()
    generate(args.input_dir, args.output_dir)
