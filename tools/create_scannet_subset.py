"""Build fixed ScanNet Mini10 splits without copying images or point clouds."""
import argparse
import csv
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


# Number of scans and minimum number of distinct rooms per class.
SPLITS = {'train': (120, 5), 'val': (32, 3)}
DENSITY_BINS = [6, 11, 21]


def scene_id(scan):
    return Path(scan['img_paths'][0]).parent.name


def select_scans(scans, counts, size, min_rooms, seed, trials):
    """Match instance counts, class presence and object-density histograms."""
    rooms = np.array([scene_id(s).rsplit('_', 1)[0] for s in scans])
    if len(set(rooms)) < size:
        raise ValueError(f'Need {size} distinct rooms')
    density = np.digitize(counts.sum(axis=1), DENSITY_BINS)
    features = np.column_stack((counts, counts > 0, np.eye(4)[density]))
    target = features.mean(axis=0) * size
    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(trials):
        ids = rng.choice(len(scans), size, replace=False)
        if len(set(rooms[ids])) < size:
            # Keep the first scan per room in a fresh random ordering.
            order = rng.permutation(len(scans))
            first = np.unique(rooms[order], return_index=True)[1]
            ids = order[np.sort(first)[:size]]
        observed = features[ids].sum(axis=0)
        n = counts.shape[1]
        if observed[n:2 * n].min() < min_rooms:
            continue
        score = np.mean((observed - target)**2 / np.where(target > 0, target, 1))
        if score < best_score:
            best, best_score = ids, score
    if best is None:
        raise ValueError(f'No subset covers every class in >= {min_rooms} rooms')
    return best


def generate(root, dest, seed, trials):
    info = dict(seed=seed, trials=trials, density_bins=DENSITY_BINS,
                numpy_version=np.__version__, splits={})
    stats = {}
    used_rooms = set()
    for split, (size, min_rooms) in SPLITS.items():
        filename = f'scannet_infos_{split}_mvod.pkl'
        with (root / filename).open('rb') as f:
            source = pickle.load(f)
        categories = source['metainfo']['categories']
        names = sorted(categories, key=categories.get)
        if [categories[name] for name in names] != list(range(18)):
            raise ValueError(f'Unexpected ScanNet categories in {filename}')
        if stats and names != list(stats):
            raise ValueError('Inconsistent train and val categories')
        scans = sorted((s for s in source['data_list'] if s['instances']),
                       key=scene_id)
        counts = np.array([np.bincount(
            [i['bbox_label_3d'] for i in s['instances']], minlength=len(names))
            for s in scans])
        ids = select_scans(scans, counts, size, min_rooms, seed, trials)
        selected = [scans[i] for i in ids]
        scenes = [scene_id(s) for s in selected]
        rooms = {s.rsplit('_', 1)[0] for s in scenes}
        if used_rooms & rooms or len(rooms) != size:
            raise ValueError('Duplicate physical room within or across splits')
        used_rooms.update(rooms)
        with (dest / filename).open('wb') as f:
            pickle.dump(dict(source, data_list=selected), f, protocol=4)
        (dest / f'{split}_scenes.txt').write_text(
            '\n'.join(scenes) + '\n', encoding='utf-8')
        subset = counts[ids]
        for i, name in enumerate(names):
            stats.setdefault(name, [i, name]).extend([
                counts[:, i].sum(), subset[:, i].sum(),
                np.count_nonzero(subset[:, i])])
        info['splits'][split] = dict(
            source=filename, source_scans=len(source['data_list']),
            eligible_scans=len(scans), selected_scans=size,
            min_rooms_per_class=min_rooms, instances=int(subset.sum()),
            density_counts=np.bincount(np.digitize(
                subset.sum(axis=1), DENSITY_BINS), minlength=4).tolist())
    with (dest / 'class_counts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['class_id', 'category', 'train_full_instances',
                         'train_instances', 'train_rooms', 'val_full_instances',
                         'val_instances', 'val_rooms'])
        writer.writerows(stats.values())
    (dest / 'subset_info.json').write_text(
        json.dumps(info, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/ScanNet_processed_v2'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--trials', type=int, default=5000)
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args()
    dest = args.out_dir or args.data_root / 'subsets' / f'mini10_seed{args.seed}'
    if dest.exists():
        parser.error(f'{dest} already exists. Use --out-dir for a new subset.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / dest.name
        staging.mkdir()
        generate(args.data_root, staging, args.seed, args.trials)
        staging.rename(dest)
    print(f'Wrote ScanNet Mini10 to {dest}')


if __name__ == '__main__':
    main()
