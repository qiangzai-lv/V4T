"""Convert trusted EmbodiedScan info pickles to aligned, center-origin AABBs.

In the output, instances[].bbox_3d is [cx, cy, cz, dx, dy, dz] in meters.
instances[].bbox_3d_obb holds the original 9D box. Instance order and all
other fields are preserved, including camera calibration and visibility indices.
"""

import argparse
import os
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np


SPLITS = ('train', 'val', 'test')
DEFAULT_INPUT_DIR = Path('data/embodiedscan/full_prepared')


def obbs_to_aabbs(boxes):
    """Enclose aligned boxes with intrinsic ZXY Euler angles in radians."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 9:
        raise ValueError(f'expected (N, 9) oriented boxes, got {boxes.shape}')
    valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 3:6] > 0).all(axis=1)
    if not valid.all():
        index = np.flatnonzero(~valid)[0]
        raise ValueError(f'instance {index} must have finite values and positive sizes')

    cz, cx, cy = np.cos(boxes[:, 6:]).T
    sz, sx, sy = np.sin(boxes[:, 6:]).T
    zero = np.zeros(len(boxes))
    one = np.ones(len(boxes))
    rz = np.stack((cz, -sz, zero, sz, cz, zero, zero, zero, one), axis=1)
    rx = np.stack((one, zero, zero, zero, cx, -sx, zero, sx, cx), axis=1)
    ry = np.stack((cy, zero, sy, zero, one, zero, -sy, zero, cy), axis=1)
    rotation = rz.reshape(-1, 3, 3) @ rx.reshape(-1, 3, 3) @ ry.reshape(-1, 3, 3)

    # The extremum on each scene axis is the sum of the local half-edge
    # projections in absolute value. Doubling gives the full enclosing size.
    sizes = np.einsum('nij,nj->ni', np.abs(rotation), boxes[:, 3:6])
    if not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError('the converted box sizes must be finite and positive')
    return np.concatenate((boxes[:, :3], sizes), axis=1)


def convert_annotations(payload):
    count = 0
    for scene in payload['data_list']:
        instances = scene.get('instances', [])
        if not instances:
            continue
        if any('bbox_3d_obb' in instance for instance in instances):
            raise ValueError(f'{scene["sample_idx"]}: bbox_3d_obb already exists')
        try:
            converted = obbs_to_aabbs([instance['bbox_3d'] for instance in instances])
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f'{scene["sample_idx"]}: {err}') from err
        for instance, aabb in zip(instances, converted.tolist()):
            instance['bbox_3d_obb'] = instance['bbox_3d']
            instance['bbox_3d'] = aabb
        count += len(instances)
    return count


def convert_file(source, output, overwrite):
    if source.resolve() == output.resolve():
        raise ValueError('input and output files must be different')
    with source.open('rb') as stream:
        payload = pickle.load(stream)
    count = convert_annotations(payload)
    fd, temp_name = tempfile.mkstemp(prefix=f'.{output.name}.', dir=output.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            if count:
                pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                with source.open('rb') as original:
                    shutil.copyfileobj(original, stream)
            os.fchmod(stream.fileno(), source.stat().st_mode & 0o666)
        if overwrite:
            temp.replace(output)
        else:
            # Publish only a complete file, and fail if another process won
            # the race to write the same destination.
            os.link(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return len(payload['data_list']), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument('--output-dir', type=Path,
                        help='Defaults to a sibling directory with an _aabb suffix.')
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace existing generated split files.')
    args = parser.parse_args()
    output_dir = args.output_dir or args.input_dir.with_name(f'{args.input_dir.name}_aabb')
    if args.input_dir.resolve() == output_dir.resolve():
        parser.error('input and output directories must be different')

    pairs = []
    for split in dict.fromkeys(args.splits):
        name = f'embodiedscan_infos_{split}.pkl'
        source = args.input_dir / name
        output = output_dir / name
        if not source.is_file():
            parser.error(f'missing input file: {source}')
        if (output.exists() or output.is_symlink()) and not args.overwrite:
            parser.error(f'output already exists: {output} (use --overwrite to replace it)')
        pairs.append((source, output))

    output_dir.mkdir(parents=True, exist_ok=True)
    for source, output in pairs:
        scenes, boxes = convert_file(source, output, args.overwrite)
        print(f'{output}: {scenes:,} scenes, {boxes:,} AABB boxes', flush=True)


if __name__ == '__main__':
    main()
