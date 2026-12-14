"""Regression tests for the opt-in packed_v1 multiview input path."""
import copy
import io
import json
import tarfile
import zlib

import cv2
import numpy as np
import pytest
from mmcv.transforms import LoadImageFromFile, Resize

from .multiview_pipeline import MultiViewPipeline, SceneTarReader


@pytest.fixture
def scene(tmp_path):
    scene_id = 'scannet/scene0000_00'
    root = tmp_path / 'rgb'
    archive = tmp_path / (scene_id + '.tar')
    archive.parent.mkdir()
    images, frames = {}, []
    with tarfile.open(archive, 'w') as tar:
        def add(name, data):
            header = tarfile.TarInfo(name)
            header.size = len(data)
            offset = tar.offset + 512
            tar.addfile(header, io.BytesIO(data))
            return offset

        for i in range(3):
            key = f'scannet/posed_images/scene0000_00/{i:05}.jpg'
            path = root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((15 + i, 20, 3), (10, 40, 80 * i), np.uint8)
            assert cv2.imwrite(str(path), img)
            jpeg = path.read_bytes()
            images[key] = [add(key, jpeg), len(jpeg), zlib.crc32(jpeg)]
            frames.append(dict(filename=str(path), cam2world=np.eye(4) * (i + 1),
                               vggt_gt_scale=i + 1))
        index = json.dumps(dict(version=1, scene=scene_id, images=images)).encode()
        index_offset = add('__index__.json', index)
    meta = dict(tar=scene_id + '.tar', index_offset=index_offset,
                index_size=len(index), bytes=archive.stat().st_size)
    (tmp_path / 'manifest.json').write_text(
        json.dumps(dict(version=1, scenes={scene_id: meta})))
    results = dict(scene_id=scene_id, img_info=frames, lidar2img=dict(
        intrinsic=np.stack([np.eye(3) * (i + 1) for i in range(3)]),
        extrinsic=np.stack([np.eye(4) * (i + 1) for i in range(3)])))
    return results, dict(root=tmp_path, image_root=root), archive


@pytest.mark.parametrize('mode', ['full', 'pread'])
@pytest.mark.parametrize('loading', ['uniform', 'random'])
def test_same_views_and_cameras(scene, mode, loading, monkeypatch):
    results, cfg, archive = scene
    options = dict(transforms=[LoadImageFromFile(color_type='color_ignore_orientation'),
                               Resize(scale=(16, 12), interpolation='bicubic', keep_ratio=True)],
                   n_images=7, load_cameras=True, loading=loading,
                   allow_fewer_views=loading == 'uniform')
    baseline = MultiViewPipeline(**options)
    packed = MultiViewPipeline(**options, tar_cfg=dict(cfg, mode=mode))
    state = np.random.get_state()
    try:
        np.random.seed(10)
        expected = baseline(copy.deepcopy(results))
        next_value = np.random.rand()
        # Detect accidental reads of the original files or multiple archive opens.
        for frame in results['img_info']:
            (cfg['image_root'] / frame['filename']).unlink()
        opens = []
        original = type(archive).open

        def record(path, *args, **kwargs):
            opens.append(path)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(type(archive), 'open', record)
        np.random.seed(10)
        actual = packed(copy.deepcopy(results))
        assert np.random.rand() == next_value
        assert opens == [archive]
    finally:
        np.random.set_state(state)
    assert len(actual['img']) == len(expected['img']) == len(actual['view_indices'])
    for a, b in zip(actual.pop('img'), expected.pop('img')):
        np.testing.assert_array_equal(a, b)
    for key in ('intrinsic', 'extrinsic'):
        np.testing.assert_array_equal(actual['lidar2img'][key], expected['lidar2img'][key])
    for key in expected.keys() - {'img_info', 'lidar2img'}:
        np.testing.assert_equal(actual[key], expected[key])


@pytest.mark.parametrize('mode', ['full', 'pread'])
def test_reject_corruption(scene, mode):
    results, cfg, archive = scene
    reader = SceneTarReader(**cfg, mode=mode)
    args = results['scene_id'], [results['img_info'][0]['filename']]
    with archive.open('r+b') as f:
        f.seek(512)
        f.write(b'X')
    with pytest.raises(ValueError, match='Corrupt TAR entry'):
        reader.read(*args)
    with archive.open('r+b') as f:
        f.truncate(512)
    with pytest.raises(ValueError, match='Invalid TAR'):
        reader.read(*args)


@pytest.mark.parametrize('mode', ['full', 'pread'])
def test_reject_mismatched_frame(scene, mode):
    results, cfg, archive = scene
    # Point a key at the wrong frame, including its valid CRC.
    reader = SceneTarReader(**cfg, mode=mode)
    meta = reader.scenes[results['scene_id']]
    with archive.open('r+b') as f:
        f.seek(meta['index_offset'])
        index = json.loads(f.read(meta['index_size']))
        images = index['images']
        a, b, _ = images
        images[a], images[b] = images[b], images[a]
        f.seek(meta['index_offset'])
        f.write(json.dumps(index).encode())
    with pytest.raises(ValueError, match='Mismatched TAR path'):
        reader.read(results['scene_id'], [results['img_info'][0]['filename']])
