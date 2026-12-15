"""Regression tests for the opt-in packed_v1 multiview input path."""
import copy
import hashlib
import io
import json
import multiprocessing as mp
import os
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
                index_size=len(index), bytes=archive.stat().st_size,
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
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


def _cached(scene, **options):
    results, cfg, archive = scene
    cache = dict(root=archive.parent.parent / 'cache', reserve_bytes=0)
    cache.update(options)
    reader = SceneTarReader(**cfg, mode='full', cache_cfg=cache)
    args = results['scene_id'], [results['img_info'][i]['filename'] for i in (2, 0, 2)]
    return reader, args


def test_cache_pipeline(scene):
    results, cfg, archive = scene
    options = dict(transforms=[LoadImageFromFile(color_type='color_ignore_orientation'),
                               Resize(scale=(16, 12), interpolation='bicubic', keep_ratio=True)],
                   n_images=7, load_cameras=True, loading='random')
    baseline = MultiViewPipeline(**options, tar_cfg=dict(cfg, mode='full'))
    cached = MultiViewPipeline(**options, tar_cfg=dict(
        cfg, mode='full', cache_cfg=dict(root=archive.parent / 'cache', reserve_bytes=0)))
    state = np.random.get_state()
    try:
        expected = []
        for seed in (4, 21):
            np.random.seed(seed)
            expected.append((baseline(copy.deepcopy(results)), np.random.rand()))
        for seed, (reference, rand) in zip((4, 21), expected):
            if seed == 21:
                archive.unlink()
            np.random.seed(seed)
            got = cached(copy.deepcopy(results))
            assert np.random.rand() == rand
            for key in reference.keys() - {'img_info'}:
                np.testing.assert_equal(got[key], reference[key])
    finally:
        np.random.set_state(state)
    assert cached.tar_reader.cache.stats['hits'] == 1


@pytest.mark.parametrize('corrupt', ['truncate', 'jpeg', 'index'])
def test_cache_repair(scene, corrupt):
    reader, args = _cached(scene)
    expected = reader.read(*args)
    path, = reader.cache.root.glob('*.tar')
    with path.open('r+b') as f:
        if corrupt == 'truncate':
            f.truncate(12)
        else:
            f.seek(512 if corrupt == 'jpeg' else reader.scenes[args[0]]['index_offset'])
            f.write(b'X')
    assert reader.read(*args) == expected
    assert path.read_bytes() == scene[2].read_bytes()
    assert reader.cache.stats['invalid'] == 1
    assert reader.cache.stats['misses'] == 2


def test_cache_version_and_source_error(scene):
    reader, args = _cached(scene)
    first = reader.read(*args)
    archive = scene[2]
    with archive.open('r+b') as f:
        f.seek(-1, 2)
        f.write(b'X')
    meta = reader.scenes[args[0]]
    meta['sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert reader.read(*args) == first
    assert len(list(reader.cache.root.glob('*.tar'))) == 2
    meta['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='SHA-256'):
        reader.read(*args)
    archive.unlink()
    with pytest.raises(FileNotFoundError):
        reader.read(*args)


@pytest.mark.parametrize('cause', ['capacity', 'reserve', 'directory', 'write'])
def test_cache_fallback(scene, cause, monkeypatch):
    reader, args = _cached(scene)
    cfg, archive = scene[1:]
    expected = SceneTarReader(**cfg, mode='full').read(*args)
    if cause == 'capacity':
        reader.cache.max_bytes = 1
    elif cause == 'reserve':
        reader.cache.reserve_bytes = 1 << 60
    elif cause == 'directory':
        reader.cache.root = archive
    else:
        def no_space(*args):
            raise OSError('no space')
        monkeypatch.setattr(os, 'posix_fallocate', no_space)
    with pytest.warns(UserWarning, match='TAR cache unavailable'):
        assert reader.read(*args) == expected
    assert reader.cache.stats['obs_bytes'] == archive.stat().st_size
    assert not list(reader.cache.root.glob('*.part'))


def test_cache_touch_failure_and_node_stats(scene, monkeypatch):
    reader, args = _cached(scene)
    expected = reader.read(*args)
    path, = reader.cache.root.glob('*.tar')
    os.utime(path, (0, 0))
    scene[2].unlink()

    def denied(*args):
        raise PermissionError

    monkeypatch.setattr(os, 'utime', denied)
    for _ in range(63):
        assert reader.read(*args) == expected
    totals = json.loads((reader.cache.root / 'stats.json').read_text())
    assert totals['hits'] == 63 and totals['misses'] == 1


def test_cache_process_race(scene):
    reader, args = _cached(scene)
    ctx = mp.get_context('fork')
    barrier = ctx.Barrier(8)
    reports = ctx.Queue()

    def read():
        barrier.wait(15)
        result = reader.read(*args)
        reports.put((reader.cache.stats['misses'], [bytes(x) for x in result]))

    procs = [ctx.Process(target=read) for _ in range(8)]
    for p in procs:
        p.start()
    results = [reports.get(timeout=30) for p in procs]
    for p in procs:
        p.join(10)
        assert p.exitcode == 0
    assert sum(miss for miss, _ in results) == 1
    assert all(images == results[0][1] for _, images in results)


def test_cache_interrupted_writer(scene):
    reader, args = _cached(scene)
    meta = reader.scenes[args[0]]
    part = reader.cache.root / (meta['sha256'] + '.part')

    def crash():
        reader.cache.root.mkdir(parents=True)
        with reader.cache._lock(meta['sha256']):
            reader.cache._reserve(part, meta['bytes'])
            os._exit(17)

    writer = mp.get_context('fork').Process(target=crash)
    writer.start()
    writer.join(10)
    assert writer.exitcode == 17 and part.exists()
    reader.read(*args)
    assert not part.exists() and part.with_suffix('.tar').read_bytes() == scene[2].read_bytes()


def test_cache_lru_and_reserve(scene):
    reader, args = _cached(scene, max_bytes=scene[2].stat().st_size * 2)
    meta = reader.scenes[args[0]]
    reader.read(*args)
    oldest, = reader.cache.root.glob('*.tar')
    os.utime(oldest, (0, 0))
    for i in (1, 2):
        with scene[2].open('r+b') as f:
            f.seek(-1, 2)
            f.write(bytes([i]))
        meta['sha256'] = hashlib.sha256(scene[2].read_bytes()).hexdigest()
        reader.read(*args)
    assert not oldest.exists() and reader.cache.stats['evictions'] == 1
    reader.cache.reserve_bytes = 1 << 60
    meta['sha256'] = hashlib.sha256(scene[2].read_bytes()[:-1] + b'X').hexdigest()
    with scene[2].open('r+b') as f:
        f.seek(-1, 2)
        f.write(b'X')
    with pytest.warns(UserWarning):
        reader.read(*args)
    assert len(list(reader.cache.root.glob('*.tar'))) == 2


def test_active_reservation_counts_towards_budget(scene):
    size = scene[2].stat().st_size
    reader, args = _cached(scene, max_bytes=size)
    cache = reader.cache
    cache.root.mkdir(parents=True)
    other = 'f' * 64
    part = cache.root / (other + '.part')
    # Simulate another worker between fallocate and publish.
    with cache._lock(other):
        cache._reserve(part, size)
        with pytest.warns(UserWarning, match='space'):
            first = reader.read(*args)
        assert part.stat().st_size == size
        assert not list(cache.root.glob('*.tar'))
    assert reader.read(*args) == first
    assert not part.exists()
    assert sum(p.stat().st_size for p in cache.root.glob('*.tar')) == size


def test_evict_skips_active_reader(scene):
    reader, args = _cached(scene, max_bytes=scene[2].stat().st_size)
    reader.read(*args)
    cache = reader.cache
    old, = cache.root.glob('*.tar')
    with scene[2].open('r+b') as f:
        f.seek(-1, 2)
        f.write(b'X')
    reader.scenes[args[0]]['sha256'] = hashlib.sha256(scene[2].read_bytes()).hexdigest()
    with cache._lock(old.stem):
        with pytest.warns(UserWarning, match='space'):
            reader.read(*args)
        assert old.exists()
    reader.read(*args)
    assert not old.exists() and cache.stats['evictions'] == 1
