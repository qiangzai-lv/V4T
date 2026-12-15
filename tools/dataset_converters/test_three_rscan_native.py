import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from igdet.scannet200_classes import CLASS_NAMES
from igdet.embodiedscan_multiview_dataset import MultiViewEmbodiedScanAABBDataset
from tools.dataset_converters import three_rscan_native as native


def test_train_vocabulary():
    assert native.CLASSES == CLASS_NAMES + ('carpet', 'vase')
    assert len(set(native.CLASSES)) == 200
    assert set(native.ALIASES.values()) <= set(native.LABELS)
    mapping = native.build_mapping(['rug', 'chair', 'sofa', 'frame', 'object', 'wall'])
    assert mapping == dict(rug='carpet', chair='chair', sofa='couch',
                           frame=None, object=None, wall=None)
    assert 'book' not in mapping


def test_group_leakage():
    ref = dict(reference='A', type='train', scans=[dict(reference='B')])
    val = dict(reference='C', type='validation', scans=[])
    assert native.splits([ref, val]) == dict(train=[('A', 'A'), ('B', 'A')],
                                             val=[('C', 'C')])
    with pytest.raises(ValueError, match='Duplicate'):
        native.splits([ref, dict(val, reference='B')])


def test_aligned_mesh_bounds():
    wall = dict(label='wall', obb=dict(axesLengths=[5, 2, .1],
                                      normalizedAxes=[0, 1, 0, 0, 0, 1, 1, 0, 0]))
    matrix = native.alignment([wall])
    assert np.linalg.det(matrix) == pytest.approx(1)
    groups = [dict(objectId=i, label='chair') for i in (42, 0, 3)]
    xyz = np.array([[1, 0, 2], [99, 99, 99], [3, 4, 6]])
    rows = native.instance_boxes(xyz, np.array([42, 0, 42]), groups, matrix)
    np.testing.assert_allclose(rows[0][2], [2, -2, 4, 4, 2, 4])
    assert rows[1][3] == 'degenerate'
    assert rows[2][3] == 'missing_vertices'


def test_native_sequence(tmp_path):
    scene = '3rscan/example'
    path = tmp_path / scene / 'sequence'
    path.mkdir(parents=True)
    mat = ' '.join(map(str, np.eye(4).flatten()))
    info = ['m_frames.size = 1', 'm_depthShift = 1000']
    for kind in ('Depth', 'Color'):
        for param in ('Intrinsic', 'Extrinsic'):
            info.append(f'm_calibration{kind}{param} = {mat}')
    (path / '_info.txt').write_text('\n'.join(info))
    np.savetxt(path / 'frame-000000.pose.txt', np.eye(4))
    Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(path / 'frame-000000.color.jpg')
    with pytest.raises(ValueError, match='missing RGB-D'):
        native.read_sequence(tmp_path, scene)
    (path / 'frame-000000.depth.pgm').write_bytes(b'P5\n4 3\n65535\n' + b'\x03\xe8' * 12)
    raw = native.read_sequence(tmp_path, scene)
    assert len(raw['images']) == 1
    # Drop empty RGB and its pose before computing the frame signature.
    (path / '_info.txt').write_text(('\n'.join(info)).replace('size = 1', 'size = 2'))
    (path / 'frame-000001.color.jpg').touch()
    (path / 'frame-000001.depth.pgm').touch()
    assert len(native.read_sequence(tmp_path, scene)['images']) == 1
    np.savetxt(path / 'frame-000000.pose.txt', np.zeros((4, 4)))
    with pytest.raises(ValueError, match='invalid native poses'):
        native.read_sequence(tmp_path, scene)


def test_split_roundtrip(tmp_path, monkeypatch):
    def fake_convert(task):
        _, uid, ref = task
        scene = '3rscan/' + uid
        raw = dict(sample_idx=scene, reference_id=ref, axis_align_matrix=np.eye(4),
                   cam2img=np.eye(3), images=[dict(img_path='frame.jpg', cam2global=np.eye(4))])
        from igdet.embodiedscan_geometry import frame_signature
        scale = dict(scales=[1.], frame_signature=frame_signature(raw, [np.eye(4)]))
        names = ['chair', 'book'] if uid == 'v' else ['chair'] + ['vase', 'rug'] * 5
        rows = [(i, n, [1, 2, 3, 4, 5, 6], '') for i, n in enumerate(names)]
        return raw, rows, scale

    monkeypatch.setattr(native, 'convert', fake_convert)
    parts = dict(train=[(str(i), str(i)) for i in range(10)], val=[('v', 'v')])
    with ThreadPoolExecutor(2) as pool:
        native.write_splits(pool, tmp_path, parts, tmp_path)
    assert 'book' not in json.loads((tmp_path / 'mapping.json').read_text())
    with (tmp_path / '3rscan_infos_val.pkl').open('rb') as f:
        assert len(pickle.load(f)['data_list'][0]['instances']) == 1
    dataset = MultiViewEmbodiedScanAABBDataset(
        data_root=str(tmp_path), metainfo=dict(classes=native.CLASSES),
        ann_file='3rscan_infos_val.pkl', scale_file='3rscan_scales_val.json',
        test_mode=True, pipeline=[])
    gt = dataset.get_data_info(0)['eval_ann_info']
    np.testing.assert_allclose(gt['gt_bboxes_3d'].gravity_center.numpy(), [[1, 2, 3]])
    assert gt['gt_labels_3d'].tolist() == [0]
