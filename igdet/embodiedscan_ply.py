"""Binary PLY with aligned scene points, box vertices and edges."""
from itertools import product

import numpy as np

CORNERS = np.array(list(product((-.5, .5), repeat=3)), dtype=np.float32)
EDGES = np.array([(i, i ^ bit) for i in range(8) for bit in (1, 2, 4)
                  if i < (i ^ bit)])
VERTEX = np.dtype([('xyz', '<f4', 3), ('rgb', 'u1', 3), ('row', '<i4')])
EDGE = np.dtype([('ends', '<i4', 2), ('rgb', 'u1', 3)])


def write_ply(path, xyz, rgb, rows, corners):
    # Explicit edges for line readers, sampled edges for point-only readers.
    count = len(xyz)
    lines = corners[:, EDGES, :].reshape(-1, 2, 3)
    samples = np.ceil(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) / .008).astype(int)
    samples = np.maximum(samples - 1, 0)
    n = count + 8 * len(rows) + int(samples.sum())
    vertices = np.empty(n, dtype=VERTEX)
    vertices['xyz'][:count], vertices['rgb'][:count] = xyz, rgb
    vertices['row'][:count] = -1
    edges = np.empty(len(lines), dtype=EDGE)
    if rows:
        colors = np.array([r['rgb'] for r in rows], np.uint8)
        edge_offset = count + np.arange(len(rows)) * 8
        edges['ends'] = (EDGES + edge_offset[:, None, None]).reshape(-1, 2)
        edges['rgb'] = np.repeat(colors, 12, axis=0)
        start = count + 8 * len(rows)
        vertices['xyz'][count:start] = corners.reshape(-1, 3)
        vertices['row'][count:start] = np.repeat(np.arange(len(rows)), 8)
        vertices['rgb'][count:start] = np.repeat(colors, 8, axis=0)
        ids = np.repeat(np.arange(len(lines)), samples)
        position = np.arange(1, len(ids) + 1) - (np.cumsum(samples) - samples)[ids]
        alpha = (position / (samples[ids] + 1))[:, None]
        vertices['xyz'][start:] = lines[ids, 0] * (1 - alpha) + lines[ids, 1] * alpha
        vertices['row'][start:] = ids // 12
        vertices['rgb'][start:] = colors[ids // 12]
    header = ['ply', 'format binary_little_endian 1.0',
              'comment aligned coordinates in metres; box_row -1 is surface; see scene.json',
              f'element vertex {n}', 'property float x', 'property float y', 'property float z',
              'property uchar red', 'property uchar green', 'property uchar blue',
              'property int box_row']
    if len(lines):
        header.extend([f'element edge {len(lines)}', 'property int vertex1', 'property int vertex2',
                       'property uchar red', 'property uchar green', 'property uchar blue'])
    header.append('end_header')
    with path.open('wb') as f:
        f.write(('\n'.join(header) + '\n').encode('ascii'))
        vertices.tofile(f)
        edges.tofile(f)
    return n
