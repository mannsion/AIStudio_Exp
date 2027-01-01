"""Extract the named mouth meshes from NVIDIA's pinned Maya-ASCII sample."""
import re
import sys

import numpy as np


def read_mesh(text, name, faces=True, uv=False):
    marker = f'createNode mesh -n "{name}"'
    start = text.find(marker)
    if start < 0:
        raise ValueError(f'Claire geometry is missing {name}')
    end = text.find('\ncreateNode ', start)
    block = text[start:end if end >= 0 else len(text)]

    def array(attribute, width, dtype):
        size = re.search(r'setAttr -s (\d+) "\.' + attribute + r'";', block)
        if size is None:
            raise ValueError(f'{name} is missing {attribute} size')
        result = np.empty((int(size.group(1)), width), dtype=dtype)
        filled = np.zeros(len(result), bool)
        pattern = r'setAttr "\.' + attribute + r'\[(\d+):(\d+)\]"\s*(.*?);'
        for match in re.finditer(pattern, block, re.S):
            lo, hi = int(match.group(1)), int(match.group(2))
            values = np.fromstring(match.group(3), sep=' ', dtype=dtype)
            if lo < 0 or hi >= len(result) or hi < lo or len(values) != (hi - lo + 1) * width or filled[lo:hi + 1].any():
                raise ValueError(f'{name} has invalid {attribute} data')
            result[lo:hi + 1] = values.reshape(-1, width)
            filled[lo:hi + 1] = True
        if not filled.all():
            raise ValueError(f'{name} has incomplete {attribute} data')
        return result

    vertices = array('vt', 3, np.float32)
    if not faces:
        return vertices, None, None, None
    edges = array('ed', 3, np.int64)[:, :2]
    polygons, uv_polygons = [], []
    pending = None
    for line in block.splitlines():
        match = re.match(r'^\s*f\s+(\d+)\s+([\d\s-]+)\s*$', line)
        if match:
            count = int(match.group(1))
            encoded = [int(value) for value in match.group(2).split()]
            if len(encoded) != count or count < 3 or (uv and pending is not None):
                raise ValueError(f'{name} has invalid polygon edges')
            oriented = [(int(edges[value, 0]), int(edges[value, 1])) if value >= 0 else
                        (int(edges[-value - 1, 1]), int(edges[-value - 1, 0])) for value in encoded]
            if any(oriented[i][1] != oriented[(i + 1) % count][0] for i in range(count)):
                raise ValueError(f'{name} has a discontinuous polygon')
            polygon = [edge[0] for edge in oriented]
            polygons.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1))
            pending = count if uv else None
        elif uv and pending is not None:
            match = re.match(r'^\s*mu\s+0\s+(\d+)\s+([\d\s]+)\s*;?\s*$', line)
            if match:
                encoded = [int(value) for value in match.group(2).split()]
                if int(match.group(1)) != pending or len(encoded) != pending:
                    raise ValueError(f'{name} has invalid polygon UVs')
                uv_polygons.extend((encoded[0], encoded[i], encoded[i + 1]) for i in range(1, pending - 1))
                pending = None
    if not polygons:
        raise ValueError(f'{name} has no polygons')
    if not uv:
        return vertices, np.asarray(polygons, dtype=np.int32), None, None
    size = re.search(r'setAttr -s (\d+) "\.uvst\[0\]\.uvsp";', block)
    if size is None:
        raise ValueError(f'{name} has no UV coordinates')
    texcoords = np.empty((int(size.group(1)), 2), np.float32)
    filled = np.zeros(len(texcoords), bool)
    pattern = r'setAttr "\.uvst\[0\]\.uvsp\[(\d+):(\d+)\]"(?: -type "float2")?\s*(.*?);'
    for match in re.finditer(pattern, block, re.S):
        lo, hi = int(match.group(1)), int(match.group(2))
        values = np.fromstring(match.group(3), sep=' ', dtype=np.float32)
        if hi >= len(texcoords) or len(values) != (hi - lo + 1) * 2 or filled[lo:hi + 1].any():
            raise ValueError(f'{name} has invalid UV coordinates')
        texcoords[lo:hi + 1] = values.reshape(-1, 2)
        filled[lo:hi + 1] = True
    uv_faces = np.asarray(uv_polygons, dtype=np.int32)
    if pending is not None or not filled.all() or len(uv_faces) != len(polygons) or uv_faces.max() >= len(texcoords):
        raise ValueError(f'{name} has incomplete UV topology')
    tile = np.floor(texcoords.min(axis=0))
    if np.any(np.floor(texcoords.max(axis=0)) != tile):
        raise ValueError(f'{name} spans multiple UV tiles')
    return vertices, np.asarray(polygons, dtype=np.int32), texcoords - tile, uv_faces


def extract(path, output):
    with open(path, encoding='cp1252') as handle:
        text = handle.read()
    tongue, triangles, uv, uv_triangles = read_mesh(text, 'c_tongue_hiShape', uv=True)
    upper, upper_triangles, _, _ = read_mesh(text, 'c_topDenture_hiShape')
    lower, lower_triangles, _, _ = read_mesh(text, 'c_bottomDenture_hiShape')
    if len(tongue) != 5602:
        raise ValueError('Claire tongue topology does not match the 5,602-vertex solver basis')
    np.savez_compressed(output, tongue=tongue, tongueTriangles=triangles, tongueUV=uv,
                        tongueUVTriangles=uv_triangles, upperDenture=upper, lowerDenture=lower,
                        upperDentureTriangles=upper_triangles, lowerDentureTriangles=lower_triangles)


if __name__ == '__main__':
    extract(sys.argv[1], sys.argv[2])
