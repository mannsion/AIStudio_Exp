"""Read and patch only POSITION and NORMAL values in a textured GLB."""
import json
import struct

import numpy as np

JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def read_textured(source):
    with open(source, 'rb') as input_file:
        data = input_file.read()
    magic, version, total = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2 or total != len(data):
        raise ValueError('The source is not a valid GLB 2.0 file.')
    chunks, offset = [], 12
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        chunks.append((kind, data[offset:offset + length]))
        offset += length
    if offset != len(data) or sum(k == JSON_CHUNK for k, _ in chunks) != 1 or sum(k == BIN_CHUNK for k, _ in chunks) != 1:
        raise ValueError('Invalid GLB chunks.')
    document = json.loads(next(payload for kind, payload in chunks if kind == JSON_CHUNK))
    meshes = document.get('meshes', [])
    if len(meshes) != 1 or len(meshes[0].get('primitives', [])) != 1:
        raise ValueError('Toe polish requires one mesh primitive.')
    primitive = meshes[0]['primitives'][0]
    attrs = primitive.get('attributes', {})
    if not {'POSITION', 'NORMAL', 'TEXCOORD_0'}.issubset(attrs) or any(key.startswith(('JOINTS_', 'WEIGHTS_')) for key in attrs) or 'TANGENT' in attrs or primitive.get('mode', 4) != 4 or 'indices' not in primitive:
        raise ValueError('Toe polish requires a textured unskinned mesh without stored tangents.')
    if any(any(key in node for key in ('matrix', 'translation', 'rotation', 'scale', 'skin')) for node in document.get('nodes', [])):
        raise ValueError('Toe polish requires untransformed mesh nodes.')
    binary = bytearray(next(payload for kind, payload in chunks if kind == BIN_CHUNK))
    position_view = document['accessors'][attrs['POSITION']]['bufferView']
    normal_view = document['accessors'][attrs['NORMAL']]['bufferView']
    if position_view == normal_view:
        raise ValueError('Interleaved positions and normals are not supported.')
    views = document['bufferViews']
    for chosen in (position_view, normal_view):
        view = views[chosen]
        start = int(view.get('byteOffset', 0))
        end = start + int(view['byteLength'])
        for index, other in enumerate(views):
            if index == chosen or other.get('buffer', 0) != view.get('buffer', 0):
                continue
            left = int(other.get('byteOffset', 0))
            right = left + int(other['byteLength'])
            if max(start, left) < min(end, right):
                raise ValueError('Position or normal buffer overlaps another buffer view.')

    def accessor(index, kind, columns, allowed):
        a = document['accessors'][index]
        component = a.get('componentType')
        if component not in allowed or a.get('type') != kind or 'sparse' in a:
            raise ValueError('Unsupported GLB accessor.')
        view = document['bufferViews'][a['bufferView']]
        if view.get('buffer', 0) != 0:
            raise ValueError('Unsupported geometry buffer.')
        dtype = np.dtype(allowed[component])
        stride = int(view.get('byteStride', columns * dtype.itemsize))
        count = int(a['count'])
        start = int(view.get('byteOffset', 0)) + int(a.get('byteOffset', 0))
        if count <= 0 or stride < columns * dtype.itemsize or start < 0 or start + (count - 1) * stride + columns * dtype.itemsize > len(binary):
            raise ValueError('Accessor extends beyond its buffer.')
        return a, np.ndarray((count, columns), dtype=dtype, buffer=binary, offset=start, strides=(stride, dtype.itemsize))

    position_accessor, position = accessor(attrs['POSITION'], 'VEC3', 3, {5126: '<f4'})
    normal_accessor, normal = accessor(attrs['NORMAL'], 'VEC3', 3, {5126: '<f4'})
    _, uv = accessor(attrs['TEXCOORD_0'], 'VEC2', 2, {5126: '<f4'})
    _, indices = accessor(primitive['indices'], 'SCALAR', 1, {5121: 'u1', 5123: '<u2', 5125: '<u4'})
    if len(normal) != len(position) or len(uv) != len(position) or len(indices) % 3 or int(indices.max()) >= len(position):
        raise ValueError('Inconsistent textured GLB geometry.')
    coords = np.column_stack((position[:, 0], -position[:, 2], position[:, 1])).astype(np.float64)
    normals = np.column_stack((normal[:, 0], -normal[:, 2], normal[:, 1])).astype(np.float64)
    return {'chunks': chunks, 'document': document, 'binary': binary, 'positionAccessor': position_accessor,
            'normalAccessor': normal_accessor, 'position': position, 'normal': normal,
            'points': coords, 'normals': normals, 'faces': indices.reshape(-1, 3).astype(np.int64)}


def write_textured(state, target, points, normals, changed):
    position, normal = state['position'], state['normal']
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError('Nonfinite polished geometry or normals.')
    before_positions, before_normals = position.copy(), normal.copy()
    if not np.array_equal(points[:, [0, 2]], state['points'][:, [0, 2]]):
        raise ValueError('Toe polish changed unsupported position components.')
    position[changed, 2] = -points[changed, 1]
    normal[changed, 0] = normals[changed, 0]
    normal[changed, 1] = normals[changed, 2]
    normal[changed, 2] = -normals[changed, 1]
    mask = np.ones(len(position), dtype=bool)
    mask[changed] = False
    if not np.array_equal(position[mask], before_positions[mask]) or not np.array_equal(normal[mask], before_normals[mask]):
        raise RuntimeError('A non-toe position or normal changed.')
    for accessor, values in ((state['positionAccessor'], position), (state['normalAccessor'], normal)):
        if 'min' in accessor:
            accessor['min'] = values.min(axis=0).tolist()
        if 'max' in accessor:
            accessor['max'] = values.max(axis=0).tolist()
    encoded = json.dumps(state['document'], separators=(',', ':')).encode('utf-8')
    encoded += b' ' * ((-len(encoded)) % 4)
    written = [(kind, encoded if kind == JSON_CHUNK else bytes(state['binary']) if kind == BIN_CHUNK else payload) for kind, payload in state['chunks']]
    length = 12 + sum(8 + len(payload) for _, payload in written)
    with open(target, 'wb') as output:
        output.write(struct.pack('<4sII', b'glTF', 2, length))
        for kind, payload in written:
            output.write(struct.pack('<II', len(payload), kind))
            output.write(payload)
    return {'changedVertices': int(len(changed)), 'nonToePositionsAndNormalsPreserved': True,
            'indicesUvsMaterialsImagesPreserved': True,
            'tangents': 'no stored tangent attribute; renderer derives tangent basis',
            'normalMap': 'retained unchanged from the prior geometry; toe bake may no longer match'}
