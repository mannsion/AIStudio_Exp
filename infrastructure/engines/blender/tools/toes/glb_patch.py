"""Patch only toe vertex positions in a compatible single-mesh GLB."""
import json
import struct

import numpy as np


JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def patch_positions(source, target, deform):
    data = open(source, 'rb').read()
    magic, version, total = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2 or total != len(data):
        raise ValueError('The source is not a valid GLB 2.0 file.')
    chunks, offset = [], 12
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        chunks.append((kind, data[offset:offset + length]))
        offset += length
    if offset != len(data) or sum(kind == JSON_CHUNK for kind, _ in chunks) != 1 or sum(kind == BIN_CHUNK for kind, _ in chunks) != 1:
        raise ValueError('The GLB chunks are invalid.')
    document = json.loads(next(payload for kind, payload in chunks if kind == JSON_CHUNK))
    meshes = document.get('meshes', [])
    if len(meshes) != 1 or len(meshes[0].get('primitives', [])) != 1:
        raise ValueError('Toe repair requires one mesh primitive to preserve the original GLB.')
    primitive = meshes[0]['primitives'][0]
    attrs = primitive.get('attributes', {})
    if set(attrs) != {'POSITION'} or primitive.get('mode', 4) != 4 or 'indices' not in primitive:
        raise ValueError('Toe repair requires an unskinned, position-only triangular mesh.')
    if any(any(key in node for key in ('matrix', 'translation', 'rotation', 'scale', 'skin')) for node in document.get('nodes', [])):
        raise ValueError('Toe repair requires untransformed mesh nodes.')
    accessor = document['accessors'][attrs['POSITION']]
    if accessor.get('componentType') != 5126 or accessor.get('type') != 'VEC3' or 'sparse' in accessor:
        raise ValueError('Unsupported position accessor.')
    view = document['bufferViews'][accessor['bufferView']]
    stride = int(view.get('byteStride', 12))
    if view.get('buffer', 0) != 0 or stride < 12:
        raise ValueError('Unsupported position buffer layout.')
    binary = bytearray(next(payload for kind, payload in chunks if kind == BIN_CHUNK))
    start = int(view.get('byteOffset', 0)) + int(accessor.get('byteOffset', 0))
    count = int(accessor['count'])
    if count <= 0 or start < 0 or start + (count - 1) * stride + 12 > len(binary):
        raise ValueError('Position buffer extends beyond the GLB.')
    positions = np.ndarray((count, 3), dtype='<f4', buffer=binary, offset=start, strides=(stride, 4))
    original = positions.copy()
    # glTF Y-up to Blender Z-up; the inverse maps only edited Y to glTF Z.
    blender = np.column_stack((original[:, 0], -original[:, 2], original[:, 1])).astype(np.float32)
    updated = deform(blender)
    if updated.shape != blender.shape or not np.isfinite(updated).all() or not np.array_equal(updated[:, [0, 2]], blender[:, [0, 2]]):
        raise ValueError('Toe deformation changed unsupported position components.')
    changed = updated[:, 1] != blender[:, 1]
    positions[changed, 2] = -updated[changed, 1]
    if not np.array_equal(positions[~changed], original[~changed]):
        raise RuntimeError('An unselected GLB vertex changed.')
    minimum, maximum = positions.min(axis=0).tolist(), positions.max(axis=0).tolist()
    if accessor.get('min') != minimum or accessor.get('max') != maximum:
        accessor['min'], accessor['max'] = minimum, maximum
        encoded = json.dumps(document, separators=(',', ':')).encode('utf-8')
        encoded += b' ' * ((-len(encoded)) % 4)
    else:
        encoded = next(payload for kind, payload in chunks if kind == JSON_CHUNK)
    written = [(kind, encoded if kind == JSON_CHUNK else bytes(binary) if kind == BIN_CHUNK else payload) for kind, payload in chunks]
    length = 12 + sum(8 + len(payload) for _, payload in written)
    with open(target, 'wb') as output:
        output.write(struct.pack('<4sII', b'glTF', 2, length))
        for kind, payload in written:
            output.write(struct.pack('<II', len(payload), kind))
            output.write(payload)
    return {'sourceVertices': count, 'changedVertices': int(changed.sum()), 'indexAndOtherBuffersPreserved': True,
            'unchangedPositionBytesPreserved': True}


def read_geometry(source):
    """Read the exact original positions and triangle indices in Blender coordinates."""
    data = open(source, 'rb').read()
    magic, version, total = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2 or total != len(data):
        raise ValueError('The source is not a valid GLB 2.0 file.')
    chunks, offset = {}, 12
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        if kind in chunks:
            raise ValueError('Duplicate GLB chunk.')
        chunks[kind] = data[offset:offset + length]
        offset += length
    if offset != len(data) or JSON_CHUNK not in chunks or BIN_CHUNK not in chunks:
        raise ValueError('The GLB chunks are invalid.')
    document, binary = json.loads(chunks[JSON_CHUNK]), chunks[BIN_CHUNK]
    meshes = document.get('meshes', [])
    if len(meshes) != 1 or len(meshes[0].get('primitives', [])) != 1:
        raise ValueError('Toe repair requires one mesh primitive.')
    primitive = meshes[0]['primitives'][0]
    if set(primitive.get('attributes', {})) != {'POSITION'} or primitive.get('mode', 4) != 4 or 'indices' not in primitive:
        raise ValueError('Toe repair requires an unskinned, position-only triangular mesh.')
    if any(any(key in node for key in ('matrix', 'translation', 'rotation', 'scale', 'skin')) for node in document.get('nodes', [])):
        raise ValueError('Toe repair requires untransformed mesh nodes.')

    def read_accessor(index, component, kind, columns, dtype):
        accessor = document['accessors'][index]
        if accessor.get('componentType') not in component or accessor.get('type') != kind or 'sparse' in accessor:
            raise ValueError('Unsupported GLB geometry accessor.')
        view = document['bufferViews'][accessor['bufferView']]
        if view.get('buffer', 0) != 0:
            raise ValueError('Unsupported GLB geometry buffer.')
        item_type = dtype[accessor['componentType']]
        item_size = np.dtype(item_type).itemsize
        stride = int(view.get('byteStride', columns * item_size))
        count = int(accessor['count'])
        start = int(view.get('byteOffset', 0)) + int(accessor.get('byteOffset', 0))
        if count <= 0 or stride < columns * item_size or start < 0 or start + (count - 1) * stride + columns * item_size > len(binary):
            raise ValueError('Geometry buffer extends beyond the GLB.')
        return np.ndarray((count, columns), dtype=item_type, buffer=binary, offset=start, strides=(stride, item_size)).copy()

    positions = read_accessor(primitive['attributes']['POSITION'], (5126,), 'VEC3', 3, {5126: '<f4'})
    indices = read_accessor(primitive['indices'], (5121, 5123, 5125), 'SCALAR', 1, {5121: 'u1', 5123: '<u2', 5125: '<u4'}).reshape(-1)
    if len(indices) % 3 or int(indices.max()) >= len(positions):
        raise ValueError('Invalid GLB triangle indices.')
    blender = np.column_stack((positions[:, 0], -positions[:, 2], positions[:, 1])).astype(np.float32)
    return blender, indices.reshape(-1, 3).astype(np.int64)


def write_subdivided(source, target, points, faces):
    """Append local geometry buffers while retaining the original GLB buffer."""
    original_points, original_faces = read_geometry(source)
    if len(points) < len(original_points) or len(faces) < len(original_faces):
        raise ValueError('Subdivision cannot discard original vertices or faces.')
    if not np.isfinite(points).all() or np.any(faces < 0) or np.any(faces >= len(points)):
        raise ValueError('Invalid subdivided geometry.')
    data = open(source, 'rb').read()
    chunks, offset = [], 12
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        chunks.append((kind, data[offset:offset + length]))
        offset += length
    document = json.loads(next(payload for kind, payload in chunks if kind == JSON_CHUNK))
    binary = bytearray(next(payload for kind, payload in chunks if kind == BIN_CHUNK))
    original_binary = bytes(binary)
    binary.extend(b'\0' * ((-len(binary)) % 4))
    gltf_points = np.column_stack((points[:, 0], points[:, 2], -points[:, 1])).astype('<f4')
    position_offset = len(binary)
    position_bytes = gltf_points.tobytes()
    binary.extend(position_bytes)
    binary.extend(b'\0' * ((-len(binary)) % 4))
    index_offset = len(binary)
    index_bytes = np.asarray(faces, dtype='<u4').tobytes()
    binary.extend(index_bytes)
    views = document['bufferViews']
    position_view = len(views)
    views.append({'buffer': 0, 'byteOffset': position_offset, 'byteLength': len(position_bytes), 'target': 34962})
    index_view = len(views)
    views.append({'buffer': 0, 'byteOffset': index_offset, 'byteLength': len(index_bytes), 'target': 34963})
    primitive = document['meshes'][0]['primitives'][0]
    position = document['accessors'][primitive['attributes']['POSITION']]
    position.update({'bufferView': position_view, 'byteOffset': 0, 'count': len(points),
                     'min': gltf_points.min(axis=0).tolist(), 'max': gltf_points.max(axis=0).tolist()})
    index = document['accessors'][primitive['indices']]
    index.update({'bufferView': index_view, 'byteOffset': 0, 'componentType': 5125, 'count': int(faces.size),
                  'min': [int(faces.min())], 'max': [int(faces.max())]})
    document['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(document, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * ((-len(encoded)) % 4)
    written = [(kind, encoded if kind == JSON_CHUNK else bytes(binary) if kind == BIN_CHUNK else payload) for kind, payload in chunks]
    length = 12 + sum(8 + len(payload) for _, payload in written)
    with open(target, 'wb') as output:
        output.write(struct.pack('<4sII', b'glTF', 2, length))
        for kind, payload in written:
            output.write(struct.pack('<II', len(payload), kind))
            output.write(payload)
    return {'sourceVertices': len(original_points), 'outputVertices': len(points), 'sourceFaces': len(original_faces),
            'outputFaces': len(faces), 'addedVertices': len(points) - len(original_points),
            'sourceBinaryPrefixPreserved': binary[:len(original_binary)] == original_binary,
            'note': 'Only toe-region position and index accessors are replaced; original binary remains retained.'}
