"""Strict native-GLB correspondence and weight-only skin writeback."""
import copy
import hashlib
import json
import struct
from dataclasses import dataclass

import numpy as np

from soma import MIXAMO, MIXAMO_PARENTS, bone_key


@dataclass(frozen=True)
class Part:
    node: int
    mesh: int
    primitive: int
    asset_part: int
    asset_start: int
    count: int
    body_start: int


@dataclass
class Source:
    document: dict
    binary: bytes
    digest: str
    joint_names: list
    parents: np.ndarray
    joints: np.ndarray
    body_parts: list
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    total_parts: int
    max_bind_error: float


def _read(path):
    with open(path, 'rb') as handle:
        raw = handle.read()
    if len(raw) < 28 or raw[:4] != b'glTF' or struct.unpack_from('<I', raw, 4)[0] != 2 or struct.unpack_from('<I', raw, 8)[0] != len(raw):
        raise ValueError('Authored skin input must be a complete glTF 2.0 binary')
    size, kind = struct.unpack_from('<II', raw, 12)
    if kind != 0x4e4f534a or 20 + size + 8 > len(raw):
        raise ValueError('Authored skin input has an invalid JSON chunk')
    document = json.loads(raw[20:20 + size])
    length, kind = struct.unpack_from('<II', raw, 20 + size)
    start = 28 + size
    if kind != 0x004e4942 or start + length != len(raw):
        raise ValueError('Authored skin input requires exactly one binary chunk')
    buffers = document.get('buffers', [])
    if len(buffers) != 1 or buffers[0].get('uri') or buffers[0].get('byteLength', 0) > length:
        raise ValueError('Authored skin input cannot use external or multiple buffers')
    return document, raw[start:], hashlib.sha256(raw).hexdigest()


def _accessor(document, binary, index):
    accessor = document['accessors'][index]
    if accessor.get('sparse') is not None or 'bufferView' not in accessor:
        raise ValueError('Sparse or missing mesh accessors are unsupported')
    view = document['bufferViews'][accessor['bufferView']]
    if view.get('buffer', 0) != 0 or 'EXT_meshopt_compression' in view.get('extensions', {}):
        raise ValueError('Compressed or external mesh accessors are unsupported')
    dtype = {5121: '<u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}.get(accessor.get('componentType'))
    components = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}.get(accessor.get('type'))
    if dtype is None or components is None:
        raise ValueError('Unsupported mesh accessor format')
    dtype = np.dtype(dtype)
    count = int(accessor['count'])
    offset = int(view.get('byteOffset', 0)) + int(accessor.get('byteOffset', 0))
    stride = int(view.get('byteStride', components * dtype.itemsize))
    row = components * dtype.itemsize
    view_end = int(view.get('byteOffset', 0)) + int(view['byteLength'])
    end = offset if count == 0 else offset + (count - 1) * stride + row
    if count < 0 or stride < row or offset < 0 or end > min(view_end, len(binary)):
        raise ValueError('Mesh accessor exceeds its buffer view')
    return np.ndarray((count, components), dtype=dtype, buffer=binary, offset=offset,
                      strides=(stride, dtype.itemsize)).copy()


def _local(node):
    if 'matrix' in node:
        if any(key in node for key in ('translation', 'rotation', 'scale')):
            raise ValueError('A glTF node cannot combine a matrix with TRS')
        matrix = np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    else:
        q = np.asarray(node.get('rotation', [0, 0, 0, 1]), dtype=np.float64)
        scale = np.asarray(node.get('scale', [1, 1, 1]), dtype=np.float64)
        translation = np.asarray(node.get('translation', [0, 0, 0]), dtype=np.float64)
        if q.shape != (4,) or scale.shape != (3,) or translation.shape != (3,) or abs(np.linalg.norm(q) - 1) > 1e-4:
            raise ValueError('Invalid glTF node transform')
        x, y, z, w = q
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                                    [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                                    [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]]) @ np.diag(scale)
        matrix[:3, 3] = translation
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3, :3])) < 1e-12:
        raise ValueError('Singular or non-finite glTF node transform')
    return matrix


def inspect(path, asset):
    """Map each loader part to one exact native primitive, then isolate skin."""
    document, binary, digest = _read(path)
    nodes, skins = document.get('nodes', []), document.get('skins', [])
    if len(skins) != 1 or len(skins[0].get('joints', [])) != 52:
        raise ValueError('Authored skin input requires exactly one 52-joint skin')
    joints = skins[0]['joints']
    if len(set(joints)) != 52 or 'inverseBindMatrices' not in skins[0]:
        raise ValueError('Authored skin input has duplicate joints or no inverse binds')
    names = [nodes[index].get('name', '') for index in joints]
    keys = [bone_key(name) for name in names]
    if len(set(keys)) != 52 or set(keys) != set(MIXAMO):
        raise ValueError('Authored skin input must contain each 52-core joint exactly once')
    parent = {}
    for index, node in enumerate(nodes):
        for child in node.get('children', []):
            if child in parent or child < 0 or child >= len(nodes):
                raise ValueError('glTF node hierarchy is not a tree')
            parent[child] = index
    lookup = {node: index for index, node in enumerate(joints)}
    parents = np.full(52, -1, dtype=np.int64)
    for index, node in enumerate(joints):
        actual = parent.get(node)
        expected = MIXAMO_PARENTS[keys[index]]
        if expected is None:
            if actual in lookup:
                raise ValueError('Hips must be the only core root')
        elif actual not in lookup or keys[lookup[actual]] != expected:
            raise ValueError(f'Invalid authored parent for {keys[index]}')
        else:
            parents[index] = lookup[actual]
    cache, visiting = {}, set()
    def world(index):
        if index not in cache:
            if index in visiting:
                raise ValueError('Cyclic glTF node hierarchy')
            visiting.add(index)
            local = _local(nodes[index])
            cache[index] = world(parent[index]) @ local if index in parent else local
            visiting.remove(index)
        return cache[index]
    joint_positions = np.asarray([world(index)[:3, 3] for index in joints], dtype=np.float32)
    if any(parent_index >= index for index, parent_index in enumerate(parents) if parent_index >= 0):
        raise ValueError('Authored joint order must be parent-first for the tokenizer')
    inverse_bind_index = skins[0]['inverseBindMatrices']
    inverse_bind_accessor = document['accessors'][inverse_bind_index]
    if inverse_bind_accessor.get('type') != 'MAT4' or inverse_bind_accessor.get('componentType') != 5126:
        raise ValueError('Authored inverse binds must be float matrices')
    inverse_binds = _accessor(document, binary, inverse_bind_index).reshape(-1, 4, 4).transpose(0, 2, 1)
    if inverse_binds.shape != (52, 4, 4) or not np.isfinite(inverse_binds).all():
        raise ValueError('Authored inverse binds are missing or non-finite')

    vertices = np.asarray(asset.vertices)
    faces = np.asarray(asset.faces)
    normals = np.asarray(asset.vertex_normals)
    vertex_bounds = np.r_[0, np.asarray(asset.vertex_bias, dtype=np.int64)]
    face_bounds = np.r_[0, np.asarray(asset.face_bias, dtype=np.int64)]
    part_count = len(asset.mesh_names)
    if len(vertex_bounds) != part_count + 1 or len(face_bounds) != part_count + 1 or normals.shape != vertices.shape:
        raise ValueError('SkinTokens loader did not preserve part boundaries')
    tolerance = max(float(np.ptp(vertices, axis=0).max()), 1e-6) * 1e-7
    candidates = []
    max_bind_error = 0.0
    mesh_references = [node['mesh'] for node in nodes if 'mesh' in node]
    if len(mesh_references) != len(set(mesh_references)):
        raise ValueError('Instanced mesh nodes are unsupported')
    used_meshes = set()
    for node_index, node in enumerate(nodes):
        if 'mesh' not in node:
            continue
        mesh_index = node['mesh']
        if mesh_index in used_meshes or node.get('skin') != 0:
            raise ValueError('Instanced or differently skinned mesh nodes are unsupported')
        used_meshes.add(mesh_index)
        inverse_mesh = np.linalg.inv(world(node_index))
        error = max(float(np.max(np.abs(inverse_mesh @ world(joint) @ inverse_binds[index] - np.eye(4))))
                    for index, joint in enumerate(joints))
        max_bind_error = max(max_bind_error, error)
        if error > 2e-5:
            raise ValueError(f'{node.get("name", node_index)} is not in the authored bind pose')
        for primitive_index, primitive in enumerate(document['meshes'][mesh_index]['primitives']):
            attrs = primitive.get('attributes', {})
            if primitive.get('mode', 4) != 4 or 'indices' not in primitive or any(name not in attrs for name in ('POSITION', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0')):
                raise ValueError('Authored skin requires indexed, UV-mapped, skinned triangle primitives')
            if any(name in attrs for name in ('JOINTS_1', 'WEIGHTS_1')) or 'KHR_draco_mesh_compression' in primitive.get('extensions', {}):
                raise ValueError('Additional or compressed skin attributes are unsupported')
            positions = _accessor(document, binary, attrs['POSITION']).astype(np.float64)
            if positions.shape[1] != 3 or not np.isfinite(positions).all():
                raise ValueError('Invalid native vertex positions')
            matrix = world(node_index)
            positions = positions @ matrix[:3, :3].T + matrix[:3, 3]
            indices = _accessor(document, binary, primitive['indices']).reshape(-1)
            if len(indices) % 3 or (len(indices) and indices.max() >= len(positions)):
                raise ValueError('Invalid native triangle indices')
            triangles = indices.reshape(-1, 3)
            matches = []
            for part in range(part_count):
                candidate = vertices[vertex_bounds[part]:vertex_bounds[part + 1]]
                topology = faces[face_bounds[part]:face_bounds[part + 1]] - vertex_bounds[part]
                if candidate.shape == positions.shape and topology.shape == triangles.shape and np.array_equal(topology, triangles) and np.allclose(candidate, positions, rtol=0, atol=tolerance):
                    matches.append(part)
            if len(matches) != 1:
                raise ValueError(f'Native primitive {node_index}:{primitive_index} does not have a unique exact loader correspondence')
            material_index = primitive.get('material')
            material = document.get('materials', [])[material_index].get('name', '') if material_index is not None else ''
            candidates.append((node_index, mesh_index, primitive_index, matches[0], material))
    if len(candidates) != part_count or len({entry[3] for entry in candidates}) != part_count:
        raise ValueError('Native and SkinTokens mesh parts do not correspond one-to-one')
    body = [entry for entry in candidates if entry[4] == 'AIStudioSkin']
    if not body:
        raise ValueError('Authored skin input has no uniquely identified AIStudioSkin body')
    body_parts, body_vertices, body_faces, body_normals = [], [], [], []
    offset = 0
    for node_index, mesh_index, primitive_index, part, _ in body:
        first, last = int(vertex_bounds[part]), int(vertex_bounds[part + 1])
        body_parts.append(Part(node_index, mesh_index, primitive_index, part, first, last - first, offset))
        body_vertices.append(vertices[first:last].copy())
        body_normals.append(normals[first:last].copy())
        body_faces.append(faces[face_bounds[part]:face_bounds[part + 1]] - first + offset)
        offset += last - first
    return Source(document, binary, digest, names, parents, joint_positions, body_parts,
                  np.concatenate(body_vertices), np.concatenate(body_faces), np.concatenate(body_normals), part_count, max_bind_error)


def write(source, dense, channel_names, path):
    """Append only body skin accessors; retain all original binary data and nodes."""
    dense = np.asarray(dense, dtype=np.float64)
    if dense.shape != (len(source.vertices), 52) or not np.isfinite(dense).all():
        raise ValueError('Predicted skin must have one finite 52-channel row per body vertex')
    if len(channel_names) != 52 or len(set(channel_names)) != 52 or set(channel_names) != set(source.joint_names):
        raise ValueError('Predicted skin channels do not map uniquely to native joints')
    if np.any(dense < 0):
        raise ValueError('Predicted skin contains negative weights')
    total_mass = dense.sum(axis=1)
    if np.any(total_mass <= 1e-12):
        raise ValueError('Predicted skin contains an unweighted body vertex')
    order = np.argsort(-dense, axis=1, kind='stable')[:, :4]
    selected = np.take_along_axis(dense, order, axis=1)
    total = selected.sum(axis=1)
    if np.any(total <= 1e-12):
        raise ValueError('Predicted skin contains an unweighted body vertex')
    discarded = np.maximum(0., 1 - total / total_mass)
    selected /= total[:, None]
    native = np.asarray([source.joint_names.index(name) for name in channel_names], dtype=np.uint16)
    indices = native[order]
    document = copy.deepcopy(source.document)
    blob = bytearray(source.binary)
    def append(array, component, kind):
        blob.extend(b'\0' * (-len(blob) % 4))
        offset = len(blob)
        array = np.ascontiguousarray(array)
        blob.extend(array.tobytes())
        views = document.setdefault('bufferViews', [])
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': array.nbytes, 'target': 34962})
        accessors = document.setdefault('accessors', [])
        accessors.append({'bufferView': len(views) - 1, 'componentType': component, 'count': len(array), 'type': kind})
        return len(accessors) - 1
    for part in source.body_parts:
        span = slice(part.body_start, part.body_start + part.count)
        attrs = document['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
        attrs['JOINTS_0'] = append(indices[span].astype('<u2'), 5123, 'VEC4')
        attrs['WEIGHTS_0'] = append(selected[span].astype('<f4'), 5126, 'VEC4')
    document['buffers'][0]['byteLength'] = len(blob)
    text = json.dumps(document, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    blob.extend(b'\0' * (-len(blob) % 4))
    with open(path, 'wb') as handle:
        handle.write(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)))
        handle.write(struct.pack('<II', len(text), 0x4e4f534a))
        handle.write(text)
        handle.write(struct.pack('<II', len(blob), 0x004e4942))
        handle.write(blob)
    verify(source, path)
    return {'vertices': len(dense), 'parts': source.total_parts, 'bodyParts': len(source.body_parts),
            'joints': 52, 'maxInfluences': int((selected > 1e-7).sum(axis=1).max()),
            'maxWeightSumError': float(np.max(np.abs(selected.astype(np.float32).sum(axis=1) - 1))),
            'discardedMassP95': float(np.quantile(discarded, .95)), 'maxDiscardedMass': float(discarded.max()),
            'sourceMeshSha256': source.digest, 'maxBindPoseError': source.max_bind_error, 'garmentWeightsPreserved': True}


def verify(source, path):
    """Fail if anything besides appended body skin accessors was changed."""
    document, binary, _ = _read(path)
    if binary[:len(source.binary)] != source.binary:
        raise ValueError('Weight output changed the original binary data')
    restored = copy.deepcopy(document)
    max_influences, max_sum_error = 0, 0.0
    for part in source.body_parts:
        attrs = restored['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
        joints = _accessor(document, binary, attrs['JOINTS_0'])
        weights = _accessor(document, binary, attrs['WEIGHTS_0'])
        if joints.shape != (part.count, 4) or weights.shape != (part.count, 4) or np.any(joints >= 52) or not np.isfinite(weights).all() or np.any(weights < 0) or np.max(np.abs(weights.sum(axis=1) - 1)) > 1e-5:
            raise ValueError('Weight output failed influence validation')
        max_influences = max(max_influences, int((weights > 0).sum(axis=1).max()))
        max_sum_error = max(max_sum_error, float(np.max(np.abs(weights.sum(axis=1) - 1))))
        original = source.document['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
        attrs['JOINTS_0'], attrs['WEIGHTS_0'] = original['JOINTS_0'], original['WEIGHTS_0']
    restored['accessors'] = restored['accessors'][:len(source.document['accessors'])]
    restored['bufferViews'] = restored['bufferViews'][:len(source.document['bufferViews'])]
    restored['buffers'][0]['byteLength'] = source.document['buffers'][0]['byteLength']
    if restored != source.document:
        raise ValueError('Weight output changed the authored mesh, skeleton or materials')
    return {'sourceMeshSha256': source.digest, 'joints': 52, 'vertices': len(source.vertices),
            'maxInfluences': max_influences, 'maxWeightSumError': max_sum_error}
