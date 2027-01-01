"""Assemble a foot edit while retaining the original body GLB buffers and UVs."""
import copy
import json
import struct

import numpy as np

from textured_glb import read_textured


def chunks(path):
    with open(path, 'rb') as stream:
        data = stream.read()
    magic, version, total = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2 or total != len(data):
        raise ValueError('Expected a valid GLB 2 file.')
    count, kind = struct.unpack_from('<II', data, 12)
    if kind != 0x4e4f534a:
        raise ValueError('Missing GLB JSON.')
    document = json.loads(data[20:20 + count])
    offset = 20 + count
    count, kind = struct.unpack_from('<II', data, offset)
    if kind != 0x004e4942 or offset + 8 + count != len(data):
        raise ValueError('Expected one GLB binary buffer.')
    return document, bytearray(data[offset + 8:])


def accessor(document, binary, index, columns):
    a = document['accessors'][index]
    view = document['bufferViews'][a['bufferView']]
    types = {5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
    if a.get('sparse') or a['componentType'] not in types:
        raise ValueError('Unsupported geometry accessor.')
    dtype = np.dtype(types[a['componentType']])
    stride = view.get('byteStride', columns * dtype.itemsize)
    offset = view.get('byteOffset', 0) + a.get('byteOffset', 0)
    return np.ndarray((a['count'], columns), dtype=dtype, buffer=binary, offset=offset, strides=(stride, dtype.itemsize))


def assemble(source_path, candidate_path, report, output_path):
    source, original_binary = chunks(source_path)
    candidate, candidate_binary = chunks(candidate_path)
    state = read_textured(source_path)
    meshes = candidate.get('meshes', [])
    if len(meshes) != 1 or len(meshes[0].get('primitives', [])) != 2:
        raise ValueError('Expected a body and one forefoot primitive.')
    original_primitive = source['meshes'][0]['primitives'][0]
    body, graft = meshes[0]['primitives']
    original_name = source['materials'][original_primitive['material']].get('name')
    if candidate['materials'][body['material']].get('name') != original_name:
        raise ValueError('Candidate body material does not match the source.')
    low, high = state['points'].min(axis=0), state['points'].max(axis=0)
    height = high[2] - low[2]
    midpoint = (low[0] + high[0]) / 2
    tolerance = height * 2e-6
    source_faces = state['faces']
    source_xyz = state['points'][source_faces]
    keep = np.ones(len(source_faces), dtype=bool)
    for label, sign in (('Left', 1), ('Right', -1)):
        settings = report['feet'][label]
        normal = np.asarray(settings['cutPlaneNormal'])
        projection = source_xyz[:, :, :2] @ normal
        local = (((source_xyz[:, :, 0] - midpoint) * sign > 0) & (source_xyz[:, :, 2] < low[2] + .14 * height)).all(axis=1)
        keep &= ~(local & (projection > settings['cutPlaneOffset'] - tolerance).any(axis=1))
    body_positions = accessor(candidate, candidate_binary, body['attributes']['POSITION'], 3).astype(np.float64)
    body_points = np.column_stack((body_positions[:, 0], -body_positions[:, 2], body_positions[:, 1]))
    body_faces = accessor(candidate, candidate_binary, body['indices'], 1).reshape(-1, 3).astype(np.int64)
    body_xyz = body_points[body_faces]
    local_body = np.zeros(len(body_faces), dtype=bool)
    for label, sign in (('Left', 1), ('Right', -1)):
        settings = report['feet'][label]
        projection = body_xyz[:, :, :2] @ np.asarray(settings['cutPlaneNormal'])
        local = (((body_xyz[:, :, 0] - midpoint) * sign > 0) & (body_xyz[:, :, 2] < low[2] + .14 * height)).all(axis=1)
        local_body |= local & (np.abs(projection - settings['cutPlaneOffset']) <= tolerance).any(axis=1)
    if keep.all() or not local_body.any():
        raise ValueError('Foot cut selection did not isolate replacement triangles.')
    document = copy.deepcopy(source)
    binary = original_binary
    for key in ('bufferViews', 'accessors', 'images', 'textures', 'samplers', 'materials'):
        document.setdefault(key, [])
    def append_view(data, target=None):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(data)
        view = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)}
        if target is not None:
            view['target'] = target
        document['bufferViews'].append(view)
        return len(document['bufferViews']) - 1
    def add_array(values, component, kind, target):
        dtype = '<f4' if component == 5126 else '<u4'
        values = np.asarray(values, dtype=dtype)
        view = append_view(values.tobytes(), target)
        entry = {'bufferView': view, 'componentType': component, 'count': len(values), 'type': kind}
        if kind == 'VEC3' and component == 5126:
            entry['min'] = values.min(axis=0).astype(float).tolist()
            entry['max'] = values.max(axis=0).astype(float).tolist()
        document['accessors'].append(entry)
        return len(document['accessors']) - 1
    def add_indices(values):
        return add_array(np.asarray(values).reshape(-1), 5125, 'SCALAR', 34963)
    retained = copy.deepcopy(original_primitive)
    retained['indices'] = add_indices(source_faces[keep])
    def compact_primitive(primitive, faces, material):
        used, inverse = np.unique(np.asarray(faces).reshape(-1), return_inverse=True)
        attributes = {}
        for name, columns, kind in (('POSITION', 3, 'VEC3'), ('NORMAL', 3, 'VEC3'), ('TEXCOORD_0', 2, 'VEC2')):
            if name not in primitive['attributes']:
                raise ValueError('Candidate is missing a required geometry attribute.')
            values = accessor(candidate, candidate_binary, primitive['attributes'][name], columns)[used]
            attributes[name] = add_array(values, 5126, kind, 34962)
        return {'attributes': attributes, 'indices': add_indices(inverse), 'material': material, 'mode': 4}
    texture_map, image_map, sampler_map = {}, {}, {}
    def copy_image(index):
        if index not in image_map:
            item = copy.deepcopy(candidate['images'][index])
            if 'bufferView' not in item:
                raise ValueError('Expected an embedded candidate image.')
            view = candidate['bufferViews'][item['bufferView']]
            start = view.get('byteOffset', 0)
            item['bufferView'] = append_view(candidate_binary[start:start + view['byteLength']])
            document['images'].append(item)
            image_map[index] = len(document['images']) - 1
        return image_map[index]
    def copy_texture(index):
        if index not in texture_map:
            item = copy.deepcopy(candidate['textures'][index])
            item['source'] = copy_image(item['source'])
            if 'sampler' in item:
                old = item['sampler']
                if old not in sampler_map:
                    document['samplers'].append(copy.deepcopy(candidate['samplers'][old]))
                    sampler_map[old] = len(document['samplers']) - 1
                item['sampler'] = sampler_map[old]
            document['textures'].append(item)
            texture_map[index] = len(document['textures']) - 1
        return texture_map[index]
    def remap_textures(value):
        if isinstance(value, dict):
            if 'index' in value and isinstance(value['index'], int):
                value['index'] = copy_texture(value['index'])
            for child in value.values(): remap_textures(child)
        elif isinstance(value, list):
            for child in value: remap_textures(child)
    material = copy.deepcopy(candidate['materials'][graft['material']])
    remap_textures(material)
    document['materials'].append(material)
    clipped = compact_primitive(body, body_faces[local_body], original_primitive['material'])
    graft_faces = accessor(candidate, candidate_binary, graft['indices'], 1).reshape(-1, 3)
    new_graft = compact_primitive(graft, graft_faces, len(document['materials']) - 1)
    document['meshes'][0]['primitives'] = [retained, clipped, new_graft]
    while len(binary) % 4: binary.append(0)
    document['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(document, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 4)
    total = 12 + 8 + len(encoded) + 8 + len(binary)
    with open(output_path, 'wb') as output:
        output.write(struct.pack('<4sII', b'glTF', 2, total))
        output.write(struct.pack('<II', len(encoded), 0x4e4f534a)); output.write(encoded)
        output.write(struct.pack('<II', len(binary), 0x004e4942)); output.write(binary)
    return {'originalTrianglesRetained': int(keep.sum()), 'originalLocalTrianglesRemoved': int((~keep).sum()),
            'clippedBodyTrianglesAdded': int(local_body.sum()), 'originalBinaryPrefixRetained': True,
            'note': 'Original body buffers and material are retained; local cut triangles come from the fitted candidate.'}
