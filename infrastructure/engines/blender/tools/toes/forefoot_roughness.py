"""Create an inspectable forefoot roughness variant without changing geometry or images."""
import copy
import json
import struct

import numpy as np

from forefoot_assemble import accessor, chunks


def finish(source_path, report, target_path, roughness=.8):
    if not 0 <= roughness <= 1:
        raise ValueError('Roughness must be between zero and one.')
    doc, binary = chunks(source_path)
    primitives = doc['meshes'][0]['primitives']
    if len(primitives) != 3:
        raise ValueError('Expected an assembled three-primitive forefoot mesh.')
    original_body_material = primitives[0]['material']
    if primitives[1]['material'] != original_body_material:
        raise ValueError('Unexpected clipped body material.')
    def points(primitive):
        p = accessor(doc, binary, primitive['attributes']['POSITION'], 3).astype(np.float64)
        return np.column_stack((p[:, 0], -p[:, 2], p[:, 1]))
    body_points = points(primitives[0])
    low, high = body_points.min(0), body_points.max(0)
    height = high[2] - low[2]
    midpoint = (low[0] + high[0]) / 2
    if height <= 0: raise ValueError('Invalid body height.')
    def clone_material(index):
        material = copy.deepcopy(doc['materials'][index])
        material['name'] = material.get('name', 'material') + ' foot roughness'
        pbr = material.setdefault('pbrMetallicRoughness', {})
        pbr.pop('metallicRoughnessTexture', None)
        pbr['roughnessFactor'] = float(roughness)
        pbr['metallicFactor'] = 0.
        doc['materials'].append(material)
        return len(doc['materials']) - 1
    foot_body_material = clone_material(original_body_material)
    foot_graft_material = clone_material(primitives[2]['material'])
    def index_accessor(values):
        while len(binary) % 4: binary.append(0)
        data = np.asarray(values, dtype='<u4').reshape(-1)
        offset = len(binary); binary.extend(data.tobytes())
        view = len(doc['bufferViews'])
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': offset, 'byteLength': data.nbytes, 'target': 34963})
        index = len(doc['accessors'])
        doc['accessors'].append({'bufferView': view, 'componentType': 5125, 'count': len(data), 'type': 'SCALAR'})
        return index
    output = []
    selected = []
    for primitive in primitives[:2]:
        xyz = points(primitive)
        faces = accessor(doc, binary, primitive['indices'], 1).reshape(-1, 3).copy()
        vertices = xyz[faces]
        mask = np.zeros(len(faces), dtype=bool)
        for side, sign in (('Left', 1), ('Right', -1)):
            setting = report['feet'][side]
            projection = vertices[:, :, :2] @ np.asarray(setting['cutPlaneNormal'])
            local = (((vertices[:, :, 0] - midpoint) * sign > 0) & (vertices[:, :, 2] < low[2] + height * .08)).all(axis=1)
            mask |= local & (np.abs(projection - setting['cutPlaneOffset']) < height * .015).any(axis=1)
        if (~mask).any():
            original = copy.deepcopy(primitive); original['indices'] = index_accessor(faces[~mask]); output.append(original)
        if mask.any():
            local = copy.deepcopy(primitive); local['indices'] = index_accessor(faces[mask]); local['material'] = foot_body_material; output.append(local)
        selected.append(int(mask.sum()))
    graft = copy.deepcopy(primitives[2]); graft['material'] = foot_graft_material; output.append(graft)
    doc['meshes'][0]['primitives'] = output
    while len(binary) % 4: binary.append(0)
    doc['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(doc, separators=(',', ':')).encode(); encoded += b' ' * (-len(encoded) % 4)
    with open(target_path, 'wb') as out:
        out.write(struct.pack('<4sII', b'glTF', 2, 28 + len(encoded) + len(binary)))
        out.write(struct.pack('<II', len(encoded), 0x4e4f534a)); out.write(encoded)
        out.write(struct.pack('<II', len(binary), 0x004e4942)); out.write(binary)
    return {'roughness': roughness, 'metallic': 0., 'bodySeamTriangles': selected,
            'graftMaterialChanged': True, 'geometryAndImageBufferPrefixRetained': True,
            'note': 'Body material outside the foot seam remains unchanged; the original mesh is retained.'}
