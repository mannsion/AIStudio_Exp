"""Writing mesh.glb: Blender's glTF exporter on the finished scene, then the scene's extras (extras.aistudio.base) patched into the file."""
import json
import struct

import bpy


def write(path, objects, rig, morph_normals=False):
    """The objects and the rig as one GLB, +Y up, skinned (at most 4 influences), morph targets with their names, normals and tangents."""
    bpy.ops.object.select_all(action='DESELECT')
    for obj in [*objects, rig]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(
        filepath=path, export_format='GLB', use_selection=True, export_yup=True, export_apply=False, export_skins=True, export_animations=False,
        export_morph=True, export_morph_normal=morph_normals, export_try_sparse_sk=True, export_normals=True, export_tangents=True, export_texcoords=True,
        export_materials='EXPORT', export_image_format='AUTO', export_all_influences=False, export_extras=False, export_cameras=False, export_lights=False)


def patch_extras(path, extras):
    """Puts `extras` on the scene of a GLB file."""
    with open(path, 'rb') as file:
        data = file.read()
    length = struct.unpack('<I', data[12:16])[0]
    document = json.loads(data[20:20 + length])
    document['scenes'][0].setdefault('extras', {}).update(extras)
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    rest = data[20 + length:]
    out = data[:12] + struct.pack('<I', len(text)) + data[16:20] + text + rest
    out = out[:8] + struct.pack('<I', len(out)) + out[12:]
    with open(path, 'wb') as file:
        file.write(out)


def inspect(path):
    """What the file holds, read back: meshes with their primitives, vertex and triangle counts, morph names, joints, influences."""
    with open(path, 'rb') as file:
        data = file.read()
    length = struct.unpack('<I', data[12:16])[0]
    document = json.loads(data[20:20 + length])
    meshes = {}
    for node in document['nodes']:
        if 'mesh' in node:
            mesh = document['meshes'][node['mesh']]
            primitive = mesh['primitives'][0]
            meshes[node.get('name', mesh.get('name'))] = {
                'vertices': document['accessors'][primitive['attributes']['POSITION']]['count'],
                'triangles': document['accessors'][primitive['indices']]['count'] // 3 if 'indices' in primitive else 0,
                'morphs': len(primitive.get('targets', [])), 'attributes': sorted(primitive['attributes']),
                'skinned': 'JOINTS_0' in primitive['attributes'], 'material': document['materials'][primitive['material']]['name'] if 'material' in primitive else None,
                'morphNames': (mesh.get('extras') or {}).get('targetNames', [])}
    skins = document.get('skins', [])
    return {'meshes': meshes, 'joints': [document['nodes'][i]['name'] for i in skins[0]['joints']] if skins else [], 'bytes': len(data)}
