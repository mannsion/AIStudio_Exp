"""Safely restore glTF seam connectivity while retaining corner UVs and hard normals."""
import json
import struct

import bpy


def import_connected(path, *, required=False):
    """Merge only Blender-compatible vertices; reject custom point attributes.

    Blender's glTF merge includes positions, normals, joints, weights and every
    morph delta in its deduplication key. UVs remain per-corner. Its importer
    does not include custom point attributes in that key, so those assets must
    not be silently merged.
    """
    with open(path, 'rb') as source:
        header = source.read(20)
        if len(header) != 20 or header[:4] != b'glTF' or struct.unpack_from('<I', header, 4)[0] != 2:
            raise ValueError('Connected import requires a glTF 2.0 binary')
        length, kind = struct.unpack_from('<II', header, 12)
        if kind != 0x4e4f534a:
            raise ValueError('GLB JSON chunk is missing')
        document = json.loads(source.read(length))
    custom = sorted({name for mesh in document.get('meshes', []) for primitive in mesh.get('primitives', [])
                     for name in primitive.get('attributes', {}) if name.startswith('_') or name.startswith('KHR_')})
    reason = 'custom point attributes: ' + ', '.join(custom) if custom else None
    for mesh in document.get('meshes', []):
        materials = {primitive.get('material') for primitive in mesh.get('primitives', [])}
        if len(materials) > 1:
            reason = reason or 'distinct material boundaries within one mesh'
    if reason and required:
        raise ValueError('Connected import cannot safely merge: ' + reason)
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True, merge_vertices=not bool(reason))
    return {'merged': not bool(reason), **({'reason': reason} if reason else {})}
