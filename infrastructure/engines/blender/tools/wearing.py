"""Inside Blender: what the viewer does with a worn item, done on the real thing: the item's meshes are bound to the body's armature by joint name (its own copy of the skeleton goes; its Spring_* joints are added under the body joint they hang from),
the body triangles under its hide mask go, and the spring chains its scene extras list are returned for the export to bake. Shared by the export and the wear sheet."""
import json
import os
import struct

import bpy
import bmesh
import numpy as np


def glb_json(path):
    with open(path, 'rb') as source:
        head = source.read(20)
        length = struct.unpack_from('<I', head, 12)[0]
        return json.loads(source.read(length))


def extras_of(path):
    """The scene's extras.aistudio of an item file ({} when it has none)."""
    try:
        return (glb_json(path).get('scenes', [{}])[0].get('extras') or {}).get('aistudio') or {}
    except Exception:
        return {}


def mask_from_png(path):
    """The hide mask as rows from the TOP of the file (row y is v = y / H of the glTF's own TEXCOORD_0), through Blender's own image reader."""
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = 'Non-Color'
    width, height = image.size
    pixels = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    grey = pixels.reshape(height, width, image.channels)[:, :, 0]
    bpy.data.images.remove(image)
    return (np.flipud(grey) * 255).astype(np.uint8)


def skin_polygons(mesh):
    """Which polygons are the body's skin in the body's atlas: the material called `person` (the head, the eyes, the teeth and the tongue have their own maps, and the hide mask is not made for them). A mesh with no such material is all skin."""
    count = len(mesh.polygons)
    names = [m.name if m else '' for m in mesh.materials]
    wanted = [i for i, n in enumerate(names) if n == 'person' or n.startswith('person')]
    if not wanted:
        return np.ones(count, bool)
    index = np.empty(count, np.int32)
    mesh.polygons.foreach_get('material_index', index)
    return np.isin(index, wanted)


def hidden_polygons(mesh, mask):
    """The body triangles an item hides: its mask at the mean UV of the polygon's corners is above 127, on the body's own atlas only. Blender's v is the glTF's 1 - v."""
    height, width = mask.shape
    if not mesh.uv_layers:
        return np.zeros(len(mesh.polygons), bool)
    loops = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[0].data.foreach_get('uv', loops)
    loops = loops.reshape(-1, 2)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    counts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('loop_start', starts)
    mesh.polygons.foreach_get('loop_total', counts)
    centre = np.add.reduceat(loops, starts, axis=0) / counts[:, None]
    x = np.clip((centre[:, 0] * width).astype(int), 0, width - 1)
    y = np.clip(((1 - centre[:, 1]) * height).astype(int), 0, height - 1)
    return (mask[y, x] > 127) & skin_polygons(mesh)


def delete_polygons(obj, gone):
    """The body without those polygons (shape keys and weights stay on what is left)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(gone)[0]], context='FACES')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def bind_item(path, armature, name=None):
    """Imports an item file and puts its meshes on `armature`. Returns the new mesh objects."""
    scene = bpy.context.scene
    known = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    fresh = [o for o in scene.objects if o not in known]
    item_arm = next((o for o in fresh if o.type == 'ARMATURE'), None)
    if item_arm:
        extra = [b for b in item_arm.data.bones if b.name not in armature.data.bones]
        if extra:
            bpy.context.view_layer.objects.active = armature
            bpy.ops.object.mode_set(mode='EDIT')
            made = {}
            for b in sorted(extra, key=lambda b: len(b.parent_recursive)):
                eb = armature.data.edit_bones.new(b.name)
                eb.head, eb.tail = b.head_local, b.tail_local
                eb.parent = armature.data.edit_bones.get(b.parent.name) if b.parent else None
                made[b.name] = eb
            bpy.ops.object.mode_set(mode='OBJECT')
    meshes = []
    for o in [o for o in fresh if o.type == 'MESH']:
        matrix = o.matrix_world.copy()
        o.parent = armature
        o.matrix_world = matrix
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        mod = o.modifiers.new('Armature', 'ARMATURE')
        mod.object = armature
        for material in o.data.materials:
            if material:
                material.use_backface_culling = False
        meshes.append(o)
    for o in fresh:
        if o.name in bpy.data.objects and o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    return meshes


def spring_rows(extras):
    """The chains an item lists, as the export's bake takes them: {bones, stiffness, damping, gravity, radius}."""
    rows = []
    for chain in extras.get('springs') or []:
        joints = chain.get('joints') or chain.get('bones')
        if joints:
            rows.append({'bones': list(joints), **{k: chain[k] for k in ('stiffness', 'damping', 'gravity', 'radius') if isinstance(chain.get(k), (int, float))}})
    return rows
