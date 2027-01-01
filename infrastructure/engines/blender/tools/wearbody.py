"""Inside Blender: the finished body as numpy for the wear tools: welded points in the glTF's frame (+Y up, facing +Z), its triangles, the UV of every corner (v as the glTF stores it), the skin weights of every point and the skeleton."""
import numpy as np

import bpy

from wearlib import weld


def load_body(path, skin_material='person'):
    """Imports the finished body's glb. Returns the body as a dict (arrays) and the armature object."""
    import sys, os
    here = os.path.dirname(os.path.abspath(__file__))
    for place in ('/engine', os.path.join(here, '..', '..', 'common')):
        if os.path.isdir(place) and place not in sys.path:
            sys.path.insert(0, place)
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    scene = bpy.context.scene
    arm = next(o for o in scene.objects if o.type == 'ARMATURE')
    skin = max((o for o in scene.objects if o.type == 'MESH' and len(o.vertex_groups)), key=lambda o: len(o.data.vertices))
    me = skin.data
    count = len(me.vertices)
    co = np.empty(count * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3).astype(np.float64)
    raw = np.c_[co[:, 0], co[:, 2], -co[:, 1]]                       # glTF frame
    inverse, first = weld(raw)
    points = raw[first]
    tris = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get('vertices', tris)
    tris = inverse[tris.reshape(-1, 3)]
    material = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get('material_index', material)
    skin_ids = [i for i, m in enumerate(me.materials) if m and m.name.startswith('person')] or [0]
    skin_polygon = np.isin(material, skin_ids)
    uv = np.zeros((len(tris), 3, 2))
    if me.uv_layers:
        flat = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[0].data.foreach_get('uv', flat)
        flat = flat.reshape(-1, 2)
        starts = np.empty(len(me.polygons), np.int64)
        me.polygons.foreach_get('loop_start', starts)
        corner = starts[:, None] + np.arange(3)[None, :]
        uv = flat[corner].astype(np.float64)
        uv[..., 1] = 1.0 - uv[..., 1]                                 # as the glTF stores it
    names = [g.name for g in skin.vertex_groups]
    weights = np.zeros((len(points), len(names)), np.float32)
    for vertex in me.vertices:
        for link in vertex.groups:
            weights[inverse[vertex.index], link.group] = link.weight
    bones = list(arm.data.bones)
    heads = np.array([[b.head_local[0], b.head_local[2], -b.head_local[1]] for b in bones])
    tails = np.array([[b.tail_local[0], b.tail_local[2], -b.tail_local[1]] for b in bones])
    body = {'points': points, 'tris': tris, 'uv': uv, 'material': material, 'skin_polygon': skin_polygon, 'materials': [m.name if m else '' for m in me.materials], 'weights': weights, 'groups': names,
            'bones': [b.name for b in bones], 'bone_heads': heads, 'bone_tails': tails, 'bone_parents': [bones.index(b.parent) if b.parent else -1 for b in bones]}
    return body, arm, skin


def albedo_of(skin, material='person'):
    """The body's skin colour map as (H, W, 3) uint8 with row y at v = y / H (the glTF's own order), or None."""
    for slot in skin.material_slots:
        m = slot.material
        if m and m.name == material and m.use_nodes:
            for node in m.node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image and node.image.size[0] > 4:
                    img = node.image
                    w, h = img.size
                    px = np.empty(w * h * img.channels, np.float32)
                    img.pixels.foreach_get(px)
                    a = px.reshape(h, w, img.channels)[:, :, :3]
                    a = np.flipud(a)
                    # sRGB for what is stored linear
                    return (np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8) if img.colorspace_settings.name != 'sRGB' else (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return None


def underwear_faces(body, albedo):
    """Which body triangles the underwear is: grey, dark and colourless in the skin map at the triangle's UV centroid."""
    if albedo is None:
        return np.zeros(len(body['tris']), bool)
    h, w = albedo.shape[:2]
    c = body['uv'].mean(axis=1)
    x = np.clip((c[:, 0] * w).astype(int), 0, w - 1)
    y = np.clip((c[:, 1] * h).astype(int), 0, h - 1)
    px = albedo[y, x].astype(int)
    spread = px.max(axis=1) - px.min(axis=1)
    return (spread < 26) & (px.mean(axis=1) < 150) & (px.mean(axis=1) > 25) & body['skin_polygon']
