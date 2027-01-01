"""Extract the evaluated authored body and hand-joint landmarks for palm projection."""
import json
import sys

import bpy
import numpy as np

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.open_mainfile(filepath=args['template'])
rigs = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
if len(rigs) != 1:
    raise RuntimeError('The template must contain one authored armature')
rig = rigs[0]
candidates = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.vertex_groups.get('body') and
              any(mod.type == 'ARMATURE' and mod.object == rig for mod in obj.modifiers)]
skin = [obj for obj in candidates if any(slot.material and slot.material.name == 'AIStudioSkin' for slot in obj.material_slots)]
bodies = skin if skin else [obj for obj in candidates if not obj.get('asset_name')]
if len(bodies) != 1:
    raise RuntimeError('The template must contain one authored body mesh')
body = bodies[0]
graph = bpy.context.evaluated_depsgraph_get()
evaluated = body.evaluated_get(graph)
mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
try:
    if not mesh.uv_layers.active:
        raise RuntimeError('The authored body has no UV atlas')
    coords = np.empty(len(mesh.vertices) * 3, np.float64)
    mesh.vertices.foreach_get('co', coords)
    matrix = np.asarray(body.matrix_world, dtype=np.float64)
    positions = coords.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    mesh.calc_loop_triangles()
    triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get('vertices', triangles)
    triangles = triangles.reshape(-1, 3)
    loops = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get('loops', loops)
    uv = np.empty(len(mesh.loops) * 2, np.float64)
    mesh.uv_layers.active.data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)[loops.reshape(-1, 3)]
    group_names = {group.index: group.name for group in body.vertex_groups}
    weights = np.zeros((len(mesh.vertices), 2), np.float32)
    for vertex in mesh.vertices:
        for item in vertex.groups:
            name = group_names.get(item.group, '')
            for index, side in enumerate(('Left', 'Right')):
                if name.startswith(f'mixamorig:{side}Hand'):
                    weights[vertex.index, index] += item.weight
    anchors = []
    for side in ('Left', 'Right'):
        prefix = f'mixamorig:{side}Hand'
        bone = rig.data.bones.get(prefix)
        if bone is None:
            raise RuntimeError(f'The template has no {side} hand bone')
        positions_of_hand = [rig.matrix_world @ bone.head_local]
        for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            chain = [rig.data.bones.get(f'{prefix}{finger}{number}') for number in (1, 2, 3)]
            if any(item is None for item in chain):
                raise RuntimeError(f'The template has an incomplete {side} {finger} chain')
            positions_of_hand.extend(rig.matrix_world @ item.head_local for item in chain)
            positions_of_hand.append(rig.matrix_world @ chain[-1].tail_local)
        anchors.append(np.asarray(positions_of_hand, dtype=np.float64))
    np.savez(args['out'], positions=positions, triangles=triangles, uv=uv, weights=weights,
             anchors=np.asarray(anchors))
finally:
    evaluated.to_mesh_clear()
