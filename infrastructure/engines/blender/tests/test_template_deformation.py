"""Compare authored and four-influence deformation of a synthetic MPFB fixture."""
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion
from mathutils.kdtree import KDTree

argv = sys.argv[sys.argv.index('--') + 1:]
template, mesh_path = argv
poses = [('rest', None, 0), ('elbow', 'mixamorig:LeftForeArm', 1.2),
         ('knee', 'mixamorig:LeftLeg', 1.2), ('raised_arm', 'mixamorig:LeftArm', 1.2)]


def points(obj):
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        return np.array([obj.matrix_world @ vertex.co for vertex in mesh.vertices], dtype=np.float64)
    finally:
        evaluated.to_mesh_clear()


bpy.ops.wm.open_mainfile(filepath=template)
source_rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
source_obj = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == source_rig for m in obj.modifiers))
source_rest = points(source_obj)
height = float(np.ptp(source_rest[:, 2]))
graph = bpy.context.evaluated_depsgraph_get()
evaluated = source_obj.evaluated_get(graph)
source_mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
group_names = {group.index: group.name for group in source_obj.vertex_groups}
weights = []
for vertex in source_mesh.vertices:
    pairs = sorted(((group_names[g.group], float(g.weight)) for g in vertex.groups
                    if g.group in group_names and group_names[g.group] in source_rig.data.bones and g.weight > 0),
                   key=lambda pair: -pair[1])[:4]
    total = sum(weight for _, weight in pairs)
    if not total:
        raise RuntimeError(f'Unweighted visible vertex {vertex.index}')
    weights.append([(name, weight / total) for name, weight in pairs])
evaluated.to_mesh_clear()
source_pose = {}
transforms = {}
for name, bone_name, angle in poses:
    for bone in source_rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    if bone_name:
        bone = source_rig.pose.bones[bone_name]
        bone.rotation_mode = 'QUATERNION'
        bone.rotation_quaternion = Quaternion((1, 0, 0), angle)
    bpy.context.view_layer.update()
    source_pose[name] = points(source_obj)
    transforms[name] = {bone.name: source_rig.matrix_world @ bone.matrix @ bone.bone.matrix_local.inverted() @ source_rig.matrix_world.inverted()
                        for bone in source_rig.pose.bones}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=mesh_path, disable_bone_shape=True)
target_rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
targets = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
target_rest = np.concatenate([points(obj) for obj in targets])
tree = KDTree(len(source_rest))
for index, p in enumerate(source_rest):
    tree.insert(p, index)
tree.balance()
indexes, max_distance = [], 0.0
for position in target_rest:
    _, index, distance = tree.find(position)
    indexes.append(index)
    max_distance = max(max_distance, distance)
if max_distance > height * 8e-6:
    raise RuntimeError(f'Rest surface mismatch {max_distance}')

for name, _, _ in poses:
    # Apply the source armature's same world-space skin transforms to the same
    # rest vertices, once with the four retained normalized weights.
    by_name = transforms[name]
    pruned = np.zeros_like(source_rest)
    homogeneous = np.column_stack([source_rest, np.ones(len(source_rest))])
    for index, influences in enumerate(weights):
        for bone, weight in influences:
            pruned[index] += weight * (np.asarray(by_name[bone]) @ homogeneous[index])[:3]
    delta = np.linalg.norm(pruned - source_pose[name], axis=1) / height
    print(f'DEFORM_EVIDENCE {name} p95_height={np.quantile(delta, .95):.8f} max_height={delta.max():.8f}', flush=True)
    if name == 'rest' and delta.max() > 8e-6:
        raise RuntimeError('Authored rest and four-influence reconstruction disagree')
