"""Pose the authored arm chains and bake the pose as the fitted neutral rest."""
import bpy
from mathutils import Matrix, Vector


def pose_arms_to_target(human, rig, directions, preserve_volume=True):
    """Bake upper-arm rotations driven by the rig; descendants inherit rigidly.

    directions maps Left/Right to desired world-space shoulder-to-elbow vectors.
    The modifier stack is evaluated without the body mask so the indexed mesh,
    vertex groups and UVs remain intact. The armature pose becomes its new rest.
    """
    if human.data.shape_keys:
        raise RuntimeError('Bake template shape keys before changing its rest pose')
    mods = [mod for mod in human.modifiers if mod.type == 'ARMATURE' and mod.object == rig]
    if len(mods) != 1:
        raise RuntimeError('Template must have exactly one modifier for its authored rig')
    if any(mod.type not in ('ARMATURE', 'MASK') and mod.show_viewport for mod in human.modifiers):
        raise RuntimeError('Cannot bake a rest pose with other active template modifiers')
    inverse = rig.matrix_world.to_3x3().inverted()
    for side in ('Left', 'Right'):
        bone = rig.pose.bones.get(f'mixamorig:{side}Arm')
        if bone is None:
            raise RuntimeError(f'Template has no {side}Arm bone')
        target = inverse @ Vector(directions[side])
        if target.length < 1e-10:
            raise RuntimeError(f'{side} arm target has no direction')
        target.normalize()
        current = bone.tail - bone.head
        if current.length < 1e-10:
            raise RuntimeError(f'{side} arm has zero length')
        rotation = current.normalized().rotation_difference(target).to_matrix().to_4x4()
        pivot = bone.head.copy()
        bone.matrix = Matrix.Translation(pivot) @ rotation @ Matrix.Translation(-pivot) @ bone.matrix
        bpy.context.view_layer.update()
        forearm = rig.pose.bones.get(f'mixamorig:{side}ForeArm')
        if forearm is None or (forearm.tail - forearm.head).length < 1e-10:
            raise RuntimeError(f'Template has no usable {side} forearm')
        direction = (forearm.tail - forearm.head).normalized()
        turn = direction.rotation_difference(target).to_matrix().to_4x4()
        pivot = forearm.head.copy()
        forearm.matrix = Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot) @ forearm.matrix
        bpy.context.view_layer.update()
        hand = rig.pose.bones.get(f'mixamorig:{side}Hand')
        finger_start = rig.pose.bones.get(f'mixamorig:{side}HandMiddle1')
        finger_end = rig.pose.bones.get(f'mixamorig:{side}HandMiddle3')
        if hand is None or finger_start is None or finger_end is None:
            raise RuntimeError(f'Template has no complete {side} hand chain')
        direction = finger_end.tail - finger_start.head
        if direction.length < 1e-10:
            raise RuntimeError(f'{side} middle finger has zero length')
        turn = direction.normalized().rotation_difference(target).to_matrix().to_4x4()
        pivot = hand.head.copy()
        hand.matrix = Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot) @ hand.matrix
        bpy.context.view_layer.update()
    mask_states = [(mod, mod.show_viewport) for mod in human.modifiers if mod.type == 'MASK']
    old_volume = mods[0].use_deform_preserve_volume
    mods[0].use_deform_preserve_volume = preserve_volume
    for mod, _ in mask_states:
        mod.show_viewport = False
    try:
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = human.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            if len(mesh.vertices) != len(human.data.vertices):
                raise RuntimeError('Rest-pose bake changed the template vertex count')
            coords = [vertex.co.copy() for vertex in mesh.vertices]
        finally:
            evaluated.to_mesh_clear()
    finally:
        for mod, state in mask_states:
            mod.show_viewport = state
        mods[0].use_deform_preserve_volume = old_volume
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    for vertex, point in zip(human.data.vertices, coords):
        vertex.co = point
    human.data.update()
    bpy.context.view_layer.update()
