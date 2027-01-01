"""Add bounded forearm twist frames and authoring drivers to an MPFB rig."""
import bpy

from soma import FOREARM_TWIST_HELPERS, bone_key


def install_twist_drivers(rig):
    """Drive helper countertwist from the controls' local quaternion axes."""
    if not any(name in rig.pose.bones for name in FOREARM_TWIST_HELPERS):
        return
    if any(name not in rig.pose.bones for name in FOREARM_TWIST_HELPERS):
        raise ValueError('Incomplete forearm twist helper set')
    controls = {bone_key(bone.name): bone for bone in rig.pose.bones if bone.name not in FOREARM_TWIST_HELPERS}
    for side in ('Left', 'Right'):
        forearm = controls[side + 'ForeArm']
        hand = controls[side + 'Hand']
        forearm.rotation_mode = hand.rotation_mode = 'QUATERNION'
        for number in range(4):
            helper = rig.pose.bones[f'aistudio:{side}ForeArmTwist{number}']
            helper.rotation_mode = 'QUATERNION'
            helper.rotation_quaternion = (1, 0, 0, 0)
            for component, function in ((0, 'cos'), (2, 'sin')):
                driver = helper.driver_add('rotation_quaternion', component).driver
                driver.type = 'SCRIPTED'
                for variable_name, control, coordinate in (('fy', forearm, 2), ('fw', forearm, 0), ('hy', hand, 2), ('hw', hand, 0)):
                    variable = driver.variables.new()
                    variable.name = variable_name
                    variable.type = 'SINGLE_PROP'
                    variable.targets[0].id = rig
                    variable.targets[0].data_path = f'pose.bones["{control.name}"].rotation_quaternion[{coordinate}]'
                fore_angle = 'atan2(fy if fw >= 0 else -fy,abs(fw))'
                hand_angle = 'atan2(hy if hw >= 0 else -hy,abs(hw))'
                driver.expression = f'{function}(({number}/3)*({fore_angle}+{hand_angle})-{fore_angle})'


def add_twist_helpers(rig, meshes, by_key):
    """Distribute every original forearm influence between four axial frames."""
    if any(name in rig.data.bones for name in FOREARM_TWIST_HELPERS):
        raise ValueError('The rig already contains forearm twist helpers')
    deform = {bone.name for bone in rig.data.bones}
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for side in ('Left', 'Right'):
        source = rig.data.edit_bones[by_key[side + 'ForeArm']]
        for number in range(4):
            bone = rig.data.edit_bones.new(f'aistudio:{side}ForeArmTwist{number}')
            bone.head, bone.tail, bone.roll = source.head.copy(), source.tail.copy(), source.roll
            bone.parent = source
            bone.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    deform.update(FOREARM_TWIST_HELPERS)
    result = {'vertices': {}, 'maxDiscardedWeight': 0.0}
    for obj in meshes:
        changed = 0
        groups = {name: obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name) for name in FOREARM_TWIST_HELPERS}
        group_names = {group.index: group.name for group in obj.vertex_groups}
        for side in ('Left', 'Right'):
            source = by_key[side + 'ForeArm']
            bone = rig.data.bones[source]
            elbow, wrist = rig.matrix_world @ bone.head_local, rig.matrix_world @ bone.tail_local
            axis = wrist - elbow
            length = axis.length
            if length < 1e-10:
                raise ValueError(f'Cannot add {side} twist helpers to a zero-length forearm')
            axis.normalize()
            for vertex in obj.data.vertices:
                weights = {group_names[group.group]: float(group.weight) for group in vertex.groups
                           if group.group in group_names and group_names[group.group] in deform and group.weight > 0}
                amount = weights.pop(source, 0.)
                if amount <= 0:
                    continue
                position = obj.matrix_world @ vertex.co
                t = max(0., min(3., (position - elbow).dot(axis) / length * 3))
                low = min(int(t), 2)
                share = t - low
                weights[f'aistudio:{side}ForeArmTwist{low}'] = amount * (1 - share)
                weights[f'aistudio:{side}ForeArmTwist{low + 1}'] = amount * share
                ordered = sorted(((name, weight) for name, weight in weights.items() if weight > 1e-12), key=lambda item: -item[1])
                total = sum(weight for _, weight in ordered)
                discarded = sum(weight for _, weight in ordered[4:]) / max(total, 1e-12)
                result['maxDiscardedWeight'] = max(result['maxDiscardedWeight'], discarded)
                ordered = ordered[:4]
                total = sum(weight for _, weight in ordered)
                if total <= 1e-12 or discarded > .05:
                    raise ValueError(f'Cannot preserve four influences for {obj.name} vertex {vertex.index}')
                group_indices = [group.group for group in vertex.groups if group.group in group_names and group_names[group.group] in deform]
                for group_index in group_indices:
                    obj.vertex_groups[group_index].remove([vertex.index])
                for name, weight in ordered:
                    group = groups.get(name) or obj.vertex_groups[name]
                    group.add([vertex.index], weight / total, 'REPLACE')
                changed += 1
        result['vertices'][obj.name] = changed
    install_twist_drivers(rig)
    return result
