"""Validate learned skin weights against the fitted authored skeleton."""
import math

from soma import MIXAMO, bone_key


def protected_weights(authored, learned, *, garment=False, regional=0.0):
    """Keep fine anatomy authored, with a smooth transition into learned weights."""
    protected = {'Head', 'Neck'}
    for side in ('Left', 'Right'):
        protected.update((side + 'Hand', side + 'Foot', side + 'ToeBase'))
        protected.update(f'{side}Hand{finger}{index}' for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky') for index in (1, 2, 3))
    mass = sum(weight for name, weight in authored if bone_key(name) in protected)
    t = 1.0 if garment else max(0.0, min(1.0, (mass - .1) / .4))
    t = max(t * t * (3.0 - 2.0 * t), regional)
    if t >= 1.0:
        return tuple(authored), 'authored', 0.0, 0.0
    def ranked(amount):
        values = {}
        for name, weight in learned:
            values[name] = values.get(name, 0.0) + weight * (1.0 - amount)
        for name, weight in authored:
            values[name] = values.get(name, 0.0) + weight * amount
        ordered = sorted(((name, weight) for name, weight in values.items() if weight > 1e-12), key=lambda item: (-item[1], item[0]))
        return ordered, sum(weight for _, weight in ordered[4:])

    ordered, discarded = ranked(t)
    constrained = discarded > .01
    adjustment = 0.0
    if constrained:
        # More authored influence converges to the already valid four-weight
        # template. Keep the discard bound rather than silently dropping mass.
        low, high = t, 1.0
        for _ in range(28):
            middle = (low + high) * .5
            if ranked(middle)[1] > .01:
                low = middle
            else:
                high = middle
        ordered, discarded = ranked(high)
        adjustment = high - t
        if discarded > .01:
            raise ValueError('Protected weight blend cannot meet the influence bound')
    retained = ordered[:4]
    total = sum(weight for _, weight in retained)
    if total <= 1e-12:
        raise ValueError('Protected weight blend has no influences')
    return tuple(sorted((name, weight / total) for name, weight in retained)), 'constrained' if constrained else 'transition' if t else 'learned', discarded, adjustment


def validate(arm, by_key, loaded, targets, position_tolerance):
    rigs = [obj for obj in loaded if obj.type == 'ARMATURE']
    if len(rigs) != 1 or len(rigs[0].data.bones) != len(MIXAMO):
        raise ValueError('Learned weights require one authored 52-joint skeleton')
    incoming = rigs[0]
    bones = {}
    for bone in incoming.data.bones:
        key = bone_key(bone.name)
        if key not in MIXAMO or key in bones:
            raise ValueError(f'Unexpected or duplicate learned-weight joint: {bone.name}')
        bones[key] = bone
    if set(bones) != set(MIXAMO):
        raise ValueError('Learned-weight skeleton does not contain the 52 authored joints')
    for key, bone in bones.items():
        authored = arm.data.bones[by_key[key]]
        if (bone_key(bone.parent.name) if bone.parent else None) != (bone_key(authored.parent.name) if authored.parent else None):
            raise ValueError(f'Learned-weight joint hierarchy changed at {key}')
        expected = arm.matrix_world @ authored.matrix_local
        actual = incoming.matrix_world @ bone.matrix_local
        for row in range(4):
            for column in range(4):
                tolerance = position_tolerance if column == 3 and row < 3 else 2e-5
                if not math.isfinite(expected[row][column]) or not math.isfinite(actual[row][column]) or abs(expected[row][column] - actual[row][column]) > tolerance:
                    raise ValueError(f'Learned-weight joint rest transform changed at {key}')
    count = 0
    for obj in targets:
        modifiers = [modifier for modifier in obj.modifiers if modifier.type == 'ARMATURE']
        if len(modifiers) != 1 or modifiers[0].object != incoming:
            raise ValueError(f'{obj.name} is not bound to the authored input skeleton')
        names = {group.index: bone_key(group.name) for group in obj.vertex_groups}
        for vertex in obj.data.vertices:
            if any(not math.isfinite(float(group.weight)) or group.weight < 0 for group in vertex.groups):
                raise ValueError(f'{obj.name} vertex {vertex.index} has invalid learned weights')
            weights = [(names.get(group.group), float(group.weight)) for group in vertex.groups if group.weight > 0]
            if not weights or len(weights) > 4 or any(name not in MIXAMO or not math.isfinite(weight) for name, weight in weights):
                raise ValueError(f'{obj.name} vertex {vertex.index} has invalid learned influences')
            if abs(sum(weight for _, weight in weights) - 1) > 1e-4:
                raise ValueError(f'{obj.name} vertex {vertex.index} has unnormalized learned influences')
            count += 1
    return incoming, count
