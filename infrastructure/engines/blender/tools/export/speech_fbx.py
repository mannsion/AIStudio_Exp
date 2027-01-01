"""Drive FBX speech morphs from the same armature take as the body."""
import json

import bpy


def plain_shape(name):
    return ''.join(character for character in name.lower() if character in 'abcdefghijklmnopqrstuvwxyz0123456789')


def shape_names(blocks):
    found = {}
    for block in blocks:
        found.setdefault(plain_shape(block.name), block.name)
    return found


def bind_speech_takes(armature, meshes, clips, clip_slots, line_body_actions, line_curves):
    """Make per-line armature properties drive each matching facial mesh."""
    if not line_curves:
        return
    if armature is None:
        raise ValueError('FBX speech requires an armature for synchronized takes')
    normalized_names = {}
    for names, _, _ in line_curves.values():
        normalized = [plain_shape(name) for name in names]
        if len(normalized) != len(set(normalized)):
            raise ValueError('FBX speech has ambiguous normalized channel names')
        normalized_names.update({name: None for name in normalized})
    # A facial channel can already be driven by a clip-specific property.
    # Reuse that property for speech instead of adding a second `weight`
    # variable to the same driver and silently leaving the old target active.
    properties, bindings = {}, []
    for obj in meshes:
        keys = obj.data.shape_keys
        by_name = shape_names(keys.key_blocks)
        drivers = keys.animation_data.drivers if keys.animation_data else ()
        for normalized in normalized_names:
            actual = by_name.get(normalized)
            if actual is None:
                continue
            path = f'key_blocks[{json.dumps(actual)}].value'
            existing = next((curve for curve in drivers if curve.data_path == path), None)
            prop = f'aistudio_speech_{normalized}'
            if existing:
                driver = existing.driver
                variables = list(driver.variables)
                if (driver.expression != 'weight' or len(variables) != 1 or variables[0].name != 'weight'
                        or variables[0].type != 'SINGLE_PROP' or variables[0].targets[0].id != armature):
                    raise ValueError(f'FBX speech cannot safely reuse the existing driver for {actual}')
                target = variables[0].targets[0].data_path
                try:
                    prop = json.loads(target[1:-1]) if target.startswith('[') and target.endswith(']') else None
                except (TypeError, ValueError):
                    prop = None
                if not isinstance(prop, str) or not prop.startswith('aistudio_corrective_'):
                    raise ValueError(f'FBX speech has an unsupported existing driver for {actual}')
            if prop in properties and properties[prop] != normalized:
                raise ValueError('FBX speech property maps to multiple channels')
            properties[prop] = normalized
            bindings.append((keys.key_blocks[actual], prop, existing is not None))
    for prop in properties:
        armature[prop] = 0.
    armature.animation_data_create()
    actions = list(clips) + list(line_body_actions)
    action_lines = {action: action.name for action in line_body_actions}
    new_lines = []
    for name in line_curves:
        if not any(action.name == name for action in line_body_actions):
            action = bpy.data.actions.new(name)
            action.use_fake_user = True
            actions.append(action)
            action_lines[action] = name
            new_lines.append((name, action))
    for action in actions:
        line = line_curves.get(action_lines.get(action))
        start, end = map(float, action.frame_range)
        armature.animation_data.action = action
        if action in clip_slots and clip_slots[action] is not None:
            armature.animation_data.action_slot = clip_slots[action]
        for prop, normalized in properties.items():
            path = f'[{json.dumps(prop)}]'
            slot = armature.animation_data.action_slot
            existing = next((curve for layer in action.layers for strip in layer.strips for bag in strip.channelbags
                             if bag.slot == slot for curve in bag.fcurves if curve.data_path == path), None)
            if line is None and existing is not None:
                continue
            curve = existing or action.fcurve_ensure_for_datablock(armature, path)
            if existing is not None:
                curve.keyframe_points.clear()
            if line is None:
                points = [(start, 0.), (max(end, start + 1.), 0.)]
            else:
                names, frames, step = line
                indices = {plain_shape(name): index for index, name in enumerate(names)}
                if normalized in indices:
                    index = indices[normalized]
                    points = [(number * step, row[index]) for number, row in enumerate(frames)]
                else:
                    points = [(0., 0.), ((len(frames) - 1) * step, 0.)]
            curve.keyframe_points.add(len(points))
            curve.keyframe_points.foreach_set('co', [value for point in points for value in point])
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
            curve.update()
        armature.animation_data.action = None
    for name, action in new_lines:
        track = armature.animation_data.nla_tracks.new()
        track.name = name
        track.strips.new(name, 0, action).extrapolation = 'NOTHING'
    for block, prop, existing in bindings:
        if existing:
            continue
        driver = block.driver_add('value').driver
        driver.type = 'SCRIPTED'
        variable = driver.variables.new()
        variable.name = 'weight'
        variable.targets[0].id = armature
        variable.targets[0].data_path = f'[{json.dumps(prop)}]'
        driver.expression = 'weight'
