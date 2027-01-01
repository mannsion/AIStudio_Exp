"""Inside Blender: the last step. The dressed character with its armature, shape keys, materials, every clip and every spoken line goes out as FBX for Unreal and Unity, GLB for Godot and the web, USD and the .blend master,
at most 4 weights a vertex. The hair and the clothes (nodes `Hair`, `Outfit_<name>`) stay separate objects on the one armature. Every clip is an action under its own name; the secondary motion of the chest and of every spring chain
(hair, skirts: the chains of the springs file, simulated like the viewer's spring bones, against the body) is baked into it; every spoken line is a `Talk_<name>` action of face shapes. Bone names follow the asked target (Mixamo, UE5,
Unity, Godot, VRM). Nothing optional is required: what cannot be done is left out and named in `skipped`. Phases are timed in the log and in export.json. The picture of the finished character (turntable.py) is drawn from the master in a
process of its own while this one writes the other files, and the page's light copy is packed from the GLB the same way."""
import bmesh
import bpy
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/engine')
from secondary import PARAMS as BREAST_PARAMS
from export.glb_anim import animation_only
from export.secondary_motion import Skeleton, bake_chains, bake_chest, build_chains, fcurves_of, fit_colliders, read_springs
from export.correctives import PREFIX as CORRECTIVE_PREFIX, add_fbx_drivers, copy_action as copy_corrective_action, map_surface, transfer as transfer_correctives
from export.usd_takes import export_usd_takes
from export.fbx_materials import direct_fbx_channels
from export.speech_fbx import bind_speech_takes, plain_shape, shape_names
from anatomy.twist_rig import install_twist_drivers
from soma import FOREARM_TWIST_HELPERS
from gltf_import import import_connected
import wearing
from shoulder_recipe import NEUTRAL_TRACK, install_live as install_shoulder_live, remove_live as remove_shoulder_live

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
STARTED = time.time()
PHASES = {}
SKIPPED = []
_LAST = [STARTED]


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def lap(name):
    """Closes a phase: its seconds go to the log and to the metrics."""
    now = time.time()
    PHASES[name] = round(PHASES.get(name, 0.) + now - _LAST[0], 2)
    print(f'[phase] {name}: {now - _LAST[0]:.1f}s (at {now - STARTED:.1f}s)', flush=True)
    _LAST[0] = now


def skip(what):
    """Something optional that could not be done: named in the metrics, never fatal."""
    SKIPPED.append(what)
    print(f'[skipped] {what}', flush=True)


UE5 = {
    'Hips': 'pelvis', 'Spine': 'spine_01', 'Spine1': 'spine_02', 'Spine2': 'spine_03', 'Neck': 'neck_01', 'Head': 'head',
    'LeftShoulder': 'clavicle_l', 'LeftArm': 'upperarm_l', 'LeftForeArm': 'lowerarm_l', 'LeftHand': 'hand_l',
    'RightShoulder': 'clavicle_r', 'RightArm': 'upperarm_r', 'RightForeArm': 'lowerarm_r', 'RightHand': 'hand_r',
    'LeftUpLeg': 'thigh_l', 'LeftLeg': 'calf_l', 'LeftFoot': 'foot_l', 'LeftToeBase': 'ball_l',
    'RightUpLeg': 'thigh_r', 'RightLeg': 'calf_r', 'RightFoot': 'foot_r', 'RightToeBase': 'ball_r',
}
for side, letter in (('Left', 'l'), ('Right', 'r')):
    for finger, name in (('Thumb', 'thumb'), ('Index', 'index'), ('Middle', 'middle'), ('Ring', 'ring'), ('Pinky', 'pinky')):
        for number in (1, 2, 3):
            UE5[f'{side}Hand{finger}{number}'] = f'{name}_{number:02d}_{letter}'
UNITY = {key: key for key in ()}
GODOT = {
    'Hips': 'Hips', 'Spine': 'Spine', 'Spine1': 'Chest', 'Spine2': 'UpperChest', 'Neck': 'Neck', 'Head': 'Head',
    'LeftShoulder': 'LeftShoulder', 'LeftArm': 'LeftUpperArm', 'LeftForeArm': 'LeftLowerArm', 'LeftHand': 'LeftHand',
    'RightShoulder': 'RightShoulder', 'RightArm': 'RightUpperArm', 'RightForeArm': 'RightLowerArm', 'RightHand': 'RightHand',
    'LeftUpLeg': 'LeftUpperLeg', 'LeftLeg': 'LeftLowerLeg', 'LeftFoot': 'LeftFoot', 'LeftToeBase': 'LeftToes',
    'RightUpLeg': 'RightUpperLeg', 'RightLeg': 'RightLowerLeg', 'RightFoot': 'RightFoot', 'RightToeBase': 'RightToes',
}
VRM = {key: value[0].lower() + value[1:] for key, value in GODOT.items()}
TARGETS = {'mixamo': None, 'ue5': UE5, 'unity': None, 'godot': GODOT, 'vrm': VRM}
del UNITY

bpy.ops.wm.read_factory_settings(use_empty=True)
# Speech curves run at 60 Hz. Set the scene rate before importing clips so
# glTF times and speech keys share that rate, and export samples every key.
bpy.context.scene.render.fps = 60
say('Assembling: loading the person', 0, 1)
# merged, or the mesh stays cut open along every UV seam
connected_import = import_connected(args['mesh'])
armature = next((o for o in bpy.context.scene.objects if o.type == 'ARMATURE'), None)
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
authored_shape_defaults = {obj: {block.name: float(block.value) for block in obj.data.shape_keys.key_blocks}
                           for obj in meshes if obj.data.shape_keys}
clips = []
clip_slots = {}
clip_loops = {}
corrective_actions = []
# the hair and the clothes arrive as nodes of their own on the one armature; they stay separate objects, so a game can show and hide them
piece_names = [o.name for o in meshes if o.name == 'Hair' or o.name.startswith('Outfit_')]
line_wav = {line['name']: bool(line.get('wav')) for line in args.get('lines', [])}
lap('Loading the person')


def animation_binding(data):
    if not data:
        return None, None
    if data.action:
        return data.action, data.action_slot
    strips = [strip for track in data.nla_tracks for strip in track.strips if strip.action]
    return (strips[0].action, strips[0].action_slot) if strips else (None, None)


def load_whole_clip(clip):
    """A clip with morph targets (correctives, facial cues): the whole file is imported, because its shape-key curves live on its own mesh."""
    before = set(bpy.data.actions)
    known = set(bpy.context.scene.objects)
    # Clip geometry is only used for correspondence and animation transfer;
    # retain its original seam grouping for exact corrective matching.
    bpy.ops.import_scene.gltf(filepath=clip['file'], disable_bone_shape=True)
    fresh = [o for o in bpy.context.scene.objects if o not in known]
    imported_armatures = [obj for obj in fresh if obj.type == 'ARMATURE']
    action, action_slot = animation_binding(imported_armatures[0].animation_data) if len(imported_armatures) == 1 else (None, None)
    if action is None:
        created = list(set(bpy.data.actions) - before)
        action = created[0] if len(created) == 1 else None
    corrective_meshes = [obj for obj in fresh if obj.type == 'MESH' and obj.data.shape_keys and
                         any(key.name.startswith(CORRECTIVE_PREFIX) for key in obj.data.shape_keys.key_blocks)]
    processed = set()
    for source in corrective_meshes:
        if action is None:
            raise RuntimeError(f"Clip {clip['name']} has corrective morphs but no body action")
        shape_action, shape_slot = animation_binding(source.data.shape_keys.animation_data)
        if shape_action is None or shape_slot is None:
            raise RuntimeError(f"Clip {clip['name']} has no corrective weight animation")
        target, names = transfer_correctives(source, meshes)
        names += [name for name in clip.get('faceChannels', []) if name in source.data.shape_keys.key_blocks and name in target.data.shape_keys.key_blocks]
        copied = copy_corrective_action(source.data.shape_keys, target.data.shape_keys, shape_action, shape_slot, names, clip['name'])
        corrective_actions.append({'mesh': target, 'name': clip['name'], 'action': copied, 'keys': names})
        processed.add(source)
    face_found = set()
    for source in [obj for obj in fresh if obj.type == 'MESH' and obj.data.shape_keys]:
        names = [name for name in clip.get('faceChannels', []) if name in source.data.shape_keys.key_blocks]
        if not names:
            continue
        face_found.update(names)
        if source in processed:
            continue
        shape_action, shape_slot = animation_binding(source.data.shape_keys.animation_data)
        if shape_action is None or shape_slot is None:
            raise RuntimeError(f"Clip {clip['name']} has no facial weight animation")
        matches = []
        for target in meshes:
            if not target.data.shape_keys or any(name not in target.data.shape_keys.key_blocks for name in names):
                continue
            try:
                map_surface(source, target)
                matches.append(target)
            except ValueError:
                pass
        if len(matches) != 1:
            raise RuntimeError(f"Clip {clip['name']} facial surface matches {len(matches)} target meshes")
        target = matches[0]
        copied = copy_corrective_action(source.data.shape_keys, target.data.shape_keys, shape_action, shape_slot, names, clip['name'])
        corrective_actions.append({'mesh': target, 'name': clip['name'], 'action': copied, 'keys': names})
    if set(clip.get('faceChannels', [])) != face_found:
        raise RuntimeError(f"Clip {clip['name']} is missing one or more facial targets")
    for obj in fresh:
        bpy.data.objects.remove(obj, do_unlink=True)
    return action, action_slot


def load_clip(clip):
    """A clip's action. The file carries the whole character beside the motion (130 MB), so a copy with only the skeleton and the animation is imported instead."""
    if not clip.get('faceChannels'):
        slim = os.path.join(SCRATCH, f"{clip['name']}.glb")
        why = animation_only(clip['file'], slim)
        if why is None:
            known = set(bpy.context.scene.objects)
            bpy.ops.import_scene.gltf(filepath=slim, disable_bone_shape=True)
            fresh = [o for o in bpy.context.scene.objects if o not in known]
            imported = [obj for obj in fresh if obj.type == 'ARMATURE']
            action, slot = animation_binding(imported[0].animation_data) if len(imported) == 1 else (None, None)
            for obj in fresh:
                bpy.data.objects.remove(obj, do_unlink=True)
            os.remove(slim)
            return action, slot
        print(f"Clip {clip['name']}: {why}, importing the whole file", flush=True)
    return load_whole_clip(clip)


SCRATCH = tempfile.mkdtemp(prefix='aistudio-export-')
for index, clip in enumerate(args.get('clips', [])):
    say('Assembling: loading the clips', index, max(len(args['clips']), 1))
    try:
        action, action_slot = load_clip(clip)
    except Exception as error:
        skip(f"clip {clip['name']}: {error}")
        continue
    if action is None:
        skip(f"clip {clip['name']}: no animation in it")
        continue
    action.name = clip['name']
    action.use_fake_user = True
    clips.append(action)
    clip_slots[action] = action_slot
    clip_loops[action] = bool(clip.get('loop'))
    # a game reads this from the glTF animation's extras
    action['loop'] = bool(clip.get('loop'))
    try:
        action.use_cyclic = bool(clip.get('loop'))
    except AttributeError:
        pass

# all clips go on the armature as tracks after the lines and the secondary motion are keyed (see below)


def attach_hair(path):
    """HairDeck's cards on this person: its canonical head fitted to this head (their width and crown), the cards skinned to chains of new bones under the head bone, as its own export does on a VRM body."""
    import numpy as np
    data = dict(np.load(path))
    head_bone = next(bone for bone in armature.data.bones if bone.name.split(':')[-1].replace('mixamorig', '') == 'Head')
    world = armature.matrix_world
    head_at = world @ head_bone.head_local
    points = np.array([list(o.matrix_world @ v.co) for o in meshes for v in o.data.vertices])
    head_points = points[(points[:, 2] > head_at.z) & (np.abs(points[:, 0] - head_at.x) < (points[:, 2].max() - head_at.z) * 1.5)]
    width = float(np.ptp(head_points[:, 0]))
    anchor = np.array([(head_points[:, 0].min() + head_points[:, 0].max()) / 2, (head_points[:, 1].min() + head_points[:, 1].max()) / 2, float(head_points[:, 2].max())])
    scale = width / float(data['canon_width'])
    place = lambda p: (np.asarray(p) - data['canon_anchor']) * scale + anchor
    mesh = bpy.data.meshes.new('hair')
    mesh.from_pydata(place(data['V']).tolist(), [], data['F'].tolist())
    mesh.update()
    if 'UV' in data:
        layer = mesh.uv_layers.new(name='UVMap')
        index = np.empty(len(mesh.loops), np.int64)
        mesh.loops.foreach_get('vertex_index', index)
        layer.data.foreach_set('uv', np.asarray(data['UV'], np.float32)[index].reshape(-1))
    mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
    hair = bpy.data.objects.new('hair', mesh)
    bpy.context.scene.collection.objects.link(hair)
    material = bpy.data.materials.new('hair')
    material.use_nodes = True
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value = 0.55
    if 'atlas' in data:
        atlas = np.asarray(data['atlas'], np.float32) / 255
        image = bpy.data.images.new('hair_colors', atlas.shape[1], atlas.shape[0], alpha=False)
        image.pixels.foreach_set(np.concatenate([atlas[::-1], np.ones(atlas.shape[:2] + (1,), np.float32)], -1).reshape(-1))
        image.file_format = 'PNG'
        image.pack()
        texture = material.node_tree.nodes.new('ShaderNodeTexImage')
        texture.image = image
        material.node_tree.links.new(texture.outputs['Color'], shader.inputs['Base Color'])
    mesh.materials.append(material)
    # the chains: one bone per segment, the first under the head
    chains = []
    if 'chain_ptr' in data and len(data['chain_ptr']) > 1:
        bpy.context.view_layer.objects.active = armature
        armature.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        inverse = world.inverted()
        bones = armature.data.edit_bones
        pointer = data['chain_ptr']
        for c in range(len(pointer) - 1):
            joints = place(data['chain_J'][pointer[c]:pointer[c + 1]])
            names, parent = [], bones[head_bone.name]
            for k in range(len(joints) - 1):
                bone = bones.new(f'hair_{c:03d}_{k:02d}')
                bone.head = inverse @ Vector(joints[k])
                bone.tail = inverse @ Vector(joints[k + 1])
                bone.parent = parent
                bone.use_connect = False
                parent = bone
                names.append(bone.name)
            chains.append({'bones': names, 'stiffness': float(data['stiffness'][c])})
        bpy.ops.object.mode_set(mode='OBJECT')
        armature.select_set(False)
    hair.parent = armature
    hair.modifiers.new('Armature', 'ARMATURE').object = armature
    head_group = hair.vertex_groups.new(name=head_bone.name)
    groups = {}
    chain_of, segment, weight = data.get('vchain'), data.get('vseg'), data.get('vw')
    second, blend = data.get('vseg2', segment), data.get('valpha')
    for i in range(len(mesh.vertices)):
        if chain_of is None or chain_of[i] < 0 or weight[i] <= 0 or chain_of[i] >= len(chains):
            head_group.add([i], 1.0, 'REPLACE')
            continue
        names = chains[chain_of[i]]['bones']
        two = blend is not None and second[i] != segment[i] and blend[i] < 1
        def put(k, value):
            name = names[min(int(k), len(names) - 1)]
            if name not in groups:
                groups[name] = hair.vertex_groups.new(name=name)
            groups[name].add([i], float(value), 'ADD')
        put(segment[i], weight[i] * (blend[i] if two else 1.0))
        if two:
            put(second[i], weight[i] * (1 - blend[i]))
        if weight[i] < 1:
            head_group.add([i], float(1 - weight[i]), 'REPLACE')
    meshes.append(hair)
    print(f'Hair: {len(mesh.polygons)} faces, {len(chains)} chains, scale {scale:.3f}', flush=True)
    return {'chains': chains, 'scale': scale}


hair_info = None
if args.get('hair') and armature:
    say('Assembling: putting the hair on', 0, 1)
    hair_info = attach_hair(args['hair'])
    json.dump(hair_info['chains'], open(f'{OUT}/hair_springs.json', 'w'))


# ---- worn items: each item's meshes join the one armature as objects of their own (`Hair`, `Outfit_<piece>`), its Spring_* joints go under the body joint they hang from, and the springs its extras list are baked with the others
item_springs = []
item_hides = []
item_rows = []
if armature:
    for item in args.get('items') or []:
        path = os.path.join(os.path.dirname(args['mesh']), item['file']) if not os.path.isabs(item['file']) else item['file']
        try:
            before = len(meshes)
            made = wearing.bind_item(path, armature)
            for o in made:
                o['item'] = item.get('name') or os.path.basename(path)
            meshes.extend(made)
            piece_names.extend(o.name for o in made)
            item_springs.extend(wearing.spring_rows(wearing.extras_of(path)))
            if item.get('hide'):
                hide_path = os.path.join(os.path.dirname(args['mesh']), item['hide']) if not os.path.isabs(item['hide']) else item['hide']
                if os.path.exists(hide_path):
                    item_hides.append(wearing.mask_from_png(hide_path))
            item_rows.append({'name': item.get('name'), 'kind': item.get('kind'), 'meshes': [o.name for o in made], 'triangles': sum(len(o.data.polygons) for o in made)})
        except Exception as error:
            import traceback
            traceback.print_exc()
            skip(f"item {item.get('name') or item.get('file')}: {error}")
lap('Joining the worn items')


# the breast bones' secondary motion is baked into every clip; the sidecar names the bones and the spring that made it
breast_bones = [bone.name for bone in armature.data.bones if bone.name.startswith('aistudio:') and bone.name.split(':')[-1] in ('LeftBreast', 'RightBreast', 'LeftBreastTip', 'RightBreastTip')] if armature else []
if breast_bones:
    json.dump({'bones': breast_bones, 'params': BREAST_PARAMS}, open(f'{OUT}/breasts.json', 'w'))

GAZE_DEGREES = 25.
# the eyes' resting angles in the Claire identity every line is solved for (pitch, yaw), as the page's speech-gaze.ts has them
GAZE_NEUTRAL = {'Right': (-2.4811804294586182, -7.1791958808898926), 'Left': (-1.6302977800369263, .64317166805267334)}


def extended_curves(curves, available):
    """A line's names and frames with what the rig can also show: the tongue poses by their names, and the eyes' rotation as eyeLook weights."""
    names = list(curves.get('names', []))
    frames = np.array(curves.get('frames', []), float).reshape(len(curves.get('frames', [])), -1)
    used = {'tongue': 0, 'eyes': 0}
    tongue = curves.get('tongue') or {}
    if tongue.get('names') and len(tongue.get('frames') or []) == len(frames) and any(plain_shape(n) in available for n in tongue['names']):
        names += list(tongue['names'])
        frames = np.hstack([frames, np.array(tongue['frames'], float).reshape(len(frames), -1)])
        used['tongue'] = len(tongue['names'])
    eyes = curves.get('eyes') or {}
    looks = [(f'eyeLook{direction}{side}', side, direction) for side in ('Right', 'Left') for direction in ('In', 'Out', 'Up', 'Down')]
    if (eyes.get('size') == 6 and len(eyes.get('frames') or []) == len(frames) and str(curves.get('identity', '')).lower() == 'claire' and any(plain_shape(n) in available for n, _, _ in looks)
            and not any(plain_shape(n).startswith('eyelook') for n in names)):
        rotation = np.array(eyes['frames'], float).reshape(len(frames), 6)
        columns = []
        for name, side, direction in looks:
            offset = 0 if side == 'Right' else 3
            pitch = rotation[:, offset] - GAZE_NEUTRAL[side][0]
            yaw = rotation[:, offset + 1] - GAZE_NEUTRAL[side][1]
            outward = yaw if side == 'Left' else -yaw
            value = {'Up': -pitch, 'Down': pitch, 'Out': outward, 'In': -outward}[direction]
            columns.append(np.clip(value / GAZE_DEGREES, 0, 1))
        names += [name for name, _, _ in looks]
        frames = np.hstack([frames, np.stack(columns, 1)])
        used['eyes'] = len(looks)
    return names, frames.tolist(), used


# ---- the spoken lines: Audio2Face's 60 fps weights as a shape-key action on every mesh that has that shape, the sound beside the files
lines = []
line_curves = {}
line_coverage = {}
line_body_actions = []
line_body_slots = {}
line_corrective_actions = []
keyed = [o for o in meshes if o.data.shape_keys]
line_extras = {}


def make_line(line):
    curves = json.load(open(line['curves']))
    if not keyed:
        raise RuntimeError('the face has no shape targets')
    available = {key for obj in keyed for key in shape_names(obj.data.shape_keys.key_blocks)}
    names_of_line, frames, extras = extended_curves(curves, available)
    if not frames or not names_of_line:
        raise RuntimeError('no face curves')
    # a line that comes with a body clip keeps its own name; the others are the character's Talk_<name> takes
    line = {**line, 'name': line['name'] if 'body' in line or line['name'].startswith('Talk_') else f"Talk_{line['name']}"}
    fps = float(curves.get('fps', 60))
    scene = bpy.context.scene
    step = scene.render.fps / fps
    if 'body' in line:
        if armature is None:
            raise RuntimeError(f"Speech line {line['name']} has a body clip but no armature")
        source_action = next((action for action in clips if action.name == line['body']), None)
        if source_action is None:
            raise RuntimeError(f"Speech line {line['name']} references a missing body clip: {line['body']}")
        start, end = source_action.frame_range
        span = float(end - start)
        if span <= 0:
            raise RuntimeError(f"Speech body clip {line['body']} has no duration")
        action = bpy.data.actions.new(line['name'])
        action.use_fake_user = True
        armature.animation_data_create()
        armature.animation_data.action = action
        length = max(1, int(math.ceil((len(frames) - 1) * step)) + 1)
        for source_curve in fcurves_of(source_action, clip_slots.get(source_action)):
            curve = action.fcurve_ensure_for_datablock(armature, source_curve.data_path, index=source_curve.array_index)
            curve.keyframe_points.add(length)
            values = []
            for number in range(length):
                at = min(float(number), (len(frames) - 1) * step)
                values.extend((number, source_curve.evaluate(start + at % span)))
            curve.keyframe_points.foreach_set('co', values)
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
            curve.update()
        line_body_slots[action] = armature.animation_data.action_slot
        armature.animation_data.action = None
        track = armature.animation_data.nla_tracks.new()
        track.name = line['name']
        track.strips.new(line['name'], 0, action).extrapolation = 'NOTHING'
        line_body_actions.append(action)
    available = {key for obj in keyed for key in shape_names(obj.data.shape_keys.key_blocks)}
    matched = [name for name in names_of_line if plain_shape(name) in available]
    missing = [name for name in names_of_line if plain_shape(name) not in available]
    line_coverage[line['name']] = {'matched': len(matched), 'total': len(names_of_line), 'missing': missing}
    if not matched:
        raise RuntimeError(f"Speech line {line['name']} has no matching face shapes")
    if any(plain_shape(name) == 'jawopen' for name in missing):
        raise RuntimeError(f"Speech line {line['name']} requires the jawOpen face shape")
    for obj in keyed:
        blocks = obj.data.shape_keys.key_blocks
        by_name = shape_names(blocks)
        body_correctives = [entry for entry in corrective_actions if entry['mesh'] == obj and entry['name'] == line.get('body')]
        body_keys = [key for entry in body_correctives for key in entry['keys'] if key.startswith(CORRECTIVE_PREFIX)]
        if not body_keys and not any(plain_shape(name) in by_name for name in names_of_line):
            continue
        action = bpy.data.actions.new(line['name'])
        action.use_fake_user = True
        shapes = obj.data.shape_keys
        shapes.animation_data_create()
        # an action takes curves for a datablock only while it is assigned to it; the strip below plays it from then on
        shapes.animation_data.action = action
        for index, name in enumerate(names_of_line):
            actual = by_name.get(plain_shape(name))
            if actual is None:
                continue
            curve = action.fcurve_ensure_for_datablock(shapes, f'key_blocks[{json.dumps(actual)}].value')
            curve.keyframe_points.add(len(frames))
            flat = [value for number, row in enumerate(frames) for value in (number * step, row[index])]
            curve.keyframe_points.foreach_set('co', flat)
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
            curve.update()
        for entry in body_correctives:
            source_curves = {curve.data_path: curve for curve in fcurves_of(entry['action'])}
            for name in entry['keys']:
                if not name.startswith(CORRECTIVE_PREFIX):
                    continue
                path = f'key_blocks[{json.dumps(name)}].value'
                if path not in source_curves:
                    raise RuntimeError(f"Speech body corrective {name} has no source curve")
                source_curve = source_curves[path]
                curve = action.fcurve_ensure_for_datablock(shapes, path)
                curve.keyframe_points.add(len(frames))
                curve.keyframe_points.foreach_set('co', [value for number in range(len(frames))
                    for value in (number * step, source_curve.evaluate(start + (number * step) % span))])
                for point in curve.keyframe_points:
                    point.interpolation = 'LINEAR'
                curve.update()
        shapes.animation_data.action = None
        track = shapes.animation_data.nla_tracks.new()
        track.name = line['name']
        track.strips.new(line['name'], 0, action).extrapolation = 'NOTHING'
        if body_keys:
            line_corrective_actions.append({'mesh': obj, 'name': line['name'], 'action': action, 'keys': body_keys})
    lines.append(line['name'])
    line_curves[line['name']] = (names_of_line, frames, step)
    line_extras[line['name']] = {'source': line.get('source', line['name']), 'seconds': round((len(frames) - 1) / fps, 3), 'channels': len(matched), 'tongue': extras['tongue'], 'eyes': extras['eyes']}


for number, line in enumerate(args.get('lines', [])):
    say('Lines: the spoken lines as face animation', number, max(len(args.get('lines', [])), 1))
    try:
        make_line({**line, 'source': line['name']})
    except Exception as error:
        skip(f"line {line['name']}: {error}")
lap('Spoken lines')

# ---- real size: one unit is a metre. The rest pose, the meshes and every clip's travel scale together
points = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices] if meshes else []
now = (max(p.z for p in points) - min(p.z for p in points)) if points else 0
wanted = float(args.get('height', 1.72))
if armature and now > 1e-6 and abs(wanted / now - 1) > 1e-4:
    say('Assembling: real size', 0, 1)
    factor = wanted / now
    for action in clips + line_body_actions:
        for curve in fcurves_of(action):
            if curve.data_path.endswith('location'):
                for field in ('co', 'handle_left', 'handle_right'):
                    values = np.empty(len(curve.keyframe_points) * 2)
                    curve.keyframe_points.foreach_get(field, values)
                    values[1::2] *= factor
                    curve.keyframe_points.foreach_set(field, values)
                curve.update()
    bpy.ops.object.select_all(action='DESELECT')
    for obj in [armature] + meshes:
        obj.scale = [value * factor for value in obj.scale] if obj.parent is None else obj.scale
        obj.select_set(True)
    bpy.context.view_layer.objects.active = armature
    # meshes with shape keys take the scale too: apply goes through every key
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.object.select_all(action='DESELECT')
lap('Real size')

# ---- secondary motion: the chest bones and every spring chain (hair, skirts) are simulated over each clip and keyed into it, for the engines that have no spring bones
secondary_info = {'chest': {}, 'chains': {}}
spring_chains = []
BODY_PARTS = lambda o: o.name != 'Hair' and not o.name.startswith(('Outfit_', 'Hair.', 'hair'))
if armature and clips:
    say('Baking secondary motion: simulating hair and skirts', 0, max(len(clips), 1))
    skeleton = Skeleton(armature)
    to_armature = np.array(armature.matrix_world.inverted())[:3, :3]
    up = to_armature @ np.array([0., 0., 1.])
    up /= np.linalg.norm(up)
    chest = args.get('chest') or {}
    chest_params = {**BREAST_PARAMS, **{key: float(value) for key, value in (chest.get('params') or {}).items() if key in BREAST_PARAMS and isinstance(value, (int, float)) and not isinstance(value, bool)}}
    do_chest = chest.get('enabled', True) is not False
    springs = read_springs(args.get('springs')) + item_springs
    if not springs and hair_info:
        springs = hair_info['chains']
    chains, chain_skips = build_chains(skeleton, springs) if (springs and args.get('bakeSprings', True)) else ([], [])
    for note in chain_skips:
        skip(f'spring chain {note}')
    spring_chains = chains
    colliders = fit_colliders(skeleton, armature, [o for o in meshes if BODY_PARTS(o)]) if chains else []
    fps = float(bpy.context.scene.render.fps) / float(bpy.context.scene.render.fps_base)
    for index, action in enumerate(clips):
        say('Baking secondary motion: simulating hair and skirts', index, len(clips))
        slot = clip_slots.get(action)
        try:
            if do_chest:
                found = bake_chest(skeleton, action, slot, fps, chest_params, tuple(up))
                if found:
                    secondary_info['chest'][action.name] = found
            if chains:
                found = bake_chains(skeleton, chains, colliders, action, slot, fps, clip_loops.get(action, False), tuple(up))
                if found:
                    secondary_info['chains'][action.name] = found
        except Exception as error:
            import traceback
            traceback.print_exc()
            skip(f'secondary motion on {action.name}: {error}')
    secondary_info['colliders'] = len(colliders) if chains else 0
lap('Secondary motion')

# ---- every clip is one track on the armature, named for the clip
if armature and clips:
    armature.animation_data_create()
    for action in clips:
        track = armature.animation_data.nla_tracks.new()
        track.name = action.name
        start, end = action.frame_range
        strip = track.strips.new(action.name, int(start), action)
        strip.extrapolation = 'NOTHING'
        if clip_slots[action] is not None:
            strip.action_slot = clip_slots[action]
            strip.action_frame_start, strip.action_frame_end = start, end
            strip.frame_end = strip.frame_start + max(end - start, 1.)

# which clips loop, for an engine that reads it from the file (the animations carry no flag of their own)
clip_rows = []
for action in clips:
    start, end = action.frame_range
    clip_rows.append({'name': action.name, 'loop': clip_loops.get(action, False), 'seconds': round(float(end - start) / bpy.context.scene.render.fps, 3), 'frames': int(round(end - start)) + 1})
if armature and clip_rows:
    armature['aistudio_clips'] = json.dumps(clip_rows)

# the weights: at most 4, summing to 1
say('Assembling: cleaning the weights', 0, 1)
for obj in meshes:
    if not obj.vertex_groups:
        continue
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
    bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL', limit=4)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.select_set(False)


# the skin under a worn item is not drawn: its triangles go from the exported body (the hide mask, read at each triangle's UV centroid)
hidden_total = 0
if item_hides:
    mask = np.maximum.reduce(item_hides) if len(item_hides) > 1 and len({m.shape for m in item_hides}) == 1 else item_hides[0]
    for obj in [o for o in meshes if o.name not in piece_names and o.data.uv_layers]:
        gone = wearing.hidden_polygons(obj.data, mask)
        if gone.any() and not gone.all():
            wearing.delete_polygons(obj, gone)
            hidden_total += int(gone.sum())
    print(f'Hidden body triangles removed: {hidden_total}', flush=True)


def normals_of(obj):
    """Each vertex's own normal as the file gave it, or None when the mesh has none of its own. A GLB's vertex has one normal; joining triangles and cutting quads renumbers the corners that
    Blender keeps them on, and a normal that is not the surface's own (a flattened eye lit as a ball, a face sewn in) comes back on the wrong corner: a smooth skin turns to gravel."""
    mesh = obj.data
    if not mesh.has_custom_normals:
        return None
    kept = [None] * len(mesh.vertices)
    for loop in mesh.loops:
        if kept[loop.vertex_index] is None:
            kept[loop.vertex_index] = tuple(mesh.corner_normals[loop.index].vector)
    return [normal or tuple(mesh.vertices[index].normal) for index, normal in enumerate(kept)]


def give_normals(obj, normals):
    """Puts each vertex's own normal back after its faces were rebuilt (the vertices themselves stay as they were)."""
    if normals is not None and len(normals) == len(obj.data.vertices):
        obj.data.normals_split_custom_set_from_vertices(normals)
        obj.data.update()


def restore_quads(obj):
    """Retopo's quads come here cut in two, because a GLB only holds triangles; the master gets them back. A quad's cut is the longest edge of both its triangles, so those edges go first, then what is left pairs up by how square the result is. No vertex moves, so weights and shape keys stay as they are, and an edge across a UV seam stays."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.active

    def seamless(edge):
        if not uv:
            return True
        first, second = edge.link_loops
        same = lambda a, b: (a[uv].uv - b[uv].uv).length < 1e-5
        return same(first, second.link_loop_next) and same(first.link_loop_next, second)

    def off_square(edge):
        one, two = edge.link_faces
        a, b = edge.verts
        c = next(v for v in one.verts if v not in edge.verts)
        d = next(v for v in two.verts if v not in edge.verts)
        worst = 0
        for p, q, r in ((c, a, d), (a, d, b), (d, b, c), (b, c, a)):
            u, w = p.co - q.co, r.co - q.co
            if u.length < 1e-9 or w.length < 1e-9:
                return 180
            worst = max(worst, abs(math.degrees(u.angle(w)) - 90))
        return worst

    inner = [e for e in bm.edges if len(e.link_faces) == 2 and all(len(f.verts) == 3 for f in e.link_faces) and e.link_faces[0].material_index == e.link_faces[1].material_index and seamless(e)]
    longest = {face: max(face.edges, key=lambda e: e.calc_length()) for face in bm.faces if len(face.verts) == 3}
    used, cuts = set(), []
    for edge in inner:
        one, two = edge.link_faces
        if longest[one] is edge and longest[two] is edge:
            cuts.append(edge)
            used.update((one, two))
    rest = sorted(((off_square(e), i, e) for i, e in enumerate(inner) if not used.intersection(e.link_faces)), key=lambda item: item[:2])
    for score, _, edge in rest:
        if score <= 50 and not used.intersection(edge.link_faces):
            cuts.append(edge)
            used.update(edge.link_faces)
    bmesh.ops.dissolve_edges(bm, edges=cuts, use_verts=False, use_face_split=False)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


say('Assembling: getting the quads back', 0, 1)
for obj in meshes:
    own_normals = normals_of(obj)
    restore_quads(obj)
    give_normals(obj, own_normals)
master_quads = sum(1 for o in meshes for p in o.data.polygons if len(p.vertices) == 4)
master_faces = sum(len(o.data.polygons) for o in meshes)
print(f'Master: {master_quads} quads of {master_faces} faces', flush=True)
# Do not bake the first corrective into glTF's default morph weights. Keep
# the scene outside all clip strips while saving/exporting the neutral asset.
if corrective_actions or lines:
    strips = [strip for obj in keyed if obj.data.shape_keys.animation_data
              for track in obj.data.shape_keys.animation_data.nla_tracks for strip in track.strips]
    if armature and armature.animation_data:
        strips.extend(strip for track in armature.animation_data.nla_tracks for strip in track.strips)
    for strip in strips:
        if strip.name != NEUTRAL_TRACK:
            strip.extrapolation = 'NOTHING'
    bpy.context.scene.frame_set(math.floor(min((strip.frame_start for strip in strips), default=1)) - 1)
    for obj in keyed:
        defaults = authored_shape_defaults.get(obj, {})
        for block in obj.data.shape_keys.key_blocks:
            if block.name != 'Basis':
                block.value = defaults.get(block.name, 0.0)
    bpy.context.view_layer.update()
if armature:
    install_twist_drivers(armature)
    install_shoulder_live(armature, meshes)
lap('Weights and quads')
say('Writing: the .blend', 0, 1)
bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/master.blend', compress=True)
lap('Saving the .blend')
# the picture of the finished character is taken from the master in a process of its own, on the card, while this one writes the other files
turntable = None
if args.get('render') and meshes:
    try:
        turntable = subprocess.Popen(['blender', '-b', '--factory-startup', f'{OUT}/master.blend', '--python-exit-code', '1', '-P', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'turntable.py'), '--', json.dumps({**args['render'], 'out': OUT, 'clip': next((a.name for a in clips if a.name.lower() == 'idle'), clips[0].name if clips else None)})],
                                     stdout=open(f'{OUT}/turntable.log', 'w'), stderr=subprocess.STDOUT)
    except Exception as error:
        skip(f'turntable: {error}')
remove_shoulder_live(meshes)
say('Writing: triangulating', 0, 1)
for obj in meshes:
    bpy.context.view_layer.objects.active = obj
    if not obj.data.shape_keys:
        modifier = obj.modifiers.new('tri', 'TRIANGULATE')
        modifier.keep_custom_normals = True
        bpy.ops.object.modifier_apply(modifier='tri')
    else:
        # shape keys forbid applying a modifier: triangulate the same way on every key, through edit mode on the base
        own_normals = normals_of(obj)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY')
        bpy.ops.object.mode_set(mode='OBJECT')
        give_normals(obj, own_normals)

names = TARGETS.get(args.get('bones', 'mixamo'))
if armature and names:
    say('Writing: naming the bones', 0, 1)
    for bone in armature.data.bones:
        plain = bone.name.split(':')[-1].replace('mixamorig', '')
        if plain in names:
            bone.name = names[plain]

lap('Triangulating and naming')
# the chains and their bodies travel with the file, for an engine that has spring bones of its own
spring_rows = []
for chain in spring_chains:
    source = next((s for s in read_springs(args.get('springs')) if s['bones'][0] == chain['bones'][0]), {}) if args.get('springs') else {}
    spring_rows.append({**{k: v for k, v in source.items() if k != 'bones'}, 'bones': [armature.data.bones[i].name for i in chain['indices']], 'length': [round(float(x), 5) for x in chain['length']],
                        **{key: chain[key] for key in ('stiffness', 'drag', 'gravity', 'maxAngle') if key in chain}, 'parent': armature.data.bones[chain['driver']].name})
if armature and not spring_rows and args.get('springs') and not args.get('bakeSprings', True):
    spring_rows = [dict(row) for row in read_springs(args['springs'])]
collider_rows = [{'bone': armature.data.bones[i].name, 'head': [round(x, 5) for x in head], 'tail': [round(x, 5) for x in tail], 'radius': round(radius, 5)} for i, head, tail, radius in (colliders if spring_chains else [])]
if armature and spring_rows:
    armature['aistudio_springs'] = json.dumps({'version': 1, 'chains': spring_rows, 'colliders': collider_rows, 'defaults': {'drag': 0.4, 'gravity': 0.0, 'maxAngle': 60.0}})
    json.dump(spring_rows, open(f'{OUT}/springs.json', 'w'))
    json.dump(collider_rows, open(f'{OUT}/colliders.json', 'w'))

say('Writing: GLB', 0, 4)
bpy.ops.export_scene.gltf(filepath=f'{OUT}/person.glb', export_format='GLB', export_yup=True, export_animations=True, export_animation_mode='NLA_TRACKS', export_nla_strips=True, export_current_frame=bool(corrective_actions or lines), export_morph=True, export_skins=True, export_all_influences=False, export_extras=True)
lap('Writing GLB')
# the page's light copy is packed from the GLB in a process of its own while the FBX and USD are written
viewer = None
if args.get('viewer'):
    command = ['gltfpack', '-i', f'{OUT}/person.glb', '-o', f'{OUT}/viewer.glb', '-cc', '-kn', '-km', '-kv', '-noq', '-tu', 'color', '-tu', 'normal', '-tc', 'attrib', '-tl', 'color', '2048', '-tl', 'normal', '2048', '-tl', 'attrib', '1024']
    try:
        viewer = subprocess.Popen(command, stdout=open(f'{OUT}/viewer.log', 'w'), stderr=subprocess.STDOUT)
    except Exception as error:
        skip(f'light copy: {error}')
say('Writing: USD takes', 1, 4)
usd_keys = {}
for entry in corrective_actions:
    usd_keys.setdefault(entry['name'], []).extend(entry['keys'])
for entry in line_corrective_actions:
    usd_keys.setdefault(entry['name'], []).extend(entry['keys'])
usd_package = export_usd_takes(armature, meshes, [action.name for action in clips] + lines,
                               f'{OUT}/person-usd-takes.zip', authored_shape_defaults, usd_keys)
lap('Packaging USD takes')
say('Writing: FBX', 2, 4)
# FBX samples object strips independently, so speech and body share an armature take.
for obj in keyed:
    for track in obj.data.shape_keys.animation_data.nla_tracks if obj.data.shape_keys.animation_data else ():
        track.mute = True
    obj.animation_data_create()
    for corrective in corrective_actions:
        if corrective['mesh'] == obj:
            body_action = next(action for action in clips if action.name == corrective['name'])
            add_fbx_drivers(armature, obj, body_action, clip_slots[body_action], corrective['action'], corrective['keys'])
    for corrective in line_corrective_actions:
        if corrective['mesh'] == obj:
            body_action = next(action for action in line_body_actions if action.name == corrective['name'])
            add_fbx_drivers(armature, obj, body_action, line_body_slots[body_action], corrective['action'], corrective['keys'])
bind_speech_takes(armature, keyed, clips, clip_slots, line_body_actions, line_curves)
if armature and (corrective_actions or line_corrective_actions or lines):
    strips = [strip for track in armature.animation_data.nla_tracks for strip in track.strips]
    bpy.context.scene.frame_set(math.floor(min((strip.frame_start for strip in strips), default=0)) - 1)
    for name in armature.keys():
        if name.startswith(('aistudio_speech_', 'aistudio_corrective_')):
            armature[name] = 0.
    for obj in keyed:
        defaults = authored_shape_defaults.get(obj, {})
        for block in obj.data.shape_keys.key_blocks:
            if block.name != 'Basis':
                block.value = defaults.get(block.name, 0.)
    bpy.context.view_layer.update()
with direct_fbx_channels(meshes) as fbx_material_channels:
    bpy.ops.export_scene.fbx(filepath=f'{OUT}/person.fbx', add_leaf_bones=False, bake_anim=True, bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False, path_mode='COPY', embed_textures=True, use_custom_props=True, mesh_smooth_type='FACE', use_tspace=True, axis_forward='-Z', axis_up='Y')
lap('Writing FBX')
say('Writing: USD', 3, 4)
# the animated takes are in the package; this file is the dressed character at rest, with its textures
bpy.ops.wm.usd_export(filepath=f'{OUT}/person.usdc', export_animation=False, export_armatures=True, export_shapekeys=True, export_textures_mode='NEW', generate_preview_surface=True, evaluation_mode='RENDER')
twist_parents = {name: armature.data.bones[name].parent.name for name in FOREARM_TWIST_HELPERS
                 if armature and name in armature.data.bones and armature.data.bones[name].parent}
corrective_counts = {}
for entry in corrective_actions:
    corrective_counts[entry['name']] = corrective_counts.get(entry['name'], 0) + len(entry['keys'])
lap('Writing USD')
# ---- what went out, for the page and for the game
json.dump(clip_rows, open(f'{OUT}/clips.json', 'w'))
text_of = {line['name']: line.get('text') for line in args.get('lines', [])}
line_rows = [{'name': extra['source'], 'text': text_of.get(extra['source']), 'seconds': extra['seconds'], 'wav': f"lines/{extra['source']}.wav" if line_wav.get(extra['source']) else None, 'action': name, 'channels': extra['channels']} for name, extra in line_extras.items() if name in lines]
json.dump(line_rows, open(f'{OUT}/lines.json', 'w'))
if turntable is not None or viewer is not None:
    say('Rendering: the turntable and the light copy', 0, 1)
if turntable is not None:
    try:
        turntable.wait(timeout=240)
    except Exception as error:
        turntable.kill()
        skip(f'turntable: {error}')
    if turntable.returncode not in (0, None) or not os.path.exists(f'{OUT}/sheet.jpg'):
        skip('turntable: the render did not finish (see turntable.log)')
if viewer is not None:
    viewer.wait()
    if viewer.returncode != 0 or not os.path.exists(f'{OUT}/viewer.glb'):
        skip('light copy: gltfpack failed (see viewer.log)')
lap('Waiting for the render and the light copy')
json.dump({'phases': PHASES, 'totalSeconds': round(time.time() - STARTED, 2), 'skipped': SKIPPED, 'secondary': secondary_info, 'springChains': len(spring_rows), 'pieces': piece_names, 'items': item_rows, 'hiddenBodyTriangles': hidden_total, 'clipRows': clip_rows, 'lineRows': line_rows,
           'masterQuads': master_quads, 'masterFaces': master_faces, 'lines': lines, 'lineCoverage': line_coverage, 'height': wanted, 'hairChains': len(hair_info['chains']) if hair_info else 0, 'shapeKeys': sum(len(o.data.shape_keys.key_blocks) - 1 for o in meshes if o.data.shape_keys), 'clips': [action.name for action in clips], 'correctiveClips': corrective_counts, 'usdPackage': usd_package, 'fbxMaterialChannels': fbx_material_channels, 'connectedImport': connected_import, 'shapes': sum(len(o.data.shape_keys.key_blocks) - 1 for o in meshes if o.data.shape_keys), 'bones': len(armature.data.bones) if armature else 0, 'forearmTwistParents': twist_parents}, open(f'{OUT}/export.json', 'w'))
