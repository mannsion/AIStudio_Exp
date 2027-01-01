"""Inside Blender: a finished prop goes on the person, whole and rigid, on one bone: in a hand or at the hip. It stays its own mesh, so a game can move it from one bone to another: drawn from a holster, put down, thrown. Its longest axis runs where a tool's would."""
import bpy
import json
import math
import sys

import numpy as np
from mathutils import Euler, Quaternion, Vector

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['person'], disable_bone_shape=True)
armature = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
known = set(bpy.context.scene.objects)
bpy.ops.import_scene.gltf(filepath=args['piece'])
fresh = [o for o in bpy.context.scene.objects if o not in known]
parts = [o for o in fresh if o.type == 'MESH']
bpy.ops.object.select_all(action='DESELECT')
for o in parts:
    o.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
if len(parts) > 1:
    bpy.ops.object.join()
piece = bpy.context.view_layer.objects.active
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in fresh:
    if o is not piece and o.name in bpy.data.objects:
        bpy.data.objects.remove(o, do_unlink=True)
piece.name = args.get('name') or 'prop'
piece['worn'] = True


def bone_named(ending):
    found = next((bone for bone in armature.data.bones if bone.name.split(':')[-1].replace('mixamorig', '').lstrip('_') == ending), None)
    if not found:
        raise RuntimeError(f'This rig has no {ending} bone. It has: ' + ', '.join(bone.name for bone in armature.data.bones)[:400])
    return found


world = armature.matrix_world
height = max((o.matrix_world @ Vector(corner)).z for o in meshes for corner in o.bound_box) - min((o.matrix_world @ Vector(corner)).z for o in meshes for corner in o.bound_box)
metre = height / float(args.get('height', 1.72))
socket = args.get('socket', 'RightHand')
bone = bone_named(socket)
if socket.endswith('Hand'):
    side = socket[:-4]
    finger = bone_named(f'{side}HandMiddle1')
    # the middle of the palm, under it: in a T-pose the palm faces the floor
    place = (world @ bone.head_local) * 0.45 + (world @ finger.head_local) * 0.55 - Vector((0, 0, 0.018 * metre))
else:
    # beside the bone, on the person's right by default: a holster's place on a hip
    place = world @ bone.head_local + Vector((-0.17 * metre if not socket.startswith('Left') else 0.17 * metre, 0, 0))
place += Vector(args.get('offset', [0, 0, 0])) * metre

points = np.array([list(v.co) for v in piece.data.vertices])
middle = points.mean(axis=0)
_, _, axes = np.linalg.svd(points - middle, full_matrices=False)
longest = Vector(axes[0].tolist())
along = (points - middle) @ axes[0]
# the heavy end leads: more of a tool's mass sits at its working end, so the middle of its points lies nearer that end, and the long way from the middle runs to the handle
if along.max() > abs(along.min()):
    longest = -longest
    along = -along
length = float(along.max() - along.min())
scale = float(args.get('length', 0.3)) * metre / max(length, 1e-9)
# a tool held points straight ahead of the hand; hanging at a hip it points down
aim = Vector((0, -1, 0)) if socket.endswith('Hand') else Vector((0, 0, -1))
turn = longest.rotation_difference(aim).to_matrix()
extra = Euler([math.radians(float(value)) for value in args.get('turn', [0, 0, 0])]).to_matrix()
grip = float(args.get('grip', 0.2))
handle = Vector(middle.tolist()) + longest * float(along.min() + (along.max() - along.min()) * grip)
placed = np.array(extra @ turn).astype(np.float64)
moved = ((points - np.array(handle)) * scale) @ placed.T + np.array(place)
piece.data.vertices.foreach_set('co', moved.astype(np.float32).ravel())
piece.data.update()
piece.vertex_groups.new(name=bone.name).add(list(range(len(points))), 1.0, 'REPLACE')
piece.parent = armature
piece.modifiers.new('Armature', 'ARMATURE').object = armature
print(f'On {bone.name}: {float(args.get("length", 0.3)):.2f} m long, the handle a share {grip} along it', flush=True)

# a hand that holds something closes on it: the fingers' curl as a morph on the skin, on by default, so that any clip plays with it and a game can open the hand by setting it to 0
if socket.endswith('Hand'):
    side = socket[:-4]
    skin = max((o for o in meshes if o.vertex_groups and not o.get('worn')), key=lambda o: len(o.data.vertices))
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='POSE')
    # in a T-pose with the palms down the fingers run out along x and close downward, the thumb runs forward and closes down across the palm
    close = Vector((0, -1, 0)) if side == 'Right' else Vector((0, 1, 0))
    def turn_bone(name, axis, degrees):
        found = next((b for b in armature.pose.bones if b.name.split(':')[-1].replace('mixamorig', '').lstrip('_') == name), None)
        if not found:
            return
        rest = (world.to_3x3() @ found.bone.matrix_local.to_3x3()).to_quaternion()
        found.rotation_mode = 'QUATERNION'
        found.rotation_quaternion = rest.inverted() @ Quaternion(axis, math.radians(degrees)) @ rest
    for finger, curls in (('Index', (50, 70, 50)), ('Middle', (55, 75, 50)), ('Ring', (60, 75, 50)), ('Pinky', (65, 75, 50))):
        for number, degrees in enumerate(curls, 1):
            turn_bone(f'{side}Hand{finger}{number}', close, degrees)
    for number, degrees in enumerate((35, 25, 25), 1):
        turn_bone(f'{side}HandThumb{number}', Vector((1, 0, 0)), degrees)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    posed = skin.evaluated_get(depsgraph).to_mesh()
    closed = np.zeros(len(posed.vertices) * 3)
    posed.vertices.foreach_get('co', closed)
    skin.evaluated_get(depsgraph).to_mesh_clear()
    for bone_now in armature.pose.bones:
        bone_now.rotation_quaternion = Quaternion()
        bone_now.rotation_euler = Euler()
    bpy.context.view_layer.update()
    if not skin.data.shape_keys:
        skin.shape_key_add(name='Basis')
    key = skin.shape_key_add(name=f'grip{side}', from_mix=False)
    key.data.foreach_set('co', closed.astype(np.float32))
    key.value = 1.0
    print(f'The {side.lower()} hand closes on it: the morph grip{side}, on', flush=True)
bpy.ops.export_scene.gltf(filepath=f'{OUT}/mesh.glb', export_format='GLB', export_yup=True, export_animations=False, export_morph=True, export_skins=True, export_all_influences=False, export_extras=True)
json.dump({'pieceVertices': len(points), 'pieceFaces': len(piece.data.polygons), 'socket': bone.name, 'lengthMetres': float(args.get('length', 0.3))}, open(f'{OUT}/wear.json', 'w'))
