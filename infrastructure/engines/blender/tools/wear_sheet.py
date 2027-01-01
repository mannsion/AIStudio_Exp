"""Inside Blender: the worn items on the finished body, as the viewer and the export will show them: the body's own skin with the triangles under each item's hide mask taken out, every item mesh bound to the body's bones by joint
name (the item's own copy of the skeleton is dropped, its Spring_* joints go under the body joint they hang from) and rendered from named views, at rest, in a pose or at a frame of a clip.
usage: blender -b --factory-startup -P wear_sheet.py -- <args.json>
args: body (glb), items [{glb, hide}], out (folder), size, samples, views [{name, yaw, pitch, look: 'full'|'upper'|'lower'|'head'|'feet'|'hips'|'chest'|[x,y,z], zoom, pose: name, clip: glb, frame}], poses {name: spec} (see POSES), clay"""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
for path in ('/engine', os.path.join(HERE, '..', '..', 'common'), HERE):
    if os.path.isdir(path):
        sys.path.insert(0, path)
from cycles_device import configure
from wearlib import read_image as wl_read
import wearing
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
SIZE = int(args.get('size', 900))
P = 'mixamorig:'
os.makedirs(OUT, exist_ok=True)


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(np.linalg.norm(v), 1e-12)


def turn(axis, degrees):
    a, t = unit(axis), math.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def between(a, b):
    a, b = unit(a), unit(b)
    c = float(np.dot(a, b))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        side = np.cross(a, [1, 0, 0])
        side = np.cross(a, [0, 1, 0]) if np.linalg.norm(side) < 1e-6 else side
        return turn(side, 180)
    return turn(np.cross(a, b), math.degrees(math.acos(c)))


# ---- the body, then each item bound to it
bpy.ops.wm.read_factory_settings(use_empty=True)
import_connected(args['body'])
scene = bpy.context.scene
arm = next(o for o in scene.objects if o.type == 'ARMATURE')
body_meshes = [o for o in scene.objects if o.type == 'MESH' and len(o.vertex_groups)]
body = max(body_meshes, key=lambda o: len(o.data.vertices))
for o in list(scene.objects):
    if o.type == 'MESH' and o is not body and not len(o.vertex_groups):
        bpy.data.objects.remove(o, do_unlink=True)      # the gaze helper
rest_head = {b.name: np.array(b.head_local) for b in arm.data.bones}
rest_matrix = {b.name: np.array(b.matrix_local) for b in arm.data.bones}


def hidden_polygons(mesh, mask):
    """The body triangles an item hides: its mask at the UV centroid of the triangle is above 127. Pixel (x, y) is u = x / W, v = y / H of the glTF; Blender's v is the other way up."""
    height, width = mask.shape
    uv = mesh.uv_layers[0].data
    loops = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv.foreach_get('uv', loops)
    loops = loops.reshape(-1, 2)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    counts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('loop_start', starts)
    mesh.polygons.foreach_get('loop_total', counts)
    sums = np.add.reduceat(loops, starts, axis=0) / counts[:, None]
    x = np.clip((sums[:, 0] * width).astype(int), 0, width - 1)
    y = np.clip(((1 - sums[:, 1]) * height).astype(int), 0, height - 1)
    return mask[y, x] > 127


item_meshes = []
hidden_total = 0
for item in args.get('items', []):
    known = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=item['glb'], disable_bone_shape=True)
    fresh = [o for o in scene.objects if o not in known]
    item_arm = next((o for o in fresh if o.type == 'ARMATURE'), None)
    spring = {}
    if item_arm:
        bpy.context.view_layer.objects.active = item_arm
        extra = [b for b in item_arm.data.bones if b.name not in arm.data.bones]
        if extra:
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode='EDIT')
            for b in extra:
                made = arm.data.edit_bones.new(b.name)
                made.head, made.tail, made.roll = b.head_local, b.tail_local, 0
            for b in extra:
                arm.data.edit_bones[b.name].parent = arm.data.edit_bones.get(b.parent.name)
            bpy.ops.object.mode_set(mode='OBJECT')
    for o in [o for o in fresh if o.type == 'MESH']:
        if item.get('only') and not any(t in o.name for t in item['only']):
            bpy.data.objects.remove(o, do_unlink=True)
            continue
        mat = o.matrix_world.copy()
        o.parent = arm
        o.matrix_world = mat
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        mod = o.modifiers.new('Armature', 'ARMATURE')
        mod.object = arm
        o['item'] = os.path.basename(os.path.dirname(item['glb']))
        item_meshes.append(o)
        for material in o.data.materials:
            if material:
                material.use_backface_culling = False
    if item_arm:
        bpy.data.objects.remove(item_arm, do_unlink=True)
    if item.get('hide') and os.path.exists(item['hide']):
        mask = (wl_read(item['hide'])[..., 0] * 255).astype(np.uint8)
        gone = wearing.hidden_polygons(body.data, mask)        # (the body's atlas only: the head has its own)
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(gone)[0]], context='FACES')
        bm.to_mesh(body.data)
        bm.free()
        hidden_total += int(gone.sum())
print(f'{len(item_meshes)} item meshes, {hidden_total} body triangles hidden', flush=True)

# ---- the rig's own frame, poses by forward kinematics
bones = arm.data.bones
# the item's own spring joints joined the armature: their rest pose counts too
rest_head = {b.name: np.array(b.head_local) for b in bones}
rest_matrix = {b.name: np.array(b.matrix_local) for b in bones}
head = rest_head
parent = {b.name: (b.parent.name if b.parent else None) for b in bones}
children = {n: [] for n in head}
for n, p in parent.items():
    if p:
        children[p].append(n)
order, stack = [], [n for n, p in parent.items() if p is None]
while stack:
    n = stack.pop(0)
    order.append(n)
    stack = children[n] + stack
UP = unit(head[P + 'Head'] - head[P + 'Hips'])
LEFT = head[P + 'LeftUpLeg'] - head[P + 'RightUpLeg']
LEFT = unit(LEFT - UP * np.dot(LEFT, UP))
FWD = unit(np.cross(LEFT, UP))
OUTWARD = {'Left': LEFT, 'Right': -LEFT}
AIM_AT = {'Arm': 'ForeArm', 'ForeArm': 'Hand', 'UpLeg': 'Leg', 'Leg': 'Foot', 'Foot': 'ToeBase', 'Shoulder': 'Arm'}


def direction_of(name):
    short = name[len(P):]
    for key, nxt in AIM_AT.items():
        if short.endswith(key) and short[:len(short) - len(key)] in ('', 'Left', 'Right') and (P + short[:len(short) - len(key)] + nxt) in head:
            return unit(head[P + short[:len(short) - len(key)] + nxt] - head[name])
    kids = [k for k in children[name] if not k.split(':')[-1].startswith('Spring')]
    if kids:
        return unit(head[kids[0]] - head[name])
    return unit(head[name] - head[parent[name]]) if parent[name] else UP


def pose_rig(spec):
    """spec: bone -> ('aim', direction, share) | ('turn', axis, degrees). Sets the pose bones; returns nothing. The feet stay on the ground."""
    def run(lift):
        F = {}
        locals_ = {}
        for name in order:
            outer = F[parent[name]] if parent[name] else np.eye(4)
            if not parent[name]:
                outer = outer.copy()
                outer[:3, 3] = lift
            R = np.eye(3)
            how = spec.get(name[len(P):])
            if how:
                if how[0] == 'turn':
                    R = turn(how[1], how[2])
                else:
                    want = direction_of(name) if isinstance(how[1], str) else unit(how[1])
                    R = between(direction_of(name), np.linalg.inv(outer[:3, :3]) @ want)
            at = np.eye(4)
            at[:3, 3] = head[name]
            turned = np.eye(4)
            turned[:3, :3] = R
            locals_[name] = at @ turned @ np.linalg.inv(at)
            F[name] = outer @ locals_[name]
        return F, locals_
    F, _ = run(np.zeros(3))
    feet = [P + s + k for s in ('Left', 'Right') for k in ('Foot', 'ToeBase')]
    low = min(float(np.dot(F[n][:3, :3] @ head[n] + F[n][:3, 3], UP)) for n in feet if n in F)
    low_rest = min(float(np.dot(head[n], UP)) for n in feet if n in F)
    F, _ = run(UP * (low_rest - low))
    for name in order:
        pb = arm.pose.bones[name]
        # pose matrix = F @ rest; the pose bone's basis is its rest-relative change in the parent's frame
        want = Matrix((F[name] @ rest_matrix[name]).tolist())
        pb.matrix = want
        bpy.context.view_layer.update()


def blend(*parts):
    return unit(sum(np.asarray(v, dtype=np.float64) * w for v, w in parts))


def sides():
    return (('Left', OUTWARD['Left']), ('Right', OUTWARD['Right']))


def squat():
    s = {}
    for side, out in sides():
        s[side + 'UpLeg'] = ('aim', blend((FWD, .85), (UP, -.5), (out, .25)), 1)
        s[side + 'Leg'] = ('aim', blend((UP, -1), (FWD, -.45)), 1)
        s[side + 'Foot'] = ('aim', 'rest', 1)
        s[side + 'Arm'] = ('aim', blend((FWD, 1), (out, .1)), 1)
    s['Spine'] = ('turn', LEFT, 8)
    s['Spine1'] = ('turn', LEFT, 8)
    return s


def arms_up():
    return {side + 'Arm': ('aim', blend((UP, 1), (out, .15)), 1) for side, out in sides()}


def stride():
    s = {}
    s['LeftUpLeg'] = ('aim', blend((FWD, .5), (UP, -.7), (OUTWARD['Left'], .55)), 1)
    s['RightUpLeg'] = ('aim', blend((FWD, -.4), (UP, -.75), (OUTWARD['Right'], .55)), 1)
    s['LeftLeg'] = ('aim', blend((UP, -1), (FWD, .1)), 1)
    s['RightLeg'] = ('aim', blend((UP, -1), (FWD, -.1)), 1)
    s['LeftFoot'] = ('aim', 'rest', 1)
    s['RightFoot'] = ('aim', 'rest', 1)
    return s


def bend():
    s = {k: ('turn', LEFT, 26) for k in ('Spine', 'Spine1', 'Spine2')}
    s['Neck'] = ('turn', LEFT, 10)
    for side, _ in sides():
        s[side + 'Arm'] = ('aim', blend((UP, -1), (FWD, .2)), 1)
    return s


def sit():
    s = {}
    for side, out in sides():
        s[side + 'UpLeg'] = ('aim', blend((FWD, 1), (out, .12)), 1)
        s[side + 'Leg'] = ('aim', blend((UP, -1), (FWD, -.1)), 1)
        s[side + 'Foot'] = ('aim', 'rest', 1)
        s[side + 'Arm'] = ('aim', blend((FWD, .8), (UP, -.5)), 1)
    return s


POSES = {'rest': {}, 'squat': squat(), 'arms up': arms_up(), 'stride': stride(), 'bend': bend(), 'sit': sit()}

# ---- clips: the action of a clip file goes on the body's armature
clip_actions = {}


def clip_action(path):
    if path in clip_actions:
        return clip_actions[path]
    known = set(scene.objects)
    known_actions = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
    new_actions = [a for a in bpy.data.actions if a not in known_actions]
    got = None
    for o in [o for o in scene.objects if o not in known]:
        if o.type == 'ARMATURE' and o.animation_data and o.animation_data.action:
            got = o.animation_data.action
    for o in [o for o in scene.objects if o not in known]:
        bpy.data.objects.remove(o, do_unlink=True)
    clip_actions[path] = got
    return got


# ---- scene
for o in list(scene.objects):
    if o.type == 'LIGHT':
        bpy.data.objects.remove(o, do_unlink=True)
world = bpy.data.worlds.new('World')
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes['Background']
bg.inputs[0].default_value = (0.42, 0.44, 0.48, 1)
bg.inputs[1].default_value = 0.9
height_up = np.array([0, 0, 1.0])


def surface_points():
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in [body] + item_meshes:
        ev = o.evaluated_get(deps)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get('co', co)
        mw = np.array(o.matrix_world)
        pts.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        ev.to_mesh_clear()
    return np.vstack(pts)


bpy.context.view_layer.update()
rest_pts = surface_points()
BODY_H = float(np.ptp(rest_pts[:, 2]))
floor_z = float(rest_pts[:, 2].min())
bpy.ops.mesh.primitive_plane_add(size=BODY_H * 6, location=(0, 0, floor_z - 0.001 * BODY_H))
floor = bpy.context.active_object
fm = bpy.data.materials.new('Floor')
fm.use_nodes = True
fb = fm.node_tree.nodes['Principled BSDF']
fb.inputs['Base Color'].default_value = (0.5, 0.52, 0.56, 1)
fb.inputs['Roughness'].default_value = 0.9
floor.data.materials.append(fm)

sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN'))
sun.data.energy = 3.2
sun.data.angle = math.radians(20)
scene.collection.objects.link(sun)
fill = bpy.data.objects.new('Fill', bpy.data.lights.new('Fill', 'SUN'))
fill.data.energy = 1.2
fill.data.angle = math.radians(40)
scene.collection.objects.link(fill)
camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
scene.collection.objects.link(camera)
camera.data.lens = 85
camera.data.clip_start = 0.01
camera.data.clip_end = 20
scene.camera = camera
scene.render.engine = 'CYCLES'
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 92
scene.view_settings.view_transform = 'Standard'
scene.cycles.samples = int(args.get('samples', 24))
scene.cycles.use_denoising = True
print('Cycles on', configure(scene)['backend'], flush=True)
if args.get('cpu'):
    scene.cycles.device = 'CPU'
    scene.cycles.use_denoising = False if int(args.get('samples', 24)) >= 48 else True

if args.get('clay'):
    clay = bpy.data.materials.new('Clay')
    clay.use_nodes = True
    clay.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.7, 0.7, 0.7, 1)
    for o in [body] + item_meshes:
        for slot in o.material_slots:
            slot.material = clay

LOOK = {'full': (0.0, 0.5, 1.15), 'upper': (0.0, 0.62, 0.55), 'lower': (0.0, 0.25, 0.7), 'head': (0.0, 0.9, 0.3), 'feet': (0.0, 0.03, 0.4), 'hips': (0.0, 0.46, 0.45), 'chest': (0.0, 0.7, 0.4),
        'torso': (0.0, 0.6, 0.6), 'legs': (0.0, 0.25, 0.6), 'hand': (0.0, 0.62, 0.3)}
# look = (x offset, height as a share of the body from the floor, fraction of the body height in the frame)

from math import cos, sin
started = time.perf_counter()
views = args['views']
saved = []
for index, view in enumerate(views):
    say('view ' + view['name'], index, len(views))
    # pose
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    arm.animation_data_clear() if arm.animation_data else None
    if view.get('clip'):
        action = clip_action(view['clip'])
        arm.animation_data_create()
        arm.animation_data.action = action
        if action is not None and len(action.slots):
            arm.animation_data.action_slot = action.slots[0]
        scene.frame_set(int(view.get('frame', 1)))
    elif view.get('pose', 'rest') != 'rest':
        pose_rig(POSES[view['pose']])
    bpy.context.view_layer.update()
    pts = surface_points()
    lookup = view.get('look', 'full')
    if isinstance(lookup, str):
        cx, share, frame_share = LOOK[lookup]
        lo, hi = float(pts[:, 2].min()), float(pts[:, 2].max())
        # a clip may travel: follow the hips
        centre_xy = pts[:, :2].mean(axis=0)
        target = Vector((centre_xy[0] + cx, centre_xy[1], lo + (hi - lo) * share if lookup != 'full' else (lo + hi) / 2))
        extent = (hi - lo) * frame_share if lookup != 'full' else (hi - lo) * 1.12
        if view.get('zoom') is not None:
            extent = (hi - lo) * float(view['zoom'])
    else:
        target = Vector(lookup)
        extent = BODY_H * float(view.get('zoom', 0.4))
    if view.get('target'):
        target = Vector(view['target'])
        extent = BODY_H * float(view.get('zoom', 0.3))
    if view.get('canon') is not None:
        # the rig's own camera (field of view 20 degrees, 3.119 away, looking at the middle of the body): what a picture of this view is registered to
        a = math.radians(view['canon'])
        camera.data.lens = 18.0 / math.tan(math.radians(10.0))
        camera.data.sensor_width = 36.0
        scene.render.resolution_x = scene.render.resolution_y = int(view.get('size', 1024))
        camera.location = Vector((3.1192049980163574 * math.sin(a), -3.1192049980163574 * math.cos(a), 0.0))
        camera.rotation_euler = (Vector((0, 0, 0)) - camera.location).to_track_quat('-Z', 'Y').to_euler()
        floor.hide_render = True
        bg.inputs[0].default_value = (0.2307, 0.2307, 0.2307, 1)
        sun.rotation_euler = (Matrix.Rotation(a, 3, 'Z') @ Vector((-0.4, 0.6, -0.9))).to_track_quat('-Z', 'Y').to_euler()
        fill.rotation_euler = (Matrix.Rotation(a, 3, 'Z') @ Vector((0.7, 0.3, -0.5))).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(OUT, view['name'] + '.png')
        scene.render.image_settings.file_format = 'PNG'
        bpy.ops.render.render(write_still=True)
        scene.render.image_settings.file_format = 'JPEG'
        scene.render.resolution_x = scene.render.resolution_y = SIZE
        floor.hide_render = False
        bg.inputs[0].default_value = (0.42, 0.44, 0.48, 1)
        saved.append(scene.render.filepath)
        continue
    yaw = math.radians(view.get('yaw', 0))
    pitch = math.radians(view.get('pitch', 8))
    distance = extent / (2 * math.tan(math.atan(36 / 2 / camera.data.lens)))
    direction = Vector((sin(yaw) * cos(pitch), -cos(yaw) * cos(pitch), sin(pitch)))
    camera.location = target + direction * distance
    camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
    sun.rotation_euler = (Vector((0.35, 0.55, 0.9)) @ Matrix.Rotation(yaw, 3, 'Z')).to_track_quat('-Z', 'Y').to_euler() if False else (Matrix.Rotation(yaw, 3, 'Z') @ Vector((-0.5, 0.6, -0.9))).to_track_quat('-Z', 'Y').to_euler()
    fill.rotation_euler = (Matrix.Rotation(yaw, 3, 'Z') @ Vector((0.7, 0.3, -0.5))).to_track_quat('-Z', 'Y').to_euler()
    path = os.path.join(OUT, view['name'] + '.jpg')
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    saved.append(path)
print(f'rendered {len(saved)} views in {time.perf_counter() - started:.1f} s', flush=True)
json.dump({'views': saved, 'hidden': hidden_total, 'items': len(item_meshes)}, open(os.path.join(OUT, 'wear_sheet.json'), 'w'))
