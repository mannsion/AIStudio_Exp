"""Inside Blender 5.2: poses the skinned character through ten extreme poses and renders each in Cycles (on the card when one is there), then through a close-up bend test of eleven joints.
The poses are worked out on the rig itself: its own up, left and forward (from the hips, head and upper legs), and forward kinematics over the bone heads, so a T-pose
and an A-pose character get the same poses. Bones turn about their heads; a limb is aimed at a direction, a spine bone turns by an angle.
usage: blender -b --factory-startup -P poses.py -- <args.json>   args: mesh, out (folder), size"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
sys.path.insert(0, '/engine')
from cycles_device import configure
from gltf_import import import_connected
from soma import FOREARM_TWIST_HELPERS, bone_key, forearm_twist_tracks, hand_surface_frame
from shoulder_recipe import install_live, remove_live

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
SIZE = int(args.get('size', 640))
P = 'mixamorig:'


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
    """The smallest turn taking direction a to direction b."""
    a, b = unit(a), unit(b)
    c = float(np.dot(a, b))
    if c > 0.999999:
        return np.eye(3)
    if c < -0.999999:
        side = np.cross(a, [1, 0, 0])
        side = np.cross(a, [0, 1, 0]) if np.linalg.norm(side) < 1e-6 else side
        return turn(side, 180)
    axis = np.cross(a, b)
    return turn(axis, math.degrees(math.acos(c)))


def part_of(rotation, share):
    """A share of a turn, as the same axis with a share of the angle."""
    if share >= 0.999:
        return rotation
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rotation) - 1) / 2)))
    if angle < 1e-6:
        return np.eye(3)
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    return turn(axis, math.degrees(angle * share))


bpy.ops.wm.read_factory_settings(use_empty=True)
import_report = import_connected(args['mesh'])
scene = bpy.context.scene
armatures = [o for o in scene.objects if o.type == 'ARMATURE']
meshes = [o for o in scene.objects if o.type == 'MESH']
if len(armatures) != 1:
    raise SystemExit(f'The file holds {len(armatures)} armatures; one is expected.')
arm = armatures[0]
live_shoulder = install_live(arm, meshes)
if args.get('shoulderSkinningComparison') and not live_shoulder:
    raise ValueError('Shoulder skinning comparison requires the declared live shoulder recipe')
bones = arm.data.bones
rest = {b.name: np.array(b.matrix_local, dtype=np.float64) for b in bones}
head = {n: m[:3, 3].copy() for n, m in rest.items()}
parent = {b.name: (b.parent.name if b.parent else None) for b in bones}
children = {n: [] for n in rest}
for n, p in parent.items():
    if p:
        children[p].append(n)
order = []
stack = [n for n, p in parent.items() if p is None]
while stack:
    n = stack.pop(0)
    order.append(n)
    stack = children[n] + stack
for needed in ('Hips', 'Head', 'LeftUpLeg', 'RightUpLeg', 'LeftArm', 'RightArm'):
    if P + needed not in rest:
        raise SystemExit(f'The armature has no {P}{needed}.')

# the rig's own frame, in armature space
UP = unit(head[P + 'Head'] - head[P + 'Hips'])
LEFT = head[P + 'LeftUpLeg'] - head[P + 'RightUpLeg']
LEFT = unit(LEFT - UP * np.dot(LEFT, UP))
FWD = unit(np.cross(LEFT, UP))
OUTWARD = {'Left': LEFT, 'Right': -LEFT}
AIM_AT = {'Arm': 'ForeArm', 'ForeArm': 'Hand', 'UpLeg': 'Leg', 'Leg': 'Foot', 'Foot': 'ToeBase', 'Shoulder': 'Arm'}


def direction_of(name):
    """The rest direction of a bone: toward the joint it leads to."""
    short = name[len(P):]
    for key, nxt in AIM_AT.items():
        if short.endswith(key) and short[:len(short) - len(key)] in ('', 'Left', 'Right') and (P + short[:len(short) - len(key)] + nxt) in head:
            return unit(head[P + short[:len(short) - len(key)] + nxt] - head[name])
    kids = children[name]
    if kids:
        return unit(head[kids[0]] - head[name])
    return unit(head[name] - head[parent[name]]) if parent[name] else UP


def pose_rig(spec, ground=True):
    """Forward kinematics. spec: bone -> ('aim', direction | 'rest', share) | ('turn', axis, degrees). Returns bone -> 4x4 pose of its rest points."""
    def run(lift):
        F, local = {}, {}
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
                    want = direction_of(name) if isinstance(how[1], str) and how[1] == 'rest' else unit(how[1])
                    R = part_of(between(direction_of(name), np.linalg.inv(outer[:3, :3]) @ want), how[2])
            at = np.eye(4)
            at[:3, 3] = head[name]
            turned = np.eye(4)
            turned[:3, :3] = R
            local[name] = at @ turned @ np.linalg.inv(at)
            F[name] = outer @ local[name]
        return F, local

    F, local = run(np.zeros(3))
    lift = np.zeros(3)
    if ground:
        feet = [P + s + k for s in ('Left', 'Right') for k in ('Foot', 'ToeBase')]
        low = min(float(np.dot(F[n][:3, :3] @ head[n] + F[n][:3, 3], UP)) for n in feet if n in F)
        low_rest = min(float(np.dot(head[n], UP)) for n in feet if n in F)
        lift = UP * (low_rest - low)
        F, local = run(lift)
    return F, local, lift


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


def arms(direction, spread):
    return {side + 'Arm': ('aim', blend((direction, 1), (out, spread)), 1) for side, out in sides()}


def spine(axis, each, neck=0, hang=True):
    s = {k: ('turn', axis, each) for k in ('Spine', 'Spine1', 'Spine2')}
    if neck:
        s['Neck'] = ('turn', axis, neck)
    if hang:
        for side, _ in sides():
            s[side + 'Arm'] = ('aim', 'rest', 1)
    return s


def twist(degrees):
    s = {k: ('turn', UP, degrees) for k in ('Spine', 'Spine1', 'Spine2')}
    s.update(arms(FWD, .15))
    return s


def lunge():
    return {
        'LeftUpLeg': ('aim', blend((FWD, .85), (UP, -.5)), 1), 'LeftLeg': ('aim', blend((UP, -1), (FWD, .05)), 1), 'LeftFoot': ('aim', 'rest', 1),
        'RightUpLeg': ('aim', blend((FWD, -.25), (UP, -1)), 1), 'RightLeg': ('aim', blend((FWD, -.9), (UP, -.45)), 1), 'RightFoot': ('aim', 'rest', 1),
    }


def punch():
    s = {'Spine1': ('turn', UP, 12), 'Spine2': ('turn', UP, 12)}
    s['RightArm'] = ('aim', blend((FWD, 1), (OUTWARD['Right'], .05)), 1)
    s['LeftArm'] = ('aim', blend((OUTWARD['Left'], .25), (FWD, .55), (UP, -.1)), 1)
    s['LeftForeArm'] = ('aim', blend((UP, .9), (FWD, .35)), 1)
    s['LeftUpLeg'] = ('aim', blend((FWD, .35), (UP, -.9)), 1)
    s['RightUpLeg'] = ('aim', blend((FWD, -.2), (UP, -.95)), 1)
    s['LeftLeg'] = ('aim', blend((UP, -1), (FWD, -.1)), 1)
    s['RightLeg'] = ('aim', blend((UP, -1), (FWD, -.1)), 1)
    return s


POSES = [
    ('squat', squat()), ('arms up', arms(UP, .15)), ('arms forward', arms(FWD, .12)), ('twist left', twist(22)), ('twist right', twist(-22)),
    ('lunge', lunge()), ('bend forward', spine(LEFT, 26, 10)), ('bend back', spine(LEFT, -14, -8)), ('side bend', spine(FWD, 18)), ('punch', punch()),
]

# ---- the scene: floor, light, camera, Cycles ---------------------------------------------------------------------------------
world_matrix = np.array(arm.matrix_world, dtype=np.float64)
W = world_matrix[:3, :3]
points = []
for m in meshes:
    co = np.empty(len(m.data.vertices) * 3, dtype=np.float32)
    m.data.vertices.foreach_get('co', co)
    mw = np.array(m.matrix_world, dtype=np.float64)
    points.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
points = np.vstack(points)
up_world = unit(W @ UP)
heights = points @ up_world
body_height = float(heights.max() - heights.min())
floor_level = float(heights.min())

for obj in list(scene.objects):
    if obj.type == 'LIGHT':
        bpy.data.objects.remove(obj, do_unlink=True)

world = bpy.data.worlds.new('World')
scene.world = world
try:
    world.use_nodes = True
except Exception:
    pass
background = world.node_tree.nodes.get('Background')
background.inputs[0].default_value = (0.42, 0.44, 0.48, 1)
background.inputs[1].default_value = 0.9

if abs(float(np.dot(up_world, [0, 0, 1]))) > 0.9:
    bpy.ops.mesh.primitive_plane_add(size=body_height * 6, location=(float(points[:, 0].mean()), float(points[:, 1].mean()), floor_level - 0.002 * body_height))
    floor = bpy.context.active_object
    material = bpy.data.materials.new('Floor')
    try:
        material.use_nodes = True
    except Exception:
        pass
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (0.5, 0.52, 0.56, 1)
    shader.inputs['Roughness'].default_value = 0.9
    floor.data.materials.append(material)

forward_world = unit(W @ FWD)
view = unit(turn(up_world, 25) @ forward_world + up_world * 0.12)
sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN'))
sun.data.energy = 3.5
sun.data.angle = math.radians(18)
scene.collection.objects.link(sun)
toward = unit(view * 0.7 + up_world * 0.9 + np.cross(up_world, view) * 0.4)
sun.rotation_euler = (-Vector(toward)).to_track_quat('-Z', 'Y').to_euler()

camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
scene.collection.objects.link(camera)
camera.data.type = 'ORTHO'
camera.data.ortho_scale = body_height * 1.7
camera.data.clip_start = 0.01
camera.data.clip_end = body_height * 60
scene.camera = camera

scene.render.engine = 'CYCLES'
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
scene.cycles.samples = 32
scene.cycles.use_denoising = True
device = configure(scene)
on_card = device['backend']
print(f'Cycles runs on {on_card}', flush=True)
render_started = time.perf_counter()

# Rest-space edges provide a baseline for the evaluated skinned mesh in each bend.
# Exclude zero-length edges; ratios describe local deformation, not quality thresholds.
rest_edges = []
for obj in meshes:
    coords = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', coords)
    coords = coords.reshape(-1, 3)
    transform = np.asarray(obj.matrix_world, dtype=np.float64)
    coords = coords @ transform[:3, :3].T + transform[:3, 3]
    edges = np.empty(len(obj.data.edges) * 2, dtype=np.int32)
    obj.data.edges.foreach_get('vertices', edges)
    edges = edges.reshape(-1, 2)
    lengths = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    rest_edges.append((obj, edges, (coords[edges[:, 0]] + coords[edges[:, 1]]) / 2, lengths))


def bend_edge_stats(around):
    centers = np.array([W @ head[P + name] + world_matrix[:3, 3] for name in around])
    ratios = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj, edges, mids, lengths in rest_edges:
        near = (np.linalg.norm(mids[:, None, :] - centers[None, :, :], axis=2).min(axis=1) < body_height * .12) & (lengths > body_height * 1e-7)
        if not near.any():
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if len(mesh.vertices) != len(obj.data.vertices):
                continue
            coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get('co', coords)
            transform = np.asarray(evaluated.matrix_world, dtype=np.float64)
            coords = coords.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]
            local_edges = edges[near]
            posed = np.linalg.norm(coords[local_edges[:, 0]] - coords[local_edges[:, 1]], axis=1)
            ratios.append(posed / lengths[near])
        finally:
            evaluated.to_mesh_clear()
    if not ratios:
        return None
    values = np.concatenate(ratios)
    return {'edges': len(values), 'p01': round(float(np.quantile(values, .01)), 4),
            'p99': round(float(np.quantile(values, .99)), 4), 'max': round(float(values.max()), 4)}


def comparison_reference(joint):
    """Fixed rest-space skin patch for comparing the same local region."""
    skin = next((obj for obj in meshes if any(material and material.name.startswith('AIStudioSkin') for material in obj.data.materials)), None)
    if skin is None:
        return None
    transform = np.asarray(skin.matrix_world, dtype=np.float64)
    points = np.asarray([vertex.co[:] for vertex in skin.data.vertices], dtype=np.float64)
    points = points @ transform[:3, :3].T + transform[:3, 3]
    center = W @ head[P + joint] + world_matrix[:3, 3]
    selected = np.linalg.norm(points - center, axis=1) < body_height * .12
    skin.data.calc_loop_triangles()
    faces = np.asarray([tuple(face.vertices) for face in skin.data.loop_triangles if all(selected[index] for index in face.vertices)], dtype=np.int64)
    if len(faces) < 4 or selected.sum() < 4:
        return None
    triangles = points[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    valid = areas > 1e-12
    eigen = np.maximum(np.linalg.eigvalsh(np.cov(points[selected].T)), 0)
    return skin, np.flatnonzero(selected), faces[valid], areas[valid], float(np.sqrt(np.prod(eigen)))


def comparison_stats(reference):
    if reference is None or not len(reference[2]) or reference[4] <= 1e-15:
        return None
    obj, selected, faces, rest_areas, rest_volume = reference
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) != len(obj.data.vertices):
            raise RuntimeError('Comparison cannot measure topology-changing modifiers')
        points = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
        transform = np.asarray(obj.matrix_world, dtype=np.float64)
        points = points @ transform[:3, :3].T + transform[:3, 3]
    finally:
        evaluated.to_mesh_clear()
    triangles = points[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    ratios = areas / rest_areas
    eigen = np.maximum(np.linalg.eigvalsh(np.cov(points[selected].T)), 0)
    return {'vertices': len(selected), 'faces': len(faces), 'areaRatioP05': float(np.quantile(ratios, .05)),
            'areaRatioMedian': float(np.median(ratios)), 'covarianceVolumeRatio': float(np.sqrt(np.prod(eigen)) / rest_volume)}


# ---- the poses -----------------------------------------------------------------------------------------------------------------
def helper_bases(bases):
    """Evaluate helper frames for the same inspection pose as the controls."""
    if not any(name in bases for name in FOREARM_TWIST_HELPERS):
        return bases
    names = list(bases)
    bones = {bone_key(name): index for index, name in enumerate(names)}
    tracks = {}
    for index, name in enumerate(names):
        q = Matrix(bases[name]).to_quaternion()
        tracks[index] = np.array([[q.x, q.y, q.z, q.w]])
    changed = forearm_twist_tracks(bones, tracks, lambda _index: np.array([0., 0., 0., 1.]), 1)
    for index in changed:
        x, y, z, w = tracks[index][0]
        bases[names[index]] = np.asarray(Quaternion((w, x, y, z)).to_matrix().to_4x4())
    return bases


names = []
for index, (title, spec) in enumerate(() if args.get('transformsOnly') or args.get('onlyBends') else POSES):
    say(f'Rendering {title}', index, len(POSES))
    F, local, lift = pose_rig(spec)
    bases = {}
    for name in order:
        if name == order[0]:
            M = np.eye(4)
            M[:3, 3] = lift
            op = M @ local[name]
        else:
            op = local[name]
        basis = np.linalg.inv(rest[name]) @ op @ rest[name]
        bases[name] = basis
    for name, basis in helper_bases(bases).items():
        arm.pose.bones[name].matrix_basis = Matrix(basis.tolist())
    bpy.context.view_layer.update()
    # the frame follows the body, not the thirty finger joints
    body = [n for n in order if not any(f in n for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'))]
    posed = np.array([F[n][:3, :3] @ head[n] + F[n][:3, 3] for n in body])
    center = W @ ((posed.min(axis=0) + posed.max(axis=0)) / 2) + world_matrix[:3, 3]
    camera.location = Vector(center + view * body_height * 8)
    camera.rotation_euler = Vector(-view).to_track_quat('-Z', 'Y').to_euler()
    path = f'{OUT}/pose{index:02d}.png'
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    names.append({'file': path, 'name': title})

# ---- the bend test: close-ups on one joint each, where a collapsed elbow or a candy-wrapped forearm shows -------------------------
def bend(u, toward, degrees):
    """Direction u folded toward another direction by an angle."""
    return turn(np.cross(unit(u), unit(toward)), degrees) @ unit(u)


def hang():
    return {side + 'Arm': ('aim', blend((UP, -1), (out, .12)), 1) for side, out in sides()}


def finger_bones(prefix):
    return [n for n in order if n.startswith(P + prefix + 'Hand') and n != P + prefix + 'Hand']


def bend_poses():
    out = OUTWARD['Left']
    forward_arm = blend((FWD, 1), (out, .15))
    forearm_rest = direction_of(P + 'LeftForeArm')
    list_ = []

    s = hang()
    upper = blend((UP, -1), (FWD, .35), (out, .1))
    s['LeftArm'] = ('aim', upper, 1)
    s['LeftForeArm'] = ('aim', bend(upper, FWD, 140), 1)
    list_.append(('elbow bent 140', s, ['LeftForeArm'], .45, 90, 8))

    s = hang()
    s['LeftArm'] = ('aim', forward_arm, 1)
    # Rotate the forearm itself around its authored rest axis. The hand
    # inherits the turn; rotating only the hand tests a wrist twist instead.
    s['LeftForeArm'] = ('turn', forearm_rest, 90)
    list_.append(('forearm twist 90', s, ['LeftForeArm', 'LeftHand'], .4, 55, 20))

    s = hang()
    s['LeftArm'] = ('aim', blend((UP, 1), (out, .15)), 1)
    list_.append(('shoulder overhead', s, ['LeftArm', 'LeftForeArm'], .5, 25, 8))

    s = hang()
    s['LeftArm'] = ('aim', blend((FWD, .6), (out, -.8), (UP, .1)), 1)
    list_.append(('shoulder across chest', s, ['LeftArm', 'LeftForeArm'], .5, 15, 15))

    s = hang()
    # A moderate forward reach with clavicle protraction, beside the extreme
    # isolated-arm stress test above.
    s['LeftShoulder'] = ('aim', blend((out, .94), (FWD, .35)), 1)
    s['LeftArm'] = ('aim', blend((FWD, .85), (out, -.15), (UP, .1)), 1)
    list_.append(('shoulder reach assisted', s, ['LeftArm', 'LeftForeArm'], .5, 15, 15))

    s = hang()
    s['LeftArm'] = ('aim', forward_arm, 1)
    s['LeftForeArm'] = ('aim', forward_arm, 1)
    s['LeftHand'] = ('turn', np.cross(forearm_rest, UP), 60)
    list_.append(('wrist bent 60', s, ['LeftHand'], .3, 90, 8))

    s = hang()
    s['LeftArm'] = ('aim', forward_arm, 1)
    s['LeftForeArm'] = ('aim', forward_arm, 1)
    palm, _ = hand_surface_frame('Left', head[P + 'LeftHand'], head[P + 'LeftHandIndex1'], head[P + 'LeftHandPinky1'])
    for n in finger_bones('Left'):
        short = n[len(P):]
        angle = (70 if 'Thumb' in short else {'1': 80, '2': 90, '3': 60}.get(short[-1], 70))
        s[short] = ('turn', np.cross(direction_of(n), palm), angle)
    list_.append(('fist', s, ['LeftHand'], .24, 25, 35))

    s = hang()
    upper = blend((UP, -1), (FWD, .45))
    s['LeftUpLeg'] = ('aim', upper, 1)
    s['LeftLeg'] = ('aim', bend(upper, -FWD, 140), 1)
    list_.append(('knee bent 140', s, ['LeftLeg'], .5, 90, 8))

    s = hang()
    s['LeftUpLeg'] = ('aim', FWD, 1)
    s['LeftLeg'] = ('aim', blend((UP, -1), (FWD, .1)), 1)
    list_.append(('hip raised', s, ['LeftUpLeg', 'LeftLeg'], .55, 90, 8))

    s = hang()
    s['LeftUpLeg'] = ('aim', blend((UP, -math.cos(math.radians(60))), (out, math.sin(math.radians(60)))), 1)
    list_.append(('hip out 60', s, ['LeftUpLeg', 'LeftLeg'], .55, 15, 5))

    s = hang()
    s['Neck'] = ('turn', UP, 45)
    s['Head'] = ('turn', UP, 25)
    list_.append(('neck turned 70', s, ['Neck'], .3, 20, 8))

    s = hang()
    s.update({k: ('turn', LEFT, 20) for k in ('Spine', 'Spine1', 'Spine2')})
    list_.append(('spine bent 60', s, ['Hips', 'Head'], .9, 90, 8))
    return list_


def paired_bend_poses():
    """Coordinated alternatives to the unchanged isolated stress poses."""
    out = OUTWARD['Left']
    target = blend((FWD, .6), (out, -.8), (UP, .1))
    shoulder = hang()
    shoulder['Spine2'] = ('turn', UP, -10)
    shoulder['LeftShoulder'] = ('aim', blend((out, math.cos(math.radians(20))),
                                              (FWD, math.sin(math.radians(20)))), 1)
    shoulder['LeftArm'] = ('aim', target, 1)
    neck = hang()
    neck['Neck'] = ('turn', UP, 25)
    neck['Head'] = ('turn', UP, 45)
    return [('shoulder across coordinated', shoulder, ['LeftArm', 'LeftForeArm'], .5, 15, 15),
            ('neck turn redistributed 70', neck, ['Neck'], .3, 20, 8)]


tests = bend_poses()
if args.get('pairedComparison'):
    tests += paired_bend_poses()
if args.get('transformsOnly'):
    poses = [('rest', {})]
    for title in ('hip raised', 'hip out 60', 'shoulder reach assisted'):
        spec = next(item[1] for item in tests if item[0] == title)
        poses.append((f'left {title}', spec))
        mirrored = hang()
        if title == 'hip raised':
            mirrored['RightUpLeg'] = ('aim', FWD, 1)
            mirrored['RightLeg'] = ('aim', blend((UP, -1), (FWD, .1)), 1)
        elif title == 'hip out 60':
            mirrored['RightUpLeg'] = ('aim', blend((UP, -math.cos(math.radians(60))), (OUTWARD['Right'], math.sin(math.radians(60)))), 1)
        else:
            mirrored['RightShoulder'] = ('aim', blend((OUTWARD['Right'], .94), (FWD, .35)), 1)
            mirrored['RightArm'] = ('aim', blend((FWD, .85), (OUTWARD['Right'], -.15), (UP, .1)), 1)
        poses.append((f'right {title}', mirrored))
    result = []
    for title, spec in poses:
        _, local, lift = pose_rig(spec)
        matrices = {}
        for name in order:
            if name == order[0]:
                root = np.eye(4)
                root[:3, 3] = lift
                op = root @ local[name]
            else:
                op = local[name]
            matrices[name] = (np.linalg.inv(rest[name]) @ op @ rest[name]).tolist()
        matrices = {name: np.asarray(value).tolist() for name, value in helper_bases(matrices).items()}
        result.append({'name': title, 'boneBasis': matrices})
    with open(f'{OUT}/pose-matrices.json', 'w') as handle:
        json.dump({'poses': result}, handle)
    raise SystemExit(0)

left_world = unit(W @ LEFT)
scene.cycles.samples = int(args.get('samples', 16))
bends = []
even_bends = []
material_bends = []
skinning_bends = []
comparison_refs = {'shoulder': comparison_reference('LeftArm'), 'neck': comparison_reference('Neck')} if args.get('pairedComparison') else {}
for index, (title, spec, around, scale, azimuth, elevation) in enumerate(tests):
    if args.get('onlyBends') and title not in args['onlyBends']:
        continue
    say(f'Rendering bend test: {title}', index, len(tests))
    F, local, lift = pose_rig(spec)
    bases = {}
    for name in order:
        if name == order[0]:
            M = np.eye(4)
            M[:3, 3] = lift
            op = M @ local[name]
        else:
            op = local[name]
        bases[name] = np.linalg.inv(rest[name]) @ op @ rest[name]
    for name, basis in helper_bases(bases).items():
        arm.pose.bones[name].matrix_basis = Matrix(basis.tolist())
    bpy.context.view_layer.update()
    reference_title = {'shoulder across coordinated': 'shoulder across chest',
                       'neck turn redistributed 70': 'neck turned 70'}.get(title, title)
    camera_pose = F
    if args.get('pairedComparison') and reference_title != title:
        reference_spec = next(item[1] for item in tests if item[0] == reference_title)
        camera_pose, _, _ = pose_rig(reference_spec)
    spots = [W @ (camera_pose[P + n][:3, :3] @ head[P + n] + camera_pose[P + n][:3, 3]) + world_matrix[:3, 3] for n in around]
    a, e = math.radians(azimuth), math.radians(elevation)
    look = unit(math.cos(e) * (forward_world * math.cos(a) + left_world * math.sin(a)) + up_world * math.sin(e))
    camera.data.ortho_scale = body_height * scale
    camera.location = Vector(np.mean(spots, axis=0) + look * body_height * 8)
    camera.rotation_euler = Vector(-look).to_track_quat('-Z', 'Y').to_euler()
    path = f'{OUT}/bend{index:02d}.png'
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    region = ('shoulder' if title in ('shoulder across chest', 'shoulder across coordinated') else
              'neck' if title in ('neck turned 70', 'neck turn redistributed 70') else None)
    local_surface = comparison_stats(comparison_refs.get(region)) if region and args.get('pairedComparison') else None
    bends.append({'file': path, 'name': title, 'edgeRatios': bend_edge_stats(around), 'localSurface': local_surface})
    if args.get('shoulderSkinningComparison') and title in ('shoulder across chest', 'shoulder across coordinated'):
        remove_live(meshes)
        try:
            bpy.context.view_layer.update()
            lbs_path = f'{OUT}/lbs{index:02d}.png'
            scene.render.filepath = lbs_path
            bpy.ops.render.render(write_still=True)
            skinning_bends.append({'name': title, 'file': lbs_path,
                                   'localSurface': comparison_stats(comparison_refs['shoulder']),
                                   'edgeRatios': bend_edge_stats(around)})
        finally:
            install_live(arm, meshes)
            bpy.context.view_layer.update()
    if args.get('materialInspection') and title in ('shoulder overhead', 'shoulder reach assisted', 'shoulder across chest'):
        ids = {}
        for label, color in (('skin', (1, 0, 0, 1)), ('garment', (0, 0, 1, 1)), ('other', (0, 0, 0, 1))):
            material = bpy.data.materials.new('inspection_' + label)
            material.use_nodes = True
            nodes = material.node_tree.nodes
            nodes.clear()
            emission = nodes.new('ShaderNodeEmission')
            emission.inputs['Color'].default_value = color
            output = nodes.new('ShaderNodeOutputMaterial')
            material.node_tree.links.new(emission.outputs[0], output.inputs['Surface'])
            ids[label] = material
        saved = []
        try:
            for obj in meshes:
                for slot_index, material in enumerate(obj.data.materials):
                    saved.append((obj, slot_index, material))
                    name = material.name.lower() if material else ''
                    asset = str(obj.get('asset_name', '')).lower()
                    kind = 'skin' if name.startswith('aistudioskin') else 'garment' if any(word in name + asset for word in ('bandeau', 'brief', 'bikini', 'tube_top')) else 'other'
                    obj.data.materials[slot_index] = ids[kind]
            material_path = f'{OUT}/material{index:02d}.png'
            scene.render.filepath = material_path
            bpy.ops.render.render(write_still=True)
            material_bends.append({'file': material_path, 'name': title})
        finally:
            for obj, slot_index, material in saved:
                obj.data.materials[slot_index] = material
            for material in ids.values():
                bpy.data.materials.remove(material)
    even_titles = ('shoulder across chest', 'shoulder across coordinated', 'neck turned 70', 'neck turn redistributed 70') if args.get('pairedComparison') else ('shoulder overhead', 'shoulder reach assisted', 'neck turned 70')
    if args.get('evenInspection') and title in even_titles:
        shadow = sun.data.use_shadow
        try:
            sun.data.use_shadow = False
            even = f'{OUT}/even{index:02d}.png'
            scene.render.filepath = even
            bpy.ops.render.render(write_still=True)
            even_bends.append({'file': even, 'name': title + ' (no cast shadows)'})
        finally:
            sun.data.use_shadow = shadow
json.dump({'poses': names, 'bends': bends, 'evenBends': even_bends, 'materialBends': material_bends, 'skinningBends': skinning_bends, 'connectedImport': import_report, 'shoulderPreview': live_shoulder, 'device': on_card, 'devices': device['devices'], 'renderSeconds': round(time.perf_counter() - render_started, 3)}, open(f'{OUT}/poses.json', 'w'))
say('Rendered', len(POSES) + len(tests), len(POSES) + len(tests))
