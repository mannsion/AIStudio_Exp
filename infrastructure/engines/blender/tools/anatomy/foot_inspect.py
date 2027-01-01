"""Render retained foot motion against an explicitly inferred ground grid."""
import hashlib
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path[:0] = ['/engine', os.path.dirname(__file__)]
from cycles_device import configure
from foot_contact import contact_summary, sample_indices
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))
clip, out = args['clip'], args['out']
with open(clip, 'rb') as source:
    clip_hash = hashlib.file_digest(source, 'sha256').hexdigest()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
import_report = import_connected(clip)
rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE']
if len(rigs) != 1 or not rigs[0].animation_data or not rigs[0].animation_data.action:
    raise ValueError('Foot inspection requires one animated armature')
rig = rigs[0]
body = max((obj for obj in scene.objects if obj.type == 'MESH' and any(mod.type == 'ARMATURE' for mod in obj.modifiers)), key=lambda obj: len(obj.data.vertices))
first, last = map(float, rig.animation_data.action.frame_range)
count = int(round(last - first)) + 1
if count < 2:
    raise ValueError('Foot inspection needs a nonempty animation')
contacts = None
soma_hash = None
if args.get('soma'):
    with open(args['soma'], 'rb') as source:
        soma_hash = hashlib.file_digest(source, 'sha256').hexdigest()
    with np.load(args['soma'], allow_pickle=False) as archive:
        if 'foot_contacts' not in archive:
            raise ValueError('Retained motion sample has no foot contacts')
        contacts = np.asarray(archive['foot_contacts'])
    if contacts.shape != (count, 6):
        raise ValueError('Retained contact frames do not match the clip duration')
indices = sample_indices(count, contacts, limit=int(args.get('maxSamples', 8)))
rig.data.pose_position = 'REST'
bpy.context.view_layer.update()
rest = np.asarray([body.matrix_world @ vertex.co for vertex in body.data.vertices], dtype=np.float64)
height = float(np.ptp(rest[:, 2]))
floor_rest = float(rest[:, 2].min())
if height <= 1e-8:
    raise ValueError('Foot inspection body has no height')
markers = []
for side in ('Left', 'Right'):
    names = {group.index for group in body.vertex_groups if group.name in (f'mixamorig:{side}Foot', f'mixamorig:{side}ToeBase')}
    candidates = np.asarray([vertex.index for vertex in body.data.vertices
                             if sum(item.weight for item in vertex.groups if item.group in names) > .5 and rest[vertex.index, 2] < floor_rest + .015 * height], dtype=int)
    if len(candidates) < 8:
        raise ValueError(f'Insufficient {side} sole vertices for contact inspection')
    foot = rig.matrix_world @ rig.data.bones[f'mixamorig:{side}Foot'].head_local
    toe = rig.matrix_world @ rig.data.bones[f'mixamorig:{side}ToeBase'].head_local
    axis = np.asarray(toe - foot, dtype=np.float64)
    axis[2] = 0
    if np.linalg.norm(axis) < 1e-8:
        raise ValueError(f'{side} foot direction is degenerate')
    axis /= np.linalg.norm(axis)
    projection = rest[candidates] @ axis
    for select in (projection <= np.quantile(projection, .2), projection >= np.quantile(projection, .8)):
        subset = candidates[select]
        center = rest[subset].mean(axis=0)
        markers.append(subset[np.argsort(np.linalg.norm(rest[subset] - center, axis=1))[:8]])
rig.data.pose_position = 'POSE'
trajectories = np.empty((count, 4, 3), dtype=np.float64)
sole_minima = np.empty((count, 4), dtype=np.float64)
for i in range(count):
    frame = first + i
    scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    for marker, vertices in enumerate(markers):
        positions = np.asarray([evaluated.matrix_world @ mesh.vertices[int(v)].co for v in vertices], dtype=np.float64)
        trajectories[i, marker] = positions.mean(axis=0)
        sole_minima[i, marker] = positions[:, 2].min()
    evaluated.to_mesh_clear()
floor = float(sole_minima.min())
minimum = trajectories[:, :, :2].min(axis=(0, 1)) - height
maximum = trajectories[:, :, :2].max(axis=(0, 1)) + height
material = bpy.data.materials.new('Inferred ground')
material.diffuse_color = (.43, .43, .45, 1)
grid_material = bpy.data.materials.new('Ground grid')
grid_material.diffuse_color = (.23, .23, .25, 1)
verts = [(minimum[0], minimum[1], floor), (maximum[0], minimum[1], floor), (maximum[0], maximum[1], floor), (minimum[0], maximum[1], floor)]
faces = [(0, 1, 2, 3)]
step = .05 * height
for axis in (0, 1):
    for value in np.arange(math.floor(minimum[axis] / step) * step, maximum[axis], step):
        a, b = minimum.copy(), maximum.copy()
        a[axis] = value - .0003 * height
        b[axis] = value + .0003 * height
        other = 1 - axis
        q = []
        for t, u in ((a[axis], minimum[other]), (b[axis], minimum[other]), (b[axis], maximum[other]), (a[axis], maximum[other])):
            point = [0., 0., floor + height * .00005]
            point[axis], point[other] = t, u
            q.append(tuple(point))
        start = len(verts)
        verts.extend(q)
        faces.append(tuple(range(start, start + 4)))
mesh = bpy.data.meshes.new('inferred ground grid')
mesh.from_pydata(verts, [], faces)
ground = bpy.data.objects.new('inferred ground grid', mesh)
scene.collection.objects.link(ground)
mesh.materials.append(material)
mesh.materials.append(grid_material)
for face in mesh.polygons[1:]:
    face.material_index = 1
scene.render.engine = 'CYCLES'
scene.cycles.samples = int(args.get('samples', 8))
scene.cycles.use_denoising = True
device = configure(scene)
scene.render.resolution_x = scene.render.resolution_y = int(args.get('resolution', 512))
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
world = bpy.data.worlds.new('Foot inspection world')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (.4, .4, .42, 1)
world.node_tree.nodes['Background'].inputs[1].default_value = 1.
scene.world = world
sun = bpy.data.objects.new('Foot inspection light', bpy.data.lights.new('Foot inspection light', 'SUN'))
sun.data.energy = 2.5
sun.rotation_euler = (math.radians(55), 0, math.radians(30))
scene.collection.objects.link(sun)
camera = bpy.data.objects.new('Foot inspection camera', bpy.data.cameras.new('Foot inspection camera'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera
files, labels, samples = [], [], []
started = time.perf_counter()
for index in indices:
    frame = first + index
    scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
    xy = trajectories[index, :, :2]
    center = Vector((float(xy[:, 0].mean()), float(xy[:, 1].mean()), floor + height * .12))
    scale = max(height * .34, float(np.ptp(xy, axis=0).max()) + height * .16)
    flags = (contacts[index] > .5).tolist() if contacts is not None else None
    samples.append({'sourceFrame': int(index), 'seconds': index / 30., 'contactFlags': flags,
                    'markerPositions': trajectories[index].tolist(), 'soleMinima': sole_minima[index].tolist()})
    for view, direction in (('front', Vector((0, -1, .25)).normalized()), ('side', Vector((1, 0, .25)).normalized())):
        camera.location = center + direction * height * 4
        camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
        camera.data.ortho_scale = scale
        camera.data.clip_end = height * 20
        path = f'{out}/foot_{index:04d}_{view}.png'
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        files.append(path)
        active = ','.join(name for name, channel in (('LH', 0), ('LT', 1), ('RH', 3), ('RT', 4)) if flags and flags[channel])
        labels.append(f'{index / 30:.2f}s {view} floor inferred; contacts {active or ("none" if flags is not None else "unknown")}')
    print('@@' + json.dumps({'stage': 'Rendering foot contact', 'value': len(samples), 'max': len(indices)}), flush=True)
with open(f'{out}/foot.json', 'w', encoding='utf-8') as output:
    json.dump({'files': files, 'labels': labels, 'clipSha256': clip_hash, 'somaSha256': soma_hash,
               'floor': {'kind': 'inferred', 'method': 'minimum sampled heel/toe sole-vertex height', 'height': floor},
               'bodyHeight': height, 'fps': 30, 'samples': samples, 'contactSummary': contact_summary(trajectories, contacts, floor),
               'contactSource': 'retained SOMA flags' if contacts is not None else 'unavailable',
               'contactAlignment': 'frame count and 30 fps; source association is not independently verified' if contacts is not None else None,
               'connectedImport': import_report, 'renderDevice': device['backend'],
               'renderSeconds': round(time.perf_counter() - started, 3)}, output)
