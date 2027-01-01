"""Inside Blender: imports one mesh and renders what Bit looks at: six lit views around it, four of its head, the same six in wire when the faces are few
enough to read, and counts everything that can be counted."""
import bmesh
import bpy
import json
import math
import mathutils
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/engine')
from anatomy_bounds import extremity_bounds
from anatomy.arm_evidence import bounds as arm_bounds, hand_surface_directions, landmarks as arm_landmarks, posed_landmarks, projected as arm_projected
from anatomy.arm_poses import CASES as ARM_CASES, apply as apply_arm_pose, elbow_area, elbow_reference
from anatomy.face.tongue import TONGUE_NAMES
from anatomy.face.eye_gaze import gaze_weights
from cycles_device import configure
from shoulder_recipe import ensure_neutral_track, install_live as install_shoulder_live
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
import_report = None
if args['mesh'].endswith('.obj'):
    bpy.ops.wm.obj_import(filepath=args['mesh'], forward_axis='Y', up_axis='Z')
else:
    import_report = import_connected(args['mesh'])
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if not meshes:
    raise SystemExit('The file holds no mesh.')
# the sheet shows the person at rest: a file with clips opens on the first frame of one of them
for obj in bpy.context.scene.objects:
    if obj.animation_data:
        obj.animation_data_clear()
    keys = getattr(obj.data, 'shape_keys', None)
    if keys:
        if keys.animation_data:
            keys.animation_data_clear()
        for block in keys.key_blocks:
            block.value = 0.0
    if obj.type == 'ARMATURE':
        for bone in obj.pose.bones:
            bone.matrix_basis = mathutils.Matrix.Identity(4)
bpy.context.view_layer.update()
rigs = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
for obj in meshes:
    keys = obj.data.shape_keys
    if keys:
        ensure_neutral_track(keys, [key.name for key in keys.key_blocks])
shoulder_preview = {}
if len(rigs) == 1:
    rig = rigs[0]
    recipe_bones = ['mixamorig:' + name for name in ('Head', 'Hips', 'LeftUpLeg', 'RightUpLeg', 'Neck', 'LeftArm', 'RightArm')]
    present = sum(name in rig.data.bones for name in recipe_bones)
    if present == len(recipe_bones):
        shoulder_preview = install_shoulder_live(rig, meshes)
    elif present:
        raise ValueError('Incomplete shoulder recipe skeleton in inspection input')
# what has no normals of its own reads as facets, which is not how it will look in an engine
for obj in meshes:
    if args['mesh'].endswith('.obj'):
        obj.data.shade_smooth()

def size_hint(obj):
    return max(obj.dimensions) or 1.0


# ---- What can be counted ------------------------------------------------------------------------------------------------------
metrics = dict(vertices=0, faces=0, triangles=0, quads=0, boundaryEdges=0, nonManifoldEdges=0, parts=0, hasUV=False, materials=0)
if shoulder_preview:
    metrics['shoulderPreview'] = shoulder_preview
if import_report:
    metrics['connectedImport'] = import_report
all_points = []
viewer_only = bool(args.get('viewerOnly'))
for obj in meshes:
    if viewer_only:
        # the page's copy needs the triangle count and the box only: the welded counts and the wires are for a reviewer
        counts = np.empty(len(obj.data.polygons), dtype=np.int32)
        obj.data.polygons.foreach_get('loop_total', counts)
        metrics['faces'] += len(counts)
        metrics['triangles'] += int((counts - 2).sum())
        metrics['hasUV'] = metrics['hasUV'] or bool(obj.data.uv_layers)
        metrics['materials'] += len(obj.data.materials)
        all_points += [obj.matrix_world @ mathutils.Vector(corner) for corner in obj.bound_box]
        continue
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # glTF splits vertices at every hard normal and UV seam; what is whole is counted on the welded surface
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size_hint(obj) * 1e-6)
    bm.verts.index_update()
    metrics['vertices'] += len(bm.verts)
    metrics['faces'] += len(bm.faces)
    metrics['triangles'] += sum(len(f.verts) - 2 for f in bm.faces)
    metrics['quads'] += sum(1 for f in bm.faces if len(f.verts) == 4)
    for edge in bm.edges:
        count = len(edge.link_faces)
        if count == 1:
            metrics['boundaryEdges'] += 1
        elif count > 2 or count == 0:
            metrics['nonManifoldEdges'] += 1
    seen = set()
    for vert in bm.verts:
        if vert.index in seen:
            continue
        metrics['parts'] += 1
        stack = [vert]
        seen.add(vert.index)
        while stack:
            current = stack.pop()
            for edge in current.link_edges:
                other = edge.other_vert(current)
                if other.index not in seen:
                    seen.add(other.index)
                    stack.append(other)
    bm.free()
    metrics['hasUV'] = metrics['hasUV'] or bool(obj.data.uv_layers)
    metrics['materials'] += len(obj.data.materials)
    all_points += [obj.matrix_world @ mathutils.Vector(corner) for corner in obj.bound_box]
if viewer_only:
    metrics = dict(faces=metrics['faces'], triangles=metrics['triangles'], hasUV=metrics['hasUV'], materials=metrics['materials'], viewerOnly=True)
else:
    metrics['quadShare'] = round(metrics['quads'] / max(metrics['faces'], 1), 4)
    metrics['watertight'] = metrics['boundaryEdges'] == 0 and metrics['nonManifoldEdges'] == 0
low = mathutils.Vector(tuple(min(p[i] for p in all_points) for i in range(3)))
high = mathutils.Vector(tuple(max(p[i] for p in all_points) for i in range(3)))
size = high - low
center = (low + high) / 2
metrics['size'] = [round(value, 4) for value in size]
if not viewer_only:
    # Use actual world-space mesh vertices rather than an assumed head/foot width.
    coordinates = []
    for obj in meshes:
        points = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
        obj.data.vertices.foreach_get('co', points)
        transform = np.asarray(obj.matrix_world, dtype=np.float64)
        coordinates.append(points.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3])
    bounds = extremity_bounds(np.concatenate(coordinates))
    metrics['anatomyViews'] = {name: {'available': value is not None,
                                      **({'vertices': value['vertices']} if value else {'reason': 'Mesh region could not be isolated'})}
                               for name, value in bounds.items()}


# ---- The light copy -----------------------------------------------------------------------------------------------------------
triangles = metrics['triangles']
limit = args.get('viewerFaces', 1500000)
if triangles > limit:
    say('Making the light copy', 1, 4)
    for obj in meshes:
        modifier = obj.modifiers.new('light', 'DECIMATE')
        modifier.ratio = limit / triangles
    bpy.ops.export_scene.gltf(filepath=f'{OUT}/decimated.glb', export_format='GLB', export_apply=True, export_yup=True)
    for obj in meshes:
        obj.modifiers.remove(obj.modifiers['light'])

# ---- The UV layout ------------------------------------------------------------------------------------------------------------
uv_file = None
if metrics['hasUV'] and metrics['faces'] <= 400000 and not viewer_only:
    edges = set()
    # the layout of the biggest map, the body's: eyes, teeth and lashes each have a small map of their own, and drawn over it they read as a spiderweb
    sizes = {}
    for obj in meshes:
        if obj.data.uv_layers.active:
            for poly in obj.data.polygons:
                sizes[obj.name, poly.material_index] = sizes.get((obj.name, poly.material_index), 0) + 1
    biggest = max(sizes, key=sizes.get) if sizes else None
    for obj in meshes:
        uv = obj.data.uv_layers.active.data if obj.data.uv_layers.active else None
        if not uv:
            continue
        for poly in obj.data.polygons:
            if (obj.name, poly.material_index) != biggest:
                continue
            loops = list(poly.loop_indices)
            for a, b in zip(loops, loops[1:] + loops[:1]):
                first, second = uv[a].uv, uv[b].uv
                edges.add((round(first.x, 4), round(first.y, 4), round(second.x, 4), round(second.y, 4)))
    uv_file = f'{OUT}/uv.json'
    json.dump({'edges': list(edges)}, open(uv_file, 'w'))

# ---- The stage ----------------------------------------------------------------------------------------------------------------
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = int(args.get('samples', 16))
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.render.use_persistent_data = True
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 92
scene.view_settings.view_transform = 'Standard'
device = configure(scene)
metrics['renderDevice'] = device['backend']
metrics['renderDevices'] = device['devices']

world = bpy.data.worlds.new('world')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (0.32, 0.32, 0.34, 1)
world.node_tree.nodes['Background'].inputs[1].default_value = 1.0
scene.world = world
reach = max(size) or 1
suns = []
for rotation, energy in (((math.radians(50), 0, math.radians(30)), 3.0), ((math.radians(70), 0, math.radians(200)), 1.2)):
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = energy
    sun.rotation_euler = rotation
    scene.collection.objects.link(sun)
    suns.append(sun)

# A sole faces away from the overhead lights. Enable this only for underside
# inspection so the sole's shape is visible without changing other views.
sole_fill = bpy.data.objects.new('sole inspection fill', bpy.data.lights.new('sole inspection fill', 'SUN'))
sole_fill.data.energy = 2.0
sole_fill.rotation_euler = (math.radians(155), math.radians(-15), math.radians(20))
sole_fill.hide_render = True
scene.collection.objects.link(sole_fill)

hand_fill = bpy.data.objects.new('hand inspection fill', bpy.data.lights.new('hand inspection fill', 'SUN'))
hand_fill.data.energy = 1.5
hand_fill.data.use_shadow = False
hand_fill.hide_render = True
scene.collection.objects.link(hand_fill)

clay = bpy.data.materials.new('clay')
clay.use_nodes = True
principled = clay.node_tree.nodes['Principled BSDF']
principled.inputs['Base Color'].default_value = (0.6, 0.58, 0.55, 1)
principled.inputs['Roughness'].default_value = 0.6
# Keep authored solid-color materials as well as image textures. Only meshes
# without any assigned material need the clay fallback.
for obj in meshes:
    if not any(obj.data.materials):
        obj.data.materials.clear()
        obj.data.materials.append(clay)

camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera


def shoot(azimuth, target, scale, path):
    """A view from `azimuth` degrees around the figure, looking at `target`; 0 is the front (glTF's +Z, Blender's -Y)."""
    angle = math.radians(azimuth)
    direction = mathutils.Vector((math.sin(angle), -math.cos(angle), 0))
    camera.location = target + direction * (reach * 3)
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = scale
    camera.data.clip_end = reach * 10
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return path


render_started = time.perf_counter()
AROUND = ((0, 'front'), (45, 'front-right'), (90, 'right'), (180, 'back'), (270, 'left'), (315, 'front-left'))
if viewer_only:
    # one lit three-quarter picture: a thumbnail for lists and covers
    say('Rendering the picture', 1, 2)
    picture = shoot(45, center, reach * 1.08, f'{OUT}/lit_front-right.jpg')
    json.dump({'lit': [picture], 'metrics': metrics}, open(f'{OUT}/views.json', 'w'))
    sys.exit(0)
total = len(AROUND) * 2 + 4 + sum(4 if name.startswith('foot') else 2 for name, value in bounds.items() if value)
done = 0
lit, wire, head = [], [], []
for azimuth, name in AROUND:
    done += 1
    say('Rendering the views', done, total)
    lit.append(shoot(azimuth, center, reach * 1.08, f'{OUT}/lit_{name}.jpg'))
    if args.get('frontOnly'):
        json.dump({'lit': lit, 'metrics': metrics}, open(f'{OUT}/views.json', 'w'))
        sys.exit(0)

# The head: the top of the tallest part of the figure, as tall as a head is on a person, one eighth (a stylized one more)
height = size[2]
head_center = mathutils.Vector((center[0], center[1], high[2] - height * 0.09))
for azimuth, name in ((0, 'front'), (90, 'right'), (180, 'back'), (315, 'front-left')):
    done += 1
    say('Rendering the head', done, total)
    head.append(shoot(azimuth, head_center, height * 0.24, f'{OUT}/head_{name}.jpg'))

head_albedo = []
if args.get('headAlbedoComparison'):
    changed = []
    try:
        for material in bpy.data.materials:
            if not material.use_nodes or not material.node_tree:
                continue
            nodes, links = material.node_tree.nodes, material.node_tree.links
            output = next((node for node in nodes if node.type == 'OUTPUT_MATERIAL' and node.is_active_output), None)
            shader = next((node for node in nodes if node.type == 'BSDF_PRINCIPLED'), None)
            if output is None or shader is None:
                continue
            surface = output.inputs['Surface']
            previous = surface.links[0].from_socket if surface.is_linked else None
            emission = nodes.new('ShaderNodeEmission')
            color = shader.inputs['Base Color']
            if color.is_linked:
                links.new(color.links[0].from_socket, emission.inputs['Color'])
            else:
                emission.inputs['Color'].default_value = color.default_value
            links.new(emission.outputs['Emission'], surface)
            changed.append((material.node_tree, output, emission, previous))
        if not changed:
            raise ValueError('Head albedo inspection requires a node-based Principled material')
        for azimuth, name in ((0, 'front'), (90, 'right'), (180, 'back'), (315, 'front-left')):
            head_albedo.append(shoot(azimuth, head_center, height * .24, f'{OUT}/head_albedo_{name}.jpg'))
    finally:
        for tree, output, emission, previous in changed:
            tree.nodes.remove(emission)
            if previous:
                tree.links.new(previous, output.inputs['Surface'])

# Close-ups use the projected bounds in each camera direction, so a long foot
# cannot be cropped by a width chosen for a head. The underside is rendered too.
anatomy = {}
anatomy_cameras = {}
def closeup(direction, lower, upper, path, depth_margin=None):
    target = (lower + upper) / 2
    direction = mathutils.Vector(direction).normalized()
    rotation = (-direction).to_track_quat('-Z', 'Y')
    basis = rotation.to_matrix()
    corners = [mathutils.Vector((x, y, z)) for x in (lower.x, upper.x) for y in (lower.y, upper.y) for z in (lower.z, upper.z)]
    projected = [basis.transposed() @ (point - target) for point in corners]
    width = max(point.x for point in projected) - min(point.x for point in projected)
    height = max(point.y for point in projected) - min(point.y for point in projected)
    camera.location = target + direction * reach * 3
    camera.rotation_euler = rotation.to_euler()
    camera.data.ortho_scale = max(width, height) * 1.2
    camera.data.clip_end = reach * (3 + depth_margin) if depth_margin is not None else reach * 10
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    camera_info = {'center': list(target), 'right': list(basis.col[0]), 'up': list(basis.col[1]),
                   'scale': float(camera.data.ortho_scale), 'width': int(scene.render.resolution_x), 'height': int(scene.render.resolution_y)}
    return path, camera_info

hand_rig = next((obj for obj in scene.objects if obj.type == 'ARMATURE'), None)
for name, value in bounds.items():
    if not value:
        continue
    low_part, high_part = mathutils.Vector(value['low']), mathutils.Vector(value['high'])
    if name.startswith('foot'):
        directions = [('front', (0, -1, 0)), ('profile', (1 if name.endswith('Left') else -1, 0, 0)),
                      ('oblique', (1 if name.endswith('Left') else -1, -1, .35)), ('sole', (0, 0, -1))]
    else:
        side = 'Left' if name.endswith('Left') else 'Right'
        surface = hand_surface_directions(hand_rig, side)
        directions = [('front', surface[0]), ('back', surface[1])] if surface else [('front', (0, -1, 0)), ('back', (0, 1, 0))]
    anatomy[name] = []
    shadow_state = [sun.data.use_shadow for sun in suns]
    try:
        if name.startswith('handDetail'):
            for sun in suns:
                sun.data.use_shadow = False
        for label, direction in directions:
            done += 1
            say(f'Rendering {name} {label}', done, total)
            sole_fill.hide_render = label != 'sole'
            if name.startswith('handDetail'):
                hand_fill.rotation_euler = (-mathutils.Vector(direction).normalized()).to_track_quat('-Z', 'Y').to_euler()
                hand_fill.hide_render = False
            picture, camera_info = closeup(direction, low_part, high_part, f'{OUT}/{name}_{label}.jpg')
            anatomy[name].append(picture)
            if name.startswith('handDetail') and label == 'front':
                camera_info['surface'] = 'palm' if surface else 'world-front'
                anatomy_cameras[name] = camera_info
    finally:
        sole_fill.hide_render = True
        hand_fill.hide_render = True
        for sun, original in zip(suns, shadow_state):
            sun.data.use_shadow = original
metrics['handInspectionCastShadows'] = False

# Rest-bone lines are overlaid only in the inspection image. They describe
# forearm and palm directions, not a proven elbow hinge axis.
arm_evidence = {}
rig = next((obj for obj in scene.objects if obj.type == 'ARMATURE'), None)
for side in ('Left', 'Right'):
    points = arm_landmarks(rig, side)
    if not points:
        continue
    lower, upper = arm_bounds(points, reach * .035)
    pictures = []
    for label, direction in (('front', (0, -1, 0)), ('top', (0, 0, 1))):
        path, _ = closeup(direction, lower, upper, f'{OUT}/arm{side}_{label}.jpg')
        pictures.append({'file': path, 'name': label, 'points': arm_projected(scene, camera, points)})
    arm_evidence[f'arm{side}'] = pictures

articulated_arms = {}
if args.get('armPoses') and rig:
    shadow_state = [sun.data.use_shadow for sun in suns]
    area_metrics = {}
    body_for_arms = max(meshes, key=lambda obj: len(obj.data.vertices))
    try:
        for sun in suns:
            sun.data.use_shadow = False
        for side in ('Left', 'Right'):
            rest = arm_landmarks(rig, side)
            if not rest:
                continue
            reference = elbow_reference(body_for_arms, side)
            area_metrics[side] = {}
            pictures = []
            for case, title in ARM_CASES:
                apply_arm_pose(rig, side, case)
                area_metrics[side][case] = elbow_area(body_for_arms, reference)
                posed = posed_landmarks(rig, side)
                rest_axes = {'forearmStart': posed['elbow'], 'forearmEnd': posed['elbow'] + .35 * (rest['wrist'] - rest['elbow']),
                             'fingerStart': posed['wrist'], 'fingerEnd': posed['wrist'] + .35 * (rest['middle'] - rest['wrist']),
                             'palmStart': posed['index'], 'palmEnd': posed['index'] + .35 * (rest['pinky'] - rest['index'])}
                framing = {**posed, **rest_axes}
                lower, upper = arm_bounds(framing, reach * .035)
                views = (('oblique', (.95 if side == 'Left' else -.95, -.25, .4)), ('top', (0, 0, 1))) if case == 'elbow' else (('front', (0, -1, 0)), ('top', (0, 0, 1)))
                for view, direction in views:
                    say(f'Rendering {side} {title} {view}')
                    path, _ = closeup(direction, lower, upper, f'{OUT}/armPose{side}_{case}_{view}.jpg',
                                      depth_margin=.16 if view == 'top' else None)
                    pictures.append({'file': path, 'name': f'{title} {view}',
                                     'points': arm_projected(scene, camera, posed),
                                     'restPoints': arm_projected(scene, camera, rest_axes)})
            articulated_arms[f'armPose{side}'] = pictures
    finally:
        for bone in rig.pose.bones:
            bone.matrix_basis = mathutils.Matrix.Identity(4)
        bpy.context.view_layer.update()
        for sun, original in zip(suns, shadow_state):
            sun.data.use_shadow = original
    metrics['armPoseInspection'] = {'cases': [title for _, title in ARM_CASES], 'views': 'elbow: oblique/top; other poses: front/top',
                                    'castShadows': False, 'axes': 'posed landmarks and scaled rest directions anchored at posed joints',
                                    'elbowFaceAreaRatios': area_metrics}

# Inspect the actual exported morph targets before the wire pass replaces the
# materials. A single render is reused when multiple sheets need a reference.
face_details = {}
shape_overview = []
shape_sets = [obj.data.shape_keys.key_blocks for obj in meshes if obj.data.shape_keys]
available = {block.name for blocks in shape_sets for block in blocks}


def inspection_values(values):
    """Apply the same jaw correctives used by the exported facial channels."""
    result = dict(values)
    jaw = float(result.get('jawOpen', 0.))
    for center in (.25, .5, .75):
        result[f'__dentalJaw_{round(center * 100):02d}'] = max(0., 1. - abs(jaw - center) / .25)
    for name in (*TONGUE_NAMES, 'tongueOut'):
        weight = float(result.get(name, 0.))
        for center in (.25, .5, .75, 1.):
            result[f'__tongueJaw_{name}_{round(center * 100):03d}'] = weight * max(0., 1. - abs(jaw - center) / .25)
    result.update(gaze_weights(result))
    return result


required = {'jawOpen', 'mouthClose', 'eyeBlinkLeft', 'eyeBlinkRight', 'tongueOut'}
if required.issubset(available):
    expressions = {
        'neutral': {},
        'jawOpen': {'jawOpen': 1.0},
        'jawOpen + mouthClose': {'jawOpen': 1.0, 'mouthClose': 1.0},
        'eyeBlinkLeft': {'eyeBlinkLeft': 1.0},
        'eyeBlinkRight': {'eyeBlinkRight': 1.0},
        'tongueOut': {'tongueOut': 1.0},
    }
    rendered = {}
    angles = ((-60, '-60'), (0, 'front'), (60, '+60'))
    for index, (label, values) in enumerate(expressions.items()):
        values = inspection_values(values)
        for blocks in shape_sets:
            for block in blocks:
                block.value = values.get(block.name, 0.0)
        bpy.context.view_layer.update()
        rendered[label] = []
        for azimuth, view in angles:
            say(f'Rendering face {label} {view}', index * len(angles) + len(rendered[label]), len(expressions) * len(angles))
            path = f'{OUT}/face_{index}_{view}.jpg'
            rendered[label].append({'file': shoot(azimuth, head_center, height * .24, path), 'name': f'{label} {view}'})
    for role, names in {
        'faceDetailJaw': ('neutral', 'jawOpen', 'jawOpen + mouthClose'),
        'faceDetailEyes': ('neutral', 'eyeBlinkLeft', 'eyeBlinkRight'),
        'faceDetailMouth': ('neutral', 'jawOpen + mouthClose', 'tongueOut'),
    }.items():
        face_details[role] = [picture for name in names for picture in rendered[name]]
    gaze_names = {'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookInRight', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight'}
    if gaze_names.issubset(available):
        gaze = {
            'neutral': {},
            'look left': {'eyeLookOutLeft': 1., 'eyeLookInRight': 1.},
            'look right': {'eyeLookInLeft': 1., 'eyeLookOutRight': 1.},
            'look up': {'eyeLookUpLeft': 1., 'eyeLookUpRight': 1.},
            'partial left + up': {'eyeLookOutLeft': .63, 'eyeLookInRight': .63, 'eyeLookUpLeft': .88, 'eyeLookUpRight': .88},
            'half blink + look left': {'eyeLookOutLeft': 1., 'eyeLookInRight': 1., 'eyeBlinkLeft': .5, 'eyeBlinkRight': .5},
            'half blink + look up': {'eyeLookUpLeft': 1., 'eyeLookUpRight': 1., 'eyeBlinkLeft': .5, 'eyeBlinkRight': .5},
        }
        eye_center = head_center + mathutils.Vector((0, 0, height * .026))
        face_details['faceGazeDetail'] = []
        for index, (label, values) in enumerate(gaze.items()):
            values = inspection_values(values)
            for blocks in shape_sets:
                for block in blocks:
                    block.value = values.get(block.name, 0.)
            bpy.context.view_layer.update()
            for azimuth, view in ((-45, 'left oblique'), (0, 'front'), (45, 'right oblique')):
                say(f'Rendering eye {label} {view}', index * 3 + len(face_details['faceGazeDetail']) % 3, len(gaze) * 3)
                path = f'{OUT}/face_gaze_{index}_{view}.jpg'
                face_details['faceGazeDetail'].append({'file': shoot(azimuth, eye_center, height * .10, path), 'name': f'{label} {view}'})
    # Cast shadows can resemble surface cracks. Keep the ordinary head sheet
    # unchanged and provide a separate neutral comparison without them.
    for blocks in shape_sets:
        for block in blocks:
            block.value = 0.0
    bpy.context.view_layer.update()
    shadow_state = [sun.data.use_shadow for sun in suns]
    face_details['faceSurface'] = []
    try:
        for sun in suns:
            sun.data.use_shadow = False
        for azimuth, view in ((0, 'front'), (90, 'profile'), (45, 'oblique')):
            say(f'Rendering neutral surface {view}', len(face_details['faceSurface']), 3)
            path = f'{OUT}/face_surface_{view}.jpg'
            face_details['faceSurface'].append({'file': shoot(azimuth, head_center, height * .24, path), 'name': f'neutral {view}'})
    finally:
        for sun, original in zip(suns, shadow_state):
            sun.data.use_shadow = original
    dental_names = {'mouthUpperUpLeft', 'mouthUpperUpRight', 'mouthSmileLeft', 'mouthSmileRight'}
    if dental_names.issubset(available):
        dental = {
            'jaw 0.3': {'jawOpen': .3},
            'speech close': {'jawOpen': .3, 'mouthClose': .15},
            'upper lip': {'jawOpen': .3, 'mouthUpperUpLeft': 1., 'mouthUpperUpRight': 1.},
            'smile': {'jawOpen': .3, 'mouthUpperUpLeft': .5, 'mouthUpperUpRight': .5,
                      'mouthSmileLeft': .75, 'mouthSmileRight': .75},
        }
        dental_center = head_center - mathutils.Vector((0, 0, height * .015))
        face_details['faceDental'] = []
        face_details['faceDentalEven'] = []
        scene.render.resolution_x = scene.render.resolution_y = 768
        for index, (label, values) in enumerate(dental.items()):
            values = inspection_values(values)
            for blocks in shape_sets:
                for block in blocks:
                    block.value = values.get(block.name, 0.0)
            bpy.context.view_layer.update()
            for azimuth, view in angles:
                say(f'Rendering dental {label} {view}', len(face_details['faceDental']), len(dental) * len(angles))
                path = f'{OUT}/face_dental_{index}_{view}.jpg'
                face_details['faceDental'].append({'file': shoot(azimuth, dental_center, height * .14, path), 'name': f'{label} {view}'})
            shadow_state = [sun.data.use_shadow for sun in suns]
            try:
                for sun in suns:
                    sun.data.use_shadow = False
                path = f'{OUT}/face_dental_even_{index}.jpg'
                face_details['faceDentalEven'].append({'file': shoot(0, dental_center, height * .14, path),
                                                      'name': f'{label} even light'})
            finally:
                for sun, original in zip(suns, shadow_state):
                    sun.data.use_shadow = original
        scene.render.resolution_x = scene.render.resolution_y = 512
        metrics['faceDentalPoses'] = dental
        metrics['oralInspectionCastShadows'] = False
    # Render the full overview at a smaller size on the same device. Reuse
    # the front-facing details for shapes already rendered above.
    names = list(dict.fromkeys(block.name for blocks in shape_sets for block in blocks
                               if block.name != 'Basis' and not block.name.startswith('__')
                               and block.name not in TONGUE_NAMES))
    shape_overview.append({'file': rendered['neutral'][1]['file'], 'name': 'neutral'})
    scene.render.resolution_x = scene.render.resolution_y = 256
    for index, name in enumerate(names):
        label = 'jawOpen + mouthClose' if name == 'mouthClose' else name
        if label in rendered:
            picture = rendered[label][1]['file']
        else:
            for blocks in shape_sets:
                for block in blocks:
                    block.value = 1.0 if block.name == name else 0.0
            bpy.context.view_layer.update()
            say(f'Rendering shape {name}', index, len(names))
            picture = shoot(0, head_center, height * .24, f'{OUT}/shape_{index}.jpg')
        shape_overview.append({'file': picture, 'name': label})
    scene.render.resolution_x = scene.render.resolution_y = 512
    for blocks in shape_sets:
        for block in blocks:
            block.value = 0.0
    bpy.context.view_layer.update()
    metrics['faceInspection'] = {'source': 'exported GLB morph targets', 'device': device['backend'],
                                 'expressions': list(expressions), 'angles': [-60, 0, 60],
                                 'overviewShapes': len(names)}

# The wires, as real edges (a triangulating shader would draw every quad's diagonal)
if metrics['faces'] <= args.get('wireLimit', 250000):
    node_group = bpy.data.node_groups.new('wire', 'GeometryNodeTree')
    node_group.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    node_group.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes, links = node_group.nodes, node_group.links
    start, finish = nodes.new('NodeGroupInput'), nodes.new('NodeGroupOutput')
    to_curve = nodes.new('GeometryNodeMeshToCurve')
    profile = nodes.new('GeometryNodeCurvePrimitiveCircle')
    profile.inputs['Resolution'].default_value = 3
    profile.inputs['Radius'].default_value = reach * 0.0007
    to_mesh = nodes.new('GeometryNodeCurveToMesh')
    material_set = nodes.new('GeometryNodeSetMaterial')
    black = bpy.data.materials.new('black')
    black.use_nodes = True
    black.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.01, 0.01, 0.015, 1)
    material_set.inputs['Material'].default_value = black
    join = nodes.new('GeometryNodeJoinGeometry')
    links.new(start.outputs[0], to_curve.inputs['Mesh'])
    links.new(to_curve.outputs[0], to_mesh.inputs['Curve'])
    links.new(profile.outputs[0], to_mesh.inputs['Profile Curve'])
    links.new(to_mesh.outputs[0], material_set.inputs['Geometry'])
    links.new(material_set.outputs[0], join.inputs[0])
    links.new(start.outputs[0], join.inputs[0])
    links.new(join.outputs[0], finish.inputs[0])
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(clay)
        obj.modifiers.new('wire', 'NODES').node_group = node_group
    for azimuth, name in AROUND:
        done += 1
        say('Rendering the wires', done, total)
        wire.append(shoot(azimuth, center, reach * 1.08, f'{OUT}/wire_{name}.jpg'))

metrics['renderSeconds'] = round(time.perf_counter() - render_started, 3)
json.dump({'lit': lit, 'head': head, 'headAlbedo': head_albedo, 'wire': wire, 'anatomy': anatomy, 'anatomyCameras': anatomy_cameras, 'armEvidence': arm_evidence, 'armPoseEvidence': articulated_arms,
           'faceDetails': face_details, 'shapeOverview': shape_overview, 'uv': uv_file, 'metrics': metrics}, open(f'{OUT}/views.json', 'w'))
