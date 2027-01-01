"""Build a conservative, rigged MPFB template from a generated body sculpt."""
import importlib
import hashlib
import json
import os
import subprocess
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anatomy.mapping import smooth_displacements, uniform_alignment
from anatomy.body_fit import calibrated_macros, local_arm_fit, protected_sections, reference_arm_thickness
from anatomy.rig_pose import pose_arms_to_target
from anatomy.subdivide import prepare_hero_mesh
from anatomy.helper_garments import fit_helper_garments
from anatomy.helpers import transport_tights
from anatomy.face_field import deform as deform_face, prevent_inversion
from anatomy.neck_geometry import apply as fit_neck_art_direction, settings as neck_settings, translate_face_targets
import body as body_measure
from uv_quality import raster_coverage, validity

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
out = args['out']
started = time.monotonic()
print('@@' + json.dumps({'stage': 'Reading the sculpt', 'value': 0, 'max': 4}), flush=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
sources = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
if not sources:
    raise RuntimeError('The generated sculpt contains no mesh')
vertices, faces = [], []
for obj in sources:
    offset = len(vertices)
    vertices.extend(tuple(obj.matrix_world @ vertex.co) for vertex in obj.data.vertices)
    faces.extend(tuple(offset + index for index in polygon.vertices) for polygon in obj.data.polygons)
vertices = np.asarray(vertices, dtype=np.float64)
if not len(faces) or not np.isfinite(vertices).all():
    raise RuntimeError('The generated sculpt has no finite surface')
tree = BVHTree.FromPolygons([Vector(p) for p in vertices], faces)
low, high = vertices.min(axis=0), vertices.max(axis=0)
marks = body_measure.measure(vertices)
if args.get('refine'):
    arm_level = (marks['arm_height'] - low[2]) / max(high[2] - low[2], 1e-9)
    if not .74 <= arm_level <= .88:
        raise RuntimeError(f'Anatomy recovery currently requires a T-pose; measured arm height is {arm_level:.3f} of body height')
for obj in list(bpy.context.scene.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

repos = bpy.context.preferences.extensions.repos
repo = repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
repo.enabled = True
bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
macros = services.TargetService.get_default_macro_info_dict()
macros['gender'] = 0.0
macro_metrics = {'used': False}
if args.get('refine'):
    macros, macro_metrics = calibrated_macros(services, vertices, faces, (low, high), macros)
human = services.HumanService.create_human(macro_detail_dict=macros)
human.name = 'Person'
services.TargetService.bake_targets(human)
coords = np.asarray([vertex.co[:] for vertex in human.data.vertices], dtype=np.float64)

body_group = human.vertex_groups['body'].index
body_ids = [v.index for v in human.data.vertices if any(g.group == body_group and g.weight > 0 for g in v.groups)]
if not body_ids:
    raise RuntimeError('The MPFB template has no visible body vertices')
template_bounds = (coords[body_ids].min(axis=0), coords[body_ids].max(axis=0))
alignment_scale = float((high[2] - low[2]) / (template_bounds[1][2] - template_bounds[0][2]))
print('@@' + json.dumps({'stage': 'Fitting the body template', 'value': 1, 'max': 4}), flush=True)
placed = uniform_alignment(coords, (low, high), template_bounds)
for vertex, location in zip(human.data.vertices, placed):
    vertex.co = location
human.data.update()
rig = services.HumanService.add_builtin_rig(human, 'mixamo')
if rig is None or len(rig.data.bones) != 52:
    raise RuntimeError('MPFB did not create the 52-bone Mixamo rig')
shoulder_z = (rig.data.bones['mixamorig:LeftArm'].head_local.z + rig.data.bones['mixamorig:RightArm'].head_local.z) / 2
reach = max(marks['elbow_reach'] - marks['shoulder_reach'], (high[2] - low[2]) * .01)
rise = marks['arm_height'] - shoulder_z
pose_arms_to_target(human, rig, {'Left': (reach, 0, rise), 'Right': (-reach, 0, rise)})
neck_values = neck_settings(args)
neck_art_direction = {'kind': 'artDirection', 'used': False, **neck_values}
if args.get('refine') and any(neck_values.values()):
    neck_art_direction = {**fit_neck_art_direction(human, rig, float(high[2] - low[2]),
                                                   shorten=neck_values['neckShorten'], width=neck_values['neckWidthReduction'],
                                                   depth=neck_values['neckDepthReduction']), 'used': True}
head_shift = neck_art_direction['neckShorten'] * neck_art_direction.get('originalJointSpan', 0.)
face_neck_base = float(marks['neck_base']) - head_shift
if args.get('refine'):
    before = np.asarray([v.co[:] for v in human.data.vertices], dtype=np.float64)
    human.data.calc_loop_triangles()
    triangles = np.asarray([t.vertices[:] for t in human.data.loop_triangles], dtype=np.int64)
    triangles = triangles[np.isin(triangles, body_ids).all(axis=1)]
    visible = before[body_ids]
    body_bounds = (visible.min(axis=0), visible.max(axis=0))
    center = (body_bounds[0][0] + body_bounds[1][0]) / 2
    section_reach = macro_metrics['armSectionOffsetHeight'] * (body_bounds[1][2] - body_bounds[0][2])
    cuts = {'Left': center + section_reach, 'Right': center - section_reach}
    measured = protected_sections(before, triangles, body_bounds, cuts)
    arm_weights = {}
    arm_bones = {}
    section_positions = {}
    visible_set = set(body_ids)
    for side in ('Left', 'Right'):
        bone = rig.data.bones[f'mixamorig:{side}Arm']
        group = human.vertex_groups.get(bone.name)
        if group is None:
            raise RuntimeError(f'Authored {side} upper-arm weights are missing')
        arm_weights[side] = np.asarray([sum(g.weight for g in v.groups if g.group == group.index) if v.index in visible_set else 0. for v in human.data.vertices])
        arm_bones[side] = (bone.head_local[:], bone.tail_local[:])
        span = bone.tail_local.x - bone.head_local.x
        section_positions[side] = (cuts[side] - bone.head_local.x) / span if abs(span) > 1e-9 else -1.
    front_measure = None
    front_error = None
    try:
        front = args.get('front')
        if not front or not os.path.isfile(front):
            raise ValueError('Registered front alpha is unavailable')
        image = bpy.data.images.load(front, check_existing=False)
        try:
            pixels = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            alpha = np.flipud(pixels.reshape(image.size[1], image.size[0], 4)[:, :, 3])
            front_measure = reference_arm_thickness(alpha, macro_metrics['armSectionOffsetHeight'])
        finally:
            bpy.data.images.remove(image)
    except (OSError, RuntimeError, ValueError) as error:
        front_error = str(error)
    # The front silhouette constrains vertical thickness only. It cannot
    # establish arm depth, so retain the authored depth rather than guessing.
    target = {side.lower() + 'UpperArm': [measured[side.lower() + 'UpperArm'][0], front_measure[side] if front_measure else measured[side.lower() + 'UpperArm'][1]] for side in ('Left', 'Right')}
    fitted, changes = local_arm_fit(before, arm_weights, arm_bones, target, measured)
    fitted, safe = prevent_inversion(before, fitted, triangles, high[2] - low[2])
    fitted_sections = protected_sections(fitted, triangles, body_bounds, cuts)
    errors = lambda values: {side: float(np.linalg.norm(np.asarray(values[side.lower() + 'UpperArm']) - np.asarray(target[side.lower() + 'UpperArm']))) for side in ('Left', 'Right')}
    before_errors, after_errors = errors(measured), errors(fitted_sections)
    reliable = front_measure is not None and all(.15 <= position <= .85 for position in section_positions.values()) and all(.88 <= ratio <= 1.12 for side in changes.values() for ratio in side['unclippedRatio'])
    used = reliable and safe > 0 and all(after_errors[side] <= before_errors[side] + 1e-6 for side in before_errors) and sum(after_errors.values()) < sum(before_errors.values())
    if used:
        for vertex, location in zip(human.data.vertices, fitted):
            vertex.co = location
        human.data.update()
    macro_metrics['localArms'] = {'used': used, 'safeAmount': safe, 'before': measured, 'after': fitted_sections,
                                  'beforeErrors': before_errors, 'afterErrors': after_errors, 'sectionPositions': section_positions,
                                  'sectionReliable': reliable, 'frontReference': front_measure, 'frontReferenceError': front_error, 'sides': changes}
# Read calibrated 2D face anchors from the hero, then lift them onto the sculpt.
face_metrics = {'used': False}
reference = args.get('reference')
if not reference or not os.path.isfile(reference):
    raise RuntimeError('Facial fitting requires the concept reference image')
if reference and os.path.isfile(reference):
    try:
        command = ['/opt/venv/bin/python', '/engine/tools/anatomy/face_landmarks.py', reference]
        if args.get('portrait') and args.get('portraitBox'):
            command.extend([args['portrait'], args['portraitBox']])
        read = subprocess.run(command, capture_output=True, text=True, timeout=45, check=True)
        observed = json.loads(read.stdout.strip().splitlines()[-1])
        if observed.get('anchors'):
            def current_center(name):
                group = human.vertex_groups[name]
                found = [v.co[:] for v in human.data.vertices if any(g.group == group.index and g.weight > 0 for g in v.groups)]
                return np.asarray(found, dtype=np.float64).mean(axis=0)
            eye_r, eye_l, mouth = (current_center(name) for name in ('joint-r-eye', 'joint-l-eye', 'joint-mouth'))
            y_top = high[2] - low[2]
            near = [human.data.vertices[i].co for i in body_ids if abs(human.data.vertices[i].co.x - marks['center_x']) < y_top * .02 and face_neck_base + y_top * .06 < human.data.vertices[i].co.z < high[2] - y_top * .04 - head_shift]
            nose = np.asarray(min(near, key=lambda v: v.y)[:], dtype=np.float64)
            chin = mouth.copy()
            chin[2] -= y_top * .045
            anchors = np.asarray([eye_r, eye_l, nose, mouth, chin])
            image_w, image_h = observed['size']
            x0, z0, x1, z1 = observed['box']
            targets = []
            hits = 0
            for i, (u, v) in enumerate(observed['anchors']):
                x = low[0] + (u * image_w - x0) / max(x1 - x0, 1) * (high[0] - low[0])
                z = high[2] - (v * image_h - z0) / max(z1 - z0, 1) * (high[2] - low[2])
                hit, _, _, _ = tree.ray_cast(Vector((x, low[1] - y_top, z)), Vector((0, 1, 0)), y_top * 3)
                if hit is not None:
                    hits += 1
                targets.append([x, hit.y if hit is not None else anchors[i, 1], z])
            targets, _ = translate_face_targets(targets, marks['neck_base'], head_shift)
            targets = targets.tolist()
            if hits >= 3:
                before_face = np.asarray([vertex.co[:] for vertex in human.data.vertices], dtype=np.float64)
                pre_face = human.data.attributes.new('native_pre_face', 'FLOAT_VECTOR', 'POINT')
                pre_face.data.foreach_set('vector', before_face.astype(np.float32).ravel())
                after_face = deform_face(before_face, anchors, targets, y_top, face_neck_base, float(anchors[:, 1].min()))
                human.data.calc_loop_triangles()
                face_triangles = np.asarray([triangle.vertices[:] for triangle in human.data.loop_triangles], dtype=np.int64)
                visible = np.isin(face_triangles, body_ids).all(axis=1)
                after_face, amount = prevent_inversion(before_face, after_face, face_triangles[visible], y_top)
                for vertex, location in zip(human.data.vertices, after_face):
                    vertex.co = location
                human.data.update()
                face_metrics = {'used': True, 'source': observed.get('source', 'hero'), 'controls': len(anchors), 'sculptHits': hits, 'safeAmount': amount,
                                'anchorMedianHeight': float(np.median(np.linalg.norm(np.asarray(targets)[:, [0, 2]] - anchors[:, [0, 2]], axis=1)) / max(y_top, 1e-9)), 'templateControls': anchors.tolist(), 'targetControls': targets}
            else:
                raise RuntimeError(f'Only {hits} facial landmarks intersected the sculpt; at least three are required')
        else:
            raise RuntimeError('The face detector returned no facial landmarks')
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        details = error.stderr.strip().splitlines()[-1] if isinstance(error, subprocess.CalledProcessError) and error.stderr else str(error)
        raise RuntimeError(f'Facial landmark fitting failed: {details}') from error

human['native_alignment_scale'] = alignment_scale
human['native_fit_metadata'] = json.dumps({'version': 1, 'macro': macros, 'fitHeight': float(high[2] - low[2]),
                                          'neckBase': face_neck_base, 'faceLandmarks': face_metrics,
                                          'neckArtDirection': neck_art_direction})

# Only the authored body's surface receives bounded fitting. Hands, feet, face,
# and every helper remain in their anatomically coherent coarse placement.
height = high[2] - low[2]
surface = [v for v in human.data.vertices if any(g.group == body_group and g.weight > 0 for g in v.groups)]
distances = []
indices = np.asarray([vertex.index for vertex in surface], dtype=np.int64)
lookup = np.full(len(human.data.vertices), -1, dtype=np.int64)
lookup[indices] = np.arange(len(indices))
mobility = np.zeros(len(indices), dtype=np.float64)
raw = np.zeros((len(indices), 3), dtype=np.float64)
protected_names = {group.index for group in human.vertex_groups if any(part in group.name for part in ('Hand', 'Foot', 'ToeBase'))}

def smoothstep(low, high, value):
    x = np.clip((value - low) / max(high - low, 1e-12), 0, 1)
    return x * x * (3 - 2 * x)

for i, vertex in enumerate(surface):
    p = vertex.co
    protected = min(sum(group.weight for group in vertex.groups if group.group in protected_names), 1.0)
    neck_weight = 1 - smoothstep(marks['neck_base'] - height * .04, marks['neck_base'], p.z)
    feet_weight = smoothstep(marks['ankle'], marks['ankle'] + height * .04, p.z)
    weight = (1 - protected) * neck_weight * feet_weight
    mobility[i] = weight
    if weight <= 0:
        continue
    nearest, normal, _, distance = tree.find_nearest(p, height * .04)
    if nearest is None:
        continue
    facing = smoothstep(.2, .75, normal.dot(vertex.normal))
    proximity = 1 - smoothstep(height * .015, height * .04, distance)
    weight *= facing * proximity
    if weight <= 0:
        continue
    delta = nearest - p
    along = delta.dot(vertex.normal)
    raw[i] = np.asarray(vertex.normal) * along * .35 * weight
    distances.append(float(distance / max(height, 1e-9)))
# Diffuse the displacement field, never the authored coordinates. The skin-weight
# mask keeps fingers and feet fixed while the falloff prevents an abrupt seam.
edges = np.asarray([[lookup[edge.vertices[0]], lookup[edge.vertices[1]]] for edge in human.data.edges
                    if lookup[edge.vertices[0]] >= 0 and lookup[edge.vertices[1]] >= 0], dtype=np.int64)
field = smooth_displacements(raw, edges, mobility)
before_body = np.asarray([vertex.co[:] for vertex in human.data.vertices], dtype=np.float64)
after_body = before_body.copy()
after_body[indices] += field
human.data.calc_loop_triangles()
body_triangles = np.asarray([triangle.vertices[:] for triangle in human.data.loop_triangles], dtype=np.int64)
visible = np.isin(body_triangles, indices).all(axis=1)
after_body, body_amount = prevent_inversion(before_body, after_body, body_triangles[visible], height)
helper_group = human.vertex_groups.get('helper-tights')
if helper_group is None:
    raise RuntimeError('The MPFB template has no tights helper geometry')
helper_indices = [v.index for v in human.data.vertices if any(g.group == helper_group.index and g.weight > 0 for g in v.groups)]
after_body = transport_tights(before_body, after_body, indices, helper_indices, height)
for vertex, location in zip(human.data.vertices, after_body):
    vertex.co = location
moved = int((np.linalg.norm(after_body[indices] - before_body[indices], axis=1) > height * 1e-9).sum())
human.data.update()
# Report all visible regions, including the areas protected from direct fitting.
region_distances = {'body': [], 'face': [], 'hands': [], 'feet': []}
for vertex in surface:
    p = vertex.co
    x = abs(p.x - marks['center_x'])
    region = 'feet' if p.z < marks['ankle'] + height * .035 else 'face' if p.z > marks['neck_base'] else 'hands' if x > marks['wrist_reach'] - height * .02 else 'body'
    _, _, _, distance = tree.find_nearest(p)
    if distance is not None:
        region_distances[region].append(float(distance / max(height, 1e-9)))
region_errors = {region: {'samples': len(values), 'medianHeight': float(np.median(values)), 'p95Height': float(np.percentile(values, 95))} if values else None
                 for region, values in region_distances.items()}
# Subdivide the body before garment fitting so collision checks see the same
# evaluated surface that will be exported. MHCLO temporarily disables it.
human.data.shade_smooth()
prepare_hero_mesh(human, rig)
# Keep the underlying body and author its material separately from the clothes.
garments, garment_metrics = [], None
if args.get('nativeMaterials'):
    garments, garment_metrics = fit_helper_garments(human, rig, height)
else:
    skin = bpy.data.materials.new('skin')
    skin.diffuse_color = (0.62, 0.43, 0.34, 1.0)
    cloth = bpy.data.materials.new('underwear')
    cloth.diffuse_color = (0.035, 0.035, 0.04, 1.0)
    for material in (skin, cloth):
        material.use_nodes = True
        material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = material.diffuse_color
    human.data.materials.clear()
    human.data.materials.append(skin)
    human.data.materials.append(cloth)
    for polygon in human.data.polygons:
        center = sum((human.data.vertices[index].co for index in polygon.vertices), Vector()) / len(polygon.vertices)
        z = (center.z - low[2]) / max(height, 1e-9)
        if (.69 <= z <= .76 and abs(center.x - marks['center_x']) < marks['shoulder_reach']) or .39 <= z <= .57:
            polygon.material_index = 1
print('@@' + json.dumps({'stage': 'Building the template rig', 'value': 2, 'max': 4}), flush=True)
# Check the actual helper-masked body that will be exported, including UVs.
graph = bpy.context.evaluated_depsgraph_get()
evaluated = human.evaluated_get(graph)
exported = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
try:
    exported.calc_loop_triangles()
    triangles = list(exported.loop_triangles)
    uv_layer = exported.uv_layers.active
    if uv_layer is None:
        uv_metrics = {'accepted': False, 'findings': ['The template has no UV layer']}
    else:
        uv = np.asarray([[uv_layer.data[index].uv[:] for index in triangle.loops] for triangle in triangles], dtype=np.float64)
        xyz = np.asarray([[exported.vertices[index].co[:] for index in triangle.vertices] for triangle in triangles], dtype=np.float64)
        area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
        checked = validity(uv, area)
        covered, overlap = raster_coverage(uv)
        findings = checked['quality']['findings'][:]
        if overlap:
            findings.append(f'{overlap} UV pixels overlap at 2048 resolution')
        uv_metrics = {'accepted': not findings, 'findings': findings, 'nonfinite': checked['uvNonfinite'], 'outside': checked['uvOutside'],
                      'degenerate': checked['uvDegenerate'], 'coveredPixels': covered, 'overlapPixels': overlap, 'resolution': 2048}
finally:
    evaluated.to_mesh_clear()

# The template .blend retains hidden joint helpers for inspection and downstream rig use.
bpy.ops.wm.save_as_mainfile(filepath=f'{out}/template.blend', compress=True)
bpy.ops.object.select_all(action='DESELECT')
human.select_set(True)
rig.select_set(True)
for piece in garments:
    piece.select_set(True)
bpy.context.view_layer.objects.active = human
bpy.ops.export_scene.gltf(filepath=f'{out}/mesh.glb', export_format='GLB', use_selection=True, export_yup=True, export_apply=True, export_skins=True, export_animations=False, export_extras=True)
if args.get('refine'):
    with open(f'{out}/mesh.glb', 'rb') as source:
        human['native_refine_mesh_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()
    bpy.ops.wm.save_as_mainfile(filepath=f'{out}/template.blend', compress=True)
rig.select_set(False)
bpy.ops.wm.obj_export(filepath=f'{out}/quads.obj', export_selected_objects=True, apply_modifiers=True, export_uv=True, export_normals=True, export_materials=False, forward_axis='Y', up_axis='Z')
metrics = {'method': 'mpfb-coarse-bounded-surface', 'templateVertices': len(coords), 'templateFaces': len(human.data.polygons), 'bones': len(rig.data.bones),
           'macroFit': macro_metrics, 'neckArtDirection': neck_art_direction,
           'uvLayers': len(human.data.uv_layers), 'uv': uv_metrics, 'uvScope': 'body material only', 'skinAtlas': {'material': 'AIStudioSkin', 'size': [2048, 2048], 'license': 'CC0'} if garments else None, 'garments': garment_metrics, 'faceLandmarks': face_metrics, 'surfaceVerticesAdjusted': moved, 'tightsHelpersTransported': len(helper_indices), 'bodySafeAmount': body_amount, 'fitMedianHeight': float(np.median(distances)) if distances else None,
           'fitP95Height': float(np.percentile(distances, 95)) if distances else None, 'sourceDistanceByRegion': region_errors, 'seconds': round(time.monotonic() - started, 2),
           'limitations': ['Hands and feet retain template shape; likeness and registration require visual verification.'] + ([] if garments else ['Underwear regions are provisional template materials.'])}
with open(f'{out}/fit.json', 'w') as file:
    json.dump(metrics, file)
