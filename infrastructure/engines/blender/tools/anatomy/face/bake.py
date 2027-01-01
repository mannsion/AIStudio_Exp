"""Bake native MPFB expressions onto an already accepted skinned surface."""
import importlib
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, '/engine')
sys.path.insert(0, '/engine/tools')
from anatomy.face.correspondence import match_surface, require_neutral_defaults, surface_uvs
from anatomy.face.calibration import native_calibration
from anatomy.face.dental import DENTAL_CORRECTIVES
from anatomy.face.tongue import TONGUE_NAMES
from anatomy.face_field import deform as deform_face
from anatomy.mapping import uniform_alignment
import body as body_measure
from soma import validate_deform_skeleton
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
repos = bpy.context.preferences.extensions.repos
repo = repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
repo.enabled = True
bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
face_service = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services.faceservice')
names = list(face_service.ARKIT_FACEUNITS)
if len(names) != 52 or len(set(names)) != 52:
    raise RuntimeError('MPFB must provide exactly 52 unique ARKit target names')
def open_template():
    bpy.ops.wm.open_mainfile(filepath=args['template'])
    rigs = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
    if len(rigs) != 1:
        raise RuntimeError('Native Face template must contain one armature')
    rig = rigs[0]
    skin = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and
            any(slot.material and slot.material.name == 'AIStudioSkin' for slot in obj.material_slots) and
            any(mod.type == 'ARMATURE' and mod.object == rig for mod in obj.modifiers)]
    if len(skin) != 1 or len(skin[0].data.vertices) != 19158:
        raise RuntimeError('Native Face requires the matching indexed MPFB body')
    return rig, skin[0]


source_rig, source = open_template()
calibration = native_calibration(source)
if calibration is None:
    # Older templates predate embedded fit metadata; reproduce their exact
    # default-female alignment from the preserved sculpt and fit controls.
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=args['sculpt'], disable_bone_shape=True)
    sculpt_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not sculpt_objects:
        raise RuntimeError('Legacy Native Face requires the original fitted sculpt')
    sculpt = np.vstack([np.array([obj.matrix_world @ vertex.co for vertex in obj.data.vertices]) for obj in sculpt_objects])
    low, high = sculpt.min(axis=0), sculpt.max(axis=0)
    marks = body_measure.measure(sculpt)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    macros = services.TargetService.get_default_macro_info_dict()
    macros['gender'] = 0.0
    reference = services.HumanService.create_human(macro_detail_dict=macros)
    services.TargetService.bake_targets(reference)
    reference_points = np.array([vertex.co[:] for vertex in reference.data.vertices], dtype=np.float64)
    group = reference.vertex_groups['body'].index
    body_ids = [vertex.index for vertex in reference.data.vertices if any(g.group == group and g.weight > 0 for g in vertex.groups)]
    if not body_ids:
        raise RuntimeError('Default MPFB body has no visible vertices')
    reference_low, reference_high = reference_points[body_ids].min(axis=0), reference_points[body_ids].max(axis=0)
    calibration = {'scale': float((high[2] - low[2]) / (reference_high[2] - reference_low[2])),
                   'aligned': uniform_alignment(reference_points, (low, high), (reference_low, reference_high)),
                   'height': float(high[2] - low[2]), 'neck': float(marks['neck_base']),
                   'landmarks': args.get('faceLandmarks') or {}, 'macro': macros}
    source_rig, source = open_template()
scale, aligned, height, neck = (calibration[key] for key in ('scale', 'aligned', 'height', 'neck'))
if source.data.shape_keys:
    raise RuntimeError('Native Face template already contains shape keys')
services.FaceService.load_targets(source, load_microsoft_visemes=False, load_arkit_faceunits=True)
keys = source.data.shape_keys.key_blocks if source.data.shape_keys else None
missing = [name for name in names if keys is None or keys.get(name) is None]
if missing:
    raise RuntimeError('Missing MPFB Faceunits targets: ' + ', '.join(missing))
basis = np.array([point.co[:] for point in keys['Basis'].data], dtype=np.float64)
landmarks = calibration['landmarks']
if not landmarks.get('used') or len(landmarks.get('templateControls', [])) != 5 or len(landmarks.get('targetControls', [])) != 5:
    raise RuntimeError('Native Face requires the matching anatomy facial fit controls')
controls = np.asarray(landmarks['templateControls'], dtype=np.float64)
targets = np.asarray(landmarks['targetControls'], dtype=np.float64)
amount = float(landmarks.get('safeAmount', 1.0))
neutral_field = deform_face(aligned, controls, targets, height, neck, float(controls[:, 1].min()))
for name in names:
    key = keys[name]
    raw = np.array([point.co[:] for point in key.data], dtype=np.float64) - basis
    delta = raw * scale
    moved = deform_face(aligned + delta, controls, targets, height, neck, float(controls[:, 1].min()))
    delta += amount * ((moved - aligned - delta) - (neutral_field - aligned))
    key.data.foreach_set('co', (basis + delta).astype(np.float32).ravel())
    key.value = 0
source.data.update()
bpy.context.view_layer.update()
graph = bpy.context.evaluated_depsgraph_get()
evaluated = source.evaluated_get(graph)
mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
source_uv = surface_uvs(mesh)
source_points = [source.matrix_world @ vertex.co for vertex in mesh.vertices]
neutral = np.array([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
evaluated.to_mesh_clear()

before = set(bpy.data.objects)
connected_import = import_connected(args['mesh'], required=True)
loaded = [obj for obj in bpy.context.scene.objects if obj not in before]
target_rigs = [obj for obj in loaded if obj.type == 'ARMATURE']
targets = [obj for obj in loaded if obj.type == 'MESH']
if len(target_rigs) != 1 or not targets:
    raise RuntimeError('Native Face input must contain one skinned rig and a body')
body_bones = target_rigs[0].data.bones
skeleton_metrics = validate_deform_skeleton([bone.name for bone in body_bones],
                                           {bone.name: bone.parent.name if bone.parent else None for bone in body_bones})
target = max(targets, key=lambda obj: len(obj.data.vertices))
target_uv = surface_uvs(target.data)
target_points = [target.matrix_world @ vertex.co for vertex in target.data.vertices]
size = max(max(point[axis] for point in source_points) - min(point[axis] for point in source_points) for axis in range(3))
matched = np.asarray(match_surface(source_points, source_uv, target_points, target_uv, max(size * 8e-6, 1e-9)), dtype=np.int64)
if target.data.shape_keys:
    raise RuntimeError('Native Face input already has shape keys')
target.shape_key_add(name='Basis')
target_basis = np.array([vertex.co[:] for vertex in target.data.vertices], dtype=np.float64)
source_to_target = target.matrix_world.inverted().to_3x3() @ source.matrix_world.to_3x3()
transform = np.asarray(source_to_target, dtype=np.float64)
for index, name in enumerate(names):
    keys[name].value = 1
    bpy.context.view_layer.update()
    evaluated = source.evaluated_get(graph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    if len(mesh.vertices) != len(neutral):
        raise RuntimeError(f'Target {name} changed evaluated body topology')
    posed = np.array([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
    evaluated.to_mesh_clear()
    keys[name].value = 0
    delta = (posed[matched] - neutral[matched]) @ transform.T
    if not np.isfinite(delta).all():
        raise RuntimeError(f'Target {name} produced non-finite deltas')
    target_key = target.shape_key_add(name=name, from_mix=False)
    target_key.data.foreach_set('co', (target_basis + delta).astype(np.float32).ravel())
    target_key.value = 0.0
    print('@@' + json.dumps({'stage': 'Baking native face targets', 'value': index + 1, 'max': len(names)}), flush=True)

from anatomy.face.parts import attach_face_parts
part_metrics = attach_face_parts(source, source_rig, target_rigs[0], names, scale,
    '/models/people/hf/nvidia--Audio2Face-3D-v3.0/bs_tongue_Claire.npz')
if args.get('eyeAlbedo'):
    from anatomy.face.eye_material import set_eye_albedo
    eyes = next(obj for obj in part_metrics['objects'] if obj.name == 'NativeEyes')
    set_eye_albedo(eyes, args['eyeAlbedo'])
from anatomy.face.tongue_safety import jaw_correctives, safe_endpoints
teeth = next(obj for obj in part_metrics['objects'] if obj.name == 'NativeTeeth')
tongue = next(obj for obj in part_metrics['objects'] if obj.name == 'NativeTongue')
try:
    amplitudes, envelopes = safe_endpoints(target, teeth, tongue, part_metrics['crownIndices'], TONGUE_NAMES)
except ValueError as error:
    amplitudes = {name: 1. for name in TONGUE_NAMES}
    envelopes = {'available': False, 'reason': str(error)}
part_metrics['metrics']['parts']['NativeTongue']['a2fSafeAmplitudes'] = amplitudes
part_metrics['metrics']['parts']['NativeTongue']['a2fSafeEnvelopes'] = envelopes
part_metrics['metrics']['parts']['NativeTongue']['a2fBasis'] = 'full-source-v1'
part_metrics['metrics']['parts']['NativeTongue']['a2fJawCorrectives'] = jaw_correctives(
    tongue, list(TONGUE_NAMES) + ['tongueOut'])
part_metrics['metrics']['parts']['NativeTongue']['a2fCompositionContract'] = 'native-tongue-jaw-v1'
require_neutral_defaults([tongue], [name for group in
    part_metrics['metrics']['parts']['NativeTongue']['a2fJawCorrectives'].values() for name in group])
require_neutral_defaults([tongue], DENTAL_CORRECTIVES)
require_neutral_defaults([target] + part_metrics['objects'], names)
for role, extra in (('NativeTeeth', DENTAL_CORRECTIVES), ('NativeTongue', TONGUE_NAMES)):
    matches = [obj for obj in part_metrics['objects'] if obj.name == role]
    if len(matches) != 1:
        raise RuntimeError(f'Native Face requires exactly one {role} object')
    require_neutral_defaults(matches, extra)
for obj in list(bpy.context.scene.objects):
    if obj not in loaded and obj not in part_metrics['objects']:
        bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.object.select_all(action='DESELECT')
for obj in loaded + part_metrics['objects']:
    obj.select_set(True)
bpy.context.view_layer.objects.active = target_rigs[0]
bpy.ops.export_scene.gltf(filepath=f"{args['out']}/mesh.glb", export_format='GLB', export_yup=True,
                          use_selection=True, export_animations=False, export_skins=True, export_all_influences=False,
                          export_morph=True, export_morph_normal=True, export_extras=True)
with open(f"{args['out']}/native-face.json", 'w') as handle:
    json.dump({'shapes': len(names), 'targetNames': names, 'alignmentScale': scale,
               'skeleton': skeleton_metrics, 'shoulderRecipe': target_rigs[0].get('aistudio_shoulder_recipe'),
               'mappedBodyVertices': len(matched), 'connectedImport': connected_import, 'parts': part_metrics['metrics']}, handle)
