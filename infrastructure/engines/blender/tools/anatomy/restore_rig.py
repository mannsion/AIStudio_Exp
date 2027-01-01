"""Restore an authored rig to the same textured surface by position and UV correspondence."""
import json
import hashlib
import math
import os
import sys
from collections import Counter, defaultdict

import bpy
from mathutils import Vector

sys.path.insert(0, '/engine')
sys.path.insert(0, os.path.dirname(__file__))
from soma import MIXAMO, bone_key
from gltf_import import import_connected
from neck_weights import neck_falloff, smooth_neck_weights
from hip_weights import repair as repair_hip_weights
from garment_weights import transfer as transfer_garment_weights
from twist_rig import add_twist_helpers
from shoulder_recipe import RECIPE_ID, RECIPE_PROPERTY
from weight_source import protected_weights, validate as validate_weight_source
from neck_compression import compress as compress_neck_influences
from source_topology import is_smooth_source, restore as restore_source_topology

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.open_mainfile(filepath=args['template'])
armatures = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
if len(armatures) != 1:
    raise RuntimeError(f'Template must contain one armature, found {len(armatures)}')
arm = armatures[0]
by_key = {}
for bone in arm.data.bones:
    key = bone_key(bone.name)
    if key in MIXAMO:
        if key in by_key:
            raise RuntimeError(f'Template has duplicate {key} bones')
        by_key[key] = bone.name
missing = sorted(set(MIXAMO) - set(by_key))
if missing:
    raise RuntimeError(f'Template is missing Mixamo joints: {", ".join(missing)}')
parents = {'Hips': None, 'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Neck': 'Spine2', 'Head': 'Neck'}
for side in ('Left', 'Right'):
    for child, parent in (('Shoulder', 'Spine2'), ('Arm', side + 'Shoulder'), ('ForeArm', side + 'Arm'),
                          ('Hand', side + 'ForeArm'), ('UpLeg', 'Hips'), ('Leg', side + 'UpLeg'),
                          ('Foot', side + 'Leg'), ('ToeBase', side + 'Foot')):
        parents[side + child] = parent
    for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        for number in (1, 2, 3):
            parents[f'{side}Hand{finger}{number}'] = side + 'Hand' if number == 1 else f'{side}Hand{finger}{number - 1}'
for key, expected in parents.items():
    bone = arm.data.bones[by_key[key]]
    actual = bone_key(bone.parent.name) if bone.parent else None
    if actual != expected:
        raise RuntimeError(f'Template bone {key} has parent {actual}, expected {expected}')

source = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and
          any(mod.type == 'ARMATURE' and mod.object == arm for mod in obj.modifiers)]
if not source:
    raise RuntimeError('Template has no meshes bound to its armature')
# Use the evaluated rest mesh: MPFB masks helper geometry before glTF export.
# Evaluated vertices retain the original deform-group data through the mask.
graph = bpy.context.evaluated_depsgraph_get()
evaluated = [(obj, obj.evaluated_get(graph)) for obj in source]
surfaces = [(obj, posed.to_mesh(preserve_all_data_layers=True, depsgraph=graph)) for obj, posed in evaluated]
for obj, mesh in surfaces:
    if mesh.uv_layers.active is None:
        raise RuntimeError(f'Template mesh {obj.name} has no UV coordinates')

points = [obj.matrix_world @ vertex.co for obj, mesh in surfaces for vertex in mesh.vertices]
if not points:
    raise RuntimeError('Template has no vertices')
size = max(max(p[k] for p in points) - min(p[k] for p in points) for k in range(3))
joint_world = {name: arm.matrix_world @ arm.data.bones[name].head_local for name in by_key.values()}
neck_world = joint_world[by_key['Neck']]
head_world = joint_world[by_key['Head']]
up = (head_world - joint_world[by_key['Hips']]).normalized()
neck_shoulders = {by_key[side + part] for side in ('Left', 'Right') for part in ('Shoulder', 'Arm')}
neck_compression = Counter()
max_compression_error = 0.0
# glTF round-trips positions and UVs through float32; no nearest-surface search.
tolerance = max(size * 8e-6, 1e-9)
uv_tolerance = 2e-6

def bucket(point):
    return tuple(math.floor(value / tolerance) for value in point)


def vertex_uvs(obj, mesh):
    layer = mesh.uv_layers.active
    if layer is None:
        raise RuntimeError(f'Mesh {obj.name} has no UV coordinates')
    values = [set() for _ in mesh.vertices]
    for loop in mesh.loops:
        uv = layer.data[loop.index].uv
        if not math.isfinite(uv.x) or not math.isfinite(uv.y):
            raise RuntimeError(f'Mesh {obj.name} has non-finite UV coordinates')
        values[loop.vertex_index].add((float(uv.x), float(uv.y)))
    return values


records = defaultdict(list)
source_faces = Counter()
source_tokens = set()
smooth_sources = {}
max_discarded_weight = 0.0
for obj, mesh in surfaces:
    smooth_sources[obj.name] = is_smooth_source(mesh)
    uvsets = vertex_uvs(obj, mesh)
    groups = {group.index: group.name for group in obj.vertex_groups if group.name in arm.data.bones}
    for vertex in mesh.vertices:
        if not uvsets[vertex.index]:
            continue
        point = obj.matrix_world @ vertex.co
        if not all(math.isfinite(value) for value in point):
            raise RuntimeError(f'Template mesh {obj.name} has non-finite coordinates')
        weights = sorted(((groups[g.group], float(g.weight)) for g in vertex.groups if g.group in groups and g.weight > 0), key=lambda item: -item[1])
        original = sum(weight for _, weight in weights)
        compressed = (compress_neck_influences(weights, point, neck_world, head_world, up, size,
                                              by_key['Head'], by_key['Neck'], neck_shoulders)
                      if any(slot.material and slot.material.name == 'AIStudioSkin' for slot in obj.material_slots) else None)
        if compressed:
            weights, child, error = compressed
            neck_compression[child] += 1
            max_compression_error = max(max_compression_error, error)
        discarded = sum(weight for _, weight in weights[4:])
        max_discarded_weight = max(max_discarded_weight, discarded / original if original else 0.0)
        weights = weights[:4]
        total = sum(weight for _, weight in weights)
        if not uvsets[vertex.index] or total <= 1e-12:
            raise RuntimeError(f'Template mesh {obj.name} has an unweighted or UV-less vertex')
        weights = tuple(sorted((name, weight / total) for name, weight in weights))
        token = (obj.name, vertex.index)
        source_tokens.add(token)
        records[bucket(point)].append((point.copy(), uvsets[vertex.index], weights, token))
    mesh.calc_loop_triangles()
    for tri in mesh.loop_triangles:
        source_faces[tuple(sorted((obj.name, index) for index in tri.vertices))] += 1

for _, posed in evaluated:
    posed.to_mesh_clear()


def match_vertex(point, uvs, name, index):
    if not all(math.isfinite(value) for value in point) or not uvs:
        raise RuntimeError(f'Textured mesh {name} has invalid positions or UV coordinates')
    cell = bucket(point)
    candidates = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                for item in records.get((cell[0] + x, cell[1] + y, cell[2] + z), ()):
                    if (point - item[0]).length <= tolerance and all(any(abs(u - v[0]) <= uv_tolerance and abs(w - v[1]) <= uv_tolerance for v in item[1]) for u, w in uvs):
                        candidates.append(item)
    if not candidates:
        raise RuntimeError(f'No exact position and UV match for {name} vertex {index}')
    closest = min((point - item[0]).length for item in candidates)
    precision = max(size * 2e-7, 1e-9)
    candidates = [item for item in candidates if (point - item[0]).length <= closest + precision]
    if len({item[2] for item in candidates}) != 1 or len({item[3] for item in candidates}) != 1:
        raise RuntimeError(f'Ambiguous template vertex or weights for {name} vertex {index}')
    return candidates[0]


def assign_weights(obj, assignments):
    obj.vertex_groups.clear()
    groups = {}
    for vertex, weights in zip(obj.data.vertices, assignments):
        for name, weight in weights:
            if name not in groups:
                groups[name] = obj.vertex_groups.new(name=name)
            groups[name].add([vertex.index], weight, 'REPLACE')


# The template objects are removed after correspondence. Free their material
# names before importing the target so Blender does not suffix the authored
# target names that downstream skin selection relies on.
for material in {slot.material for obj in source for slot in obj.material_slots if slot.material}:
    material.name = f'__template__{material.name}'
learned = args.get('weightSource') == 'input'
authored_neck = {}
learned_neck_repair = None
if learned:
    if not args.get('authoredSource'):
        raise ValueError('Learned-weight finalization requires the original textured mesh for neck baseline')
    before_baseline = set(bpy.data.objects)
    import_connected(args['authoredSource'], required=True)
    baseline_objects = [obj for obj in bpy.context.scene.objects if obj not in before_baseline]
    baseline_bodies = [obj for obj in baseline_objects if obj.type == 'MESH' and any(material and material.name == 'AIStudioSkin' for material in obj.data.materials)]
    if len(baseline_bodies) != 1:
        raise ValueError('Original textured mesh must contain one AIStudioSkin body')
    baseline = baseline_bodies[0]
    baseline_uvs = vertex_uvs(baseline, baseline.data)
    baseline_items = [match_vertex(baseline.matrix_world @ vertex.co, baseline_uvs[vertex.index], baseline.name, vertex.index) for vertex in baseline.data.vertices]
    assign_weights(baseline, [item[2] for item in baseline_items])
    learned_neck_repair = smooth_neck_weights(baseline, arm, by_key)
    regional = neck_falloff(baseline, arm, by_key)
    names = {group.index: group.name for group in baseline.vertex_groups}
    for vertex, item, falloff in zip(baseline.data.vertices, baseline_items, regional):
        value = (tuple(sorted((names[group.group], float(group.weight)) for group in vertex.groups if group.weight > 0)), float(falloff))
        if item[3] in authored_neck and authored_neck[item[3]] != value:
            raise ValueError('Original neck baseline has ambiguous duplicate vertices')
        authored_neck[item[3]] = value
    for material in {slot.material for obj in baseline_objects if obj.type == 'MESH' for slot in obj.material_slots if slot.material}:
        material.name = f'__baseline__{material.name}'
    for obj in baseline_objects:
        bpy.data.objects.remove(obj, do_unlink=True)
before = set(bpy.data.objects)
connected_import = import_connected(args['mesh'], required=True)
loaded = [obj for obj in bpy.context.scene.objects if obj not in before]
targets = [obj for obj in loaded if obj.type == 'MESH']
if not targets:
    raise RuntimeError('Textured file has no meshes')
if args.get('weightSource', 'template') not in ('template', 'input'):
    raise ValueError('Unknown authored-rig weight source')
incoming, learned_vertices = validate_weight_source(arm, by_key, loaded, targets, tolerance) if learned else (None, 0)
skin_targets = [obj for obj in targets if any(material and material.name == 'AIStudioSkin' for material in obj.data.materials)]
if learned and len(skin_targets) != 1:
    raise ValueError('Learned-weight finalization requires one AIStudioSkin body')
body = skin_targets[0] if len(skin_targets) == 1 else max(targets, key=lambda obj: len(obj.data.vertices))
protection = Counter()
max_blend_discarded = 0.0
max_blend_adjustment = 0.0
target_faces = Counter()
used = set()
for obj in targets:
    uvsets = vertex_uvs(obj, obj.data)
    mapped = []
    for vertex in obj.data.vertices:
        point = obj.matrix_world @ vertex.co
        item = match_vertex(point, uvsets[vertex.index], obj.name, vertex.index)
        mapped.append(item)
        used.add(item[3])
    origins = sorted({item[3][0] for item in mapped})
    provenance = []
    for name in origins:
        original = bpy.data.objects[name]
        metadata = {key: original[key] for key in original.keys() if key.startswith(('asset_', 'skin_asset_'))}
        if metadata:
            provenance.append(metadata)
    if len(provenance) == 1:
        for key, value in provenance[0].items():
            obj[key] = value
    elif provenance:
        obj['asset_provenance_json'] = json.dumps(provenance, sort_keys=True)
    obj.data.calc_loop_triangles()
    for tri in obj.data.loop_triangles:
        target_faces[tuple(sorted(mapped[index][3] for index in tri.vertices))] += 1
    if learned:
        incoming_groups = {group.index: by_key[bone_key(group.name)] for group in obj.vertex_groups if bone_key(group.name) in by_key}
        learned_values = [tuple((incoming_groups[group.group], float(group.weight)) for group in vertex.groups if group.weight > 0)
                          for vertex in obj.data.vertices]
        authored_values = [item[2] for item in mapped]
        regional = [0.0] * len(mapped)
        if obj == body:
            if any(item[3] not in authored_neck for item in mapped):
                raise ValueError('Original neck baseline does not cover the learned body')
            authored_values = [authored_neck[item[3]][0] for item in mapped]
            regional = [authored_neck[item[3]][1] for item in mapped]
        blended = []
        for authored_weights, incoming_weights, neck in zip(authored_values, learned_values, regional):
            weights, mode, discarded, adjustment = protected_weights(authored_weights, incoming_weights, garment=obj != body, regional=float(neck))
            blended.append(weights)
            protection[mode] += 1
            max_blend_discarded = max(max_blend_discarded, discarded)
            max_blend_adjustment = max(max_blend_adjustment, adjustment)
        for modifier in list(obj.modifiers):
            if modifier.type == 'ARMATURE':
                obj.modifiers.remove(modifier)
        assign_weights(obj, blended)
    else:
        obj.vertex_groups.clear()
        groups = {}
        for vertex, item in zip(obj.data.vertices, mapped):
            for name, weight in item[2]:
                if name not in groups:
                    groups[name] = obj.vertex_groups.new(name=name)
                groups[name].add([vertex.index], weight, 'REPLACE')
    restore_source_topology(obj, mapped, smooth_sources, tolerance)
    world = obj.matrix_world.copy()
    obj.parent = arm
    obj.matrix_world = world
    obj.modifiers.new('Authored skin', 'ARMATURE').object = arm
if target_faces != source_faces or used != source_tokens:
    raise RuntimeError('Textured topology does not exactly cover the authored template')
garment_transfer = transfer_garment_weights(body, [obj for obj in targets if obj != body], set(by_key.values()), audit=bool(args.get('auditOnly'))) if learned else None
if args.get('auditOnly'):
    print('WEIGHT_AUDIT ' + json.dumps({'weightProtection': dict(protection), 'maxBlendDiscarded': max_blend_discarded,
                                        'maxBlendAdjustment': max_blend_adjustment, 'garmentWeightTransfer': garment_transfer}), flush=True)
    raise SystemExit(0)
neck_repair = smooth_neck_weights(body, arm, by_key) if not learned else learned_neck_repair
briefs = [obj for obj in targets if obj.get('asset_name') == 'mpfb_body_fitted_briefs']
hip_repair = repair_hip_weights(body, briefs, arm, by_key) if briefs and not learned else None
for obj in source:
    bpy.data.objects.remove(obj, do_unlink=True)
for obj in loaded:
    if obj.type == 'ARMATURE':
        bpy.data.objects.remove(obj, do_unlink=True)
twist_helpers = add_twist_helpers(arm, targets, by_key)
arm[RECIPE_PROPERTY] = RECIPE_ID
bpy.ops.object.select_all(action='DESELECT')
arm.select_set(True)
for obj in targets:
    obj.select_set(True)
bpy.context.view_layer.objects.active = arm
bpy.ops.export_scene.gltf(filepath=f"{args['out']}/mesh.glb", export_format='GLB', export_yup=True,
                          use_selection=True, export_animations=False, export_skins=True, export_all_influences=False, export_extras=True)
with open(f"{args['out']}/rig.json", 'w') as handle:
    json.dump({'joints': len(by_key), 'meshParts': len(targets), 'vertices': sum(len(obj.data.vertices) for obj in targets),
               'triangles': sum(target_faces.values()), 'maxDiscardedWeight': max_blend_discarded if learned else max_discarded_weight, 'maxBlendAdjustment': max_blend_adjustment if learned else None, 'weightSource': 'input' if learned else 'template', 'weightSourceSha256': hashlib.file_digest(open(args['mesh'], 'rb'), 'sha256').hexdigest() if learned else None, 'authoredSourceSha256': hashlib.file_digest(open(args['authoredSource'], 'rb'), 'sha256').hexdigest() if learned else None, 'learnedWeightVertices': learned_vertices, 'weightProtection': dict(protection) if learned else None, 'neckCompression': {'mergedByBone': dict(neck_compression), 'max30DegreeError': max_compression_error}, 'garmentWeightTransfer': garment_transfer, 'neckWeightRepair': neck_repair, 'hipWeightRepair': hip_repair, 'forearmTwist': twist_helpers, 'shoulderRecipe': {'id': RECIPE_ID, 'motionBakeRequired': True}, 'connectedImport': connected_import, 'positionTolerance': tolerance, 'uvTolerance': uv_tolerance,
               'helperGarments': any(pair.issubset({obj.get('asset_name') for obj in targets}) for pair in
                                     ({'mpfb_helper_bandeau', 'mpfb_helper_briefs'}, {'mpfb_body_fitted_bandeau', 'mpfb_body_fitted_briefs'}))}, handle)
