"""Attach and animate official MPFB face parts on a fitted template."""
import importlib
import os
import sys

import bpy
import numpy as np
sys.path.insert(0, '/engine')
from soma import FOREARM_TWIST_HELPERS, validate_deform_skeleton
from anatomy.face.dental import crown_partition, rigid_crown_targets, upper_arch_seating
from anatomy.face.eye_gaze import neutral_similarity, rigid_gaze
from anatomy.face.tongue import TONGUE_NAMES
from anatomy.face.claire_part import replace_tongue


ASSETS = '/opt/mpfb-assets/native-face'
PARTS = (
    ('NativeEyes', 'Eyes', 'eyes/high-poly/high-poly.mhclo'),
    ('NativeTeeth', 'Teeth', 'teeth/teeth_base/teeth_base.mhclo'),
    ('NativeTongue', 'Tongue', 'tongue/tongue01/tongue01.mhclo'),
)


def attach_face_parts(human, source_rig, target_rig, names, alignment_scale, tongue_model):
    """Fit CC0 parts to the indexed body and interpolate its calibrated morphs.

    The body keeps its topology and modifier stack. The caller has already
    loaded and scaled the body shape keys and owns the final export.
    """
    if human.type != 'MESH' or len(human.data.vertices) != 19158:
        raise ValueError('Native face parts require the original hm08 body index domain')
    if not np.isfinite(alignment_scale) or alignment_scale <= 0:
        raise ValueError('Native face parts require a positive calibrated alignment scale')
    keys = human.data.shape_keys.key_blocks if human.data.shape_keys else None
    if not keys or any(name not in keys for name in names):
        raise ValueError('Native face body is missing requested expression targets')
    source_names, target_names = set(source_rig.data.bones.keys()), set(target_rig.data.bones.keys())
    for rig in (source_rig, target_rig):
        bones = rig.data.bones
        validate_deform_skeleton([bone.name for bone in bones],
                                 {bone.name: bone.parent.name if bone.parent else None for bone in bones})
    if not source_names.issubset(target_names) or not (target_names - source_names).issubset(FOREARM_TWIST_HELPERS):
        raise ValueError('Native face source and target skeletons do not match')
    for name in source_names:
        source_parent = source_rig.data.bones[name].parent
        target_parent = target_rig.data.bones[name].parent
        if (source_parent.name if source_parent else None) != (target_parent.name if target_parent else None):
            raise ValueError(f'Native face source and target hierarchy differs at {name}')
        source = source_rig.matrix_world @ source_rig.data.bones[name].matrix_local
        target = target_rig.matrix_world @ target_rig.data.bones[name].matrix_local
        source, target = np.asarray(source), np.asarray(target)
        # glTF float32 roundtrip introduces small independent rotational and
        # positional errors; reject larger changes rather than rebinding a
        # part to a different rest skeleton.
        if (not np.allclose(source[:3, :3], target[:3, :3], atol=2e-5, rtol=0)
                or not np.allclose(source[:3, 3], target[:3, 3], atol=2 * height_tolerance(human), rtol=0)):
            raise ValueError(f'Native face source and target rest bones differ: {name}')
    services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
    Mhclo = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.entities.clothes.mhclo').Mhclo
    body_count = len(human.data.vertices)
    basis = np.empty(body_count * 3, dtype=np.float64)
    keys['Basis'].data.foreach_get('co', basis)
    basis = basis.reshape(-1, 3)
    deltas = {}
    for name in names:
        values = np.empty(body_count * 3, dtype=np.float64)
        keys[name].data.foreach_get('co', values)
        deltas[name] = values.reshape(-1, 3) - basis
    states = [(modifier, modifier.show_viewport) for modifier in human.modifiers if modifier.type in ('MASK', 'SUBSURF')]
    for modifier, _ in states:
        modifier.show_viewport = False
    pieces, reports = [], {}
    dental = claire_asset = None
    try:
        bpy.context.view_layer.update()
        for label, asset_type, relative in PARTS:
            path = os.path.join(ASSETS, *relative.split('/'))
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Native face asset is unavailable: {relative}')
            definition = Mhclo()
            definition.load(path)
            indices = [int(index) for mapping in definition.verts.values() for index in mapping['verts']]
            if not indices or min(indices) < 0 or max(indices) >= body_count:
                raise ValueError(f'Native face asset has incompatible body indices: {relative}')
            piece = services.HumanService.add_mhclo_asset(path, human, asset_type=asset_type,
                subdiv_levels=0, material_type='GAMEENGINE', import_subrig=False)
            piece.name = label
            pieces.append(piece)
            if len(piece.data.vertices) != len(definition.verts) or any(index not in definition.verts for index in range(len(piece.data.vertices))):
                raise ValueError(f'Native face asset vertex correspondence is incomplete: {relative}')
            if not piece.data.uv_layers.active or not piece.data.materials:
                raise ValueError(f'Native face asset has no material or UVs: {relative}')
            mappings = [definition.verts[index] for index in range(len(piece.data.vertices))]
            vertices = np.asarray([mapping['verts'] for mapping in mappings], dtype=np.int64)
            bary = np.asarray([mapping['weights'] for mapping in mappings], dtype=np.float64)
            if not np.isfinite(bary).all() or not np.allclose(bary.sum(axis=1), 1., atol=1e-3):
                raise ValueError(f'Native face asset has invalid interpolation weights: {relative}')
            part_basis = np.empty(len(piece.data.vertices) * 3, dtype=np.float64)
            piece.data.vertices.foreach_get('co', part_basis)
            part_basis = part_basis.reshape(-1, 3)
            if label == 'NativeEyes':
                source_obj = os.path.join(ASSETS, 'eyes', 'high-poly', 'high-poly.obj')
                with open(source_obj, encoding='utf-8') as handle:
                    original = np.asarray([[float(value) for value in line.split()[1:4]] for line in handle if line.startswith('v ')], dtype=np.float64)
                part_basis, neutral_fit = neutral_similarity(original, part_basis)
                piece.data.vertices.foreach_set('co', part_basis.astype(np.float32).ravel())
            if not piece.data.shape_keys:
                piece.shape_key_add(name='Basis', from_mix=False)
            for name in names:
                key = piece.shape_key_add(name=name, from_mix=False)
                offset = np.einsum('ni,nij->nj', bary, deltas[name][vertices])
                key.data.foreach_set('co', (part_basis + offset).ravel())
                key.value = 0.0
            if label == 'NativeEyes':
                gaze_names = [f'eyeLook{direction}{side}' for side in ('Left', 'Right') for direction in ('In', 'Out', 'Up', 'Down')]
                gaze_targets = {}
                for name in gaze_names:
                    coordinates = np.empty(len(piece.data.vertices) * 3, dtype=np.float64)
                    piece.data.shape_keys.key_blocks[name].data.foreach_get('co', coordinates)
                    gaze_targets[name] = coordinates.reshape(-1, 3)
                endpoints, arcs, crosses, residuals, angles = rigid_gaze(part_basis, gaze_targets)
                for name in names:
                    coordinates = endpoints.get(name, part_basis)
                    piece.data.shape_keys.key_blocks[name].data.foreach_set('co', coordinates.astype(np.float32).ravel())
                for name, delta in {**arcs, **crosses}.items():
                    key = piece.shape_key_add(name=name, from_mix=False)
                    key.data.foreach_set('co', (part_basis + delta).astype(np.float32).ravel())
                    key.value = 0.0
                reports[label] = {'neutralSimilarity': neutral_fit, 'gazeFitRms': residuals,
                                  'gazeEndpointsDegrees': angles,
                                  'gazeArcTargets': list(arcs), 'gazeCrossTargets': list(crosses),
                                  'gazeComposition': 'rigid-quarter-hats-v1'}
            if label == 'NativeTeeth':
                group_ids = {name: human.vertex_groups[f'helper-{name}-teeth'].index for name in ('upper', 'lower')}
                membership = {name: set() for name in group_ids}
                for vertex in human.data.vertices:
                    for name, group_id in group_ids.items():
                        if any(group.group == group_id and group.weight > 0 for group in vertex.groups):
                            membership[name].add(vertex.index)
                helper_labels = []
                for mapping in mappings:
                    kinds = [name for name, group in membership.items() if any(int(index) in group for index in mapping['verts'])]
                    if len(kinds) != 1:
                        raise ValueError('Dental vertex does not map to one authored jaw helper')
                    helper_labels.append(kinds[0])
                edges = np.asarray([edge.vertices[:] for edge in piece.data.edges], dtype=np.int64)
                shell, upper, lower, upper_components, lower_components = crown_partition(edges, helper_labels)
                targets = {}
                for name in names:
                    coordinates = np.empty(len(piece.data.vertices) * 3, dtype=np.float64)
                    piece.data.shape_keys.key_blocks[name].data.foreach_get('co', coordinates)
                    targets[name] = coordinates.reshape(-1, 3)
                seating = upper_arch_seating(part_basis, upper, shell, helper_labels, upper_components)
                part_basis = part_basis + seating
                piece.data.shape_keys.key_blocks['Basis'].data.foreach_set('co', part_basis.astype(np.float32).ravel())
                targets = {name: coordinates + seating for name, coordinates in targets.items()}
                rigid, correctives = rigid_crown_targets(part_basis, targets, upper, lower, shell,
                                                         helper_labels, (upper_components, lower_components))
                for name, coordinates in rigid.items():
                    piece.data.shape_keys.key_blocks[name].data.foreach_set('co', coordinates.astype(np.float32).ravel())
                for name, delta in correctives.items():
                    key = piece.shape_key_add(name=name, from_mix=False)
                    key.data.foreach_set('co', (part_basis + delta).astype(np.float32).ravel())
                    key.value = 0.0
                reports[label] = {'shellVertices': len(shell), 'upperCrownVertices': len(upper),
                                  'lowerCrownVertices': len(lower), 'jawCorrectives': list(correctives)}
                dental = (piece, upper, lower)
            if label == 'NativeTongue':
                if not os.path.isfile(tongue_model):
                    raise FileNotFoundError('The calibrated A2F Claire tongue targets are unavailable')
                if dental is None:
                    raise ValueError('Claire tongue requires the fitted dental arches')
                calibration, claire_asset = replace_tongue(piece, *dental, names, tongue_model)
                reports[label] = {'a2fTargets': list(TONGUE_NAMES), 'a2fIdentity': 'claire',
                                  'a2fCalibration': calibration}
            deform = {group.index for group in piece.vertex_groups if group.name in target_names}
            unweighted = sum(not any(group.group in deform and group.weight > 0 for group in vertex.groups) for vertex in piece.data.vertices)
            if unweighted:
                raise ValueError(f'Native face asset has {unweighted} unweighted vertices: {relative}')
            world = piece.matrix_world.copy()
            piece.parent = target_rig
            piece.matrix_world = world
            modifiers = [modifier for modifier in piece.modifiers if modifier.type == 'ARMATURE']
            if len(modifiers) != 1:
                raise ValueError(f'Native face asset has no unique armature modifier: {relative}')
            modifiers[0].object = target_rig
            if label != 'NativeTongue':
                piece['asset_name'] = os.path.basename(os.path.dirname(path))
                piece['asset_license'] = 'CC0'
                piece['asset_source'] = 'https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html'
            reports[label] = {**reports.get(label, {}), 'vertices': len(piece.data.vertices), 'faces': len(piece.data.polygons),
                              'morphs': len(names), 'uvLayers': len(piece.data.uv_layers), 'unweighted': unweighted}
    finally:
        for modifier, enabled in states:
            modifier.show_viewport = enabled
        bpy.context.view_layer.update()
    return {'objects': pieces, 'crownIndices': np.concatenate((dental[1], dental[2])),
            'metrics': {'parts': reports, 'claireTongueAsset': claire_asset, 'alignmentScale': float(alignment_scale),
                                            'license': 'CC0', 'source': 'makehuman_system_assets'}}


def height_tolerance(human):
    return max(max(human.dimensions) * 1e-6, 1e-8)
