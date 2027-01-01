"""Cut narrow interdigital webs in a retained mesh; reject changes outside the toes."""
import hashlib
import itertools
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry_checks import local_crossings
from probes import web_probes, surface_probes
from field import deform
from glb_patch import patch_positions, read_geometry, write_subdivided
from subdivide import subdivide_bad_faces

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
out = args['out']
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
if not objects:
    raise ValueError('The source has no mesh.')
bpy.ops.object.select_all(action='DESELECT')
for obj in objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active = objects[0]
if len(objects) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def arrays(mesh):
    mesh.calc_loop_triangles()
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    faces = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.vertices.foreach_get('co', vertices)
    mesh.loop_triangles.foreach_get('vertices', faces)
    return vertices.reshape(-1, 3), faces.reshape(-1, 3)


def digest_rows(data):
    rows = np.ascontiguousarray(data)
    if not len(rows):
        return hashlib.sha256(b'').hexdigest()
    flat = rows.reshape(len(rows), -1)
    order = np.lexsort(tuple(flat[:, index] for index in range(flat.shape[1] - 1, -1, -1)))
    return hashlib.sha256(np.ascontiguousarray(flat[order]).tobytes()).hexdigest()


def outside_fingerprint(vertices, faces, in_region):
    outside = ~in_region(vertices)
    kept = faces[outside[faces].all(axis=1)]
    corners = vertices[kept].copy()
    # Canonicalize each triangle independently of vertex and face ordering.
    order = np.lexsort((corners[:, :, 2], corners[:, :, 1], corners[:, :, 0]), axis=1)
    corners = np.take_along_axis(corners, order[:, :, None], axis=1)
    return {'vertices': int(outside.sum()), 'faces': int(len(kept)),
            'vertexSha256': digest_rows(vertices[outside]), 'faceSha256': digest_rows(corners)}


points, faces = read_geometry(args['mesh'])
imported_points, _ = arrays(obj.data)
if not np.allclose(np.stack((points.min(axis=0), points.max(axis=0))), np.stack((imported_points.min(axis=0), imported_points.max(axis=0))), atol=1e-6):
    raise ValueError('Imported mesh does not match the original GLB coordinate frame.')
low, high = points.min(axis=0), points.max(axis=0)
height = float(high[2] - low[2])
if height <= 0:
    raise ValueError('The person has no height.')
midpoint = float((low[0] + high[0]) / 2)
# Fixed footprint statistics describe only the distal part of each existing foot.
plans = []
for side, sign in (('left', 1), ('right', -1)):
    foot = points[((points[:, 0] - midpoint) * sign > 0) & (points[:, 2] < low[2] + height * .045)]
    if len(foot) < 100:
        raise ValueError(f'The {side} forefoot could not be located.')
    front = -foot[:, 1]
    tip = float(np.max(front))
    fore = foot[front > tip - height * .045]
    if len(fore) < 100:
        raise ValueError(f'The {side} toe area is too small to repair.')
    xmin, xmax = np.quantile(fore[:, 0], [.005, .995])
    width = float(xmax - xmin)
    if not .012 * height < width < .15 * height:
        raise ValueError(f'The {side} toe width is implausible.')
    # Read dorsal valleys near the toe bases, then associate them with four
    # anatomical web neighborhoods. Abort rather than cut an unsupported guess.
    fractions = (.30, .49, .67, .84)
    expected = [float(xmin + width * (f if sign > 0 else 1 - f)) for f in fractions]
    slice_front = tip - height * .035
    band = fore[np.abs(-fore[:, 1] - slice_front) < height * .004]
    edges = np.linspace(xmin, xmax, 81)
    centers = (edges[:-1] + edges[1:]) / 2
    dorsal = np.full(80, np.nan)
    for bin_index in range(80):
        samples = band[(band[:, 0] >= edges[bin_index]) & (band[:, 0] < edges[bin_index + 1]), 2]
        if len(samples) >= 2:
            dorsal[bin_index] = np.quantile(samples, .9)
    valid = np.flatnonzero(np.isfinite(dorsal))
    if len(valid) < 20:
        raise ValueError(f'The {side} foot has insufficient dorsal samples to locate toe webs.')
    dorsal = np.interp(np.arange(80), valid, dorsal[valid])
    kernel_x = np.arange(-4, 5)
    kernel = np.exp(-.5 * (kernel_x / 1.2) ** 2)
    dorsal = np.convolve(np.pad(dorsal, (4, 4), mode='edge'), kernel / kernel.sum(), mode='valid')
    valleys = [index for index in range(2, 78) if dorsal[index] < dorsal[index - 1] and dorsal[index] <= dorsal[index + 1]]
    candidates = [[float(centers[index]) for index in valleys if abs(float(centers[index]) - guess) < height * .006] for guess in expected]
    assignments = [choice for choice in itertools.product(*candidates)
                   if all((choice[index + 1] - choice[index]) * sign > height * .004 for index in range(3))]
    if not assignments:
        raise ValueError(f'The {side} foot does not show four distinct toe-web valleys.')
    positions = list(min(assignments, key=lambda choice: sum(abs(actual - guess) for actual, guess in zip(choice, expected))))
    cuts = []
    for index, x in enumerate(positions):
        strip = fore[np.abs(fore[:, 0] - x) < height * .0025]
        if len(strip) < 4:
            raise ValueError(f'The {side} toe web {index + 1} has too few surface points.')
        leading = float(np.quantile(-strip[:, 1], .98))
        length = height * (.015 if index == 0 else .012)
        cuts.append({'x': x, 'frontStart': leading - length, 'frontEnd': leading + height * .006,
                     'width': height * .0018, 'valleySliceFront': float(slice_front)})
    plans.append({'side': side, 'xmin': float(xmin), 'xmax': float(xmax), 'frontMax': tip, 'cuts': cuts})


def in_region(vertices):
    allowed = np.zeros(len(vertices), dtype=bool)
    for plan in plans:
        allowed |= ((vertices[:, 0] >= plan['xmin'] - height * .01) & (vertices[:, 0] <= plan['xmax'] + height * .01) &
                    (vertices[:, 2] < low[2] + height * .055) & (-vertices[:, 1] > plan['frontMax'] - height * .075))
    return allowed


before_probes = web_probes(obj, plans, float(low[2]), height)
before_surfaces = surface_probes(obj, plans, float(low[2]), height)
before = outside_fingerprint(points, faces, in_region)
# Monotonically retract each narrow existing web toward its measured root.
# No faces, normals, material slots or vertex indices are rebuilt.
for plan in plans:
    for cut in plan['cuts']:
        own = [probe for probe in before_probes if probe['side'] == plan['side'] and probe['x'] == cut['x']]
        cut['alreadyOpen'] = bool(own) and all(probe['open'] for probe in own)


def deformation(query, strength=1.0):
    return deform(query, plans, height, float(low[2]), strength)


# Refine only the affected toe surface and its edge-sharing neighbors. This
# makes the nonlinear web retraction better resolved without changing any
# body, finger or head face.
source_vertex_count = len(points)
source_face_count = len(faces)
subdivision_rounds = 2
subdivision_faces = []
for subdivision_round in range(subdivision_rounds):
    preview, _, _, _ = deformation(points, .8)
    moving = np.any(preview != points, axis=1)
    local_ids = np.flatnonzero(moving[faces].any(axis=1))
    points, faces, changed_faces = subdivide_bad_faces(points, faces, local_ids, in_region(points))
    subdivision_faces.append(changed_faces)

# Try the strongest deformation first, then deterministically reduce its
# strength only as needed for the existing discrete triangle tessellation.
# This is a local CPU geometry check, not repeated model inference.
old_triangles = points[faces]
old_cross = np.cross(old_triangles[:, 1] - old_triangles[:, 0], old_triangles[:, 2] - old_triangles[:, 0])
old_area = np.linalg.norm(old_cross, axis=1)
chosen_strength = None
strength_diagnostics = []
for strength in (.8, .7, .6, .5, .4):
    candidate, _, _, _ = deformation(points, strength)
    changed = np.any(candidate != points, axis=1)
    candidate_triangles = candidate[faces]
    candidate_cross = np.cross(candidate_triangles[:, 1] - candidate_triangles[:, 0], candidate_triangles[:, 2] - candidate_triangles[:, 0])
    candidate_area = np.linalg.norm(candidate_cross, axis=1)
    touched = changed[faces].any(axis=1)
    valid = touched & (old_area > height * height * 1e-12)
    indices = np.flatnonzero(valid)
    _, a, b, c = deformation(old_triangles[indices].mean(axis=1).astype(np.float64), strength)
    normals = old_cross[indices].astype(np.float64)
    expected = np.column_stack((b * normals[:, 0] - a * normals[:, 1], normals[:, 1], b * normals[:, 2] - c * normals[:, 1]))
    flipped = (expected * candidate_cross[indices]).sum(axis=1) <= 0
    degenerate = candidate_area[indices] < old_area[indices] * 1e-4
    bad = indices[flipped | degenerate]
    strength_diagnostics.append({'strength': strength, 'cofactorMismatchFaces': int(flipped.sum()), 'collapsedFaces': int(degenerate.sum()), 'minJacobianDeterminant': float(b.min()) if len(b) else 1.0,
                                 'badFaceAreas': np.percentile(old_area[bad], [0, 50, 100]).tolist() if len(bad) else [],
                                 'badFaceCentroids': old_triangles[bad[:100]].mean(axis=1).tolist()})
    # A cofactor mismatch alone is not an inversion: nonlinear shear can
    # rotate a valid discrete triangle beyond 90 degrees. The mapping keeps
    # x/z fixed and has a positive longitudinal Jacobian; reject collapses,
    # changed projected orientation, or actual new transverse crossings.
    projected_orientation_changed = np.any(old_cross[indices, 1] != candidate_cross[indices, 1])
    if not degenerate.any() and not projected_orientation_changed and np.all(b > 0):
        chosen_strength, new_points, affected = strength, candidate, changed
        break
def retain_candidate(strength, reason):
    candidate_integrity = patch_positions(args['mesh'], os.path.join(out, 'toe-candidate.glb'), lambda vertices: deformation(vertices, strength)[0])
    info = {'status': 'rejected', 'reason': reason, 'feet': plans, 'height': height, 'floor': float(low[2]),
            'strengthDiagnostics': strength_diagnostics, 'candidateStrength': strength,
            'candidateIsNotAccepted': True, 'glbIntegrity': candidate_integrity}
    with open(os.path.join(out, 'toe-repair-failure.json'), 'w') as report:
        json.dump(info, report, indent=2)


def reject(reason):
    retain_candidate(chosen_strength if chosen_strength is not None else .4, reason)
    raise RuntimeError(reason + ' Candidate and detailed report retained in the job output.')


if chosen_strength is None:
    reject('No bounded toe deformation preserved discrete triangle orientation; source remains unchanged.')
if not affected.any():
    reject('The selected toe webs contain no movable vertices.')
if np.any(affected & ~in_region(points)):
    reject('Toe deformation escaped the bounded toe region.')
new_faces = faces.copy()
if not np.isfinite(new_points).all():
    reject('Toe deformation produced nonfinite geometry; source remains unchanged.')
warnings = []
# Compare local transverse crossings against the unmodified source.
region = in_region(points)
before_intersections = local_crossings(points, faces, affected, region, points)
after_intersections = local_crossings(new_points, faces, affected, region, points)
new_intersections = list(after_intersections - before_intersections)
if new_intersections:
    warnings.append(f'{len(new_intersections)} new transverse face intersections in the toe region.')
# Evaluate probes on the exact original-index candidate, not the importer's
# welded/reordered representation. This evaluation mesh is never exported.
evaluation = bpy.data.meshes.new('toe repair evaluation')
evaluation.vertices.add(len(new_points))
evaluation.vertices.foreach_set('co', new_points.reshape(-1))
evaluation.loops.add(len(faces) * 3)
evaluation.loops.foreach_set('vertex_index', faces.reshape(-1))
evaluation.polygons.add(len(faces))
evaluation.polygons.foreach_set('loop_start', np.arange(len(faces), dtype=np.int32) * 3)
evaluation.polygons.foreach_set('loop_total', np.full(len(faces), 3, dtype=np.int32))
evaluation.update()
obj.data = evaluation
after = outside_fingerprint(new_points, new_faces, in_region)
after_probes = web_probes(obj, plans, float(low[2]), height)
after_surfaces = surface_probes(obj, plans, float(low[2]), height)
if before != after:
    reject('Toe deformation changed geometry outside its bounded region; source remains unchanged.')
if not all(probe['open'] for probe in after_probes):
    warnings.append(f"{sum(not probe['open'] for probe in after_probes)} of {len(after_probes)} sampled toe-web rays remain blocked.")
for before_surface, after_surface in zip(before_surfaces, after_surfaces):
    for key in ('topZ', 'soleZ'):
        previous, current = before_surface[key], after_surface[key]
        if previous is not None and (current is None or abs(current - previous) > height * .00002):
            warnings.append(f"{before_surface['side']} toe {before_surface['toe']} {key} sample changed outside the web.")
glb_integrity = write_subdivided(args['mesh'], os.path.join(out, 'mesh.glb'), new_points, new_faces)
with open(os.path.join(out, 'toe-repair.json'), 'w') as report:
    json.dump({'method': 'valley-guided monotonic toe-web retraction', 'candidateRequiresReview': True, 'warnings': warnings, 'height': height, 'floor': float(low[2]), 'sourceBounds': [low.tolist(), high.tolist()], 'feet': plans,
               'outsideBefore': before, 'outsideAfter': after, 'outsideUnchanged': True, 'glbIntegrity': glb_integrity,
               'webProbesBefore': before_probes, 'webProbesAfter': after_probes,
               'toeSurfacesBefore': before_surfaces, 'toeSurfacesAfter': after_surfaces,
               'verticesBefore': int(len(points)), 'verticesAfter': int(len(new_points)),
               'facesBefore': int(len(faces)), 'facesAfter': int(len(new_faces)),
               'deformationStrength': chosen_strength, 'subdivisionRounds': subdivision_rounds, 'subdividedFacesPerRound': subdivision_faces, 'strengthDiagnostics': strength_diagnostics, 'changedVertices': int(affected.sum()), 'cofactorMismatchFaces': int(flipped.sum()), 'minJacobianDeterminant': float(b.min()) if len(b) else 1.0,
               'collapsedFaces': int(degenerate.sum()), 'existingLocalIntersections': len(before_intersections), 'newTransverseIntersections': len(new_intersections), 'intersectionSamples': [list(pair) for pair in new_intersections[:100]], 'intersectionCheck': 'transverse interior crossings; excludes coplanar contacts'}, report, indent=2)
