"""Shallow a recorded toe-web edit on a textured GLB without repainting."""
import copy
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry_checks import local_crossings
from polish_math import shallow_plans, shallow_positions, transform_normals
from probes import surface_probes, web_probes
from textured_glb import read_textured, write_textured

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
with open(args['report']) as source:
    report = json.load(source)
if report.get('method') != 'valley-guided monotonic toe-web retraction':
    raise ValueError('The selected toe report is not a supported recorded deformation.')
ratio = float(args.get('depthFraction', .35))
state = read_textured(args['mesh'])
points, faces = state['points'], state['faces']
height, floor = float(report['height']), float(report['floor'])
source_bounds = np.asarray(report['sourceBounds'], dtype=np.float64)
bounds = np.stack((points.min(axis=0), points.max(axis=0)))
if np.max(np.abs(bounds - source_bounds)) > height * .02:
    raise ValueError('The textured mesh is not in the toe report coordinate frame.')
new_points, changed, jacobians, residual = shallow_positions(points, report, ratio)
if not len(changed):
    raise ValueError('No toe vertices would change.')
new_normals = transform_normals(state['normals'], changed, jacobians)
changed_mask = np.zeros(len(points), dtype=bool)
changed_mask[changed] = True
if not np.array_equal(new_points[~changed_mask], points[~changed_mask]) or not np.array_equal(new_normals[~changed_mask], state['normals'][~changed_mask]):
    raise RuntimeError('A non-toe position or normal changed.')
# Evaluate the exact float32 geometry that will be written.
new_points = new_points.astype(np.float32).astype(np.float64)
old_triangles, new_triangles = points[faces], new_points[faces]
old_area = np.linalg.norm(np.cross(old_triangles[:, 1] - old_triangles[:, 0], old_triangles[:, 2] - old_triangles[:, 0]), axis=1)
new_area = np.linalg.norm(np.cross(new_triangles[:, 1] - new_triangles[:, 0], new_triangles[:, 2] - new_triangles[:, 0]), axis=1)
touched = changed_mask[faces].any(axis=1)
collapsed = touched & (old_area > height * height * 1e-12) & (new_area < old_area * 1e-4)
if collapsed.any():
    raise RuntimeError(f'Toe polish would collapse {int(collapsed.sum())} triangles.')
region = np.zeros(len(points), dtype=bool)
for plan in report['feet']:
    region |= ((points[:, 0] >= plan['xmin'] - height * .015) & (points[:, 0] <= plan['xmax'] + height * .015) &
               (points[:, 2] < floor + height * .08))
before_crossings = local_crossings(points, faces, changed_mask, region, points)
after_crossings = local_crossings(new_points, faces, changed_mask, region, points)
new_crossings = after_crossings - before_crossings


def evaluation_object(name, positions):
    data = bpy.data.meshes.new(name)
    data.vertices.add(len(positions))
    data.vertices.foreach_set('co', positions.astype(np.float32).reshape(-1))
    data.loops.add(len(faces) * 3)
    data.loops.foreach_set('vertex_index', faces.astype(np.int32).reshape(-1))
    data.polygons.add(len(faces))
    data.polygons.foreach_set('loop_start', np.arange(len(faces), dtype=np.int32) * 3)
    data.polygons.foreach_set('loop_total', np.full(len(faces), 3, dtype=np.int32))
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


bpy.ops.wm.read_factory_settings(use_empty=True)
plans = shallow_plans(report, ratio)
original = evaluation_object('before', points)
before_probes = web_probes(original, plans, floor, height)
before_surfaces = surface_probes(original, plans, floor, height)
bpy.data.objects.remove(original, do_unlink=True)
polished = evaluation_object('after', new_points)
after_probes = web_probes(polished, plans, floor, height)
after_surfaces = surface_probes(polished, plans, floor, height)
open_count = sum(item['open'] for item in after_probes)
warnings = []
if new_crossings:
    warnings.append(f'{len(new_crossings)} new toe-local transverse crossings; {len(after_crossings)} total detected.')
if open_count != len(after_probes):
    warnings.append(f'{len(after_probes) - open_count} of {len(after_probes)} revised shallow web probes are blocked.')
warnings.append('The retained normal map was baked before this local geometry change and may no longer match the toes.')
integrity = write_textured(state, os.path.join(args['out'], 'mesh.glb'), new_points, new_normals, changed)
shallow_report = copy.deepcopy(report)
shallow_report['feet'] = plans
shallow_report['webProbesBefore'] = before_probes
shallow_report['webProbesAfter'] = after_probes
shallow_report['toeSurfacesBefore'] = before_surfaces
shallow_report['toeSurfacesAfter'] = after_surfaces
shallow_report['polishDepthFraction'] = ratio
with open(os.path.join(args['out'], 'toe-report-shallow.json'), 'w') as target:
    json.dump(shallow_report, target, indent=2)
result = {'depthFraction': ratio, 'sourceVertices': len(points), 'sourceFaces': len(faces), 'changedVertices': len(changed),
          'maxDisplacement': float(np.linalg.norm(new_points - points, axis=1).max()), 'inverseResidual': residual,
          'crossingsBefore': len(before_crossings), 'crossingsAfter': len(after_crossings),
          'newTransverseCrossings': len(new_crossings), 'resolvedCrossings': len(before_crossings - after_crossings),
          'intersectionCheck': 'transverse interior crossings; excludes coplanar contacts',
          'webProbesBefore': before_probes, 'webProbesAfter': after_probes, 'openWebProbes': open_count,
          'totalWebProbes': len(after_probes), 'toeSurfacesBefore': before_surfaces, 'toeSurfacesAfter': after_surfaces,
          'collapsedFaces': int(collapsed.sum()), 'integrity': integrity, 'warnings': warnings, 'candidateRequiresReview': True}
with open(os.path.join(args['out'], 'toe-polish.json'), 'w') as target:
    json.dump(result, target, indent=2)
