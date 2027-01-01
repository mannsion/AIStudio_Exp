"""Recheck recorded toe-web positions on a later mesh in the same frame."""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probes import web_probes, surface_probes

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
with open(args['report']) as source:
    report = json.load(source)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
objects = [item for item in bpy.context.scene.objects if item.type == 'MESH']
if not objects:
    raise ValueError('The mesh has no geometry to inspect.')
bpy.ops.object.select_all(action='DESELECT')
for item in objects:
    item.select_set(True)
bpy.context.view_layer.objects.active = objects[0]
if len(objects) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
points = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
obj.data.vertices.foreach_get('co', points)
points = points.reshape(-1, 3)
source_bounds = np.asarray(report['sourceBounds'], dtype=np.float64)
bounds = np.stack((points.min(axis=0), points.max(axis=0)))
height = float(report['height'])
frame_compatible = bool(np.max(np.abs(bounds - source_bounds)) <= height * .02)
webs = web_probes(obj, report['feet'], float(report['floor']), height) if frame_compatible else []
surfaces = surface_probes(obj, report['feet'], float(report['floor']), height) if frame_compatible else []
result = {'frameCompatible': frame_compatible, 'sourceBounds': source_bounds.tolist(), 'bounds': bounds.tolist(),
          'webProbes': webs, 'openProbes': sum(probe['open'] for probe in webs), 'totalProbes': len(webs),
          'allWebProbesOpen': bool(webs) and all(probe['open'] for probe in webs),
          'toeSurfaceProbes': surfaces,
          'scope': 'sampled vertical rays only; inspect feet and toes visually'}
with open(os.path.join(args['out'], 'toe-check.json'), 'w') as target:
    json.dump(result, target, indent=2)
