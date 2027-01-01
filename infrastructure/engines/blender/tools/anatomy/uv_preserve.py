"""Validate each authored material atlas without modifying the source mesh."""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uv_quality import raster_coverage, validity

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
surfaces = []
findings = []
layouts = []
atlases = {}
size = 2048
for obj in [o for o in bpy.context.scene.objects if o.type == 'MESH']:
    mesh = obj.data
    mesh.calc_loop_triangles()
    uv = mesh.uv_layers.active
    if uv is None:
        findings.append(f'{obj.name} has no UV layer')
        continue
    for material in sorted({triangle.material_index for triangle in mesh.loop_triangles}):
        triangles = [triangle for triangle in mesh.loop_triangles if triangle.material_index == material]
        corners = np.asarray([[uv.data[i].uv[:] for i in triangle.loops] for triangle in triangles], dtype=np.float64)
        points = np.asarray([[mesh.vertices[i].co[:] for i in triangle.vertices] for triangle in triangles], dtype=np.float64)
        area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) / 2
        material_name = mesh.materials[material].name if material < len(mesh.materials) and mesh.materials[material] else str(material)
        mat = mesh.materials[material] if material < len(mesh.materials) and mesh.materials[material] else None
        images = tuple(sorted(node.image.name for node in mat.node_tree.nodes if node.type == 'TEX_IMAGE' and node.image)) if mat and mat.use_nodes and mat.node_tree else ()
        key = ('images', images) if images else ('material', mat.name) if mat else ('object', obj.name, material)
        entry = atlases.setdefault(key, {'material': material_name, 'objects': [], 'corners': [], 'areas': []})
        entry['objects'].append(obj.name)
        entry['corners'].append(corners)
        entry['areas'].append(area)
for entry in atlases.values():
        corners = np.concatenate(entry['corners'])
        area = np.concatenate(entry['areas'])
        checked = validity(corners, area)
        covered, overlap = raster_coverage(corners, size)
        material_name = entry['material']
        local = checked['quality']['findings'][:]
        if overlap:
            local.append(f'{overlap} UV pixels overlap at {size} resolution')
        findings.extend(f'{material_name}: {item}' for item in local)
        surfaces.append({'objects': entry['objects'], 'material': material_name, 'triangles': len(corners),
                         'nonfinite': checked['uvNonfinite'], 'outside': checked['uvOutside'],
                         'degenerate': checked['uvDegenerate'], 'coveredPixels': covered, 'overlapPixels': overlap})
        layouts.append({'material': material_name, 'objects': entry['objects'], 'triangles': corners.tolist()})
if not surfaces:
    findings.append('No UV-mapped mesh surfaces were found')
quality = {'accepted': not findings, 'findings': findings}
with open(args['output'], 'w') as output:
    json.dump({'uv': {**quality, 'resolution': size, 'surfaces': surfaces}, 'quality': quality}, output)
if args.get('layouts'):
    with open(args['layouts'], 'w') as output:
        json.dump(layouts, output, separators=(',', ':'))
