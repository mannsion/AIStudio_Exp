"""Development proof for the underwear: poses the finished GLB and measures, for every vertex of each Underwear_* mesh, how far it stands off the posed skin (signed, along the skin's normal), and where it goes inside.
usage: blender -b -P clothcheck.py -- args.json   args: mesh, out, poses (names)"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, '/engine/tools')
from base.posing import POSES, pose

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
scene = bpy.context.scene
rig = next(o for o in scene.objects if o.type == 'ARMATURE')
body = scene.objects['Body']
cloth = [o for o in scene.objects if o.name.startswith('Underwear_')]
report = {}
for name in args.get('poses') or ['rest', 'arms up', 'arms down', 'deep squat', 'wide stride', 'side lunge', 'bend forward', 'twist']:
    pose(rig, POSES[name])
    graph = bpy.context.evaluated_depsgraph_get()
    skin = body.evaluated_get(graph)
    mesh = skin.to_mesh()
    points = [skin.matrix_world @ v.co for v in mesh.vertices]
    polygons = [list(p.vertices) for p in mesh.polygons]
    tree = BVHTree.FromPolygons(points, polygons)
    skin.to_mesh_clear()
    report[name] = {}
    for piece in cloth:
        ev = piece.evaluated_get(graph)
        m = ev.to_mesh()
        gaps, spots = [], []
        # inner layer only: the vertices nearest the skin are the first half of the second block; measure them all and take the inner ones as the lower of each pair
        for v in m.vertices:
            p = ev.matrix_world @ v.co
            q, n, _, d = tree.find_nearest(p)
            if q is None:
                continue
            gaps.append(float((p - q).dot(n)))
            spots.append([round(c, 3) for c in p])
        ev.to_mesh_clear()
        gaps = np.array(gaps)
        half = len(gaps) // 2
        inner = gaps[half:] if len(gaps) % 2 == 0 else gaps
        report[name][piece.name] = {'min_mm': round(float(inner.min()) * 1000, 2), 'inside': int((inner < 0).sum()), 'below_0.5mm': int((inner < 0.0005).sum()), 'of': int(len(inner)), 'worst_at': spots[int(np.argmin(gaps))]}
os.makedirs(args['out'], exist_ok=True)
json.dump(report, open(f"{args['out']}/clothcheck.json", 'w'), indent=1)
print('CLOTHCHECK', json.dumps(report), flush=True)
