"""Trace selected pixels from the back inspection camera to exact UV coordinates."""
import json
import sys
import bpy
import mathutils
import numpy as np

sys.path.insert(0, '/engine')
sys.path.insert(0, '/engine/tools')
from gltf_import import import_connected

args = json.loads(sys.argv[sys.argv.index('--') + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
import_connected(args['mesh'])
objects = [item for item in bpy.context.scene.objects if item.type == 'MESH']
if len(objects) != 1:
    raise ValueError('Trace requires one textured mesh.')
obj = objects[0]
bpy.context.view_layer.update()
points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
low, high = points.min(axis=0), points.max(axis=0)
height = high[2] - low[2]
center = (low + high) / 2
reach = np.max(high - low)
target = mathutils.Vector((center[0], center[1], high[2] - .32 * height))
direction = mathutils.Vector((0, 1, 0))
rotation = (-direction).to_track_quat('-Z', 'Y')
camera = target + direction * reach * 3
scale = .30 * height
depsgraph = bpy.context.evaluated_depsgraph_get()
results = []
for x, y in args['pixels']:
    local = mathutils.Vector((((x + .5) / 1024 - .5) * scale, (.5 - (y + .5) / 1024) * scale, 0))
    origin = camera + rotation @ local
    hit, location, normal, index, hit_obj, matrix = bpy.context.scene.ray_cast(depsgraph, origin, rotation @ mathutils.Vector((0, 0, -1)))
    if not hit:
        results.append({'pixel': [x, y], 'hit': False})
        continue
    polygon = hit_obj.data.polygons[index]
    if len(polygon.vertices) != 3:
        raise ValueError('Trace requires triangulated faces.')
    vertices = [matrix @ hit_obj.data.vertices[i].co for i in polygon.vertices]
    p0, p1, p2 = vertices
    a, b, c = p1 - p0, p2 - p0, location - p0
    d00, d01, d11, d20, d21 = a.dot(a), a.dot(b), b.dot(b), c.dot(a), c.dot(b)
    denominator = d00 * d11 - d01 * d01
    w1 = (d11 * d20 - d01 * d21) / denominator
    w2 = (d00 * d21 - d01 * d20) / denominator
    uv = hit_obj.data.uv_layers.active.data
    uv_point = sum((uv[loop].uv * weight for loop, weight in zip(polygon.loop_indices, (1 - w1 - w2, w1, w2))), mathutils.Vector((0, 0)))
    results.append({'pixel': [x, y], 'hit': True, 'uv': list(uv_point), 'point': list(location), 'normal': list(normal), 'face': int(index)})
print('GARMENT_TRACE ' + json.dumps(results), flush=True)
