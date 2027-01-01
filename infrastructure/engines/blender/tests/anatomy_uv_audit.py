"""Inspect raster-overlap owners on an evaluated template UV layout."""
from collections import Counter
import sys

import bpy
import numpy as np

bpy.ops.wm.open_mainfile(filepath=sys.argv[sys.argv.index('--') + 1])
name = sys.argv[sys.argv.index('--') + 2] if len(sys.argv) > sys.argv.index('--') + 2 else None
human = bpy.data.objects.get(name) if name else next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.vertex_groups.get('body'))
graph = bpy.context.evaluated_depsgraph_get()
evaluated = human.evaluated_get(graph)
mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
mesh.calc_loop_triangles()
triangles = list(mesh.loop_triangles)
uv = mesh.uv_layers.active.data
size = int(sys.argv[sys.argv.index('--') + 3]) if len(sys.argv) > sys.argv.index('--') + 3 else 2048
owners = np.full((size, size), -1, dtype=np.int32)
conflicts = Counter()
for index, tri in enumerate(triangles):
    p = np.asarray([uv[loop].uv[:] for loop in tri.loops]) * size
    low = np.floor(p.min(axis=0)).astype(int).clip(0, size - 1)
    high = np.ceil(p.max(axis=0)).astype(int).clip(0, size - 1)
    x0, y0 = low
    x1, y1 = high
    if x1 <= x0 or y1 <= y0:
        continue
    x, y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
    a, b, c = p
    d0 = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
    d1 = (c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0])
    d2 = (a[0] - c[0]) * (y - c[1]) - (a[1] - c[1]) * (x - c[0])
    inside = ((d0 > 0) & (d1 > 0) & (d2 > 0)) | ((d0 < 0) & (d1 < 0) & (d2 < 0))
    region = owners[y0:y1, x0:x1]
    for row, col in np.argwhere(inside & (region >= 0)):
        other = region[row, col]
        shared = len(set(tri.vertices) & set(triangles[int(other)].vertices))
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        same_polygon = tri.polygon_index == triangles[int(other)].polygon_index
        conflicts[(shared, same_polygon)] += 1
    region[inside] = index
print('UV_OWNER_CONFLICTS', dict(conflicts), flush=True)
evaluated.to_mesh_clear()
