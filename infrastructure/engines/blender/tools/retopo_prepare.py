"""Inside Blender: the high-poly brought down to what QuadWild can take, its joints measured, rings cut around them as real edges, and those edges written as the
feature lines QuadWild follows, so the quads flow around shoulders, elbows, wrists, knees, ankles and the neck (p.39's "guide rings"). The rings around eyes and mouth
come from face landmarks on a front render, walked along the surface as shortest paths. Everything goes out as arrays for run.py."""
import bmesh
import bpy
import heapq
import json
import math
import mathutils
import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body
import pockets

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']


_began = time.time()


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)
    print(f'[prepare {time.time() - _began:.1f}s] {stage}', flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'])
objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
bpy.context.view_layer.objects.active = objects[0]
for obj in objects:
    obj.select_set(True)
if len(objects) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mesh = obj.data

# glTF splits vertices at every hard normal and UV seam: QuadWild needs one surface
welded = bmesh.new()
welded.from_mesh(mesh)
bmesh.ops.remove_doubles(welded, verts=welded.verts, dist=max(obj.dimensions) * 1e-6)
bmesh.ops.triangulate(welded, faces=welded.faces[:])
welded.to_mesh(mesh)
welded.free()
mesh.update()

# ---- The source, for fitting afterwards: area-weighted samples with their normals. The finest mesh there is (the refined one, before the voxels of the clean step smoothed it)
say('Sampling the source', 1, 6)


def arrays_of(data):
    data.calc_loop_triangles()
    vertices = np.empty(len(data.vertices) * 3, dtype=np.float64)
    data.vertices.foreach_get('co', vertices)
    faces = np.empty(len(data.loop_triangles) * 3, dtype=np.int64)
    data.loop_triangles.foreach_get('vertices', faces)
    return vertices.reshape(-1, 3), faces.reshape(-1, 3)


points, triangles = arrays_of(mesh)
sealed = (0, 0)
shaved = {'spikes': 0, 'spikeFaces': 0, 'spikesLeft': 0}
if args.get('seal', True) and not args.get('piece'):
    say('Closing the pockets', 1, 6)
    # (on the trunk only: fingers, toes, ears and hair have gaps of their own that are meant)
    frame = body.measure(points)
    sealed = pockets.seal(obj, frame['crotch'] - 0.06 * frame['height'], frame['neck_base'], frame['center_x'], frame['shoulder_reach'],
                          float(args.get('sealVoxel', 0.001)) * frame['height'], float(args.get('sealReach', 0.005)) * frame['height'])
    if sealed[0]:
        mesh = obj.data
        points, triangles = arrays_of(mesh)
    print(f'sealed {sealed[0]} faces of pockets, {sealed[1]} mouths capped', flush=True)
    try:
        shaved = pockets.shave_trunk(obj, frame, args)
    except Exception as error:
        shaved = {'spikes': 0, 'spikeFaces': 0, 'spikesLeft': 0}
        print(f'spikes were not looked for: {error}', flush=True)
    print(f"shaved {shaved['spikes']} spikes, {shaved['spikesLeft']} left after", flush=True)
    if shaved['spikeFaces']:
        mesh = obj.data
        points, triangles = arrays_of(mesh)
count = len(triangles)


def low_pass(positions, faces, rounds, lam=0.5, mu=-0.53):
    """Taubin's smoothing: the surface's fine ripple goes and its volume stays. Thirty thousand quads cannot follow every hair and wrinkle: chasing them breaks QuadWild's patches and crumples the fit,
    and the normal map carries them anyway. This is the form the quads are laid on."""
    pairs = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    count_v = len(positions)
    degree = np.maximum(np.bincount(pairs.ravel(), minlength=count_v), 1)
    current = positions.copy()
    for _ in range(rounds):
        for factor in (lam, mu):
            mean = np.stack([np.bincount(pairs[:, 0], current[pairs[:, 1], k], count_v) + np.bincount(pairs[:, 1], current[pairs[:, 0], k], count_v) for k in range(3)], axis=1) / degree[:, None]
            current = current + factor * (mean - current)
    return current


if int(args.get('smooth', 20)) > 0:
    say('Finding the form', 1, 6)
    points = low_pass(points, triangles, int(args.get('smooth', 20)))
    mesh.vertices.foreach_set('co', points.ravel())
    mesh.update()
if args.get('high') and os.path.exists(args['high']):
    known = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=args['high'])
    high = [o for o in bpy.data.objects if o not in known and o.type == 'MESH']
    source_points, source_triangles = [], []
    offset = 0
    for item in high:
        data = item.to_mesh()
        vertices, faces = arrays_of(data)
        world = np.array(item.matrix_world)
        source_points.append(vertices @ world[:3, :3].T + world[:3, 3])
        source_triangles.append(faces + offset)
        offset += len(vertices)
        item.to_mesh_clear()
    for item in [o for o in bpy.data.objects if o not in known]:
        bpy.data.objects.remove(item, do_unlink=True)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    corner = np.concatenate(source_points)[np.concatenate(source_triangles)]
else:
    corner = points[triangles]
cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
area = np.linalg.norm(cross, axis=1) / 2
keep = area > 0
corner, cross, area = corner[keep], cross[keep], area[keep]
rng = np.random.default_rng(3)
chosen = rng.choice(len(area), size=min(int(args.get('samples', 1500000)), max(len(area) * 3, 1)), p=area / area.sum())
u, v = rng.random(len(chosen)), rng.random(len(chosen))
flip = u + v > 1
u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
sample_pos = corner[chosen, 0] + u[:, None] * (corner[chosen, 1] - corner[chosen, 0]) + v[:, None] * (corner[chosen, 2] - corner[chosen, 0])
sample_nrm = cross[chosen] / np.maximum(np.linalg.norm(cross[chosen], axis=1, keepdims=True), 1e-30)
sample_area = np.full(len(chosen), area.sum() / len(chosen))

say('Measuring the body', 2, 6)
# a piece of clothing has no joints to measure: its edges are its guide lines
marks = {'center_x': float(points[:, 0].mean()), 'height': float(np.ptp(points[:, 2]))} if args.get('piece') else body.measure(points)

# ---- Down to QuadWild's size
target = int(args.get('working', 240000))
if count > target:
    say('Bringing the mesh down', 3, 6)
    modifier = obj.modifiers.new('down', 'DECIMATE')
    modifier.ratio = target / count
    bpy.ops.object.modifier_apply(modifier='down')
    mesh = obj.data

# ---- The rings, as edges
say('Cutting the guide rings', 4, 6)
bm = bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.triangulate(bm, faces=bm.faces[:])
cx = marks['center_x']
reach = 0.02 * marks['height']
planes = []
rings = args.get('rings', 'all')
for side in (1, -1) if rings != 'none' else ():
    for name, spread in (('shoulder_reach', (-1, 0, 1)), ('elbow_reach', (-1, 0, 1)), ('wrist_reach', (0,))):
        for offset in spread:
            planes.append(((cx + side * (marks[name] + offset * reach), 0, 0), (1, 0, 0), name))
    # the legs are cut one at a time below, by the same plane; a Z plane cuts both
for name, spread in (('knee', (-1, 0, 1)), ('ankle', (0,)), *((('neck', (0,)),) if rings == 'all' else ())) if rings != 'none' else ():
    for offset in spread:
        planes.append(((0, 0, marks[name] + offset * reach), (0, 0, 1), name))
marked = set()
for co, no, name in planes:
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    if no[0]:
        # an arm's plane cuts only the arm: nothing of the torso is that far out, and a shoulder's plane stays clear of the chest by construction
        pass
    done = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=no, use_snap_center=False, clear_outer=False, clear_inner=False, dist=1e-6)
    for element in done['geom_cut']:
        if isinstance(element, bmesh.types.BMEdge):
            marked.add(element)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    marked = {edge for edge in marked if edge.is_valid}
bm.verts.index_update()
bm.edges.index_update()
bm.faces.index_update()

# ---- Eyes and mouth: landmarks from the render; a missing face (a stylized one) leaves them out, and that is measured
say('Finding the face', 5, 6)
face_rings = 0
landmarks = None
path = args.get('faceLandmarks')
if path and os.path.exists(path):
    landmarks = json.load(open(path))
if landmarks:
    tree = mathutils.kdtree.KDTree(len(bm.verts))
    for vert in bm.verts:
        tree.insert(vert.co, vert.index)
    tree.balance()
    bm.verts.ensure_lookup_table()

    def walk(start, end):
        """The shortest path along edges from one vertex to another."""
        best = {start: 0.0}
        came = {}
        heap = [(0.0, start)]
        while heap:
            cost, at = heapq.heappop(heap)
            if at == end:
                break
            if cost > best[at]:
                continue
            for edge in bm.verts[at].link_edges:
                other = edge.other_vert(bm.verts[at]).index
                total = cost + edge.calc_length()
                if total < best.get(other, math.inf):
                    best[other] = total
                    came[other] = (at, edge)
                    heapq.heappush(heap, (total, other))
        out = []
        at = end
        while at in came:
            at, edge = came[at]
            out.append(edge)
        return out

    for contour in landmarks['contours']:
        ids = [tree.find(point)[1] for point in contour]
        for first, second in zip(ids, ids[1:] + ids[:1]):
            if first != second:
                marked.update(walk(first, second))
        face_rings += 1

# ---- Out
say('Writing the arrays', 6, 6)
vertices = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
faces = [f for f in bm.faces if len(f.verts) == 3]
tris = np.array([[v.index for v in f.verts] for f in faces], dtype=np.int64)
index_of = {f.index: i for i, f in enumerate(faces)}
lines = []
for edge in marked:
    if not edge.is_valid or len(edge.link_faces) != 2:
        continue
    first, second = edge.link_faces
    if first.index not in index_of or second.index not in index_of:
        continue
    fold = (second.calc_center_median() - first.calc_center_median()).dot(first.normal)
    kind = 0 if fold < 0 else 1
    for face in (first, second):
        ids = [v.index for v in face.verts]
        ends = {edge.verts[0].index, edge.verts[1].index}
        for side in range(3):
            if {ids[side], ids[(side + 1) % 3]} == ends:
                lines.append((kind, index_of[face.index], side))
                break
np.savez(f'{OUT}/prepared.npz', points=vertices, tris=tris, lines=np.array(lines, dtype=np.int64), sample_pos=sample_pos, sample_nrm=sample_nrm, sample_area=sample_area)
json.dump({'marks': marks, 'guideEdges': len(marked), 'faceRings': face_rings, 'sealedFaces': int(sealed[0]), 'sealedMouths': int(sealed[1]), 'spikes': int(shaved['spikes']), 'spikesLeft': int(shaved['spikesLeft']), 'workingTriangles': int(len(tris))}, open(f'{OUT}/prepared.json', 'w'))
bm.free()
