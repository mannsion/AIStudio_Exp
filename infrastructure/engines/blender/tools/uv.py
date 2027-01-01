"""Inside Blender: the research's hero UVs (p.47 step 9): seams + Minimum Stretch + Pack Islands. What it calls manual, done from the measured body (p.39): rings at the wrists, ankles, neck,
arm roots and leg tops, lines under the arms, inside the legs, down the sides and up the back of the head. No overlapping or mirrored islands: that is measured at the end."""
import bmesh
import bpy
from bpy_extras.bmesh_utils import bmesh_linked_uv_islands
import json
import math
import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body
from uv_quality import raster_coverage, validity

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


_clock = [time.time(), time.time()]


def tick(what):
    """One timing line per phase: seconds since the last one and since the start."""
    now = time.time()
    print(f'[uv {now - _clock[1]:.1f}s, total {now - _clock[0]:.1f}s] {what}', flush=True)
    _clock[1] = now


bpy.ops.wm.read_factory_settings(use_empty=True)
source = args['mesh']
if source.endswith('.obj'):
    bpy.ops.wm.obj_import(filepath=source, forward_axis='Y', up_axis='Z')
else:
    bpy.ops.import_scene.gltf(filepath=source)
objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
tick('imported')
bpy.context.view_layer.objects.active = objects[0]
for obj in objects:
    obj.select_set(True)
if len(objects) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mesh = obj.data
bm = bmesh.new()
bm.from_mesh(mesh)
bm.verts.ensure_lookup_table()
bm.edges.ensure_lookup_table()
points = np.array([v.co[:] for v in bm.verts])
# the joints measured on the dense source, when retopology kept them; the low-poly's few vertices measure them less well
marks = json.load(open(args['marks'])) if args.get('marks') else body.measure(points)
cx = marks['center_x']
say('Finding the seams', 1, 4)
tick('loaded, bmesh, points, marks')

# nothing a face with no area can do for a layout: it only stretches it without limit
bmesh.ops.dissolve_degenerate(bm, dist=marks['height'] * 1e-6, edges=bm.edges[:])
bm.verts.ensure_lookup_table()
bm.edges.ensure_lookup_table()
bm.faces.ensure_lookup_table()
bm.faces.index_update()

# ---- Seams the way a pattern maker cuts: rings where parts of the body join, each the shortest loop around the join with valleys cheaper than ridges, so it falls where a cuff meets a
# hand or a collar meets a neck; then one line along each part, on its hidden side, to open it. Every island ends up a disk.
count = len(bm.faces)
vertex = np.array([v.co[:] for v in bm.verts])
center = np.array([f.calc_center_median()[:] for f in bm.faces])
normal = np.array([f.normal[:] for f in bm.faces])
x, y, z = center[:, 0] - cx, center[:, 1], center[:, 2]
reach = np.abs(x)
side = np.where(x >= 0, 1, -1)
vx, vy, vz = vertex[:, 0] - cx, vertex[:, 1], vertex[:, 2]
vreach = np.abs(vx)
height = marks['height']
weight = np.zeros(len(bm.edges))
face_links = [[] for _ in range(count)]
vert_links = [[] for _ in range(len(bm.verts))]
for edge in bm.edges:
    length = edge.calc_length()
    a, b = edge.verts[0].index, edge.verts[1].index
    vert_links[a].append((b, edge.index, length))
    vert_links[b].append((a, edge.index, length))
    weight[edge.index] = max(length, 1e-9)
    if len(edge.link_faces) == 2:
        f, g = edge.link_faces[0].index, edge.link_faces[1].index
        face_links[f].append((g, edge.index))
        face_links[g].append((f, edge.index))
        angle = edge.calc_face_angle_signed(0.0)  # negative where the surface folds inward
        weight[edge.index] *= 1 - 0.6 * min(max(-angle, 0.0) / 1.0, 1.0)
seam = np.zeros(len(bm.edges), dtype=bool)
for edge in bm.edges:
    if len(edge.link_faces) != 2:
        seam[edge.index] = True
tick('adjacency built')


def flood(seed, allowed):
    """The faces reached from `seed` across edges that are no seam, staying in `allowed`."""
    reached = np.zeros(count, dtype=bool)
    if seed is None or not allowed[seed]:
        return reached
    stack = [seed]
    reached[seed] = True
    while stack:
        f = stack.pop()
        for g, e in face_links[f]:
            if allowed[g] and not reached[g] and not seam[e]:
                reached[g] = True
                stack.append(g)
    return reached


def nearest_face(px, py, pz, mask):
    ids = np.nonzero(mask)[0]
    if not len(ids):
        return None
    return int(ids[np.argmin((x[ids] - px) ** 2 + (y[ids] - py) ** 2 + (z[ids] - pz) ** 2)])


def cut_ring(source, free):
    """The cheapest set of edges between `source` and everything outside it and `free`: Dinic's max flow over the free faces."""
    ids = np.nonzero(free & ~source)[0]
    number = {int(f): i for i, f in enumerate(ids)}
    n = len(ids)
    S, T = n, n + 1
    head = [[] for _ in range(n + 2)]
    target, capacity = [], []

    def add(u, v, forward, backward):
        head[u].append(len(target))
        target.append(v)
        capacity.append(forward)
        head[v].append(len(target))
        target.append(u)
        capacity.append(backward)

    for f, i in number.items():
        for g, e in face_links[f]:
            if seam[e]:
                continue
            w = float(weight[e])
            j = number.get(g)
            if j is not None:
                if j > i:
                    add(i, j, w, w)
            elif source[g]:
                add(S, i, w, 0.0)
            else:
                add(i, T, w, 0.0)
    while True:
        level = [-1] * (n + 2)
        level[S] = 0
        queue = [S]
        for u in queue:
            for k in head[u]:
                if capacity[k] > 1e-12 and level[target[k]] < 0:
                    level[target[k]] = level[u] + 1
                    queue.append(target[k])
        if level[T] < 0:
            break
        pointer = [0] * (n + 2)
        while True:
            # one blocking path, walked without recursion
            path, u = [], S
            while u != T:
                advanced = False
                while pointer[u] < len(head[u]):
                    k = head[u][pointer[u]]
                    if capacity[k] > 1e-12 and level[target[k]] == level[u] + 1:
                        path.append(k)
                        u = target[k]
                        advanced = True
                        break
                    pointer[u] += 1
                if not advanced:
                    if not path:
                        break
                    k = path.pop()
                    u = target[k ^ 1]
                    pointer[u] += 1
            if u != T:
                break
            amount = min(capacity[k] for k in path)
            for k in path:
                capacity[k] -= amount
                capacity[k ^ 1] += amount
    seen = [False] * (n + 2)
    seen[S] = True
    queue = [S]
    for u in queue:
        for k in head[u]:
            if capacity[k] > 1e-12 and not seen[target[k]]:
                seen[target[k]] = True
                queue.append(target[k])
    inside = source.copy()
    for f, i in number.items():
        if seen[i]:
            inside[f] = True
    cut = []
    for f in np.nonzero(inside)[0]:
        for g, e in face_links[int(f)]:
            if not inside[g] and not seam[e]:
                seam[e] = True
                cut.append(e)
    return cut


def walk(start, goal, allowed, penalty):
    """The cheapest path of edges from one vertex to another: longer where `penalty` says the line should not go."""
    import heapq
    best = {start: 0.0}
    back = {}
    queue = [(0.0, start)]
    while queue:
        cost, u = heapq.heappop(queue)
        if u == goal:
            break
        if cost > best[u]:
            continue
        for v, e, length in vert_links[u]:
            if not allowed[v]:
                continue
            value = cost + length * (1 + penalty[v])
            if value < best.get(v, 1e300):
                best[v] = value
                back[v] = (u, e)
                heapq.heappush(queue, (value, v))
    if goal not in back and goal != start:
        return False
    u = goal
    while u != start:
        u, e = back[u]
        seam[e] = True
    return True


def verts_of(faces):
    mask = np.zeros(len(bm.verts), dtype=bool)
    for f in np.nonzero(faces)[0]:
        for v in bm.faces[int(f)].verts:
            mask[v.index] = True
    return mask


def rim_of(faces):
    """The vertices of a part that lie on one of its seams."""
    mask = np.zeros(len(bm.verts), dtype=bool)
    for f in np.nonzero(faces)[0]:
        for e in bm.faces[int(f)].edges:
            if seam[e.index]:
                mask[e.verts[0].index] = True
                mask[e.verts[1].index] = True
    return mask


def along(values, position, bins, keep_high):
    """For a band of positions: the highest or lowest value in each, as a smooth curve over `position`."""
    low, high = position.min(), position.max()
    edges = np.linspace(low, high, bins + 1)
    index = np.clip(np.searchsorted(edges, position) - 1, 0, bins - 1)
    table = np.full(bins, np.nan)
    for i in range(bins):
        part = values[index == i]
        if len(part):
            table[i] = part.max() if keep_high else part.min()
    known = ~np.isnan(table)
    table = np.interp(np.arange(bins), np.nonzero(known)[0], table[known]) if known.any() else np.zeros(bins)
    return lambda where: table[np.clip(np.searchsorted(edges, where) - 1, 0, bins - 1)]


everything = np.ones(count, dtype=bool)
crown = int(np.argmax(np.where(reach < marks['shoulder_reach'], z, -np.inf)))
chest = nearest_face(0, np.median(y[(z > marks['crotch']) & (z < marks['neck']) & (reach < marks['shoulder_reach'])]), (marks['neck'] + marks['crotch']) / 2, reach < marks['shoulder_reach'])
seeds = {'head': crown, 'torso': chest}
band = height * 0.03
slim = height * 0.02
rings = 0

# neck
# under the chin, above the shoulders: the seam never crosses the face
neck_top = marks.get('chin', marks['neck'] + slim)
neck_bottom = marks.get('neck_base', marks['neck'] - slim)
cut_ring(flood(crown, z > neck_top), (z <= neck_top) & (z >= neck_bottom - slim * 0.5) & (reach < marks['shoulder_reach']))
for s, name in ((1, 'l'), (-1, 'r')):
    mine = side == s
    fingertip = int(np.argmax(np.where(mine, reach, -np.inf)))
    elbow = nearest_face(s * marks['elbow_reach'], np.median(y[mine & (np.abs(reach - marks['elbow_reach']) < slim)]) if (mine & (np.abs(reach - marks['elbow_reach']) < slim)).any() else 0, marks['arm_height'], mine)
    lowest = int(np.argmin(np.where(mine & (reach < marks['shoulder_reach']), z, np.inf)))
    leg_ring = mine & (np.abs(z - marks['knee']) < slim) & (reach < marks['shoulder_reach'])
    knee = nearest_face(s * float(np.median(reach[leg_ring])) if leg_ring.any() else s * marks['shoulder_reach'] * 0.5, np.median(y[leg_ring]) if leg_ring.any() else 0, marks['knee'], mine)
    seeds.update({f'hand_{name}': fingertip, f'arm_{name}': elbow, f'foot_{name}': lowest, f'leg_{name}': knee})
    # wrist
    cut_ring(flood(fingertip, mine & (reach > marks['wrist_reach'] + slim * 0.5)), mine & (np.abs(reach - marks['wrist_reach']) <= slim))
    # arm root
    cut_ring(flood(elbow, mine & (reach > marks['shoulder_reach'] + band)), mine & (np.abs(reach - marks['shoulder_reach']) <= band))
    # ankle
    cut_ring(flood(lowest, mine & (z < marks['ankle'] - slim * 0.5) & (reach < marks['shoulder_reach'])), mine & (np.abs(z - marks['ankle']) <= slim) & (reach < marks['shoulder_reach']))
    # top of the leg
    cut_ring(flood(knee, mine & (z < marks['crotch'] - band * 0.6) & (reach < marks['shoulder_reach'])), (np.abs(z - marks['crotch']) <= band * 0.6) & (x * s > -band) & (reach < marks['shoulder_reach']))


def part(name):
    return flood(seeds[name], everything)


# ---- one line along each part, on its hidden side
lines = 0
tick('rings cut')
for s, name in ((1, 'l'), (-1, 'r')):
    # under the arm
    arm = part(f'arm_{name}')
    verts = verts_of(arm)
    rim = rim_of(arm) & verts
    if verts.any() and rim.any():
        low = along(vz[verts], vreach[verts], 40, False)
        thick = max(float(np.ptp(vz[verts])), height * 0.02)
        penalty = np.maximum(vz - low(vreach), 0) / thick * 12
        ids = np.nonzero(rim)[0]
        middle = (vreach[ids].min() + vreach[ids].max()) / 2
        inner, outer = ids[vreach[ids] < middle], ids[vreach[ids] >= middle]
        if len(inner) and len(outer):
            lines += walk(int(inner[np.argmin(vz[inner])]), int(outer[np.argmin(vz[outer])]), verts, penalty)
    # inside the leg
    leg = part(f'leg_{name}')
    verts = verts_of(leg)
    rim = rim_of(leg) & verts
    if verts.any() and rim.any():
        inner_line = along(vreach[verts], vz[verts], 40, False)
        thick = max(float(np.ptp(vreach[verts])), height * 0.02)
        penalty = np.maximum(vreach - inner_line(vz), 0) / thick * 12
        ids = np.nonzero(rim)[0]
        middle = (vz[ids].min() + vz[ids].max()) / 2
        top, bottom = ids[vz[ids] >= middle], ids[vz[ids] < middle]
        if len(top) and len(bottom):
            lines += walk(int(top[np.argmin(vreach[top])]), int(bottom[np.argmin(vreach[bottom])]), verts, penalty)

# the torso opens into a front and a back along its sides and over its shoulders, and through the crotch
torso = part('torso')
torso_verts = verts_of(torso)
torso_rim = rim_of(torso) & torso_verts
ids = np.nonzero(torso_rim)[0]
hip_inner = {}
if len(ids):
    span = np.ptp(vz[torso_verts])
    for s, name in ((1, 'l'), (-1, 'r')):
        mine = torso_verts & (vx * s > 0)
        rim = ids[(vx[ids] * s > 0)]
        if not len(rim) or not mine.any():
            continue
        shoulder_ring = rim[vreach[rim] > marks['shoulder_reach'] - band * 1.5]
        neck_ring = rim[(vz[rim] > marks.get('neck_base', marks['neck']) - band) & (vreach[rim] < marks['shoulder_reach'] - band * 1.5)]
        hip_ring = rim[vz[rim] < marks['crotch'] + band * 1.5]
        if len(shoulder_ring) and len(hip_ring):
            high_line = along(vreach[mine], vz[mine], 30, True)
            penalty = np.maximum(high_line(vz) - vreach, 0) / max(marks['shoulder_reach'], 1e-6) * 14
            lines += walk(int(shoulder_ring[np.argmin(vz[shoulder_ring])]), int(hip_ring[np.argmax(vreach[hip_ring])]), mine, penalty)
        if len(shoulder_ring) and len(neck_ring):
            top_line = along(vz[mine], vreach[mine], 30, True)
            penalty = np.maximum(top_line(vreach) - vz, 0) / max(marks['neck'] - marks['crotch'], 1e-6) * 14
            lines += walk(int(neck_ring[np.argmax(vreach[neck_ring])]), int(shoulder_ring[np.argmax(vz[shoulder_ring])]), mine, penalty)
        if len(hip_ring):
            hip_inner[s] = int(hip_ring[np.argmin(vreach[hip_ring])])
    if len(hip_inner) == 2:
        lines += walk(hip_inner[1], hip_inner[-1], torso_verts, np.zeros(len(vertex)))

# the face apart from the back of the head, along a line behind the ears: a mask and a cap. It is what an artist cuts: a whole head is too round to flatten, and whatever is torn in the hair then cannot spoil the face
head = part('head')
if head.sum() > 200:
    head_low, head_high = float(np.percentile(y[head], 2)), float(np.percentile(y[head], 98))
    head_middle = (head_low + head_high) / 2
    head_band = (head_high - head_low) * 0.08
    cut_ring(head & (y < head_middle - head_band), head & (np.abs(y - head_middle) <= head_band))
    seeds['face'] = int(np.nonzero(head)[0][np.argmin(y[head])])
    behind = head & ~part('face')
    if behind.any():
        seeds['head'] = int(np.nonzero(behind)[0][np.argmax(z[behind])])
# up the back of the head
head = part('head')
head_verts = verts_of(head)
rim = np.nonzero(rim_of(head) & head_verts)[0]
if len(rim):
    top = int(np.argmax(np.where(head_verts, vz, -np.inf)))
    middle_y = float(np.median(vy[head_verts]))
    width = max(float(np.ptp(vx[head_verts])), 1e-6)
    penalty = np.abs(vx) / width * 12 + (vy < middle_y) * 50.0
    lines += walk(int(rim[np.argmax(vy[rim])]), top, head_verts, penalty)

# ---- hands and feet: top from bottom along the outline, the way a glove and a shoe are cut
tick('lines walked')
for s, name in ((1, 'l'), (-1, 'r')):
    hand = part(f'hand_{name}')
    if hand.sum() > 8:
        points_h = center[hand] - center[hand].mean(axis=0)
        axis = np.linalg.svd(points_h - points_h.mean(axis=0), full_matrices=False)[2][2]
        upper = normal.dot(axis) >= 0
        for _ in range(3):
            changed = upper.copy()
            for f in np.nonzero(hand)[0]:
                around = [g for g, e in face_links[int(f)] if hand[g] and not seam[e]]
                if len(around) >= 3:
                    votes = sum(1 if upper[g] else -1 for g in around)
                    if votes * 2 > len(around):
                        changed[f] = True
                    elif -votes * 2 > len(around):
                        changed[f] = False
            upper = changed
        for f in np.nonzero(hand)[0]:
            for g, e in face_links[int(f)]:
                if hand[g] and upper[f] != upper[g]:
                    seam[e] = True
    foot = part(f'foot_{name}')
    if foot.sum() > 8:
        floor = float(z[foot].min())
        foot_height = float(np.ptp(z[foot]))
        sole = foot & (normal[:, 2] < -0.6) & (z < floor + foot_height * 0.2)
        if sole.any():
            biggest = None
            remaining = sole.copy()
            while remaining.any():
                piece = flood(int(np.argmax(remaining)), sole)
                remaining &= ~piece
                if biggest is None or piece.sum() > biggest.sum():
                    biggest = piece
            cut_ring(biggest, foot & (z < floor + foot_height * 0.4))
            upper_part = foot & ~flood(int(np.argmax(biggest)), everything)
            verts = verts_of(upper_part)
            rim = np.nonzero(rim_of(upper_part) & verts)[0]
            if len(rim):
                middle = (vz[rim].min() + vz[rim].max()) / 2
                top, bottom = rim[vz[rim] >= middle], rim[vz[rim] < middle]
                if len(top) and len(bottom):
                    back_line = along(vy[verts], vz[verts], 20, True)
                    penalty = np.maximum(back_line(vz) - vy, 0) / max(float(np.ptp(vy[verts])), 1e-6) * 12
                    lines += walk(int(top[np.argmax(vy[top])]), int(bottom[np.argmax(vy[bottom])]), verts, penalty)

tick('hands/feet done')
# ---- whatever is not a disk yet (a strap, a hole, a loose piece): the leaves of a dual spanning tree's complement, pruned back, are the fewest cuts that make it one
done = np.zeros(count, dtype=bool)
extra_cuts = 0
closed_pieces = 0
for start in range(count):
    if done[start]:
        continue
    done[start] = True
    queue = [start]
    tree_edges = set()
    for f in queue:
        for g, e in face_links[f]:
            if not seam[e] and not done[g]:
                done[g] = True
                tree_edges.add(e)
                queue.append(g)
    island = set(queue)
    candidates = {}
    has_boundary = False
    for f in queue:
        for e_obj in bm.faces[f].edges:
            e = e_obj.index
            if seam[e]:
                has_boundary = True
            elif e not in tree_edges:
                candidates[e] = (e_obj.verts[0].index, e_obj.verts[1].index)
    if not candidates and has_boundary:
        continue
    on_rim = set()
    for f in queue:
        for e_obj in bm.faces[f].edges:
            if seam[e_obj.index]:
                on_rim.add(e_obj.verts[0].index)
                on_rim.add(e_obj.verts[1].index)
    touching = {}
    for e, (a, b) in candidates.items():
        touching.setdefault(a, set()).add(e)
        touching.setdefault(b, set()).add(e)
    leaves = [v for v, es in touching.items() if len(es) == 1 and v not in on_rim]
    while leaves:
        v = leaves.pop()
        es = touching.get(v)
        if not es or len(es) != 1:
            continue
        e = next(iter(es))
        a, b = candidates.pop(e)
        for w in (a, b):
            touching[w].discard(e)
            if len(touching[w]) == 1 and w not in on_rim:
                leaves.append(w)
    if not has_boundary and not candidates:
        # a closed ball: opened along its longest walk from one point
        closed_pieces += 1
        points_f = sorted({v.index for f in queue for v in bm.faces[f].verts})
        far = max(points_f, key=lambda v: ((vertex[v] - vertex[points_f[0]]) ** 2).sum())
        mask = np.zeros(len(vertex), dtype=bool)
        mask[points_f] = True
        walk(points_f[0], far, mask, np.zeros(len(vertex)))
    if candidates:
        print(f'island of {len(queue)} faces around z={z[queue].mean():.3f}, x={x[queue].mean():.3f}: {len(candidates)} extra cuts', flush=True)
    for e in candidates:
        seam[e] = True
        extra_cuts += 1

for edge in bm.edges:
    edge.seam = bool(seam[edge.index])
seam_count = int(seam.sum())
# what each face is, for the map's density
labels_after = np.zeros(count, dtype=np.int64)
for name, code in (('face' if 'face' in seeds else 'head', 3), ('hand_l', 12), ('hand_r', 22)):
    labels_after[part(name)] = code
labels_after = labels_after.tolist()
parts_found = {name: int(part(name).sum()) for name in seeds}
tick('extra cuts + labels')
print(f'parts {parts_found}, {lines} lines, {extra_cuts} extra cuts, {closed_pieces} closed pieces', flush=True)
bm.to_mesh(mesh)
bm.free()

say('Unwrapping', 2, 4)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
if not mesh.uv_layers:
    mesh.uv_layers.new(name='UVMap')
tick('edit mode entered')
method = args.get('method', 'MINIMUM_STRETCH')
if method == 'MINIMUM_STRETCH':
    # It starts from a circle and relaxes, a round costing as much as the faces it works on. Torso, limbs and head are disks that are flat within a few rounds; fingers and toes are thin and
    # stay crumpled in the circle for hundreds. So the hands (and the feet) are solved alone for as long as they need, which is cheap with so few faces, and everything else for a few rounds. Flips are refused outright
    edit = bmesh.from_edit_mesh(mesh)
    edit.faces.ensure_lookup_table()
    slender = np.array([labels_after[face.index] in (12, 22) for face in edit.faces] if len(labels_after) == len(edit.faces) else [False] * len(edit.faces))
    foot_faces = np.zeros(len(edit.faces), dtype=bool)
    for name in ('foot_l', 'foot_r'):
        if name in seeds:
            foot_faces |= part(name)
    slender |= foot_faces
    quick = int(args.get('bodyIterations', 25))
    slow = int(args.get('slenderIterations', 300))
    for face in edit.faces:
        face.select = False
    for face, thin in zip(edit.faces, slender):
        if thin:
            face.select = True
    bmesh.update_edit_mesh(mesh)
    if slender.any():
        bpy.ops.uv.unwrap(method=method, margin=0.002, correct_aspect=True, iterations=slow, no_flip=True)
        tick(f'hands and feet unwrapped ({int(slender.sum())} faces, {slow} rounds)')
    edit = bmesh.from_edit_mesh(mesh)
    for face, thin in zip(edit.faces, slender):
        face.select = not thin
    bmesh.update_edit_mesh(mesh)
    if (~slender).any():
        bpy.ops.uv.unwrap(method=method, margin=0.002, correct_aspect=True, iterations=quick, no_flip=True)
    bpy.ops.mesh.select_all(action='SELECT')
else:
    bpy.ops.uv.unwrap(method=method, margin=0.002, correct_aspect=True)
say('Packing the islands', 3, 4)
tick('unwrap done')


def islands_now():
    edit = bmesh.from_edit_mesh(mesh)
    layer = edit.loops.layers.uv.active
    return edit, layer, bmesh_linked_uv_islands(edit, layer)


def ratio_of(face, layer):
    """How much of the layout one face takes for its size on the body."""
    points = [loop[layer].uv for loop in face.loops]
    area = abs(sum(points[i].x * points[(i + 1) % len(points)].y - points[(i + 1) % len(points)].x * points[i].y for i in range(len(points)))) / 2
    return area / max(face.calc_area(), 1e-12)


# what Minimum Stretch could not relax (it stays the circle it starts from) gets angle-based flattening, which has no boundary to keep
edit, layer, islands = islands_now()
retried = 0
bpy.ops.mesh.select_all(action='DESELECT')
for island in islands:
    if len(island) < 8:
        continue
    ratios = np.array([ratio_of(face, layer) for face in island])
    # against the island's own scale: one that collapsed has most of its faces at nothing, and only a few holding all of its area
    sizes = np.array([face.calc_area() for face in island])
    scale = (ratios * sizes).sum() / max(sizes.sum(), 1e-12)
    low, high = np.percentile(ratios, [5, 95])
    # (an island it could not solve at all is left at nothing)
    collapsed = scale < 1e-9 or float((ratios < 0.02 * scale).mean()) > float(args.get('retryCollapsed', 0.15))
    print(f'island of {len(island)} faces: scale {scale:.3g}, ratios {low:.3g} to {high:.3g}, collapsed {collapsed}', flush=True)
    if collapsed or high / max(low, 1e-12) > float(args.get('retryStretch', 8)):
        for face in island:
            face.select = True
        retried += 1
bmesh.update_edit_mesh(mesh)
if retried:
    bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.002, correct_aspect=True)
tick('retry pass')


def signed_of(face, layer):
    points = [loop[layer].uv for loop in face.loops]
    return sum(points[i].x * points[(i + 1) % len(points)].y - points[(i + 1) % len(points)].x * points[i].y for i in range(len(points))) / 2


# an island neither way can lay flat (a head of hair in locks, with tunnels, folds and pieces behind pieces) comes out folded over itself, and what is painted on one fold shows on the other.
# Its folded and crushed faces are cut into flat charts by the way they look: more seams, where nobody sees them, and every face with room of its own. What lay flat (the face under a fringe) stays one island
edit, layer, islands = islands_now()
bpy.ops.mesh.select_all(action='DESELECT')
charted = 0
for island in islands:
    if len(island) < 8:
        continue
    ratios = np.array([ratio_of(face, layer) for face in island])
    sizes = np.array([face.calc_area() for face in island])
    signs = np.array([signed_of(face, layer) for face in island])
    way = 1.0 if float((signs * sizes).sum()) >= 0 else -1.0
    folded = float(sizes[signs * way < 0].sum() / max(sizes.sum(), 1e-12))
    scale = (ratios * sizes).sum() / max(sizes.sum(), 1e-12)
    low, high = np.percentile(ratios, [5, 95])
    collapsed = scale < 1e-9 or float((ratios < 0.02 * scale).mean()) > float(args.get('retryCollapsed', 0.15))
    if not (collapsed or folded > float(args.get('chartFolded', 0.01)) or high / max(low, 1e-12) > float(args.get('chartStretch', 12))):
        continue
    # the face stays one island whatever its state: the Face step sews its eyes and mouth into the chart around them, and seams across a cheek show
    if len(labels_after) == len(edit.faces) and float(np.mean([labels_after[face.index] == 3 for face in island])) > 0.5:
        print(f'island of {len(island)} faces is the face: kept whole (folded {folded:.3f}, ratios {low:.3g} to {high:.3g})', flush=True)
        continue
    middle = float(np.median(ratios[ratios > 0])) if (ratios > 0).any() else 0.0
    bad = (signs * way <= 0) | (ratios < middle / 4) | (ratios > middle * 4)
    number = {face: index for index, face in enumerate(island)}
    near = [[number[other] for edge in face.edges for other in edge.link_faces if other is not face and other in number] for face in island]
    # a fold bends its neighbours too: three rings around it go with it
    for _ in range(3):
        grown = bad.copy()
        for index in np.nonzero(~bad)[0]:
            if any(bad[other] for other in near[index]):
                grown[index] = True
        bad = grown
    # what is left stays only in pieces big enough to be worth an island
    keep = ~bad
    seen = np.zeros(len(island), dtype=bool)
    for first in np.nonzero(keep)[0]:
        if seen[first]:
            continue
        piece, stack = [first], [first]
        seen[first] = True
        while stack:
            at = stack.pop()
            for other in near[at]:
                if keep[other] and not seen[other]:
                    seen[other] = True
                    piece.append(other)
                    stack.append(other)
        if len(piece) < int(args.get('chartKeep', 400)):
            keep[piece] = False
    # and only when those pieces do not lie on one another in the layout
    if keep.any():
        corners = []
        for index in np.nonzero(keep)[0]:
            points = [loop[layer].uv[:] for loop in island[index].loops]
            corners.extend([points[0], points[k], points[k + 1]] for k in range(1, len(points) - 1))
        corners = np.array(corners, dtype=np.float64)
        low_corner, high_corner = corners.reshape(-1, 2).min(axis=0), corners.reshape(-1, 2).max(axis=0)
        corners = (corners - low_corner) / max(float((high_corner - low_corner).max()), 1e-12)
        covered, over = raster_coverage(corners, 768)
        if over > 0.02 * max(covered, 1):
            keep[:] = False
    print(f'island of {len(island)} faces: folded {folded:.3f}, ratios {low:.3g} to {high:.3g}, collapsed {collapsed}: {int((~keep).sum())} faces cut into charts, {int(keep.sum())} kept', flush=True)
    for index in np.nonzero(~keep)[0]:
        island[index].select = True
    charted += 1
bmesh.update_edit_mesh(mesh)
if charted:
    bpy.ops.uv.smart_project(angle_limit=math.radians(float(args.get('chartAngle', 66))), island_margin=0.001, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
tick('chart pass')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
# every island at one scale in the layout, as it is on the body
bpy.ops.uv.average_islands_scale()
tick('average scale')
# an island of a few sliver faces can come out of that any size: it is brought to the scale of the others
edit, layer, islands = islands_now()
areas = [(island, sum(face.calc_area() for face in island)) for island in islands]
scales = []
for island, area3d in areas:
    uv_area = sum(ratio_of(face, layer) * face.calc_area() for face in island)
    scales.append(uv_area / max(area3d, 1e-12))
common = float(np.median(scales))
for (island, _), scale in zip(areas, scales):
    if scale > common * 3:
        factor = (common / scale) ** 0.5
        loops = [loop for face in island for loop in face.loops]
        middle = sum((loop[layer].uv for loop in loops), start=loops[0][layer].uv * 0) / len(loops)
        for loop in loops:
            loop[layer].uv = middle + (loop[layer].uv - middle) * factor
# a few folded faces can throw one corner far away, and packing then shrinks everything else to fit that one line: such an island is laid flat along its own normal, at the others' scale
for island, area3d in areas:
    corners = [loop[layer].uv for face in island for loop in face.loops]
    across = ((max(uv.x for uv in corners) - min(uv.x for uv in corners)) ** 2 + (max(uv.y for uv in corners) - min(uv.y for uv in corners)) ** 2) ** 0.5
    if across > 8 * (common * max(area3d, 1e-12)) ** 0.5:
        facing = sum((face.normal * face.calc_area() for face in island), start=island[0].normal * 0)
        facing = facing.normalized() if facing.length > 1e-12 else island[0].normal
        one = facing.orthogonal().normalized()
        two = facing.cross(one)
        size = common ** 0.5
        for face in island:
            for loop in face.loops:
                loop[layer].uv = (loop.vert.co.dot(one) * size, loop.vert.co.dot(two) * size)
# a mirrored island reads its texture backwards (the research forbids them, and UltraTex with them): turned over where most of it runs the wrong way
for island, _ in areas:
    loops_of = [[loop[layer].uv for loop in face.loops] for face in island]
    signed = sum(sum(points[i].x * points[(i + 1) % len(points)].y - points[(i + 1) % len(points)].x * points[i].y for i in range(len(points))) for points in loops_of)
    if signed < 0:
        middle = sum(uv.x for points in loops_of for uv in points) / max(sum(len(points) for points in loops_of), 1)
        for face in island:
            for loop in face.loops:
                loop[layer].uv.x = 2 * middle - loop[layer].uv.x
bmesh.update_edit_mesh(mesh)
tick('island fixes (scale, flat, mirror)')
# the face and hands given more of the map: they are what is looked at
bpy.ops.object.mode_set(mode='OBJECT')
denser = {3: float(args.get('faceDensity', 1.8)), 12: float(args.get('handDensity', 1.3)), 22: float(args.get('handDensity', 1.3))}
layer = mesh.uv_layers.active.data
for code, factor in denser.items():
    loops = [index for polygon in mesh.polygons if labels_after[polygon.index] == code for index in polygon.loop_indices]
    if not loops:
        continue
    coords = np.array([layer[index].uv[:] for index in loops])
    middle = coords.mean(axis=0)
    for index, value in zip(loops, middle + (coords - middle) * factor):
        layer[index].uv = value
tick('density')
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(rotate=True, margin=float(args.get('margin', 0.004)) * (0.4 if charted else 1.0), shape_method='CONCAVE', scale=True)
bpy.ops.object.mode_set(mode='OBJECT')
tick('packed')

# ---- Measured: overlaps by rasterizing the triangles, mirrored by their signed area, stretch by comparing areas
say('Checking the layout', 4, 4)
mesh.calc_loop_triangles()
uv = np.empty(len(mesh.loops) * 2)
mesh.uv_layers.active.data.foreach_get('uv', uv)
uv = uv.reshape(-1, 2)
triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
mesh.loop_triangles.foreach_get('loops', triangles)
triangles = triangles.reshape(-1, 3)
vertices = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
mesh.loop_triangles.foreach_get('vertices', vertices)
vertices = vertices.reshape(-1, 3)
corner = uv[triangles]
corner = np.nan_to_num(corner, nan=0.0, posinf=1.0, neginf=0.0)
signed = (corner[:, 1, 0] - corner[:, 0, 0]) * (corner[:, 2, 1] - corner[:, 0, 1]) - (corner[:, 2, 0] - corner[:, 0, 0]) * (corner[:, 1, 1] - corner[:, 0, 1])
mirrored = int((signed < 0).sum())
size = 2048
covered, overlap = raster_coverage(corner, size)
position = np.empty(len(mesh.vertices) * 3)
mesh.vertices.foreach_get('co', position)
position = position.reshape(-1, 3)[vertices]
area3d = np.linalg.norm(np.cross(position[:, 1] - position[:, 0], position[:, 2] - position[:, 0]), axis=1) / 2
quality = validity(uv[triangles], area3d)
ratio = np.abs(signed / 2) / np.maximum(area3d, 1e-20)
median = float(np.median(ratio[ratio > 0])) if (ratio > 0).any() else 1
stretch = float(np.percentile(np.maximum(ratio / median, median / np.maximum(ratio, 1e-20)), 95))

tick('measured')
json.dump({**quality, 'seamEdges': seam_count, 'islandsRetried': retried, 'islandsCharted': charted, 'uvCoverage': round(covered / size ** 2, 4), 'uvOverlap': round(overlap / max(covered, 1), 5), 'uvMirrored': mirrored, 'stretch95': round(stretch, 3), 'marks': marks}, open(f'{OUT}/uv.json', 'w'))

mesh.shade_smooth()
bpy.ops.wm.obj_export(filepath=f'{OUT}/quads.obj', export_materials=False, export_uv=True, export_normals=True, forward_axis='Y', up_axis='Z')
# smooth normals, and a plain material: without one trimesh, and so UltraTex's "keep existing UVs", reads no UVs at all and unwraps the mesh again
mesh.materials.append(bpy.data.materials.new('person'))
bpy.ops.export_scene.gltf(filepath=f'{OUT}/mesh.glb', export_format='GLB', export_yup=True, export_normals=True, export_materials='EXPORT', export_apply=False)

tick('exported')
