"""A hairstyle as a wardrobe item: the hair solid (watertight/hairpiece.py) is unwrapped in Blender (hair_uv.py), painted from the haired views, skinned to the finished body's skeleton and written as an item glb.
Pure numpy and PIL here; Blender only unwraps. The glb is written by hand so that the body's skeleton is copied exactly: every joint with the body's own name, rest pose and hierarchy (the nodes and inverse bind matrices of the body's file, byte for byte),
plus `Spring_<n>_<k>` joints parented to the Head for what hangs. Everything above the jaw follows the Head rigidly; what hangs below it follows chains of spring joints, with smooth weights along each chain."""
import json
import math
import os
import struct
import subprocess
import time

import numpy as np

FOV = math.radians(20)
DISTANCE = 3.1192049980163574
VIEWS = (('view00_azim000', 0, 0), ('view01_azim090', 90, 0), ('view02_azim180', 180, 0), ('view03_azim270', 270, 0))
PERSON = 1.65


# ---- glb
def read_glb(path):
    data = open(path, 'rb').read()
    length = struct.unpack_from('<I', data, 8)[0]
    offset, doc, binary = 12, None, b''
    while offset < length:
        size, kind = struct.unpack_from('<II', data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        if kind == 0x4E4F534A:
            doc = json.loads(chunk.decode('utf-8'))
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + size
    return doc, binary


def accessor_array(doc, binary, index):
    accessor = doc['accessors'][index]
    view = doc['bufferViews'][accessor['bufferView']]
    count = accessor['count']
    components = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[accessor['type']]
    dtype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[accessor['componentType']]
    start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    return np.frombuffer(binary, dtype=dtype, count=count * components, offset=start).reshape(count, components)


def node_matrix(node):
    m = np.eye(4)
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = r * np.array(node.get('scale', [1, 1, 1]))[None, :]
    m[:3, 3] = node.get('translation', [0, 0, 0])
    return m


def skeleton_of(doc):
    """The body's joints: names, world rest matrices, parents (node indices), by node."""
    nodes = doc['nodes']
    parent = {}
    for index, node in enumerate(nodes):
        for child in node.get('children', []):
            parent[child] = index
    world = {}

    def up(index):
        if index not in world:
            local = node_matrix(nodes[index])
            world[index] = (up(parent[index]) @ local) if index in parent else local
        return world[index]
    for index in range(len(nodes)):
        up(index)
    return parent, world


# ---- the surface
def read_obj(path, uv=True):
    """Positions, uvs, and the faces' corners (position index, uv index; the position alone without uvs)."""
    positions, uvs, faces = [], [], []
    for line in open(path):
        if line.startswith('v '):
            positions.append([float(v) for v in line.split()[1:4]])
        elif line.startswith('vt '):
            uvs.append([float(v) for v in line.split()[1:3]])
        elif line.startswith('f '):
            corners = [c.split('/') for c in line.split()[1:]]
            faces.append([(int(c[0]) - 1, int(c[1]) - 1) for c in corners] if uv else [int(c[0]) - 1 for c in corners])
    return np.array(positions), np.array(uvs), faces


def load_mesh(path):
    """The vertices and triangles of the first mesh of a glb (a hair solid carries nothing else)."""
    doc, binary = read_glb(path)
    primitive = doc['meshes'][0]['primitives'][0]
    vertices = accessor_array(doc, binary, primitive['attributes']['POSITION']).astype(np.float64)
    triangles = accessor_array(doc, binary, primitive['indices']).astype(np.int64).reshape(-1, 3)
    return vertices, triangles


def face_normals(positions, triangles):
    a, b, c = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    return cross / np.maximum(2 * area, 1e-18)[:, None], area


def sample_surface(positions, triangles, count, seed=0):
    """`count` points spread over the triangles by area, and the triangle each lies on."""
    _, area = face_normals(positions, triangles)
    rng = np.random.default_rng(seed)
    owner = rng.choice(len(triangles), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    a, b, c = positions[triangles[owner, 0]], positions[triangles[owner, 1]], positions[triangles[owner, 2]]
    return a + u[:, None] * (b - a) + v[:, None] * (c - a), owner


def face_adjacency(triangles):
    """The pairs of triangles that share an edge."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    owner = np.tile(np.arange(len(triangles)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    same = (key[1:] == key[:-1]).all(axis=1)
    return np.stack([owner[:-1][same], owner[1:][same]], axis=1)


def surface_report(triangles):
    """Open edges (one face), non-manifold edges (more than two) and pinched vertices (the faces round a vertex fall into more than one fan)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    open_edges, bad_edges = int((count == 1).sum()), int((count > 2).sum())
    return {'openEdges': open_edges, 'nonManifoldEdges': bad_edges}


def split_pinched(positions, triangles):
    """A vertex whose faces fall into separate fans (joined through shared edges) becomes one vertex for each fan."""
    edge_faces = {}
    for f, tri in enumerate(triangles):
        for k in range(3):
            edge_faces.setdefault(tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3])))), []).append(f)
    parent = {}

    def find(x):
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(x, x) != root:
            parent[x], x = root, parent[x]
        return root
    for (u, w), faces in edge_faces.items():
        if len(faces) == 2:
            for v in (u, w):
                a, b = find((v, faces[0])), find((v, faces[1]))
                if a != b:
                    parent[a] = b
    fans = {}
    for f, tri in enumerate(triangles):
        for v in tri:
            fans.setdefault(int(v), set()).add(find((int(v), f)))
    split, extra, made = {}, [], 0
    for v, roots in fans.items():
        if len(roots) > 1:
            for root in sorted(roots)[1:]:
                split[root] = len(positions) + len(extra)
                extra.append(positions[v])
                made += 1
    if not split:
        return positions, triangles, 0
    triangles = triangles.copy()
    for f in range(len(triangles)):
        for k in range(3):
            root = find((int(triangles[f, k]), f))
            if root in split:
                triangles[f, k] = split[root]
    return np.concatenate([positions, np.array(extra)]), triangles, made


def fill_holes(positions, triangles, longest=200):
    """Each loop of open edges closed with a fan about its middle; every fan face takes its edge against the direction its neighbour has it (so a mesh with a few flipped faces is still closed consistently with them). Returns positions, triangles
    and how many loops."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    key = np.sort(edges, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = edges[count[inverse] == 1]
    directed = {tuple(sorted((int(a), int(b)))): (int(a), int(b)) for a, b in boundary}
    around = {}
    for (a, b) in directed:
        around.setdefault(a, []).append(b)
        around.setdefault(b, []).append(a)
    used, extra, new_vertices, filled = set(), [], [], 0
    for start in list(directed):
        if start in used:
            continue
        loop_edges, a, b = [start], start[0], start[1]
        used.add(start)
        previous, cur = a, b
        while cur != a and len(loop_edges) <= longest:
            options = [c for c in around.get(cur, []) if c != previous and tuple(sorted((cur, c))) not in used]
            if not options:
                break
            nxt = options[0]
            used.add(tuple(sorted((cur, nxt))))
            loop_edges.append(tuple(sorted((cur, nxt))))
            previous, cur = cur, nxt
        if cur == a and len(loop_edges) >= 3:
            vertices = sorted({v for e in loop_edges for v in e})
            centre = positions[vertices].mean(axis=0)
            index = len(positions) + len(new_vertices)
            new_vertices.append(centre)
            for e in loop_edges:
                x, y = directed[e]
                extra.append((y, x, index))
            filled += 1
    if extra:
        positions = np.concatenate([positions, np.array(new_vertices)])
        triangles = np.concatenate([triangles, np.array(extra, dtype=np.int64)])
    return positions, triangles, filled


def orient_faces(positions, triangles):
    """Every face wound the same way as its neighbours (a flood over the shared edges), and the whole outward (positive volume). Returns triangles and how many faces it flipped."""
    triangles = triangles.copy()
    edge_faces = {}
    for f, tri in enumerate(triangles):
        for k in range(3):
            edge_faces.setdefault(tuple(sorted((int(tri[k]), int(tri[(k + 1) % 3])))), []).append(f)
    seen = np.zeros(len(triangles), bool)
    flipped = 0
    for start in range(len(triangles)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            f = stack.pop()
            tri = triangles[f]
            for k in range(3):
                a, b = int(tri[k]), int(tri[(k + 1) % 3])
                for g in edge_faces[tuple(sorted((a, b)))]:
                    if g == f or seen[g]:
                        continue
                    other = triangles[g]
                    same = any((int(other[j]), int(other[(j + 1) % 3])) == (a, b) for j in range(3))
                    if same:
                        triangles[g] = other[::-1]
                        flipped += 1
                    seen[g] = True
                    stack.append(g)
    p = positions[triangles]
    volume = float(np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6
    if volume < 0:
        triangles = triangles[:, ::-1].copy()
    return triangles, flipped


def orient_by(positions, triangles, reference):
    """Every face wound to face the way the nearest part of the reference surface (the dense hair solid, wound outward by its construction) faces. Returns triangles and how many it flipped."""
    from scipy.spatial import cKDTree
    rv, rt = reference
    normal, area = face_normals(rv, rt)
    vertex = np.zeros_like(rv)
    for k in range(3):
        np.add.at(vertex, rt[:, k], normal * area[:, None])
    vertex /= np.maximum(np.linalg.norm(vertex, axis=1, keepdims=True), 1e-18)
    _, near = cKDTree(rv).query(positions[triangles].mean(axis=1), workers=-1)
    mine, _ = face_normals(positions, triangles)
    wrong = (mine * vertex[near]).sum(axis=1) < 0
    triangles = triangles.copy()
    triangles[wrong] = triangles[wrong][:, ::-1]
    return triangles, int(wrong.sum())


def make_manifold(positions, triangles, rounds=4):
    """The surface closed and manifold: a face too many on an edge goes (the smallest first), a vertex whose faces fall into separate fans is split into one for each, the small holes that leaves are filled, round again until it is
    clean. Returns positions, triangles and what it did."""
    positions = np.asarray(positions, float).copy()
    triangles = np.asarray(triangles, np.int64).copy()
    did = {'facesRemoved': 0, 'holesFilled': 0, 'verticesSplit': 0}
    for _ in range(rounds):
        _, area = face_normals(positions, triangles)
        triangles = triangles[area > 1e-14]
        _, area = face_normals(positions, triangles)
        edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
        owner = np.tile(np.arange(len(triangles)), 3)
        _, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
        by_edge = {}
        for face, edge in zip(owner[count[inverse] > 2], inverse[count[inverse] > 2]):
            by_edge.setdefault(int(edge), []).append(int(face))
        drop = set()
        for faces in by_edge.values():
            faces = [f for f in faces if f not in drop]
            for f in sorted(faces, key=lambda f: area[f])[:max(len(faces) - 2, 0)]:
                drop.add(f)
        if drop:
            keep = np.ones(len(triangles), bool)
            keep[list(drop)] = False
            triangles = triangles[keep]
            did['facesRemoved'] += len(drop)
        positions, triangles, made = split_pinched(positions, triangles)
        did['verticesSplit'] += made
        positions, triangles, filled = fill_holes(positions, triangles)
        did['holesFilled'] += filled
        report = surface_report(triangles)
        if not report['openEdges'] and not report['nonManifoldEdges'] and not made:
            break
    return positions, triangles, did


def budgeted(mesh, folder, run_blender, faces=0):
    """The hair solid brought to its face budget in Blender (an edge collapse and a little fairing): vertices (n,3), triangles (m,3), welded."""
    obj = f'{folder}/hair_in.obj'
    vertices, triangles = mesh
    with open(obj, 'w') as out:
        for v in vertices:
            out.write(f'v {v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n')
        for f in triangles:
            out.write(f'f {f[0] + 1} {f[1] + 1} {f[2] + 1}\n')
    run_blender('hair_uv.py', {'obj': obj, 'out': f'{folder}/hair_budget.obj', 'faces': faces}, 'Bringing the hair to its budget')
    positions, _, faces_in = read_obj(f'{folder}/hair_budget.obj', uv=False)
    triangles = []
    for face in faces_in:
        for k in range(1, len(face) - 1):
            triangles.append((face[0], face[k], face[k + 1]))
    return positions, np.array(triangles, dtype=np.int64)


def vertex_normals(positions, triangles):
    a, b, c = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(positions)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    # (a vertex split along a seam is the same point as its twin: their normals are averaged too)
    keys = np.round(positions * 1e6).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    total = np.zeros((group.max() + 1, 3))
    np.add.at(total, group, normals)
    normals = total[group]
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


# ---- the paint
def project(points, azimuth, elevation, size):
    a, e = math.radians(azimuth), math.radians(elevation)
    position = DISTANCE * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    d = points - position
    z = d @ forward
    focal = (size / 2) / math.tan(FOV / 2)
    return size / 2 + focal * (d @ right) / z, size / 2 - focal * (d @ up) / z, z, position


def bilinear(image, x, y):
    h, w = image.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1.001)
    y = np.clip(y - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


def depth_maps(points, haired_from_finished, names, size, cell=2):
    """For each view, the nearest depth in each cell of the picture, from dense points of the surface: what stands in front of a point."""
    local = points @ haired_from_finished[:3, :3].T + haired_from_finished[:3, 3]
    maps = {}
    for name, azimuth, elevation in VIEWS:
        if name not in names:
            continue
        px, py, z, _ = project(local, azimuth, elevation, size)
        column, row = np.clip(np.round(px - 0.5).astype(int), 0, size - 1), np.clip(np.round(py - 0.5).astype(int), 0, size - 1)
        nearest = np.full((size // cell + 1, size // cell + 1), np.inf)
        np.minimum.at(nearest, (row // cell, column // cell), z)
        maps[name] = nearest
    return maps


def sees(points, haired_from_finished, name, azimuth, elevation, depth, size, tolerance, cell=2):
    local = points @ haired_from_finished[:3, :3].T + haired_from_finished[:3, 3]
    px, py, z, position = project(local, azimuth, elevation, size)
    column, row = np.clip(np.round(px - 0.5).astype(int), 0, size - 1), np.clip(np.round(py - 0.5).astype(int), 0, size - 1)
    return (z < depth[row // cell, column // cell] + tolerance) & (px > 0) & (px < size) & (py > 0) & (py < size), px, py, position, local


def charts(positions, triangles, haired_from_finished, views, mm, rounds=3):
    """Cuts the surface into charts, one for each view that sees it best (and one for what no view sees): a triangle goes to the view that faces it most squarely among those that see it, then a majority among its neighbours
    smooths the borders, so the charts are few and whole. Returns the label of each triangle: the index into VIEWS, or -1 for the unseen."""
    face_normal, area = face_normals(positions, triangles)
    count = int(min(max(area.sum() / (0.5 * mm) ** 2, 200000), 3_000_000))
    samples, owner = sample_surface(positions, triangles, count, seed=5)
    names = [n for n, _, _ in VIEWS if n in views]
    size = views[names[0]].shape[1]
    depth = depth_maps(samples, haired_from_finished, names, size)
    rotated = face_normal @ haired_from_finished[:3, :3].T
    rotated /= np.maximum(np.linalg.norm(rotated, axis=1, keepdims=True), 1e-12)
    centres = positions[triangles].mean(axis=1) @ haired_from_finished[:3, :3].T + haired_from_finished[:3, 3]
    score = np.zeros((len(triangles), len(VIEWS)))
    for index, (name, azimuth, elevation) in enumerate(VIEWS):
        if name not in views:
            continue
        seen, _, _, position, _ = sees(samples, haired_from_finished, name, azimuth, elevation, depth[name], size, 4.0 * mm)
        share = np.bincount(owner, weights=seen, minlength=len(triangles)) / np.maximum(np.bincount(owner, minlength=len(triangles)), 1)
        toward = position - centres
        toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-12)
        facing = np.clip((rotated * toward).sum(axis=1), 0, 1)
        score[:, index] = np.where(share > 0.6, facing * share, 0)
    label = np.where(score.max(axis=1) > 0.2, score.argmax(axis=1), -1)
    # what no view sees is two sets of faces that lie on top of each other seen from above (the crown outside, the scalp side inside): two charts, so the one never paints over the other
    label = np.where((label == -1) & (rotated[:, 1] < 0), -2, label)
    adjacent = face_adjacency(triangles)
    for _ in range(rounds):
        # (labels -2 and -1 count in the last two columns)
        slot = np.where(label < 0, len(VIEWS) + (-1 - label), label)
        votes = np.zeros((len(triangles), len(VIEWS) + 2))
        votes[np.arange(len(triangles)), slot] += 1.5
        for a, b in ((adjacent[:, 0], adjacent[:, 1]), (adjacent[:, 1], adjacent[:, 0])):
            np.add.at(votes, (a, slot[b]), 1.0)
        picked = votes.argmax(axis=1)
        label = np.where(picked >= len(VIEWS), -1 - (picked - len(VIEWS)), picked)
    return label


def shelf_pack(boxes, size, margin):
    """Places boxes (w, h) in a square: returns the largest common scale that fits, and the corner of each at it."""
    def fit(scale):
        order = sorted(range(len(boxes)), key=lambda i: -boxes[i][1])
        x = y = row = 0
        place = {}
        for i in order:
            w, h = boxes[i][0] * scale + margin, boxes[i][1] * scale + margin
            if x + w > size:
                x, y, row = 0, y + row, 0
            if w > size or y + h > size:
                return None
            place[i] = (x + margin / 2, y + margin / 2)
            x += w
            row = max(row, h)
        return place
    low, high = 1e-4, 20.0
    best = None
    for _ in range(40):
        mid = (low * high) ** 0.5
        placed = fit(mid)
        if placed is not None:
            low, best = mid, placed
        else:
            high = mid
    return low, best


def atlas(positions, triangles, label, haired_from_finished, views, size):
    """The UV layout: the triangles of each chart seen as that view sees them (so the texture is that view's own picture, cropped and enlarged), the charts packed side by side; the unseen triangles lie flat from above in a chart of their own.
    Returns vertices split by chart (n,3), uv (n,2) in glTF's convention, triangles (m,3) into them."""
    local = positions @ haired_from_finished[:3, :3].T + haired_from_finished[:3, 3]
    groups = sorted(set(int(x) for x in label))
    flat = {}
    for g in groups:
        tri = np.nonzero(label == g)[0]
        used = np.unique(triangles[tri])
        if g >= 0:
            name, azimuth, elevation = VIEWS[g]
            px, py, _, _ = project(local[used], azimuth, elevation, views[name].shape[1])
            coords = np.stack([px, py], axis=1)
        else:
            coords = np.stack([local[used, 0], -local[used, 2] if g == -1 else local[used, 2]], axis=1) * (views[next(iter(views))].shape[1] / 3.4)
        flat[g] = (tri, used, coords)
    boxes = [(float(c[:, 0].max() - c[:, 0].min()), float(c[:, 1].max() - c[:, 1].min())) for _, _, c in flat.values()]
    margin = 14
    scale, place = shelf_pack(boxes, size, margin)
    out_vertices, out_uv, out_triangles, out_labels = [], [], [], []
    base = 0
    for index, (g, (tri, used, coords)) in enumerate(flat.items()):
        corner = np.array(place[index])
        uv = (coords - coords.min(axis=0)) * scale + corner
        remap = np.full(len(positions), -1, np.int64)
        remap[used] = np.arange(len(used)) + base
        out_vertices.append(positions[used])
        out_uv.append(uv / size)
        out_triangles.append(remap[triangles[tri]])
        out_labels.append(np.full(len(tri), g))
        base += len(used)
    return np.concatenate(out_vertices), np.concatenate(out_uv), np.concatenate(out_triangles), np.concatenate(out_labels), scale


def texel_points(positions, uv, triangles, size):
    """For each texel inside a chart: its triangle, and so its point on the surface. Returns rows, cols, position (k,3), triangle index (k,)."""
    from PIL import Image, ImageDraw
    ids = Image.new('I', (size, size), 0)
    draw = ImageDraw.Draw(ids)
    xy = uv * size
    for index, tri in enumerate(triangles):
        draw.polygon([tuple(xy[tri[0]]), tuple(xy[tri[1]]), tuple(xy[tri[2]])], fill=index + 1)
    ids = np.asarray(ids)
    rows, cols = np.nonzero(ids)
    tri = ids[rows, cols] - 1
    p = np.stack([cols + 0.5, rows + 0.5], axis=1)
    a, b, c = xy[triangles[tri, 0]], xy[triangles[tri, 1]], xy[triangles[tri, 2]]
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    u, v = np.clip(u, -0.05, 1.05), np.clip(v, -0.05, 1.05)
    w = 1 - u - v
    pa, pb, pc = positions[triangles[tri, 0]], positions[triangles[tri, 1]], positions[triangles[tri, 2]]
    return rows, cols, w[:, None] * pa + u[:, None] * pb + v[:, None] * pc, tri, np.stack([w, u, v], axis=1)


def fill_unseen(points, colour, seen, pull=0.55):
    """What no view saw (the scalp side, the underside, the tips the masks lost) takes the average colour of the seen hair around it, drawn toward the hair's own middle colour: the surface goes on under itself, without the shadow of a gap or
    the skin tone of an edge in it."""
    from scipy.spatial import cKDTree
    if seen.all() or not seen.any():
        return colour
    middle = np.median(colour[seen], axis=0)
    _, near = cKDTree(points[seen]).query(points[~seen], k=24, workers=-1)
    around = colour[seen][near].mean(axis=1)
    out = colour.copy()
    out[~seen] = around + pull * (middle - around)
    return out


def project_colours(points, chart, haired_from_finished, views, masks, mm, erode=3):
    """The colour of each surface point from the view its chart was cut from, where that view really sees it (the hair's mask, eroded so an edge lends neither skin nor background, and nothing in front). Returns colours (k,3) and `seen`."""
    from scipy import ndimage
    names = [n for n, _, _ in VIEWS if n in views]
    image_size = views[names[0]].shape[1]
    depth = depth_maps(points, haired_from_finished, names, image_size)
    colour = np.zeros((len(points), 3))
    seen = np.zeros(len(points), bool)
    in_sight = np.zeros(len(points), bool)
    for index, (name, azimuth, elevation) in enumerate(VIEWS):
        if name not in views:
            continue
        mine = chart == index
        if not mine.any():
            continue
        visible, px, py, _, _ = sees(points[mine], haired_from_finished, name, azimuth, elevation, depth[name], image_size, 4.0 * mm)
        inside = ndimage.binary_erosion(masks[name] > 0.5, iterations=erode) if erode else masks[name] > 0.5
        column, row = np.clip(np.round(px - 0.5).astype(int), 0, image_size - 1), np.clip(np.round(py - 0.5).astype(int), 0, image_size - 1)
        good = visible & inside[row, column]
        picked = bilinear(views[name].astype(np.float64), px, py)
        where = np.nonzero(mine)[0]
        colour[where[good]] = picked[good]
        seen[where[good]] = True
        in_sight[where[visible]] = True
    return colour, seen, in_sight


def to_lab(rgb):
    """sRGB (0..255) to CIE Lab."""
    c = np.asarray(rgb, np.float64) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def from_lab(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    f = lambda t: np.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)
    xyz = np.stack([f(fx) * 0.95047, f(fy), f(fz) * 1.08883], axis=-1)
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    c = xyz @ m.T
    c = np.where(c > 0.0031308, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(c * 255, 0, 255)


def palette_of(views, masks, erode=3, clusters=4, limit=300000):
    """The hair's own palette, from the hair pixels of the views: k-means in Lab, then the clusters that are one colour in different tones are one family. Returns families, each {share, tones: (shadow, base, light) in Lab, centre (a, b)}."""
    from scipy import ndimage
    pixels = []
    for name, image in views.items():
        inside = ndimage.binary_erosion(masks[name] > 0.5, iterations=erode) if erode else masks[name] > 0.5
        pixels.append(image[inside])
    pixels = np.concatenate(pixels)
    if len(pixels) > limit:
        pixels = pixels[np.random.default_rng(0).choice(len(pixels), limit, replace=False)]
    lab = to_lab(pixels)
    order = np.argsort(lab[:, 0])
    centres = lab[order[((np.arange(clusters) + 0.5) / clusters * len(lab)).astype(int)]].copy()
    for _ in range(14):
        near = np.argmin(((lab[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
        for k in range(clusters):
            if (near == k).any():
                centres[k] = lab[near == k].mean(axis=0)
    near = np.argmin(((lab[:, None, :] - centres[None]) ** 2).sum(axis=2), axis=1)
    share = np.bincount(near, minlength=clusters) / len(lab)
    keep = [k for k in range(clusters) if share[k] > 0.02]
    chroma = lambda c: float(np.hypot(c[1], c[2]))
    hue = lambda c: float(np.degrees(np.arctan2(c[2], c[1])))
    families = []
    for k in sorted(keep, key=lambda k: centres[k][0]):
        for family in families:
            first = centres[family['members'][0]]
            same_hue = min(abs(hue(centres[k]) - hue(first)), 360 - abs(hue(centres[k]) - hue(first))) < 28 or (chroma(centres[k]) < 12 and chroma(first) < 12)
            if same_hue and abs(chroma(centres[k]) - chroma(first)) < 26:
                family['members'].append(k)
                break
        else:
            families.append({'members': [k]})
    out = []
    for family in families:
        members = family['members']
        weights = np.array([share[k] for k in members])
        base = centres[max(members, key=lambda k: share[k])].copy()
        shadow = centres[members[0]].copy()
        light = centres[members[-1]].copy()
        # a family seen in one tone only (flat colour) gets its other tones from it: darker, and a little lighter
        if base[0] - shadow[0] < 8:
            shadow = base + np.array([-16.0, 0, 0])
        if light[0] - base[0] < 8:
            light = base + np.array([14.0, 0, 0])
        out.append({'share': float(weights.sum()), 'tones': np.stack([shadow, base, light]), 'centre': base[1:3].copy(), 'members': members})
    total = sum(f['share'] for f in out)
    for f in out:
        f['share'] /= total
    # a design is a colour of its own that takes a real share of the hair (a streak, dyed tips, two tones that differ in hue): the others are shades
    big = [f for f in out if f['share'] > 0.08]
    return big if big else out[:1]


def smoothstep3(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def detail_samples(vertices, triangles, mm, spacing=0.45):
    """Dense points on the detailed surface, with its normals: what the normal map and the valleys of the paint are read from."""
    normal, area = face_normals(vertices, triangles)
    count = int(min(max(area.sum() / (spacing * mm) ** 2, 300000), 3_000_000))
    points, owner = sample_surface(vertices, triangles, count, seed=11)
    return points, normal[owner]


def texture(positions, uv, triangles, normals, label_of_triangle, haired_from_finished, views, masks, mm, size, detail=None, look='flat', crown=None, erode=3):
    """The item's two textures: albedo and normal map. `look` 'project' pastes the views' pixels (a little flattened); 'flat' builds anime colour from the picture's own palette (base, shadow and light tones found in its hair pixels, a family
    for each real colour design) and the geometry (shadow in the valleys between locks and on the undersides and unseen insides, a soft light band round the crown), crisp at the texture's full resolution. The normal map is the detailed surface's
    relief in the tangent space of the clean one, at gentle strength. Returns (albedo image, normal image, share of texels a view saw, info)."""
    from PIL import Image
    from scipy import ndimage
    from scipy.spatial import cKDTree
    rows, cols, points, tri, bary = texel_points(positions, uv, triangles, size)
    chart = label_of_triangle[tri]
    colour, seen, in_sight = project_colours(points, chart, haired_from_finished, views, masks, mm, erode)
    share = float(seen.mean())
    # the low surface's normal at each texel, and the frame of the texture there (glTF: x along u, y toward the top of the picture, that is toward falling v)
    low = (normals[triangles[tri, 0]] * bary[:, :1] + normals[triangles[tri, 1]] * bary[:, 1:2] + normals[triangles[tri, 2]] * bary[:, 2:3])
    low /= np.maximum(np.linalg.norm(low, axis=1, keepdims=True), 1e-12)
    p0, p1, p2 = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = uv[triangles[:, 1]] - uv[triangles[:, 0]], uv[triangles[:, 2]] - uv[triangles[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    d_p_du = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    d_p_dv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    tangent = d_p_du[tri]
    tangent -= low * (tangent * low).sum(axis=1, keepdims=True)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    up_pic = -d_p_dv[tri]
    handed = np.where((np.cross(low, tangent) * up_pic).sum(axis=1) < 0, -1.0, 1.0)
    bitangent = np.cross(low, tangent) * handed[:, None]
    def smooth_field(values, sigma):
        """The field blurred inside the charts only (a margin of other charts or of nothing lends it nothing)."""
        image = np.zeros((size, size))
        covered = np.zeros((size, size))
        image[rows, cols] = values
        covered[rows, cols] = 1
        blurred = ndimage.gaussian_filter(image, sigma) / np.maximum(ndimage.gaussian_filter(covered, sigma), 1e-6)
        return blurred[rows, cols]
    info = {}
    normal_rgb = np.zeros((len(points), 3))
    normal_rgb[:] = (0.5, 0.5, 1.0)
    offset = np.zeros(len(points))
    if detail is not None:
        dp, dn = detail_samples(detail[0], detail[1], mm)
        distance, near = cKDTree(dp).query(points, workers=-1)
        n_d = dn[near]
        # a point of another lock, or none near: no relief there
        ok = distance < 3.0 * mm
        k = float(os.environ.get('HAIR_K', 0.7))
        local = np.stack([(n_d * tangent).sum(axis=1), (n_d * bitangent).sum(axis=1), (n_d * low).sum(axis=1)], axis=1)
        local = (1 - k) * np.array([0, 0, 1.0]) + k * local
        local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-9)
        # the relief is read from scattered points: a little blur in the picture takes the grain out of it and keeps the strands
        for channel in range(3):
            local[:, channel] = smooth_field(local[:, channel], 1.3)
        local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-9)
        normal_rgb = np.where(ok[:, None], local * 0.5 + 0.5, (0.5, 0.5, 1.0))
        # how far the detailed surface lies off the clean one here (negative: a valley)
        offset = np.where(ok, ((dp[near] - points) * low).sum(axis=1), 0.0)
        info['normalMapped'] = float(ok.mean())
    if look == 'project':
        if seen.any():
            middle = np.median(colour[seen], axis=0)
            colour[seen] = colour[seen] + 0.25 * (middle - colour[seen])
        colour = fill_unseen(points, colour, seen)
        albedo = colour
    else:
        families = palette_of(views, masks, erode)
        info['palette'] = [{'share': round(f['share'], 3), 'shadow': from_lab(f['tones'][0]).round().tolist(), 'base': from_lab(f['tones'][1]).round().tolist(), 'light': from_lab(f['tones'][2]).round().tolist()} for f in families]
        # which family each texel belongs to: its own picture colour (smoothed over the neighbours so a family is a region, not freckles); the unseen take their neighbours'
        colour = fill_unseen(points, colour, seen, pull=0.0)
        lab = to_lab(colour)
        centres = np.stack([f['centre'] for f in families])
        label = np.argmin(((lab[:, None, 1:3] - centres[None]) ** 2).sum(axis=2), axis=1) if len(families) > 1 else np.zeros(len(points), int)
        if len(families) > 1:
            _, near = cKDTree(points).query(points, k=24, workers=-1)
            votes = np.zeros((len(points), len(families)))
            for f in range(len(families)):
                votes[:, f] = (label[near] == f).sum(axis=1)
            label = votes.argmax(axis=1)
        top, jaw, cx, cz = crown if crown else (points[:, 1].max(), points[:, 1].max() - 0.12, 0.0, 0.0)
        height_up = top - jaw

        valley = smoothstep3((-smooth_field(offset, 3.0) / (1.4 * mm) - 0.35) / 0.5)
        under = smoothstep3((-low[:, 1] - 0.4) / 0.5)
        # what no view sees from anywhere (the scalp side, the insides) is in shadow; what a view sees but its mask lost (an edge) is not
        hidden = np.clip(smooth_field((~in_sight).astype(float), 3.0) * 1.4 - 0.2, 0, 1) * (1.0 - smoothstep3((low[:, 1] - 0.1) / 0.4))
        dark = smooth_field(np.maximum.reduce([valley, 0.6 * under, hidden]), 1.0)
        ring_y = jaw + 0.74 * height_up
        radial = points[:, [0, 2]] - np.array([cx, cz])
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
        outward = (low[:, [0, 2]] * radial).sum(axis=1)
        light = np.exp(-(((points[:, 1] - ring_y) / (0.05 * height_up)) ** 2)) * smoothstep3((outward - 0.2) / 0.5) * smoothstep3((low[:, 1] + 0.3) / 0.6)
        light = smooth_field(light, 2.0) * (1.0 - smoothstep3((dark - 0.25) / 0.4))
        if os.environ.get('HAIR_DEBUG'):
            for name, values in (('valley', valley), ('under', under), ('hidden', hidden), ('light', light)):
                debug = np.zeros((size, size))
                debug[rows, cols] = values
                Image.fromarray((np.clip(debug, 0, 1) * 255).astype(np.uint8)).save(f'{os.environ["HAIR_DEBUG"]}/dbg_{name}.png')
        tones = np.stack([f['tones'] for f in families])[label]
        lab_out = tones[:, 1].copy()
        sh = smoothstep3((dark - 0.4) / 0.25)[:, None]
        lab_out = lab_out * (1 - sh) + tones[:, 0] * sh
        hl = smoothstep3((light - 0.25) / 0.6)[:, None]
        lab_out = lab_out * (1 - 0.6 * hl) + tones[:, 2] * 0.6 * hl
        albedo = from_lab(lab_out)
    def paste(values, fallback):
        image = np.zeros((size, size, 3), np.float64)
        image[rows, cols] = values
        covered = np.zeros((size, size), bool)
        covered[rows, cols] = True
        distance, (iy, ix) = ndimage.distance_transform_edt(~covered, return_indices=True)
        grown = image[iy, ix]
        grown[distance > 8] = fallback
        return grown
    albedo_image = paste(albedo, np.median(albedo, axis=0))
    normal_image = paste(normal_rgb * 255, np.array([128.0, 128.0, 255.0]))
    return Image.fromarray(np.clip(albedo_image, 0, 255).astype(np.uint8)), Image.fromarray(np.clip(normal_image, 0, 255).astype(np.uint8)), share, info


# ---- the skin
def jaw_level(body_vertices, head_y, neck_y):
    """The chin: going up from the neck, the first height where the front of the face stands clear of the neck's front."""
    centre = np.abs(body_vertices[:, 0]) < 0.045 * (body_vertices[:, 1].max() - body_vertices[:, 1].min()) / 0.987
    v = body_vertices[centre & (body_vertices[:, 1] > neck_y) & (body_vertices[:, 1] < body_vertices[:, 1].max())]
    height = body_vertices[:, 1].max() - body_vertices[:, 1].min()
    step = height / 600
    front = []
    ys = np.arange(neck_y, v[:, 1].max(), step)
    for y in ys:
        s = v[(v[:, 1] >= y) & (v[:, 1] < y + step)]
        front.append(s[:, 2].max() if len(s) else np.nan)
    front = np.array(front)
    base = np.nanmedian(front[: max(3, int(0.03 * height / step))])
    for y, z in zip(ys, front):
        if y > head_y - 0.05 * height and not np.isnan(z) and z > base + 0.012 * height:
            return float(y)
    return float(head_y)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def chain_of(vertices, mask, anchor, height, name):
    tip = float(np.percentile(vertices[mask, 1], 1.0))
    hang = anchor - tip
    bones = int(np.clip(round(hang / (0.05 * height)), 2, 6))
    levels = anchor - np.arange(bones + 1) * hang / bones
    spread = hang / bones * 0.8
    joints = []
    for y in levels:
        near = mask & (np.abs(vertices[:, 1] - y) < spread)
        joints.append(np.median(vertices[near][:, [0, 2]], axis=0) if near.sum() >= 3 else None)
    for k in range(len(joints)):
        if joints[k] is None:
            before = next((joints[j] for j in range(k - 1, -1, -1) if joints[j] is not None), None)
            after = next((joints[j] for j in range(k + 1, len(joints)) if joints[j] is not None), None)
            joints[k] = before if after is None else after if before is None else (before + after) / 2
    position = np.array([[j[0], y, j[1]] for j, y in zip(joints, levels)])
    return {'name': name, 'anchor': anchor, 'tip': tip, 'hang': hang, 'bones': bones, 'joints': position}


def chains_and_weights(vertices, head_world, neck_world, jaw_y, top_y, height, triangles=None, sectors=16):
    """Spring chains for what hangs, and each vertex's influences. A tail or a lock of its own (what hangs apart from the rest below the jaw, not wider than a quarter turn about the neck) is one bundle: a single chain along its own centre line,
    that the whole tail follows. Hair that hangs as one curtain is divided into angular sectors, a chain for each. Returns `chains` (dicts with joint positions in world space), `weights` (per vertex a list of (joint ref, weight): 'Head', or (chain, joint)) and info."""
    low = float(vertices[:, 1].min())
    hang_all = jaw_y - low
    short = hang_all < 0.06 * height
    anchor = jaw_y + 0.35 * (top_y - jaw_y) if short else jaw_y
    rigid = [[('Head', 1.0)] for _ in range(len(vertices))]
    if anchor - low < 0.03 * height:
        return [], rigid, {'anchor': anchor, 'short': short, 'bundles': 0}
    centre = np.array([neck_world[0], neck_world[2]])
    angle = np.arctan2(vertices[:, 0] - centre[0], vertices[:, 2] - centre[1])
    width = 2 * math.pi / sectors
    below = vertices[:, 1] < anchor - 1e-6
    groups = []
    # what hangs apart: the vertices below the anchor, joined through the faces that lie wholly below it
    if triangles is not None and not short:
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components
        wholly = below[triangles].all(axis=1)
        # (vertices split along seams or pinches are one place)
        _, canonical = np.unique(np.round(vertices * 1e7).astype(np.int64), axis=0, return_inverse=True)
        t = canonical[triangles[wholly]]
        graph = sparse.coo_matrix((np.ones(len(t) * 3), (np.r_[t[:, 0], t[:, 1], t[:, 2]], np.r_[t[:, 1], t[:, 2], t[:, 0]])), shape=(len(vertices), len(vertices)))
        _, part_of_place = connected_components(graph, directed=False)
        part = part_of_place[canonical]
        used = np.zeros(len(vertices), bool)
        used[triangles[wholly].ravel()] = True
        for p in np.unique(part[used]):
            mine = used & (part == p)
            if mine.sum() < 60:
                continue
            spread = angle[mine]
            # the angular span about the neck, on the circle
            turned = np.sort(spread)
            gaps = np.diff(np.r_[turned, turned[0] + 2 * math.pi])
            span = 2 * math.pi - gaps.max()
            hang = anchor - float(np.percentile(vertices[mine, 1], 1.0))
            if span < math.pi / 2 and hang > 0.04 * height:
                groups.append(('bundle', mine))
    bundled = np.zeros(len(vertices), bool)
    for _, mine in groups:
        bundled |= mine
    chains, owner_of_sector = [], {}
    for _, mine in groups:
        chains.append(chain_of(vertices, mine, anchor, height, 'bundle'))
    bundle_count = len(chains)
    index = np.floor((angle + math.pi) / width).astype(int) % sectors
    for s_ in range(sectors):
        mine = (index == s_) & below & ~bundled
        if mine.sum() < 150:
            continue
        hang = anchor - float(np.percentile(vertices[mine, 1], 1.0))
        if hang < 0.04 * height:
            continue
        owner_of_sector[s_] = len(chains)
        chains.append(chain_of(vertices, mine, anchor, height, f'sector{s_}'))
    if not chains:
        return [], rigid, {'anchor': anchor, 'short': short, 'bundles': 0}
    ramp = 0.03 * height
    first = np.array([[c['joints'][0, 0], c['joints'][0, 2]] for c in chains])
    sector_keys = sorted(owner_of_sector)
    weights = []
    bundle_of = np.full(len(vertices), -1)
    for number, (_, mine) in enumerate(groups):
        bundle_of[mine] = number

    def along(chain_number, y, scale):
        chain = chains[chain_number]
        t = float(np.clip((anchor - y) / chain['hang'] * chain['bones'], 0, chain['bones'] - 1e-4))
        k = int(t)
        f = t - k
        return ((chain_number, k), (1 - f) * scale), ((chain_number, k + 1), f * scale)
    for i in range(len(vertices)):
        y = vertices[i, 1]
        if y >= anchor + ramp:
            weights.append([('Head', 1.0)])
            continue
        hold = float(smoothstep(1 - (anchor - y) / ramp)) if y >= anchor else 0.0
        influence = {}
        if bundle_of[i] >= 0:
            for key, value in along(int(bundle_of[i]), y, 1 - hold):
                influence[key] = influence.get(key, 0) + value
        elif y >= anchor:
            # the ramp above the anchor follows the nearest chain
            near = int(np.argmin(((first - vertices[i, [0, 2]]) ** 2).sum(axis=1)))
            for key, value in along(near, y, 1 - hold):
                influence[key] = influence.get(key, 0) + value
        elif not sector_keys:
            # a stray piece below the jaw that hangs in no lock and no curtain stays with the head
            influence['Head'] = 1.0
        else:
            fraction = (angle[i] + math.pi) / width - 0.5
            low_s, share = int(math.floor(fraction)), fraction - math.floor(fraction)
            for sector, w in ((low_s % sectors, 1 - share), ((low_s + 1) % sectors, share)):
                if w <= 1e-6 or not sector_keys:
                    continue
                best = min(sector_keys, key=lambda o: min((o - sector) % sectors, (sector - o) % sectors))
                for key, value in along(owner_of_sector[best], y, w * (1 - hold)):
                    influence[key] = influence.get(key, 0) + value
        if hold > 0:
            influence['Head'] = hold
        weights.append([(key, value) for key, value in influence.items() if value > 1e-4] or [('Head', 1.0)])
    return chains, weights, {'anchor': anchor, 'short': short, 'ramp': ramp, 'bundles': bundle_count}


def spring_values(hang_metres):
    """Heavier and slower for long hair: a bob bounces, a waist-length fall swings."""
    stiffness = float(np.interp(hang_metres, [0.05, 0.15, 0.35, 0.65], [0.8, 0.6, 0.42, 0.3]))
    damping = float(np.interp(hang_metres, [0.05, 0.15, 0.35, 0.65], [0.3, 0.4, 0.5, 0.6]))
    return {'stiffness': round(stiffness, 3), 'damping': round(damping, 3), 'gravity': 0.0, 'maxAngle': float(np.interp(hang_metres, [0.05, 0.65], [30, 55]))}


# ---- the file
def vertex_tangents(positions, uv, triangles, normals):
    """glTF tangents (x, y, z, w): along u, with w the handedness that makes cross(normal, tangent) * w point to the top of the picture (toward falling v), as the paint's normal map was written."""
    p0, p1, p2 = positions[triangles[:, 0]], positions[triangles[:, 1]], positions[triangles[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = uv[triangles[:, 1]] - uv[triangles[:, 0]], uv[triangles[:, 2]] - uv[triangles[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    d_p_du = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    d_p_dv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    area = np.linalg.norm(np.cross(e1, e2), axis=1)
    t_sum, b_sum = np.zeros_like(positions), np.zeros_like(positions)
    for k in range(3):
        np.add.at(t_sum, triangles[:, k], d_p_du * area[:, None])
        np.add.at(b_sum, triangles[:, k], -d_p_dv * area[:, None])
    t = t_sum - normals * (t_sum * normals).sum(axis=1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    w = np.where((np.cross(normals, t) * b_sum).sum(axis=1) < 0, -1.0, 1.0)
    return np.concatenate([t, w[:, None]], axis=1)


def write_item(path, body_doc, body_bin, mesh, chains, weights, image_png, normal_png, info):
    """item.glb: the body's nodes and bind matrices as they are, the spring joints under the Head, one skinned mesh `Hair` with the texture."""
    positions, uv, triangles, normals = mesh
    tangents = vertex_tangents(positions, uv, triangles, normals)
    nodes = json.loads(json.dumps(body_doc['nodes']))
    parent, world = skeleton_of(body_doc)
    skin = body_doc['skins'][0]
    joints = list(skin['joints'])
    ibm = accessor_array(body_doc, body_bin, skin['inverseBindMatrices']).astype(np.float32).copy()
    mesh_node = next(i for i, n in enumerate(nodes) if 'skin' in n or 'mesh' in n)
    head = next(i for i in joints if nodes[i]['name'].split(':')[-1].replace('mixamorig', '') == 'Head')
    spring_names = []
    index_of = {}
    for c, chain in enumerate(chains):
        names = []
        previous = head
        for k, point in enumerate(chain['joints']):
            name = f'Spring_{c:02d}_{k:02d}'
            spring_joint_world = np.eye(4)
            spring_joint_world[:3, 3] = point
            local = np.linalg.inv(world[previous]) @ spring_joint_world
            node = {'name': name, 'translation': [float(x) for x in local[:3, 3]]}
            nodes.append(node)
            n = len(nodes) - 1
            nodes[previous].setdefault('children', []).append(n)
            world[n] = world[previous] @ node_matrix(node)
            ibm = np.concatenate([ibm, np.linalg.inv(world[n]).T.astype(np.float32).reshape(1, 16)])
            joints.append(n)
            index_of[(c, k)] = len(joints) - 1
            names.append(name)
            previous = n
        spring_names.append(names)
    head_slot = joints.index(head)
    count = len(positions)
    joint_ids = np.zeros((count, 4), np.uint16)
    joint_weights = np.zeros((count, 4), np.float32)
    for i, influence in enumerate(weights):
        mapped = [(head_slot if key == 'Head' else index_of[key], value) for key, value in influence]
        mapped.sort(key=lambda p: -p[1])
        mapped = mapped[:4]
        total = sum(v for _, v in mapped)
        for slot, (joint, value) in enumerate(mapped):
            joint_ids[i, slot] = joint
            joint_weights[i, slot] = value / total
    # the mesh node: the skinned hair in place of the body's mesh
    nodes[mesh_node] = {'name': 'Hair', 'mesh': 0, 'skin': 0}
    chunks = []

    def add(array, target=None):
        raw = np.ascontiguousarray(array).tobytes()
        offset = sum(len(c) for c in chunks)
        chunks.append(raw + b'\x00' * (-len(raw) % 4))
        view = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(raw)}
        if target:
            view['target'] = target
        return view
    views, accessors = [], []

    def accessor(array, kind, component, target=None, bounds=False):
        views.append(add(array, target))
        entry = {'bufferView': len(views) - 1, 'componentType': component, 'count': int(len(array)), 'type': kind}
        if bounds:
            entry['min'] = [float(x) for x in array.min(axis=0)]
            entry['max'] = [float(x) for x in array.max(axis=0)]
        accessors.append(entry)
        return len(accessors) - 1
    attributes = {
        'POSITION': accessor(positions.astype(np.float32), 'VEC3', 5126, 34962, True),
        'NORMAL': accessor(normals.astype(np.float32), 'VEC3', 5126, 34962),
        'TANGENT': accessor(tangents.astype(np.float32), 'VEC4', 5126, 34962),
        'TEXCOORD_0': accessor(uv.astype(np.float32), 'VEC2', 5126, 34962),
        'JOINTS_0': accessor(joint_ids, 'VEC4', 5123, 34962),
        'WEIGHTS_0': accessor(joint_weights, 'VEC4', 5126, 34962),
    }
    indices = accessor(triangles.astype(np.uint32).reshape(-1), 'SCALAR', 5125, 34963)
    ibm_accessor = accessor(ibm, 'MAT4', 5126)
    views.append(add(np.frombuffer(image_png, np.uint8)))
    image_view = len(views) - 1
    views.append(add(np.frombuffer(normal_png, np.uint8)))
    normal_view = len(views) - 1
    springs = []
    for c, chain in enumerate(chains):
        values = spring_values(chain['hang'] / height_of(info) * PERSON)
        springs.append({'joints': spring_names[c], **values, 'radius': round(0.008 * info['height'] / 0.987, 5)})
    doc = {
        'asset': {'version': '2.0', 'generator': 'AIStudio hair item'},
        'scene': 0,
        'scenes': [{'nodes': body_doc['scenes'][body_doc.get('scene', 0)]['nodes'], 'extras': {'aistudio': {'kind': 'hair', 'name': info['name'], 'body': info['body'], 'springs': springs}}}],
        'nodes': nodes,
        'meshes': [{'name': 'Hair', 'primitives': [{'attributes': attributes, 'indices': indices, 'material': 0, 'mode': 4}]}],
        'skins': [{'name': 'Hair', 'joints': joints, 'inverseBindMatrices': ibm_accessor, 'skeleton': skin.get('skeleton', joints[0])}],
        'materials': [{'name': 'Hair', 'doubleSided': False, 'normalTexture': {'index': 1, 'scale': 1.0}, 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0, 'roughnessFactor': 0.62}}],
        'textures': [{'source': 0, 'sampler': 0}, {'source': 1, 'sampler': 0}],
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
        'images': [{'bufferView': image_view, 'mimeType': 'image/png', 'name': 'hair'}, {'bufferView': normal_view, 'mimeType': 'image/png', 'name': 'hair_normal'}],
        'accessors': accessors,
        'bufferViews': views,
    }
    binary = b''.join(chunks)
    doc['buffers'] = [{'byteLength': len(binary)}]
    text = json.dumps(doc, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with open(path, 'wb') as out:
        out.write(struct.pack('<III', 0x46546C67, 2, total))
        out.write(struct.pack('<II', len(text), 0x4E4F534A) + text)
        out.write(struct.pack('<II', len(binary), 0x004E4942) + binary)
    return {'springChains': len(chains), 'springJoints': int(sum(len(c['joints']) for c in chains)), 'springs': springs}


def height_of(info):
    return info['height']


def build(a, IN, OUT, run_blender, log, say):
    """The hair item from the hair solid. In (/job/in): hair.glb, register.json (hairpiece's), finished.glb (the finished body), views/<view>.png and masks/hair/<view>.png of the haired figure.
    args: name, body {step, attempt}, size (texture side, 2048), plus anything `spring_values` takes. Out: item.glb, hide.png, texture.png."""
    from PIL import Image
    seconds = {}
    clock = time.time()

    def lap(name):
        nonlocal clock
        seconds[name] = round(time.time() - clock, 1)
        clock = time.time()
    say('Reading the hair', 0, 6)
    hair = load_mesh(f'{IN}/hair.glb')
    register = json.load(open(f'{IN}/register.json'))
    body_doc, body_bin = read_glb(f'{IN}/finished.glb')
    parent, world = skeleton_of(body_doc)
    skin = body_doc['skins'][0]
    plain = lambda n: body_doc['nodes'][n]['name'].split(':')[-1].replace('mixamorig', '')
    head = next(i for i in skin['joints'] if plain(i) == 'Head')
    neck = next(i for i in skin['joints'] if plain(i) == 'Neck')
    body_points = np.concatenate([accessor_array(body_doc, body_bin, p['attributes']['POSITION']) for m in body_doc['meshes'] for p in m['primitives']]).astype(np.float64)
    height = float(np.ptp(body_points[:, 1]))
    mm = height / PERSON / 1000
    head_world, neck_world = world[head][:3, 3], world[neck][:3, 3]
    jaw = jaw_level(body_points, float(head_world[1]), float(neck_world[1]))
    top = float(body_points[:, 1].max())
    log(f'Body height {height:.4f}, head joint at {head_world[1]:.4f}, jaw at {jaw:.4f}, crown {top:.4f}')
    lap('read')
    say('Bringing the hair to its budget', 1, 6)
    raw_positions, raw_triangles = budgeted(hair, OUT, run_blender, int(a.get('faces', 48000)))
    before = surface_report(raw_triangles)
    raw_positions, raw_triangles, repaired = make_manifold(raw_positions, raw_triangles)
    if hair is not None:
        raw_triangles, flipped = orient_by(raw_positions, raw_triangles, hair)
        repaired['facesFlipped'] = flipped
    after = surface_report(raw_triangles)
    log(f'Budget: {len(raw_triangles)} triangles; surface before {before}, repaired {repaired}, after {after}')
    lap('budget')
    say('Painting from the views', 2, 6)
    views, masks = {}, {}
    for name, _, _ in VIEWS:
        path = f'{IN}/views/{name}.png'
        mask_path = f'{IN}/masks/hair/{name}.png'
        if not (os.path.exists(path) and os.path.exists(mask_path)):
            continue
        image = Image.open(path).convert('RGBA')
        white = Image.new('RGBA', image.size, (255, 255, 255, 255))
        white.alpha_composite(image)
        views[name] = np.asarray(white.convert('RGB'))
        masks[name] = np.asarray(Image.open(mask_path).convert('L').resize(image.size), dtype=np.float32) / 255
    if not views:
        raise RuntimeError('There are no views of the haired figure to paint from.')
    size = int(a.get('size', 2048))
    seen_from = np.array(register['sculptToHaired'])
    label = charts(raw_positions, raw_triangles, seen_from, views, mm)
    positions, uv, triangles, label_out, scale = atlas(raw_positions, raw_triangles, label, seen_from, views, size)
    normals = vertex_normals(positions, triangles)
    log(f'Charts: {len(set(label.tolist()))} (views {sorted(set(int(x) for x in label))}), {len(positions)} vertices after the seams, texel scale {scale:.2f} per view pixel')
    detail = load_mesh(f'{IN}/detail.glb') if os.path.exists(f'{IN}/detail.glb') else None
    look = a.get('look') if a.get('look') in ('flat', 'project') else 'flat'
    image, normal_image, seen, paint_info = texture(positions, uv, triangles, normals, label_out, seen_from, views, masks, mm, size, detail=detail, look=look, crown=(top, jaw, float(head_world[0]), float(head_world[2])))
    image.save(f'{OUT}/texture.png')
    normal_image.save(f'{OUT}/normal.png')
    log(f'Painted ({look}): {seen * 100:.1f}% of the texels seen by a view; {paint_info}')
    lap('paint')
    say('Skinning', 3, 6)
    chains, weights, skin_info = chains_and_weights(positions, head_world, neck_world, jaw, top, height, triangles)
    log(f'Skin: {len(chains)} spring chains ({skin_info.get("bundles", 0)} bundles), anchor {skin_info["anchor"]:.4f}, {"short" if skin_info["short"] else "long"} hair')
    lap('skin')
    say('Writing the item', 4, 6)
    import io
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    normal_buffer = io.BytesIO()
    normal_image.save(normal_buffer, format='PNG')
    body = a.get('body') or {}
    info = {'name': a.get('name', 'Hair'), 'body': body, 'height': height}
    written = write_item(f'{OUT}/item.glb', body_doc, body_bin, (positions, uv, triangles, normals), chains, weights, buffer.getvalue(), normal_buffer.getvalue(), info)
    Image.new('L', (1024, 1024), 0).save(f'{OUT}/hide.png')
    lap('write')
    return {'kind': 'hair', 'name': info['name'], 'body': body, 'pieces': ['Hair'], 'faces': int(len(triangles)), 'vertices': int(len(positions)), 'jawY': round(jaw, 4), 'anchorY': round(skin_info['anchor'], 4), 'seen': round(seen, 3), 'surface': after, 'repaired': repaired, 'paint': paint_info, 'bundles': skin_info.get('bundles', 0), **written, 'seconds': seconds}
