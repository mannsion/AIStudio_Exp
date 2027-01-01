"""The geometry of a worn item, as plain numpy (no Blender): the finished body's cameras, welded meshes, smooth fields over a surface, a clean cut along the iso-line of a field, solid shells with a closed rim, the z-buffer of a view and the
painted look of a surface taken from a picture. The body is in the glTF's frame (+Y up, the person faces +Z); lengths are in that frame's units, and `mm` turns millimetres of a 1.72 m person into them."""
import math

import numpy as np

# the turnaround's cameras (common/view_cameras.py): a camera looks at the middle of the body from DISTANCE, 20 degrees of field of view across the picture
FOV = math.radians(20)
DISTANCE = 3.1192049980163574
REAL_HEIGHT = 1.72


def mm_of(points):
    """Body-frame units in one millimetre of a REAL_HEIGHT person."""
    return float(np.ptp(points[:, 1])) / REAL_HEIGHT / 1000.0


# ---- cameras ---------------------------------------------------------------------------------------------------------------------
def camera(azimuth, elevation=0.0):
    a, e = math.radians(azimuth), math.radians(elevation)
    position = DISTANCE * np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    return position, right, np.cross(right, forward), forward


def project(points, azimuth, size, calibration=(1.0, 0.0, 0.0)):
    """Where each point lands in a picture of `size` pixels, and how far in front of the camera it is. calibration = (scale, dx, dy): the picture's own framing relative to the canonical one, about its middle."""
    position, right, up, forward = camera(azimuth)
    d = points - position
    z = d @ forward
    focal = (size / 2) / math.tan(FOV / 2)
    s, dx, dy = calibration
    x = size / 2 + focal * (d @ right) / z
    y = size / 2 - focal * (d @ up) / z
    return (x - size / 2) * s + size / 2 + dx, (y - size / 2) * s + size / 2 + dy, z


def raster_ids(coords, size, order=None):
    """Draws triangles (M, 3, 2) given in pixel coordinates into an (size, size) buffer of their own numbers (-1 where none), by testing the centre of every pixel in each triangle's box (no imaging library: it runs inside Blender). A later triangle covers an earlier one."""
    coords = np.asarray(coords, dtype=np.float64)
    buf = -np.ones((size, size), np.int32)
    if not len(coords):
        return buf
    lo = np.floor(coords.min(axis=1)).astype(np.int64)
    hi = np.ceil(coords.max(axis=1)).astype(np.int64)
    span = hi - lo + 1
    index = np.arange(len(coords)) if order is None else np.asarray(order)
    small = (span[:, 0] <= 12) & (span[:, 1] <= 12)
    rows = np.nonzero(small)[0]
    c = coords[rows]
    base = lo[rows]
    x0, y0 = c[..., 0], c[..., 1]
    den = (y0[:, 1] - y0[:, 2]) * (x0[:, 0] - x0[:, 2]) + (x0[:, 2] - x0[:, 1]) * (y0[:, 0] - y0[:, 2])
    ok = np.abs(den) > 1e-12
    rows, c, base, den = rows[ok], c[ok], base[ok], den[ok]
    ids = index[rows]
    x0, y0 = c[..., 0], c[..., 1]
    width = int(span[rows][:, 0].max()) if len(rows) else 0
    height = int(span[rows][:, 1].max()) if len(rows) else 0
    eps = -1e-6
    for oy in range(height):
        for ox in range(width):
            cx = base[:, 0] + ox + 0.5
            cy = base[:, 1] + oy + 0.5
            l0 = ((y0[:, 1] - y0[:, 2]) * (cx - x0[:, 2]) + (x0[:, 2] - x0[:, 1]) * (cy - y0[:, 2])) / den
            l1 = ((y0[:, 2] - y0[:, 0]) * (cx - x0[:, 2]) + (x0[:, 0] - x0[:, 2]) * (cy - y0[:, 2])) / den
            inside = (l0 >= eps) & (l1 >= eps) & (1 - l0 - l1 >= eps)
            px_, py_ = base[:, 0] + ox, base[:, 1] + oy
            inside &= (px_ >= 0) & (px_ < size) & (py_ >= 0) & (py_ < size)
            if inside.any():
                buf[py_[inside], px_[inside]] = ids[inside]
    for i in np.nonzero(~small)[0]:
        t = coords[i]
        xs, ys = np.meshgrid(np.arange(max(lo[i, 0], 0), min(hi[i, 0] + 1, size)), np.arange(max(lo[i, 1], 0), min(hi[i, 1] + 1, size)))
        cx, cy = xs + 0.5, ys + 0.5
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-12:
            continue
        l0 = ((t[1, 1] - t[2, 1]) * (cx - t[2, 0]) + (t[2, 0] - t[1, 0]) * (cy - t[2, 1])) / d
        l1 = ((t[2, 1] - t[0, 1]) * (cx - t[2, 0]) + (t[0, 0] - t[2, 0]) * (cy - t[2, 1])) / d
        inside = (l0 >= eps) & (l1 >= eps) & (1 - l0 - l1 >= eps)
        buf[ys[inside], xs[inside]] = index[i]
    return buf


def silhouette(px, py, faces, size):
    coords = np.stack([px[faces], py[faces]], axis=2)
    return raster_ids(coords, size) >= 0


def fit_framing(points, faces, shape_mask, azimuth=0, steps=((0.01, 8, 8), (0.004, 3, 3), (0.0015, 1, 1), (0.0006, .5, .5))):
    """The framing (scale, dx, dy) that lays the body's silhouette over the silhouette of its picture, by coordinate search on the overlap. Returns the framing, its overlap (IoU) and the mean gap of the two outlines in pixels."""
    size = shape_mask.shape[0]
    px, py, _ = project(points, azimuth, size)
    base = silhouette(px, py, faces, size)
    ys, xs = np.nonzero(base)
    centre = size / 2

    def overlap(s, dx, dy):
        x = np.clip(((xs - centre) * s + centre + dx).round().astype(int), 0, size - 1)
        y = np.clip(((ys - centre) * s + centre + dy).round().astype(int), 0, size - 1)
        w = np.zeros_like(base)
        w[y, x] = True
        w = w | np.roll(w, 1, 0) | np.roll(w, 1, 1) | np.roll(np.roll(w, 1, 0), 1, 1)
        return (w & shape_mask).sum() / max((w | shape_mask).sum(), 1)

    best, top = (1.0, 0.0, 0.0), overlap(1.0, 0.0, 0.0)
    for ds, dx, dy in steps:
        moved = True
        while moved:
            moved = False
            for a, b, c in ((ds, 0, 0), (-ds, 0, 0), (0, dx, 0), (0, -dx, 0), (0, 0, dy), (0, 0, -dy)):
                trial = (best[0] + a, best[1] + b, best[2] + c)
                score = overlap(*trial)
                if score > top + 1e-5:
                    best, top, moved = trial, score, True
    return best, top


# ---- meshes ----------------------------------------------------------------------------------------------------------------------
def weld(points, tolerance=1e-6):
    """Which points are one (a glTF mesh is split along every UV seam): `inverse` maps each point to its welded number, `first` is one point of each."""
    keys = np.round(points / tolerance).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return inverse.reshape(-1), first


def face_normals(v, f):
    return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])


def vertex_normals(v, f):
    n = np.zeros_like(v)
    fn = face_normals(v, f)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def edges_of(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def smooth(values, edges, iterations, keep=0.5, fixed=None):
    """Averages a per-point field with its neighbours over a surface (`keep` of the old value stays); `fixed` points do not move."""
    values = np.array(values, dtype=np.float64)
    both = np.concatenate([edges, edges[:, ::-1]])
    count = np.bincount(both[:, 0], minlength=len(values)).astype(np.float64)
    count = count.reshape((-1,) + (1,) * (values.ndim - 1))
    for _ in range(iterations):
        total = np.zeros_like(values)
        np.add.at(total, both[:, 0], values[both[:, 1]])
        new = keep * values + (1 - keep) * total / np.maximum(count, 1)
        if fixed is not None:
            new[fixed] = values[fixed]
        values = new
    return values


def smooth_normals(v, f, iterations=10):
    n = smooth(vertex_normals(v, f), edges_of(f), iterations)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def boundary_edges(f):
    """The edges that belong to one face only, each as (a, b) in the direction the face runs them."""
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(directed, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return directed[count[inverse.reshape(-1)] == 1]


def boundary_loops(f):
    """The open edge of a surface as closed loops of point numbers."""
    edges = boundary_edges(f)
    nxt = {}
    for a, b in edges:
        nxt.setdefault(int(a), []).append(int(b))
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, at = [start], start
        seen.add(start)
        while True:
            options = [b for b in nxt.get(at, []) if b not in seen]
            if not options:
                break
            at = options[0]
            loop.append(at)
            seen.add(at)
        loops.append(loop)
    return loops


def components(f, count):
    """Which connected part of the surface each point is in (union-find over the faces)."""
    parent = np.arange(count)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in f:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    return np.array([find(i) for i in range(count)])


def cut_iso(v, f, field, attributes=None):
    """The part of a surface where `field` >= 0, cut cleanly along the line where it is 0: a triangle that crosses it is clipped there, its new points placed along its edges by the field's own values, so the border is
    a smooth curve instead of a stair of whole triangles. Per-point `attributes` (name -> array) are carried along (and interpolated on the new points). Returns v2, f2, attributes2, parent (the old face each new face
    came from) and corner (for each new face and corner, its barycentric weights in the parent: how any per-corner value, a UV, is carried over)."""
    attributes = dict(attributes or {})
    inside = field >= 0
    count = inside[f].sum(axis=1)
    whole = np.nonzero(count == 3)[0]
    mixed = np.nonzero((count == 1) | (count == 2))[0]
    new_points, edge_at, extra = [], {}, {k: [] for k in attributes}
    total = len(v)

    def middle(a, b):
        nonlocal total
        key = (a, b) if a < b else (b, a)
        found = edge_at.get(key)
        if found is None:
            lo, hi = key
            t = field[lo] / (field[lo] - field[hi])
            new_points.append((1 - t) * v[lo] + t * v[hi])
            for k, arr in attributes.items():
                extra[k].append((1 - t) * arr[lo] + t * arr[hi])
            found = (total, key, t)
            edge_at[key] = found
            total += 1
        return found

    faces, parents, corners = [], [], []
    ident = np.eye(3)
    for fi in whole:
        faces.append(tuple(f[fi]))
        parents.append(fi)
        corners.append(ident)
    for fi in mixed:
        tri = f[fi]
        ins = [bool(inside[x]) for x in tri]

        def bary(point):
            """Barycentric weights in this triangle of the point at (index into tri) or on an edge (found, a, b)."""
            if isinstance(point, int):
                return ident[point]
            found, i, j = point
            _, key, t = found
            lo = key[0]
            first, second = (i, j) if tri[i] == lo else (j, i)
            w = np.zeros(3)
            w[first] = 1 - t
            w[second] = t
            return w
        if sum(ins) == 1:
            k = ins.index(True)
            a, b, c = k, (k + 1) % 3, (k + 2) % 3
            m1, m2 = middle(tri[a], tri[b]), middle(tri[a], tri[c])
            faces.append((tri[a], m1[0], m2[0]))
            corners.append(np.array([bary(a), bary((m1, a, b)), bary((m2, a, c))]))
            parents.append(fi)
        else:
            k = ins.index(False)
            a, b, c = k, (k + 1) % 3, (k + 2) % 3
            m1, m2 = middle(tri[a], tri[b]), middle(tri[a], tri[c])
            faces.append((tri[b], tri[c], m2[0]))
            corners.append(np.array([bary(b), bary(c), bary((m2, a, c))]))
            parents.append(fi)
            faces.append((tri[b], m2[0], m1[0]))
            corners.append(np.array([bary(b), bary((m2, a, c)), bary((m1, a, b))]))
            parents.append(fi)
    v2 = np.concatenate([v] + [np.array(new_points)]) if new_points else v.copy()
    out = {k: (np.concatenate([arr, np.array(extra[k])]) if extra[k] else arr.copy()) for k, arr in attributes.items()}
    f2 = np.array(faces, dtype=np.int64).reshape(-1, 3)
    parents = np.array(parents, dtype=np.int64)
    corners = np.array(corners).reshape(-1, 3, 3)
    used = np.unique(f2)
    remap = -np.ones(len(v2), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return v2[used], remap[f2], {k: arr[used] for k, arr in out.items()}, parents, corners


def straighten_rim(v, f, rounds=30):
    """The open edge of a surface drawn straight along itself (and the points behind it following a little): a hem or a cuff is a smooth line, not a saw."""
    loops = boundary_loops(f)
    if not loops or not rounds:
        return v
    v = v.copy()
    edges = edges_of(f)
    rim = np.zeros(len(v), bool)
    for loop in loops:
        rim[loop] = True
    for _ in range(rounds):
        for loop in loops:
            p = v[loop]
            v[loop] = 0.5 * p + 0.25 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
        behind = np.zeros(len(v), bool)
        behind[edges[rim[edges].any(axis=1)].ravel()] = True
        behind &= ~rim
        count = np.bincount(np.concatenate([edges[:, 0], edges[:, 1]]), minlength=len(v)).astype(np.float64)[:, None]
        total = np.zeros_like(v)
        np.add.at(total, edges[:, 0], v[edges[:, 1]])
        np.add.at(total, edges[:, 1], v[edges[:, 0]])
        v[behind] = 0.6 * v[behind] + 0.4 * (total / np.maximum(count, 1))[behind]
    return v


def clean_field(field, f, areas, edges, speck, hole):
    """A label field made tidy: the sign pattern loses islands smaller than `speck` (an area) and fills holes smaller than `hole`."""
    sign = field >= 0
    for want, limit in ((True, speck), (False, hole)):
        face_in = (sign[f].sum(axis=1) >= 2) == want
        part = components(f[face_in], len(field)) if face_in.any() else None
        if part is None:
            continue
        group = {}
        for fi in np.nonzero(face_in)[0]:
            group.setdefault(part[f[fi, 0]], []).append(fi)
        for members in group.values():
            # a hole is surrounded by what it would join: a part of the surface that touches none of it (an eye, the inside of a mouth, a body's other parts) is not a hole
            touches = (sign[f[members]].sum(axis=1) > 0).any() if not want else True
            if areas[members].sum() < limit and touches:
                sign[np.unique(f[members])] = not want
    return np.where(sign, np.abs(field) + 1e-6, -np.abs(field) - 1e-6)


# ---- solid shells ------------------------------------------------------------------------------------------------------------------
def boundary_edges_with_faces(f):
    """The open edges as rows (a, b, face, corner of a, corner of b), a to b in the direction the face runs them."""
    rows = []
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(directed, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    single = np.nonzero(count[inverse.reshape(-1)] == 1)[0]
    m = len(f)
    for i in single:
        face, k = int(i % m), int(i // m)
        rows.append((directed[i][0], directed[i][1], face, k, (k + 1) % 3))
    return np.array(rows, dtype=np.int64).reshape(-1, 5)


def solid(outer, inner, f):
    """A closed solid out of an outer and an inner copy of one open surface (same faces): the inner copy faces inward and a rim of quads joins the two along every open edge.
    Returns the points, the faces (triangles, then quads) and for each face where its corners take their per-corner values from: (face of the surface, its corner for each of the face's points)."""
    n = len(outer)
    faces = [tuple(int(x) for x in t) for t in f] + [(int(t[0]) + n, int(t[2]) + n, int(t[1]) + n) for t in f]
    ref = [(i, (0, 1, 2)) for i in range(len(f))] + [(i, (0, 2, 1)) for i in range(len(f))]
    for a, b, face, ca, cb in boundary_edges_with_faces(f):
        faces.append((int(b), int(a), int(a) + n, int(b) + n))
        ref.append((int(face), (int(cb), int(ca), int(ca), int(cb))))
    return np.concatenate([outer, inner]), faces, ref


def triangulate(faces, ref=None, uv=None):
    """Triangles out of polygons; with `ref` and `uv` (the surface's per-corner values, (faces, 3, 2)) also the per-corner values of every triangle."""
    out, values = [], []
    for i, face in enumerate(faces):
        for k in range(1, len(face) - 1):
            out.append((face[0], face[k], face[k + 1]))
            if ref is not None and uv is not None:
                parent, corners = ref[i]
                values.append(uv[parent][[corners[0], corners[k], corners[k + 1]]])
    if ref is not None and uv is not None:
        return np.array(out, dtype=np.int64), np.array(values)
    return np.array(out, dtype=np.int64)


# ---- the z-buffer of a view ---------------------------------------------------------------------------------------------------------
def id_buffer(px, py, z, faces, size):
    """Which face is nearest at each pixel of a view (-1 where none): painted far to near."""
    order = np.argsort(-z[faces].mean(axis=1))
    coords = np.stack([px[faces], py[faces]], axis=2)
    return raster_ids(coords[order], size, order)


def depth_of(ids, px_grid, py_grid, v, f, azimuth, size, calibration):
    """The depth (along the camera's forward) at each pixel of an id buffer, from the plane of its face."""
    position, right, up, forward = camera(azimuth)
    s, dx, dy = calibration
    focal = (size / 2) / math.tan(FOV / 2)
    x = ((px_grid - dx - size / 2) / s) / focal
    y = -((py_grid - dy - size / 2) / s) / focal
    ray = x[..., None] * right + y[..., None] * up + forward
    safe = np.maximum(ids, 0)
    a = v[f[safe, 0]]
    n = np.cross(v[f[safe, 1]] - a, v[f[safe, 2]] - a)
    denom = (ray * n).sum(-1)
    t = ((a - position) * n).sum(-1) / np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    depth = t * (ray @ forward)
    return np.where(ids >= 0, depth, np.inf)


def sample(image, x, y):
    """Bilinear colour of an (H, W, C) picture at pixel positions (pixel centres at +0.5)."""
    h, w = image.shape[:2]
    x = np.clip(x - 0.5, 0, w - 1.001)
    y = np.clip(y - 0.5, 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a, b = image[y0, x0], image[y0, x0 + 1]
    c, d = image[y0 + 1, x0], image[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# ---- pictures, through Blender's own reader (an imaging library is not there) ------------------------------------------------------------
def read_image(path):
    """A picture as float (H, W, 4) in 0..1, first row on top, the file's own values (no colour management)."""
    import bpy
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = 'Non-Color'
    w, h = image.size
    n = image.channels
    px = np.empty(w * h * n, np.float32)
    image.pixels.foreach_get(px)
    bpy.data.images.remove(image)
    px = px.reshape(h, w, n)
    if n == 3:
        px = np.concatenate([px, np.ones((h, w, 1), np.float32)], axis=2)
    elif n == 1:
        px = np.repeat(px, 4, axis=2)
    return np.flipud(px)


def write_png(path, array):
    """An (H, W) or (H, W, 3) uint8 picture to a PNG file, byte for byte."""
    import bpy
    array = np.asarray(array)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    h, w = array.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = array[..., :3].astype(np.float32) / 255.0
    image = bpy.data.images.new('png', w, h, alpha=False, float_buffer=False)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(np.flipud(rgba).ravel())
    image.filepath_raw = path
    image.file_format = 'PNG'
    image.save()
    bpy.data.images.remove(image)
