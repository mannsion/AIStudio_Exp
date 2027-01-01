"""The geometry side of the skin tool: a character GLB read as numpy arrays (parts by role, joints in the rest pose), a small rasteriser that
turns triangles into texels (UV space) or pixels (a front view), and the face's anchors found from the mesh itself when the file does not name them.
Everything here is plain numpy / scipy: it runs in the engine's own Python, outside Blender."""
import json
import re

import numpy as np
from scipy import ndimage

from character_edit_lib import Glb, bone_key


# ---- reading the file ---------------------------------------------------------------------------------------------------------------------------

def _local(node):
    if 'matrix' in node:
        return np.array(node['matrix'], float).reshape(4, 4).T
    t = np.array(node.get('translation', [0, 0, 0]), float)
    x, y, z, w = node.get('rotation', [0, 0, 0, 1])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    s = np.array(node.get('scale', [1, 1, 1]), float)
    m = np.eye(4)
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = t
    return m


def node_worlds(g):
    nodes = g.get('nodes', [])
    parent = {}
    for index, node in enumerate(nodes):
        for child in node.get('children', []):
            parent[child] = index
    worlds = {}

    def world(index):
        if index not in worlds:
            local = _local(nodes[index])
            worlds[index] = world(parent[index]) @ local if index in parent else local
        return worlds[index]
    for index in range(len(nodes)):
        world(index)
    return worlds


def role_of(name):
    n = (name or '').lower()
    if 'underwear' in n or 'bra' == n or 'panties' in n:
        return 'underwear'
    if 'lash' in n:
        return 'lashes'
    if 'brow' in n:
        return 'brows'
    if 'teeth' in n or 'tooth' in n:
        return 'teeth'
    if 'tongue' in n:
        return 'tongue'
    if 'eye' in n or 'high-poly' in n or 'highpoly' in n:
        return 'eyes'
    if 'hair' in n:
        return 'hair'
    return 'body'


class Part:
    """One primitive of the file: its role, its arrays, and where it sits in the JSON."""

    def __init__(self, glb, node, mesh_index, prim_index, name):
        prim = glb.g['meshes'][mesh_index]['primitives'][prim_index]
        self.node, self.mesh, self.prim, self.name = node, mesh_index, prim_index, name
        self.role = role_of(name) if role_of(name) != 'body' else role_of(glb.g['meshes'][mesh_index].get('name'))
        att = prim['attributes']
        self.pos = glb.read(att['POSITION']).astype(np.float64)
        self.uv = glb.read(att['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in att else None
        self.tris = glb.read(prim['indices'])[:, 0].astype(np.int64).reshape(-1, 3) if 'indices' in prim else np.arange(len(self.pos)).reshape(-1, 3)
        self.prim_json = prim
        mat = prim.get('material')
        mname = (glb.g['materials'][mat].get('name') or '').lower() if mat is not None and glb.g.get('materials') else ''
        if 'cornea' in mname or 'glass' in mname:
            self.role = 'cornea'
        if 'NORMAL' in att:
            self.nrm = glb.read(att['NORMAL']).astype(np.float64)
        else:
            self.nrm = vertex_normals(self.pos, self.tris)


def vertex_normals(pos, tris):
    c = pos[tris]
    fn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    out = np.zeros_like(pos)
    for k in range(3):
        np.add.at(out, tris[:, k], fn)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Scene:
    def __init__(self, path):
        self.glb = Glb(path)
        g = self.glb.g
        self.worlds = node_worlds(g)
        self.parts = []
        for index, node in enumerate(g.get('nodes', [])):
            if 'mesh' not in node:
                continue
            mesh = g['meshes'][node['mesh']]
            for p in range(len(mesh['primitives'])):
                if 'POSITION' in mesh['primitives'][p]['attributes']:
                    self.parts.append(Part(self.glb, index, node['mesh'], p, node.get('name') or mesh.get('name') or ''))
        # a mesh that has no skin keeps its node transform; a skinned one is in bind space already
        for part in self.parts:
            node = g['nodes'][part.node]
            if 'skin' not in node:
                m = self.worlds[part.node]
                part.pos = part.pos @ m[:3, :3].T + m[:3, 3]
        self.body = self._pick_body()
        self.joints = self._joints()

    def _pick_body(self):
        candidates = [p for p in self.parts if p.role == 'body' and p.uv is not None]
        if not candidates:
            raise ValueError('The file has no body mesh with UVs.')
        named = [p for p in candidates if p.name.lower() in ('body', 'person')]
        pool = named or candidates
        return max(pool, key=lambda p: len(p.pos))

    def of(self, role):
        return [p for p in self.parts if p.role == role]

    def _joints(self):
        g = self.glb.g
        out = {}
        for skin in g.get('skins', []):
            for j in skin['joints']:
                key = bone_key(g['nodes'][j].get('name', ''))
                out[key] = self.worlds[j][:3, 3].copy()
        return out

    @property
    def extras(self):
        return ((self.glb.g.get('scenes') or [{}])[0].get('extras') or {}).get('aistudio', {}).get('base', {}) or {}


# ---- rasteriser ---------------------------------------------------------------------------------------------------------------------------------

def raster(xy, tris, size, depth=None, window=None):
    """Triangles to pixels. xy: (n,2) vertex positions in pixel units (a pixel i covers [i, i+1)); returns tri (H,W) int32 (-1 empty) and bary (H,W,2) float32
    (weights of the second and third corner). With `depth` (n,) the nearest triangle (largest depth) wins a pixel; without it the last one does.
    window = (x0, y0, w, h) rasterises only that part, in its own pixel frame."""
    if np.isscalar(size):
        width = height = int(size)
    else:
        width, height = size
    x0, y0 = (0, 0) if window is None else window[:2]
    if window is not None:
        width, height = window[2], window[3]
    tri_id = np.full((height, width), -1, np.int32)
    bary = np.zeros((height, width, 2), np.float32)
    best = np.full((height, width), -np.inf, np.float32) if depth is not None else None
    p = xy[tris] - np.array([x0, y0], float)  # (m,3,2)
    lo = np.floor(p.min(axis=1) - 0.5).astype(np.int64)
    hi = np.ceil(p.max(axis=1) - 0.5).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [width - 1, height - 1])
    span = np.maximum(hi - lo + 1, 0)
    ok = (span > 0).all(axis=1)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok &= np.abs(det) > 1e-12
    reach = span.max(axis=1)
    for bucket in (4, 8, 16, 32, 64, 128, 256, 1 << 20):
        sel = np.flatnonzero(ok & (reach <= bucket) & (reach > bucket // 2 if bucket > 4 else True))
        if not len(sel):
            continue
        b = min(bucket, int(reach[sel].max()))
        step = max(1, int(3_000_000 // (b * b)))
        for start in range(0, len(sel), step):
            ids = sel[start:start + step]
            gx = lo[ids, 0][:, None, None] + np.arange(b)[None, None, :]
            gy = lo[ids, 1][:, None, None] + np.arange(b)[None, :, None]
            dx = gx + 0.5 - p[ids, 0, 0][:, None, None]
            dy = gy + 0.5 - p[ids, 0, 1][:, None, None]
            d = det[ids][:, None, None]
            w1 = (dx * e2[ids, 1][:, None, None] - dy * e2[ids, 0][:, None, None]) / d
            w2 = (dy * e1[ids, 0][:, None, None] - dx * e1[ids, 1][:, None, None]) / d
            inside = (w1 >= -1e-6) & (w2 >= -1e-6) & (w1 + w2 <= 1 + 1e-6) & (gx <= hi[ids, 0][:, None, None]) & (gy <= hi[ids, 1][:, None, None]) & (gx < width) & (gy < height)
            ti, yi, xi = np.nonzero(inside)
            if not len(ti):
                continue
            px, py = gx[ti, 0, xi], gy[ti, yi, 0]
            a, c = w1[ti, yi, xi], w2[ti, yi, xi]
            tid = ids[ti]
            if depth is not None:
                z = depth[tris[tid, 0]] * (1 - a - c) + depth[tris[tid, 1]] * a + depth[tris[tid, 2]] * c
                order = np.argsort(z, kind='stable')
                px, py, a, c, tid, z = px[order], py[order], a[order], c[order], tid[order], z[order]
                win = z > best[py, px]
                px, py, a, c, tid, z = px[win], py[win], a[win], c[win], tid[win], z[win]
                best[py, px] = z
            tri_id[py, px] = tid
            bary[py, px, 0] = a
            bary[py, px, 1] = c
    return tri_id, bary


def interpolate(values, tris, tri_id, bary, fill=0.0):
    """A per-vertex attribute (n,k) at every raster pixel (H,W,k); pixels without a triangle get `fill`."""
    values = np.asarray(values, np.float64)
    if values.ndim == 1:
        values = values[:, None]
    have = tri_id >= 0
    t = tri_id[have]
    a, c = bary[have][:, 0:1].astype(np.float64), bary[have][:, 1:2].astype(np.float64)
    v = values[tris[t, 0]] * (1 - a - c) + values[tris[t, 1]] * a + values[tris[t, 2]] * c
    out = np.full(tri_id.shape + (values.shape[1],), fill, np.float64)
    out[have] = v
    return out


def pad_texels(image, covered, reach=24):
    """Colour carried outward from the covered texels (nearest one), so a filter at an island's edge never reads background."""
    near = ~covered
    dist, (iy, ix) = ndimage.distance_transform_edt(near, return_indices=True)
    out = image[iy, ix]
    if reach:
        far = dist > reach
        if far.any():
            out[far] = np.median(image[covered].reshape(-1, image.shape[2]), axis=0)
    return out


# ---- where the face is ---------------------------------------------------------------------------------------------------------------------------

def uv_mask_vertices(part, mask, threshold=100):
    """Vertex ids whose UV falls on a UV-space mask (rows are v * height, as glTF stores it)."""
    h, w = mask.shape
    r = np.clip((part.uv[:, 1] * h).astype(int), 0, h - 1)
    c = np.clip((part.uv[:, 0] * w).astype(int), 0, w - 1)
    return np.flatnonzero(mask[r, c] > threshold)


def eyeballs(scene):
    """Each eyeball as {side, centre, radius, ids, part}: the file's Eyes mesh split at the middle. side is the character's own: right = -x (a character faces +z)."""
    out = []
    for part in scene.of('eyes'):
        pos = part.pos
        # connected pieces (the two balls)
        n = len(pos)
        tris = part.tris
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        rows = np.r_[tris[:, 0], tris[:, 1], tris[:, 2]]
        cols = np.r_[tris[:, 1], tris[:, 2], tris[:, 0]]
        count, label = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
        pieces = []
        for k in range(count):
            ids = np.flatnonzero(label == k)
            if len(ids) < 30:
                continue
            c = pos[ids].mean(axis=0)
            r = float(np.median(np.linalg.norm(pos[ids] - c, axis=1)))
            pieces.append((ids, c, r))
        # an eye can be a ball and a shell round it (a cornea): one eye per side of the middle, the shell's size
        for side in ('right', 'left'):
            mine = [p for p in pieces if (p[1][0] > 0) == (side == 'left')]
            if not mine:
                continue
            ids = np.concatenate([p[0] for p in mine])
            centre = np.mean([p[1] for p in mine], axis=0)
            box = pos[ids]
            axes = (box.max(axis=0) - box.min(axis=0)) / 2
            out.append({'side': side, 'centre': (box.max(axis=0) + box.min(axis=0)) / 2, 'radius': float(min(axes[0], axes[1])), 'axes': axes, 'ids': ids, 'part': part})
    out.sort(key=lambda e: e['centre'][0])
    return out


def front_window(scene, centre, half, scale):
    """The front view's pixel frame for a window round a point: x right, y down. Returns a function from model xy to window pixels and the window size."""
    size = int(round(2 * half * scale))

    def to_px(xy):
        return np.stack([(xy[:, 0] - (centre[0] - half)) * scale, ((centre[1] + half) - xy[:, 1]) * scale], axis=1)

    def to_model(px):
        return np.stack([px[:, 0] / scale + (centre[0] - half), (centre[1] + half) - px[:, 1] / scale], axis=1)
    return to_px, to_model, size


def eye_slit(scene, ball, scale=14000.0):
    """The opening of the lids, measured on the fitted face: a front orthographic depth view round the eyeball; where the eyeball is the nearest thing, it shows through the lids.
    Returns the slit mask in window pixels, the window functions, and the opening's corners and rim in model xy."""
    c = ball['centre']
    half = ball['radius'] * 3.2
    to_px, to_model, size = front_window(scene, c, half, scale)
    pieces = []
    for part in scene.parts:
        if part.role in ('body', 'eyes', 'underwear'):
            near = np.flatnonzero(np.linalg.norm(part.pos[:, :2] - c[:2], axis=1) < half * 1.6)
            if not len(near):
                continue
            keep = np.zeros(len(part.pos), bool)
            keep[near] = True
            sel = part.tris[keep[part.tris].any(axis=1)]
            pieces.append((part, sel))
    best_body = np.full((size, size), -np.inf, np.float32)
    best_eye = np.full((size, size), -np.inf, np.float32)
    for part, sel in pieces:
        if part.role == 'underwear' or not len(sel):
            continue
        if part.role == 'eyes' and part is not ball['part']:
            continue
        tid, bary = raster(to_px(part.pos[:, :2]), sel, size, depth=part.pos[:, 2].astype(np.float32))
        z = interpolate(part.pos[:, 2], sel, tid, bary, fill=-np.inf)[..., 0].astype(np.float32)
        if part.role == 'eyes':
            # only this ball (the other one is far outside the window anyway)
            best_eye = np.maximum(best_eye, z)
        else:
            best_body = np.maximum(best_body, z)
    slit = best_eye > best_body + 1e-6
    # the connected opening that holds the eyeball's front pole
    pole = to_px(c[None, :2])[0]
    labels, count = ndimage.label(slit)
    if count == 0:
        return None
    near_label = labels[int(np.clip(pole[1], 0, size - 1)), int(np.clip(pole[0], 0, size - 1))]
    if near_label == 0:
        sizes = ndimage.sum(slit, labels, range(1, count + 1))
        near_label = int(np.argmax(sizes)) + 1
    slit = ndimage.binary_fill_holes(labels == near_label)
    ys, xs = np.nonzero(slit)
    if len(xs) < 40:
        return None
    return {'mask': slit, 'to_px': to_px, 'to_model': to_model, 'size': size, 'scale': scale}


def slit_outline(slit):
    """From a slit mask: its outer and inner corners (model xy: outer is the one farther from the face's middle), the upper rim and the lower rim as polylines (model xy), and its width and height."""
    mask = slit['mask']
    ys, xs = np.nonzero(mask)
    x_lo, x_hi = xs.min(), xs.max()
    cols = np.arange(x_lo, x_hi + 1)
    top = np.full(len(cols), np.nan)
    bot = np.full(len(cols), np.nan)
    for i, x in enumerate(cols):
        col = np.flatnonzero(mask[:, x])
        if len(col):
            top[i], bot[i] = col.min(), col.max() + 1
    good = ~np.isnan(top)
    cols, top, bot = cols[good] + 0.5, top[good], bot[good]
    upper = slit['to_model'](np.stack([cols, top], axis=1))
    lower = slit['to_model'](np.stack([cols, bot], axis=1))
    left = slit['to_model'](np.array([[cols[0], 0.5 * (top[0] + bot[0])]]))[0]
    right = slit['to_model'](np.array([[cols[-1], 0.5 * (top[-1] + bot[-1])]]))[0]
    return {'upper': upper, 'lower': lower, 'left': left, 'right': right, 'width': float(np.hypot(*(right - left))), 'height': float((bot - top).max() / slit['scale'])}


def nose_tip(scene, eye_y, mouth_y):
    """The most forward vertex of the face's middle between the eyes' height and the mouth's."""
    p = scene.body.pos
    pick = (np.abs(p[:, 0]) < 0.02) & (p[:, 1] < eye_y) & (p[:, 1] > mouth_y)
    ids = np.flatnonzero(pick)
    if not len(ids):
        return None
    return p[ids[np.argmax(p[ids, 2])]]
