"""The texture helpers finish_stage builds on: GLB reading, z-buffers, texel lookup, seam blending and filling the texels nothing painted.

The surface is the anatomy worker's remeshed `surface.glb` (canonical frame, metres, welded) with its per triangle corner UVs. CPU
only (numpy and Blender's BVH), deterministic, no host state."""

import json
import struct

import bpy
import numpy

from .surface_stage import _png


# A texel lies on the surface the view sees when its depth is within this share of height of the z-buffer's [I], plus the
# slope bias: the z-buffer is read at the pixel the texel falls in, whose centre is up to a pixel's footprint across the
# surface, so on a surface turned away by angle a the depths there differ by up to that footprint times tan a (capped).
SLOPE_PIXELS = 1.0
SLOPE_CAP = 8.0
VISIBILITY_SHARE = 0.005
# Smoothing passes over the inpainted texels, and the outward padding of each chart, in texels.
SMOOTHING = 24
PADDING = 8
# Candidate pixels per rasterization chunk.
CHUNK = 1 << 21
GLB_MAGIC = 0x46546C67
COMPONENTS = {5126: numpy.float32, 5125: numpy.uint32, 5123: numpy.uint16, 5121: numpy.uint8}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


# ---- the surface ----------------------------------------------------------------------------------------------------------------

def _accessor(gltf, binary, index):
    accessor = gltf["accessors"][index]
    if "sparse" in accessor or "bufferView" not in accessor:
        raise ValueError("The surface's GLB uses sparse or empty accessors")
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = numpy.dtype(COMPONENTS[accessor["componentType"]]).newbyteorder("<")
    width = WIDTHS[accessor["type"]]
    count = accessor["count"]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride") or dtype.itemsize * width
    array = numpy.ndarray((count, width), dtype=dtype, buffer=binary, offset=offset, strides=(stride, dtype.itemsize))
    return numpy.array(array)


def read_glb(path):
    """Every triangle primitive of the GLB in order, merged: positions (n, 3) f64 and triangles (m, 3) i64, file order kept.

    Node transforms are not applied: the anatomy worker writes the surface in the canonical frame with none."""
    data = path.read_bytes()
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"{path.name} is not a GLB")
    at, gltf, binary = 12, None, b""
    while at + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, at)
        body = data[at + 8:at + 8 + length]
        if kind == 0x4E4F534A:
            gltf = json.loads(body)
        elif kind == 0x004E4942:
            binary = body
        at += 8 + length
    if gltf is None:
        raise ValueError(f"{path.name} has no glTF JSON")
    positions, triangles, offset = [], [], 0
    for mesh in gltf.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if primitive.get("mode", 4) != 4:
                continue
            points = _accessor(gltf, binary, primitive["attributes"]["POSITION"]).astype(numpy.float64)
            indices = (_accessor(gltf, binary, primitive["indices"]).reshape(-1).astype(numpy.int64)
                       if "indices" in primitive else numpy.arange(len(points), dtype=numpy.int64))
            positions.append(points)
            triangles.append(indices.reshape(-1, 3) + offset)
            offset += len(points)
    if not positions:
        raise ValueError(f"{path.name} holds no triangles")
    return numpy.concatenate(positions), numpy.concatenate(triangles)


def vertex_normals(vertices, faces):
    """Area-weighted vertex normals, unit length."""
    corners = vertices[faces]
    face = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = numpy.zeros_like(vertices)
    for k in range(3):
        numpy.add.at(normals, faces[:, k], face)
    length = numpy.linalg.norm(normals, axis=1, keepdims=True)
    return numpy.where(length > 1e-12, normals / numpy.maximum(length, 1e-12), 0.0)


# ---- rasterization --------------------------------------------------------------------------------------------------------------

def cover(points, width, height, chunk=CHUNK):
    """Triangles in continuous pixel coordinates (m, 3, 2), pixel centres at i + 0.5: yields (triangle, pixel, barycentrics) for
    every pixel centre inside a triangle (either winding), in chunks."""
    low, high = points.min(axis=1), points.max(axis=1)
    x0 = numpy.maximum(numpy.ceil(low[:, 0] - 0.5), 0).astype(numpy.int64)
    y0 = numpy.maximum(numpy.ceil(low[:, 1] - 0.5), 0).astype(numpy.int64)
    x1 = numpy.minimum(numpy.floor(high[:, 0] - 0.5), width - 1).astype(numpy.int64)
    y1 = numpy.minimum(numpy.floor(high[:, 1] - 0.5), height - 1).astype(numpy.int64)
    wide, tall = numpy.maximum(x1 - x0 + 1, 0), numpy.maximum(y1 - y0 + 1, 0)
    counts = wide * tall
    e1, e2 = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    den = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    counts[numpy.abs(den) < 1e-12] = 0
    live = numpy.flatnonzero(counts)
    start = 0
    while start < len(live):
        total, end = 0, start
        while end < len(live) and (end == start or total + counts[live[end]] <= chunk):
            total += counts[live[end]]
            end += 1
        tris = live[start:end]
        start = end
        n = counts[tris]
        tri = numpy.repeat(tris, n)
        k = numpy.arange(n.sum()) - numpy.repeat(numpy.cumsum(n) - n, n)
        w = wide[tri]
        px, py = x0[tri] + k % w, y0[tri] + k // w
        qx, qy = px + 0.5 - points[tri, 0, 0], py + 0.5 - points[tri, 0, 1]
        b1 = (qx * e2[tri, 1] - qy * e2[tri, 0]) / den[tri]
        b2 = (e1[tri, 0] * qy - e1[tri, 1] * qx) / den[tri]
        b0 = 1.0 - b1 - b2
        inside = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        yield tri[inside], (py * width + px)[inside], numpy.stack([b0[inside], b1[inside], b2[inside]], axis=1)


def _view_space(vertices, record):
    view = numpy.array(record["view"], dtype=numpy.float64).reshape(4, 4)
    camera = vertices @ view[:3, :3].T + view[:3, 3]
    depth = -camera[:, 2]
    safe = numpy.where(depth > 1e-9, depth, 1e-9)
    u = record["width"] / 2 + record["focalPx"] * camera[:, 0] / safe
    v = record["height"] / 2 - record["focalPx"] * camera[:, 1] / safe
    return u, v, depth


def zbuffer(vertices, faces, record):
    """The planar depth of the nearest surface per pixel of the shot (inf where none); triangles crossing the near plane are dropped."""
    width, height = record["width"], record["height"]
    u, v, depth = _view_space(vertices, record)
    keep = (depth[faces] > record["nearM"]).all(axis=1)
    tris = faces[keep]
    inverse = numpy.zeros(width * height, dtype=numpy.float64)
    points = numpy.stack([u[tris], v[tris]], axis=2)
    for tri, pixel, bary in cover(points, width, height):
        numpy.maximum.at(inverse, pixel, (bary / depth[tris[tri]]).sum(axis=1))
    with numpy.errstate(divide="ignore"):
        return numpy.where(inverse > 0, 1.0 / numpy.maximum(inverse, 1e-300), numpy.inf).reshape(height, width)


def texels(uv, faces_in_atlas, size):
    """The atlas's texels whose centres lie in its triangles: per texel the triangle (-1 none) and its barycentrics."""
    tri_of = numpy.full(size * size, -1, dtype=numpy.int64)
    bary = numpy.zeros((size * size, 3), dtype=numpy.float64)
    corners = uv[faces_in_atlas].astype(numpy.float64)
    points = numpy.stack([corners[..., 0] * size, (1.0 - corners[..., 1]) * size], axis=2)
    for tri, pixel, b in cover(points, size, size):
        tri_of[pixel] = faces_in_atlas[tri]
        bary[pixel] = b
    return tri_of, bary


# ---- pictures -------------------------------------------------------------------------------------------------------------------

def load_picture(path):
    """An image file as floats (height, width, 4), rows top first, the stored values (no colour management)."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        width, height = image.size
        if width == 0 or height == 0:
            raise ValueError(f"{path.name} is not a readable image")
        pixels = numpy.empty(width * height * 4, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[::-1].copy()


def _shift(array, dy, dx):
    """`array` moved by (dy, dx), the uncovered border False / zero."""
    out = numpy.zeros_like(array)
    h, w = array.shape[:2]
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = array[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))




def bilinear(image, x, y):
    """Samples of `image` (h, w, c) at continuous pixel coordinates (centres at i + 0.5), edges clamped."""
    h, w = image.shape[:2]
    fx, fy = numpy.clip(x - 0.5, 0, w - 1), numpy.clip(y - 0.5, 0, h - 1)
    ix, iy = numpy.minimum(fx.astype(numpy.int64), w - 2 if w > 1 else 0), numpy.minimum(fy.astype(numpy.int64), h - 2 if h > 1 else 0)
    ax, ay = (fx - ix)[:, None], (fy - iy)[:, None]
    jx, jy = numpy.minimum(ix + 1, w - 1), numpy.minimum(iy + 1, h - 1)
    top = image[iy, ix] * (1 - ax) + image[iy, jx] * ax
    bottom = image[jy, ix] * (1 - ax) + image[jy, jx] * ax
    return top * (1 - ay) + bottom * ay


# ---- filling, seams, padding ----------------------------------------------------------------------------------------------------

def peel(colour, known, allowed, limit):
    """Fills `allowed` texels not `known` ring by ring with the mean of their known 4-neighbours; `known` grows in place."""
    for _ in range(limit):
        todo = allowed & ~known
        if not todo.any():
            break
        total = numpy.zeros(colour.shape, dtype=numpy.float64)
        count = numpy.zeros(known.shape, dtype=numpy.float64)
        for dy, dx in NEIGHBOURS:
            near = _shift(known, dy, dx)
            total += _shift(colour, dy, dx) * near[..., None]
            count += near
        new = todo & (count > 0)
        if not new.any():
            break
        colour[new] = total[new] / count[new][:, None]
        known |= new


def smooth(colour, moving, allowed, rounds):
    """Jacobi rounds over the `moving` texels: each becomes the mean of its `allowed` 4-neighbours (a diffusion)."""
    for _ in range(rounds):
        total = numpy.zeros(colour.shape, dtype=numpy.float64)
        count = numpy.zeros(moving.shape, dtype=numpy.float64)
        for dy, dx in NEIGHBOURS:
            near = _shift(allowed, dy, dx)
            total += _shift(colour, dy, dx) * near[..., None]
            count += near
        update = moving & (count > 0)
        colour[update] = total[update] / count[update][:, None]


def seam_samples(vertices, faces, uv, atlas, sizes):
    """Samples along every UV seam (a mesh edge whose two triangles place it differently in UV space): per sample, for each side,
    the atlas, the side's triangle and the continuous texel position on the seam with the unit direction into its triangle."""
    m = len(faces)
    corner = numpy.array([[0, 1], [1, 2], [2, 0]])
    a = faces[:, corner[:, 0]].reshape(-1)
    b = faces[:, corner[:, 1]].reshape(-1)
    tri = numpy.repeat(numpy.arange(m), 3)
    ca, cb = numpy.tile(corner[:, 0], m), numpy.tile(corner[:, 1], m)
    low, high = numpy.minimum(a, b), numpy.maximum(a, b)
    key = low * (len(vertices) + 1) + high
    order = numpy.argsort(key, kind="stable")
    key = key[order]
    first = numpy.flatnonzero((key[:-1] == key[1:]) & numpy.concatenate([[True], key[1:-1] != key[:-2]]) & numpy.concatenate([key[2:] != key[1:-1], [True]]))
    one, two = order[first], order[first + 1]
    # each side's UVs of the edge's lower and higher vertex
    def ends(side):
        lower_is_a = a[side] == low[side]
        start = numpy.where(lower_is_a, ca[side], cb[side])
        end = numpy.where(lower_is_a, cb[side], ca[side])
        return uv[tri[side], start].astype(numpy.float64), uv[tri[side], end].astype(numpy.float64)
    s1, e1 = ends(one)
    s2, e2 = ends(two)
    seam = (atlas[tri[one]] != atlas[tri[two]]) | (numpy.abs(s1 - s2).max(axis=1) > 1e-6) | (numpy.abs(e1 - e2).max(axis=1) > 1e-6)
    one, two, s1, e1, s2, e2 = one[seam], two[seam], s1[seam], e1[seam], s2[seam], e2[seam]
    if not len(one):
        return None
    size1 = sizes[atlas[tri[one]]].astype(numpy.float64)
    size2 = sizes[atlas[tri[two]]].astype(numpy.float64)
    length = numpy.maximum(numpy.linalg.norm((e1 - s1) * size1[:, None], axis=1), numpy.linalg.norm((e2 - s2) * size2[:, None], axis=1))
    count = numpy.clip(numpy.ceil(length), 2, 64).astype(numpy.int64)
    edge = numpy.repeat(numpy.arange(len(one)), count)
    t = ((numpy.arange(count.sum()) - numpy.repeat(numpy.cumsum(count) - count, count)) + 0.5) / count[edge]

    def side(tri_side, start, end, size):
        point = start[edge] + (end[edge] - start[edge]) * t[:, None]
        texel = numpy.stack([point[:, 0], 1.0 - point[:, 1]], axis=1) * size[edge][:, None]
        centre = uv[tri_side[edge]].astype(numpy.float64).mean(axis=1)
        inward = numpy.stack([centre[:, 0], 1.0 - centre[:, 1]], axis=1) * size[edge][:, None] - texel
        inward /= numpy.maximum(numpy.linalg.norm(inward, axis=1, keepdims=True), 1e-12)
        return {"atlas": atlas[tri_side[edge]].astype(numpy.int64), "texel": texel, "inward": inward}
    return side(tri[one], s1, e1, size1), side(tri[two], s2, e2, size2)


def _texel_index(side, depth, sizes):
    position = side["texel"] + side["inward"] * (depth + 0.5)
    size = sizes[side["atlas"]]
    x = numpy.clip(numpy.floor(position[:, 0]).astype(numpy.int64), 0, size - 1)
    y = numpy.clip(numpy.floor(position[:, 1]).astype(numpy.int64), 0, size - 1)
    return side["atlas"], y * size + x


def _gather(stack, atlas, index):
    """Per sample, the value of `stack[atlas]` at its flat texel `index` (one array per atlas)."""
    channels = stack[0].reshape(stack[0].shape[0] * stack[0].shape[1], -1).shape[1]
    out = numpy.zeros((len(index), channels), dtype=stack[0].dtype)
    for value in numpy.unique(atlas):
        pick = atlas == value
        flat = stack[value].reshape(stack[value].shape[0] * stack[value].shape[1], -1)
        out[pick] = flat[index[pick]]
    return out


def seam_pairs(grids, samples, sizes, footprints, depth=0):
    """The colours on both sides of each seam sample `depth` texels in, where both texels are on a chart."""
    one, two = samples
    a1, i1 = _texel_index(one, depth, sizes)
    a2, i2 = _texel_index(two, depth, sizes)
    good = _gather(footprints, a1, i1)[:, 0] & _gather(footprints, a2, i2)[:, 0]
    a1, i1, a2, i2 = a1[good], i1[good], a2[good], i2[good]
    return (a1, i1, _gather(grids, a1, i1)), (a2, i2, _gather(grids, a2, i2))




def blend_seams(grids, samples, sizes, footprints, band):
    """Each side's texels move toward the two sides' mean, fully at the seam and less with each texel inward over `band`."""
    if samples is None:
        return
    for depth in range(band):
        (a1, i1, c1), (a2, i2, c2) = seam_pairs(grids, samples, sizes, footprints, depth)
        if not len(c1):
            continue
        mean = (c1 + c2) / 2
        share = 1.0 - depth / band
        for atlas, index, colour in ((a1, i1, c1), (a2, i2, c2)):
            moved = colour + (mean - colour) * share
            for value in numpy.unique(atlas):
                pick = atlas == value
                grids[value].reshape(-1, 3)[index[pick]] = moved[pick]


