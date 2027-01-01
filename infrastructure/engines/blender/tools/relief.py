"""The relief on a body's skin, taken off. A shape model carves abs, cords in the neck, muscle lines and fine streaks into every figure, whatever its picture shows, and they
are then fitted into the quads, baked into the normal map and painted into the skin. Here the body between the chin, the wrists and the ankles is drawn soft, and its forms stay:
a breast, a knee, a navel and the hem of what she wears are forms, an ab is relief.

How, in two passes of the same kind: the surface is drawn fair, every wave in it shorter than a given length taken out, and the head, hands and feet do not move at all.
First on the surface itself, for what is finer than a fingertip (`GRAIN`: streaks, facets, the scratch along an ab's groove). There a hem stops it: a neighbour standing above or
below a point's own plane by more than `STEP` does not pull on it. Then on a coarse copy, for the relief itself (`WAVE`): the points are gathered into cells the size of a fingertip
and the cells are drawn fair, none moving further than `REACH`. What the copy moved by is carried back to every point of the real surface as one smooth shift: a hem or a crease is far
sharper than the shift is, so it rides along whole and stays as crisp as it was. (The fine pass has to come first: a streak finer than the cells is read by them as a ripple of
their own size, and carried back into the surface as one. And the coarse pass stops at nothing: stopping it at sharp bends left the hems jagged, cell by cell.)

Runs in the engine's own Python on arrays (numpy, scipy): no Blender. Lengths are shares of the figure's height. A figure stands head up, +Z, facing -Y, as body.py measures it.
usage: python relief.py <in.glb> <out.glb> [strength]"""
import json
import math
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WAVE = 0.045
GRAIN = 0.007
CELL = 0.0022
REACH = 0.0035
STEP = 0.00032
BAND = 0.012


def normals_of(points, triangles):
    """A unit normal at every point, each triangle counted by its area."""
    corners = points[triangles]
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.stack([sum(np.bincount(triangles[:, corner], weights=faces[:, axis], minlength=len(points)) for corner in range(3)) for axis in range(3)], axis=1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)


def free_of(points, marks, band=BAND):
    """How free each point is to move, 0 to 1: the body between the chin, the wrists and the ankles is, with a band `band` of the height wide leading into what is not."""
    width = band * marks['height']

    def ramp(value, low, high):
        return np.clip((value - low) / (high - low), 0.0, 1.0)

    below_chin = 1.0 - ramp(points[:, 2], marks['chin'] - width, marks['chin'])
    inside_wrists = 1.0 - ramp(np.abs(points[:, 0] - marks['center_x']), marks['wrist_reach'] - width, marks['wrist_reach'])
    above_ankles = ramp(points[:, 2], marks['ankle'], marks['ankle'] + width)
    return below_chin * inside_wrists * above_ankles


def cells_of(points, normals, size):
    """Gathers the points into cells `size` wide, the two sides of a thin part (facing apart) in cells of their own. Returns each point's cell and the number of cells."""
    place = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    side = np.argmax(np.abs(normals), axis=1)
    side = side * 2 + (normals[np.arange(len(normals)), side] < 0)
    span = int(place.max()) + 2
    key = ((place[:, 0] * span + place[:, 1]) * span + place[:, 2]) * 6 + side
    _, cell = np.unique(key, return_inverse=True)
    cell = cell.reshape(-1)
    return cell, int(cell.max()) + 1


def coarse_of(points, normals, triangles, cell, count):
    """The coarse copy: where each cell is, which way it faces, and which cells touch (two cells with an edge of the surface between them)."""
    members = np.bincount(cell, minlength=count).astype(np.float64)
    centre = np.stack([np.bincount(cell, weights=points[:, axis], minlength=count) for axis in range(3)], axis=1) / members[:, None]
    facing = np.stack([np.bincount(cell, weights=normals[:, axis], minlength=count) for axis in range(3)], axis=1)
    facing /= np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-20)
    first = cell[np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])]
    second = cell[np.concatenate([triangles[:, 1], triangles[:, 2], triangles[:, 0]])]
    apart = first != second
    low, high = np.minimum(first[apart], second[apart]), np.maximum(first[apart], second[apart])
    pairs = np.unique(low * count + high)
    return centre, facing, np.stack([pairs // count, pairs % count], axis=1)


def fair(points, pairs, free, wave, pull=None, reach=None, steps=600, exact=1e-3, field=None):
    """A surface drawn fair: every wave shorter than `wave` taken out of it. `pairs` are its edges. A point with free 0 stays; no point moves further than `reach`; `pull` says, edge
    by edge, how much its two ends draw on each other (1 unless given). Returns the new points. With `field` (a value or several at every point), that is what is made fair over the
    surface, and returned, and the surface stays.

    It is the surface that bends least while staying near itself: the sum over the points of hold |x' - x|^2 + tau |L x'|^2 at its smallest, L the mean of a point's neighbours less the
    point itself. tau is set per point from the length of its own edges, so a wave is the same length where the points are dense and where they are sparse."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import LinearOperator, cg
    count = len(points)
    a, b = pairs[:, 0], pairs[:, 1]
    pull = np.ones(len(a)) if pull is None else pull
    weights = coo_matrix((np.concatenate([pull, pull]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(count, count)).tocsr()
    degree = np.asarray(weights.sum(axis=1)).ravel()
    # a point no edge reaches has no neighbours: its own mean is itself
    alone = degree == 0
    degree[alone] = 1.0
    mean = (diags(1.0 / degree) @ weights + diags(alone.astype(np.float64))).tocsr()
    length = np.linalg.norm(points[a] - points[b], axis=1)
    touching = np.maximum(np.bincount(a, minlength=count) + np.bincount(b, minlength=count), 1)
    local = (np.bincount(a, weights=length, minlength=count) + np.bincount(b, weights=length, minlength=count)) / touching
    # a few points with no length to their edges (a cap's corner drawn onto its neighbour) would be held a million times harder than the rest, and the solving, which measures
    # itself against the hardest of them, would stop before it had moved anything else: no point counts as closer to its neighbours than a fifth of what is usual
    usual = float(np.median(local[local > 0])) if np.any(local > 0) else 1.0
    local = np.maximum(local, 0.2 * usual)
    # (a wave of length w has, on points h apart, the value (2 pi h / w)^2 / 4 under L; tau is one over its square, so that wave is halved and shorter ones go)
    tau = 1.0 / ((2 * np.pi * local / wave) ** 2 / 4) ** 2
    hold = 1.0 + 1e4 * (1.0 - free) ** 2
    mean_t = mean.T.tocsr()

    def bending(x):
        y = mean @ x - x
        return mean_t @ (tau * y) - tau * y

    # solved for the change, not for the place: how exact it is is then measured against the relief, which is a thousandth of where a point stands
    system = LinearOperator((count, count), matvec=lambda x: hold * x + bending(x), dtype=np.float64)
    before = LinearOperator((count, count), matvec=lambda x: x / (hold + tau), dtype=np.float64)
    value = points if field is None else field
    change = np.zeros_like(value, dtype=np.float64)
    for axis in range(value.shape[1]):
        wanted = -bending(value[:, axis])
        if np.any(wanted):
            change[:, axis], _ = cg(system, wanted, rtol=exact, maxiter=steps, M=before)
    if field is not None:
        return field + change
    if reach is not None:
        far = np.linalg.norm(change, axis=1)
        change *= (reach * np.tanh(far / reach) / np.maximum(far, 1e-20))[:, None]
    return points + change * free[:, None]


def edges_of(triangles, count):
    """Every edge of a surface once, as pairs of its points."""
    low = np.minimum(triangles, np.roll(triangles, -1, axis=1)).ravel()
    high = np.maximum(triangles, np.roll(triangles, -1, axis=1)).ravel()
    pairs = np.unique(low * count + high)
    return np.stack([pairs // count, pairs % count], axis=1)


def across(points, normals, pairs, step):
    """How much the two ends of each edge draw on each other on the real surface: all of it on smooth skin, nothing when one stands above or below the other's own plane by more than
    about `step` (the two sides of a hem, the walls of a crease)."""
    a, b = pairs[:, 0], pairs[:, 1]
    along = points[b] - points[a]
    off = np.maximum(np.abs((along * normals[a]).sum(axis=1)), np.abs((along * normals[b]).sum(axis=1)))
    return np.exp(-(off / step) ** 2) + 1e-6


def carried(points, normals, centre, facing, shift, near=8):
    """What the coarse copy moved by, read at every point of the real surface: the mean of its nearest cells' shifts, the nearer the heavier, a cell facing another way left out."""
    from scipy.spatial import cKDTree
    distance, index = cKDTree(centre).query(points, k=near, workers=-1)
    width = np.maximum(distance[:, min(3, near - 1)], 1e-20)[:, None]
    weight = np.exp(-0.5 * (distance / width) ** 2) * np.clip((facing[index] * normals[:, None, :]).sum(axis=2), 0.0, 1.0)
    total = weight.sum(axis=1)
    weight[total < 1e-9, 0] = 1.0
    total = weight.sum(axis=1)
    return (shift[index] * weight[:, :, None]).sum(axis=1) / total[:, None]


def neighbours_mean(triangles, count):
    """The matrix that takes a value at every point of a surface to the mean of it over the point's neighbours."""
    from scipy.sparse import coo_matrix, diags
    a = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])
    b = np.concatenate([triangles[:, 1], triangles[:, 2], triangles[:, 0]])
    weights = coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)).tocsr()
    degree = np.asarray(weights.sum(axis=1)).ravel()
    alone = degree == 0
    degree[alone] = 1.0
    return diags(1.0 / degree) @ weights + diags(alone.astype(np.float64))


def soften(points, triangles, marks, strength=1.0, wave=WAVE, grain=GRAIN, cell=CELL, reach=REACH, even=8):
    """The surface with its relief taken off between the chin, the wrists and the ankles. strength 0 leaves it, 1 takes all of it; wave, grain, cell and reach are shares of the
    height. Returns the new points and what was done."""
    height = marks['height']
    free = free_of(points, marks)
    made = points
    clock = [time.time()]

    def lap(what):
        now = time.time()
        print(f'[relief {now - clock[0]:.1f}s] {what}', flush=True)
        clock[0] = now
    if grain:
        normals = normals_of(points, triangles)
        pairs = edges_of(triangles, len(points))
        lap('edges and weights')
        made = fair(points, pairs, free, grain * height, pull=across(points, normals, pairs, STEP * height), steps=300)
        lap('fine grain drawn fair')
    normals = normals_of(made, triangles)
    of, count = cells_of(made, normals, cell * height)
    centre, facing, touching = coarse_of(made, normals, triangles, of, count)
    loose = free_of(centre, marks)
    move = fair(centre, touching, loose, wave * height, reach=reach * height) - centre
    # a limb drawn fair is also drawn a little thinner, the thinner it is the more (a wrist by a tenth): that is its form, not relief. Of what each cell moved in or out along
    # its own normal, the part that is the same over a long stretch is taken back
    along = (move * facing).sum(axis=1, keepdims=True)
    move -= fair(centre, touching, np.ones(count), 2.5 * wave * height, field=along) * facing * loose[:, None]
    lap('coarse copy drawn fair')
    shift = carried(made, normals, centre, facing, move)
    lap('carried back')
    if even:
        # the shift itself made even from point to point, so nothing of the cells' own size is left in it
        mean = neighbours_mean(triangles, len(points))
        for _ in range(int(even)):
            shift = mean @ shift
    lap('shift made even')
    made = made + shift * free[:, None]
    made = points + strength * (made - points)
    moved = np.linalg.norm(made - points, axis=1)
    return made, {'cells': count, 'softened': round(float((free > 0.5).mean()), 4), 'movedMean': round(float(moved[free > 0.5].mean() / height), 6), 'movedMost': round(float(moved.max() / height), 6)}


def read_glb(path):
    """A plain surface from a GLB: its document, its data, and where its points and triangles lie in the data. One mesh of one part, as the shape and refine steps write it."""
    with open(path, 'rb') as file:
        raw = file.read()
    if raw[:4] != b'glTF':
        raise ValueError('not a GLB')
    size, kind = struct.unpack_from('<II', raw, 12)
    document = json.loads(raw[20:20 + size])
    start = 20 + size
    data_size, data_kind = struct.unpack_from('<II', raw, start)
    if kind != 0x4e4f534a or data_kind != 0x004e4942:
        raise ValueError('a GLB of an unknown layout')
    data = bytearray(raw[start + 8:start + 8 + data_size])
    parts = [part for mesh in document.get('meshes', []) for part in mesh.get('primitives', [])]
    if len(parts) != 1 or parts[0].get('mode', 4) != 4 or 'indices' not in parts[0] or set(parts[0]['attributes']) - {'POSITION', 'NORMAL'}:
        raise ValueError('a mesh of more than one plain part')
    if any(key in node for node in document.get('nodes', []) for key in ('matrix', 'rotation', 'scale', 'translation')):
        raise ValueError('a mesh that is moved by its scene')

    def view(accessor, kinds):
        entry = document['accessors'][accessor]
        inside = document['bufferViews'][entry['bufferView']]
        if entry['componentType'] not in kinds or inside.get('byteStride') or 'sparse' in entry:
            raise ValueError('a mesh stored in a way this does not read')
        return entry, inside.get('byteOffset', 0) + entry.get('byteOffset', 0)

    kinds = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
    where, offset = view(parts[0]['attributes']['POSITION'], (5126,))
    points = np.frombuffer(data, dtype=np.float32, count=where['count'] * 3, offset=offset).reshape(-1, 3).astype(np.float64)
    index, index_offset = view(parts[0]['indices'], (5125, 5123))
    triangles = np.frombuffer(data, dtype=kinds[index['componentType']], count=index['count'], offset=index_offset).reshape(-1, 3).astype(np.int64)
    return {'document': document, 'data': data, 'position': (parts[0]['attributes']['POSITION'], offset), 'part': parts[0]}, points, triangles


def write_glb(path, source, points):
    """The same GLB with its points where they are now; normals it carried are dropped, for they are no longer its own."""
    document, data = source['document'], source['data']
    accessor, offset = source['position']
    stored = points.astype('<f4')
    data[offset:offset + stored.nbytes] = stored.tobytes()
    document['accessors'][accessor]['min'] = [float(value) for value in stored.min(axis=0)]
    document['accessors'][accessor]['max'] = [float(value) for value in stored.max(axis=0)]
    source['part']['attributes'].pop('NORMAL', None)
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    data = bytes(data) + b'\x00' * (-len(data) % 4)
    with open(path, 'wb') as file:
        file.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(text) + 8 + len(data)))
        file.write(struct.pack('<II', len(text), 0x4e4f534a) + text)
        file.write(struct.pack('<II', len(data), 0x004e4942) + data)


def soften_glb(source, target, strength=1.0, **settings):
    """A figure's GLB (glTF's frame: +Y up, facing +Z) with its body drawn soft. Returns what was done."""
    import body
    held, points, triangles = read_glb(source)
    standing = np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)
    marks = body.measure(standing, triangles)
    made, done = soften(standing, triangles, marks, strength=strength, **settings)
    write_glb(target, held, np.stack([made[:, 0], made[:, 2], -made[:, 1]], axis=1))
    return {**done, 'points': len(points), 'strength': strength}


if __name__ == '__main__':
    print(json.dumps(soften_glb(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0)))
