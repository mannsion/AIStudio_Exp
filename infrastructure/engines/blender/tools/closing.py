"""Which points of a closed surface lie buried under that surface's own closing. Runs outside Blender, whose Python has no scipy: pockets.py hands it the surface as arrays and reads the answer back.

A closing is what a ball rolled over the surface from outside cannot get into: the volume grown by the ball's radius and shrunk back by it. A gap narrower than the ball stays filled, a sharp crease gets
a little rounding, and everything else comes back as it was. What then lies well under the filled surface is the wall of a pocket."""
import sys
import time

import numpy as np
from scipy import ndimage


def solid(points, triangles, low, shape, voxel):
    """The inside of a closed surface on a grid, by counting crossings up each column: a column's centre is inside between its first and second crossing, its third and fourth, and so on.
    points: the surface's vertices. triangles: its faces. low: the grid's corner. shape: its size in voxels. Every triangle counts, also those above and below the grid."""
    at = (np.asarray(points, np.float64) - low) / voxel
    # (column centres stand a hair off the half voxel, so that none lies exactly on an edge between two triangles and is counted twice or not at all)
    centre = np.array([0.5 + 1.1e-5, 0.5 + 0.7e-5])
    corner = at[np.asarray(triangles)]
    # (a triangle many columns wide is cut in four until it is not: the columns under each are then few, and counted in a few passes)
    for _ in range(12):
        wide = np.ptp(corner[:, :, :2], axis=1).max(axis=1) > 8
        if not wide.any():
            break
        a, b, c = corner[wide, 0], corner[wide, 1], corner[wide, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        corner = np.concatenate([corner[~wide], np.stack([a, ab, ca], axis=1), np.stack([ab, b, bc], axis=1), np.stack([ca, bc, c], axis=1), np.stack([ab, bc, ca], axis=1)])
    first = np.ceil(corner[:, :, :2].min(axis=1) - centre).astype(np.int64)
    last = np.floor(corner[:, :, :2].max(axis=1) - centre).astype(np.int64)
    first = np.maximum(first, 0)
    last = np.minimum(last, np.array(shape[:2]) - 1)
    span = last - first + 1
    crossings = []
    alive = (span > 0).all(axis=1)
    for dx in range(int(span[alive, 0].max()) if alive.any() else 0):
        for dy in range(int(span[alive, 1].max()) if alive.any() else 0):
            with_cell = np.flatnonzero(alive & (span[:, 0] > dx) & (span[:, 1] > dy))
            if not len(with_cell):
                continue
            column = first[with_cell] + (dx, dy)
            spot = column + centre
            a, b, c = corner[with_cell, 0], corner[with_cell, 1], corner[with_cell, 2]
            whole = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            flat = np.abs(whole) < 1e-14
            whole = np.where(flat, 1.0, whole)
            u = ((b[:, 0] - spot[:, 0]) * (c[:, 1] - spot[:, 1]) - (b[:, 1] - spot[:, 1]) * (c[:, 0] - spot[:, 0])) / whole
            v = ((c[:, 0] - spot[:, 0]) * (a[:, 1] - spot[:, 1]) - (c[:, 1] - spot[:, 1]) * (a[:, 0] - spot[:, 0])) / whole
            w = 1.0 - u - v
            inside = (u >= 0) & (v >= 0) & (w >= 0) & ~flat
            crossings.append(np.c_[column[inside], (u * a[:, 2] + v * b[:, 2] + w * c[:, 2])[inside]])
    grid = np.zeros(shape, bool)
    if not crossings:
        return grid
    crossings = np.concatenate(crossings)
    column = crossings[:, 0].astype(np.int64) * shape[1] + crossings[:, 1].astype(np.int64)
    order = np.lexsort((crossings[:, 2], column))
    column, height = column[order], crossings[order, 2]
    # each column's crossings in pairs, counted from its own first
    starts = np.r_[0, np.flatnonzero(np.diff(column)) + 1]
    place = np.arange(len(column)) - np.repeat(starts, np.diff(np.r_[starts, len(column)]))
    enters = np.flatnonzero((place % 2 == 0) & (np.r_[column[1:] == column[:-1], False]))
    bottom = np.clip(np.ceil(height[enters] - 0.5), 0, shape[2]).astype(np.int64)
    top = np.clip(np.floor(height[enters + 1] - 0.5) + 1, 0, shape[2]).astype(np.int64)
    filled = np.zeros((shape[0] * shape[1], shape[2] + 1), np.int32)
    keep = top > bottom
    np.add.at(filled, (column[enters][keep], bottom[keep]), 1)
    np.add.at(filled, (column[enters][keep], top[keep]), -1)
    return (np.cumsum(filled, axis=1)[:, :shape[2]] > 0).reshape(shape)


def buried(points, triangles, low, high, voxel, reach, under=1.5):
    """Which of the points lie more than `under` voxels below the surface's own closing by a ball of radius `reach`, inside the box from `low` to `high`. Outside it nothing is buried."""
    points = np.asarray(points, np.float64)
    margin = int(np.ceil(reach / voxel)) + 4
    corner = np.asarray(low, np.float64) - margin * voxel
    shape = tuple(int(n) for n in np.ceil((np.asarray(high, np.float64) - corner) / voxel).astype(np.int64) + margin)
    clock = time.time()
    inside = solid(points, triangles, corner, shape, voxel)
    print(f'[closing {time.time() - clock:.1f}s] solid on {shape} voxels', flush=True)
    clock = time.time()
    radius = reach / voxel
    # grown by the ball, then shrunk by it: both as distances, so the ball is round
    grown = ndimage.distance_transform_edt(~inside) <= radius
    closed = ndimage.distance_transform_edt(grown) > radius
    closed |= inside
    print(f'[closing {time.time() - clock:.1f}s] grown and shrunk', flush=True)
    clock = time.time()
    depth = ndimage.distance_transform_edt(closed)
    print(f'[closing {time.time() - clock:.1f}s] depth', flush=True)
    cell = np.floor((points - corner) / voxel).astype(np.int64)
    within = ((points >= low) & (points <= high)).all(axis=1) & (cell >= 0).all(axis=1) & (cell < shape).all(axis=1)
    out = np.zeros(len(points), bool)
    found = cell[within]
    # (a point of the surface sits in a voxel at the solid's own edge: a voxel deep already when nothing covers it)
    out[within] = depth[found[:, 0], found[:, 1], found[:, 2]] > under + 1.0
    return out


def spikes(points, triangles, low, high, voxel, radius, height, size, margin=1.5):
    """Which points lie on a spike: a thin thing that stands out of the surface and is short in every direction along it, such as a horn on a band's edge that a view-synthesis picture put there and
    the shape model faithfully built. A ball of radius `radius` rolled inside the solid cannot get into it (a morphological opening removes it); a point on what the opening removes is `thin`.
    Thin points are grouped along the surface; a group is a spike when it rises at least `height` above the opened surface and is no longer than `size` anywhere: a hem's lip or a long ridge is thin
    too, but it runs on, and it is meant. Returns the mask of the points on spikes, and a list of the groups found (centre, height, size) as the log wants them."""
    from scipy import sparse
    from scipy.sparse import csgraph
    points = np.asarray(points, np.float64)
    triangles = np.asarray(triangles)
    margin_voxels = int(np.ceil(radius / voxel)) + 4
    corner = np.asarray(low, np.float64) - margin_voxels * voxel
    shape = tuple(int(n) for n in np.ceil((np.asarray(high, np.float64) - corner) / voxel).astype(np.int64) + margin_voxels)
    inside = solid(points, triangles, corner, shape, voxel)
    reach = radius / voxel
    core = ndimage.distance_transform_edt(inside) > reach
    away = ndimage.distance_transform_edt(~core)
    cell = np.floor((points - corner) / voxel).astype(np.int64)
    within = ((points >= low) & (points <= high)).all(axis=1) & (cell >= 0).all(axis=1) & (cell < shape).all(axis=1)
    rise = np.zeros(len(points))
    found = cell[within]
    # (a point of the surface sits in the solid's own outermost voxel; the opening puts the surface of the figure at `reach` from the core)
    rise[within] = (away[found[:, 0], found[:, 1], found[:, 2]] - reach) * voxel
    thin = rise > margin * voxel
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = edges[thin[edges[:, 0]] & thin[edges[:, 1]]]
    count = len(points)
    graph = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    _, group = csgraph.connected_components(graph, directed=False)
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    mask = np.zeros(count, bool)
    found_groups = []
    for label in np.unique(group[thin]):
        members = np.flatnonzero(thin & (group == label))
        reach_up = float(rise[members].max())
        extent = float(np.ptp(points[members], axis=0).max())
        # (a needle is tall for its width: a patch of skin that came out thin, or a pocket's thin cap, is wide for its height)
        if reach_up >= height and extent <= size and reach_up >= 0.5 * extent:
            mask[members] = True
            # (the horn stands on a skirt of skin that rises into it: the thin part ends where the ball fits, and the skirt is part of what is taken)
            for near in tree.query_ball_point(points[members], radius * 1.5):
                mask[near] = True
            found_groups.append({'at': points[members[np.argmax(rise[members])]].tolist(), 'height': reach_up, 'size': extent, 'points': int(len(members))})
    return mask, found_groups


if __name__ == '__main__':
    source, target = sys.argv[1], sys.argv[2]
    given = np.load(source)
    if 'radius' in given:
        import json
        mask, groups = spikes(given['points'], given['triangles'], given['low'], given['high'], float(given['voxel']), float(given['radius']), float(given['height']), float(given['size']))
        np.save(target, mask)
        with open(target + '.json', 'w') as file:
            json.dump(groups, file)
    else:
        np.save(target, buried(given['points'], given['triangles'], given['low'], given['high'], float(given['voxel']), float(given['reach'])))
