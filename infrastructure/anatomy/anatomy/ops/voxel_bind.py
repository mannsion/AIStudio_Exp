"""Geodesic voxel binding (Dionne & de Lasa 2013), one of S10's five weight fields (3d-implementation.md §11 S10): the surface
is voxelised solid (voxel centres inside by Open3D's occupancy, plus every voxel holding a vertex, a face centre or an edge
midpoint, so thin parts stay connected), each bone's voxels (its segment sampled every half voxel) seed a multi-source
Dijkstra over the solid's 26-neighbour grid, and a vertex's weight for a bone is ((1 - falloff) d + falloff d²)^-2 of that
geodesic distance d (plus the vertex's offset from its voxel centre, in units of the body's longest extent). The top `slots`
are kept and renormalised. A vertex no bone reaches inside the solid falls back to straight-line distances to the segments.
Writes `voxel.joint.u16` and `voxel.weight.f32` (anatomy/tets.py).

Input: `surface.glb`. Params: `bones`, `resolution` (voxels along the longest extent, default 256), `falloff` (in [0, 1],
default 0.2), `slots` (default 4). Result: { slots, maxInfluences, partitionError, joints, weights, voxels (solid count) }.
"""

from __future__ import annotations

import itertools

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.raycast import make_scene
from anatomy.tets import bones_of, keep_top, segment_distance, write_weights

OP = "voxel_bind"

NAME = "voxel"
RESOLUTION = 256
FALLOFF = 0.2
SLOTS = 4
# The 13 neighbour offsets of one half of the 26-neighbourhood; each undirected edge is listed once.
OFFSETS = [o for o in itertools.product((-1, 0, 1), repeat=3) if o > (0, 0, 0)]


def voxelize(vertices: np.ndarray, faces: np.ndarray, resolution: int) -> tuple[np.ndarray, float, np.ndarray]:
    """The grid's origin, voxel size and solid mask (x, y, z) of a closed surface, one voxel of padding around it."""
    import open3d as o3d

    low, high = vertices.min(axis=0), vertices.max(axis=0)
    size = float((high - low).max()) / resolution
    if size <= 0:
        raise ValueError("surface.glb has no extent.")
    origin = low - size
    dims = np.ceil((high - low) / size).astype(np.int64) + 3
    scene = make_scene(vertices, faces)
    solid = np.zeros(tuple(dims), bool)
    ys, zs = np.meshgrid(np.arange(dims[1]), np.arange(dims[2]), indexing="ij")
    for x in range(dims[0]):
        centres = origin + (np.stack([np.full(ys.shape, x), ys, zs], axis=-1).reshape(-1, 3) + 0.5) * size
        inside = scene.compute_occupancy(o3d.core.Tensor(centres.astype(np.float32))).numpy()
        solid[x] = inside.reshape(ys.shape) > 0.5
    corners = vertices[faces]
    marks = np.concatenate([vertices, corners.mean(axis=1), (corners + np.roll(corners, 1, axis=1)).reshape(-1, 3) / 2])
    cells = np.clip(np.floor((marks - origin) / size).astype(np.int64), 0, dims - 1)
    solid[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    return origin, size, solid


def grid_graph(solid: np.ndarray, size: float) -> tuple[object, np.ndarray]:
    """The solid voxels' 26-neighbour graph (edge length = centre distance) and the node id per voxel (-1 when empty)."""
    from scipy.sparse import coo_matrix

    node = np.full(solid.shape, -1, np.int64)
    node[solid] = np.arange(int(solid.sum()))
    rows, cols, lengths = [], [], []
    nx, ny, nz = solid.shape
    for ox, oy, oz in OFFSETS:
        a = (slice(max(0, -ox), nx - max(0, ox)), slice(max(0, -oy), ny - max(0, oy)), slice(max(0, -oz), nz - max(0, oz)))
        b = (slice(max(0, ox), nx - max(0, -ox)), slice(max(0, oy), ny - max(0, -oy)), slice(max(0, oz), nz - max(0, -oz)))
        both = solid[a] & solid[b]
        rows.append(node[a][both])
        cols.append(node[b][both])
        lengths.append(np.full(int(both.sum()), size * np.sqrt(ox * ox + oy * oy + oz * oz)))
    n = int(solid.sum())
    graph = coo_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return graph, node


def bone_sources(head: np.ndarray, tail: np.ndarray, origin: np.ndarray, size: float, node: np.ndarray,
                 centres: np.ndarray) -> np.ndarray:
    """The solid voxels a bone's segment passes through; the solid voxel nearest the segment when it passes through none."""
    steps = max(2, int(np.ceil(np.linalg.norm(tail - head) / (size / 2))) + 1)
    points = head + np.linspace(0.0, 1.0, steps)[:, None] * (tail - head)
    cells = np.floor((points - origin) / size).astype(np.int64)
    inside = np.all((cells >= 0) & (cells < node.shape), axis=1)
    ids = node[cells[inside, 0], cells[inside, 1], cells[inside, 2]]
    ids = np.unique(ids[ids >= 0])
    if len(ids):
        return ids
    return np.array([int(segment_distance(centres, head[None], tail[None])[:, 0].argmin())])


def falloff_weights(distance: np.ndarray, falloff: float, floor: float) -> np.ndarray:
    """((1 - falloff) d + falloff d²)^-2 per entry; an unreachable (infinite) distance weighs 0."""
    d = np.maximum(distance, floor)
    w = 1.0 / ((1 - falloff) * d + falloff * d * d) ** 2
    return np.where(np.isfinite(distance), w, 0.0)


def run(job: Job) -> dict:
    from scipy.sparse.csgraph import dijkstra

    params = job.params or {}
    ids, heads, tails, _ = bones_of(params)
    resolution = int(params.get("resolution", RESOLUTION))
    falloff = float(params.get("falloff", FALLOFF))
    slots = int(params.get("slots", SLOTS))
    if not 16 <= resolution <= 1024:
        raise ValueError("resolution must lie in [16, 1024].")
    if not 0 <= falloff <= 1:
        raise ValueError("falloff must lie in [0, 1].")
    if slots < 1:
        raise ValueError("slots must be at least 1.")

    job.progress("reading", 0, len(ids) + 3)
    vertices, faces = load_mesh(job.input("surface.glb"))
    job.progress("voxelising", 1, len(ids) + 3)
    origin, size, solid = voxelize(vertices, faces, resolution)
    graph, node = grid_graph(solid, size)
    centres = origin + (np.argwhere(solid) + 0.5) * size
    cells = np.clip(np.floor((vertices - origin) / size).astype(np.int64), 0, np.array(solid.shape) - 1)
    vertex_node = node[cells[:, 0], cells[:, 1], cells[:, 2]]
    offset = np.linalg.norm(vertices - (origin + (cells + 0.5) * size), axis=1)
    scale = float((vertices.max(axis=0) - vertices.min(axis=0)).max())

    distance = np.full((len(vertices), len(ids)), np.inf)
    for bone in range(len(ids)):
        job.progress("distances", 2 + bone, len(ids) + 3)
        sources = bone_sources(heads[bone], tails[bone], origin, size, node, centres)
        field = dijkstra(graph, directed=False, indices=sources, min_only=True)
        distance[vertex_node >= 0, bone] = field[vertex_node[vertex_node >= 0]] + offset[vertex_node >= 0]

    weights = falloff_weights(distance / scale, falloff, size / 2 / scale)
    lost = weights.sum(axis=1) <= 0
    if lost.any():
        weights[lost] = falloff_weights(segment_distance(vertices[lost], heads, tails) / scale, falloff, size / 2 / scale)
    joints, top = keep_top(weights, slots)
    result = write_weights(job, NAME, joints, top)
    result["voxels"] = int(solid.sum())
    job.progress("done", len(ids) + 3, len(ids) + 3)
    return result
