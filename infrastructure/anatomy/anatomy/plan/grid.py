"""Extraction: a field's zero level set as a closed triangle mesh (docs/design.md §6 step 8, spec/geometry.md §2–§3).

`extract(node, lo, hi, voxel)` samples the field on a regular grid over [lo, hi] (mm) in a narrow band only: the grid is cut
into blocks of `block` cells (by default about BLOCK_MM of space, `block_for`); the field is evaluated on a coarse lattice (every block's corners and its centre) and a block is
kept when the surface can cross it (some sample within 1.5 × the block's diagonal of zero, or samples of both signs; the
field's primitives are distance bounds, so a block whose samples are all farther than that holds no surface). Each kept block
is evaluated at full resolution with `node.sdf(points, band=3 voxels)` (Union culling skips every primitive farther away) and
run through scikit-image's Lewiner marching cubes; neighbouring blocks share their boundary layer of nodes, so a vertex on a
shared edge is computed by both and welded by its grid edge (the edge's lower node and axis, not a rounded position). Node
values within 1/1000 of a voxel of zero are nudged outside, so no vertex sits on a node and every vertex names one edge.
Degenerate and duplicate triangles are dropped and the faces are oriented outward (positive signed volume): a closed surface
inside [lo, hi] gives a closed 2-manifold. Extraction is not differentiable; numpy is used at its boundary.

`chunks(V, F)`, when given, is called about every CHUNK_SHARE of the blocks with the triangles made since its last call (world
mm vertices, unwelded per block, and faces indexing them), so a long extraction can be drawn while it runs; the result is the
same with or without it.

`extract_parts` extracts each named field on its own padded bounds; `mesh_stats` measures a mesh (counts, boundary and non-
manifold edges, Euler characteristic, genus, volume, area, bounds).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch

from . import field as F

NUDGE = 1e-3  # × voxel: node values closer to zero than this are moved outside
BAND_VOXELS = 3.0  # full-resolution evaluation band (voxels)
REACH = 1.5  # × block diagonal: how far from zero a coarse sample may be for its block to be kept
BLOCK_MM = 20.0  # the side of an extraction block in space (block_for)
BATCH_POINTS = 1 << 18  # grid nodes of neighbouring active blocks evaluated in one call (a call's cost is mostly per node of the
# field, not per point: a body's union walks hundreds of parts whatever the points, so a batch of blocks costs little more
# than one; the values per point are the same)
CHUNK_SHARE = 0.02  # extract's `chunks` callback: the share of the blocks between calls


def _box(v) -> np.ndarray:
    if isinstance(v, torch.Tensor):
        v = v.detach().to(torch.float64).cpu().numpy()
    return np.asarray(v, np.float64).reshape(3)


def _values(node: F.Node, points: np.ndarray, band: float, dtype: torch.dtype) -> np.ndarray:
    with torch.no_grad():
        p = torch.from_numpy(np.ascontiguousarray(points)).to(device=F.default_device(), dtype=dtype)
        d = F.evaluate(node, p, band)
    return d.detach().to(torch.float64).cpu().numpy()


def _morton(b: np.ndarray) -> np.ndarray:
    """Z-order keys of block indices (n, 3): blocks close in space stay close in the order, so a batch of consecutive ones
    is a compact cluster and the field's culling by bounds keeps working within it."""
    key = np.zeros(len(b), np.int64)
    for bit in range(16):
        for axis in range(3):
            key |= ((b[:, axis].astype(np.int64) >> bit) & 1) << (3 * bit + axis)
    return key


def block_for(voxel: float) -> int:
    """Grid nodes per block side: about BLOCK_MM of space, at least 8 nodes, at most 32: a block near the surface is
    evaluated whole, so a coarse voxel with a fixed node count would evaluate a band tens of millimetres wide."""
    return int(min(32, max(8, round(BLOCK_MM / float(voxel)))))


def extract(node: F.Node, lo, hi, voxel: float, *, block: int | None = None, dtype: torch.dtype = torch.float32,
            progress: Callable[[int, int], None] | None = None,
            chunks: Callable[[np.ndarray, np.ndarray], None] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The zero level set of `node` over [lo, hi] at `voxel` mm: vertices (n, 3) float64 mm and faces (m, 3) int64.
    `chunks(V, F)` gets the triangles made since its last call about every CHUNK_SHARE of the blocks (world mm, unwelded)."""
    from skimage.measure import marching_cubes

    lo, hi = _box(lo), _box(hi)
    voxel = float(voxel)
    block = block_for(voxel) if block is None else int(block)
    if not voxel > 0:
        raise ValueError("The extraction voxel must be a positive size in millimetres.")
    if np.any(hi <= lo) or not np.all(np.isfinite(hi - lo)):
        raise ValueError("The extraction box needs finite bounds with hi above lo on every axis.")
    n = np.ceil((hi - lo) / voxel).astype(np.int64) + 1  # nodes per axis
    nb = np.maximum(1, np.ceil((n - 1) / block).astype(np.int64))  # blocks per axis
    diag = block * voxel * math.sqrt(3.0)
    reach = REACH * diag

    # Coarse lattice: block corners (clipped to the last node) and block centres.
    corner_idx = [np.minimum(np.arange(nb[a] + 1) * block, n[a] - 1) for a in range(3)]
    centre_idx = [0.5 * (corner_idx[a][:-1] + corner_idx[a][1:]) for a in range(3)]

    def lattice(idx):
        X, Y, Z = np.meshgrid(*(lo[a] + idx[a] * voxel for a in range(3)), indexing="ij")
        return np.stack([X, Y, Z], -1).reshape(-1, 3)

    C = _values(node, lattice(corner_idx), reach * 1.01, dtype).reshape(nb[0] + 1, nb[1] + 1, nb[2] + 1)
    M = _values(node, lattice(centre_idx), reach * 1.01, dtype).reshape(nb[0], nb[1], nb[2])
    corners = [C[i:i + nb[0], j:j + nb[1], k:k + nb[2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)] + [M]
    stack = np.stack(corners)
    active = (np.abs(stack).min(0) <= reach) | ((stack.min(0) < 0) & (stack.max(0) > 0))
    blocks = np.argwhere(active)
    blocks = blocks[np.argsort(_morton(blocks), kind="stable")]
    total = int(len(blocks))
    if progress:
        progress(0, total)

    band = BAND_VOXELS * voxel
    nudge = NUDGE * voxel
    ny1, nz1 = int(n[1]), int(n[2])
    keys_all: list[np.ndarray] = []
    verts_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    offset = 0
    every = max(1, int(total * CHUNK_SHARE))
    sent = [0, 0]  # blocks with triangles and vertices already handed to `chunks`

    def send(done: int) -> None:
        if chunks is None or len(faces_all) <= sent[0] or (done % every and done != total):
            return
        g = np.concatenate(verts_all[sent[0]:])
        f = np.concatenate(faces_all[sent[0]:]) - sent[1]
        sent[0], sent[1] = len(faces_all), offset
        chunks(lo[None] + g * voxel, f)

    def batches():
        """(start, values) of every active block, its nodes evaluated with its neighbours' in batches of BATCH_POINTS."""
        pending: list[tuple[np.ndarray, tuple[int, ...], np.ndarray]] = []
        size = 0

        def run():
            vals = _values(node, np.concatenate([pts for _, _, pts in pending]), band, dtype)
            at = 0
            for start, shape, pts in pending:
                yield start, vals[at:at + len(pts)].reshape(shape)
                at += len(pts)

        for bx, by, bz in blocks:
            start = np.array([bx, by, bz], np.int64) * block
            stop = np.minimum(start + block, n - 1)
            axes = [lo[a] + np.arange(start[a], stop[a] + 1) * voxel for a in range(3)]
            X, Y, Z = np.meshgrid(*axes, indexing="ij")
            pending.append((start, X.shape, np.stack([X, Y, Z], -1).reshape(-1, 3)))
            size += X.size
            if size >= BATCH_POINTS:
                yield from run()
                pending, size = [], 0
        if pending:
            yield from run()

    for done, (start, vals) in enumerate(batches()):
        vals = np.where(np.isnan(vals), band, np.minimum(vals, band))
        vals = np.where(np.abs(vals) < nudge, nudge, vals)
        if progress:
            progress(done + 1, total)
        if not (vals.min() < 0 < vals.max()):
            send(done + 1)
            continue
        v, f, _, _ = marching_cubes(vals, level=0.0, method="lewiner")
        if len(f) == 0:
            send(done + 1)
            continue
        g = v.astype(np.float64) + start[None].astype(np.float64)  # global index coordinates
        frac = np.abs(g - np.round(g))
        axis = frac.argmax(1)
        base = np.round(g).astype(np.int64)
        rows = np.arange(len(g))
        base[rows, axis] = np.floor(g[rows, axis]).astype(np.int64)
        keys_all.append(((base[:, 0] * ny1 + base[:, 1]) * nz1 + base[:, 2]) * 3 + axis)
        verts_all.append(g)
        faces_all.append(f.astype(np.int64) + offset)
        offset += len(g)
        send(done + 1)
    if not faces_all:
        return np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int64)

    keys = np.concatenate(keys_all)
    g = np.concatenate(verts_all)
    faces = np.concatenate(faces_all)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    V = lo[None] + g[first] * voxel
    faces = inverse.reshape(-1)[faces]
    return clean(V, faces)


def clean(V: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drops triangles with a repeated vertex and duplicate triangles (any winding), removes unused vertices and orients the
    whole mesh so its signed volume is positive (cavities stay inward)."""
    faces = np.asarray(faces, np.int64).reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    if len(faces):
        ranked = np.sort(faces, axis=1)
        order = np.lexsort((ranked[:, 2], ranked[:, 1], ranked[:, 0]))  # a row sort of millions of triangles, without np.unique's void view
        ranked = ranked[order]
        first = np.ones(len(ranked), bool)
        first[1:] = (ranked[1:] != ranked[:-1]).any(1)
        faces = faces[np.sort(order[first])]
    used, remap = np.unique(faces, return_inverse=True)
    V = np.asarray(V, np.float64)[used]
    faces = remap.reshape(-1, 3).astype(np.int64)
    if len(faces) and signed_volume(V, faces) < 0:
        faces = faces[:, [0, 2, 1]]
    return np.ascontiguousarray(V), np.ascontiguousarray(faces)


def signed_volume(V: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def extract_parts(parts: dict[str, F.Node], voxel: float, pad_voxels: int = 3, *, block: int | None = None,
                  dtype: torch.dtype = torch.float32,
                  progress: Callable[[str, int, int], None] | None = None,
                  chunks: Callable[[str, np.ndarray, np.ndarray], None] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each named field extracted on its own bounds padded by `pad_voxels` voxels. `progress(name, done, total)` per block,
    `chunks(name, V, F)` as extract's `chunks`."""
    out = {}
    pad = float(pad_voxels) * float(voxel)
    for name, node in parts.items():
        lo, hi = node.bounds()
        lo, hi = _box(lo) - pad, _box(hi) + pad
        if not np.all(np.isfinite(hi - lo)) or np.any(hi - lo > 2 * F.FAR):
            raise ValueError(f"The part {name!r} has unbounded geometry (a half-space?); it cannot be extracted on its bounds.")
        report = (lambda d, t, name=name: progress(name, d, t)) if progress else None
        piece = (lambda V, F_, name=name: chunks(name, V, F_)) if chunks else None
        out[name] = extract(node, lo, hi, voxel, block=block, dtype=dtype, progress=report, chunks=piece)
    return out


def mesh_stats(V: np.ndarray, F_: np.ndarray) -> dict:
    """Counts and measures of a triangle mesh: vertices, faces, edges, boundary edges (used once), non-manifold edges (used
    three or more times), components, Euler characteristic V − E + F, genus (summed over components; None unless closed and
    manifold), volume (mm³, signed), area (mm²) and bounds ([lo, hi] mm)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V = np.asarray(V, np.float64)
    faces = np.asarray(F_, np.int64).reshape(-1, 3)
    if len(faces) == 0:
        return {"vertices": int(len(V)), "faces": 0, "edges": 0, "boundary_edges": 0, "nonmanifold_edges": 0,
                "components": 0, "euler": int(len(V)), "genus": None, "volume_mm3": 0.0, "area_mm2": 0.0,
                "bounds": None, "watertight": False}
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    n_v = max(int(len(V)), int(faces.max()) + 1)
    _, counts = np.unique(e[:, 0] * n_v + e[:, 1], return_counts=True)
    used = np.unique(faces)
    nv, ne, nf = int(len(used)), int(len(counts)), int(len(faces))
    boundary = int((counts == 1).sum())
    nonmanifold = int((counts > 2).sum())
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    _, labels = connected_components(adj, directed=False)
    components = int(len(np.unique(labels[used])))
    euler = nv - ne + nf
    closed = boundary == 0 and nonmanifold == 0
    a, b, c = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    pts = V[used]
    return {"vertices": nv, "faces": nf, "edges": ne, "boundary_edges": boundary, "nonmanifold_edges": nonmanifold,
            "components": components, "euler": euler, "genus": (2 * components - euler) // 2 if closed else None,
            "volume_mm3": signed_volume(V, faces), "area_mm2": area,
            "bounds": [pts.min(0).tolist(), pts.max(0).tolist()], "watertight": closed}
