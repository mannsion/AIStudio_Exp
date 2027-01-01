"""A shape field's warp (3d-implementation.md §5.2): one biharmonic deformation of the surface with the moved landmarks as
handles. The displacement d minimises ∫ (Δd)² (the bi-Laplacian Lᵀ M⁻¹ L on the cotangent Laplacian L and the Voronoi mass M),
with the handles' displacements and the fixed vertices' zero as boundary conditions. A free vertex in a piece of the mesh that
holds no handle and no fixed vertex stays where it is. Vertex order and faces are written back unchanged, so topology, UVs and
weights carry over by vertex identity.

Inputs: `surface.glb`. Params: `handles` ([{ vertex, to: [x, y, z] }]), `fixed` (vertex indices).
Result: { moved, maxDisplacementM, flipped (triangles whose normal turned past 90°) }. Writes `warped.glb`.
"""

from __future__ import annotations

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh, save_glb

OP = "warp"

# A vertex displaced by less than this is not counted as moved (m).
MOVED_M = 1e-7


def _normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corners = vertices[faces]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def bilaplacian(vertices: np.ndarray, faces: np.ndarray):
    """Lᵀ M⁻¹ L: the cotangent Laplacian with the Voronoi mass (a zero mass is floored, so a degenerate corner stays finite)."""
    import igl
    import scipy.sparse as sp

    v = np.ascontiguousarray(vertices, np.float64)
    f = np.ascontiguousarray(faces, np.int64)
    lap = igl.cotmatrix(v, f).tocsr()
    lap.data = np.nan_to_num(lap.data, nan=0.0, posinf=0.0, neginf=0.0)
    mass = np.asarray(igl.massmatrix(v, f, igl.MASSMATRIX_TYPE_VORONOI).diagonal(), np.float64)
    floor = max(float(mass[mass > 0].mean()) * 1e-8 if (mass > 0).any() else 1e-12, 1e-30)
    inverse = sp.diags(1.0 / np.maximum(np.nan_to_num(mass, nan=0.0), floor))
    return (lap.T @ inverse @ lap).tocsr()


def displacement(vertices: np.ndarray, faces: np.ndarray, handles: dict[int, np.ndarray], fixed: set[int]) -> np.ndarray:
    """The biharmonic displacement (n, 3) with `handles` (vertex → displacement) and `fixed` (zero) as boundary conditions."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    n = len(vertices)
    known = np.zeros(n, bool)
    d = np.zeros((n, 3), np.float64)
    for vertex, move in handles.items():
        known[vertex] = True
        d[vertex] = move
    known[list(fixed)] = True

    # A piece of the mesh with nothing known has no boundary condition: it stays.
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    graph = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, piece = connected_components(graph, directed=False)
    anchored = np.zeros(piece.max() + 1, bool)
    anchored[np.unique(piece[known])] = True
    known |= ~anchored[piece]

    free = np.flatnonzero(~known)
    if len(free) == 0:
        return d
    q = bilaplacian(vertices, faces)
    bound = np.flatnonzero(known)
    rhs = -(q[free][:, bound] @ d[bound])
    solve = splu(q[free][:, free].tocsc())
    d[free] = solve.solve(np.ascontiguousarray(rhs))
    return d


def run(job: Job) -> dict:
    params = job.params or {}
    job.progress("reading", 0, 3)
    vertices, faces = load_mesh(job.input("surface.glb"))
    n = len(vertices)

    handles: dict[int, np.ndarray] = {}
    for handle in params.get("handles") or []:
        vertex = int(handle["vertex"])
        to = np.asarray(handle["to"], np.float64)
        if not 0 <= vertex < n:
            raise ValueError(f"Handle vertex {vertex} is not on the surface ({n} vertices).")
        if to.shape != (3,) or not np.isfinite(to).all():
            raise ValueError(f"Handle vertex {vertex} needs a finite 'to' [x, y, z].")
        handles[vertex] = to - vertices[vertex]
    if not handles:
        raise ValueError("A warp needs at least one handle.")
    fixed = {int(v) for v in params.get("fixed") or []}
    if any(not 0 <= v < n for v in fixed):
        raise ValueError(f"A fixed vertex is not on the surface ({n} vertices).")
    both = fixed & handles.keys()
    if both:
        raise ValueError(f"Vertex {min(both)} is both a handle and fixed.")

    job.progress("solving", 1, 3)
    d = displacement(vertices, faces, handles, fixed)
    if not np.isfinite(d).all():
        raise ValueError("The warp's solve did not converge (a non-finite displacement).")
    warped = vertices + d

    job.progress("writing", 2, 3)
    save_glb(job.output("warped.glb"), warped, faces)
    before, after = _normals(vertices, faces), _normals(warped, faces)
    lengths = np.linalg.norm(d, axis=1)
    result = {
        "moved": int((lengths > MOVED_M).sum()),
        "maxDisplacementM": float(lengths.max()) if n else 0.0,
        "flipped": int(((before * after).sum(axis=1) < 0).sum()),
    }
    job.progress("done", 3, 3)
    return result
