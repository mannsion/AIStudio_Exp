"""Surface fairness of a triangle mesh: discrete curvatures, the Willmore energy and the biharmonic fairing solve.

`curvatures` measures the mean curvature H (cotangent Laplacian over the Voronoi mass, positive where the surface bulges
along its outward normal) and the Gaussian curvature K (angle defect over the mass) per vertex. `energy` is the Willmore
energy ∫(H² − K)dA (zero for a sphere, which has H² = K) with its per-vertex density. `fair` solves the linearised Willmore
problem min ‖M⁻¹Lx‖²_M with the non-free vertices fixed.
"""
import igl
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def vertex_normals(V, F):
    """Area-weighted outward vertex normals (unit)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def _operators(V, F):
    L = igl.cotmatrix(V, F).tocsr()
    M = igl.massmatrix(V, F, igl.MASSMATRIX_TYPE_VORONOI)
    return L, np.asarray(M.diagonal(), np.float64)


def curvatures(V, F):
    """Per-vertex (H, K, area): signed mean curvature, Gaussian curvature and the Voronoi area."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    L, m = _operators(V, F)
    m = np.maximum(m, 1e-300)
    hn = (L @ V) / m[:, None]  # the mean curvature normal, 2H pointing inward
    H = -0.5 * np.einsum("ij,ij->i", hn, vertex_normals(V, F))
    angle = np.zeros(len(V))
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]
        b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        cos = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)
        np.add.at(angle, F[:, k], np.arccos(np.clip(cos, -1.0, 1.0)))
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    boundary = np.zeros(len(V), bool)
    boundary[uniq[count == 1].ravel()] = True
    K = (np.where(boundary, np.pi, 2.0 * np.pi) - angle) / m
    return H, K, m


def density(V, F):
    """Per-vertex Willmore density H² − K."""
    H, K, _ = curvatures(V, F)
    return H * H - K


def energy(V, F):
    """Willmore energy ∫(H² − K)dA and the per-vertex density."""
    H, K, area = curvatures(V, F)
    d = H * H - K
    return float(np.sum(d * area)), d


def fair(V, F, free_mask, iters=1):
    """Biharmonic (linearised Willmore) fairing: min ‖M⁻¹Lx‖²_M over the free vertices, the others fixed; returns V'."""
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64)
    free = np.asarray(free_mask, bool)
    if not free.any():
        return V
    fixed = ~free
    for _ in range(max(1, int(iters))):
        L, m = _operators(V, F)
        Q = (L @ sp.diags(1.0 / np.maximum(m, 1e-300)) @ L).tocsr()
        Qff = Q[free][:, free]
        if not fixed.any():
            Qff = Qff + 1e-10 * sp.identity(Qff.shape[0]) * (abs(Qff.diagonal()).max() or 1.0)
        rhs = -(Q[free][:, fixed] @ V[fixed]) if fixed.any() else np.zeros((int(free.sum()), 3))
        lu = spla.splu(Qff.tocsc())
        V[free] = np.stack([lu.solve(rhs[:, c]) for c in range(3)], axis=1)
    return V
