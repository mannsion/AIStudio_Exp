"""Cotangent Laplace–Beltrami operator, Voronoi mass, differential coordinates and Laplacian surface editing."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized


def _cot_angles(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """(m, 3) cotangent of each triangle's angle at corner 0, 1, 2."""
    p = V[F]
    cot = np.empty(F.shape, np.float64)
    for k in range(3):
        a = p[:, (k + 1) % 3] - p[:, k]
        b = p[:, (k + 2) % 3] - p[:, k]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        cot[:, k] = (a * b).sum(axis=1) / np.maximum(cross, 1e-300)
    return cot


def edge_weights(V: np.ndarray, F: np.ndarray, clamp: bool = False) -> sp.csr_matrix:
    """Symmetric edge weights wᵢⱼ = ½(cot α + cot β); `clamp` floors them at 0 (ARAP's stable variant)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    cot = _cot_angles(V, F)
    i = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])  # edge opposite corner 0 is (1, 2), and so on
    j = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    w = 0.5 * np.concatenate([cot[:, 0], cot[:, 1], cot[:, 2]])
    n = len(V)
    W = sp.coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
    W = W + W.T
    if clamp:
        W.data = np.maximum(W.data, 0.0)
        W.eliminate_zeros()
    return W


def cotan(V: np.ndarray, F: np.ndarray) -> sp.csc_matrix:
    """Sparse cotangent Laplacian L (n, n) with the igl.cotmatrix sign: off-diagonals +wᵢⱼ, diagonal −Σⱼ wᵢⱼ (negative semidefinite)."""
    W = edge_weights(V, F)
    return (W - sp.diags(np.asarray(W.sum(axis=1)).ravel())).tocsc()


def mass(V: np.ndarray, F: np.ndarray) -> sp.csc_matrix:
    """Diagonal Voronoi mass matrix (Meyer et al. 2003): each vertex's mixed Voronoi area, obtuse triangles split by area."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    p = V[F]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    cot = _cot_angles(V, F)
    sq = np.stack([((p[:, (k + 1) % 3] - p[:, (k + 2) % 3]) ** 2).sum(axis=1) for k in range(3)], axis=1)  # edge opposite corner k
    obtuse = cot < 0
    tri_obtuse = obtuse.any(axis=1)
    part = np.empty(F.shape, np.float64)
    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        voronoi = (cot[:, k1] * sq[:, k1] + cot[:, k2] * sq[:, k2]) / 8.0  # edges at corner k are opposite corners k2 and k1
        part[:, k] = np.where(tri_obtuse, np.where(obtuse[:, k], area / 2.0, area / 4.0), voronoi)
    m = np.zeros(len(V))
    np.add.at(m, F.ravel(), part.ravel())
    return sp.diags(m).tocsc()


def differential(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Differential coordinates Δ = L·V (n, 3): the surface's own relief, the quantity an edit keeps."""
    return cotan(V, F) @ np.asarray(V, np.float64)


def edit(V: np.ndarray, F: np.ndarray, anchors: np.ndarray, targets: np.ndarray, weight: float = 10.0, delta: np.ndarray | None = None) -> np.ndarray:
    """Laplacian surface editing: V' minimising ‖L·V' − δ‖² + w²‖A·V' − u‖² (A picks the anchors, u their targets).

    Solves (LᵀL + w²AᵀA)V' = Lᵀδ + w²Aᵀu per axis with one cached factorisation; `delta` defaults to the mesh's own Δ."""
    V = np.asarray(V, np.float64)
    anchors = np.asarray(anchors, np.int64).ravel()
    targets = np.asarray(targets, np.float64).reshape(len(anchors), 3)
    if len(anchors) == 0:
        raise ValueError("a Laplacian edit needs at least one anchor")
    n = len(V)
    L = cotan(V, F)
    d = L @ V if delta is None else np.asarray(delta, np.float64)
    A = sp.csc_matrix((np.ones(len(anchors)), (np.arange(len(anchors)), anchors)), shape=(len(anchors), n))
    w2 = float(weight) ** 2
    solve = factorized((L.T @ L + w2 * (A.T @ A)).tocsc())
    rhs = L.T @ d + w2 * (A.T @ targets)
    return np.stack([solve(np.ascontiguousarray(rhs[:, k])) for k in range(3)], axis=1)
