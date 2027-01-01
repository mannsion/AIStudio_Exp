"""As-rigid-as-possible surface deformation (Sorkine & Alexa 2007): local-global iterations with clamped cotan weights."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

from .laplacian import edge_weights


def deform(V: np.ndarray, F: np.ndarray, handles: np.ndarray, targets: np.ndarray, iters: int = 20) -> np.ndarray:
    """New vertices (n, 3) with the `handles` (vertex indices) at `targets` (k, 3) and every one-ring as rigid as it can stay.

    Spokes-and-rims energy Σᵢ Σⱼ wᵢⱼ‖(p'ᵢ − p'ⱼ) − Rᵢ(pᵢ − pⱼ)‖² on cotan weights floored at 0: the local step fits each
    rotation Rᵢ by SVD, the global step solves one cached sparse system for the free vertices (the first global step, with
    all Rᵢ = I, is the plain Laplacian deformation that seeds the iteration)."""
    V = np.asarray(V, np.float64)
    handles = np.asarray(handles, np.int64).ravel()
    targets = np.asarray(targets, np.float64).reshape(len(handles), 3)
    n = len(V)
    W = edge_weights(V, F, clamp=True).tocoo()
    i, j, w = W.row, W.col, W.data
    Lm = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()  # positive semidefinite
    free = np.setdiff1d(np.arange(n), handles)
    P = V.copy()
    P[handles] = targets
    if len(free) == 0 or iters < 0:
        return P
    Lff = Lm[free][:, free].tocsc() + 1e-9 * max(float(Lm.diagonal().mean()), 1e-12) * sp.identity(len(free), format="csc")
    Lfc = Lm[free][:, handles].tocsr()
    solve = factorized(Lff)
    edge = V[i] - V[j]  # (e, 3)

    def global_step(R: np.ndarray | None) -> np.ndarray:
        if R is None:
            rhs = np.zeros((n, 3))
        else:
            half = 0.5 * w[:, None] * (np.einsum("eab,eb->ea", R[i], edge) + np.einsum("eab,eb->ea", R[j], edge))
            rhs = np.zeros((n, 3))
            np.add.at(rhs, i, half)
        b = rhs[free] - Lfc @ targets
        out = P.copy()
        out[free] = np.stack([solve(np.ascontiguousarray(b[:, k])) for k in range(3)], axis=1)
        return out

    P = global_step(None)
    for _ in range(iters):
        new_edge = P[i] - P[j]
        S = np.zeros((n, 3, 3))
        np.add.at(S, i, w[:, None, None] * edge[:, :, None] * new_edge[:, None, :])
        U, _, Vt = np.linalg.svd(S)
        R = np.einsum("nba,ncb->nac", Vt, U)  # Vᵀᵀ Uᵀ = V Uᵀ
        flip = np.linalg.det(R) < 0
        if flip.any():
            U[flip, :, 2] *= -1.0
            R = np.einsum("nba,ncb->nac", Vt, U)
        P = global_step(R)
    return P
