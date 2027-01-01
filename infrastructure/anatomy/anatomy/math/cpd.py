"""Coherent Point Drift (Myronenko & Song 2010): register a source cloud Y onto a target cloud X without correspondences.

Both clouds are normalised together to a unit box first; the E-step runs in chunks so no dense N×M matrix above ~50M
entries is ever held; subsampling is deterministic (seeded)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

_BLOCK = 4_000_000  # entries of one E-step chunk (well under the 50M cap)


def _normalise(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre and scale (shared by both clouds) that put their joint bounding box in a unit cube."""
    both = np.vstack([X, Y])
    lo, hi = both.min(axis=0), both.max(axis=0)
    centre = (lo + hi) / 2.0
    scale = float((hi - lo).max())
    return centre, scale if scale > 0 else 1.0


def _sample(P: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if len(P) <= count:
        return P
    return P[np.sort(rng.choice(len(P), count, replace=False))]


def _estep(X: np.ndarray, T: np.ndarray, sigma2: float, w: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Posterior sums for GMM centres T (M, D) over data X (N, D): P1 (M,), Pt1 (N,), PX (M, D), and Np = ΣP."""
    n, d = X.shape
    m = len(T)
    c = (2.0 * np.pi * sigma2) ** (d / 2.0) * w / (1.0 - w) * m / n
    chunk = max(1, _BLOCK // m)
    p1 = np.zeros(m)
    pt1 = np.zeros(n)
    px = np.zeros((m, d))
    t2 = (T * T).sum(axis=1)
    for a in range(0, n, chunk):
        xc = X[a:a + chunk]
        dist = t2[:, None] - 2.0 * T @ xc.T + (xc * xc).sum(axis=1)[None, :]
        k = np.exp(-np.maximum(dist, 0.0) / (2.0 * sigma2))
        k /= k.sum(axis=0)[None, :] + c
        p1 += k.sum(axis=1)
        pt1[a:a + chunk] = k.sum(axis=0)
        px += k @ xc
    return p1, pt1, px, float(p1.sum())


def _initial_sigma2(X: np.ndarray, T: np.ndarray) -> float:
    n, d = X.shape
    m = len(T)
    chunk = max(1, _BLOCK // m)
    total = 0.0
    t2 = (T * T).sum(axis=1)
    for a in range(0, n, chunk):
        xc = X[a:a + chunk]
        total += float(np.maximum(t2[:, None] - 2.0 * T @ xc.T + (xc * xc).sum(axis=1)[None, :], 0.0).sum())
    return max(total / (d * m * n), 1e-12)


def _mean_distance(X: np.ndarray, T: np.ndarray) -> float:
    """Mean distance from each moved source point to its nearest target point."""
    return float(cKDTree(X).query(T)[0].mean())


def rigid(X: np.ndarray, Y: np.ndarray, w: float = 0.0, max_iter: int = 100, tol: float = 1e-6, sample: int = 6000, seed: int = 0) -> tuple[tuple[float, np.ndarray, np.ndarray], dict]:
    """Rigid CPD with isotropic scale: ((s, R, t), report) such that s·R·y + t lands the source Y on the target X.

    `w` is the outlier fraction in [0, 1); the report holds iterations, sigma2 and the final mean distance (input units)."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    if not 0.0 <= w < 1.0:
        raise ValueError("w must be in [0, 1)")
    rng = np.random.default_rng(seed)
    centre, k = _normalise(X, Y)
    Xn = _sample((X - centre) / k, sample, rng)
    Yn = _sample((Y - centre) / k, sample, rng)
    d = Xn.shape[1]
    s, R, t = 1.0, np.eye(d), np.zeros(d)
    sigma2 = _initial_sigma2(Xn, Yn)
    prev = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        T = s * Yn @ R.T + t
        p1, pt1, px, Np = _estep(Xn, T, sigma2, w)
        if Np <= 1e-12:
            break
        mu_x = Xn.T @ pt1 / Np
        mu_y = Yn.T @ p1 / Np
        Xh = Xn - mu_x
        Yh = Yn - mu_y
        A = (px - p1[:, None] * mu_x).T @ Yh
        u, sv, vt = np.linalg.svd(A)
        c = np.eye(d)
        c[-1, -1] = np.linalg.det(u @ vt)
        R = u @ c @ vt
        trAR = float(np.trace(A.T @ R))
        s = trAR / float((p1 * (Yh * Yh).sum(axis=1)).sum())
        t = mu_x - s * R @ mu_y
        sigma2 = max((float((pt1 * (Xh * Xh).sum(axis=1)).sum()) - s * trAR) / (Np * d), 1e-12)
        if abs(prev - sigma2) < tol * max(sigma2, 1e-12) and it > 1:
            break
        prev = sigma2
    t_out = k * t + centre - s * R @ centre
    moved = s * np.asarray(Y) @ R.T + t_out
    return (float(s), R, t_out), {"iterations": it, "sigma2": float(sigma2 * k * k), "meanDistance": _mean_distance(X, moved)}


def _gauss(A: np.ndarray, B: np.ndarray, beta: float) -> np.ndarray:
    d2 = (A * A).sum(axis=1)[:, None] - 2.0 * A @ B.T + (B * B).sum(axis=1)[None, :]
    return np.exp(-np.maximum(d2, 0.0) / (2.0 * beta * beta))


def nonrigid(X: np.ndarray, Y: np.ndarray, beta: float, lam: float, w: float = 0.1, max_iter: int = 60, tol: float = 1e-6, rank: int = 150, sample: int = 6000, seed: int = 0) -> tuple[Callable[[np.ndarray], np.ndarray], dict]:
    """Non-rigid CPD: (warp, report) where warp(points) maps ANY points of the source space onto the target.

    The displacement field is G(points, Y_sample)·W with G a Gaussian kernel of width `beta` (a fraction of the joint
    bounding-box size, 0.1–0.3 for a body) and `lam` the motion-coherence weight; G is replaced by its `rank` largest
    eigenpairs and the update solved with the Woodbury identity. The report holds iterations, sigma2 and meanDistance."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    if not 0.0 <= w < 1.0:
        raise ValueError("w must be in [0, 1)")
    rng = np.random.default_rng(seed)
    centre, k = _normalise(X, Y)
    Xn = _sample((X - centre) / k, sample, rng)
    Ys = _sample((Y - centre) / k, sample, rng)
    m, d = Ys.shape
    G = _gauss(Ys, Ys, beta)
    r = min(rank, m - 1) if m > 2 else 0
    if r >= 1 and r < m - 1:
        lamb, Q = eigsh(G, k=r, which="LA")
    else:
        lamb, Q = np.linalg.eigh(G)
    keep = lamb > 1e-10
    lamb, Q = lamb[keep], Q[:, keep]
    Wm = np.zeros((m, d))
    GW = np.zeros((m, d))
    sigma2 = _initial_sigma2(Xn, Ys)
    prev = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        T = Ys + GW
        p1, pt1, px, Np = _estep(Xn, T, sigma2, w)
        if Np <= 1e-12:
            break
        # (G + λσ² d(P1)⁻¹) W = d(P1)⁻¹ PX − Y, solved with Woodbury on G ≈ Q Λ Qᵀ
        p1s = np.maximum(p1, 1e-12)
        rhs = px / p1s[:, None] - Ys
        ainv = p1s / (lam * sigma2)  # A⁻¹ diagonal, A = λσ² d(P1)⁻¹
        inner = np.diag(1.0 / lamb) + Q.T @ (ainv[:, None] * Q)
        Wm = ainv[:, None] * rhs - ainv[:, None] * (Q @ np.linalg.solve(inner, Q.T @ (ainv[:, None] * rhs)))
        GW = Q @ (lamb[:, None] * (Q.T @ Wm))
        T = Ys + GW
        sigma2 = max((float((pt1 * (Xn * Xn).sum(axis=1)).sum()) - 2.0 * float(np.sum(px * T)) + float((p1 * (T * T).sum(axis=1)).sum())) / (Np * d), 1e-12)
        if abs(prev - sigma2) < tol * max(sigma2, 1e-12) and it > 1:
            break
        prev = sigma2

    def warp(points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, np.float64)
        pn = (pts - centre) / k
        out = np.empty_like(pn)
        chunk = max(1, _BLOCK // m)
        for a in range(0, len(pn), chunk):
            out[a:a + chunk] = pn[a:a + chunk] + _gauss(pn[a:a + chunk], Ys, beta) @ Wm
        return out * k + centre

    return warp, {"iterations": it, "sigma2": float(sigma2 * k * k), "meanDistance": _mean_distance(X, warp(Y))}
