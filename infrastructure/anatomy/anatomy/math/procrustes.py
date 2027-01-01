"""Procrustes alignment: the similarity transform that best maps one set of corresponding points onto another."""
from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None, scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama (1991): s, R (3x3 proper rotation, never a reflection), t minimising Σ wᵢ‖dstᵢ − (s·R·srcᵢ + t)‖².

    `weights` (n,) are per-pair weights (default equal); `scale=False` fixes s = 1 (rigid)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or len(src) < 1:
        raise ValueError("umeyama needs two (n, d) arrays of the same shape")
    n, d = src.shape
    w = np.ones(n) if weights is None else np.asarray(weights, np.float64)
    w = w / w.sum()
    mu_s = w @ src
    mu_d = w @ dst
    xs = src - mu_s
    xd = dst - mu_d
    cov = (xd * w[:, None]).T @ xs
    u, sv, vt = np.linalg.svd(cov)
    sign = np.ones(d)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1.0
    rot = u @ np.diag(sign) @ vt
    var_s = float(w @ (xs * xs).sum(axis=1))
    s = float((sv * sign).sum() / var_s) if scale and var_s > 0 else 1.0
    t = mu_d - s * rot @ mu_s
    return s, rot, t


def apply(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """s·R·p + t for every row p of `points`."""
    return s * np.asarray(points, np.float64) @ np.asarray(R).T + np.asarray(t)
