"""Clothoid regularity of closed planar contours (n, 2): curvature should be linear in arc length.

The contour is a closed polygon; curvature is the turning angle at a vertex over the mean of its two edge lengths.
`regularity` measures how far κ is from piecewise linear, `inflections`, `g2_jump` and `monotone_score` read the curvature
comb, and `smooth` low-passes the turning angle and re-integrates a closed contour.
"""
import numpy as np


def _ccw(contour):
    c = np.asarray(contour, np.float64)
    x, y = c[:, 0], c[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return (c if area >= 0 else c[::-1]), area >= 0


def _edge_angles(c):
    e = np.roll(c, -1, axis=0) - c
    return np.arctan2(e[:, 1], e[:, 0]), np.linalg.norm(e, axis=1)


def arc_length(contour):
    """Cumulative arc length at each vertex (starts at 0) and the total length."""
    c = np.asarray(contour, np.float64)
    d = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    return np.concatenate([[0.0], np.cumsum(d[:-1])]), float(d.sum())


def curvature(contour):
    """κ at each vertex (turning angle over the mean adjacent edge length; positive for a counter-clockwise bend)."""
    c, ccw = _ccw(contour)
    th, ds = _edge_angles(c)
    turn = (th - np.roll(th, 1) + np.pi) % (2 * np.pi) - np.pi
    k = turn / np.maximum(0.5 * (ds + np.roll(ds, 1)), 1e-300)
    return k if ccw else -k[::-1]


def derivatives(contour):
    """(s, κ, κ′, κ″) per vertex with central differences on the non-uniform arc length."""
    c = np.asarray(contour, np.float64)
    s, _ = arc_length(c)
    k = curvature(c)
    h = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)  # edge i -> i+1
    hm = np.roll(h, 1)
    d1 = (np.roll(k, -1) - np.roll(k, 1)) / (h + hm)
    d2 = 2.0 * ((np.roll(k, -1) - k) / h - (k - np.roll(k, 1)) / hm) / (h + hm)
    return s, k, d1, d2


def regularity(contour):
    """Σ(κᵢ₊₁ − 2κᵢ + κᵢ₋₁)²/Δs³ over the contour, normalised by the mean κ² times the length (0 = clothoid-regular)."""
    c = np.asarray(contour, np.float64)
    k = curvature(c)
    h = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    ds = 0.5 * (h + np.roll(h, 1))
    sec = np.roll(k, -1) - 2 * k + np.roll(k, 1)
    total = float(np.sum(sec ** 2 / ds ** 3))
    norm = float(np.mean(k ** 2) * h.sum())
    return total / max(norm, 1e-300)


def inflections(contour):
    """Number of sign changes of κ around the contour (ignoring |κ| below 1e-6 of the largest)."""
    k = curvature(contour)
    k = k[np.abs(k) > 1e-6 * max(np.abs(k).max(), 1e-300)]
    if len(k) < 2:
        return 0
    return int(np.sum(np.sign(k) != np.sign(np.roll(k, -1))))


def g2_jump(contour):
    """Largest curvature jump between neighbouring vertices."""
    k = curvature(contour)
    return float(np.abs(np.roll(k, -1) - k).max())


def monotone_score(contour, tol=0.01):
    """Share of steps in which κ moves in the direction of its segment between significant extrema (1 = monotone).

    Extrema are found with a hysteresis of `tol` times the κ range, so sampling noise is not an extremum.
    """
    k = curvature(contour)
    n = len(k)
    rng = float(k.max() - k.min())
    if rng < 1e-12:
        return 1.0
    thr = tol * rng
    k = np.roll(k, -int(np.argmax(k)))
    kk = np.append(k, k[0])
    mode, ext = -1, 0
    pivots, modes = [0], []
    for i in range(1, n + 1):
        if mode == -1:
            if kk[i] < kk[ext]:
                ext = i
            elif kk[i] > kk[ext] + thr:
                pivots.append(ext)
                modes.append(-1)
                mode, ext = 1, i
        else:
            if kk[i] > kk[ext]:
                ext = i
            elif kk[i] < kk[ext] - thr:
                pivots.append(ext)
                modes.append(1)
                mode, ext = -1, i
    pivots.append(n)
    modes.append(mode)
    d = np.diff(kk)
    ok = 0
    for j, m in enumerate(modes):
        seg = d[pivots[j]:pivots[j + 1]]
        ok += int(np.sum((seg * m >= 0) | (np.abs(seg) <= 1e-12 * rng)))
    return ok / n


def smooth(contour, strength):
    """Smooth a closed contour: low-pass θ(s) − 2πs/L (keep the first (1 − strength) share of harmonics), re-integrate, close.

    strength 0 returns the contour unchanged; the contour is resampled to uniform arc length first.
    """
    c, ccw = _ccw(contour)
    n = len(c)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0:
        return np.asarray(contour, np.float64).copy()
    s, total = arc_length(c)
    u = np.arange(n) * total / n
    closed = np.vstack([c, c[:1]])
    sc = np.append(s, total)
    r = np.stack([np.interp(u, sc, closed[:, 0]), np.interp(u, sc, closed[:, 1])], axis=1)
    th, _ = _edge_angles(r)
    th = np.unwrap(th)
    ds = total / n
    g = th - 2 * np.pi * np.arange(n) / n
    g = g - np.round((g[-1] - g[0]) / (2 * np.pi)) * 0.0
    spec = np.fft.rfft(g)
    keep = max(1, int(np.ceil((1.0 - strength) * (len(spec) - 1))))
    spec[keep + 1:] = 0.0
    gs = np.fft.irfft(spec, n)
    th2 = gs + 2 * np.pi * np.arange(n) / n
    steps = ds * np.stack([np.cos(th2), np.sin(th2)], axis=1)
    pts = np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])
    resid = pts[-1]
    pts = pts[:-1] - np.outer(np.arange(n) / n, resid)
    pts = pts - pts.mean(axis=0) + r.mean(axis=0)
    return pts if ccw else pts[::-1]
