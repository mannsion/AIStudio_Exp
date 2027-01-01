"""A sheet shaped by curves: one height over a rectangular chart, the stiffest and smoothest that passes through what is measured.

Skin is one continuous surface. Its forms (a lip's white roll, a philtral column, an alar crease, a labial crest) are places where that surface's
height or slope is known, and between them it is taut. So a form is written as a curve the sheet is held to, never as a solid joined on, and no blend
between solids can ever show. The sheet is the minimum of

    bend * |lap d|^2 + tension * |grad d|^2 + sum_k weight_k (d(p_k) - z_k)^2 + sum_j weight_j (d/dn d(p_j) - s_j)^2,    d = h - base

over a regular grid (bilinear at the constraints, periodic across u when the chart wraps around), a sparse symmetric positive definite solve. `bend` is the
sheet's stiffness against tension: their ratio sets the length over which a held curve's influence fades, about sqrt(bend / tension) mm.

The chart is whatever the caller's surface is a height over: (angle * radius, elevation * radius) around a head, (x, angle * radius) around a pelvis.
Everything is in millimetres of the chart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from anatomy.human.surface import _factor


@dataclass
class Sheet:
    lo: tuple[float, float]
    hi: tuple[float, float]
    step: float
    wrap_u: bool = False
    _rows: list[np.ndarray] = field(default_factory=list, repr=False)
    _cols: list[np.ndarray] = field(default_factory=list, repr=False)
    _vals: list[np.ndarray] = field(default_factory=list, repr=False)
    _targets: list[np.ndarray] = field(default_factory=list, repr=False)
    _weights: list[np.ndarray] = field(default_factory=list, repr=False)
    _count: int = 0

    def __post_init__(self) -> None:
        self.nu = int(round((self.hi[0] - self.lo[0]) / self.step)) + (0 if self.wrap_u else 1)
        self.nv = int(round((self.hi[1] - self.lo[1]) / self.step)) + 1

    @property
    def shape(self) -> tuple[int, int]:
        return self.nv, self.nu

    def _stencil(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear: for each point the four node indices and their weights."""
        x = (np.asarray(u, float) - self.lo[0]) / self.step
        y = np.clip((np.asarray(v, float) - self.lo[1]) / self.step, 0.0, self.nv - 1 - 1e-9)
        if self.wrap_u:
            x = np.mod(x, self.nu)
        else:
            x = np.clip(x, 0.0, self.nu - 1 - 1e-9)
        i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        a, b = x - i, y - j
        i1 = (i + 1) % self.nu if self.wrap_u else np.minimum(i + 1, self.nu - 1)
        j1 = np.minimum(j + 1, self.nv - 1)
        index = np.stack([j * self.nu + i, j * self.nu + i1, j1 * self.nu + i, j1 * self.nu + i1], axis=1)
        weight = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1)
        return index, weight

    def _add(self, index: np.ndarray, coefficient: np.ndarray, target: np.ndarray, weight: np.ndarray) -> None:
        n = len(target)
        rows = np.arange(self._count, self._count + n)
        self._rows.append(np.repeat(rows, index.shape[1]))
        self._cols.append(index.ravel())
        self._vals.append(coefficient.ravel())
        self._targets.append(np.asarray(target, float))
        self._weights.append(np.broadcast_to(np.asarray(weight, float), (n,)).copy())
        self._count += n

    def hold(self, u, v, height, weight: float | np.ndarray = 1.0) -> None:
        """The sheet passes through these points."""
        u, v, height = np.atleast_1d(u), np.atleast_1d(v), np.atleast_1d(height)
        index, stencil = self._stencil(u, v)
        self._add(index, stencil, height, weight)

    def slope(self, u, v, du, dv, value, weight: float | np.ndarray = 1.0, *, across_mm: float | None = None) -> None:
        """The sheet's slope along the unit chart direction (du, dv) at these points is `value` (height per mm)."""
        u, v, du, dv, value = (np.atleast_1d(x).astype(float) for x in (u, v, du, dv, value))
        h = across_mm if across_mm is not None else self.step
        ia, wa = self._stencil(u + h * du, v + h * dv)
        ib, wb = self._stencil(u - h * du, v - h * dv)
        self._add(np.concatenate([ia, ib], axis=1), np.concatenate([wa, -wb], axis=1) / (2.0 * h), value, weight)

    def curve(self, points: Sequence[Sequence[float]], weight: float | np.ndarray = 1.0, *, spacing_mm: float | None = None) -> None:
        """Hold the sheet along a polyline of (u, v, height) rows, resampled at about a cell's spacing so a curve holds whatever its vertex count."""
        p = np.asarray(points, float)
        lengths = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(lengths)])
        if s[-1] <= 0:
            self.hold(p[:, 0], p[:, 1], p[:, 2], weight)
            return
        count = max(2, int(np.ceil(s[-1] / (spacing_mm or self.step))) + 1)
        t = np.linspace(0.0, s[-1], count)
        q = np.stack([np.interp(t, s, p[:, k]) for k in range(3)], axis=1)
        self.hold(q[:, 0], q[:, 1], q[:, 2], weight)

    def _laplacian(self) -> sp.csr_matrix:
        nu, nv = self.nu, self.nv
        if self.wrap_u:
            du = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(nu, nu), format="lil")
            du[0, nu - 1] = 1.0
            du[nu - 1, 0] = 1.0
            du = du.tocsr()
        else:
            du = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(nu, nu), format="lil")
            du[0, 0] = -1.0
            du[nu - 1, nu - 1] = -1.0
            du = du.tocsr()
        dv = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(nv, nv), format="lil")
        dv[0, 0] = -1.0
        dv[nv - 1, nv - 1] = -1.0
        dv = dv.tocsr()
        return (sp.kron(sp.identity(nv), du) + sp.kron(dv, sp.identity(nu))).tocsr() / self.step ** 2

    def solve(self, base: np.ndarray | None = None, *, bend: float = 1.0, tension: float = 0.0, ground: float = 1e-8) -> np.ndarray:
        """The height, (nv, nu). `base` is what the sheet would be untouched: the energy is on the difference from it. `ground` keeps an otherwise free
        sheet where its base is, and is small enough to be felt only there."""
        n = self.nu * self.nv
        b = np.zeros(self.shape) if base is None else np.asarray(base, float)
        if b.shape != self.shape:
            raise ValueError(f"base has shape {b.shape}, the sheet {self.shape}")
        L = self._laplacian()
        system = bend * (L.T @ L) - tension * L + ground * sp.identity(n, format="csr")
        rhs = np.zeros(n)
        if self._count:
            S = sp.coo_matrix((np.concatenate(self._vals), (np.concatenate(self._rows), np.concatenate(self._cols))), shape=(self._count, n)).tocsr()
            w = np.concatenate(self._weights)
            z = np.concatenate(self._targets) - S @ b.ravel()
            W = sp.diags(w)
            system = system + S.T @ W @ S
            rhs = S.T @ (w * z)
        d = _factor(system.tocsc())(rhs)
        return b + d.reshape(self.shape)


def sample(height: np.ndarray, lo: tuple[float, float], step: float, u, v, *, wrap_u: bool = False) -> np.ndarray:
    """The sheet's height at chart points, bilinear (numpy; for a mesh or a test)."""
    nv, nu = height.shape
    x = (np.asarray(u, float) - lo[0]) / step
    y = np.clip((np.asarray(v, float) - lo[1]) / step, 0.0, nv - 1 - 1e-9)
    x = np.mod(x, nu) if wrap_u else np.clip(x, 0.0, nu - 1 - 1e-9)
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    a, b = x - i, y - j
    i1 = (i + 1) % nu if wrap_u else np.minimum(i + 1, nu - 1)
    j1 = np.minimum(j + 1, nv - 1)
    return (1 - a) * (1 - b) * height[j, i] + a * (1 - b) * height[j, i1] + (1 - a) * b * height[j1, i] + a * b * height[j1, i1]
