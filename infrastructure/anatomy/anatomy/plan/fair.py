"""Fairing of the designed form (docs/design.md §7.2): removes the curvature jumps where the section stack, the lofts and the
features meet (rings at the neck, wrists and ankles, a band over the hips, a dip in the belly) without moving what was
designed on purpose.

`fair(V, F, keep)` minimises the thin-plate energy E = VᵀLᵀM⁻¹LV + λ Σ keep_i |v_i − v0_i|² (L the cotangent Laplacian, M the
lumped vertex mass): `keep` 1 holds a vertex where it was designed, 0 lets it move freely, so the junction bands relax into
the held surface around them. One sparse Cholesky-style solve per coordinate and round (scipy `splu`, factorised once per
round) on the vertices near anything free, the rest stay where they are, so a 400k-vertex form solves in seconds; a solve
over more than FACTOR_MAX vertices (a mostly free surface) runs conjugate gradients instead, whose memory stays linear. When a
`barrier` (signed distance to the nearest bone) is given, each round ends by moving the vertices closer than `cover_mm` out to
`cover_mm` and holding them there for the next round. `curvature_jump` measures what is left per named band, `keep_weights`
builds the weights from the feature, junction and distance masks. Pure numpy / scipy, deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, splu

RAMP_MM = 15.0       # distance from a free vertex over which the weight ramps from 0 to 1
HALO = 8             # rings around anything not fully held that stay in the solve
COT_MAX = 1e3        # a cotangent of a sliver triangle is clamped to this
AREA_FLOOR = 1e-12   # mm², floor of a triangle's doubled area in a cotangent
HOLD_FLOOR = 1e-6    # every vertex keeps at least this weight so a fully free component stays determined
FACTOR_MAX = 4000    # vertices in the solve beyond which it runs GPU conjugate gradients (`_cg_gpu`, or scipy `cg` on CPU):
# a factorisation of a large, mostly free surface fills in past memory
CG_TOL = 1e-5        # the conjugate gradients' relative residual
CG_ITER = 400        # and their most iterations per coordinate (bounded time: they smooth the small scales first)


def _cg_gpu(NS: sp.csr_matrix, rhs: np.ndarray, x0: np.ndarray, rtol: float, maxiter: int) -> np.ndarray:
    """Batched Jacobi-preconditioned Conjugate Gradient on CUDA for all 3 coordinates (m, 3) simultaneously."""
    import torch
    dev = torch.device("cuda")
    crow = torch.from_numpy(np.ascontiguousarray(NS.indptr, dtype=np.int64)).to(dev)
    col = torch.from_numpy(np.ascontiguousarray(NS.indices, dtype=np.int64)).to(dev)
    val = torch.from_numpy(np.ascontiguousarray(NS.data, dtype=np.float64)).to(dev)
    A_gpu = torch.sparse_csr_tensor(crow, col, val, size=NS.shape, dtype=torch.float64, device=dev)
    inv_diag = torch.from_numpy(1.0 / np.maximum(NS.diagonal(), 1e-18)).to(device=dev, dtype=torch.float64)[:, None]
    x = torch.from_numpy(np.ascontiguousarray(x0, dtype=np.float64)).to(dev)
    b = torch.from_numpy(np.ascontiguousarray(rhs, dtype=np.float64)).to(dev)
    r = b - (A_gpu @ x)
    z = inv_diag * r
    p = z.clone()
    rz = (r * z).sum(0)
    b_norm = torch.linalg.norm(b, dim=0)
    tol_abs = rtol * torch.maximum(b_norm, torch.ones_like(b_norm))
    for step in range(maxiter):
        Ap = A_gpu @ p
        pAp = torch.clamp((p * Ap).sum(0), min=1e-30)
        alpha = rz / pAp
        x = x + p * alpha[None, :]
        r = r - Ap * alpha[None, :]
        if (step + 1) % 25 == 0 or step == maxiter - 1:
            if bool((torch.linalg.norm(r, dim=0) <= tol_abs).all()):
                break
        z = inv_diag * r
        rz_new = (r * z).sum(0)
        beta = rz_new / torch.clamp(rz, min=1e-30)
        p = z + p * beta[None, :]
        rz = rz_new
    return x.cpu().numpy()


@dataclass(frozen=True)
class FairReport:
    energy_before: float
    energy_after: float
    moved_mm: tuple[float, float]
    pushed: int
    rounds: int
    jumps: dict[str, tuple[float, float]]


def _laplacian(V: np.ndarray, F: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """The cotangent Laplacian (negative semidefinite, igl.cotmatrix's sign) and the lumped vertex mass (the mixed Voronoi area of
    Meyer et al. 2003, igl.massmatrix's default: the barycentric third is biased wherever the valence is irregular, which a
    marching-cubes surface is everywhere), degenerate-safe."""
    n = len(V)
    P = V[F]                                                    # (m, 3 corners, 3)
    cot = np.zeros((len(F), 3))
    area2 = np.zeros(len(F))
    for k in range(3):
        a = P[:, (k + 1) % 3] - P[:, k]
        b = P[:, (k + 2) % 3] - P[:, k]
        cr = np.linalg.norm(np.cross(a, b), axis=1)
        cot[:, k] = np.clip(np.einsum("ij,ij->i", a, b) / np.maximum(cr, AREA_FLOOR), -COT_MAX, COT_MAX)
        if k == 0:
            area2 = cr
    # the weight of an edge is half the cotangent of the corner opposite it
    i = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    w = 0.5 * np.concatenate([cot[:, 0], cot[:, 1], cot[:, 2]])
    W = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(n, n)).tocsr()
    L = (W - sp.diags(np.asarray(W.sum(axis=1)).ravel())).tocsr()
    # a corner's Voronoi share of a non-obtuse triangle; half the triangle at an obtuse corner, a quarter at its other two
    sq = np.stack([np.einsum("ij,ij->i", e, e) for e in (P[:, 2] - P[:, 1], P[:, 0] - P[:, 2], P[:, 1] - P[:, 0])], 1)
    share = np.stack([(sq[:, (k + 1) % 3] * cot[:, (k + 1) % 3] + sq[:, (k + 2) % 3] * cot[:, (k + 2) % 3]) / 8.0
                      for k in range(3)], 1)
    obtuse = cot < 0.0
    half = (area2 / 2.0)[:, None]
    share = np.where(obtuse.any(axis=1)[:, None], np.where(obtuse, half / 2.0, half / 4.0), share)
    mass = np.bincount(F.ravel(), weights=share.ravel(), minlength=n)
    mean = float(mass[mass > 0].mean()) if np.any(mass > 0) else 1.0
    return L, np.maximum(mass, 1e-6 * mean)


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])      # area weighted
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _adjacency(F: np.ndarray, n: int) -> sp.csr_matrix:
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A = (A + A.T).tocsr()
    A.data[:] = 1.0
    return A


def _mean_curvature(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """The signed mean curvature (1/mm, positive on a convex surface) from the mean-curvature normal L V / M."""
    L, mass = _laplacian(V, F)
    return -0.5 * np.einsum("ij,ij->i", (L @ V) / mass[:, None], _vertex_normals(V, F))


def curvature_jump(V: np.ndarray, F: np.ndarray, mask: np.ndarray) -> float:
    """The largest |H_i − mean of H over i's one-ring| over the masked vertices, 1/mm."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    H = _mean_curvature(V, F)
    A = _adjacency(F, len(V))
    deg = np.asarray(A.sum(axis=1)).ravel()
    ok = mask & (deg > 0)
    if not ok.any():
        return 0.0
    ring = (A @ H)[ok] / deg[ok]
    return float(np.abs(H[ok] - ring).max())


def keep_weights(n: int, *, held: np.ndarray | None = None, free: np.ndarray | None = None,
                 falloff: np.ndarray | None = None) -> np.ndarray:
    """1 everywhere, 0 on `free` (junction bands), 1 on `held` (features, measured levels; held wins over free). `falloff`
    (each vertex's distance in mm to the nearest free vertex) ramps the weight: keep = smoothstep(distance / 15 mm)."""
    if falloff is not None:
        t = np.clip(np.asarray(falloff, dtype=np.float64) / RAMP_MM, 0.0, 1.0)
        keep = t * t * (3.0 - 2.0 * t)
    else:
        keep = np.ones(n)
    if free is not None:
        keep[np.asarray(free, dtype=bool)] = 0.0
    if held is not None:
        keep[np.asarray(held, dtype=bool)] = 1.0
    return keep


def _energy(L: sp.csr_matrix, mass: np.ndarray, V: np.ndarray) -> float:
    LV = L @ V
    return float(np.einsum("ij,ij,i->", LV, LV, 1.0 / mass))


def _dilate(A: sp.csr_matrix, seed: np.ndarray, rings: int) -> np.ndarray:
    out = seed.astype(np.float64)
    for _ in range(rings):
        out = np.minimum(out + A @ out, 1.0)
    return out > 0


def fair(V: np.ndarray, F: np.ndarray, keep: np.ndarray, *, strength: float = 1.0, rounds: int = 3,
         barrier: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None, cover_mm: float = 0.0,
         bands: Mapping[str, np.ndarray] | None = None) -> tuple[np.ndarray, FairReport]:
    """Fairs the form; returns the new vertices (n, 3) mm and the report. See the module docstring."""
    V0 = np.ascontiguousarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    n = len(V0)
    keep0 = np.clip(np.asarray(keep, dtype=np.float64).reshape(n), 0.0, 1.0)
    L, mass = _laplacian(V0, F)
    A = (L.T @ sp.diags(1.0 / mass) @ L).tocsr()
    adj = _adjacency(F, n)
    h = float(np.linalg.norm(V0[F[:, 0]] - V0[F[:, 1]], axis=1).mean()) or 1.0
    lam = 1.0 / (max(strength, 1e-9) * h * h)

    target = V0.copy()                       # where each vertex is held to; barrier pushes move it
    cur_keep = keep0.copy()
    X = V0.copy()
    pushed = 0
    done = 0
    use_barrier = barrier is not None and cover_mm > 0.0
    for r in range(max(rounds, 1)):
        done = r + 1
        weight = lam * (cur_keep + HOLD_FLOOR)
        active = _dilate(adj, cur_keep < 1.0, HALO)
        if r > 0:
            active |= _dilate(adj, newly, HALO)
        S = np.flatnonzero(active)
        X = target.copy()
        if len(S):
            T = np.flatnonzero(~active)
            N = (A + sp.diags(weight)).tocsr()
            NS = N[S][:, S]
            rhs = weight[S, None] * target[S]
            if len(T):
                rhs = rhs - N[S][:, T] @ target[T]
            if len(S) <= FACTOR_MAX:
                lu = splu(NS.tocsc(), permc_spec="MMD_AT_PLUS_A")
                X[S] = np.column_stack([lu.solve(np.ascontiguousarray(rhs[:, c])) for c in range(3)])
            else:
                import torch
                if torch.cuda.is_available():
                    X[S] = _cg_gpu(NS, rhs, target[S], CG_TOL, CG_ITER)
                else:
                    pre = sp.diags(1.0 / NS.diagonal())
                    X[S] = np.column_stack([cg(NS, np.ascontiguousarray(rhs[:, c]), x0=target[S, c], rtol=CG_TOL,
                                               maxiter=CG_ITER, M=pre)[0] for c in range(3)])
        if not use_barrier:
            break
        d, g = barrier(X)
        d = np.asarray(d, dtype=np.float64).reshape(n)
        g = np.asarray(g, dtype=np.float64).reshape(n, 3)
        newly = d < cover_mm
        pushed = int(newly.sum())
        if pushed == 0:
            break
        X[newly] += g[newly] * (cover_mm - d[newly])[:, None]
        target[newly] = X[newly]
        cur_keep[newly] = 1.0
    X = np.where(np.isfinite(X), X, V0)

    disp = np.linalg.norm(X - V0, axis=1)
    jumps: dict[str, tuple[float, float]] = {}
    for name, mask in (bands or {}).items():
        jumps[name] = (curvature_jump(V0, F, mask), curvature_jump(X, F, mask))
    report = FairReport(energy_before=_energy(L, mass, V0), energy_after=_energy(*_laplacian(X, F), X),
                        moved_mm=(float(disp.mean()), float(disp.max())), pushed=pushed, rounds=done, jumps=jumps)
    return X, report
