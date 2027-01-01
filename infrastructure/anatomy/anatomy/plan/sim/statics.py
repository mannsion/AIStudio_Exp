"""The soft layer settled under gravity (docs/design.md §6 item 4): the fat and the skin between the fascia and the skin, in the
body's reference pose, as the minimum of the total potential energy (elastic + gravity) by projected Newton, float64, CPU,
deterministic. Millimetres, kilograms and seconds throughout (so a pressure of 1 Pa is 1e-3 kg/(mm·s²) and gravity is mm/s²).

- The fat is stable Neo-Hookean (Smith, de Goes & Kim 2018) written Ψ = μ/2 (‖F‖² − 3) − μ (J − 1) + λ/2 (J − 1)²,
  stress-free at rest and finite through inversion; near-incompressible (ν ≈ 0.49), λ = λ_lin + μ so that it linearises to
  the Lamé pair of (E, ν) (Smith et al. 2018 §3.4). The deviatoric part is per tet; the
  volumetric λ/2 (J − 1)² is per vertex over the nodal volume ratio J_v = Σ V_t·J_t / Σ V_t of the tets around it (the average
  nodal pressure tetrahedron of Bonet & Burton 1998), so linear tets do not lock in volume. Growth is the multiplicative
  split of Saito et al. 2015, F = F_e·F_g with F_g = g^(1/3)·I: a tet with growth g has the rest volume g·V and the energy sees
  F_e, so a free tet swells to exactly g·V.
- The skin is a tension-field membrane on the outer triangles (the boundary triangles that are not all on the fascia):
  ½ μ t A Σ max(0, s_i/(1 − p) − 1)² over the principal stretches s_i of the 3×2 deformation gradient, so it holds along a
  stretched direction and wrinkles (no force) along a compressed one; p is the in-vivo prestretch the skin is laid on with
  (0: stress-free as meshed). Its mass is added to the triangle's vertices; its Hessian is Gauss-Newton. `materials["skin"] =
  None` leaves it out.
- The fascia is a sliding plane: the inner vertices are held on the fascia's zero set by a stiff penalty inside the solve and
  projected exactly onto it after every step; tangentially they are free. `pinned` vertices (tendon insertions, bone
  attachments) never move; without any the soft layer slides down the fascia under gravity until it pools.
- The solve: Newton on the free vertices with every element Hessian projected to positive semi-definite (eigenvalues clamped
  at 0, Teran et al. 2005), a small Levenberg damping for the rigid motions the pins leave free, and a backtracking line
  search on the energy that also rejects a step inverting a tet. It stops when the largest vertex move of a step is below the
  tolerance: the elastic forces balance the weight there.

Values marked UNVERIFIED are design defaults recalled, not checked against their source: E_fat 1–5 kPa (3 kPa; the dynamics
tables use 32 kPa), skin E 0.5–2 MPa (1 MPa), ν 0.48, thickness 2 mm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from anatomy.plan.sim import tets as simtets
from anatomy.plan.sim.xpbd import lame

GRAVITY = (0.0, -9810.0, 0.0)  # mm/s²
MATERIALS: dict[str, dict[str, float]] = {
    "fat": {"rho": 920.0, "E": 3.0e3, "nu": 0.49},  # kg/m³, Pa: E UNVERIFIED (1–5 kPa), ν 0.49 and ρ per soft-tissue.md §5
    "skin": {"rho": 1100.0, "E": 1.0e6, "nu": 0.48, "thickness": 2.0, "prestretch": 0.0},  # kg/m³, Pa, mm: UNVERIFIED (E 0.5–2 MPa)
}
TOLERANCE_MM = 1e-3  # the largest move of a Newton step that counts as settled
ITERATIONS = 60  # Newton steps at most
SDF_EPS_MM = 1e-4
PROJECTIONS = 3  # Newton steps onto the fascia (one is exact for a sphere or a plane)
PENALTY = 1e4  # the fascia's normal stiffness against the stiffest tissue's (λ + 2μ)·edge
DAMPING = 1e-8  # Levenberg damping on the Hessian's mean diagonal
ARMIJO = 1e-4
HALVINGS = 40
DIRECT_DOFS = 400_000  # free coordinates up to which the Newton system is factored; above it conjugate gradients
KG_PER_M3_TO_MM = 1e-9  # density kg/m³ → kg/mm³
PA_TO_MM = 1e-3  # pressure Pa → kg/(mm·s²)
EPS = np.zeros((3, 3, 3))
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1.0
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1.0


@dataclass
class Fascia:
    """The sliding plane the soft layer rests on: `vertices` (k,) indices of the mesh vertices lying on it and `sdf`, the
    fascia's signed distance in millimetres (negative inside the muscle), a callable on a torch (n, 3) tensor."""
    vertices: np.ndarray
    sdf: Callable[[torch.Tensor], Any]


def _per_tet(value: Any, m: int, name: str) -> np.ndarray:
    out = np.broadcast_to(np.asarray(value, np.float64), (m,)).copy()
    if not np.all(out > 0):
        raise ValueError(f"{name} must be positive.")
    return out


def _outer_triangles(tets: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """The boundary triangles of the tet mesh with at least one vertex off the fascia."""
    boundary = simtets.boundary_faces(tets)
    if len(boundary) and len(inner):
        on = np.zeros(int(tets.max()) + 1, bool)
        on[inner] = True
        boundary = boundary[~on[boundary].all(axis=1)]
    return boundary


def _coefficients(inverse: np.ndarray) -> np.ndarray:
    """c (k, v, j): column j of F = Σ_v c[v, j]·x_v for an element whose edge matrix from vertex 0 is inverted by `inverse`."""
    c = np.zeros((len(inverse), inverse.shape[1] + 1, inverse.shape[2]))
    c[:, 1:, :] = inverse
    c[:, 0, :] = -inverse.sum(1)
    return c


def _cofactor(f: np.ndarray) -> np.ndarray:
    c0, c1, c2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    return np.stack([np.cross(c1, c2), np.cross(c2, c0), np.cross(c0, c1)], axis=2)


def _psd(h: np.ndarray) -> np.ndarray:
    """Batched symmetric matrices with their negative eigenvalues clamped to 0."""
    w, q = np.linalg.eigh(0.5 * (h + np.swapaxes(h, 1, 2)))
    return (q * np.maximum(w, 0.0)[:, None, :]) @ np.swapaxes(q, 1, 2)


def settle(vertices: np.ndarray, tets: np.ndarray, materials: Mapping[str, Mapping[str, Any] | None] | None,
           inner_surface: Fascia, gravity: Sequence[float] = GRAVITY, iterations: int = ITERATIONS,
           growth: np.ndarray | float | None = None, log: Callable[[str], None] | None = None, *,
           pinned: np.ndarray | Sequence[int] | None = None, tolerance: float = TOLERANCE_MM) -> tuple[np.ndarray, dict[str, Any]]:
    """Settles the soft layer: `vertices` (n, 3) mm, `tets` (m, 4), `materials` ({ "fat": { rho?, E?, nu? }, "skin": { rho?, E?,
    nu?, thickness? } | None }, each fat value a number or an (m,) array, replacing `MATERIALS`), the fascia `inner_surface`,
    `gravity` in mm/s², at most `iterations` Newton steps, `growth` the per-tet rest-volume scale F_g (a number or (m,)),
    `pinned` the vertices that never move. Returns the settled vertices and a report { iterations, converged, max_step_mm,
    max_displacement_mm, mean_displacement_mm, volume_change_percent (against the ungrown rest), energy (kg·mm²/s², elastic) }."""
    vertices = np.asarray(vertices, np.float64).reshape(-1, 3)
    if iterations < 1 or not tolerance > 0:
        raise ValueError("iterations and tolerance must be positive.")
    tets = simtets.orient(vertices, np.asarray(tets, np.int64).reshape(-1, 4))
    n, m = len(vertices), len(tets)
    if not m:
        raise ValueError("The tet mesh has no tets.")
    table = {k: dict(v) for k, v in MATERIALS.items()}
    for key, values in (materials or {}).items():
        if key not in table:
            raise ValueError(f"{key!r} is not a soft layer material (fat, skin).")
        table[key] = None if values is None else {**table[key], **values}
    fat, skin = table["fat"], table["skin"]
    g_tet = _per_tet(1.0 if growth is None else growth, m, "growth")
    rho, young, nu = (_per_tet(fat[k], m, k) for k in ("rho", "E", "nu"))
    mu, lam = lame(young * PA_TO_MM, nu)
    lam = lam + mu  # stable Neo-Hookean's λ for the linear Lamé pair

    rest_volume = simtets.signed_volumes(vertices, tets)
    corners = vertices[tets]
    dm = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]], axis=2)
    c_tet = _coefficients(np.linalg.inv(dm) / g_tet[:, None, None] ** (1.0 / 3.0))  # F_e = F·F_g⁻¹
    volume = rest_volume * g_tet
    quarter = volume / 4
    flat = tets.reshape(-1)
    node_volume = np.bincount(flat, weights=np.repeat(quarter, 4), minlength=n)
    has = node_volume > 0
    node_lam = np.where(has, np.bincount(flat, weights=np.repeat(lam * quarter, 4), minlength=n) / np.where(has, node_volume, 1.0), 0.0)
    mass = np.zeros(n)
    np.add.at(mass, flat, np.repeat(rho * KG_PER_M3_TO_MM * volume / 4, 4))

    fascia = np.unique(np.asarray(inner_surface.vertices, np.int64).reshape(-1))
    fixed = np.zeros(n, bool)
    if pinned is not None:
        fixed[np.asarray(pinned, np.int64).reshape(-1)] = True
    outer = _outer_triangles(tets, fascia) if skin is not None else np.zeros((0, 3), np.int64)
    k_skin = 0.0
    if len(outer):
        mu_s = float(lame(np.array([float(skin["E"]) * PA_TO_MM]), np.array([float(skin["nu"])]))[0][0])
        thickness = float(skin["thickness"])
        c = vertices[outer]
        e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        len1 = np.linalg.norm(e1, axis=1)
        a = e1 / len1[:, None]
        cross = np.cross(e1, e2)
        area = np.linalg.norm(cross, axis=1) / 2
        if area.min() <= 1e-12:
            raise ValueError("The skin has a degenerate triangle.")
        b = np.cross(cross / (2 * area[:, None]), a)
        dm_s = np.zeros((len(outer), 2, 2))
        dm_s[:, 0, 0], dm_s[:, 0, 1], dm_s[:, 1, 1] = len1, (e2 * a).sum(1), (e2 * b).sum(1)
        c_skin = _coefficients(np.linalg.inv(dm_s))
        k_skin = mu_s * thickness * area  # (k,)
        natural = 1.0 - float(skin.get("prestretch", 0.0))
        if not 0.5 < natural <= 1.0:
            raise ValueError("The skin's prestretch lies in [0, 0.5).")
        c_skin = c_skin / natural  # the stretch against the skin's natural size
        np.add.at(mass, outer.reshape(-1), np.repeat(float(skin["rho"]) * KG_PER_M3_TO_MM * thickness * area / 3, 3))

    g = np.asarray(gravity, np.float64).reshape(3)
    slide = fascia[~fixed[fascia]]
    edge = float(np.mean(np.cbrt(np.abs(rest_volume) * 6.0)))
    kappa = PENALTY * float(np.max(lam + 2 * mu)) * edge
    free_dof = np.repeat(~fixed, 3)
    index = np.full(3 * n, -1, np.int64)
    index[free_dof] = np.arange(int(free_dof.sum()))
    nf = int(free_dof.sum())

    def sdf(p: np.ndarray) -> np.ndarray:
        out = inner_surface.sdf(torch.as_tensor(p, dtype=torch.float64))
        return np.asarray(out.detach().numpy() if isinstance(out, torch.Tensor) else out, np.float64).reshape(-1)

    def sdf_grad(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = sdf(p)
        grad = np.stack([(sdf(p + e) - sdf(p - e)) / (2 * SDF_EPS_MM) for e in np.eye(3) * SDF_EPS_MM], axis=1)
        return d, grad

    def project(x: np.ndarray) -> None:
        """Back onto the fascia along its gradient: a vertex slides, it does not leave the surface."""
        if not len(slide):
            return
        for _ in range(PROJECTIONS):
            p = x[slide]
            d, grad = sdf_grad(p)
            x[slide] = p - (d / np.maximum((grad * grad).sum(1), 1e-30))[:, None] * grad

    def tet_f(x: np.ndarray) -> np.ndarray:
        return np.einsum("mva,mvj->maj", x[tets], c_tet)

    def nodal_j(det: np.ndarray) -> np.ndarray:
        return np.where(has, np.bincount(flat, weights=np.repeat(det * quarter, 4), minlength=n) / np.where(has, node_volume, 1.0), 1.0)

    def elastic(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        f = tet_f(x)
        det = np.linalg.det(f)
        psi = 0.5 * mu * ((f * f).sum((1, 2)) - 3.0) - mu * (det - 1.0)
        jv = nodal_j(det)
        e = float((psi * volume).sum()) + float((0.5 * node_lam * node_volume * (jv - 1.0) ** 2).sum())
        if len(outer):
            stretch = np.linalg.svd(np.einsum("kva,kvj->kaj", x[outer], c_skin), compute_uv=False)
            e += float((0.5 * k_skin[:, None] * np.maximum(stretch - 1.0, 0.0) ** 2).sum())
        return e, f, det

    def total(x: np.ndarray) -> tuple[float, np.ndarray]:
        e, _, det = elastic(x)
        e -= float((mass[:, None] * x * g).sum())
        if len(slide):
            d = sdf(x[slide])
            e += float(0.5 * kappa * (d * d).sum())
        return e, det

    def assemble(x: np.ndarray) -> tuple[np.ndarray, sp.csr_matrix]:
        grad = -mass[:, None] * g[None, :]
        f = tet_f(x)
        det = np.linalg.det(f)
        cof = _cofactor(f)
        jv = nodal_j(det)
        pressure = (node_lam * (jv - 1.0))[tets].mean(1)  # the tet's share of its vertices' λ_v (J_v − 1)
        p1 = mu[:, None, None] * f + (pressure - mu)[:, None, None] * cof
        np.add.at(grad, tets, volume[:, None, None] * np.einsum("maj,mvj->mva", p1, c_tet))
        h = np.einsum("ab,jl->ajbl", np.eye(3), np.eye(3))[None] * mu[:, None, None, None, None]
        h = h + (pressure - mu)[:, None, None, None, None] * np.einsum("abc,jlk,mck->majbl", EPS, EPS, f)
        h = _psd(h.reshape(m, 9, 9)).reshape(m, 3, 3, 3, 3)
        k_tet = volume[:, None, None, None, None] * np.einsum("mvj,mwl,majbl->mvawb", c_tet, c_tet, h)
        rows = [(3 * tets[:, :, None] + np.arange(3)[None, None, :]).reshape(m, 12)]
        blocks = [k_tet.reshape(m, 12, 12)]
        # the nodal volume ratios' rank-one terms λ_v V_v ∇J_v ∇J_vᵀ: Gᵀ·diag(λ_v V_v)·G with G's row v = ∇J_v
        dj = np.einsum("maj,mwj->mwa", cof, c_tet)  # ∂J_t/∂x_w
        node = np.repeat(tets, 4 * 3, axis=1).reshape(m, 4, 4, 3)  # [t, i, w, a] → the node tets[t, i]
        col = index[np.broadcast_to((3 * tets[:, None, :, None] + np.arange(3)[None, None, None, :]), (m, 4, 4, 3))]
        val = np.broadcast_to((quarter[:, None] / node_volume[tets])[:, :, None, None] * dj[:, None, :, :], (m, 4, 4, 3))
        keep = col >= 0
        g_mat = sp.coo_matrix((val[keep], (node[keep], col[keep])), shape=(n, nf)).tocsr()
        k_vol = (g_mat.T @ sp.diags(node_lam * node_volume) @ g_mat).tocsr()
        if len(outer):
            u, stretch, vt = np.linalg.svd(np.einsum("kva,kvj->kaj", x[outer], c_skin), full_matrices=False)
            pull = np.maximum(stretch - 1.0, 0.0)  # (k, 2): tension along each principal direction
            on = (pull > 0).any(1)
            if on.any():
                t, cs, kk = outer[on], c_skin[on], k_skin[on]
                d = np.einsum("kai,kij->kiaj", u[on], vt[on])  # ∂s_i/∂F = u_i v_iᵀ
                active = (pull[on] > 0).astype(np.float64)
                p_f = np.einsum("ki,kiaj->kaj", kk[:, None] * pull[on], d)
                np.add.at(grad, t, np.einsum("kaj,kvj->kva", p_f, cs))
                hs = np.einsum("ki,kiaj,kibl->kajbl", kk[:, None] * active, d, d)
                k_s = np.einsum("kvj,kwl,kajbl->kvawb", cs, cs, hs)
                rows.append((3 * t[:, :, None] + np.arange(3)[None, None, :]).reshape(len(t), 9))
                blocks.append(k_s.reshape(len(t), 9, 9))
        if len(slide):
            d, gd = sdf_grad(x[slide])
            np.add.at(grad, slide, (kappa * d)[:, None] * gd)
            rows.append((3 * slide[:, None] + np.arange(3)[None, :]))
            blocks.append(kappa * np.einsum("ka,kb->kab", gd, gd))
        r_all, c_all, v_all = [], [], []
        for r, blk in zip(rows, blocks):
            fr = index[r]
            rr = np.broadcast_to(fr[:, :, None], blk.shape)
            cc = np.broadcast_to(fr[:, None, :], blk.shape)
            keep = (rr >= 0) & (cc >= 0)
            r_all.append(rr[keep])
            c_all.append(cc[keep])
            v_all.append(blk[keep])
        k = sp.coo_matrix((np.concatenate(v_all), (np.concatenate(r_all), np.concatenate(c_all))), shape=(nf, nf)).tocsr()
        return grad.reshape(-1)[free_dof], k + k_vol

    def solve(k: sp.csr_matrix, rhs: np.ndarray) -> np.ndarray:
        diag = k.diagonal()
        k = k + sp.identity(nf, format="csr") * (DAMPING * max(float(np.abs(diag).mean()), 1e-30))
        if nf <= DIRECT_DOFS:
            return spla.spsolve(k.tocsc(), rhs, permc_spec="MMD_AT_PLUS_A")
        pre = spla.LinearOperator((nf, nf), matvec=lambda v: v / np.maximum(diag, 1e-30))
        out, _ = spla.cg(k, rhs, M=pre, rtol=1e-8, maxiter=2000)
        return out

    rest_total = float(rest_volume.sum())
    x = vertices.copy()
    project(x)
    converged, done, largest = False, 0, math.inf
    energy, _ = total(x)
    if nf:
        for done in range(1, iterations + 1):
            grad, k = assemble(x)
            delta = np.zeros(3 * n)
            delta[free_dof] = solve(k, -grad)
            delta = delta.reshape(n, 3)
            slope = float(grad @ delta.reshape(-1)[free_dof])
            step, accepted = 1.0, False
            for _ in range(HALVINGS):
                trial = x + step * delta
                e_try, det = total(trial)
                if det.min() > 0 and e_try <= energy + ARMIJO * step * min(slope, 0.0):
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                converged = True  # no descent left within float precision: the equilibrium
                largest = 0.0
                break
            moved = trial
            project(moved)
            largest = float(np.linalg.norm(moved - x, axis=1).max())
            x = moved
            energy, _ = total(x)
            if log is not None:
                log(f"statics: Newton step {done}, step {step:g}, largest move {largest:.5f} mm")
            if largest < tolerance:
                converged = True
                break
    else:
        converged, largest = True, 0.0

    e_elastic, _, _ = elastic(x)
    move_mm = np.linalg.norm(x - vertices, axis=1)
    volume_now = float(simtets.signed_volumes(x, tets).sum())
    report = {
        "iterations": done, "converged": converged, "max_step_mm": largest,
        "max_displacement_mm": float(move_mm.max()), "mean_displacement_mm": float(move_mm.mean()),
        "volume_change_percent": 100.0 * (volume_now / rest_total - 1.0), "energy": e_elastic,
    }
    if log is not None:
        log(f"statics: {done} Newton steps, max displacement {report['max_displacement_mm']:.3f} mm, "
            f"volume {report['volume_change_percent']:+.2f} %")
    return x, report
