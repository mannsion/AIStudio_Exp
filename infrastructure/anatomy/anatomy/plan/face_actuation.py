"""The face's own muscles actuating its soft tissue (3d-plan.md stage 8; the `face_rig` op's solver): per-muscle actuation, a
quasi-static projected-Newton solve in torch (CUDA when the worker has it), lip and eyelid contact by the IPC barrier, the
jaw's rigid turn about its joint and the action-unit table that turns ARKit and FACS shape names into muscle activations.

- Actuation (Kadleček & Kavan 2023, arXiv 2312.02999: a symmetric actuation matrix per muscle element). A muscle tet with the
  unit fibre f and activation a ∈ [0, 1] has A = R diag(s, 1/√s, 1/√s) Rᵀ = (1/√s) I + (s − 1/√s) f fᵀ with s = 1 − SHRINK·a:
  it shortens to s along its fibre and widens across it, det A = 1, so the volume is kept. The tissue's energy is stable
  Neo-Hookean (Smith, de Goes & Kim 2018, written as anatomy/plan/sim/statics.py writes it, λ' = λ + μ) of the elastic part
  F_e = F·A⁻¹, so a free muscle tet comes to rest at exactly F = R·A; passive tissue has A = I.
- The solve: Newton on the free vertices; every element's Hessian (12 × 12, by torch.func over the element's own energy) is
  projected to positive semi-definite (eigenvalues clamped at 0, Teran et al. 2005) and the system is solved matrix-free by
  Jacobi-preconditioned conjugate gradients on the device, with a small Levenberg damping for the rigid motions pins leave free.
  The line search is Armijo on the energy, capped by a conservative contact step bound (no contact point or triangle moves more
  than CCD_SHARE of the distance between them), and rejects a step that inverts a tet more or puts a contact point newly
  through the surface it faces. Pinned vertices follow their targets (the skull fixed, the mandible turned rigidly); a shape is
  reached over load steps, the activation and the jaw ramped together, the free vertices' guess blended with the jaw's motion.
- Contact: `Contact(points, triangles)`: each point against the triangles nearest it (CANDIDATES by centroid), the barrier
  κ·b(d, d̂) of anatomy/math/barrier.py on the point-triangle distance d for every pair closer than d̂; pairs that share a
  vertex or already lie within REST_EXCLUDE·d̂ at rest (the canthi, the mouth's corners, where the two sheets meet) are not
  contacts. `Sphere(vertices, center, radius)` is a rigid ball (the globe) the vertices keep out of by the same barrier.
  A point is through a surface when its closest point is a triangle's interior, an inner edge or vertex (the summed normals of
  the triangles tied at the closest distance face away from it); a closest point on a sheet's border edge is outside.
- Measures: `penetration` is the deepest a contact point lies through its surface where it was outside at rest (mm);
  `closure_gap` is the widest opening left between two sheets: along `axis_u`, in stations STATION_MM wide over the middle
  MIDDLE of the upper sheet's extent, each station's smallest distance from its upper points to the lower surface, the largest
  of those (a closed lid or mouth is near d̂ everywhere).
- The action-unit table (`plans/human/face/au.json`, schema `aistudio.face-au/1`): `facs` {AU: {label, muscles, jaw?, side?,
  closes?}} and `arkit` {name: {au: {AU: weight}, muscles?, jaw?, side?, minus?, closes?}} for every ARKIT name. A muscle key is a
  base id (both sides, or the entry's `side` only) or an instance id (`lateral_pterygoid_R`); its value is an activation or
  {a, by, near, far}: a·(near + (far − near)·t) with t ∈ [0, 1] across the muscle's own tets by `by` (`midline`: distance
  from the sagittal plane; `height`: low to high; `orbit`: distance from its side's globe; `mouth`: distance from the
  stomion). An unsided muscle in a sided shape is weighted toward that side (t from the far side to the near one). Weights
  sum and the activation is clamped to [0, 1]. `jaw` holds the TMJ's DOFs (`opening` degrees, `protrusion` and `lateral` mm,
  joints/face.json) and sums the same way (the op clamps it to the joint's range). `minus` names a shape whose solve is
  subtracted (ARKit's mouthClose is the lips closed over the open jaw, less jawOpen). `closes` names what the shape closes
  (`eye_L`, `eye_R`, `lips`): the op measures that closure's gap on it.

Millimetres throughout; Pa for the moduli (only their ratios matter: there is no gravity in an expression's quasi-static
solve, the neutral is the body as built). Values marked UNVERIFIED are design defaults.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from anatomy.math.barrier import barrier

DT = torch.float64
SHRINK = 0.4  # s = 1 − SHRINK·activation: a fully active fibre shortens to 60 % (the brief's law, UNVERIFIED)
AU_PATH = Path(__file__).resolve().parent.parent / "plans" / "human" / "face" / "au.json"
AU_SCHEMA = "aistudio.face-au/1"
ARKIT = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
)
JAW_DOFS = ("opening", "protrusion", "lateral")
CLOSURES = ("eye_L", "eye_R", "lips")
BY = ("midline", "height", "orbit", "mouth")

D_HAT_MM = 0.5  # the barrier's reach [design value]
KAPPA = 10.0  # the barrier's stiffness against the stiffest shear modulus × the mean edge [design value]
CANDIDATES = 12  # triangles a contact point is tried against (a vertex's whole fan)
MEASURE_CANDIDATES = 32
REST_EXCLUDE = 1.5  # a pair within this × d̂ at rest is a junction, not a contact
CCD_SHARE = 0.8
TOLERANCE_MM = 1e-3
ITERATIONS = 40
LOAD_STEPS = 4
CG_ITERATIONS = 1000
CG_RTOL = 1e-6
DAMPING = 1e-8
ARMIJO = 1e-4
HALVINGS = 30
HESSIAN_CHUNK = 32768
DISTANCE_CHUNK = 4096
STATION_MM = 1.0
MIDDLE = 0.6
FAR = 1e30


# ----------------------------------------------------------------------------------------------------------------- actuation


def _unit_t(v: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(v, dim=-1, keepdim=True)
    return torch.where(n > 1e-12, v / n.clamp_min(1e-30), torch.zeros_like(v))


def _stretch(fibers, activation, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    f = _unit_t(torch.as_tensor(np.asarray(fibers, np.float64) if not torch.is_tensor(fibers) else fibers, dtype=DT,
                                device=device).reshape(-1, 3))
    a = torch.as_tensor(np.asarray(activation, np.float64) if not torch.is_tensor(activation) else activation, dtype=DT,
                        device=f.device).reshape(-1).clamp(0.0, 1.0)
    s = 1.0 - SHRINK * a
    s = torch.where(torch.linalg.norm(f, dim=-1) > 0.5, s, torch.ones_like(s))  # no fibre, no actuation
    return f, s


def actuation(fibers, activation, device=None) -> torch.Tensor:
    """A (m, 3, 3) = (1/√s) I + (s − 1/√s) f fᵀ, s = 1 − SHRINK·a: shortening s along the fibre, 1/√s across, det 1."""
    f, s = _stretch(fibers, activation, device)
    c = 1.0 / torch.sqrt(s)
    eye = torch.eye(3, dtype=DT, device=f.device)
    return c[:, None, None] * eye + (s - c)[:, None, None] * f[:, :, None] * f[:, None, :]


def actuation_inverse(fibers, activation, device=None) -> torch.Tensor:
    """A⁻¹ = √s I + (1/s − √s) f fᵀ."""
    f, s = _stretch(fibers, activation, device)
    c = torch.sqrt(s)
    eye = torch.eye(3, dtype=DT, device=f.device)
    return c[:, None, None] * eye + (1.0 / s - c)[:, None, None] * f[:, :, None] * f[:, None, :]


def materials(labels: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(μ, λ') per tet from the simulation's tissue table (anatomy/plan/sim/tets.py MATERIALS: E, ν), λ' = λ + μ."""
    from anatomy.plan.sim.tets import MATERIALS
    from anatomy.plan.sim.xpbd import lame

    young = np.array([MATERIALS[l][1] for l in labels], np.float64)
    nu = np.array([MATERIALS[l][2] for l in labels], np.float64)
    mu, lam = lame(young, nu)
    return mu, lam + mu


# ----------------------------------------------------------------------------------------------------------------- geometry


def _det3(F: torch.Tensor) -> torch.Tensor:
    c0, c1, c2 = F[..., :, 0], F[..., :, 1], F[..., :, 2]
    return (c0 * torch.linalg.cross(c1, c2, dim=-1)).sum(-1)


def _psi(F: torch.Tensor, ainv: torch.Tensor, mu, lam) -> torch.Tensor:
    Fe = F @ ainv
    J = _det3(Fe)
    return 0.5 * mu * ((Fe * Fe).sum((-1, -2)) - 3.0) - mu * (J - 1.0) + 0.5 * lam * (J - 1.0) ** 2


def _tet_energy(z: torch.Tensor, dminv: torch.Tensor, ainv: torch.Tensor, mu, lam, vol) -> torch.Tensor:
    xt = z.reshape(4, 3)
    F = (xt[1:] - xt[:1]).transpose(0, 1) @ dminv
    return vol * _psi(F, ainv, mu, lam)


def _segment_d2(p: torch.Tensor, s: torch.Tensor, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seg = e - s
    t = (((p - s) * seg).sum(-1) / (seg * seg).sum(-1).clamp_min(1e-30)).clamp(0.0, 1.0)
    q = s + t[..., None] * seg
    return ((p - q) ** 2).sum(-1), q


def _closest(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    """Squared distances (..., 4) of p to the triangle's interior (FAR when its projection is outside) and to its edges ab,
    bc, ca, with the matching closest points (..., 4, 3). Branch-free, so torch.func differentiates it."""
    ab, ac = b - a, c - a
    n = torch.linalg.cross(ab, ac, dim=-1)
    nn = (n * n).sum(-1).clamp_min(1e-30)
    qf = p - (((p - a) * n).sum(-1) / nn)[..., None] * n
    v2 = qf - a
    d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    d20, d21 = (v2 * ab).sum(-1), (v2 * ac).sum(-1)
    den = (d00 * d11 - d01 * d01).clamp_min(1e-30)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    df = torch.where(inside, ((p - qf) ** 2).sum(-1), torch.full_like(nn, FAR))
    e1, q1 = _segment_d2(p, a, b)
    e2, q2 = _segment_d2(p, b, c)
    e3, q3 = _segment_d2(p, c, a)
    return torch.stack([df, e1, e2, e3], -1), torch.stack([qf, q1, q2, q3], -2)


def point_triangle_distance(p, a, b, c) -> torch.Tensor:
    """The distance from p to the triangle abc (broadcast over leading dimensions)."""
    d2, _ = _closest(p, a, b, c)
    return torch.sqrt(d2.min(-1).values.clamp_min(1e-30))


def _pair_energy(z: torch.Tensor, kappa: float, d_hat: float) -> torch.Tensor:
    p = z.reshape(4, 3)
    return kappa * barrier(point_triangle_distance(p[0], p[1], p[2], p[3]), d_hat)


def _sphere_energy(z: torch.Tensor, center: torch.Tensor, radius: float, kappa: float, d_hat: float) -> torch.Tensor:
    return kappa * barrier(torch.sqrt(((z - center) ** 2).sum().clamp_min(1e-30)) - radius, d_hat)


def _psd(h: torch.Tensor) -> torch.Tensor:
    w, q = torch.linalg.eigh(0.5 * (h + h.transpose(-1, -2)))
    return (q * w.clamp_min(0.0)[..., None, :]) @ q.transpose(-1, -2)


# ----------------------------------------------------------------------------------------------------------------- contact


@dataclass
class Contact:
    """Points (vertex ids) that keep out of a surface (triangles of vertex ids, wound with their normals toward the points)."""
    name: str
    points: np.ndarray
    triangles: np.ndarray


@dataclass
class Sphere:
    """A rigid ball the vertices keep out of (the globe under the lids)."""
    name: str
    vertices: np.ndarray
    center: np.ndarray
    radius: float


@dataclass
class _Group:
    points: torch.Tensor  # (k,)
    tris: torch.Tensor  # (k, c, 3)
    valid: torch.Tensor  # (k, c)
    distance: torch.Tensor  # (k, c) at the configuration the group was made at


def _candidates(P: torch.Tensor, C: torch.Tensor, k: int) -> torch.Tensor:
    out = []
    for start in range(0, len(P), DISTANCE_CHUNK):
        d = torch.cdist(P[start:start + DISTANCE_CHUNK], C)
        out.append(torch.topk(d, k, dim=1, largest=False).indices)
    return torch.cat(out) if out else torch.zeros((0, k), dtype=torch.long, device=P.device)


def _inside(x: torch.Tensor, points: torch.Tensor, tris: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(inside (k,), distance (k,)) of each point against its candidate triangles (see the module docstring)."""
    P = x[points][:, None, :]
    a, b, c = x[tris[..., 0]], x[tris[..., 1]], x[tris[..., 2]]
    d2, q = _closest(P, a, b, c)
    best, region = d2.min(-1)  # (k, c)
    best = torch.where(valid, best, torch.full_like(best, FAR))
    qbest = torch.take_along_dim(q, region[..., None, None].expand(*region.shape, 1, 3), dim=-2)[..., 0, :]
    dmin = best.min(1).values
    tied = valid & (best <= dmin[:, None] * (1.0 + 1e-6) + 1e-12)
    n = _unit_t(torch.linalg.cross(b - a, c - a, dim=-1))
    side = ((P - qbest) * n).sum(-1)
    s = torch.where(tied, side, torch.zeros_like(side)).sum(1)
    count = tied.sum(1)
    first = torch.argmax(tied.to(torch.int64), dim=1)
    border = (count == 1) & (torch.gather(region, 1, first[:, None])[:, 0] != 0)
    inside = (s < 0) & ~border & (dmin < FAR / 2)
    return inside, torch.sqrt(dmin.clamp_min(0.0))


class Solver:
    """The quasi-static face solve over one tet mesh (see the module docstring). `rest` (n, 3) mm, `tets` (m, 4), `mu` and
    `lam` (λ' = λ + μ) per tet, `pinned` (n,) bool, `contacts` and `spheres` as above."""

    def __init__(self, rest, tets, *, mu, lam, pinned=None, contacts: Sequence[Contact] = (), spheres: Sequence[Sphere] = (),
                 d_hat: float = D_HAT_MM, kappa: float | None = None, device=None,
                 log: Callable[[str], None] | None = None, check: Callable[[], None] | None = None):
        from anatomy.plan.sim.tets import orient

        rest = np.asarray(rest, np.float64).reshape(-1, 3)
        tets = orient(rest, np.asarray(tets, np.int64).reshape(-1, 4))
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.tets_np = tets
        self.n, self.m = len(rest), len(tets)
        self.rest = torch.as_tensor(rest, dtype=DT, device=self.device)
        self.T = torch.as_tensor(tets, dtype=torch.long, device=self.device)
        xt = self.rest[self.T]
        dm = (xt[:, 1:] - xt[:, :1]).transpose(1, 2)
        self.vol = _det3(dm) / 6.0
        if not bool((self.vol > 0).all()):
            raise ValueError("The face's tet mesh has a flat tet.")
        self.dminv = torch.linalg.inv(dm)
        self.mu = torch.as_tensor(np.broadcast_to(np.asarray(mu, np.float64), (self.m,)).copy(), dtype=DT, device=self.device)
        self.lam = torch.as_tensor(np.broadcast_to(np.asarray(lam, np.float64), (self.m,)).copy(), dtype=DT, device=self.device)
        pins = np.zeros(self.n, bool) if pinned is None else np.asarray(pinned, bool).reshape(-1)
        self.pinned = torch.as_tensor(pins, device=self.device)
        self.free = (~self.pinned)[:, None].expand(self.n, 3).reshape(-1).to(DT)
        self.d_hat = float(d_hat)
        edge = float(torch.mean(torch.abs(6.0 * self.vol) ** (1.0 / 3.0)))
        self.kappa = float(KAPPA * float(self.mu.max()) * edge) if kappa is None else float(kappa)
        self.contacts = [(c.name, torch.as_tensor(np.asarray(c.points, np.int64).reshape(-1), device=self.device),
                          torch.as_tensor(np.asarray(c.triangles, np.int64).reshape(-1, 3), device=self.device))
                         for c in contacts if len(c.points) and len(c.triangles)]
        self.spheres = [(s.name, torch.as_tensor(np.asarray(s.vertices, np.int64).reshape(-1), device=self.device),
                         torch.as_tensor(np.asarray(s.center, np.float64).reshape(3), dtype=DT, device=self.device), float(s.radius))
                        for s in spheres if len(s.vertices)]
        self.log = log
        self.check = check
        self.ainv = torch.eye(3, dtype=DT, device=self.device).expand(self.m, 3, 3).contiguous()
        self.rest_inside = [self._group(self.rest, i, MEASURE_CANDIDATES, rest_state=True) for i in range(len(self.contacts))]

    # -- configuration

    def set_activation(self, fibers, activation) -> None:
        self.ainv = actuation_inverse(fibers, activation, self.device)

    def _group(self, x: torch.Tensor, i: int, k: int, rest_state: bool = False):
        _, pts, tris = self.contacts[i]
        k = min(k, len(tris))
        centroids = x[tris].mean(1)
        cand = _candidates(x[pts], centroids, k)
        tri = tris[cand]  # (p, k, 3)
        valid = ~(tri == pts[:, None, None]).any(-1)
        rest_d = point_triangle_distance(self.rest[pts][:, None, :], self.rest[tri[..., 0]], self.rest[tri[..., 1]],
                                         self.rest[tri[..., 2]])
        valid = valid & (rest_d >= REST_EXCLUDE * self.d_hat)
        if rest_state:
            inside, _ = _inside(x, pts, tri, valid)
            return inside
        d = point_triangle_distance(x[pts][:, None, :], x[tri[..., 0]], x[tri[..., 1]], x[tri[..., 2]])
        return _Group(pts, tri, valid, d)

    def _new_inside(self, x: torch.Tensor, groups: list[_Group]) -> int:
        count = 0
        for g, before in zip(groups, self.rest_inside):
            inside, _ = _inside(x, g.points, g.tris, g.valid)
            count += int((inside & ~before).sum())
        return count

    # -- energy

    def elastic(self, x: torch.Tensor) -> torch.Tensor:
        xt = x[self.T]
        F = (xt[:, 1:] - xt[:, :1]).transpose(1, 2) @ self.dminv
        return (self.vol * _psi(F, self.ainv, self.mu, self.lam)).sum()

    def energy(self, x: torch.Tensor, pairs: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        e = self.elastic(x)
        if pairs is not None and len(pairs[0]):
            p, t = pairs
            d = point_triangle_distance(x[p], x[t[:, 0]], x[t[:, 1]], x[t[:, 2]])
            e = e + self.kappa * barrier(d, self.d_hat).sum()
        for _, verts, center, radius in self.spheres:
            d = torch.linalg.norm(x[verts] - center, dim=-1) - radius
            e = e + self.kappa * barrier(d, self.d_hat).sum()
        return e

    def _pairs(self, groups: list[_Group]) -> tuple[torch.Tensor, torch.Tensor] | None:
        ps, ts = [], []
        for g in groups:
            on = g.valid & (g.distance < self.d_hat)
            if bool(on.any()):
                ps.append(g.points[:, None].expand_as(on)[on])
                ts.append(g.tris[on])
        if not ps:
            return None
        return torch.cat(ps), torch.cat(ts)

    def _blocks(self, x: torch.Tensor, pairs) -> list[tuple[torch.Tensor, torch.Tensor]]:
        from torch.func import hessian, vmap

        blocks = []
        h_tet = vmap(hessian(_tet_energy))
        for start in range(0, self.m, HESSIAN_CHUNK):
            sl = slice(start, start + HESSIAN_CHUNK)
            T = self.T[sl]
            z = x[T].reshape(-1, 12)
            B = _psd(h_tet(z, self.dminv[sl], self.ainv[sl], self.mu[sl], self.lam[sl], self.vol[sl]))
            blocks.append((B, (3 * T[:, :, None] + torch.arange(3, device=self.device)).reshape(-1, 12)))
        if pairs is not None and len(pairs[0]):
            p, t = pairs
            idx = torch.cat([p[:, None], t], 1)  # (k, 4)
            h_pair = vmap(hessian(_pair_energy), in_dims=(0, None, None))
            for start in range(0, len(idx), HESSIAN_CHUNK):
                ids = idx[start:start + HESSIAN_CHUNK]
                B = _psd(h_pair(x[ids].reshape(-1, 12), self.kappa, self.d_hat))
                blocks.append((B, (3 * ids[:, :, None] + torch.arange(3, device=self.device)).reshape(-1, 12)))
        for _, verts, center, radius in self.spheres:
            h_s = vmap(hessian(_sphere_energy), in_dims=(0, None, None, None, None))
            B = _psd(h_s(x[verts], center, radius, self.kappa, self.d_hat))
            blocks.append((B, (3 * verts[:, None] + torch.arange(3, device=self.device)).reshape(-1, 3)))
        return blocks

    def _solve(self, blocks, rhs: torch.Tensor) -> torch.Tensor:
        diag = torch.zeros(3 * self.n, dtype=DT, device=self.device)
        for B, idx in blocks:
            diag.index_add_(0, idx.reshape(-1), torch.diagonal(B, dim1=-2, dim2=-1).reshape(-1))
        free = self.free
        damping = DAMPING * max(float((diag * free).sum() / free.sum().clamp_min(1.0)), 1e-30)
        pre = torch.where(free > 0, 1.0 / (diag + damping).clamp_min(1e-30), torch.zeros_like(diag))

        def apply(v: torch.Tensor) -> torch.Tensor:
            y = torch.zeros_like(v)
            for B, idx in blocks:
                y.index_add_(0, idx.reshape(-1), (B @ v[idx][..., None])[..., 0].reshape(-1))
            return (y + damping * v) * free

        b = rhs * free
        xk = torch.zeros_like(b)
        r = b.clone()
        z = pre * r
        p = z.clone()
        rz = float(r @ z)
        target = CG_RTOL * float(torch.linalg.norm(b))
        for _ in range(CG_ITERATIONS):
            if float(torch.linalg.norm(r)) <= target:
                break
            Ap = apply(p)
            pAp = float(p @ Ap)
            if pAp <= 0:
                break
            alpha = rz / pAp
            xk = xk + alpha * p
            r = r - alpha * Ap
            z = pre * r
            rz_new = float(r @ z)
            p = z + (rz_new / max(rz, 1e-300)) * p
            rz = rz_new
        return xk

    def _cap(self, x: torch.Tensor, d: torch.Tensor, groups: list[_Group]) -> float:
        cap = 1.0
        move = torch.linalg.norm(d, dim=-1)
        for g in groups:
            if not bool(g.valid.any()):
                continue
            rel = move[g.points][:, None] + move[g.tris].max(-1).values
            ok = g.valid & (rel > 1e-30)
            if bool(ok.any()):
                cap = min(cap, float((CCD_SHARE * g.distance[ok] / rel[ok]).min()))
        for _, verts, center, radius in self.spheres:
            gap = torch.linalg.norm(x[verts] - center, dim=-1) - radius
            mv = move[verts]
            ok = mv > 1e-30
            if bool(ok.any()):
                cap = min(cap, float((CCD_SHARE * gap[ok].clamp_min(0.0) / mv[ok]).min()))
        return max(cap, 0.0)

    def inverted(self, x: torch.Tensor) -> int:
        xt = x[self.T]
        return int((_det3((xt[:, 1:] - xt[:, :1]).transpose(1, 2)) <= 0).sum())

    def newton(self, x: torch.Tensor, iterations: int = ITERATIONS, tolerance: float = TOLERANCE_MM) -> tuple[torch.Tensor, dict[str, Any]]:
        """Newton from `x` (pinned vertices already at their targets); returns the settled positions and a report."""
        x = x.detach().clone()
        converged, done, largest = False, 0, math.inf
        for done in range(1, iterations + 1):
            if self.check is not None:
                self.check()
            groups = [self._group(x, i, CANDIDATES) for i in range(len(self.contacts))]
            pairs = self._pairs(groups)
            xg = x.clone().requires_grad_(True)
            e = self.energy(xg, pairs)
            grad = torch.autograd.grad(e, xg)[0].reshape(-1) * self.free
            energy = float(e)
            if float(grad.abs().max()) == 0.0:
                converged, largest = True, 0.0
                break
            step = self._solve(self._blocks(x, pairs), -grad)
            slope = float(grad @ step)
            if not slope < 0:
                step = -grad
                slope = float(grad @ step)
            d = step.reshape(-1, 3)
            alpha = self._cap(x, d, groups)
            flipped = self.inverted(x)
            accepted = False
            for _ in range(HALVINGS):
                trial = x + alpha * d
                if self.inverted(trial) <= flipped and self._new_inside(trial, groups) == 0:
                    with torch.no_grad():
                        e_try = float(self.energy(trial, pairs))
                    if e_try <= energy + ARMIJO * alpha * slope:
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                converged, largest = True, 0.0  # no descent left within float precision: the equilibrium
                break
            largest = float(alpha * torch.linalg.norm(d, dim=-1).max())
            x = trial
            if largest < tolerance:
                converged = True
                break
        if self.log is not None:
            self.log(f"face solve: {done} Newton steps, last move {largest:.4f} mm{'' if converged else ', not converged'}")
        return x, {"iterations": done, "converged": converged, "lastMoveMm": largest}

    # -- measures

    def penetration(self, x: torch.Tensor) -> float:
        """The deepest any contact point lies through the surface it faces where it was outside at rest (mm; 0 when none)."""
        worst = 0.0
        for i in range(len(self.contacts)):
            g = self._group(x, i, MEASURE_CANDIDATES)
            inside, dist = _inside(x, g.points, g.tris, g.valid)
            new = inside & ~self.rest_inside[i]
            if bool(new.any()):
                worst = max(worst, float(dist[new].max()))
        return worst


def solve_shape(solver: Solver, fibers, activation, *, pinned_at: Callable[[float], torch.Tensor] | None = None,
                blend=None, steps: int = LOAD_STEPS, iterations: int = ITERATIONS,
                tolerance: float = TOLERANCE_MM) -> tuple[torch.Tensor, dict[str, Any]]:
    """One shape over `steps` load steps: the activation (m,) ramped, the pinned vertices at `pinned_at(f)` (all vertices'
    positions with the pins' targets at load fraction f; None keeps them at rest) and the free vertices' guess moved by
    `blend` (n,) × the pins' step. Returns the settled positions (n, 3) and the report."""
    act = torch.as_tensor(np.asarray(activation, np.float64) if not torch.is_tensor(activation) else activation, dtype=DT,
                          device=solver.device).reshape(-1)
    w = None if blend is None else torch.as_tensor(np.asarray(blend, np.float64), dtype=DT, device=solver.device).reshape(-1, 1)
    x = solver.rest.clone()
    previous = solver.rest
    reports = []
    steps = max(1, int(steps))
    for k in range(1, steps + 1):
        f = k / steps
        solver.set_activation(fibers, act * f)
        if pinned_at is not None:
            target = pinned_at(f).to(device=solver.device, dtype=DT)
            guess = x + (0.0 if w is None else w * (target - previous))
            guess = torch.where(solver.pinned[:, None], target, guess)
            if solver.contacts and w is not None:
                groups = [solver._group(x, i, CANDIDATES) for i in range(len(solver.contacts))]
                if solver._new_inside(guess, groups):
                    guess = torch.where(solver.pinned[:, None], target, x)
            previous = target
            x = guess
        x, report = solver.newton(x, iterations, tolerance)
        reports.append(report)
    return x, {"steps": steps, "iterations": sum(r["iterations"] for r in reports),
               "converged": all(r["converged"] for r in reports), "lastMoveMm": reports[-1]["lastMoveMm"]}


def closure_gap(solver: Solver, x: torch.Tensor, upper: Contact, axis_u, *, middle: float = MIDDLE,
                station_mm: float = STATION_MM) -> float:
    """The widest opening left between the upper sheet's points and the lower surface (`upper.triangles`), mm."""
    pts = torch.as_tensor(np.asarray(upper.points, np.int64), device=solver.device)
    tris = torch.as_tensor(np.asarray(upper.triangles, np.int64).reshape(-1, 3), device=solver.device)
    if not len(pts) or not len(tris):
        raise ValueError(f"The closure {upper.name!r} has no points or no surface to close on.")
    k = min(MEASURE_CANDIDATES, len(tris))
    cand = _candidates(x[pts], x[tris].mean(1), k)
    tri = tris[cand]
    d = point_triangle_distance(x[pts][:, None, :], x[tri[..., 0]], x[tri[..., 1]], x[tri[..., 2]]).min(1).values
    u = torch.as_tensor(np.asarray(axis_u, np.float64), dtype=DT, device=solver.device)
    u = u / torch.linalg.norm(u)
    s = (solver.rest[pts] * u).sum(-1)
    lo, hi = float(s.min()), float(s.max())
    mid, half = (lo + hi) / 2, middle * (hi - lo) / 2
    keep = (s >= mid - half) & (s <= mid + half)
    if not bool(keep.any()):
        return float(d.min())
    station = torch.floor((s[keep] - (mid - half)) / station_mm).to(torch.long)
    dk = d[keep]
    gaps = torch.full((int(station.max()) + 1,), FAR, dtype=DT, device=solver.device)
    gaps = gaps.scatter_reduce(0, station, dk, reduce="amin")
    return float(gaps[gaps < FAR / 2].max())


# ----------------------------------------------------------------------------------------------------------------- fibres


def _closest_on_polyline(P: np.ndarray, line: np.ndarray) -> np.ndarray:
    line = np.asarray(line, np.float64).reshape(-1, 3)
    if len(line) == 1:
        return np.broadcast_to(line[0], P.shape).copy()
    best = np.full(len(P), np.inf)
    out = np.zeros_like(P)
    for s, e in zip(line[:-1], line[1:]):
        seg = e - s
        t = np.clip(((P - s) @ seg) / max(float(seg @ seg), 1e-30), 0.0, 1.0)
        q = s + t[:, None] * seg
        d = np.linalg.norm(P - q, axis=1)
        better = d < best
        best[better], out[better] = d[better], q[better]
    return out


def fibre_directions(points, heads: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Unit fibre directions (k, 3) at the points: per head the path from the nearest point of its origin polyline through its
    vias to the nearest point of its insertion polyline, the tangent of the path's segment nearest the point; the nearest
    head's. `heads` [{origin (o, 3), via [(3,)...], insertion (q, 3)}] mm. Zero where every path is degenerate."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    best = np.full(len(P), np.inf)
    out = np.zeros_like(P)
    for head in heads:
        O = _closest_on_polyline(P, head["origin"])
        Q = _closest_on_polyline(P, head["insertion"])
        path = [O] + [np.broadcast_to(np.asarray(v, np.float64).reshape(3), P.shape) for v in head.get("via") or []] + [Q]
        for s, e in zip(path[:-1], path[1:]):
            seg = e - s
            ln = np.linalg.norm(seg, axis=1)
            t = np.clip(np.einsum("ij,ij->i", P - s, seg) / np.maximum(ln * ln, 1e-30), 0.0, 1.0)
            d = np.linalg.norm(P - (s + t[:, None] * seg), axis=1)
            better = (d < best) & (ln > 1e-9)
            best[better] = d[better]
            out[better] = seg[better] / ln[better, None]
    return out


# ----------------------------------------------------------------------------------------------------------------- the jaw


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = np.asarray(axis, np.float64) / max(float(np.linalg.norm(axis)), 1e-30)
    t = math.radians(degrees)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def jaw_matrix(center, frame, dofs: Sequence[Mapping[str, Any]], values: Mapping[str, float]) -> np.ndarray:
    """The mandible's rigid motion (4 × 4, mm) for the TMJ's DOF values: in the joint frame (columns X, Y, Z at `center`) the
    translations (`TX`, `TY`, `TZ`, mm) apply before the hinge rotations (`X`, `Y`, `Z`, degrees), each × its DOF's `sign`."""
    c = np.asarray(center, np.float64).reshape(3)
    Rf = np.asarray(frame, np.float64).reshape(3, 3)
    u, _, vt = np.linalg.svd(Rf)
    Rf = u @ vt
    t = np.zeros(3)
    rot = np.eye(3)
    for dof in dofs:
        v = float(values.get(dof["name"], 0.0)) * float(dof.get("sign", 1))
        if v == 0.0:
            continue
        axis = str(dof["axis"])
        k = "XYZ".index(axis[-1])
        if axis.startswith("T"):
            t[k] += v
        else:
            rot = rot @ _rotation(np.eye(3)[k], v)
    M = np.eye(4)
    M[:3, :3] = Rf @ rot @ Rf.T
    M[:3, 3] = c + Rf @ t - M[:3, :3] @ c
    return M


# ----------------------------------------------------------------------------------------------------------------- the table


def load_table(path: str | Path = AU_PATH) -> dict[str, Any]:
    table = json.loads(Path(path).read_text())
    if table.get("schema") != AU_SCHEMA:
        raise ValueError(f"{Path(path).name}: schema must be {AU_SCHEMA}.")
    missing = [n for n in ARKIT if n not in (table.get("arkit") or {})]
    if missing:
        raise ValueError(f"{Path(path).name} lacks the ARKit shapes {', '.join(missing)}.")
    return table


def shape_names(table: Mapping[str, Any], sets: Sequence[str]) -> list[str]:
    names: list[str] = []
    if "arkit" in sets:
        names += list(ARKIT)
    if "facs" in sets:
        names += list(table["facs"])
    return names


def table_issues(table: Mapping[str, Any], muscles: Mapping[str, tuple[str, str | None]]) -> list[str]:
    """Errors of the table against the face's muscle instances ({instance: (base, side)}), in words."""
    bases = {b for b, _ in muscles.values()}
    issues: list[str] = []
    facs, arkit = table.get("facs") or {}, table.get("arkit") or {}

    def entry(where: str, e: Mapping[str, Any]) -> None:
        for key, spec in (e.get("muscles") or {}).items():
            if key not in muscles and key not in bases:
                issues.append(f"{where}: no face muscle {key!r}.")
            if isinstance(spec, Mapping):
                if spec.get("by") not in BY or not all(isinstance(spec.get(k), (int, float)) for k in ("a", "near", "far")):
                    issues.append(f"{where}.{key}: {{a, by ({', '.join(BY)}), near, far}}.")
            elif not isinstance(spec, (int, float)):
                issues.append(f"{where}.{key}: an activation or {{a, by, near, far}}.")
        for dof in e.get("jaw") or {}:
            if dof not in JAW_DOFS:
                issues.append(f"{where}.jaw: {dof!r} is not one of {', '.join(JAW_DOFS)}.")
        if e.get("side") not in (None, "L", "R"):
            issues.append(f"{where}.side: L or R.")
        for c in e.get("closes") or []:
            if c not in CLOSURES:
                issues.append(f"{where}.closes: {c!r} is not one of {', '.join(CLOSURES)}.")
        for au in e.get("au") or {}:
            if au not in facs:
                issues.append(f"{where}.au: no action unit {au!r}.")
        minus = e.get("minus")
        if minus is not None and minus not in arkit and minus not in facs:
            issues.append(f"{where}.minus: no shape {minus!r}.")

    for name, e in facs.items():
        if "au" in e:
            issues.append(f"facs {name}: an action unit names muscles, not other units.")
        entry(f"facs {name}", e)
    for name in ARKIT:
        if name not in arkit:
            issues.append(f"arkit: no {name}.")
    for name, e in arkit.items():
        if name not in ARKIT:
            issues.append(f"arkit {name}: not an ARKit blend shape name.")
        entry(f"arkit {name}", e)
    return issues


@dataclass
class Shape:
    name: str
    terms: list[tuple[str, float, Any, str | None]] = field(default_factory=list)  # (muscle key, weight, spec, side)
    jaw: dict[str, float] = field(default_factory=dict)
    minus: str | None = None
    closes: list[str] = field(default_factory=list)


def resolve(table: Mapping[str, Any], name: str) -> Shape:
    """A shape's muscle terms and jaw from the table (its action units weighted, its own muscles and jaw added)."""
    facs, arkit = table["facs"], table["arkit"]
    e = arkit.get(name) if name in arkit else facs.get(name)
    if e is None:
        raise ValueError(f"The action-unit table has no shape {name!r}.")
    shape = Shape(name, minus=e.get("minus"), closes=list(e.get("closes") or []))
    side = e.get("side")
    parts = [(facs[au], float(w)) for au, w in (e.get("au") or {}).items()] + [(e, 1.0)]
    for part, w in parts:
        for key, spec in (part.get("muscles") or {}).items():
            shape.terms.append((key, w, spec, side or part.get("side")))
        for dof, v in (part.get("jaw") or {}).items():
            shape.jaw[dof] = shape.jaw.get(dof, 0.0) + w * float(v)
    return shape


class TetParams:
    """The per-tet parameters a muscle's profile reads (t ∈ [0, 1] over each muscle's own tets): `centroids` (m, 3) mm,
    `tet_muscle` (m,) index into `names` or −1, `frame` (R (3, 3) columns lateral (+X left), up, anterior; origin) or None for
    the world axes, `refs` {"orbit_L", "orbit_R", "mouth"} points."""

    def __init__(self, centroids, tet_muscle, names: Sequence[str], frame=None, refs: Mapping[str, Any] | None = None):
        self.centroids = np.asarray(centroids, np.float64).reshape(-1, 3)
        self.tet_muscle = np.asarray(tet_muscle, np.int64).reshape(-1)
        self.names = list(names)
        R, o = (np.eye(3), np.zeros(3)) if frame is None else (np.asarray(frame[0], np.float64), np.asarray(frame[1], np.float64))
        self.local = (self.centroids - o) @ R
        self.refs = {k: np.asarray(v, np.float64).reshape(3) for k, v in (refs or {}).items()}

    def rows(self, instance: str) -> np.ndarray:
        if instance not in self.names:
            return np.zeros(0, np.int64)
        return np.flatnonzero(self.tet_muscle == self.names.index(instance))

    def _ref(self, key: str) -> np.ndarray:
        if key not in self.refs:
            raise ValueError(f"A muscle profile needs the reference point {key!r}.")
        return self.refs[key]

    def t(self, by: str, rows: np.ndarray, side: str | None) -> np.ndarray:
        P, L = self.centroids[rows], self.local[rows]
        if by == "midline":
            raw = np.abs(L[:, 0])
        elif by == "height":
            raw = L[:, 1]
        elif by == "orbit":
            keys = [f"orbit_{side}"] if side else ["orbit_L", "orbit_R"]
            raw = np.min([np.linalg.norm(P - self._ref(k), axis=1) for k in keys], axis=0)
        elif by == "mouth":
            raw = np.linalg.norm(P - self._ref("mouth"), axis=1)
        elif by in ("side_L", "side_R"):
            raw = L[:, 0] * (1.0 if by == "side_L" else -1.0)
        else:
            raise ValueError(f"No muscle profile {by!r}; profiles are {', '.join(BY)}.")
        lo, hi = (float(raw.min()), float(raw.max())) if len(raw) else (0.0, 0.0)
        return np.zeros(len(raw)) if hi - lo < 1e-9 else (raw - lo) / (hi - lo)


def activation_field(shape: Shape, info: Mapping[str, tuple[str, str | None]], params: TetParams) -> np.ndarray:
    """The shape's activation per tet (m,), from its terms over the muscle instances `info` ({instance: (base, side)})."""
    act = np.zeros(len(params.tet_muscle))
    for key, weight, spec, side in shape.terms:
        for inst, (base, inst_side) in info.items():
            if key != inst and not (key == base and (side is None or inst_side is None or inst_side == side)):
                continue
            rows = params.rows(inst)
            if not len(rows):
                continue
            if isinstance(spec, Mapping):
                t = params.t(str(spec["by"]), rows, inst_side)
                value = float(spec["a"]) * (float(spec["near"]) + (float(spec["far"]) - float(spec["near"])) * t)
            else:
                value = np.full(len(rows), float(spec))
            if key == base and inst_side is None and side is not None:
                value = value * params.t(f"side_{side}", rows, None)
            act[rows] += weight * value
    return np.clip(act, 0.0, 1.0)
