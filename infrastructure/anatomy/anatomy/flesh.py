"""The quasi-static flesh solve (3d-implementation.md §13.3, §13.4): a linear tet cage, Stable Neo-Hookean per tet (Smith,
de Goes & Kim 2018), gravity, Dirichlet pins that follow their bone, and L-BFGS with one prefactored matrix (Liu, Bouaziz &
Kavan 2017).

The matrix is the cage's rest stiffness (linear elasticity with each tet's μ and λ, which is the Stable Neo-Hookean Hessian at
rest) restricted to the free vertices. It depends only on the rest cage, the materials and the pin set, so `FleshSolver`
factors it once and every state (pose, activation) costs only iterations. Active stress (§13.3) acts in muscle tets: per-tet
activation `a ∈ [0, 1]`, rest fibre direction `f` and σ_max (one value or one per tet), σ_active = a · σ_max · g(λ) · (f ⊗ f),
g(λ) = exp(−((λ − 1) / 0.30)²), λ = |F f|. Its energy density a · σ_max · ∫₁^λ g joins the elastic one, so the same L-BFGS
minimises both and the gradient is the active stress; the `tissue` op drives it per compartment. Every solve reports each
tet's volume ratio J = det F.

The solver keeps its free-vertex stiffness and lumped nodal masses for modal analysis (`modal` op), with Rayleigh damping
C = αM + βK, whose damping ratio at ω is α / 2ω + βω / 2.

Also here: forward kinematics of a bone list (rotations local, about each bone's head, +Y up) used by the passive and
flesh-fit ops alike.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

REGIONS = ("fat", "muscle", "deep")
# Per region: Young's modulus (Pa) and density (kg/m³) [I]. S12 scales them; the passive op takes overrides.
MATERIALS: dict[str, tuple[float, float]] = {"fat": (1.0e4, 900.0), "muscle": (3.0e4, 1060.0), "deep": (1.0e5, 1100.0)}
POISSON = 0.49
GRAVITY = (0.0, -9.81, 0.0)
SIGMA_MAX = 0.3e6  # Pa
HILL_WIDTH = 0.30
# Rayleigh damping C = αM + βK [I]: about 5% of critical between 2 and 12 Hz.
RAYLEIGH_ALPHA = 1.0  # 1/s
RAYLEIGH_BETA = 0.002  # s
MEMORY = 8
TOLERANCE = 1e-6


@dataclass
class Solution:
    positions: np.ndarray  # (n, 3) cage vertices
    iterations: int
    grad_norm: float
    converged: bool
    volume_ratio: np.ndarray  # (m,) det F per tet
    energy: float


def lame(young: np.ndarray, poisson: float) -> tuple[np.ndarray, np.ndarray]:
    """Lamé μ and λ from Young's modulus and Poisson's ratio."""
    e = np.asarray(young, np.float64)
    if not 0 < poisson < 0.5:
        raise ValueError("Poisson's ratio must lie between 0 and 0.5.")
    return e / (2 * (1 + poisson)), e * poisson / ((1 + poisson) * (1 - 2 * poisson))


def tet_materials(regions: np.ndarray, materials: Sequence[Mapping[str, Any]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Young's modulus and density per tet from its region label (0 fat, 1 muscle, 2 deep), defaults overridden by
    `materials` ({ region, youngPa, density })."""
    table = dict(MATERIALS)
    for m in materials or ():
        region = m.get("region")
        if region not in table:
            raise ValueError(f"{region!r} is not a region (fat, muscle or deep).")
        young, density = float(m["youngPa"]), float(m["density"])
        if not young > 0 or not density >= 0:
            raise ValueError(f"The {region} material needs a positive Young's modulus and a density of at least 0.")
        table[region] = (young, density)
    r = np.asarray(regions, np.int64)
    if len(r) and (r.min() < 0 or r.max() >= len(REGIONS)):
        raise ValueError("A tet has a region label other than 0 (fat), 1 (muscle) or 2 (deep).")
    young = np.array([table[name][0] for name in REGIONS])[r]
    density = np.array([table[name][1] for name in REGIONS])[r]
    return young, density


def scale_stiffness(young: np.ndarray, regions: np.ndarray, stiffness: Mapping[str, Any] | None) -> np.ndarray:
    """Young's modulus per tet scaled per region by `stiffness` ({ fat?, muscle?, deep? }, the DNA's stiffness.<region>)."""
    scale = np.ones(len(REGIONS))
    for region, value in (stiffness or {}).items():
        if region not in REGIONS:
            raise ValueError(f"{region!r} is not a region (fat, muscle or deep).")
        if not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"The {region} stiffness scale must be a positive number.")
        scale[REGIONS.index(region)] = float(value)
    return np.asarray(young, np.float64) * scale[np.asarray(regions, np.int64)]


def damping_ratio(omega: np.ndarray, alpha: float = RAYLEIGH_ALPHA, beta: float = RAYLEIGH_BETA) -> np.ndarray:
    """ζ(ω) of Rayleigh damping C = αM + βK for a mode of angular frequency ω (rad/s); infinite at ω = 0."""
    w = np.asarray(omega, np.float64)
    with np.errstate(divide="ignore"):
        return alpha / (2 * w) + beta * w / 2


def hill(stretch: np.ndarray) -> np.ndarray:
    """g(λ): the Gaussian force–length curve."""
    return np.exp(-(((stretch - 1) / HILL_WIDTH) ** 2))


def _hill_integral(stretch: np.ndarray) -> np.ndarray:
    """∫₁^λ g(s) ds, so the active energy a · σ_max · G(λ) has the active stress as its derivative."""
    from scipy.special import erf

    return HILL_WIDTH * np.sqrt(np.pi) / 2 * erf((stretch - 1) / HILL_WIDTH)


class FleshSolver:
    """One rest cage, its materials and its pin set, prefactored. `solve` takes the pinned vertices' positions for a state."""

    def __init__(self, vertices: np.ndarray, tets: np.ndarray, pinned: np.ndarray, young: np.ndarray, density: np.ndarray, *,
                 poisson: float = POISSON, gravity: Sequence[float] | None = GRAVITY) -> None:
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import factorized

        started = time.perf_counter()
        self.rest = np.ascontiguousarray(vertices, np.float64)
        self.tets = np.ascontiguousarray(tets, np.int64)
        n, m = len(self.rest), len(self.tets)
        if self.rest.ndim != 2 or self.rest.shape[1] != 3 or self.tets.ndim != 2 or self.tets.shape[1] != 4 or m == 0:
            raise ValueError("A cage needs vertices (n, 3) and tets (m, 4).")
        if self.tets.min() < 0 or self.tets.max() >= n:
            raise ValueError("A tet points at a vertex that does not exist.")
        self.pinned = np.asarray(pinned, bool)
        if self.pinned.shape != (n,):
            raise ValueError("The pin mask must have one entry per cage vertex.")
        if not self.pinned.any():
            raise ValueError("The cage has no pinned vertices; nothing holds it in place.")
        self.free = np.flatnonzero(~self.pinned)
        self.fixed = np.flatnonzero(self.pinned)

        t = self.tets
        dm = np.stack([self.rest[t[:, k]] - self.rest[t[:, 0]] for k in (1, 2, 3)], axis=2)
        det = np.linalg.det(dm)
        scale = np.abs(dm).max(axis=(1, 2)) ** 3
        if np.any(np.abs(det) <= 1e-12 * np.maximum(scale, 1e-300)):
            raise ValueError("The cage has a degenerate (flat) tet.")
        self.bm = np.linalg.inv(dm)  # F = Ds · Bm; rows of Bm are the shape gradients of nodes 1..3
        self.volume = np.abs(det) / 6
        self.mu, lam = lame(young, poisson)
        if self.mu.shape != (m,):
            raise ValueError("Young's modulus must be given per tet.")
        # Stable Neo-Hookean's own λ = Lamé λ + μ, so its rest Hessian is linear elasticity (Smith et al. §3.4).
        self.lam = lam + self.mu
        self.alpha = 1 + self.mu / self.lam

        mass = np.asarray(density, np.float64) * self.volume
        nodal = np.bincount(t.ravel(), np.repeat(mass / 4, 4), minlength=n)
        self.nodal_mass = nodal  # lumped mass per vertex (kg)
        g = np.zeros(3) if gravity is None else np.asarray(gravity, np.float64)
        self.forces = nodal[:, None] * g[None, :]  # body force per vertex; the potential is −Σ fᵢ · xᵢ

        # Rest stiffness: per tet blocks W (μ (∇Nᵢ·∇Nⱼ) I + μ ∇Nⱼ ⊗ ∇Nᵢ + λ ∇Nᵢ ⊗ ∇Nⱼ) with Lamé λ.
        grads = np.concatenate([-self.bm.sum(axis=1, keepdims=True), self.bm], axis=1)  # (m, 4, 3)
        dots = np.einsum("eia,eja->eij", grads, grads)
        eye = np.eye(3)
        mu5 = self.mu[:, None, None, None, None]
        blocks = (mu5 * dots[:, :, :, None, None] * eye
                  + mu5 * np.einsum("eja,eib->eijab", grads, grads)
                  + lam[:, None, None, None, None] * np.einsum("eia,ejb->eijab", grads, grads))
        blocks *= self.volume[:, None, None, None, None]
        node = t[:, :, None] * 3 + np.arange(3)  # (m, 4, 3) dof index
        rows = np.broadcast_to(node[:, :, None, :, None], (m, 4, 4, 3, 3)).ravel()
        cols = np.broadcast_to(node[:, None, :, None, :], (m, 4, 4, 3, 3)).ravel()
        stiffness = coo_matrix((blocks.ravel(), (rows, cols)), shape=(3 * n, 3 * n)).tocsr()
        self.free_dofs = (self.free[:, None] * 3 + np.arange(3)).ravel()
        self.fixed_dofs = (self.fixed[:, None] * 3 + np.arange(3)).ravel()
        kff = stiffness[self.free_dofs][:, self.free_dofs]
        self.k_fp = stiffness[self.free_dofs][:, self.fixed_dofs]
        if kff.shape[0]:
            # A whisker on the diagonal keeps a piece no pin reaches solvable; it does not change a pinned piece.
            kff = kff + diags(np.full(kff.shape[0], 1e-10 * float(kff.diagonal().mean())))
            self.factor = factorized(kff.tocsc())
        else:
            self.factor = lambda r: np.zeros(0)
        self.stiffness = kff.tocsr()  # rest stiffness over the free dofs (the factored matrix)
        self.factorizations = 1
        size = float(self.volume.sum()) ** (1 / 3)
        self.force_floor = 1e-10 * float((self.mu * self.volume).sum()) / max(size, 1e-12)
        self.factor_ms = (time.perf_counter() - started) * 1000

    def energy(self, x: np.ndarray, activation: np.ndarray | None = None, fibres: np.ndarray | None = None,
               sigma_max: float | np.ndarray = SIGMA_MAX) -> tuple[float, np.ndarray, np.ndarray]:
        """Total potential, its gradient (n, 3) and det F per tet at cage positions `x`. `activation` (m,) and `fibres` (m, 3)
        add the active stress; `sigma_max` is one value or one per tet."""
        t = self.tets
        ds = np.stack([x[t[:, k]] - x[t[:, 0]] for k in (1, 2, 3)], axis=2)
        f = ds @ self.bm
        f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        c0, c1, c2 = np.cross(f1, f2), np.cross(f2, f0), np.cross(f0, f1)
        j = np.einsum("ij,ij->i", f0, c0)
        cof = np.stack([c0, c1, c2], axis=2)  # ∂J/∂F
        ic = np.einsum("eab,eab->e", f, f)
        psi = self.mu / 2 * (ic - 3) + self.lam / 2 * ((j - self.alpha) ** 2 - (1 - self.alpha) ** 2)
        p = self.mu[:, None, None] * f + (self.lam * (j - self.alpha))[:, None, None] * cof
        if activation is not None and np.any(activation):
            if fibres is None:
                raise ValueError("Activation needs a fibre direction per tet.")
            a = np.asarray(activation, np.float64) * np.asarray(sigma_max, np.float64)
            fib = np.asarray(fibres, np.float64)
            if a.shape != (len(t),) or fib.shape != (len(t), 3):
                raise ValueError("Activation and σ_max must be given per tet (m,) and fibres per tet (m, 3).")
            fib = fib / np.maximum(np.linalg.norm(fib, axis=1, keepdims=True), 1e-300)
            ff = np.einsum("eab,eb->ea", f, fib)
            stretch = np.maximum(np.linalg.norm(ff, axis=1), 1e-12)
            psi = psi + a * _hill_integral(stretch)
            p = p + (a * hill(stretch) / stretch)[:, None, None] * np.einsum("ea,eb->eab", ff, fib)
        h = (self.volume[:, None, None] * p) @ self.bm.transpose(0, 2, 1)  # column k: gradient on node k + 1
        per_node = np.concatenate([-h.sum(axis=2)[:, None, :], h.transpose(0, 2, 1)], axis=1)  # (m, 4, 3)
        index = t.ravel()
        values = per_node.reshape(-1, 3)
        n = len(x)
        grad = np.stack([np.bincount(index, values[:, a], minlength=n) for a in range(3)], axis=1) - self.forces
        total = float(np.dot(self.volume, psi) - np.einsum("ia,ia->", self.forces, x))
        return total, grad, j

    def solve(self, pinned_positions: np.ndarray, *, activation: np.ndarray | None = None, fibres: np.ndarray | None = None,
              sigma_max: float | np.ndarray = SIGMA_MAX, iterations: int = 200, tolerance: float = TOLERANCE,
              start: np.ndarray | None = None) -> Solution:
        """The quasi-static state with the pinned vertices at `pinned_positions` (in the order of `self.fixed`). Without a
        `start`, the free vertices begin at the linear (rest stiffness) response to the pins and the body force, which costs
        one back-substitution with the same factor."""
        target = np.asarray(pinned_positions, np.float64)
        if target.shape != (len(self.fixed), 3):
            raise ValueError("Pinned positions must be given for every pinned vertex (p, 3).")
        x = self.rest.copy()
        x[self.fixed] = target
        if start is not None:
            x[self.free] = np.asarray(start, np.float64)[self.free]
        elif len(self.free):
            u_p = (target - self.rest[self.fixed]).ravel()
            u_f = self.factor(self.forces[self.free].ravel() - self.k_fp @ u_p)
            x[self.free] = self.rest[self.free] + u_f.reshape(-1, 3)

        def evaluate(y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            x[self.free] = y.reshape(-1, 3)
            e, g, j = self.energy(x, activation, fibres, sigma_max)
            return e, g[self.free].ravel(), j

        y = x[self.free].ravel().copy()
        e, g, j = evaluate(y)
        gnorm = float(np.linalg.norm(g))
        limit = max(tolerance * (gnorm + float(np.linalg.norm(self.forces[self.free]))), self.force_floor)
        memory: list[tuple[np.ndarray, np.ndarray, float]] = []
        done = 0
        while gnorm > limit and done < iterations:
            # Two-loop recursion with H₀ = K_ff⁻¹ (the prefactored rest stiffness).
            q = g.copy()
            alphas = []
            for s, d, rho in reversed(memory):
                a = rho * float(s @ q)
                alphas.append(a)
                q -= a * d
            r = self.factor(q)
            for (s, d, rho), a in zip(memory, reversed(alphas)):
                r += s * (a - rho * float(d @ r))
            direction = -r
            slope = float(g @ direction)
            if not slope < 0:
                memory.clear()
                direction = -self.factor(g)
                slope = float(g @ direction)
                if not slope < 0:
                    break
            # Backtracking line search (Armijo), the full quasi-Newton step first.
            step = 1.0
            accepted = False
            for _ in range(40):
                e_new, g_new, j_new = evaluate(y + step * direction)
                if np.isfinite(e_new) and e_new <= e + 1e-4 * step * slope:
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                x[self.free] = y.reshape(-1, 3)
                break
            s = step * direction
            d = g_new - g
            curvature = float(s @ d)
            if curvature > 1e-12 * float(np.linalg.norm(s)) * float(np.linalg.norm(d)):
                memory.append((s, d, 1 / curvature))
                if len(memory) > MEMORY:
                    memory.pop(0)
            y = y + s
            e, g, j = e_new, g_new, j_new
            gnorm = float(np.linalg.norm(g))
            done += 1
        x[self.free] = y.reshape(-1, 3)
        return Solution(x.copy(), done, gnorm, gnorm <= limit, j, e)


def embed(positions: np.ndarray, tets: np.ndarray, embed_tet: np.ndarray, embed_bary: np.ndarray) -> np.ndarray:
    """Embedded points (k, 3) from cage positions by their tet and barycentric coordinates."""
    corners = np.asarray(positions, np.float64)[np.asarray(tets, np.int64)[np.asarray(embed_tet, np.int64)]]  # (k, 4, 3)
    return np.einsum("kj,kja->ka", np.asarray(embed_bary, np.float64), corners)


def quaternion_matrix(q: Sequence[float]) -> np.ndarray:
    """3×3 rotation of a quaternion [w, x, y, z] (normalised here)."""
    w, x, y, z = np.asarray(q, np.float64)
    length = np.sqrt(w * w + x * x + y * y + z * z)
    if not length > 0:
        raise ValueError("A rotation quaternion must not be zero.")
    w, x, y, z = w / length, x / length, y / length, z / length
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def pose_transforms(bones: Sequence[Mapping[str, Any]], rotations: Mapping[str, Sequence[float]]) -> np.ndarray:
    """World transforms (B, 4, 4) of the bones for one pose, in the bones' order: each bone turns by its local rotation about
    its own rest head, after its parent's transform. A bone whose parent is empty or not listed is a root; one not rotated
    keeps the identity."""
    ids = [str(b["id"]) for b in bones]
    index = {bone_id: i for i, bone_id in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Two bones share an id.")
    for bone_id in rotations:
        if bone_id not in index:
            raise ValueError(f"The pose rotates {bone_id!r}, which is not a bone.")
    world: list[np.ndarray | None] = [None] * len(bones)

    def resolve(i: int, trail: tuple[int, ...]) -> np.ndarray:
        if world[i] is not None:
            return world[i]
        if i in trail:
            raise ValueError(f"The bone {ids[i]!r} is its own ancestor.")
        parent = index.get(str(bones[i].get("parent") or ""))
        base = np.eye(4) if parent is None else resolve(parent, trail + (i,))
        local = np.eye(4)
        head = np.asarray(bones[i]["head"], np.float64)
        if ids[i] in rotations:
            r = quaternion_matrix(rotations[ids[i]])
            local[:3, :3] = r
            local[:3, 3] = head - r @ head
        world[i] = base @ local
        return world[i]

    for i in range(len(bones)):
        resolve(i, ())
    return np.stack(world) if bones else np.zeros((0, 4, 4))
