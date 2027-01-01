"""Small fluid volumes as position-based fluids (Macklin & Müller 2013, "Position Based Fluids"), torch float64, at most
`MAX_PARTICLES` particles (docs/design.md §9, spec/simulation.md §2 "fluids"; the GPU lane's DFSPH comes later).

Per step: gravity, prediction, neighbours (a k-d tree over the predicted positions, pairs sorted so a run is deterministic),
`iterations` density-constraint passes C_i = max(ρ_i / ρ₀ − 1, 0) (poly6 density, spiky gradients, the tensile-instability
correction s_corr = −k (W(r) / W(Δq))⁴, k 0.1, Δq 0.2 h), SDF boundaries after every pass (a particle is pushed to f ≥ its radius
on every collider: the body's skin field and the scene's colliders, `xpbd.Collider`), then velocities from positions, XSPH
viscosity and cohesion (Akinci et al. 2013's cohesion kernel) for surface tension.

Particles sit on a lattice of `spacing` (metres), mass ρ spacing³, kernel radius 2 spacing; ρ₀ is the kernel density of that
lattice, so a resting lattice satisfies its constraints exactly. Viscosity maps to the XSPH coefficient: c = 0.01 μ_eff /
1 mPa·s, clipped to [0, 0.5] (Macklin's c = 0.01 for water) [design mapping]; a yield stress folds in as μ_eff = μ + τ_y / γ̇,
γ̇ = `SHEAR_REF` (the Herschel–Bulkley coagulum of pelvis-genitalia.md §7 before it liquefies).

An `Emitter` releases a jet: discs of lattice points across a nozzle, one disc each time the jet has advanced one spacing, at
the speed that delivers the requested rate, until the requested volume is out. Fluid values per pelvis-genitalia.md §7 are
`FLUIDS`. `splat` turns particles into a density grid for a preview surface. `MeshField` is a triangle surface (the body's
current skin) as a `field.Node` boundary.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from anatomy.plan import field
from anatomy.plan.sim.xpbd import DTYPE, GRAVITY, Collider, collide

MAX_PARTICLES = 50_000
SHEAR_REF = 10.0  # 1/s: the shear rate a yield stress is folded in at [design value]
S_CORR_K, S_CORR_DQ, S_CORR_N = 0.1, 0.2, 4
RELAX = 0.01  # constraint-force mixing ε, as a share of the resting lattice's denominator (Macklin & Müller's ε)
FLUIDS: dict[str, dict[str, Any]] = {
    # pelvis-genitalia.md §7: density 1.018 g/mL (F, n 184); liquefied viscosity ≈ 3.4 mPa·s (S); yield stress ≈ 3 Pa
    # falling to 0.06 Pa as the coagulum liquefies (S); volume median 3.0 mL (WHO 6th, F). Surface tension: not in the spec,
    # water's 0.072 N/m UNVERIFIED. Rate: not in the spec, UNVERIFIED design value.
    "semen": {"density": 1018.0, "viscosity": 3.4e-3, "yield": 3.0, "surface_tension": 0.072, "volume_mL": 3.0,
              "rate_mL_s": 2.0},
    # pelvis-genitalia.md §7: density ≈ 1000 kg/m³ (assumed), "low viscosity" (water's 1 mPa·s UNVERIFIED); volume and rate
    # are unsourced dials (UNVERIFIED design values here).
    "transudate": {"density": 1000.0, "viscosity": 1.0e-3, "yield": 0.0, "surface_tension": 0.072, "volume_mL": 0.5,
                   "rate_mL_s": 0.05},
}


def poly6(r2: torch.Tensor, h: float) -> torch.Tensor:
    return torch.where(r2 < h * h, 315.0 / (64.0 * math.pi * h ** 9) * torch.clamp(h * h - r2, min=0.0) ** 3, 0.0)


def spiky_gradient(d: torch.Tensor, r: torch.Tensor, h: float) -> torch.Tensor:
    """∇W at x_i for d = x_i − x_j, |d| = r."""
    scale = torch.where((r < h) & (r > 1e-12), -45.0 / (math.pi * h ** 6) * (h - r) ** 2 / torch.clamp(r, min=1e-12), 0.0)
    return scale[:, None] * d


def cohesion_kernel(r: torch.Tensor, h: float) -> torch.Tensor:
    """Akinci, Akinci & Teschner 2013's cohesion spline C(r)."""
    base = 32.0 / (math.pi * h ** 9)
    outer = (h - r) ** 3 * r ** 3
    inner = 2 * outer - h ** 6 / 64.0
    return torch.where(r < h, base * torch.where(2 * r > h, outer, inner), 0.0)


def lattice_offsets(spacing: float, h: float) -> np.ndarray:
    """Every lattice offset (k, 3) of spacing within the kernel radius, the origin excluded."""
    n = int(math.ceil(h / spacing))
    g = np.arange(-n, n + 1) * spacing
    o = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    r = np.linalg.norm(o, axis=1)
    return o[(r < h) & (r > 0)]


def fluid_values(name: str | None, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A fluid's values from `FLUIDS` (or water-like defaults) with `overrides` on top."""
    if name is not None and name not in FLUIDS:
        raise ValueError(f"{name!r} is not a known fluid ({', '.join(FLUIDS)}).")
    values = dict(FLUIDS[name]) if name else {"density": 1000.0, "viscosity": 1.0e-3, "yield": 0.0, "surface_tension": 0.0}
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return values


class Fluid:
    """A particle fluid. `add` puts particles in; `step(dt)` advances; `positions` reads them."""

    def __init__(self, spacing: float = 1.0e-3, *, density: float = 1000.0, viscosity: float = 1.0e-3, yield_stress: float = 0.0,
                 surface_tension: float = 0.0, colliders: Sequence[Collider] = (), gravity: Sequence[float] | None = GRAVITY,
                 iterations: int = 4, substeps: int = 2, max_particles: int = MAX_PARTICLES):
        if not spacing > 0 or not density > 0 or viscosity < 0 or yield_stress < 0 or surface_tension < 0:
            raise ValueError("A fluid needs a positive spacing and density and non-negative viscosity, yield and tension.")
        if iterations < 1 or substeps < 1 or not 0 < max_particles <= MAX_PARTICLES:
            raise ValueError(f"iterations and substeps must be at least 1 and the particle cap within 1..{MAX_PARTICLES}.")
        self.spacing, self.h = float(spacing), 2.0 * float(spacing)
        self.radius = 0.5 * self.spacing
        self.density = float(density)
        self.mass = self.density * self.spacing ** 3
        self.iterations, self.substeps, self.max_particles = int(iterations), int(substeps), int(max_particles)
        self.colliders = list(colliders)
        self.gravity = torch.as_tensor(gravity if gravity is not None else (0.0, 0.0, 0.0), dtype=DTYPE)
        effective = float(viscosity) + float(yield_stress) / SHEAR_REF
        self.xsph = float(np.clip(0.01 * effective / 1.0e-3, 0.0, 0.5))
        self.tension = float(surface_tension)
        offsets = torch.as_tensor(lattice_offsets(self.spacing, self.h), dtype=DTYPE)
        r = torch.linalg.norm(offsets, dim=1)
        zero = torch.zeros(1, dtype=DTYPE)
        self.w0 = float(poly6(zero, self.h)[0])
        self.rest = self.mass * (self.w0 + float(poly6(r * r, self.h).sum()))
        grads = spiky_gradient(offsets, r, self.h) * (self.mass / self.rest)
        self.eps = RELAX * float((grads * grads).sum() + (grads.sum(0) ** 2).sum())
        self.w_dq = float(poly6(torch.tensor([(S_CORR_DQ * self.h) ** 2], dtype=DTYPE), self.h)[0])
        self.x = torch.zeros((0, 3), dtype=DTYPE)
        self.v = torch.zeros((0, 3), dtype=DTYPE)

    @property
    def count(self) -> int:
        return int(len(self.x))

    def add(self, positions: np.ndarray, velocities: np.ndarray | None = None) -> None:
        p = torch.as_tensor(np.asarray(positions, np.float64), dtype=DTYPE).reshape(-1, 3)
        v = torch.zeros_like(p) if velocities is None else torch.as_tensor(np.asarray(velocities, np.float64), dtype=DTYPE).reshape(-1, 3)
        if self.count + len(p) > self.max_particles:
            raise ValueError(f"The fluid would exceed {self.max_particles} particles; use a coarser spacing or less volume.")
        self.x = torch.cat([self.x, p])
        self.v = torch.cat([self.v, v])

    def positions(self) -> np.ndarray:
        return self.x.numpy().copy()

    def _pairs(self, x: torch.Tensor) -> torch.Tensor:
        from scipy.spatial import cKDTree

        pairs = cKDTree(x.numpy()).query_pairs(self.h, output_type="ndarray")
        if len(pairs):
            pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        return torch.as_tensor(pairs.reshape(-1, 2), dtype=torch.long)

    def densities(self, x: torch.Tensor | None = None, pairs: torch.Tensor | None = None) -> torch.Tensor:
        """ρ_i / ρ₀ per particle."""
        x = self.x if x is None else x
        pairs = self._pairs(x) if pairs is None else pairs
        rho = torch.full((len(x),), self.mass * self.w0, dtype=DTYPE)
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            d = x[i] - x[j]
            w = self.mass * poly6((d * d).sum(1), self.h)
            rho.index_add_(0, i, w)
            rho.index_add_(0, j, w)
        return rho / self.rest

    def step(self, dt: float) -> None:
        if not dt > 0:
            raise ValueError("dt must be positive.")
        if not self.count:
            return
        h = dt / self.substeps
        everyone = torch.ones(self.count, dtype=torch.bool)
        scale = self.mass / self.rest
        for _ in range(self.substeps):
            v = self.v + self.gravity * h
            previous = self.x
            p = self.x + v * h
            pairs = self._pairs(p)
            i, j = (pairs[:, 0], pairs[:, 1]) if len(pairs) else (None, None)
            for _ in range(self.iterations):
                if i is not None:
                    c = torch.clamp(self.densities(p, pairs) - 1.0, min=0.0)
                    d = p[i] - p[j]
                    r = torch.linalg.norm(d, dim=1)
                    # coincident particles (pressed into one point by a wall) have no direction to separate along: give them
                    # a fixed one from their indices, so the density constraint can pull them apart again
                    tiny = r < 1e-3 * self.spacing
                    if bool(tiny.any()):
                        k = (i[tiny] * 7919 + j[tiny] * 104729).to(DTYPE)
                        u = torch.stack([torch.sin(k), torch.cos(k * 1.618), torch.sin(k * 2.414 + 1.0)], 1)
                        u = u / torch.clamp(torch.linalg.norm(u, dim=1, keepdim=True), min=1e-12)
                        d = d.clone()
                        d[tiny] = u * (1e-3 * self.spacing)
                        r = torch.linalg.norm(d, dim=1)
                    g = spiky_gradient(d, r, self.h) * scale
                    total = torch.zeros_like(p)
                    total.index_add_(0, i, g)
                    total.index_add_(0, j, -g)
                    square = torch.zeros(len(p), dtype=DTYPE)
                    gg = (g * g).sum(1)
                    square.index_add_(0, i, gg)
                    square.index_add_(0, j, gg)
                    lam = -c / ((total * total).sum(1) + square + self.eps)
                    # the artificial pressure is a λ (units of length², ~h² for this scaling): k (W/W(Δq))ⁿ times h²
                    s_corr = -S_CORR_K * (poly6(r * r, self.h) / self.w_dq) ** S_CORR_N * self.h ** 2
                    push = (lam[i] + lam[j] + s_corr)[:, None] * g
                    delta = torch.zeros_like(p)
                    delta.index_add_(0, i, push)
                    delta.index_add_(0, j, -push)
                    p = p + delta
                collide(p, previous, everyone, self.colliders, self.radius)
            v = (p - previous) / h
            if i is not None:
                d = p[i] - p[j]
                r2 = (d * d).sum(1)
                rho = self.densities(p, pairs) * self.rest
                w = poly6(r2, self.h)
                dv = v[j] - v[i]
                smooth = torch.zeros_like(v)
                smooth.index_add_(0, i, (self.mass / rho[j] * w)[:, None] * dv)
                smooth.index_add_(0, j, -(self.mass / rho[i] * w)[:, None] * dv)
                change = self.xsph * smooth
                if self.tension > 0:
                    r = torch.sqrt(torch.clamp(r2, min=1e-30))
                    pull = (self.tension * self.mass * cohesion_kernel(r, self.h) / r)[:, None] * d
                    pulled = torch.zeros_like(v)
                    pulled.index_add_(0, i, -pull)
                    pulled.index_add_(0, j, pull)
                    change = change + pulled * h
                v = v + change
            self.x, self.v = p, v


class Emitter:
    """A jet from `point` along `direction` (metres, metres per second) delivering `rate` m³/s through a nozzle of `nozzle`
    radius until `volume` m³ is out, starting at time `start` s."""

    def __init__(self, point: Sequence[float], direction: Sequence[float], rate: float, volume: float, spacing: float,
                 nozzle: float = 2.0e-3, start: float = 0.0):
        if not rate > 0 or not volume > 0 or not nozzle > 0:
            raise ValueError("An emitter needs a positive rate, volume and nozzle radius.")
        d = np.asarray(direction, np.float64)
        if not np.linalg.norm(d) > 0:
            raise ValueError("An emitter needs a direction.")
        self.point, self.direction = np.asarray(point, np.float64), d / np.linalg.norm(d)
        self.spacing, self.volume, self.start = float(spacing), float(volume), float(start)
        helper = np.array([1.0, 0.0, 0.0]) if abs(self.direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(self.direction, helper)
        u /= np.linalg.norm(u)
        w = np.cross(self.direction, u)
        k = int(nozzle // spacing)
        grid = np.arange(-k, k + 1) * spacing
        a, b = np.meshgrid(grid, grid, indexing="ij")
        inside = a ** 2 + b ** 2 <= nozzle ** 2 + 1e-18
        self.disc = a[inside][:, None] * u + b[inside][:, None] * w
        self.speed = float(rate) / (len(self.disc) * spacing ** 2)
        self.travelled = 0.0
        self.emitted = 0

    @property
    def done(self) -> bool:
        return self.emitted * self.spacing ** 3 >= self.volume - 1e-18

    def emit(self, t: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """The particles released between t and t + dt: positions and velocities."""
        if self.done or t + dt <= self.start:
            return np.zeros((0, 3)), np.zeros((0, 3))
        self.travelled += self.speed * (dt - max(0.0, self.start - t))
        out = []
        while self.travelled >= self.spacing and not self.done:
            self.travelled -= self.spacing
            left = int(math.ceil((self.volume - self.emitted * self.spacing ** 3) / self.spacing ** 3 - 1e-9))
            layer = self.point + self.direction * self.travelled + self.disc[:max(1, min(left, len(self.disc)))]
            out.append(layer)
            self.emitted += len(layer)
        if not out:
            return np.zeros((0, 3)), np.zeros((0, 3))
        p = np.concatenate(out)
        return p, np.repeat(self.direction[None] * self.speed, len(p), axis=0)


def splat(positions: np.ndarray, spacing: float, voxel: float, density: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    """The particles' SPH density (kg/m³) on a grid of `voxel` around them (kernel radius 2 spacing): the grid (nx, ny, nz)
    and its origin (3,). An isosurface at half the fluid's density is a preview surface."""
    from scipy.spatial import cKDTree

    p = np.asarray(positions, np.float64).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    h = 2.0 * spacing
    if not len(p):
        return np.zeros((0, 0, 0)), np.zeros(3)
    lo, hi = p.min(axis=0) - h, p.max(axis=0) + h
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    axes = [lo[a] + np.arange(n[a]) * voxel for a in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    near = cKDTree(grid).sparse_distance_matrix(cKDTree(p), h, output_type="coo_matrix")
    w = poly6(torch.as_tensor(near.data ** 2, dtype=DTYPE), h).numpy() * density * spacing ** 3
    out = np.zeros(len(grid))
    np.add.at(out, near.row, w)
    return out.reshape(tuple(n)), lo


class MeshField(field.Node):
    """A closed triangle surface (metres) as a signed distance field in millimetres (open3d's signed distance: negative
    inside); `update` moves its vertices (the skin as the bake deforms it)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, name: str = "skin"):
        self.faces = np.ascontiguousarray(np.asarray(faces, np.int64), np.uint32)
        self.name = name
        self.update(vertices)

    def update(self, vertices: np.ndarray) -> None:
        import open3d as o3d

        self.vertices = np.asarray(vertices, np.float64)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(self.vertices, np.float32)), o3d.core.Tensor(self.faces))

    def sdf(self, p, band=field.FAR):
        import open3d as o3d

        query = o3d.core.Tensor(np.ascontiguousarray(p.detach().cpu().numpy() / 1000.0, np.float32))
        d = self.scene.compute_signed_distance(query).numpy().astype(np.float64) * 1000.0
        return torch.as_tensor(d, dtype=p.dtype, device=p.device)

    def bounds(self):
        lo, hi = self.vertices.min(axis=0) * 1000.0, self.vertices.max(axis=0) * 1000.0
        return torch.as_tensor(lo, dtype=torch.float64), torch.as_tensor(hi, dtype=torch.float64)
