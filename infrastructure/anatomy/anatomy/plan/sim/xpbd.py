"""Tissue dynamics by XPBD with substeps (Macklin, Müller & Chentanez 2016; "Small Steps in Physics Simulation", Macklin et al.
2019): one constraint pass per substep over a `TetMesh` (anatomy/plan/sim/tets.py), torch float64, deterministic.

Constraints, solved in this order every iteration:

- Stable Neo-Hookean per tet as the two constraints of Macklin & Müller 2021 ("A Constraint-based Formulation of Stable
  Neo-Hookean Materials"): deviatoric C_D = ‖F‖_F with compliance 1 / (μ V) and hydrostatic C_H = det F − γ, γ = 1 + μ / λ,
  with compliance 1 / (λ V); μ and λ from the label's E and ν. The pair is solved as one 2×2 system per tet, which keeps the
  rest shape an exact equilibrium. An incompressible label (muscle) holds det F = 1 hard (γ = 1, compliance 0).
- Muscle activation: per muscle tet with activation a > 0, the fibre stretch C_A = |F f| − (1 − 0.3 a) with compliance
  1 / (a σ_max V), σ_max the maximal isometric stress; volume stays constant through the hydrostatic constraint.
- Attachments between layers: the vertex against its anchor on the partner surface, along the anchor triangle's normal and
  tangentially, each with stiffness m (2π f)², `slide` (skin on fat: stiff normal, weak tangential) or `glue` (fat on muscle).
- Strain limits on edges: an edge stretched past its tissue's limit (`tets.STRETCH`, overridable) is projected back.
- Collisions with SDF colliders (any `field.Node` in millimetres, placed by a rigid transform): a vertex with f < 0 is pushed
  to f = 0 along the field gradient, with Coulomb friction on the substep's tangential motion.

Kinematic vertices (pinned to a bone) follow the per-frame bone transforms, interpolated over the substeps. Gravity acts on
the free vertices (scaled per vertex by `tissue['gravity']`, the sag dial); damping per vertex is exp(−2ζω h) on the velocity relative to the vertex's carrier (the bone of its nearest
pinned vertex; the free body's mean velocity when nothing is pinned), ζ and f from the tets' dynamics.

Parallel Gauss–Seidel: tets, attachments and edges are greedily coloured so no two elements of one colour share a vertex,
and every colour is one vectorised torch update.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from anatomy.plan import field
from anatomy.plan.sim import tets as simtets

DTYPE = torch.float64
GRAVITY = (0.0, -9.81, 0.0)
SIGMA_MAX = 0.3e6  # Pa: Hill-type maximal isometric stress, the flesh solver's value (anatomy/flesh.py), UNVERIFIED
SHORTENING = 0.3  # the fibre stretch at full activation is 1 − SHORTENING (the task specification)
ACTIVATION_TAU = 0.04  # s: activation follows excitation in tens of milliseconds (Hill-type activation dynamics, UNVERIFIED value)
ATTACH_HZ = {"slide": (50.0, 2.0), "glue": (20.0, 5.0)}  # (normal, tangential) Hz [design values]
FRICTION = 0.5  # Coulomb coefficient against colliders [design value]
BAND_MM = 20.0  # colliders are evaluated exactly within this band
STRAIN_PASSES = 2


def colour(elements: np.ndarray) -> list[np.ndarray]:
    """Greedy colouring of elements (k, j) given as vertex indices: no two elements of one colour share a vertex. Returns
    the element indices of every colour."""
    elements = np.asarray(elements, np.int64)
    if not len(elements):
        return []
    masks: dict[int, int] = {}
    colours = np.empty(len(elements), np.int64)
    for e, verts in enumerate(elements.tolist()):
        used = 0
        for v in verts:
            used |= masks.get(v, 0)
        c = (~used & (used + 1)).bit_length() - 1
        colours[e] = c
        bit = 1 << c
        for v in verts:
            masks[v] = masks.get(v, 0) | bit
    return [np.flatnonzero(colours == c) for c in range(int(colours.max()) + 1)]


class Collider:
    """A `field.Node` (millimetres, f < 0 inside) as a collider placed by `matrix` (4×4, world from collider, metres)."""

    def __init__(self, node: field.Node, friction: float = FRICTION, matrix: np.ndarray | None = None, name: str = ""):
        if not friction >= 0:
            raise ValueError("A collider's friction must be at least 0.")
        self.node, self.friction, self.name = node, float(friction), name
        self.matrix = np.eye(4) if matrix is None else np.asarray(matrix, np.float64)

    def _frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        m = torch.as_tensor(self.matrix, dtype=DTYPE)
        return m[:3, :3], m[:3, 3]

    def distance(self, x: torch.Tensor) -> torch.Tensor:
        """Signed distance (metres) of world points (n, 3) in metres."""
        r, t = self._frame()
        return field.evaluate(self.node, ((x - t) @ r) * 1000.0, BAND_MM) / 1000.0

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        """The unit field gradient at world points, in world axes."""
        r, t = self._frame()
        g = field.gradient(self.node, ((x - t) @ r) * 1000.0, band=BAND_MM) @ r.T
        return g / torch.clamp(torch.linalg.norm(g, dim=1, keepdim=True), min=1e-12)


def collide(x: torch.Tensor, previous: torch.Tensor, movable: torch.Tensor, colliders: Sequence[Collider],
            radius: float = 0.0) -> None:
    """Pushes movable points (in place) to f ≥ radius on every collider, with friction on their motion since `previous`."""
    for c in colliders:
        rows = torch.nonzero(movable).reshape(-1)
        if not len(rows):
            return
        f = c.distance(x[rows])
        hit = f < radius
        if not bool(hit.any()):
            continue
        rows, depth = rows[hit], radius - f[hit]
        n = c.normal(x[rows])
        p = x[rows] + depth[:, None] * n
        if c.friction > 0:
            moved = p - previous[rows]
            tangent = moved - (moved * n).sum(1, keepdim=True) * n
            length = torch.linalg.norm(tangent, dim=1)
            keep = torch.clamp(c.friction * depth / torch.clamp(length, min=1e-30), max=1.0)
            p = p - tangent * keep[:, None]
        x[rows] = p


def lame(young: np.ndarray, poisson: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    young, poisson = np.asarray(young, np.float64), np.asarray(poisson, np.float64)
    if np.any(poisson <= 0) or np.any(poisson >= 0.5) or np.any(young <= 0):
        raise ValueError("Every material needs E > 0 and 0 < ν < 0.5.")
    return young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))


def tet_materials(mesh: simtets.TetMesh, overrides: Mapping[str, Mapping[str, float]] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Density, Young's modulus and Poisson's ratio per tet from its label, `overrides` ({ label: { rho?, E?, nu? } })
    replacing the spec values."""
    table = dict(simtets.MATERIALS)
    for label, values in (overrides or {}).items():
        if label not in table:
            raise ValueError(f"{label!r} is not a tissue label ({', '.join(simtets.LABELS)}).")
        rho, young, nu = table[label]
        table[label] = (float(values.get("rho", rho)), float(values.get("E", young)), float(values.get("nu", nu)))
    rows = np.array([table[name] for name in simtets.LABELS])[mesh.label.astype(np.int64)]
    return rows[:, 0], rows[:, 1], rows[:, 2]


class Solver:
    """The tissue of one TetMesh in time. `step(dt, bones, activation)` advances one frame. `tissue` replaces per-tet and
    per-vertex values the mesh and its labels give: `rho` and `young` (m,), `zeta` (m,) the damping ratio and `gravity` (n,) a
    gravity multiplier."""

    def __init__(self, mesh: simtets.TetMesh, *, colliders: Sequence[Collider] = (), gravity: Sequence[float] | None = GRAVITY,
                 substeps: int = 16, iterations: int = 1, stretch: Mapping[str, float] | None = None,
                 materials: Mapping[str, Mapping[str, float]] | None = None, sigma_max: float = SIGMA_MAX,
                 tissue: Mapping[str, np.ndarray] | None = None):
        if substeps < 1 or iterations < 1:
            raise ValueError("substeps and iterations must be at least 1.")
        if not len(mesh.tets):
            raise ValueError("The tet mesh has no tets.")
        self.mesh, self.colliders = mesh, list(colliders)
        self.substeps, self.iterations, self.sigma_max = int(substeps), int(iterations), float(sigma_max)
        self.gravity = torch.as_tensor(gravity if gravity is not None else (0.0, 0.0, 0.0), dtype=DTYPE)
        self.rest = torch.as_tensor(mesh.vertices, dtype=DTYPE)
        self.tets = torch.as_tensor(mesh.tets, dtype=torch.long)
        n, m = len(mesh.vertices), len(mesh.tets)

        rho, young, nu = tet_materials(mesh, materials)
        tissue = tissue or {}
        unknown = sorted(set(tissue) - {"rho", "young", "zeta", "gravity"})
        if unknown:
            raise ValueError(f"Unknown tissue arrays: {', '.join(unknown)}.")
        for key, size in (("rho", len(mesh.tets)), ("young", len(mesh.tets)), ("zeta", len(mesh.tets)), ("gravity", len(mesh.vertices))):
            if key in tissue and np.shape(tissue[key]) != (size,):
                raise ValueError(f"The tissue array {key!r} needs {size} values.")
        rho = np.asarray(tissue["rho"], np.float64) if "rho" in tissue else rho
        young = np.asarray(tissue["young"], np.float64) if "young" in tissue else young
        zeta = np.asarray(tissue["zeta"], np.float64) if "zeta" in tissue else mesh.tet_zeta
        self.gravity_scale = torch.as_tensor(np.asarray(tissue["gravity"], np.float64) if "gravity" in tissue
                                             else np.ones(len(mesh.vertices)), dtype=DTYPE)[:, None]
        mu, lam = lame(young, nu)
        incompressible = np.isin(mesh.label, [simtets.LABELS.index(k) for k in simtets.INCOMPRESSIBLE])
        corners = mesh.vertices[mesh.tets]
        dm = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]], axis=2)
        volume = np.linalg.det(dm) / 6
        if volume.min() <= 0:
            raise ValueError("The tet mesh has an inverted or flat tet.")
        self.dm_inv = torch.as_tensor(np.linalg.inv(dm), dtype=DTYPE)
        self.volume0 = torch.as_tensor(volume, dtype=DTYPE)
        self.mu, self.lam = torch.as_tensor(mu, dtype=DTYPE), torch.as_tensor(lam, dtype=DTYPE)
        self.gamma = torch.as_tensor(np.where(incompressible, 1.0, 1.0 + mu / lam), dtype=DTYPE)
        self.alpha_d = torch.as_tensor(1.0 / (mu * volume), dtype=DTYPE)
        self.alpha_h = torch.as_tensor(np.where(incompressible, 0.0, 1.0 / (lam * volume)), dtype=DTYPE)
        mass = np.zeros(n)
        np.add.at(mass, mesh.tets.reshape(-1), np.repeat(rho * volume / 4, 4))
        self.mass = torch.as_tensor(mass, dtype=DTYPE)
        self.pinned = torch.as_tensor(mesh.pinned >= 0)
        self.w = torch.as_tensor(np.where((mesh.pinned < 0) & (mass > 0), 1.0 / np.maximum(mass, 1e-300), 0.0), dtype=DTYPE)
        self.free = self.w > 0
        self.fiber = torch.as_tensor(mesh.fiber, dtype=DTYPE)
        self.has_fiber = torch.linalg.norm(self.fiber, dim=1) > 0.5
        self.tet_colours = [torch.as_tensor(c) for c in colour(mesh.tets)]

        # Strain limits: an edge takes the tightest limit of the tets it belongs to.
        edges, inverse = simtets.tet_edges(mesh.tets)
        limits = dict(simtets.STRETCH)
        for label, value in (stretch or {}).items():
            if label not in simtets.LABELS or not float(value) >= 1.0:
                raise ValueError(f"A stretch limit is a label from {', '.join(simtets.LABELS)} and a ratio of at least 1.")
            limits[label] = float(value)
        tet_limit = np.array([limits.get(name, np.inf) for name in simtets.LABELS])[mesh.label.astype(np.int64)]
        edge_limit = np.full(len(edges), np.inf)
        np.minimum.at(edge_limit, inverse, np.tile(tet_limit, 6))
        self.edges = torch.as_tensor(edges)
        self.edge_rest = torch.linalg.norm(self.rest[self.edges[:, 1]] - self.rest[self.edges[:, 0]], dim=1)
        limited = np.flatnonzero(np.isfinite(edge_limit))
        self.limit_edges = torch.as_tensor(edges[limited])
        self.limit_length = torch.as_tensor(edge_limit[limited], dtype=DTYPE) * self.edge_rest[torch.as_tensor(limited)]
        self.edge_colours = [torch.as_tensor(c) for c in colour(edges[limited])]

        # Attachments between layers.
        self.attach_vertex = torch.as_tensor(mesh.attach_vertex, dtype=torch.long)
        self.attach_tri = torch.as_tensor(mesh.attach_tri, dtype=torch.long).reshape(-1, 3)
        self.attach_bary = torch.as_tensor(mesh.attach_bary, dtype=DTYPE).reshape(-1, 3)
        self.attach_offset = torch.as_tensor(mesh.attach_offset, dtype=DTYPE)
        hz = np.array([ATTACH_HZ[simtets.ATTACH_KINDS[int(k)]] for k in mesh.attach_kind]).reshape(-1, 2)
        vertex_mass = np.maximum(mass[mesh.attach_vertex], 1e-300)
        stiffness = vertex_mass[:, None] * (2 * math.pi * hz) ** 2
        self.attach_alpha = torch.as_tensor(1.0 / np.maximum(stiffness, 1e-300), dtype=DTYPE).reshape(-1, 2)
        elements = np.concatenate([mesh.attach_vertex[:, None], mesh.attach_tri], axis=1) if len(mesh.attach_vertex) else \
            np.zeros((0, 4), np.int64)
        self.attach_colours = [torch.as_tensor(c) for c in colour(elements)]

        # Damping rate per vertex (mean over its tets) and each vertex's carrier bone.
        rate = 2 * zeta * 2 * math.pi * mesh.tet_hz
        total, count = np.zeros(n), np.zeros(n)
        np.add.at(total, mesh.tets.reshape(-1), np.repeat(rate, 4))
        np.add.at(count, mesh.tets.reshape(-1), 1.0)
        self.damping = torch.as_tensor(total / np.maximum(count, 1), dtype=DTYPE)
        carrier = np.full(n, -1, np.int64)
        pins = np.flatnonzero(mesh.pinned >= 0)
        if len(pins):
            from scipy.spatial import cKDTree

            _, nearest = cKDTree(mesh.vertices[pins]).query(mesh.vertices)
            carrier = mesh.pinned[pins[nearest]].astype(np.int64)
        self.carrier = torch.as_tensor(carrier)
        self.bone_count = len(mesh.bone_names)
        self.embed_tet = torch.as_tensor(mesh.embed_tet, dtype=torch.long)
        self.embed_bary = torch.as_tensor(mesh.embed_bary, dtype=DTYPE).reshape(-1, 4)
        self.reset()

    # ------------------------------------------------------------------------------------------------------------- state

    def reset(self) -> None:
        self.x = self.rest.clone()
        self.v = torch.zeros_like(self.x)
        self.bones = torch.eye(4, dtype=DTYPE).repeat(self.bone_count, 1, 1)
        self.activation = torch.zeros(len(self.tets), dtype=DTYPE)
        self.activation_now = torch.zeros(len(self.tets), dtype=DTYPE)

    def place(self, bones: np.ndarray) -> None:
        """Moves the bones to `bones` (b, 4, 4) at once: pinned vertices jump there, the rest rides along rigidly with its
        carrier (used before a settle, never mid-simulation)."""
        self.bones = torch.as_tensor(np.asarray(bones, np.float64), dtype=DTYPE).reshape(-1, 4, 4)
        has = self.carrier >= 0
        if bool(has.any()):
            self.x[has] = self._apply_bones(self.bones, self.carrier[has], self.rest[has])
        self.v.zero_()

    @staticmethod
    def _apply_bones(bones: torch.Tensor, index: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        b = bones[index]
        return torch.einsum("nab,nb->na", b[:, :3, :3], points) + b[:, :3, 3]

    def set_activation(self, activation: np.ndarray | torch.Tensor | None) -> None:
        """Per-tet activation in [0, 1] (applies only to muscle tets with a fibre)."""
        if activation is None:
            self.activation = torch.zeros(len(self.tets), dtype=DTYPE)
            return
        a = torch.as_tensor(np.asarray(activation, np.float64), dtype=DTYPE).reshape(-1)
        if len(a) != len(self.tets):
            raise ValueError("Activation needs one value per tet.")
        self.activation = torch.clamp(a, 0.0, 1.0) * self.has_fiber

    # -------------------------------------------------------------------------------------------------------------- step

    def step(self, dt: float, bones: np.ndarray | None = None) -> None:
        """Advances `dt` seconds in `substeps` substeps while the bones move from their current transforms to `bones`."""
        if not dt > 0:
            raise ValueError("dt must be positive.")
        start = self.bones
        end = start if bones is None else torch.as_tensor(np.asarray(bones, np.float64), dtype=DTYPE).reshape(-1, 4, 4)
        pins = torch.nonzero(self.pinned).reshape(-1)
        pin_bone = torch.as_tensor(self.mesh.pinned, dtype=torch.long)[pins]
        target0 = self._apply_bones(start, pin_bone, self.rest[pins]) if len(pins) else self.rest[pins]
        target1 = self._apply_bones(end, pin_bone, self.rest[pins]) if len(pins) else self.rest[pins]
        has = self.carrier >= 0
        reference = torch.zeros_like(self.x)
        if bool(has.any()):
            reference[has] = (self._apply_bones(end, self.carrier[has], self.rest[has])
                              - self._apply_bones(start, self.carrier[has], self.rest[has])) / dt
        h = dt / self.substeps
        h2 = h * h
        active = self.activation > 0
        alpha_a = torch.where(active, 1.0 / torch.clamp(self.activation * self.sigma_max * self.volume0, min=1e-300), 1.0)
        free = self.free
        decay = torch.exp(-self.damping * h)[:, None]
        for s in range(self.substeps):
            # first-order activation dynamics: the tissue's activation follows its excitation with a time constant
            self.activation_now = self.activation + (self.activation_now - self.activation) * math.exp(-h / ACTIVATION_TAU)
            previous = self.x.clone()
            v = self.v + self.gravity * self.gravity_scale * h
            if not bool(has.any()):
                m = self.mass[free][:, None]
                reference = ((v[free] * m).sum(0) / torch.clamp(m.sum(), min=1e-300)).expand_as(v)
            v = reference + (v - reference) * decay
            self.x = torch.where(free[:, None], self.x + v * h, self.x)
            if len(pins):
                self.x[pins] = target0 + (target1 - target0) * ((s + 1) / self.substeps)
            for _ in range(self.iterations):
                self._lambdas()
                self._solve_tets(h2, active, alpha_a / h2)
                self._solve_attachments(h2)
                for _ in range(STRAIN_PASSES):
                    self._solve_edges()
                collide(self.x, previous, free, self.colliders)
            self.v = (self.x - previous) / h
        self.bones = end

    def _lambdas(self) -> None:
        m, k = len(self.tets), len(self.attach_vertex)
        self.lam_d = torch.zeros(m, dtype=DTYPE)
        self.lam_h = torch.zeros(m, dtype=DTYPE)
        self.lam_a = torch.zeros(m, dtype=DTYPE)
        self.lam_n = torch.zeros(k, dtype=DTYPE)
        self.lam_t = torch.zeros(k, dtype=DTYPE)

    def _deformation(self, t: torch.Tensor, dm_inv: torch.Tensor) -> torch.Tensor:
        p = self.x[t]
        ds = torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], dim=2)
        return ds @ dm_inv

    @staticmethod
    def _gradient(dcdf: torch.Tensor, dm_inv: torch.Tensor) -> torch.Tensor:
        """∂C/∂x (k, 4, 3) of a per-tet constraint from ∂C/∂F (F = Ds Dm⁻¹)."""
        g = (dcdf @ dm_inv.transpose(1, 2)).transpose(1, 2)  # rows: ∂C/∂x1..x3
        return torch.cat([-g.sum(1, keepdim=True), g], dim=1)

    def _move(self, t: torch.Tensor, w: torch.Tensor, delta: torch.Tensor) -> None:
        self.x[t.reshape(-1)] = (self.x[t] + w[..., None] * delta).reshape(-1, 3)

    def _solve_tets(self, h2: float, active: torch.Tensor, alpha_a: torch.Tensor) -> None:
        """Per colour: the deviatoric, hydrostatic and (for active muscle tets) fibre constraints solved together as one 3×3
        XPBD system per tet, so the rest shape is an exact equilibrium of the pair and a contracting muscle keeps its volume
        (solved one after another, the fibre projection undid the volume projection and the tet oscillated)."""
        level = self.activation_now
        for c in self.tet_colours:
            t = self.tets[c]
            w, dm_inv = self.w[t], self.dm_inv[c]
            f = self._deformation(t, dm_inv)
            norm = torch.sqrt(torch.clamp((f * f).sum((1, 2)), min=1e-30))
            gd = self._gradient(f / norm[:, None, None], dm_inv)
            c0, c1, c2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
            cof = torch.stack([torch.cross(c1, c2, dim=1), torch.cross(c2, c0, dim=1), torch.cross(c0, c1, dim=1)], dim=2)
            det = (c0 * cof[:, :, 0]).sum(1)
            gh = self._gradient(cof, dm_inv)
            on = active[c] & (level[c] > 0)
            a = self.fiber[c]
            fa = (f @ a[:, :, None])[:, :, 0]
            length = torch.clamp(torch.linalg.norm(fa, dim=1), min=1e-30)
            ga = self._gradient(torch.where(on[:, None, None], (fa / length[:, None])[:, :, None] * a[:, None, :], 0.0), dm_inv)
            value_a = torch.where(on, length - (1.0 - SHORTENING * level[c]), 0.0)
            ad, ah = self.alpha_d[c] / h2, self.alpha_h[c] / h2
            aa = torch.where(on, alpha_a[c], 1.0)
            G = torch.stack([gd, gh, ga], dim=1)  # (k, 3, 4, 3)
            A = torch.einsum("kv,kivx,kjvx->kij", w, G, G)
            A = A + torch.diag_embed(torch.stack([ad, ah, aa], dim=1))
            r = torch.stack([-norm - ad * self.lam_d[c], -(det - self.gamma[c]) - ah * self.lam_h[c],
                             torch.where(on, -value_a - aa * self.lam_a[c], 0.0)], dim=1)
            scale = torch.clamp(A.diagonal(dim1=1, dim2=2).abs().amax(1), min=1e-300)
            An = A / scale[:, None, None]
            ok = torch.linalg.det(An).abs() > 1e-12
            An = torch.where(ok[:, None, None], An, torch.eye(3, dtype=A.dtype).expand_as(An))
            dl = torch.linalg.solve(An, (r / scale[:, None])[..., None])[..., 0]
            dl = torch.where(ok[:, None], dl, 0.0)
            self.lam_d[c] = self.lam_d[c] + dl[:, 0]
            self.lam_h[c] = self.lam_h[c] + dl[:, 1]
            self.lam_a[c] = self.lam_a[c] + dl[:, 2]
            self._move(t, w, torch.einsum("ki,kivx->kvx", dl, G))

    def _solve_attachments(self, h2: float) -> None:
        for c in self.attach_colours:
            i, tri, b = self.attach_vertex[c], self.attach_tri[c], self.attach_bary[c]
            corners = self.x[tri]
            anchor = (b[:, :, None] * corners).sum(1)
            n = torch.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=1)
            n = n / torch.clamp(torch.linalg.norm(n, dim=1, keepdim=True), min=1e-30)
            r = self.x[i] - anchor
            normal = (r * n).sum(1)
            tangent = r - normal[:, None] * n
            tangent_length = torch.linalg.norm(tangent, dim=1)
            direction = tangent / torch.clamp(tangent_length, min=1e-30)[:, None]
            wi, wt = self.w[i], self.w[tri]
            weight = wi + (b * b * wt).sum(1)
            alpha = self.attach_alpha[c] / h2
            dn = (-(normal - self.attach_offset[c]) - alpha[:, 0] * self.lam_n[c]) / (weight + alpha[:, 0])
            dt = (-tangent_length - alpha[:, 1] * self.lam_t[c]) / (weight + alpha[:, 1])
            self.lam_n[c] = self.lam_n[c] + dn
            self.lam_t[c] = self.lam_t[c] + dt
            move = dn[:, None] * n + dt[:, None] * direction
            self.x[i] = self.x[i] + wi[:, None] * move
            self.x[tri.reshape(-1)] = (corners - (wt * b)[:, :, None] * move[:, None, :]).reshape(-1, 3)

    def _solve_edges(self) -> None:
        for c in self.edge_colours:
            e = self.limit_edges[c]
            a, b = e[:, 0], e[:, 1]
            d = self.x[b] - self.x[a]
            length = torch.clamp(torch.linalg.norm(d, dim=1), min=1e-30)
            excess = length - self.limit_length[c]
            wa, wb = self.w[a], self.w[b]
            weight = wa + wb
            s = torch.where((excess > 0) & (weight > 0), excess / torch.where(weight > 0, weight, 1.0), 0.0)
            move = (s / length)[:, None] * d
            self.x[a] = self.x[a] + wa[:, None] * move
            self.x[b] = self.x[b] - wb[:, None] * move

    # ------------------------------------------------------------------------------------------------------- measurements

    def deformation(self) -> torch.Tensor:
        return self._deformation(self.tets, self.dm_inv)

    def volume(self) -> float:
        """The current total tet volume (m³)."""
        return float((torch.linalg.det(self.deformation()) * self.volume0).sum())

    def rest_volume(self) -> float:
        return float(self.volume0.sum())

    def kinetic(self) -> float:
        return float(0.5 * (self.mass * (self.v * self.v).sum(1)).sum())

    def potential(self) -> float:
        """Gravitational potential relative to the rest positions."""
        return float(-(self.mass * self.gravity_scale[:, 0] * ((self.x - self.rest) @ self.gravity)).sum())

    def elastic(self) -> float:
        """Stable Neo-Hookean energy μ/2 (I_C − 3) + λ/2 (J − γ)², shifted to zero at rest (γ = 1 + μ/λ for every tet)."""
        f = self.deformation()
        ic = (f * f).sum((1, 2))
        j = torch.linalg.det(f)
        gamma = 1.0 + self.mu / self.lam
        psi = 0.5 * self.mu * (ic - 3) + 0.5 * self.lam * ((j - gamma) ** 2 - (1 - gamma) ** 2)
        return float((psi * self.volume0).sum())

    def energy(self) -> float:
        return self.kinetic() + self.potential() + self.elastic()

    def max_stretch(self) -> float:
        """The largest edge length over its rest length."""
        length = torch.linalg.norm(self.x[self.edges[:, 1]] - self.x[self.edges[:, 0]], dim=1)
        return float((length / torch.clamp(self.edge_rest, min=1e-30)).max())

    def penetration(self) -> float:
        """The deepest a free vertex lies inside any collider (metres, 0 when none)."""
        deepest = 0.0
        for c in self.colliders:
            if bool(self.free.any()):
                deepest = max(deepest, float(torch.clamp(-c.distance(self.x[self.free]), min=0.0).max()))
        return deepest

    def render(self) -> np.ndarray:
        """The embedded render vertices (s, 3) at the current positions."""
        corners = self.x[self.tets[self.embed_tet]]
        return (self.embed_bary[:, :, None] * corners).sum(1).numpy()

    def positions(self) -> np.ndarray:
        return self.x.numpy().copy()
