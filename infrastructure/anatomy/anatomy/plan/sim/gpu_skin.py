"""The skin over its inner layer in one pose, solved to quasi-static equilibrium on the worker's device: the simulation the
flesh correctives are fitted to (the `flesh_correctives` op, `anatomy/plan/correctives.py`).

`simulate(body, skeleton, layers, pose, engine, device=...)` takes the paths of body.glb (the skinned topology mesh, its skin
joints named by joint id), skeleton.json (`aistudio.body-skeleton/1`) and layers.glb, and `pose` {joint: {dof: degrees}} from the
bind pose; it returns the posed skin vertices (n, 3) metres in body.glb's vertex order and the measured metrics (plain numbers).

Posing is the correctives' own (`correctives.joint_dofs`, `correctives.transforms`): each skin joint's world-from-bind transform G.
A bone of layers.glb (layer `bone`, its id the node's `bone` extra or name) moves rigidly with the skin joint that carries it
(skeleton.json: the bone's joint, else the nearest ancestor joint that is a skin joint; none: it stays). A muscle (layer
`muscle`) shortens or lengthens with its bones keeping its volume: its rest axis (the extremes of its principal axis) has each
end ride the bone whose surface is nearest that end, and the muscle maps by the affine that carries the origin end with its
bone and the other end with the other, stretched L/L0 along the axis and √(L0/L) across it (determinant 1). The fat surface
(layer `fat`) splits the flesh's tissue; other layers are not read.

The flesh is a lattice of tets (Freudenthal cubes at a tet budget) filling the skin outside the bones and muscles, fat inside the
fat surface (everywhere without one) and skin outside it (`tets.MATERIALS`). Each tet holds a corotated deviatoric constraint
‖F − R‖ with compliance 1/(μV) and a volumetric constraint det F − 1 with compliance 1/(λV) (μ, λ from the tissue's E and ν:
near-incompressible), both zero at rest. The flesh's inner sheet (vertices within a lattice step of an inner surface: the
fascia) slides on the fascia: held at its rest distance from its nearest inner surface along that surface's normal (hard,
bilateral) and pulled tangentially toward the point it rests on by the areolar layer's shear stiffness (G/t per area), with
stick-slip friction (past `SLIP_M` the anchor slides along). Every flesh vertex stays outside every other inner surface
(contact, never deeper than at rest). Distances come from a signed-distance grid made once per inner surface at rest
(`anatomy.math.chamfer.signed_distance`), read through the surface's map (first order through a muscle's stretch).

`xpbd` (default, any device): the pose is reached in load steps of at most `STEP_DEG`; each step warm-starts the flesh by that
step's skinning increment, then runs XPBD iterations (Macklin et al. 2016) without inertia, which converge to the minimum of the
elastic and friction energies under the hard constraints: tets in parallel Gauss–Seidel by colour (`xpbd.colour`), then the
fascia and contacts, until no vertex moves more than `TOLERANCE_M` in an iteration. The skin follows the flesh by its
barycentric coordinates in the rest lattice (the displacement, so the bind pose returns body.glb exactly); where no flesh
reaches (further than `REACH` lattice steps: thin digits) it blends to skinning; then it is held outside the inner layer.
`uipc`: the same flesh in libuipc (stable Neo-Hookean, IPC contact and friction, so the skin cannot fold through itself, CUDA),
the fascia and contacts as soft position aims every frame. No step draws a random number: the same inputs give the same result.

Metrics: maxPenetrationMm (the skin inside the posed inner surfaces beyond its bind depth, on the exact meshes), iterations,
seconds, volumeChange (the skin's enclosed volume over its bind volume, less 1), steps, tets. The lattice, grids and colours
are built once per set of input files and kept for the next pose.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from anatomy.plan.sim import tets as simtets
from anatomy.plan.sim import xpbd

DTYPE = torch.float64
ENGINES = ("xpbd", "uipc")
TARGET_TETS = 40000  # the flesh lattice's tet budget [design value]
GRID_POINTS = 40 ** 3  # signed-distance samples per inner surface [design value]
PAD_M = 0.01  # the grids reach this far past their surface, at least two lattice steps [design value]
STEP_DEG = 7.5  # the largest DOF turn of one load step [design value]
ITERATIONS = 40  # XPBD iterations per load step at most
TOLERANCE_M = 1e-6  # an iteration moving no vertex further has converged
REFRESH = 10  # iterations between contact candidate refreshes
AREOLAR_PA = 1.0e3  # shear modulus of the loose areolar layer between fascia and subcutis, UNVERIFIED
AREOLAR_M = 1.0e-3  # its thickness, UNVERIFIED
SLIP_M = 0.005  # tangential offset past which the skin slides on the fascia (stick-slip friction) [design value]
REACH = 1.5  # lattice steps past which a skin vertex follows skinning instead of the flesh
UIPC_DT = 0.05  # s: libuipc's implicit step; without gravity it settles quasi-statically
UIPC_FRAMES = 6  # frames per load step
UIPC_KAPPA = 1.0e5  # Pa: IPC contact resistance, soft tissue against itself [design value]
UIPC_STRENGTH = 100.0  # soft position constraint strength ratio (libuipc's samples)


# ------------------------------------------------------------------------------------------------------------ inner layer


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1 + 1e-12:
        p = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def muscle_map(origin: np.ndarray, insertion: np.ndarray, w_origin: np.ndarray, w_insertion: np.ndarray) -> np.ndarray:
    """The muscle's world-from-rest affine map (4×4): its origin end rides the origin bone, its insertion end the insertion bone,
    stretched L/L0 along its rest axis and √(L0/L) across it (volume kept), turned with the origin bone and then onto the posed
    axis."""
    o1 = w_origin[:3, :3] @ origin + w_origin[:3, 3]
    i1 = w_insertion[:3, :3] @ insertion + w_insertion[:3, 3]
    d0, d1 = insertion - origin, i1 - o1
    l0, l1 = float(np.linalg.norm(d0)), float(np.linalg.norm(d1))
    if not (l0 > 1e-9 and l1 > 1e-9):
        raise ValueError("A muscle's ends meet: it has no axis.")
    a = d0 / l0
    stretch = np.eye(3) + (l1 / l0 - 1) * np.outer(a, a) + (math.sqrt(l0 / l1) - 1) * (np.eye(3) - np.outer(a, a))
    m = np.eye(4)
    m[:3, :3] = _rotation_between(w_origin[:3, :3] @ a, d1) @ w_origin[:3, :3] @ stretch
    m[:3, 3] = o1 - m[:3, :3] @ origin
    return m


@dataclass
class Inner:
    """One inner surface (a bone or a muscle) with its rest signed-distance grid (f < 0 inside, metres)."""
    name: str
    kind: str
    vertices: np.ndarray
    faces: np.ndarray
    bone: str | None = None  # a bone's id
    ends: tuple[str, str] | None = None  # a muscle's origin and insertion bones
    axis: np.ndarray | None = None  # a muscle's rest ends (2, 3)
    lo: np.ndarray = field(default_factory=lambda: np.zeros(3))
    spacing: float = 0.0
    dims: np.ndarray = field(default_factory=lambda: np.zeros(3, np.int64))
    phi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    grad: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def make_grid(self, pad: float) -> None:
        from anatomy.math.chamfer import signed_distance

        lo, hi = self.vertices.min(axis=0) - pad, self.vertices.max(axis=0) + pad
        extent = hi - lo
        self.spacing = float((np.prod(extent) / GRID_POINTS) ** (1 / 3))
        self.dims = np.maximum(np.ceil(extent / self.spacing).astype(np.int64) + 1, 2)
        self.lo = lo
        axes = [lo[a] + self.spacing * np.arange(self.dims[a]) for a in range(3)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        phi = signed_distance(points, self.vertices, self.faces).reshape(*self.dims)
        self.phi = phi.reshape(-1)
        self.grad = np.stack(np.gradient(phi, self.spacing), axis=-1).reshape(-1, 3)

    def box(self) -> np.ndarray:
        """The grid's 8 rest corners."""
        hi = self.lo + self.spacing * (self.dims - 1)
        return np.array([[hi[0] if i & 1 else self.lo[0], hi[1] if i & 2 else self.lo[1], hi[2] if i & 4 else self.lo[2]]
                         for i in range(8)])

    def transform(self, bones: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.kind == "bone":
            return bones[self.bone]
        return muscle_map(self.axis[0], self.axis[1], bones[self.ends[0]], bones[self.ends[1]])


def read_layers(path: str | Path, skeleton: Mapping[str, Any]) -> tuple[list[Inner], list[tuple[np.ndarray, np.ndarray]]]:
    """The inner surfaces (bones, then muscles riding their nearest bones) and the fat surfaces of layers.glb."""
    from scipy.spatial import cKDTree

    from anatomy.plan.export import read_glb_meshes

    known = skeleton.get("bones") or {}
    bones: list[Inner] = []
    muscles, fat = [], []
    for mesh in read_glb_meshes(path):
        extras = mesh.get("extras") or {}
        layer = extras.get("layer")
        v, f = np.asarray(mesh["vertices_m"], np.float64), np.asarray(mesh["faces"], np.int64)
        if layer == "bone":
            bone = str(extras.get("bone") or mesh["name"])
            if bone not in known:
                raise ValueError(f"layers.glb's bone {bone!r} is not a bone of skeleton.json.")
            bones.append(Inner(str(mesh["name"]), "bone", v, f, bone=bone))
        elif layer == "muscle":
            muscles.append((str(mesh["name"]), v, f))
        elif layer == "fat":
            fat.append((v, f))
    if muscles and not bones:
        raise ValueError("layers.glb has muscles but no bones for them to ride.")
    if bones:
        tree = cKDTree(np.concatenate([b.vertices for b in bones]))
        owner = np.concatenate([np.full(len(b.vertices), i) for i, b in enumerate(bones)])
    out = list(bones)
    for name, v, f in muscles:
        centre = v.mean(axis=0)
        direction = np.linalg.svd(v - centre, full_matrices=False)[2][0]
        s = (v - centre) @ direction
        axis = np.stack([centre + s.min() * direction, centre + s.max() * direction])
        _, near = tree.query(axis)
        ends = (bones[int(owner[near[0]])].bone, bones[int(owner[near[1]])].bone)
        out.append(Inner(name, "muscle", v, f, ends=ends, axis=axis))
    return out, fat


def _lookup(phi: torch.Tensor, grad: torch.Tensor, lo: torch.Tensor, spacing: float, dims: Sequence[int],
            q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Trilinear signed distance and gradient at grid-frame points q (n, 3); +inf outside the grid."""
    hi = torch.as_tensor([d - 1 for d in dims], dtype=q.dtype, device=q.device)
    u = (q - lo) / spacing
    inside = ((u >= 0) & (u <= hi)).all(dim=1)
    u = torch.minimum(torch.clamp(u, min=0.0), hi - 1e-9)
    i = torch.floor(u).long()
    f = u - i
    ny, nz = int(dims[1]), int(dims[2])
    value = torch.zeros(len(q), dtype=q.dtype, device=q.device)
    slope = torch.zeros_like(q)
    for corner in range(8):
        d = [(corner >> a) & 1 for a in range(3)]
        weight = torch.ones(len(q), dtype=q.dtype, device=q.device)
        for a in range(3):
            weight = weight * (f[:, a] if d[a] else 1 - f[:, a])
        index = ((i[:, 0] + d[0]) * ny + (i[:, 1] + d[1])) * nz + (i[:, 2] + d[2])
        value = value + weight * phi[index]
        slope = slope + weight[:, None] * grad[index]
    return torch.where(inside, value, torch.full_like(value, math.inf)), slope


def _grid_lookup(layer: Inner, points: np.ndarray) -> np.ndarray:
    return _lookup(torch.as_tensor(layer.phi), torch.as_tensor(layer.grad), torch.as_tensor(layer.lo), layer.spacing,
                   layer.dims, torch.as_tensor(points, dtype=DTYPE))[0].numpy()


# ------------------------------------------------------------------------------------------------------------------ flesh


@dataclass
class Flesh:
    vertices: np.ndarray  # (n, 3) rest lattice
    tets: np.ndarray  # (m, 4)
    mesh: simtets.TetMesh
    spacing: float
    rest_phi: np.ndarray  # (K, n) each inner surface's rest distance (inf outside its grid)
    attached: np.ndarray  # (n,) the inner surface a vertex slides on, −1 free


def build_flesh(body_vertices: np.ndarray, body_faces: np.ndarray, inner: Sequence[Inner],
                fat: Sequence[tuple[np.ndarray, np.ndarray]], target_tets: int = TARGET_TETS) -> Flesh:
    """The flesh lattice: Freudenthal tets of about `target_tets` over the skin's volume, every tet with a corner inside the skin
    and its centroid outside every inner surface; fat inside a fat surface (or everywhere without one), skin outside. Builds the
    inner surfaces' grids."""
    from anatomy.math.chamfer import signed_distance
    from anatomy.ops.repair import volume

    if target_tets < 100:
        raise ValueError("The flesh needs a budget of at least 100 tets.")
    solid = volume(body_vertices, body_faces)
    if not solid > 0:
        raise ValueError("The body mesh encloses no volume.")
    h = (6 * solid / target_tets) ** (1 / 3)
    lo = body_vertices.min(axis=0) - h
    cells = np.maximum(np.ceil((body_vertices.max(axis=0) + h - lo) / h).astype(np.int64), 1)
    X, T = simtets.grid_tets(lo, lo + cells * h, cells)
    for layer in inner:
        layer.make_grid(max(PAD_M, 2 * h))
    keep = (signed_distance(X, body_vertices, body_faces) < 0)[T].any(axis=1)
    centroids = X[T].mean(axis=1)
    for layer in inner:
        keep &= _grid_lookup(layer, centroids) >= 0
    if not keep.any():
        raise ValueError("No flesh lies between the skin and the inner layer at this tet budget.")
    T = T[keep]
    used, inverse = np.unique(T.reshape(-1), return_inverse=True)
    X, T = X[used], inverse.reshape(-1, 4).astype(np.int64)
    centroids = X[T].mean(axis=1)
    inside_fat = np.zeros(len(T), bool) if fat else np.ones(len(T), bool)
    for v, f in fat:
        inside_fat |= signed_distance(centroids, v, f) < 0
    mesh = simtets.plain(X, T, ["fat" if k else "skin" for k in inside_fat])
    rest = np.stack([_grid_lookup(layer, X) for layer in inner]) if inner else np.zeros((0, len(X)))
    attached = np.full(len(X), -1, np.int64)
    if len(inner):
        nearest = rest.argmin(axis=0)
        near = rest[nearest, np.arange(len(X))] < h
        attached[near] = nearest[near]
    return Flesh(X, mesh.tets, mesh, h, rest, attached)


# ------------------------------------------------------------------------------------------------------------------ solve


class Solver:
    """The flesh's quasi-static XPBD on `device` (torch float64)."""

    def __init__(self, flesh: Flesh, inner: Sequence[Inner], device: torch.device):
        self.flesh, self.inner, self.device = flesh, list(inner), device
        t = lambda a, dtype=DTYPE: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        mesh = flesh.mesh
        self.rest = t(flesh.vertices)
        self.tets = t(mesh.tets, torch.long)
        corners = mesh.vertices[mesh.tets]
        dm = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]], axis=2)
        volume = np.linalg.det(dm) / 6
        _, young, nu = xpbd.tet_materials(mesh)
        mu, lam = xpbd.lame(young, nu)
        self.dm_inv = t(np.linalg.inv(dm))
        self.alpha_d, self.alpha_h = t(1.0 / (mu * volume)), t(1.0 / (lam * volume))
        h = flesh.spacing
        self.w = 1.0 / (float(np.mean(mu)) * h)  # every flesh vertex is free; one weight balances the energies' scales
        self.alpha_t = 1.0 / (AREOLAR_PA / AREOLAR_M * h * h)
        self.colours = [t(c, torch.long) for c in xpbd.colour(mesh.tets)]
        self.attached = t(flesh.attached, torch.long)
        self.grids = [(t(s.phi), t(s.grad), t(s.lo), s.spacing, [int(d) for d in s.dims]) for s in self.inner]
        self.boxes = [t(s.box()) for s in self.inner]
        self.own = [torch.nonzero(self.attached == k).reshape(-1) for k in range(len(self.inner))]
        self.reset()
        # each vertex's rest distance read the way the solve reads it (0 outside a grid); contact never deeper than at rest
        rest = [self.distance(k, self.rest)[0] for k in range(len(self.inner))]
        self.rest_phi = torch.nan_to_num(torch.stack(rest), posinf=0.0) if rest else \
            torch.zeros((0, len(self.rest)), dtype=DTYPE, device=device)
        self.floor = torch.clamp(self.rest_phi, max=0.0)

    def reset(self) -> None:
        self.x = self.rest.clone()
        self.reference = self.rest.clone()  # each sliding vertex's anchor, in its surface's rest frame
        self.maps = torch.eye(4, dtype=DTYPE, device=self.device).repeat(len(self.inner), 1, 1)
        self.inverse = self.maps.clone()
        self.candidates: list[torch.Tensor] = []
        self.iterations = 0
        self.reset_lambdas()

    def set_maps(self, maps: np.ndarray) -> None:
        self.maps = torch.as_tensor(maps, dtype=DTYPE, device=self.device).reshape(-1, 4, 4)
        self.inverse = torch.linalg.inv(self.maps)

    def refresh(self) -> None:
        """Per inner surface the flesh vertices inside its posed grid box (its own sliding vertices left out)."""
        self.candidates = []
        for k, box in enumerate(self.boxes):
            corners = box @ self.maps[k, :3, :3].T + self.maps[k, :3, 3]
            lo, hi = corners.min(dim=0).values, corners.max(dim=0).values
            inside = ((self.x >= lo) & (self.x <= hi)).all(dim=1) & (self.attached != k)
            self.candidates.append(torch.nonzero(inside).reshape(-1))

    def distance(self, k: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World signed distance (first order through the map) and unit normal of surface k at world points x."""
        a_inv, c = self.inverse[k, :3, :3], self.maps[k, :3, 3]
        phi, grad = _lookup(*self.grids[k], (x - c) @ a_inv.T)
        g = grad @ a_inv
        length = torch.clamp(torch.linalg.norm(g, dim=1), min=1e-12)
        return phi / length, g / length[:, None]

    def reset_lambdas(self) -> None:
        self.lam_d = torch.zeros(len(self.tets), dtype=DTYPE, device=self.device)
        self.lam_h = torch.zeros_like(self.lam_d)
        self.lam_t = torch.zeros(len(self.rest), dtype=DTYPE, device=self.device)

    def _deformation(self, t: torch.Tensor, dm_inv: torch.Tensor) -> torch.Tensor:
        p = self.x[t]
        return torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], dim=2) @ dm_inv

    def _project(self, t: torch.Tensor, value: torch.Tensor, g: torch.Tensor, alpha: torch.Tensor, lam: torch.Tensor,
                 c: torch.Tensor, on: torch.Tensor) -> None:
        denom = self.w * (g * g).sum(dim=(1, 2)) + alpha
        dl = torch.where(on, (-value - alpha * lam[c]) / torch.clamp(denom, min=1e-300), 0.0)
        lam[c] = lam[c] + dl
        self.x[t.reshape(-1)] = (self.x[t] + self.w * dl[:, None, None] * g).reshape(-1, 3)

    def solve_tets(self) -> None:
        for c in self.colours:
            t, dm_inv = self.tets[c], self.dm_inv[c]
            f = self._deformation(t, dm_inv)
            u, _, vh = torch.linalg.svd(f)
            flip = torch.sign(torch.linalg.det(u @ vh))
            u = torch.cat([u[:, :, :2], u[:, :, 2:] * flip[:, None, None]], dim=2)
            d = f - u @ vh
            norm = torch.sqrt((d * d).sum(dim=(1, 2)))
            on = norm > 1e-12
            g = xpbd.Solver._gradient(d / torch.clamp(norm, min=1e-12)[:, None, None], dm_inv)
            self._project(t, norm, g, self.alpha_d[c], self.lam_d, c, on)
            f = self._deformation(t, dm_inv)
            c0, c1, c2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
            cof = torch.stack([torch.cross(c1, c2, dim=1), torch.cross(c2, c0, dim=1), torch.cross(c0, c1, dim=1)], dim=2)
            det = (c0 * cof[:, :, 0]).sum(dim=1)
            g = xpbd.Solver._gradient(cof, dm_inv)
            self._project(t, det - 1.0, g, self.alpha_h[c], self.lam_h, c, torch.ones_like(on))

    def solve_surfaces(self, x: torch.Tensor | None = None, sliding: bool | None = None) -> torch.Tensor:
        """The fascia (normal held, tangential friction with slip) and the contacts, in place on the flesh, or on `x`: other
        flesh positions (libuipc's, `sliding` true) or other points (the skin: contacts only, never deeper than 0). Returns the
        rows any of them moved."""
        sliding = x is None if sliding is None else sliding
        x = self.x if x is None else x
        moved = torch.zeros(len(x), dtype=torch.bool, device=self.device)
        for k in range(len(self.inner)):
            rows = self.own[k] if sliding else self.own[k][:0]
            if len(rows):
                dist, n = self.distance(k, x[rows])
                ok = torch.isfinite(dist)
                rows, dist, n = rows[ok], dist[ok], n[ok]
                p = x[rows] - (dist - self.rest_phi[k, rows])[:, None] * n
                m = self.maps[k]
                target = self.reference[rows] @ m[:3, :3].T + m[:3, 3]
                offset = p - target
                tangent = offset - (offset * n).sum(dim=1, keepdim=True) * n
                length = torch.linalg.norm(tangent, dim=1)
                slide = length > SLIP_M
                if bool(slide.any()):
                    anchor = target + tangent * (1 - SLIP_M / torch.clamp(length, min=1e-30))[:, None]
                    back = (anchor - m[:3, 3]) @ self.inverse[k, :3, :3].T
                    self.reference[rows[slide]] = back[slide]
                    tangent = torch.where(slide[:, None], tangent * (SLIP_M / torch.clamp(length, min=1e-30))[:, None], tangent)
                    length = torch.clamp(length, max=SLIP_M)
                dl = (-length - self.alpha_t * self.lam_t[rows]) / (self.w + self.alpha_t)
                self.lam_t[rows] = self.lam_t[rows] + dl
                x[rows] = p + self.w * dl[:, None] * tangent / torch.clamp(length, min=1e-30)[:, None]
                moved[rows] = True
            if sliding:
                rows = self.candidates[k] if self.candidates else torch.nonzero(self.attached != k).reshape(-1)
                floor = self.floor[k, rows]
            else:
                rows = torch.arange(len(x), device=self.device)
                floor = None
            if len(rows):
                dist, n = self.distance(k, x[rows])
                floor = torch.zeros_like(dist) if floor is None else floor
                hit = torch.isfinite(dist) & (dist < floor)
                if bool(hit.any()):
                    rows, depth, n = rows[hit], (floor - dist)[hit], n[hit]
                    x[rows] = x[rows] + depth[:, None] * n
                    moved[rows] = True
        return moved

    def relax(self, iterations: int) -> None:
        self.reset_lambdas()
        for i in range(iterations):
            if i % REFRESH == 0:
                self.refresh()
            before = self.x.clone()
            self.solve_tets()
            self.solve_surfaces()
            self.iterations += 1
            if float(torch.linalg.norm(self.x - before, dim=1).max()) < TOLERANCE_M:
                break


def _uipc_relax(solver: Solver, steps: Sequence[np.ndarray]) -> None:
    """The flesh in libuipc: stable Neo-Hookean (one modulus pair, the tissues' volume-weighted mean: libuipc takes one per
    geometry), IPC contact and friction, the fascia and the inner-layer contacts as soft position aims recomputed every frame
    from the solver's surfaces (CUDA)."""
    import tempfile

    from uipc import Animation, builtin, view
    from uipc.constitution import ElasticModuli, SoftPositionConstraint, StableNeoHookean
    from uipc.core import Engine, Scene, World
    from uipc.geometry import flip_inward_triangles, label_surface, label_triangle_orient, tetmesh

    mesh = solver.flesh.mesh
    rho, young, nu = xpbd.tet_materials(mesh)
    corners = mesh.vertices[mesh.tets]
    share = np.abs(np.linalg.det(np.stack([corners[:, i] - corners[:, 0] for i in (1, 2, 3)], axis=2)))
    world = World(Engine("cuda", tempfile.mkdtemp(prefix="aistudio-uipc-")))
    config = Scene.default_config()
    config["dt"] = UIPC_DT
    config["gravity"] = [[0.0], [0.0], [0.0]]
    config["contact"]["friction"]["enable"] = True
    scene = Scene(config)
    scene.contact_tabular().default_model(xpbd.FRICTION, UIPC_KAPPA)
    element = scene.contact_tabular().default_element()
    geometry = tetmesh(np.ascontiguousarray(mesh.vertices), np.ascontiguousarray(mesh.tets, np.int32))
    label_surface(geometry)
    label_triangle_orient(geometry)
    geometry = flip_inward_triangles(geometry)
    StableNeoHookean().apply_to(geometry, ElasticModuli.youngs_poisson(float(np.average(young, weights=share)),
                                                                       float(np.average(nu, weights=share))),
                                float(np.average(rho, weights=share)))
    SoftPositionConstraint().apply_to(geometry, UIPC_STRENGTH)
    element.apply_to(geometry)
    flesh_object = scene.objects().create("flesh")
    flesh_object.geometries().create(geometry)

    def animate(info: Animation.UpdateInfo) -> None:
        geo = info.geo_slots()[0].geometry()
        aim = torch.as_tensor(np.asarray(geo.positions().view()).reshape(-1, 3), dtype=DTYPE, device=solver.device)
        constrained = solver.solve_surfaces(aim, sliding=True).cpu().numpy()
        flags = view(geo.vertices().find(builtin.is_constrained))
        flags[:] = constrained.astype(flags.dtype).reshape(flags.shape)
        aims = view(geo.vertices().find(builtin.aim_position))
        aims[:] = aim.cpu().numpy().reshape(aims.shape)

    scene.animator().insert(flesh_object, animate)
    world.init(scene)
    geo_id = flesh_object.geometries().ids()[0]
    for maps in steps:
        solver.set_maps(maps)
        solver.reset_lambdas()
        solver.refresh()
        for _ in range(UIPC_FRAMES):
            world.advance()
            world.retrieve()
            solver.iterations += 1
        slot, _ = scene.geometries().find(geo_id)
        solver.x = torch.as_tensor(np.asarray(slot.geometry().positions().view()).reshape(-1, 3), dtype=DTYPE,
                                   device=solver.device)


def _engine_ready(engine: str) -> None:
    import importlib.util

    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}, not {engine!r}.")
    if engine == "uipc":
        if importlib.util.find_spec("uipc") is None:
            raise RuntimeError("The uipc engine needs pyuipc (libuipc), which is not installed. Use engine 'xpbd'.")
        if not torch.cuda.is_available():
            raise RuntimeError("The uipc engine runs on CUDA only and this worker has no CUDA device. Use engine 'xpbd'.")


# --------------------------------------------------------------------------------------------------------------- simulate


@dataclass
class Model:
    rig: Any
    skeleton: dict[str, Any]
    inner: list[Inner]
    flesh: Flesh
    solver: Solver
    ns: dict[str, Any]


_CACHE: dict[tuple, Model] = {}


def _carrier(bone: str, skeleton: Mapping[str, Any], index: Mapping[str, int], G: np.ndarray) -> np.ndarray:
    """A bone's world-from-bind transform: its joint's when that is a skin joint, else its nearest such ancestor's."""
    bones, joints = skeleton.get("bones") or {}, skeleton.get("joints") or {}
    for _ in range(len(bones) + 1):
        jid = (bones.get(bone) or {}).get("joint")
        if not jid:
            return np.eye(4)
        if jid in index:
            return G[index[jid]]
        bone = (joints.get(jid) or {}).get("parent")
    raise ValueError("skeleton.json's bone tree has a cycle.")


def load(body: str | Path, skeleton: str | Path, layers: str | Path, device: torch.device,
         target_tets: int = TARGET_TETS) -> Model:
    """The rig, skeleton, inner layer, flesh lattice and solver of a set of input files (kept for the next pose)."""
    import json

    from anatomy import gltf_rig

    paths = [Path(p) for p in (body, skeleton, layers)]
    key = (*[(str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for p in paths], int(target_tets), str(device))
    if key not in _CACHE:
        _CACHE.clear()
        rig = gltf_rig.read_rig(paths[0])
        record = json.loads(paths[1].read_text())
        inner, fat = read_layers(paths[2], record)
        flesh = build_flesh(np.asarray(rig.positions, np.float64), np.asarray(rig.faces, np.int64), inner, fat, target_tets)
        _CACHE[key] = Model(rig, record, inner, flesh, Solver(flesh, inner, device), {})
    return _CACHE[key]


def simulate(body: str | Path, skeleton: str | Path, layers: str | Path, pose: Mapping[str, Mapping[str, float]],
             engine: str = "xpbd", *, device: torch.device | str | None = None, target_tets: int = TARGET_TETS,
             iterations: int = ITERATIONS) -> tuple[np.ndarray, dict[str, Any]]:
    """The skin of body.glb in `pose` ({joint: {dof: degrees}} from the bind pose), its flesh solved over the inner layer
    (module docstring). Returns the posed skin vertices (n, 3) metres and { maxPenetrationMm, iterations, seconds, volumeChange,
    steps, tets }."""
    from scipy.spatial import cKDTree

    from anatomy.math.chamfer import signed_distance
    from anatomy.ops.repair import volume
    from anatomy.plan import correctives as corr
    from anatomy.tets import embed

    started = time.perf_counter()
    _engine_ready(engine)
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")
    if device is None:
        from anatomy.gpu.device import device as default_device

        device = default_device()
    device = torch.device(device)
    model = load(body, skeleton, layers, device, target_tets)
    rig, record, inner, flesh, solver = model.rig, model.skeleton, model.inner, model.flesh, model.solver
    solver.reset()

    # the pose as the correctives turn it: each named DOF (any range) from the bind pose
    def ns():
        if "ns" not in model.ns:
            from anatomy.plan.resolve import resolve
            from anatomy.plan.schema import load_plan

            model.ns["ns"] = resolve(load_plan(record.get("plan") or "human"), record.get("dials") or {},
                                     int(record.get("seed") or 0)).ns
        return model.ns["ns"]

    wide = {j: {d: [-360.0, 360.0] for d in dofs} for j, dofs in pose.items()}
    dofs = [d for d in corr.joint_dofs(rig, record, wide, ns) if d.dof in (pose.get(d.joint) or {})]
    named = {(d.joint, d.dof) for d in dofs}
    missing = sorted(f"{j}.{d}" for j, ds in pose.items() for d in ds if (j, d) not in named)
    if missing:
        raise ValueError(f"The pose turns {', '.join(missing)}, which no skin joint of body.glb has as a rotation DOF.")
    angles = np.array([float(pose[d.joint][d.dof]) for d in dofs])
    count = max(1, int(math.ceil(float(np.abs(angles).max(initial=0.0)) / STEP_DEG)))
    index = {name: i for i, name in enumerate(rig.names)}
    bone_ids = sorted({b for layer in inner for b in ([layer.bone] if layer.kind == "bone" else list(layer.ends))})
    steps = []
    for s in range(count + 1):
        G = corr.transforms(rig, dofs, angles * (s / count))
        bones = {b: _carrier(b, record, index, G) for b in bone_ids}
        maps = np.stack([layer.transform(bones) for layer in inner]) if inner else np.zeros((0, 4, 4))
        steps.append((G, maps))

    if engine == "uipc":
        _uipc_relax(solver, [maps for _, maps in steps[1:]])
    else:
        positions = np.asarray(rig.positions, np.float64)
        nearest = cKDTree(positions).query(flesh.vertices)[1]
        joints = torch.as_tensor(np.asarray(rig.joints, np.int64)[nearest], device=device)
        weights = np.asarray(rig.weights, np.float64)[nearest]
        weights = torch.as_tensor(weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-30), dtype=DTYPE, device=device)
        previous = solver.rest
        for G, maps in steps[1:]:
            m = torch.as_tensor(G, dtype=DTYPE, device=device)[joints]
            warm = (weights[..., None] * (torch.einsum("nkab,nb->nka", m[..., :3, :3], solver.rest) + m[..., :3, 3])).sum(1)
            solver.x = solver.x + (warm - previous)
            previous = warm
            solver.set_maps(maps)
            solver.relax(iterations)

    # the skin follows the flesh's displacement; where no flesh reaches it blends to skinning; then it stays outside
    vertices, faces = np.asarray(rig.positions, np.float64), np.asarray(rig.faces, np.int64)
    tet, bary, _, distance = embed(vertices, flesh.vertices, flesh.tets)
    corners = solver.tets[torch.as_tensor(tet, device=device)]
    shift = (torch.as_tensor(bary, dtype=DTYPE, device=device)[:, :, None] * (solver.x - solver.rest)[corners]).sum(dim=1)
    skinned = torch.as_tensor(corr.skin(rig, steps[-1][0])[0], dtype=DTYPE, device=device)
    beta = torch.as_tensor(np.clip(distance / flesh.spacing - REACH, 0.0, 1.0), dtype=DTYPE, device=device)[:, None]
    out = (1 - beta) * (torch.as_tensor(vertices, dtype=DTYPE, device=device) + shift) + beta * skinned
    for _ in range(2):
        solver.solve_surfaces(out)
    posed = out.cpu().numpy()

    # measured on the exact posed meshes: how deep the skin lies inside any inner surface beyond its bind depth
    deepest = 0.0
    maps = steps[-1][1]
    for k, layer in enumerate(inner):
        moved = layer.vertices @ maps[k, :3, :3].T + maps[k, :3, 3]
        lo, hi = moved.min(axis=0), moved.max(axis=0)
        rows = np.flatnonzero(((posed >= lo) & (posed <= hi)).all(axis=1))
        if not len(rows):
            continue
        now = signed_distance(posed[rows], moved, layer.faces)
        rest = signed_distance(vertices[rows], layer.vertices, layer.faces)
        deepest = max(deepest, float(np.max(np.clip(-now, 0.0, None) - np.clip(-rest, 0.0, None), initial=0.0)))
    metrics = {
        "maxPenetrationMm": deepest * 1000.0,
        "iterations": int(solver.iterations),
        "seconds": time.perf_counter() - started,
        "volumeChange": volume(posed, faces) / volume(vertices, faces) - 1.0,
        "steps": count,
        "tets": int(len(flesh.tets)),
    }
    return posed, metrics
