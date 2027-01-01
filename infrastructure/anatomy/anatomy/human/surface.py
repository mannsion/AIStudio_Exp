"""S3, the body's surface: the skin as the equilibrium of a tensioned membrane on a fat layer over the deep fascia.

Earlier generations made the skin an offset of the tissue, which copied every muscle edge (lumps), or smoothed it, which erased
everything alike (blobs). Here nothing is filtered. The skin takes the fat thickness it is given (`t`, an input: skin shape does
not predict it) and then finds its own equilibrium over the fascia:

    E(x) = 1/2 sum A_i k_i |x_i - y_i|^2  +  T/2 integral |grad x|^2  +  B/2 integral |lap x|^2  -  sum A_i f_i . x_i

- y_i = p_i + (t_i + h_i) n_i: the fascia point p_i held out by its fat and skin along the fascia's normal;
- k_i = mu_fat / max(t_i, t_floor): a soft layer of shear modulus mu and thickness t held between fascia and skin; thin fat holds
  hard, thick fat lets the skin find its own way;
- T: the skin's tension (epidermal modulus x thickness x in-vivo prestrain), B: its bending stiffness from dermal thickness cubed;
- f_i: the weight of the fat column under the skin.

Its Euler-Lagrange equation is (A k - T lap + B lap^2) x = A (k y + f), one sparse solve per axis: a screened Poisson problem whose
screening length sqrt(T/k) is what decides relief. Short muscle edges under thick fat vanish, long forms stay, a bone under thin
fat shows, all from one equation and measured constants. Contact keeps the skin outside the fascia by its cover.

Units: millimetres and newtons. Everything runs on the GPU when there is one. Mechanics constants are measured where marked in
docs/peak-human.md; tether stiffness and profile are calibration values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
import torch


@dataclass(frozen=True)
class Mechanics:
    mu_fat: float = 1.0e-3         # N/mm^2: fat's static shear modulus (adipose E about 3 kPa, nearly incompressible); elastography's 3 kPa is at 90 Hz
    tension: float = 0.02          # N/mm: 4 MPa epidermis x 0.08 mm x 6 % prestrain
    bend_modulus: float = 0.035    # N/mm^2: dermis, optical coherence elastography 27-52 kPa
    poisson: float = 0.48
    fat_density: float = 0.9e-6    # kg/mm^3
    gravity: float = 9.81          # N/kg
    t_floor: float = 3.5           # mm: the least layer a stiffness counts (the superficial fat and the dermis over any muscle)
    contact_rounds: int = 2
    mound_hold: float = 10.0       # how much harder a ligament-framed mound holds its height than free fat (calibration)
    contact_gain: float = 6.0      # stiffness added at a vertex in contact, times its own
    contact_patch_mm: float = 8.0  # a contact spreads over this much skin, as a thumb's press does


@dataclass
class Layer:
    """The fascia as a mesh with what lies on it: every array per vertex, mm."""
    vertices: np.ndarray           # (n, 3) on the fascia
    faces: np.ndarray              # (m, 3)
    normals: np.ndarray            # (n, 3) unit, outward
    fat: np.ndarray                # (n,) fat thickness
    skin: np.ndarray               # (n,) skin thickness
    hold: np.ndarray | None = None  # (n,) >= 1: how much harder a tether holds the skin
    pinch: np.ndarray | None = None  # (n,) in [0, 1]: the share of the fat a tether keeps
    mound: np.ndarray | None = None  # (n,) mm: gland and fat a ligament frame holds (the breast): it stands, the skin does not flatten it


@dataclass
class Result:
    vertices: np.ndarray
    faces: np.ndarray
    numbers: dict[str, float] = field(default_factory=dict)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def edges_of(faces: np.ndarray) -> np.ndarray:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = torch.linalg.cross(b - a, c - a)
    out = torch.zeros_like(vertices)
    for k in range(3):
        out.index_add_(0, faces[:, k], n)
    return torch.nn.functional.normalize(out, dim=1, eps=1e-12)


def umbrella(values: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """The mean of each vertex's neighbours."""
    total = torch.zeros_like(values)
    count = torch.zeros(values.shape[0], dtype=values.dtype, device=values.device)
    total.index_add_(0, edges[:, 0], values[edges[:, 1]])
    total.index_add_(0, edges[:, 1], values[edges[:, 0]])
    count.index_add_(0, edges[:, 0], torch.ones(len(edges), dtype=values.dtype, device=values.device))
    count.index_add_(0, edges[:, 1], torch.ones(len(edges), dtype=values.dtype, device=values.device))
    return total / count.clamp_min(1).reshape(-1, *([1] * (values.dim() - 1)))


def cot_operators(vertices: np.ndarray, faces: np.ndarray) -> tuple[sp.csc_matrix, np.ndarray]:
    """The positive semidefinite cotangent stiffness (cotangents clamped at zero, so slivers cannot make it indefinite) and the
    lumped vertex areas."""
    v, f = vertices, faces
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    ab, bc, ca = b - a, c - b, a - c
    area2 = np.linalg.norm(np.cross(ab, -ca), axis=1).clip(1e-9)
    cot_a = (np.einsum("ij,ij->i", ab, -ca) / area2).clip(0.0, 20.0)
    cot_b = (np.einsum("ij,ij->i", bc, -ab) / area2).clip(0.0, 20.0)
    cot_c = (np.einsum("ij,ij->i", ca, -bc) / area2).clip(0.0, 20.0)
    i = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    w = 0.5 * np.concatenate([cot_a, cot_b, cot_c])
    n = len(v)
    upper = sp.coo_matrix((w, (i, j)), shape=(n, n)).tocsc()
    weights = upper + upper.T
    stiffness = sp.diags(np.asarray(weights.sum(axis=1)).ravel()) - weights
    areas = np.zeros(n)
    np.add.at(areas, f.ravel(), np.repeat(area2 / 6.0, 3))
    return stiffness.tocsc(), areas.clip(0.25)  # mm^2: a sliver must not make an inverse-area term blow up


def _factor(matrix: sp.csc_matrix) -> Callable[[np.ndarray], np.ndarray]:
    """A sparse Cholesky factor in double precision (a thin-plate system at body scale loses definiteness in single), answering
    `solve(rhs)` for an (n,) or (n, k) array on the GPU when there is one."""
    from cholespy import CholeskySolverD, MatrixType

    coo = matrix.tocoo()
    device = _device()
    solver = CholeskySolverD(matrix.shape[0], torch.as_tensor(coo.row, dtype=torch.int32, device=device),
                             torch.as_tensor(coo.col, dtype=torch.int32, device=device),
                             torch.as_tensor(coo.data, dtype=torch.float64, device=device), MatrixType.COO)

    def solve(rhs: np.ndarray) -> np.ndarray:
        b = torch.as_tensor(rhs, dtype=torch.float64, device=device)
        out = torch.zeros_like(b)
        solver.solve(b, out)
        return out.cpu().numpy()

    return solve


def faired(vertices: np.ndarray, faces: np.ndarray, length_mm: float) -> np.ndarray:
    """The fascia as a taut sheet: variation shorter than `length_mm` screened out by a thin-plate solve, (A + l^4 L A^-1 L) x' = A x.
    The deep fascia bridges every crease between muscle bellies; this is that bridge. Long forms do not move."""
    L, A = cot_operators(vertices, faces)
    plate = (sp.diags(A) + length_mm ** 4 * (L @ sp.diags(1.0 / A) @ L)).tocsc()
    return _factor(plate)(A[:, None] * vertices)


def smooth_normals(vertices: np.ndarray, faces: np.ndarray, length_mm: float) -> np.ndarray:
    """Normals screened over `length_mm`: the direction fat is held out along turns slowly, so a thick layer over a concave form does
    not cross itself."""
    device = _device()
    n = vertex_normals(torch.as_tensor(vertices, dtype=torch.float32, device=device), torch.as_tensor(faces.astype(np.int64), device=device))
    L, A = cot_operators(vertices, faces)
    out = torch.as_tensor(_factor((sp.diags(A) + length_mm ** 2 * L).tocsc())(A[:, None] * n.double().cpu().numpy()), dtype=torch.float32, device=device)
    # where the surface is thinner than the length (a finger) the screened normals cancel: there the local normal leads. Local, not the vertex's
    # own: a mesh normal carries the grid's noise, and held out over a centimetre of fat that noise is a crumpled skin
    strength = out.norm(dim=1, keepdim=True).clamp(0.0, 1.0)
    local = torch.as_tensor(_factor((sp.diags(A) + min(length_mm, 5.0) ** 2 * L).tocsc())(A[:, None] * n.double().cpu().numpy()), dtype=torch.float32, device=device)
    mixed = out + (1.0 - strength) * local
    return torch.nn.functional.normalize(mixed, dim=1, eps=1e-9).cpu().numpy().astype(np.float64)


def solve_skin(layer: Layer, mech: Mechanics = Mechanics(), *, inside: Callable[[np.ndarray], np.ndarray] | None = None,
               operators: tuple[sp.csc_matrix, np.ndarray] | None = None,
               step: Callable[[str, float, float], None] = lambda name, done, total: None) -> Result:
    """The skin's equilibrium over `layer`. `inside(points)` is the fascia's signed distance at world points (negative inside);
    with it the skin is held outside the fascia by its own thickness. `operators` are the fascia's own cotangent stiffness and vertex
    areas (a steep thickness must not distort the membrane's measure)."""
    V, N = layer.vertices.astype(np.float64), layer.normals.astype(np.float64)
    t, h = layer.fat.astype(np.float64), layer.skin.astype(np.float64)
    keep = np.ones_like(t) if layer.pinch is None else layer.pinch.astype(np.float64)
    hold = np.ones_like(t) if layer.hold is None else layer.hold.astype(np.float64)
    t = t * keep
    mound = np.zeros_like(t) if layer.mound is None else layer.mound.astype(np.float64)
    y = V + N * (t + mound + h)[:, None]
    step("operators", 0, 1)
    L, A = operators if operators is not None else cot_operators(V, layer.faces)
    k = mech.mu_fat / np.maximum(t, mech.t_floor) * hold * (1.0 + mech.mound_hold * (mound / max(float(mound.max()), 1.0)) ** 2)
    weight = np.array([0.0, -mech.gravity * mech.fat_density, 0.0])[None, :] * (t + mound)[:, None]  # N/mm^2 of tissue column
    plate = mech.bend_modulus * h ** 3 / (12.0 * (1.0 - mech.poisson ** 2))
    Ainv = sp.diags(1.0 / A)
    D = sp.diags(np.sqrt(plate.clip(0.0)))
    bending = (D @ L @ Ainv @ L @ D).tocsc()
    membrane = (mech.tension * L + bending).tocsc()
    numbers: dict[str, float] = {"vertices": float(len(V)), "screen_mm_median": float(np.median(np.sqrt(mech.tension / k)))}
    x = y
    extra = np.zeros_like(k)
    target = y.copy()
    for round_ in range(mech.contact_rounds + 1):
        step("solve", round_, mech.contact_rounds + 1)
        K = k + extra
        system = (sp.diags(A * K) + membrane).tocsc()
        x = _factor(system)(A[:, None] * (K[:, None] * target + weight))
        if inside is None or round_ == mech.contact_rounds:
            break
        distance = inside(x)
        # contact stops the skin going through the fascia; it does not press it onto every bump
        short = 0.5 * h - distance
        active = short > 0.05
        numbers[f"contact_{round_}"] = float(active.sum())
        if not active.any():
            break
        # spread over a small patch: a contact with an edge in its stiffness creases the skin along that edge, and voxel-rough contact reads as crumple
        patch = _factor((sp.diags(A) + mech.contact_patch_mm ** 2 * L).tocsc())
        share = patch(A * active.astype(np.float64)).clip(0.0, 1.0)
        lift = patch(A * short.clip(0.0)) / share.clip(1e-3)
        target = (1.0 - share)[:, None] * target + share[:, None] * (x + N * lift[:, None])
        extra = np.maximum(extra, mech.contact_gain * k * share)
    moved = np.linalg.norm(x - y, axis=1)
    numbers.update({"moved_mm_mean": float(moved.mean()), "moved_mm_p99": float(np.percentile(moved, 99))})
    return Result(x, layer.faces, numbers)
