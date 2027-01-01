"""Fine zones: the parts of a body too small for the whole-body grid (hands, feet, head, pelvis) grown by the same steps at their own
resolution. A zone is a box and a mesh of the skin inside it; `compose.py` joins the zones and the body into one surface.

`local_body` is those steps for a box: bones, then the muscles packed to their volumes, then any extra solids, closed into a fascia, faired,
and the skin's equilibrium on it. Everything a zone varies is an argument; nothing here knows hands from heads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from anatomy.human import core as C, surface as S
from anatomy.plan import field as F


@dataclass
class ZoneMesh:
    """The skin in a box. `blend_mm`: how far inside the box's faces the zone hands over to the body; `open_faces` lists the box faces the
    surface may leave through (the rest of the zone must be closed), e.g. a hand leaves at the wrist."""
    name: str
    lo: np.ndarray
    hi: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    blend_mm: float = 20.0
    numbers: dict[str, float] = field(default_factory=dict)
    extras: dict[str, np.ndarray] = field(default_factory=dict)  # what later stages need of this zone (the head's chart and eyes, for hair)
    marks: dict[str, np.ndarray] = field(default_factory=dict)  # 0..1 per vertex: which tissue this skin is here (the lips' vermilion, the iris), for the colour maps


def local_grid(center: Sequence[float], half: Sequence[float], h: float) -> C.Grid:
    c, s = np.asarray(center, float), np.asarray(half, float)
    lo = np.floor((c - s) / h) * h
    n = tuple((np.ceil((c + s - lo) / h) + 1).astype(int).tolist())
    return C.Grid(lo, n, h, torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def mesh_of(field_values: torch.Tensor, grid: C.Grid) -> tuple[np.ndarray, np.ndarray]:
    from skimage.measure import marching_cubes

    V, Fc, _, _ = marching_cubes(field_values.detach().cpu().numpy().astype(np.float32), 0.0, spacing=(grid.h,) * 3, allow_degenerate=False)
    return (V + grid.lo).astype(np.float64), Fc.astype(np.int64)


def fascia_field(grid: C.Grid, bones: Mapping[str, F.Node], muscles: Mapping[str, Any], targets_mm3: Mapping[str, float], extras: Sequence[F.Node] = (), *,
                 closing_mm: float = 3.0, pack_pad_mm: float = 14.0, taper_mm: float = 6.0, sigma_voxels: float = 1.0, iterations: int = 24) -> tuple[torch.Tensor, dict[str, float]]:
    """The signed distance to the deep fascia of what lies in the box."""
    bone = C.bone_field(grid, bones)
    numbers: dict[str, float] = {"bone_cm3": float((bone < 0).sum()) * grid.h ** 3 / 1e3}
    inside = bone < 0
    if muscles:
        packed = C.pack(grid, muscles, targets_mm3, bone < 0, pad=pack_pad_mm, iterations=iterations, taper_mm=taper_mm)
        inside = inside | (packed.label >= 0)
        numbers.update({f"muscle_{k}": v for k, v in packed.report.numbers.items()})
    for node in extras:
        got = C.sampled(grid, node, 3.0)
        if got is not None:
            inside[got[0]] |= got[1] < 0
    return C.signed_distance(grid, C.closed_envelope(grid, inside, closing_mm), sigma_voxels), numbers


def skin_over(grid: C.Grid, E: torch.Tensor, *, fair_mm: float, normal_mm: float, fat: Callable[[np.ndarray], np.ndarray], skin: Callable[[np.ndarray], np.ndarray],
              mech: S.Mechanics, hold: Callable[[np.ndarray], np.ndarray] | None = None, pinch: Callable[[np.ndarray], np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, S.Result]:
    """The skin's equilibrium over a fascia field: `fat(V)`, `skin(V)` are thickness in mm per vertex, `hold`, `pinch` the tethers."""
    V, Fc = mesh_of(E, grid)
    if fair_mm > 0:
        V = S.faired(V, Fc, fair_mm)
    normals = S.smooth_normals(V, Fc, normal_mm)
    layer = S.Layer(V, Fc, normals, fat(V), skin(V), None if hold is None else hold(V), None if pinch is None else pinch(V))
    result = S.solve_skin(layer, mech)
    return result.vertices, Fc, result
