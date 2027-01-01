"""One skin from the body and its fine zones: each becomes a signed distance near its own surface, the zones blend in across their box
edges, and a single surface is extracted from the result, block by block near the surface only, so no seam is ever stitched and the mesh is one
manifold by construction. The extraction grid is one tensor grid, its planes closer together across the zones' boxes: every plane runs through the
whole volume, so there is no hanging node where resolutions meet and nothing to crack."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from os import cpu_count
from typing import Callable, Sequence

import numpy as np
import torch

from anatomy.human.core import Grid
from anatomy.human.zones import ZoneMesh

BLOCK = 48


AREOLA_RADIUS_MM = 19.0
AREOLA_RISE_MM = 0.8
MONTGOMERY_GLANDS = 11
GLAND_RISE_MM = 0.35
GLAND_MM = 1.3


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Field:
    """Signed distance on a grid (mm, negative inside); values far from the surface are clamped to the band."""
    lo: np.ndarray
    h: float
    values: torch.Tensor
    near: torch.Tensor

    def at(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lo = torch.as_tensor(self.lo, dtype=points.dtype, device=points.device)
        top = torch.tensor(self.values.shape, dtype=points.dtype, device=points.device) - 1
        g = ((points - lo) / self.h / top * 2 - 1).flip(-1)[None, None, None]
        v = torch.nn.functional.grid_sample(self.values[None, None], g, align_corners=True, padding_mode="border")[0, 0, 0, 0]
        return v, g[0, 0, 0]


def _capped(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with each open boundary closed by a fan to its centre, since inside and outside mean nothing for an open surface."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    code = directed[:, 0] * (len(vertices) + 1) + directed[:, 1]
    twin = directed[:, 1] * (len(vertices) + 1) + directed[:, 0]
    open_edges = directed[~np.isin(code, twin)]
    if not len(open_edges):
        return vertices, faces
    graph = coo_matrix((np.ones(len(open_edges)), (open_edges[:, 0], open_edges[:, 1])), shape=(len(vertices), len(vertices)))
    _, label = connected_components(graph, directed=False)
    group = label[open_edges[:, 0]]
    centers: list[np.ndarray] = []
    fans: list[np.ndarray] = []
    for k, g in enumerate(np.unique(group)):
        loop = open_edges[group == g]
        centers.append(vertices[np.unique(loop)].mean(axis=0))
        fans.append(np.column_stack([loop[:, 1], loop[:, 0], np.full(len(loop), len(vertices) + k)]))
    return np.concatenate([vertices, np.array(centers)]), np.concatenate([faces, *fans])


def _inside(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which points the surface encloses, by its generalized winding number: it holds where normals and rays fail, on a skin that crosses itself."""
    import igl

    if not len(points):
        return np.zeros(0, dtype=bool)
    return np.asarray(igl.fast_winding_number(vertices.astype(np.float64), faces.astype(np.int64), points.astype(np.float64))).ravel() >= 0.5


def _on_surface(vertices: np.ndarray, faces: np.ndarray, h: float) -> np.ndarray:
    """Points over every triangle no further apart than a voxel."""
    tri = vertices[faces]
    longest = np.maximum.reduce([np.linalg.norm(tri[:, a] - tri[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))])
    steps = np.ceil(longest / h).astype(np.int64).clip(1, 256)
    out = [vertices, tri.mean(axis=1)]
    for s in np.unique(steps[steps > 1]):
        ij = np.array([(i, j) for i in range(s + 1) for j in range(s + 1 - i)], dtype=np.float64) / s
        weights = np.column_stack([ij, 1.0 - ij.sum(axis=1)])
        out.append(np.einsum("wk,tkd->twd", weights, tri[steps == s]).reshape(-1, 3))
    return np.concatenate(out)


def field_of(vertices: np.ndarray, faces: np.ndarray, lo: np.ndarray, hi: np.ndarray, h: float, band_mm: float) -> Field:
    """The mesh's signed distance clamped to `band_mm`. Exact within a thin shell of the surface; beyond it each connected piece of the grid
    is wholly on one side, so one winding query decides it and nothing can cross zero away from the surface."""
    import open3d as o3d
    from scipy import ndimage

    from anatomy.plan.fascia import edt_3d_gpu_tensors

    device = _device()
    lo_ = np.floor(np.asarray(lo, float) / h) * h
    n = tuple((np.ceil((np.asarray(hi, float) - lo_) / h) + 1).astype(int).tolist())
    closed_v, closed_f = _capped(vertices.astype(np.float64), faces.astype(np.int64))
    index = np.round((_on_surface(closed_v, closed_f, h) - lo_) / h).astype(np.int64)
    index = torch.as_tensor(index[np.all((index >= 0) & (index < np.array(n)), axis=1)], device=device)
    occupied = torch.zeros(n, dtype=torch.bool, device=device)
    occupied[index[:, 0], index[:, 1], index[:, 2]] = True
    apart = edt_3d_gpu_tensors(~occupied, sampling=h)
    shell = apart <= 2.5 * h
    where = torch.nonzero(shell)
    origin = torch.as_tensor(lo_, dtype=torch.float32, device=device)
    points = (where.float() * h + origin).cpu().numpy().astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    closest = scene.compute_closest_points(o3d.core.Tensor(points))["points"].numpy()
    distance = np.linalg.norm(points - closest, axis=1)
    sign = np.where(_inside(closed_v, closed_f, points), -1.0, 1.0)
    # one query per connected piece of what lies beyond the shell
    labels, _ = ndimage.label(~shell.cpu().numpy())
    pieces, first = np.unique(labels, return_index=True)
    picked = np.column_stack(np.unravel_index(first[pieces > 0], labels.shape)).astype(np.float64) * h + lo_
    side = np.ones(int(pieces.max()) + 1, dtype=np.float32)
    side[pieces[pieces > 0]] = np.where(_inside(closed_v, closed_f, picked), -1.0, 1.0)
    side_of = torch.as_tensor(side[labels], dtype=torch.float32, device=device)
    values = apart.clamp_max(float(band_mm)) * side_of
    values[where[:, 0], where[:, 1], where[:, 2]] = torch.as_tensor(sign * distance, dtype=torch.float32, device=device).clamp(-float(band_mm), float(band_mm))
    return Field(lo_, h, values, apart <= band_mm)


def _exits(vertices: np.ndarray, faces: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where a zone's skin leaves it: each open boundary loop as a plane (a point and the normal pointing into the zone). A hand's box is square to the
    world and its wrist is not, so the hand-over follows the skin's own end."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    code = directed[:, 0] * (len(vertices) + 1) + directed[:, 1]
    twin = directed[:, 1] * (len(vertices) + 1) + directed[:, 0]
    open_edges = directed[~np.isin(code, twin)]
    if not len(open_edges):
        return []
    graph = coo_matrix((np.ones(len(open_edges)), (open_edges[:, 0], open_edges[:, 1])), shape=(len(vertices), len(vertices)))
    _, label = connected_components(graph, directed=False)
    group = label[open_edges[:, 0]]
    centre = vertices[np.unique(faces)].mean(axis=0)
    planes: list[tuple[np.ndarray, np.ndarray]] = []
    groups = np.unique(group)
    largest = max(len(np.unique(open_edges[group == g])) for g in groups)
    for g in groups:
        loop = vertices[np.unique(open_edges[group == g])]
        if len(loop) < 24 or len(loop) < 0.5 * largest:
            continue  # a few stray edges or a small hole in the sole, not the skin's end: `_capped` closes those, and handing over across one would fade the whole zone out
        c = loop.mean(axis=0)
        _, _, axes = np.linalg.svd(loop - c, full_matrices=False)
        n = axes[-1]
        if (centre - c) @ n < 0.0:
            n = -n
        planes.append((c, n))
    return planes


def _box_share(points: torch.Tensor, lo: np.ndarray, hi: np.ndarray, blend_mm: float, exits: Sequence[tuple[np.ndarray, np.ndarray]] = ()) -> torch.Tensor:
    """1 inside a zone, falling to 0 across the planes where its skin leaves it, and outside its box only in the air around it: the fade starts past the box's faces,
    so a body wider than the zone leaves no strip of itself along them."""
    pad = blend_mm + 12.0 if len(exits) else 0.0  # a zone closed at its box's faces hands over inside them
    l = torch.as_tensor(np.asarray(lo, float) - pad, dtype=points.dtype, device=points.device)
    u = torch.as_tensor(np.asarray(hi, float) + pad, dtype=points.dtype, device=points.device)
    d = torch.minimum(points - l, u - points).min(dim=1).values
    for c, n in exits:
        C_, N_ = torch.as_tensor(c, dtype=points.dtype, device=points.device), torch.as_tensor(n, dtype=points.dtype, device=points.device)
        # the zone's own surface stops `margin` short of the plane's fit, so the hand-over starts a little inside it
        d = torch.minimum(d, ((points - C_) * N_).sum(dim=1) - 4.0)
    x = (d / max(blend_mm, 1e-3)).clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _largest_piece(faces: np.ndarray, vertex_count: int) -> tuple[np.ndarray, int, int]:
    """The faces of the biggest connected piece, and how many pieces and faces were left out."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(vertex_count, vertex_count))
    _, label = connected_components(graph, directed=False)
    of_face = label[faces[:, 0]]
    sizes = np.bincount(of_face)
    best = int(sizes.argmax())
    return faces[of_face == best], int((sizes > 0).sum()) - 1, int(len(faces) - sizes[best])


def _ticks(lo: float, hi: float, coarse: float, spans: Sequence[tuple[float, float]], fine: float) -> np.ndarray:
    """The planes of one axis from lo to hi: `coarse` apart, `fine` apart inside any span. Each span's planes are multiples of `fine`, so a body's
    grid does not depend on where its zones happen to start."""
    merged: list[list[float]] = []
    for a, b in sorted((max(a, lo), min(b, hi)) for a, b in spans):
        if a >= b:
            continue
        a, b = np.floor(a / fine) * fine, np.ceil(b / fine) * fine
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out: list[np.ndarray] = []
    at = lo
    for a, b in merged:
        if a > at:
            out.append(np.arange(at, a, coarse))
        out.append(np.arange(a, b, fine))
        at = b
    if at < hi:
        out.append(np.arange(at, hi, coarse))
    out.append(np.array([hi]))
    ticks = np.concatenate(out)
    # no sliver between a coarse run and the fine run it meets
    keep = np.concatenate([[True], np.diff(ticks) > 0.25 * fine])
    return ticks[keep]


def nipple_solids(place: np.ndarray, normal: np.ndarray, seed: int = 0) -> list[Callable[[torch.Tensor], tuple[torch.Tensor, float | None]]]:
    """A nipple on its areola, as fields added to the skin. The areola lies on the breast as a very shallow swell with Montgomery's glands round it, so it is a height over the skin, never a solid: a breast curves away faster
    than any disc. The nipple is a short round column melted into it. Sizes from clinical series (nipple about 9 mm across and 6 high, areola about 38, ten or so glands), rounded."""
    n = normal / max(np.linalg.norm(normal), 1e-9)
    side = np.cross(n, np.array([0.0, 1.0, 0.0]))
    side /= max(np.linalg.norm(side), 1e-9)
    up = np.cross(side, n)
    rng = np.random.default_rng(seed + 77)
    angles = rng.uniform(0.0, 2.0 * math.pi, MONTGOMERY_GLANDS)
    radii = rng.uniform(0.62 * AREOLA_RADIUS_MM, 0.92 * AREOLA_RADIUS_MM, MONTGOMERY_GLANDS)

    def frame(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = torch.as_tensor(place, dtype=points.dtype, device=points.device)
        u = torch.as_tensor(n, dtype=points.dtype, device=points.device)
        d = points - c
        along = (d * u).sum(dim=1)
        return along, (d - along[:, None] * u).norm(dim=1), d

    def areola(points: torch.Tensor) -> tuple[torch.Tensor, None]:
        along, radial, d = frame(points)
        t = ((AREOLA_RADIUS_MM + 3.0 - radial) / 9.0).clamp(0.0, 1.0)
        height = AREOLA_RISE_MM * t * t * (3.0 - 2.0 * t)
        a = torch.as_tensor(side, dtype=points.dtype, device=points.device)
        b = torch.as_tensor(up, dtype=points.dtype, device=points.device)
        da, db = (d * a).sum(dim=1), (d * b).sum(dim=1)
        for angle, r in zip(angles, radii):
            height = height + GLAND_RISE_MM * torch.exp(-(((da - r * math.cos(angle)) ** 2 + (db - r * math.sin(angle)) ** 2) / GLAND_MM ** 2))
        return height * (along.abs() < 20.0).to(points.dtype), None

    def nipple(points: torch.Tensor) -> tuple[torch.Tensor, float]:
        along, radial, _ = frame(points)
        return (torch.sqrt((radial / 4.6) ** 2 + ((along - 1.2) / 4.6) ** 2) - 1.0) * 4.6, 2.8

    return [areola, nipple]


def compose(body_vertices: np.ndarray, body_faces: np.ndarray, zones: Sequence[ZoneMesh] = (), *, voxel: float = 2.0, body_voxel: float = 3.0, zone_voxel: float = 0.5, fine_voxel: float = 0.5, band_mm: float = 12.0,
            additions: Sequence[Callable[[torch.Tensor], tuple[torch.Tensor, float]]] = (), fine_boxes: Sequence[tuple[np.ndarray, np.ndarray]] = (),
            step: Callable[[str, float, float], None] = lambda name, done, total: None) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The joined skin as one closed mesh: `voxel` mm over the body, `fine_voxel` across the zones' boxes (fields sampled at `body_voxel` and `zone_voxel`).
    Anything apart from the body's main piece is left out and counted in the numbers."""
    from skimage.measure import marching_cubes

    device = _device()
    lo, hi = body_vertices.min(axis=0) - 20.0, body_vertices.max(axis=0) + 20.0
    for zone in zones:
        lo, hi = np.minimum(lo, zone.lo - zone.blend_mm - 12.0), np.maximum(hi, zone.hi + zone.blend_mm + 12.0)
    step("the body's field", 0, 1)
    body = field_of(body_vertices, body_faces, lo, hi, body_voxel, band_mm)
    fields: list[tuple[ZoneMesh, Field, list]] = []
    for k, zone in enumerate(zones):
        step(f"the {zone.name} field", k, len(zones))
        twin = next((f for z, f, _ in fields if zone.name.endswith("_R") and z.name == zone.name[:-2] + "_L"), None)
        if twin is not None:
            # a right hand is its left hand's mirror: the same field, read the other way
            top = twin.lo[0] + (twin.values.shape[0] - 1) * twin.h
            made = Field(np.array([-top, twin.lo[1], twin.lo[2]]), twin.h, twin.values.flip(0), twin.near.flip(0))
        else:
            made = field_of(zone.vertices, zone.faces, zone.lo, zone.hi, zone_voxel, band_mm)
        fields.append((zone, made, _exits(zone.vertices, zone.faces)))
    ticks = [_ticks(float(lo[k]), float(hi[k]), voxel, [(float(z.lo[k]), float(z.hi[k])) for z in zones] + [(float(a[k]), float(b[k])) for a, b in fine_boxes], fine_voxel) for k in range(3)]
    stride = BLOCK - 1
    count = [int(np.ceil((len(t) - 1) / stride)) for t in ticks]
    # active blocks: those near the body's surface and every block touching a zone's box, found by each axis' plane index
    active: set[tuple[int, int, int]] = set()
    near = (torch.nonzero(body.near).float() * body.h + torch.as_tensor(body.lo, dtype=torch.float32, device=device)).cpu().numpy()
    # a near voxel marks every block its cell can touch, since the voxel is coarser than a block at the fine planes
    parts = []
    for k in range(3):
        a = np.searchsorted(ticks[k], near[:, k] - body.h, side="right") - 1
        b = np.searchsorted(ticks[k], near[:, k] + body.h, side="left")
        parts.append((np.clip(a // stride, 0, count[k] - 1), np.clip(np.maximum(b - 1, 0) // stride, 0, count[k] - 1)))
    code = lambda i, j, l: (i.astype(np.int64) * 4096 + j) * 4096 + l
    corners = np.unique(np.concatenate([code(parts[0][x], parts[1][y], parts[2][z]) for x in (0, 1) for y in (0, 1) for z in (0, 1)]))
    # a voxel can span more than two blocks along an axis at the finest planes: fill between its ends
    for c in corners.tolist():
        active.add((c // (4096 * 4096), (c // 4096) % 4096, c % 4096))
    for zone in zones:
        a = [max(0, (int(np.searchsorted(ticks[k], zone.lo[k] - zone.blend_mm - 12.0, side="right")) - 1) // stride) for k in range(3)]
        b = [min(count[k], int(np.searchsorted(ticks[k], zone.hi[k] + zone.blend_mm + 12.0, side="left")) // stride + 1) for k in range(3)]
        active |= {(i, j, l) for i in range(a[0], b[0]) for j in range(a[1], b[1]) for l in range(a[2], b[2])}
    blocks = sorted(active)
    step("sampling", 0, len(blocks))
    tick_t = [torch.as_tensor(t, dtype=torch.float32, device=device) for t in ticks]
    solids: list[tuple[tuple[int, int, int], np.ndarray]] = []
    for i, key in enumerate(blocks):
        # by whole plane index: two blocks read exactly the same value on the face they share, so their vertices weld exactly
        axes = [tick_t[k][key[k] * stride: key[k] * stride + BLOCK] for k in range(3)]
        shape = tuple(len(x) for x in axes)
        if min(shape) < 2:
            continue
        points = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        value, _ = body.at(points)
        for zone, f, exits in fields:
            share = _box_share(points, zone.lo, zone.hi, zone.blend_mm, exits)
            if bool((share > 0).any()):
                z, _ = f.at(points)
                value = (1.0 - share) * value + share * z
        for added in additions:
            other, k = added(points)
            if k is None:
                # a height over the skin itself
                value = value - other
                continue
            mix = (0.5 + 0.5 * (other - value) / k).clamp(0.0, 1.0)
            value = other + (value - other) * mix - k * mix * (1.0 - mix)
        solid = value.reshape(shape).cpu().numpy().astype(np.float32)
        if solid.min() < 0.0 < solid.max():
            solid[solid == 0.0] = 1e-6
            solids.append((key, solid))
        if i % 200 == 0:
            step("sampling", i, len(blocks))

    def extract(item: tuple[tuple[int, int, int], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        key, solid = item
        V, F_, _, _ = marching_cubes(solid, 0.0, allow_degenerate=False)
        return V.astype(np.float64) + np.asarray(key, np.float64) * stride, F_

    step("extracting", 0, len(solids))
    with ThreadPoolExecutor(max_workers=max(1, (cpu_count() or 4) - 4)) as pool:
        pieces = list(pool.map(extract, solids))
    # vertices on a shared block face are the same numbers in whole-plane coordinates, so they weld exactly
    all_v, all_f, base = [], [], 0
    for V, F_ in pieces:
        all_v.append(V)
        all_f.append(F_ + base)
        base += len(V)
    V = np.concatenate(all_v)
    F_ = np.concatenate(all_f)
    # exact: a coarse rounding merges two different vertices near a grid node, and that pinches the surface into a non-manifold edge
    grid_key = np.round(V * 1e5).astype(np.int64)
    order = np.lexsort((grid_key[:, 2], grid_key[:, 1], grid_key[:, 0]))
    sorted_key = grid_key[order]
    starts = np.concatenate([[True], np.any(sorted_key[1:] != sorted_key[:-1], axis=1)])
    unique_index = order[starts]
    inverse = np.empty(len(V), dtype=np.int64)
    inverse[order] = np.cumsum(starts) - 1
    F_ = inverse.ravel()[F_]
    V = V[unique_index]
    F_ = F_[(F_[:, 0] != F_[:, 1]) & (F_[:, 1] != F_[:, 2]) & (F_[:, 2] != F_[:, 0])]
    F_, stray_pieces, stray_faces = _largest_piece(F_, len(V))
    used = np.unique(F_)
    remap = np.zeros(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    V, F_ = V[used], remap[F_]
    # from plane index to millimetres, each axis by its own planes (the field is linear along a cell's edge at this scale)
    V = np.stack([np.interp(V[:, k], np.arange(len(ticks[k]), dtype=np.float64), ticks[k]) for k in range(3)], axis=1)
    return V, F_, {"blocks": float(len(blocks)), "vertices": float(len(V)), "faces": float(len(F_)), "stray_pieces": float(stray_pieces), "stray_faces": float(stray_faces)}


def decimated(vertices: np.ndarray, faces: np.ndarray, target_faces: int, *, max_error_mm: float = 0.08) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The mesh reduced by quadric collapses to about `target_faces`, stopping sooner if the next collapse would move the surface more than the bound
    (`max_error_mm`), so flat skin thins out and a lip's edge does not."""
    import open3d as o3d

    before = len(faces)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(np.float64)), o3d.utility.Vector3iVector(faces.astype(np.int32)))
    out = mesh.simplify_quadric_decimation(int(target_faces), maximum_error=float(max_error_mm) ** 2, boundary_weight=1.0)
    return np.asarray(out.vertices, dtype=np.float64), np.asarray(out.triangles, dtype=np.int64), {"faces_before": float(before), "faces_after": float(len(out.triangles))}
