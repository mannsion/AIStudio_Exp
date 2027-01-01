"""The hair's mass (docs/grow.md, Hair): the closed, smooth surface a hairstyle makes, and the few wisps that break its edge.

A hairstyle read from loose cards looks torn: each card is a ribbon and the gaps between them are holes. Hair on a head is a volume, so
the volume is made first and the cards only break its edge.

`build` makes the mass on one grid of VOXEL_M in the head's frame, all of it measured:

1. what the hair is: the cards' surfaces (each given a thickness, SPLAT_M either side) and a cap over the scalp where hair grows, CAP_M
   thick, thinning to nothing across the hairline (so the crown follows the skull and a hairline is an edge, never a hole);
2. what the hair picture says (when given: `hair_picture.Matte`): what can be seen from the front outside the picture's hair is cut, and
   where the picture's hair is seen and the cards leave a gap, the nearest cards' depth is extended into it;
3. closed (a ball of CLOSE_M rolled round the volume and then inside it: locks lying within twice that merge, wider gaps stay open: the
   room between a curtain and the neck, the face's opening), its pockets filled, its crumbs dropped;
4. made a signed distance, smoothed (so nothing is lumpy and a crown never pits), kept off the skin (and off the body in the rig's
   poses) by the clearances the hair stage has always kept, contoured (marching cubes), thinned to about MESH_TRIANGLES, wound outward.

`wisps` lays the wisp cards: alpha strands rooted inside the mass along its free lower edge and the outer side of its curtains, lying
along the strands' direction and running out past the surface.
"""
from __future__ import annotations

from typing import Any

import numpy as np

VOXEL_M = 0.003          # the grid the mass is made on
SAMPLE_M = 0.002         # the cards' surfaces are sampled this far apart
SPLAT_M = 0.0034         # sleek inner under-volume lock splat (outer HairDeck strand cards define 100% of the visible hair)
CLOSE_M = 0.0105         # closes adjacent locks cleanly while preserving crisp macro clump breakup
SEAL_M = 0.008           # pockets the volume encloses are filled, also where they open to the air by a channel narrower than twice this
CAP_M = 0.0055           # thin recessed under-scalp cap so forehead/temples never show a thick clay visor rim
RAMP_M = 0.012           # ... thinning to nothing along the skin over this much inside the hairline (a feathered edge)
BLUR = 0.72              # cells: crisp lock definition while keeping the crown smooth
PIECE = 0.02             # a piece of the closed volume with less than this share of the largest is a crumb
OUT_TOL_M = 0.0018       # tight front silhouette cut so clay core stays inside layered outer cards
PICTURE_FACING = 0.45    # the picture judges the cap over skin whose normal is this much toward the camera (the cosine) and no less
CAP_TOL_M = 0.0045       # ... over the scalp cap this far
IN_TOL_M = 0.003         # a column this far inside the picture's hair, with no hair in it, is filled
FILL_REACH_M = 0.05      # ... from the nearest column that has some, no farther
HIDDEN_M = 0.002         # a cell this far behind the skin's front surface is hidden from the picture
EDGE_PX = 4              # the picture's own edge: a column this near it is not judged
BODY_CLEAR_M = 0.002     # the mass keeps this far outside the body the clips sweep out
TUNNEL_M = 0.06          # a hole through the mass narrower than this across (its slice's area under this squared) is filled: no handles
COVER_M = 0.0055         # where the picture shows hair over skin (an ear, a temple) the under-core stays sleek rather than bloated
MESH_TRIANGLES = 20_000  # lightweight ultra-smooth recessed inner shadow core (smooth cloth skinning + under 40 MB GLB budget)
MESH_SMOOTH = 8          # Taubin rounds on the inner core so transferred card normals stay silky smooth with zero lumps
BODY_GAP_M = 0.0005      # the mass's inner side this far off the scalp where hair grows ...
SWING_CLEAR_M = 0.004    # ... this far off the rest of the skin the head carries (hair hanging past the face swings with its chains) ...
NECK_CLEAR_M = 0.016     # ... and this far off the neck, the shoulders and the torso (a turn of the head carries hair into them)
FACE_DEPTH_M = 0.08      # without a picture the mass leaves the space this deep in front of the face empty
WISP_MIN_M, WISP_MAX_M = 0.024, 0.058    # a wisp's length: soft feathered lock tips, never long thin spikes
WISP_WIDE_M = (0.012, 0.022)             # ... its width: lush layered ribbons rather than thin sticks
WISP_THICK_M = 0.0010                    # ... its thickness
WISP_GAP_M = 0.018                       # wisps are rooted at least this far apart along the edge
WISP_ROOT_M = 0.014                      # rooted deeply inside the mass so wisps emerge flush
WISP_RINGS = 10                          # smooth curved rings of four along a wisp
WISP_MAX = 110
WISP_PICTURE_M = 0.006                   # with a picture a wisp seen from the front stays within this of its hair
EAR_BELOW_EYES_M = 0.02                  # the side wisps are rooted below this far under the eyes (under the ears' tops)
WISP_EDGE_DOWN = 0.34                    # the free lower edge: the mass's normal points down this much ...
WISP_SIDE_DOWN = -0.32                   # ... and its outer side: the normal points sideways, no more than this much up
WISP_OFF_SKIN_M = 0.026                  # ... and both stand at least this far off the skin
WISP_CLEAR_M = 0.003                     # a wisp's vertices keep this far outside the skin
WISP_SAG = 0.35                          # a wisp turns toward straight down by this share along its length (hair falls)
SURFACE_CARD_MAX = 260                   # blanket 100% of crown, sides, front, and back in silky HairDeck + filler strand cards
SURFACE_IN_M = 0.036                     # lift cards lying inside the inner core cleanly onto its outer surface (no bare back-left gaps)
SURFACE_MAX_PROUD_M = 0.042              # keep natural face-framing / flowing HairDeck locks up to 42 mm outside the core
HAIRLINE_BABY_MAX = 48                   # fine feathered hairline baby-hair transition cards along forehead/temples


def _edt(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    return ndi.distance_transform_edt(mask, sampling=VOXEL_M)


def _mesh(B: np.ndarray, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The surface where the field B (negative inside) crosses zero: marching cubes, Taubin smoothed, thinned, crumbs dropped, wound
    outward."""
    import open3d as o3d
    from skimage.measure import marching_cubes

    from anatomy.grow.carrier import _components

    B = np.pad(B, 1, constant_values=VOXEL_M)
    verts, faces, _, _ = marching_cubes(B, 0.0)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector((verts - 1.0) * VOXEL_M + lo), o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh = mesh.filter_smooth_taubin(number_of_iterations=MESH_SMOOTH)
    if len(mesh.triangles) > MESH_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=MESH_TRIANGLES)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.triangles, np.int64)
    part = _components(len(V), F)[F[:, 0]]
    counts = np.bincount(part)
    keep = counts[part] >= PIECE * counts.max()
    F, part = F[keep], part[keep]
    for piece in np.unique(part):
        f = part == piece
        a, b, c = (V[F[f, i]] for i in range(3))
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
            F[f] = F[f][:, ::-1]
    used, F = np.unique(F, return_inverse=True)
    return V[used], F.reshape(-1, 3)


def topology(V: np.ndarray, F: np.ndarray) -> dict[str, float]:
    """Open edges (not between exactly two triangles), pieces, handles (the genus summed over the pieces: a hole through the mass), volume
    in litres."""
    from anatomy.grow.carrier import _components

    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    part = _components(len(V), F)
    pieces = np.unique(part[F[:, 0]])
    handles = 0
    for p in pieces:
        f = part[F[:, 0]] == p
        verts = np.unique(F[f])
        edges = np.unique(np.sort(np.concatenate([F[f][:, [0, 1]], F[f][:, [1, 2]], F[f][:, [2, 0]]]), axis=1), axis=0)
        handles += max(0, (2 - (len(verts) - len(edges) + int(f.sum()))) // 2)
    a, b, c = (V[F[:, i]] for i in range(3))
    return {"open": int((counts != 2).sum()), "pieces": int(len(pieces)), "handles": int(handles),
            "volumeL": 1000.0 * float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0}


def _fill_tunnels(m: np.ndarray) -> np.ndarray:
    """The volume with every hole in its slices (along each axis) narrower than TUNNEL_M filled: a tunnel through the mass is a hole in the
    slices it crosses; the room between a curtain and the neck is wider and stays."""
    from scipy import ndimage as ndi

    limit = (TUNNEL_M / VOXEL_M) ** 2
    out = m.copy()
    for axis in range(3):
        for i in range(m.shape[axis]):
            sl = [slice(None)] * 3
            sl[axis] = i
            plane = out[tuple(sl)]
            holes = ndi.binary_fill_holes(plane) & ~plane
            if holes.any():
                lab, n = ndi.label(holes)
                sizes = np.bincount(lab.ravel())
                small = (sizes < limit) & (np.arange(len(sizes)) > 0)
                plane |= small[lab]
                out[tuple(sl)] = plane
    return out


def build(cards: tuple[np.ndarray, np.ndarray], solid: Any, every: Any, hairline: Any, head: Any, face: Any = None, matte: Any = None,
          shoulder: tuple[float, float] | None = None
          ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The mass (module docstring). `cards`: the seated cards' vertices and triangles; `solid`: the skin (hair.Solid); `every`: the body
    in the rig's poses as hair carried with the chest and the head sees it (hair.Union); `hairline`: hair.Hairline (where hair grows,
    its signed distance along the skin); `head`: hair.Head; `face`: hair.Face (the mass leaves the room in front of it empty when there is
    no picture); `matte`: hair_picture.Matte. Returns vertices, triangles (empty when there is nothing) and what was measured."""
    from scipy import ndimage as ndi

    from anatomy.grow import hair as H

    V, F = np.asarray(cards[0], np.float64), np.asarray(cards[1], np.int64)
    info: dict[str, Any] = {"triangles": 0, "cells": 0, "cut": 0, "filled": 0, "handles": 0, "open": 0, "pieces": 0, "volumeL": 0.0}
    empty = (np.zeros((0, 3)), np.zeros((0, 3), np.int64), info)
    if not len(F):
        return empty
    size = VOXEL_M
    pts = H.surface_points(V, F, SAMPLE_M)
    room = hairline.points[hairline.inside] if hairline.inside.any() else pts[:0]
    pad = CLOSE_M + SPLAT_M + CAP_M + 6 * size
    both = np.concatenate([pts, room])
    lo, hi = both.min(axis=0) - pad, both.max(axis=0) + pad
    dims = np.ceil((hi - lo) / size).astype(int) + 1
    info["cells"] = int(np.prod(dims))
    k = H._grid_signed(solid, lo, size, dims).astype(np.float64)
    centre = lambda cell: lo + size * np.stack(cell, 1)  # noqa: E731

    # the clearances: the cap over where hair grows (thinning out at the hairline) and how far the mass keeps off the skin
    floor, gap = np.zeros(tuple(dims)), np.full(tuple(dims), SWING_CLEAR_M)
    sideways = np.zeros(tuple(dims), bool)
    near = (k > -size) & (k < max(CAP_M, SWING_CLEAR_M, NECK_CLEAR_M) + 2 * size)
    if near.any():
        cell = np.nonzero(near)
        on, normal = solid.nearest(centre(cell))
        sideways[cell] = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-20) < PICTURE_FACING   # skin the front camera sees edge-on
        inside = hairline.signed(on)
        edge = np.clip(inside / RAMP_M, 0.0, 1.0)
        edge = edge * edge * (3.0 - 2.0 * edge)
        floor[cell] = CAP_M * edge
        away = np.where(inside > 0, BODY_GAP_M + (SWING_CLEAR_M - BODY_GAP_M) * (1.0 - edge), SWING_CLEAR_M)
        away = np.where((inside <= 0) & head.over_rest(on), NECK_CLEAR_M, away)
        gap[cell] = away

    # 1. what the hair is: the cards thickened, and the cap
    occupied = np.zeros(tuple(dims), bool)
    at = np.floor((pts - lo) / size + 0.5).astype(int)
    occupied[at[:, 0], at[:, 1], at[:, 2]] = True
    occupied = _edt(~occupied) <= SPLAT_M
    occupied |= (floor > 0) & (k >= gap) & (k <= floor)

    # 2. the picture: the front view's columns (x, y) over the grid
    if matte is not None:
        gx, gy = np.meshgrid(lo[0] + size * np.arange(dims[0]), lo[1] + size * np.arange(dims[1]), indexing="ij")
        xy = np.stack([gx.ravel(), gy.ravel()], -1)
        sd = matte.signed(xy).reshape(gx.shape)
        uv = matte.camera.project(xy)
        h, w = matte.mask.shape
        judged = ((uv[:, 0] >= EDGE_PX) & (uv[:, 0] < w - EDGE_PX) & (uv[:, 1] >= EDGE_PX) & (uv[:, 1] < h - EDGE_PX)).reshape(gx.shape)
        import open3d as o3d

        rays = np.concatenate([np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 2.0)], -1), np.tile([0.0, 0.0, -1.0], (gx.size, 1))], 1)
        hit = solid.scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy().astype(np.float64)
        front = np.where(np.isfinite(hit), 2.0 - hit, -np.inf).reshape(gx.shape)   # the skin's front surface along each column
        z = lo[2] + size * np.arange(dims[2])
        seen = z[None, None, :] > front[..., None] - HIDDEN_M
        cap = (floor > 0) & (k <= floor + OUT_TOL_M)   # the cap's volume: cut only past CAP_TOL_M (a few millimetres of camera error must not bare the skull)
        tol = np.where(cap & sideways, np.inf, np.where(cap, CAP_TOL_M, OUT_TOL_M))   # the picture cannot judge a cap over the head's sides
        banned = (judged[..., None] & (sd[..., None] > tol)) & seen   # seen from the front, outside the picture's hair: never hair
        wall = np.where(judged[..., None] & seen & np.isfinite(tol), sd[..., None] - tol, -np.inf)   # the same cut as a smooth wall on the field
        info["cut"] = int((banned & occupied).sum())
        occupied &= ~banned
        under = (judged & (sd < -IN_TOL_M))[..., None] & seen & (k >= gap) & (k <= gap + COVER_M) & (gap < NECK_CLEAR_M)  # the picture shows hair over this head skin (an ear, a temple): it covers it; not over the neck and the shoulders, where a nod carries it into them
        info["covered"] = int((under & ~occupied).sum())
        occupied |= under
        wall = np.where(judged[..., None] & seen & ~cap, (sd - OUT_TOL_M)[..., None], -np.inf)   # the same cut as a smooth wall on the field
        info["cut"] = int((banned & occupied).sum())
        occupied &= ~banned
        shown = occupied & seen    # hair behind the head is not what the picture's hair is seen as
        has = shown.any(axis=2)
        z_lo = np.where(has, np.argmax(shown, axis=2), 0)
        z_hi = np.where(has, dims[2] - 1 - np.argmax(shown[:, :, ::-1], axis=2), 0)
        need = judged & (sd < -IN_TOL_M) & ~has
        if need.any() and has.any():
            dist, (ii, jj) = ndi.distance_transform_edt(~has, sampling=size, return_indices=True)
            ok = need & (dist <= FILL_REACH_M)
            col = np.nonzero(ok)
            lo_k, hi_k = z_lo[ii[col], jj[col]], z_hi[ii[col], jj[col]]
            zi = np.arange(dims[2])[None]
            skin_z = np.where(np.isfinite(front[col]), (front[col] - lo[2]) / size, -1.0)[:, None]
            span = (zi >= lo_k[:, None]) & (zi <= hi_k[:, None]) & (zi > skin_z)
            behind = ~span.any(axis=1)   # the nearest cards lie behind the skin here: thin scalp-hugging layer (never a thick protruding forehead hood)
            span[behind] = (zi > skin_z[behind]) & (zi <= skin_z[behind] + (CAP_M + 0.002) / size)
            sel = np.nonzero(span)
            occupied[col[0][sel[0]], col[1][sel[0]], sel[1]] = True
            info["filled"] = int(ok.sum())
            info["need"], info["behind"] = int(need.sum()), int(behind.sum())
    elif face is not None:
        cell = np.nonzero(occupied)
        over = face.in_front(centre(cell), FACE_DEPTH_M)
        occupied[cell[0][over], cell[1][over], cell[2][over]] = False

    # 3. closed, sealed, whole
    if matte is None:
        banned, wall = np.zeros(tuple(dims), bool), np.full(tuple(dims), -np.inf)
    if shoulder is not None:
        # Exclude only the outstretched T-pose upper-arm corridor well past the deltoid so hanging hair never gets chopped into flat shelves.
        sh_x, sh_y = float(shoulder[0]) + 0.068, float(shoulder[1]) + 0.025
        ax = lo[0] + size * np.arange(dims[0])
        ay = lo[1] + size * np.arange(dims[1])
        arm_xy = (np.abs(ax)[:, None] > sh_x) & (ay[None, :] < sh_y) & (ay[None, :] > float(shoulder[1]) - 0.14)
        if arm_xy.any():
            banned |= arm_xy[..., None]
            arm_wall = np.where(arm_xy, np.minimum(np.abs(ax)[:, None] - sh_x, sh_y - ay[None, :]), -np.inf)
            wall = np.maximum(wall, arm_wall[..., None])
            occupied &= ~arm_xy[..., None]
    closed = ((_edt(_edt(~occupied) <= CLOSE_M) > CLOSE_M) | occupied) & ~banned
    skin = k < 0
    air = ~(closed | skin)
    inner = _edt(air) > SEAL_M
    lab, _ = ndi.label(inner)
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    pocket = inner & ~np.isin(lab, edge)
    if pocket.any():
        closed |= (_edt(~pocket) <= SEAL_M) & air
    closed = _fill_tunnels(closed) & ~banned
    label, count = ndi.label(closed)
    if not count:
        return empty
    sizes = np.bincount(label.ravel())[1:]
    closed = np.isin(label, np.nonzero(sizes >= PIECE * sizes.max())[0] + 1)

    # 4. smooth, kept off the skin and the swept body, contoured
    s = ndi.gaussian_filter(_edt(~closed) - _edt(closed), BLUR)
    B = np.maximum(np.maximum(s, gap - k), wall)
    cell = np.nonzero(s < 4 * size)
    clear = every.signed(centre(cell)) if len(cell[0]) else np.zeros(0)
    B[cell] = np.maximum(B[cell], BODY_CLEAR_M - clear)
    if matte is None and face is not None:
        near = np.nonzero(B < 2 * size)
        over = face.in_front(centre(near), FACE_DEPTH_M)
        B[near[0][over], near[1][over], near[2][over]] = size
    if not (B < 0).any():
        return empty
    MV, MF = _mesh(B, lo)
    if not len(MF):
        return empty
    MV, pushed = H._out(solid, MV, BODY_GAP_M)
    MV, _ = H._out(every, MV, 0.5 * BODY_CLEAR_M)   # thinning the mesh moves its vertices a millimetre or two
    info.update(topology(MV, MF))
    info["triangles"] = int(len(MF))
    info["pushed"] = int(pushed.sum())
    return MV, MF, info


def ring_faces(rings: int) -> np.ndarray:
    """The triangles of a wisp of `rings` rings of four vertices (left, top, right, bottom): the four sides between each ring and the one
    before it, a cap at the root and one at the tip (no cap inside the tube: every edge lies between exactly two triangles), wound as the
    hair model winds its cards."""
    f = [[0, 2, 1], [0, 3, 2]]
    for i in range(1, rings):
        cur, prev = 4 * i, 4 * i - 4
        f += [[cur + k, prev + k, cur + (k + 1) % 4] for k in range(4)]
        f += [[prev + (k + 1) % 4, cur + (k + 1) % 4, prev + k] for k in (0, 3, 2, 1)]
    tip = 4 * (rings - 1)
    f += [[tip, tip + 1, tip + 2], [tip, tip + 2, tip + 3]]
    return np.array(f, np.int64)


def wisps(mass: tuple[np.ndarray, np.ndarray], flow: np.ndarray, solid: Any, every: Any, ear_y: float, face: Any = None,
          seed: int = 3, matte: Any = None) -> dict[str, Any]:
    """The wisp cards (module docstring). `flow`: the strands' direction (root to tip, unit, 3D) at each mass vertex. Roots are mass
    vertices on the free lower edge (the normal points down) and the outer side of the curtains (the normal points sideways, below the
    ears at height `ear_y`), at least WISP_OFF_SKIN_M off the skin, WISP_GAP_M apart, not in front of the face; each wisp a flat tube
    of WISP_RINGS rings of four, rooted WISP_ROOT_M inside the mass, running along the flow (turning toward straight down by WISP_SAG
    along its length; the side ones drift outward so they leave the surface), seated outside the skin and the swept body. Returns
    {vertices, faces, ring (per vertex), ring_card (per ring), card (per vertex), root (the mass vertex each wisp is rooted at),
    count}."""
    from scipy.spatial import cKDTree

    from anatomy.grow import hair as H, rig as R

    MV, MF = np.asarray(mass[0], np.float64), np.asarray(mass[1], np.int64)
    out = {"vertices": np.zeros((0, 3)), "faces": np.zeros((0, 3), np.int64), "ring": np.zeros(0, np.int64), "ring_card": np.zeros(0, np.int64),
           "card": np.zeros(0, np.int64), "root": np.zeros(0, np.int64), "count": 0}
    if not len(MF):
        return out
    N = R.vertex_normals(MV, MF)
    off = solid.signed(MV) >= WISP_OFF_SKIN_M
    below = N[:, 1] < -WISP_EDGE_DOWN
    side = (N[:, 0] * np.sign(MV[:, 0]) > 0.7) & (N[:, 1] < -WISP_SIDE_DOWN) & (MV[:, 1] < ear_y)   # facing away from the head's middle
    ok = off & (below | side) & (flow[:, 1] < -0.2)
    if face is not None and ok.any():
        ok[np.flatnonzero(ok)[face.in_front(MV[ok], 0.2)]] = False
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.flatnonzero(ok))
    chosen: list[int] = []
    tree: cKDTree | None = None
    taken = np.zeros((0, 3))
    for i in order:
        if len(chosen) >= WISP_MAX:
            break
        if len(taken) and np.min(np.linalg.norm(taken - MV[i], axis=1)) < WISP_GAP_M:
            continue
        chosen.append(int(i))
        taken = np.vstack([taken, MV[i]])
    if not chosen:
        return out
    chosen_a = np.array(chosen)
    n_w = len(chosen_a)
    length = rng.uniform(WISP_MIN_M, WISP_MAX_M, n_w)
    wide = rng.uniform(*WISP_WIDE_M, n_w)
    t = np.linspace(0.0, 1.0, WISP_RINGS)
    down = np.array([0.0, -1.0, 0.0])
    verts, ring_card = [], []
    for w, i in enumerate(chosen_a):
        n = N[i]
        d0 = flow[i] / max(np.linalg.norm(flow[i]), 1e-12)
        drift = 0.25 * n if side[i] and not below[i] else np.zeros(3)
        p = MV[i] - n * WISP_ROOT_M
        centres = [p]
        for k in range(1, WISP_RINGS):
            d = d0 * (1.0 - WISP_SAG * t[k]) + down * WISP_SAG * t[k] + drift
            d /= np.linalg.norm(d)
            centres.append(centres[-1] + d * length[w] / (WISP_RINGS - 1))
        C = np.array(centres)
        tang = np.gradient(C, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        across = np.cross(tang, n)
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
        thick = np.cross(across, tang)
        taper = np.clip(1.0 - np.maximum(t - 0.6, 0.0) / 0.4 * 0.85, 0.15, 1.0)[:, None]
        half_w = 0.5 * wide[w] * np.minimum(np.clip(t / 0.15, 0.2, 1.0), taper[:, 0])[:, None]
        ring = np.stack([C + across * half_w, C + thick * 0.5 * WISP_THICK_M, C - across * half_w, C - thick * 0.5 * WISP_THICK_M], axis=1)
        verts.append(ring.reshape(-1, 3))
        ring_card.extend([w] * WISP_RINGS)
    if matte is not None:  # a wisp seen from the front must lie in the picture's hair (WISP_PICTURE_M past its edge at most)
        import open3d as o3d

        centres = np.stack([v.reshape(WISP_RINGS, 4, 3).mean(axis=1) for v in verts])      # (wisps, rings, 3)
        flat = centres.reshape(-1, 3)
        rays = np.concatenate([np.c_[flat[:, :2], np.full(len(flat), 2.0)], np.tile([0.0, 0.0, -1.0], (len(flat), 1))], 1).astype(np.float32)
        t = solid.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        hidden = np.isfinite(t) & (flat[:, 2] < 2.0 - t - HIDDEN_M)
        bad = ((matte.signed(flat[:, :2]) > WISP_PICTURE_M) & ~hidden).reshape(len(verts), WISP_RINGS).any(axis=1)
        keep = np.flatnonzero(~bad)
        if not len(keep):
            return out
        verts, chosen_a = [verts[i] for i in keep], chosen_a[keep]
        ring_card = [w for w in range(len(keep)) for _ in range(WISP_RINGS)]
        n_w = len(keep)
    P = np.concatenate(verts)
    room = np.minimum(solid.signed(P), every.signed(P)).reshape(len(verts), -1).min(axis=1)  # a wisp that comes near the body is left out, not bent
    keep = np.flatnonzero(room >= WISP_CLEAR_M)
    if not len(keep):
        return out
    verts, chosen_a = [verts[i] for i in keep], chosen_a[keep]
    ring_card = [w for w in range(len(keep)) for _ in range(WISP_RINGS)]
    n_w = len(keep)
    P = np.concatenate(verts)
    face_one = ring_faces(WISP_RINGS)
    F = np.concatenate([face_one + w * 4 * WISP_RINGS for w in range(n_w)])
    a, b, c = (P[F[:, i]] for i in range(3))
    for w in range(n_w):  # each wound outward
        rows = slice(w * len(face_one), (w + 1) * len(face_one))
        x, y, z = (P[F[rows, i]] - P[F[rows]].reshape(-1, 3).mean(axis=0) for i in range(3))
        if np.einsum("ij,ij->i", x, np.cross(y, z)).sum() < 0:
            F[rows] = F[rows][:, ::-1]
    ring = np.arange(len(P)) // 4
    return {"vertices": P, "faces": F, "ring": ring, "ring_card": np.array(ring_card, np.int64), "card": np.repeat(np.arange(n_w), 4 * WISP_RINGS),
            "root": chosen_a, "count": n_w}


def surface_locks(seated: np.ndarray, card_f: np.ndarray, drawn: Any, under: np.ndarray, mass: tuple[np.ndarray, np.ndarray],
                  solid: Any, every: Any, face: Any = None, matte: Any = None) -> dict[str, Any]:
    """Select clean outer HairDeck strand cards to layer as alpha-feathered locks over the watertight mass:
    excludes under-layer cards, cards that cover the face or protrude outside the picture matte, cards entering the skin
    or swept body, and cards buried deep inside the mass. Selected cards stay strictly on HairDeck's 4-vertex ring layout
    and are gently lifted ~1.5 mm off the mass along the mass normal so individual tapered strands read cleanly with zero z-fighting."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    from anatomy.grow import hair as H, rig as R

    empty = {"vertices": np.zeros((0, 3)), "faces": np.zeros((0, 3), np.int64), "ring": np.zeros(0, np.int64),
             "ring_card": np.zeros(0, np.int64), "card": np.zeros(0, np.int64), "source": np.zeros(0, np.int64), "count": 0}
    MV, MF = np.asarray(mass[0], np.float64), np.asarray(mass[1], np.int64)
    if not len(MF) or not len(card_f):
        return empty
    mass_solid = H.Solid(MV, MF)
    mass_tree = cKDTree(MV)
    mass_n = R.vertex_normals(MV, MF)

    n_cards = int(drawn.card.max()) + 1
    card_of_face = drawn.card[card_f[:, 0]]
    # Precompute front visibility for picture matte test
    front_hidden = None
    if matte is not None:
        rays = np.concatenate([np.c_[seated[:, :2], np.full(len(seated), 2.0)], np.tile([0.0, 0.0, -1.0], (len(seated), 1))], 1).astype(np.float32)
        t_hit = solid.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        front_hidden = np.isfinite(t_hit) & (seated[:, 2] < 2.0 - t_hit - HIDDEN_M)
        matte_sd = matte.signed(seated[:, :2])

    mass_sd_all = mass_solid.signed(seated)
    skin_sd_all = solid.signed(seated)
    every_sd_all = every.signed(seated)
    face_cov = face.covers(seated) if face is not None else np.zeros(len(seated), bool)

    scored: list[tuple[float, int]] = []
    for k in range(n_cards):
        is_under = k < len(under) and bool(under[k])
        v_idx = np.flatnonzero(drawn.card == k)
        if len(v_idx) < 8 or len(v_idx) % 4 != 0:
            continue
        # Check body rings (skipping root ring 0 seated near the scalp) for skin/swept-body clearance
        body_idx = v_idx[4:] if len(v_idx) >= 12 else v_idx
        if float(skin_sd_all[body_idx].min()) < -0.006 or float(every_sd_all[body_idx].min()) < -0.006:
            continue
        # Keep back/side under-layer locks (behind head z) so the back of the head never shows bare clay core; skip front under-layer locks
        if is_under and matte is not None and not bool(front_hidden[body_idx].mean() > 0.55):
            continue
        if is_under and matte is None:
            continue
        # Must not cover the face (when no matte) or stray outside picture matte
        if matte is not None:
            seen_out = (matte_sd[body_idx] > WISP_PICTURE_M + 0.004) & ~front_hidden[body_idx]
            if float(seen_out.mean()) > 0.13:
                continue
        elif face_cov[body_idx].any():
            continue
        sd_k = mass_sd_all[body_idx]
        p75 = float(np.percentile(sd_k, 75))
        if p75 < -SURFACE_IN_M or float(sd_k.max()) > SURFACE_MAX_PROUD_M:
            continue
        span = float(np.linalg.norm(seated[v_idx][-4:].mean(axis=0) - seated[v_idx][:4].mean(axis=0)))
        if span < 0.018:
            continue
        priority = 0.55 if is_under else 1.0
        exposure = float(np.clip((p75 + SURFACE_IN_M) / (SURFACE_IN_M + 0.006), 0.14, 1.6))
        scored.append((priority * exposure * span, k))

    if not scored:
        return empty
    scored.sort(key=lambda item: -item[0])
    chosen = [k for _, k in scored[:SURFACE_CARD_MAX]]

    rng = np.random.default_rng(17)
    verts_list, faces_list, src_list, ring_card_list = [], [], [], []
    v_offset = 0
    for idx_c, k in enumerate(chosen):
        is_under = k < len(under) and bool(under[k])
        v_idx = np.flatnonzero(drawn.card == k)
        if len(v_idx) < 8 or len(v_idx) % 4 != 0:
            continue
        f_k = card_f[card_of_face == k]
        if not len(f_k):
            continue
        n_rings = len(v_idx) // 4
        P_base = seated[v_idx].copy()
        t_param = np.linspace(0.0, 1.0, n_rings)[:, None]
        # Keep roots tucked flush into the scalp/crown (zero mohawk crown bump); drape body rings cleanly outside the inner core
        root_ramp = np.clip(t_param[:, 0] / 0.18, 0.0, 1.0)
        sd_k = mass_solid.signed(P_base)
        need = np.clip(0.0014 - sd_k, -0.0020, 0.0085)
        ring_need = need.reshape(n_rings, 4).max(axis=1) * root_ramp
        centres = P_base.reshape(n_rings, 4, 3).mean(axis=1)
        near_m = mass_tree.query(centres)[1]
        ring_n = mass_n[near_m]
        P0 = (P_base.reshape(n_rings, 4, 3) + (ring_n * ring_need[:, None])[:, None, :]).reshape(-1, 3)

        # Clean 2-tier ribbon architecture (primary flowing coverage lock + outer wispy sunlit breakup lock):
        # eliminates card-on-card z-fighting while keeping character.glb well under 40 MB
        tiers = [(0.0012, 1.08, 0.0, 0.0)]
        if not is_under and n_rings >= 4 and idx_c < 110:
            side_sign = 1.0 if (idx_c % 2 == 0) else -1.0
            tiers.append((0.0032, 0.56, side_sign * 0.22, 0.005))

        P0_r = P0.reshape(n_rings, 4, 3)
        centres0 = P0_r.mean(axis=1)
        tang = np.gradient(centres0, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        # Lateral ribbon axis (across each 4-vertex ring: left-right vector = v[0] - v[2])
        across = P0_r[:, 0, :] - P0_r[:, 2, :]
        across_len = np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-6)
        across_u = across / across_len

        for extra_lift, w_scale, lat_shift, tip_ext in tiers:
            # Scale cross-section width about ring centre, shift laterally, add gentle organic wave & lift off mass (0 at crown roots)
            rel = P0_r - centres0[:, None, :]
            rel_scaled = rel * (1.0 + (w_scale - 1.0) * root_ramp[:, None, None])
            wave_off = (0.0010 * np.sin(np.pi * 2.2 * t_param + rng.uniform(0.0, 2 * np.pi)) * t_param) * across_u
            shift_vec = across * lat_shift * (0.12 + 0.88 * t_param) * root_ramp[:, None] + wave_off
            lift_vec = ring_n * (extra_lift * root_ramp[:, None] * (0.25 + 0.75 * t_param))
            ext_vec = (tang * (tip_ext * (t_param ** 2.0)) + np.array([0.0, -0.35 * tip_ext, 0.0]) * (t_param ** 2.2)) if tip_ext > 0 else 0.0
            P = (centres0[:, None, :] + rel_scaled + (shift_vec + lift_vec + ext_vec)[:, None, :]).reshape(-1, 3)
            # Seat cleanly outside skin & swept body (3 mm clearance prevents hairThrough clipping in walk/head-turn poses)
            P, _ = H._out(solid, P, 0.0022)
            P, _ = H._out(every, P, 0.0032)
            if matte is not None:
                rays = np.concatenate([np.c_[P[:, :2], np.full(len(P), 2.0)], np.tile([0.0, 0.0, -1.0], (len(P), 1))], 1).astype(np.float32)
                t_hit = solid.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
                hid = np.isfinite(t_hit) & (P[:, 2] < 2.0 - t_hit - HIDDEN_M)
                over = (matte.signed(P[:, :2]) > WISP_PICTURE_M + 0.004) & ~hid
                if float(over.mean()) > 0.13:
                    continue
            elif face is not None and face.covers(P).any():
                continue
            if float(solid.signed(P).min()) < 0.0012 or float(every.signed(P).min()) < 0.0018:
                continue
            remap = np.full(len(seated), -1, np.int64)
            remap[v_idx] = np.arange(len(v_idx)) + v_offset
            if (remap[f_k] < 0).any():
                continue
            new_c = len(verts_list)
            verts_list.append(P)
            faces_list.append(remap[f_k])
            src_list.append(v_idx)
            ring_card_list.extend([new_c] * n_rings)
            v_offset += len(P)

    if not verts_list:
        return empty
    P_all = np.concatenate(verts_list)
    F_all = np.concatenate(faces_list)
    src_all = np.concatenate(src_list)
    rc = np.array(ring_card_list, np.int64)
    return {"vertices": P_all, "faces": F_all, "ring": np.arange(len(P_all)) // 4, "ring_card": rc,
            "card": np.repeat(rc, 4), "source": src_all, "count": len(verts_list)}


def front_cover(hair: tuple[np.ndarray, np.ndarray], solid: Any, matte: Any, step: int = 4) -> tuple[np.ndarray, np.ndarray, float]:
    """What the front camera of the hair picture sees of the hair (the mass and the wisps), the skin hiding what lies behind it: (the
    seen mask, the matte, both on every `step`th pixel of the picture, and their intersection over union)."""
    import open3d as o3d

    from anatomy.grow import hair_picture as HP

    h, w = matte.mask.shape
    uu, vv = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    xy = matte.camera.ground(np.stack([uu.ravel(), vv.ravel()], -1))
    rays = np.concatenate([np.c_[xy, np.full(len(xy), 2.0)], np.tile([0.0, 0.0, -1.0], (len(xy), 1))], 1).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(hair[0], np.float32)), o3d.core.Tensor(np.asarray(hair[1], np.uint32)))
    t_hair = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    t_skin = solid.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    seen = (np.isfinite(t_hair) & (t_hair < t_skin + HIDDEN_M)).reshape(uu.shape)
    mask = matte.mask[::step, ::step]
    return seen, mask, HP.iou(seen, mask)


HAIRLINE_STEP_M = 0.002   # the skin is sampled this far apart for the hairline's measure
HAIRLINE_OUT_M = 0.008    # the mass covers a skin sample when the point this far out along its normal is inside it (its inner side stands 0.5 to 6 mm off the skin near the hairline)
HAIRLINE_FACING = 0.45    # the front of the head: the skin's normal this much toward +z (the cosine) ...
HAIRLINE_ABOVE_M = 0.015  # ... and this far above the eyes (the forehead and the temples)
CROWN_UP_DEG = 55.0       # the crown: this far above the head's centre and more
CROWN_FORM = 30           # rounds of averaging that take the lumps off the crown (its form)


def hairline_error(mass: tuple[np.ndarray, np.ndarray], solid: Any, matte: Any, eye_y: float) -> dict[str, float]:
    """How far the mass's hairline lies from the picture's, in millimetres, over the front of the head above the eyes: the skin sampled
    HAIRLINE_STEP_M apart, each sample hair by the picture (its place in the matte) and covered by the mass (the point HAIRLINE_OUT_M
    out along its normal inside it); each hairline is the samples with a neighbour of the other kind within 2.5 steps, and the
    measure the distance of each of the picture's hairline samples to the mass's nearest: `meanMm`, `worstMm` (and `samples`)."""
    from scipy.spatial import cKDTree

    from anatomy.grow import hair as H

    V, F = solid.V, solid.F
    centre = V[F].mean(axis=1)
    rows = (centre[:, 1] > eye_y + HAIRLINE_ABOVE_M) & (centre[:, 2] > -0.02) & (np.abs(centre[:, 0]) < 0.1)
    out = {"meanMm": float("nan"), "worstMm": float("nan"), "samples": 0}
    if not rows.any() or not len(mass[1]):
        return out
    P = H.surface_points(V, F[rows], HAIRLINE_STEP_M)
    _, normal = solid.nearest(P)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    front = normal[:, 2] >= HAIRLINE_FACING
    P, normal = P[front], normal[front]
    if len(P) < 10:
        return out
    pic = matte.inside(P[:, :2])
    cover = H.Solid(*mass).signed(P + normal * HAIRLINE_OUT_M) < 0
    tree = cKDTree(P)
    pairs = tree.query_pairs(2.5 * HAIRLINE_STEP_M, output_type="ndarray")

    def edge(label: np.ndarray) -> np.ndarray:
        on = np.zeros(len(P), bool)
        differ = label[pairs[:, 0]] != label[pairs[:, 1]]
        on[pairs[differ].ravel()] = True
        return on

    b_pic, b_mass = edge(pic), edge(cover)
    if not b_pic.any() or not b_mass.any():
        return out
    d = cKDTree(P[b_mass]).query(P[b_pic])[0]
    return {"meanMm": 1000.0 * float(d.mean()), "worstMm": 1000.0 * float(d.max()), "samples": int(b_pic.sum())}


def crown_lumps(mass: tuple[np.ndarray, np.ndarray], centre: np.ndarray) -> dict[str, float]:
    """How lumpy the crown is: each mass vertex's height over its own form (the surface averaged CROWN_FORM rounds, along the normal), over the
    vertices CROWN_UP_DEG and more above `centre`: `p95Mm` the 95th percentile of the absolute height and `rangeMm` the 5th to the 95th."""
    from anatomy.grow import hair as H, rig as R

    V, F = np.asarray(mass[0], np.float64), np.asarray(mass[1], np.int64)
    up = np.degrees(np.arcsin(np.clip((V[:, 1] - centre[1]) / np.maximum(np.linalg.norm(V - centre, axis=1), 1e-9), -1, 1)))
    on = up >= CROWN_UP_DEG
    if on.sum() < 20:
        return {"p95Mm": float("nan"), "rangeMm": float("nan")}
    mean = H._mean_matrix(V, F)
    form = V.copy()
    for _ in range(CROWN_FORM):
        form = mean @ form
    h = 1000.0 * np.einsum("ij,ij->i", V - form, R.vertex_normals(V, F))[on]
    lo, hi = np.quantile(h, [0.05, 0.95])
    return {"p95Mm": float(np.quantile(np.abs(h), 0.95)), "rangeMm": float(hi - lo)}
