"""The sculpt's fine relief on the solved skin (`docs/grow.md`, Skin and Rig): a height over the base surface, cleaned, and a
tangent-space normal map on the carrier's UVs that shows it on the base skin.

What is measured, and why:

- The base surface is the solved skin Loop-subdivided twice (`skin.subdivide`, the topology `skin.hi.glb` is written on); the
  fine skin is that surface with vertices moved along its normals onto the mold. The height of a vertex is how far the fine
  skin stands off the base along the base's vertex normal; it is known where the fine skin was moved there (`KNOWN_M`).
- The raw height holds more than relief. Where the solve stands a few millimetres off the mold over centimetres (the face, on
  purpose) the moved vertices carry that offset, and next to vertices the rays did not reach it is a step. Small unknown
  pieces inside the known (`HOLE_M2`: a ray that missed, a height crossing zero on a vertex) are filled from their neighbours;
  a jump steeper than `BREAK_SLOPE` across one edge (a ray that met another layer) makes both its ends unknown. Then the
  smooth part is taken out: the height less its average over the known neighbourhood (a heat-kernel average of width
  `SMOOTH_M`, spread only through known vertices and normalised by what is known, so neither the unknown zeros beside a
  moved patch nor the other side of a gap or a jump enter it). An offset that holds over centimetres is the solve's choice,
  never relief, and a patch narrower than the average leaves nothing. The grain under `GRAIN_M` is taken out the same way
  (the mold's lumps and crumbs are millimetres across, a body's forms centimetres).
- What is left is faded to nothing over `BAND_M` toward where the height is not known, and toward the parts the solve shapes
  itself or the carrier keeps (`HELD`: the face, lids, eyes, lips and the mouth, ears, fingers, toes) over `HELD_BAND_M`
  from `HELD_CLEAR_M` off them, so no step is left at any edge.
- The normal map: per texel of the carrier's UVs, the normal of the base raised by the cleaned height, expressed as the turn
  from the base's own normal there (tilt-limited at `TILT_MAX_DEG`) applied to the frame a viewer rebuilds from the file's
  NORMAL and TANGENT (three.js and glTF: the normal, the tangent along +u, the bitangent cross(normal, tangent) times the
  tangent's w; each interpolated across the triangle and normalised). Where the height is zero the map is flat, (0, 0, 1).
  The tangents are per UV vertex (glTF splits a vertex per UV), the normals per vertex, area-weighted as the rig writes them.

`subdivided` -> `Fine`; `heights` reads a fine skin's height (from `skin.hi.glb`'s vertices as stored or on the subdivided
topology); `clean` the cleaned height and what it took out; `bake` the map; `normal_map` all of it for a caller holding the
solved skin and `skin.hi.glb`'s vertices (the rig).

`fit` is what `skin.detail` moves the second level by: the mold's offset in full where measured (a sparse least-squares fit
with a membrane; jumps and outliers dropped first), dying away to the base's own surface where it was not. `clean` (the
relief alone, for a normal map on the coarse base) stays for reading an older stepped `skin.hi.glb`.

The fine skin (`fine_skin` -> `FineSkin`): the base subdivided once, every vertex on the second level's surface along that
surface's normal from its place on the base (an inscribed sampling of `skin.hi`, so outlines are round and the large forms
are geometry, without Loop's sliding), the SEATED parts kept on the base's own surface; `base_to_fine` and `carry` take what is defined on the base's vertices onto it (each fine
vertex the mean of two base vertices); `fine_normal_map` bakes what the second level holds beyond it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from anatomy.grow import skin as solver

HELD = ("face", "eye_l", "eye_r", "eye_socket_l", "eye_socket_r", "lips", "mouth", "ear_l", "ear_r", "fingers_l", "fingers_r",
        "toes_l", "toes_r")  # the solve shapes these itself (the face follows the sculpt at its own finer scale, so what is
# left there is the sculpt's eyes, nostrils and lips the solve refused: on the five bodies it made every face worse) or the
# carrier keeps them: no relief from the sculpt there
KNOWN_M = 1e-5  # a fine-skin vertex moved at least this far off the base was measured (float32 positions hold ~1e-7 m)
HOLE_M2 = 2e-5  # square metres: an unknown piece smaller than this (a 4.5 mm square, a few vertices) inside the known is a
# ray that missed or a height crossing zero on a vertex, filled from its neighbours; a fade about each would wipe the relief
HOLE_ROUNDS = 8
FIT_REPAIRS = 10  # at most this many let-go-and-hold rounds where the fit turns triangles over
FIT_HOLD = 20.0  # the hold's weight there, against a measurement's 1
OUTLIER_M = 0.0015  # metres a measured offset may stand off the fitted surface: the five bodies' forms are followed within
# a few tenths of a millimetre; a crumb, a fold or a hair strand the ray test let through stands off by more
BREAK_SLOPE = 1.0  # height over edge length: the five bodies' measured heights stay under 0.7 on 99 % of their edges; the
# few above 1 (45 degrees within one edge) are jumps between layers, never skin
SMOOTH_M = 0.02  # metres: the width (sigma) of the average taken out; an offset that holds over centimetres is the solve's
BAND_M = 0.012  # metres over which the relief fades to nothing toward the unknown: wider than the fine skin's longest edges
# (9 mm on the five bodies' trunks), so the fade never sits on one edge
HELD_CLEAR_M = 0.005  # metres off a held part where there is still no relief (the carrier's lid or lip ends a few mm short of
# the sculpt's own) ...
HELD_BAND_M = 0.015  # ... and over which it then fades in
GRAIN_M = 0.003  # metres: the grain under this (sigma) is taken out too, through the known as the average is: the mold's
# lumps and crumbs (a goblin's back) are a few millimetres across, a body's forms centimetres
TILT_MAX_DEG = 35.0  # a texel's normal turns at most this far from the base's: skin relief stays well under it (measured on
# the five bodies, the 99.9th percentile after cleaning); steeper is a fold or a crumb of the mold, and grazing tangent-space
# normals shade badly under a viewer's filtering
MAP_PX = 2048  # a 4096 px PNG would not fit the character file's budget
FLAT = np.array([128, 128, 255], np.uint8)  # (0, 0, 1) encoded


@dataclass
class Fine:
    """The base skin subdivided twice: positions, faces, UVs, vertex normals, the low face each face came from, the share
    of each vertex where relief may be (0 on the held parts) and `shrink`: how far the base's own flat surface stands off
    this one along its normals (Loop subdivision pulls a coarse convex surface inward: millimetres on a thigh)."""
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    face_uv: np.ndarray
    normals: np.ndarray
    parent: np.ndarray
    allowed: np.ndarray
    shrink: np.ndarray | None = None


@dataclass
class Map:
    image: np.ndarray        # (size, size, 3) uint8, tangent-space normals (x right along +u, y along +v up, z out)
    normals: np.ndarray      # (n, 3) per base vertex, area-weighted: the NORMAL the map was baked against
    tangents: np.ndarray     # (T, 4) per UV vertex: xyz along +u, w the handedness
    height: np.ndarray       # (n2,) the cleaned height on the subdivided base (metres)
    info: dict[str, Any]


def allowed(regions: dict[str, np.ndarray], ids: np.ndarray) -> np.ndarray:
    """Per vertex of `ids` (the carrier's vertex ids of the mesh), 1 where relief may be, 0 on the HELD parts."""
    out = np.ones(len(ids))
    held = np.concatenate([np.asarray(regions[r], np.int64) for r in HELD if r in regions] or [np.zeros(0, np.int64)])
    out[np.isin(ids, held)] = 0.0
    return out


def subdivided(V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, allow: np.ndarray | None = None) -> Fine:
    """The base skin (vertices, faces, UVs) subdivided twice as `skin.detail` subdivides it; `allow` per base vertex."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    a = np.ones(len(V)) if allow is None else np.asarray(allow, np.float64)
    m = len(F)
    B, BF, BUV, BFUV, ba = V, F, np.asarray(uv, np.float64), np.asarray(FUV, np.int64), np.column_stack([a, V])
    for _ in range(2):
        B, BF, BUV, BFUV, ba = solver.subdivide(B, BF, BUV, BFUV, ba)
    # Loop subdivision writes four blocks of the parent's faces: face k of each block lies in parent face k
    parent = np.arange(len(BF)) % m
    N = solver.vertex_normals(B, BF)
    flat = ba[:, 1:]  # the base's own flat triangles at the same places (positions carried as edge middles)
    return Fine(B, BF, BUV, BFUV, N, parent, ba[:, 0], np.einsum("ij,ij->i", flat - B, N))


def heights(fine: Fine, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fine skin's height over the base along its normals and where it is known. `hi` is the fine skin's vertices on the
    subdivided topology, or as `skin.hi.glb` stores them (one per vertex and UV, in the order `meshio.write_glb` splits)."""
    hi = np.asarray(hi, np.float64)
    if len(hi) != len(fine.vertices):
        pairs = np.stack([fine.faces.reshape(-1), fine.face_uv.reshape(-1)], axis=1)
        unique = np.unique(pairs, axis=0)
        if len(unique) != len(hi):
            raise ValueError(f"The fine skin has {len(hi)} vertices; this base subdivided gives {len(fine.vertices)} "
                             f"({len(unique)} split by UV): it was not made from this skin.")
        on = np.zeros_like(fine.vertices)
        on[unique[:, 0]] = hi
        hi = on
    off = hi - fine.vertices
    h = np.einsum("ij,ij->i", off, fine.normals)
    if np.percentile(np.linalg.norm(off - h[:, None] * fine.normals, axis=1), 99) > 1e-4:
        raise ValueError("The fine skin does not lie along this base's normals: it was not made from this skin.")
    return h, np.abs(h) >= KNOWN_M


def _edges(F: np.ndarray) -> np.ndarray:
    return np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)


def largest_step(h: np.ndarray, F: np.ndarray) -> float:
    """The largest height difference across an edge (metres)."""
    e = _edges(F)
    return float(np.abs(h[e[:, 0]] - h[e[:, 1]]).max()) if len(e) else 0.0


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _fill_holes(fine: Fine, h: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unknown pieces smaller than HOLE_M2 inside the known (a ray that missed, a height that crossed zero on a vertex) are
    known: their height the mean of their neighbours', filled inward."""
    from scipy.sparse.csgraph import connected_components

    from anatomy.math.laplacian import mass

    unknown = np.flatnonzero(~known)
    if not len(unknown):
        return h, known
    A = solver.adjacency(len(h), fine.faces)
    sub = A[unknown][:, unknown]
    count, label = connected_components(sub, directed=False)
    area = np.bincount(label, weights=mass(fine.vertices, fine.faces).diagonal()[unknown], minlength=count)
    holes = unknown[area[label] < HOLE_M2]
    if not len(holes):
        return h, known
    h = h.copy()
    h[holes] = 0.0
    w = known.astype(np.float64)
    Ah = A[holes]
    for _ in range(HOLE_ROUNDS):
        num, den = Ah @ (w * h), Ah @ w
        got = den > 0
        h[holes[got]] = num[got] / den[got]
        w[holes[got]] = 1.0
    known = known.copy()
    known[holes] = True
    return h, known


def clean(fine: Fine, h: np.ndarray, known: np.ndarray, *, smooth: float = SMOOTH_M, band: float = BAND_M
          ) -> tuple[np.ndarray, dict[str, float]]:
    """The height holding only relief: the known neighbourhood's average (width `smooth`) taken out, faded to nothing over
    `band` toward the unknown and the held parts, and scaled by `fine.allowed`. Returns it and what was taken out (mm)."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import factorized

    from anatomy.math.laplacian import edge_weights, mass

    V, F = fine.vertices, fine.faces
    before = largest_step(np.where(known, h, 0.0), F)
    h, known = _fill_holes(fine, np.asarray(h, np.float64), np.asarray(known, bool))
    # a break: the height jumps across an edge steeper than BREAK_SLOPE (a ray that met another layer, a crumb): both ends
    # count as unknown, so the relief fades away from it
    e = _edges(F)
    length = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    jump = known[e[:, 0]] & known[e[:, 1]] & (np.abs(h[e[:, 0]] - h[e[:, 1]]) > BREAK_SLOPE * length)
    broken = np.unique(e[jump])
    known = known.copy()
    known[broken] = False
    w = (known & (fine.allowed > 0)).astype(np.float64)
    # the average spreads only through the known: across what was not measured, a jump or a held part, each side is
    # averaged on its own (a patch the solve stood off, seen through a gap, would otherwise leave half its step as a ridge)
    W = sp.diags(w) @ edge_weights(V, F, clamp=True) @ sp.diags(w)
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    M = mass(V, F)
    # implicit heat diffusion for time t spreads like a Gaussian of variance 2t
    solve = factorized((M + 0.5 * smooth ** 2 * L).tocsc())
    num, den = solve(M @ (w * h)), solve(M @ w)
    average = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    hp = np.where(w > 0, h - average, 0.0)
    if GRAIN_M > 0:  # the grain under GRAIN_M taken out too: the mold's crumbs and lumps, never a form of the body
        fine_solve = factorized((M + 0.5 * GRAIN_M ** 2 * L).tocsc())
        hp = np.where(w > 0, fine_solve(M @ (w * hp)) / np.maximum(fine_solve(M @ w), 1e-6), 0.0)
    # geodesic distance (along edges) from the unknown, and from the held parts, up to where the fades end
    G = sp.coo_matrix((length, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()

    def distance(sources: np.ndarray, limit: float) -> np.ndarray:
        if not len(sources):
            return np.full(len(V), np.inf)
        return dijkstra(G, directed=False, indices=sources, min_only=True, limit=limit)

    fade = _smoothstep(distance(np.flatnonzero(w == 0), band) / band)
    fade *= _smoothstep((distance(np.flatnonzero(fine.allowed <= 0), HELD_CLEAR_M + HELD_BAND_M) - HELD_CLEAR_M) / HELD_BAND_M)
    out = hp * fade * np.clip(fine.allowed, 0.0, 1.0)
    raised = np.abs(out) >= KNOWN_M
    relief_mm = float(np.abs(out[raised]).mean() * 1000.0) if raised.any() else 0.0
    # the base's own surface is the solve's choice, the subdivision's pull inward is not: its smooth part goes back in
    # everywhere (the average above took it out of the measured height with the solve's offset)
    back = np.zeros(len(V))
    if fine.shrink is not None:
        Wall = edge_weights(V, F, clamp=True)
        whole = factorized((M + 0.5 * smooth ** 2 * (sp.diags(np.asarray(Wall.sum(axis=1)).ravel()) - Wall)).tocsc())
        back = whole(M @ fine.shrink)
        out = out + back
    kept = w > 0
    info = {
        "knownShare": float(kept.mean()), "brokenVertices": int(len(broken)),
        "shrinkBackMm": float(np.abs(back).mean() * 1000.0), "raised": int(raised.sum()), "reliefMeanMm": relief_mm,
        "smoothTakenMm": float(np.abs(average[kept]).mean() * 1000.0) if kept.any() else 0.0,
        "fadedMm": float(np.abs(hp - out)[kept].mean() * 1000.0) if kept.any() else 0.0,
        "heldTakenMm": float(np.abs(h[np.asarray(known, bool) & (fine.allowed <= 0)]).mean() * 1000.0)
        if (np.asarray(known, bool) & (fine.allowed <= 0)).any() else 0.0,
        "heightMinMm": float(out.min() * 1000.0), "heightMaxMm": float(out.max() * 1000.0),
        "stepBeforeMm": before * 1000.0, "stepAfterMm": largest_step(out, F) * 1000.0,
    }
    return out, info


def fit(fine: Fine, d: np.ndarray, measured: np.ndarray, *, grain: float = GRAIN_M, fade: float = BAND_M,
        outlier: float = OUTLIER_M) -> tuple[np.ndarray, dict[str, float]]:
    """The fine surface's height over `fine` (the base subdivided twice) where the mold is followed in full: one sparse
    least-squares fit of a height field h,

        sum_i a_i w_i (h_i - d_i)^2 + lam h' L h + mu sum_i a_i (1 - w_i) (h_i - b_i)^2,

    with d the mold's offset measured along the normals, w its weight (measured, `fine.allowed`'s share: trust and the held
    parts), L the cotangent membrane, lam = grain^2 / 2 (the fit follows the mold down to about `grain`: a body's forms in full,
    the mold's lumps and crumbs not), b the base's own surface where nothing was measured (the subdivision's pull inward
    smoothed over SMOOTH_M, as `clean` puts it back) and mu = lam / fade^2 (an offset not measured dies away over `fade`).
    Before the fit a jump steeper than BREAK_SLOPE across an edge drops both its ends; after a first fit a measurement more
    than `outlier` off it (a crumb, a fold, a hair the ray test let through) is dropped and the fit made again. a: vertex areas.
    Returns h and the numbers (mm)."""
    from scipy.sparse.linalg import factorized

    from anatomy.math.laplacian import edge_weights, mass

    V, F = fine.vertices, fine.faces
    d = np.asarray(d, np.float64)
    measured = np.asarray(measured, bool)
    e = _edges(F)
    length = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    jump = measured[e[:, 0]] & measured[e[:, 1]] & (np.abs(d[e[:, 0]] - d[e[:, 1]]) > BREAK_SLOPE * length)
    broken = np.unique(e[jump])
    use = measured.copy()
    use[broken] = False
    W = edge_weights(V, F, clamp=True)
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    M = mass(V, F)
    a = M.diagonal()
    lam = 0.5 * grain ** 2
    mu = lam / fade ** 2
    # the base's own surface: the subdivision's pull inward, smoothed (its edge-scale part would put the facets back)
    back = np.zeros(len(V))
    if fine.shrink is not None:  # smoothed as a vector: across a thin blade (an ear) the two faces' pulls cancel, never
        # pushing one face through the other
        pull = factorized((M + 0.5 * SMOOTH_M ** 2 * L).tocsc())(M @ (fine.shrink[:, None] * fine.normals))
        back = np.einsum("ij,ij->i", pull, fine.normals)
    share = np.clip(fine.allowed, 0.0, 1.0)
    adjacency = solver.adjacency(len(V), F)
    stiff = np.zeros(len(V), bool)

    def solve() -> np.ndarray:
        w = np.where(use & ~stiff, share, 0.0)
        pull = np.where(stiff, FIT_HOLD, mu * (1.0 - w))  # where it folded: held on the subdivided surface itself
        target = np.where(stiff, 0.0, back)
        A = sp.diags(a * (w + pull)) + lam * L
        return factorized(A.tocsc())(a * (w * np.where(use, d, 0.0) + pull * target))

    dropped = 0
    for _ in range(2):
        h = solve()
        off = use & (np.abs(d - h) > outlier)
        if not off.any():
            break
        dropped += int(off.sum())
        use &= ~off
    # where moving along the normals turns a triangle over (a crease tighter than the move: the posterior armpit, a lid's
    # fold), the measurements about it are let go and the surface held on the subdivided one there, two rings wider a round
    base_n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    turned_first = None
    for _ in range(FIT_REPAIRS):
        R = V + h[:, None] * fine.normals
        turned = np.einsum("ij,ij->i", np.cross(R[F[:, 1]] - R[F[:, 0]], R[F[:, 2]] - R[F[:, 0]]), base_n) <= 0.0
        turned_first = int(turned.sum()) if turned_first is None else turned_first
        if not turned.any():
            break
        grow = np.zeros(len(V), bool)
        grow[F[turned].ravel()] = True
        for _ in range(2):
            grow |= (adjacency @ grow.astype(np.float64)) > 0
        stiff |= grow
        h = solve()
    R = V + h[:, None] * fine.normals
    turned_left = int((np.einsum("ij,ij->i", np.cross(R[F[:, 1]] - R[F[:, 0]], R[F[:, 2]] - R[F[:, 0]]), base_n) <= 0.0).sum())
    data = use & (share > 0.5) & ~stiff
    r = np.abs(d - h)[data] * 1000.0
    info = {"measuredShare": float(measured.mean()), "brokenVertices": int(len(broken)), "outliers": dropped,
            "turnedFirst": turned_first or 0, "turnedLeft": turned_left, "stiffened": int(stiff.sum()),
            "followed": int(data.sum()), "residualMeanMm": float(r.mean()) if len(r) else 0.0,
            "residualP95Mm": float(np.percentile(r, 95)) if len(r) else 0.0,
            "shrinkBackMm": float(np.abs(back).mean() * 1000.0),
            "heightMinMm": float(h.min() * 1000.0), "heightMaxMm": float(h.max() * 1000.0),
            "stepBeforeMm": largest_step(np.where(measured, d, 0.0), F) * 1000.0, "stepAfterMm": largest_step(h, F) * 1000.0,
            "slopeMax": float((np.abs(h[e[:, 0]] - h[e[:, 1]]) / np.maximum(length, 1e-12)).max())}
    return h, info


def tangents(V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Per UV vertex (T, 4): the direction of +u on the surface (area-weighted over its triangles, made normal to its vertex's
    normal), w = +1 where cross(normal, tangent) runs along +v and -1 on a mirrored UV island."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    uv = np.asarray(uv, np.float64)
    FUV = np.asarray(FUV, np.int64)
    p, t = V[F], uv[FUV]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    du = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv[:, None]   # dP/du
    dv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv[:, None]   # dP/dv
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)  # noqa: E731
    su, sv = unit(du) * area[:, None], unit(dv) * area[:, None]
    T = np.zeros((len(uv), 3))
    Bv = np.zeros((len(uv), 3))
    for k in range(3):
        np.add.at(T, FUV[:, k], su)
        np.add.at(Bv, FUV[:, k], sv)
    vertex = np.zeros(len(uv), np.int64)
    vertex[FUV.reshape(-1)] = F.reshape(-1)
    N = np.asarray(normals, np.float64)[vertex]
    T = T - N * np.einsum("ij,ij->i", T, N)[:, None]
    bad = np.linalg.norm(T, axis=1) < 1e-12
    if bad.any():  # no UV gradient: any direction in the tangent plane
        pick = np.where(np.abs(N[bad, 0])[:, None] < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        T[bad] = pick - N[bad] * np.einsum("ij,ij->i", pick, N[bad])[:, None]
    T = unit(T)
    w = np.where(np.einsum("ij,ij->i", np.cross(N, T), Bv) < 0.0, -1.0, 1.0)
    return np.concatenate([T, w[:, None]], axis=1)


def _rotate(v: np.ndarray, a: np.ndarray, b: np.ndarray, limit: float, keep: np.ndarray | float = 1.0
            ) -> tuple[np.ndarray, np.ndarray]:
    """`v` turned by the turn that takes unit `a` to unit `b`, at most `limit` radians and only its `keep` share; and the turn's
    angle (unlimited)."""
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(s, np.einsum("ij,ij->i", a, b))
    k = axis / np.maximum(s, 1e-30)[:, None]
    th = np.minimum(angle, limit) * keep
    c, sn = np.cos(th)[:, None], np.sin(th)[:, None]
    out = v * c + np.cross(k, v) * sn + k * np.einsum("ij,ij->i", k, v)[:, None] * (1.0 - c)
    return np.where((s > 1e-12)[:, None], out, v), angle


def bake(V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, fine: Fine, height: np.ndarray, size: int = MAP_PX,
         tilt_max_deg: float = TILT_MAX_DEG, surface: bool = False, share: np.ndarray | None = None) -> Map:
    """The normal map of the base raised by `height` (on `fine`), on the base's UVs, against its area-weighted normals and
    `tangents`; texels outside the charts copy the nearest chart texel. By default the map holds only the relief: the turn
    from `fine`'s own normal to the raised one, applied to the base's frame (the base and `fine` differ by smoothing alone).
    With `surface` it holds the raised surface's normal itself in the base's frame: all the finer surface has beyond the
    mesh `V`, its smoothness too (the fine skin, which already carries part of the relief in its geometry). `share` (per vertex
    of `V`, 0..1) keeps only that share of a texel's turn: 0 leaves the map flat (where relief is not allowed). The tilt numbers
    are the turns kept."""
    from anatomy.grow.paint import gutter, rasterise_uv

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    uv = np.asarray(uv, np.float64)
    FUV = np.asarray(FUV, np.int64)
    N = solver.vertex_normals(V, F)
    T4 = tangents(V, F, uv, FUV, N)
    raised = fine.vertices + np.asarray(height, np.float64)[:, None] * fine.normals
    NR = solver.vertex_normals(raised, fine.faces)
    texels = rasterise_uv(fine.uv, fine.face_uv, size)
    image = np.tile(FLAT, (size * size, 1))
    covered = np.zeros(size * size, bool)
    tilts = []
    chunk = 1_000_000
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)  # noqa: E731
    for s in range(0, len(texels.index), chunk):
        index = texels.index[s:s + chunk]
        ff = texels.face[s:s + chunk].astype(np.int64)
        b = texels.bary[s:s + chunk].astype(np.float64)
        tri = fine.faces[ff]
        nb = unit(np.einsum("ij,ijk->ik", b, fine.normals[tri]))
        nr = unit(np.einsum("ij,ijk->ik", b, NR[tri]))
        # the low face and the texel's barycentrics in it, from its UV (the subdivided UVs are the low ones' midpoints)
        lf = fine.parent[ff]
        at = np.einsum("ij,ijk->ik", b, fine.uv[fine.face_uv[ff]])
        t0, t1, t2 = uv[FUV[lf, 0]], uv[FUV[lf, 1]], uv[FUV[lf, 2]]
        d1, d2, dp = t1 - t0, t2 - t0, at - t0
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        det = np.where(np.abs(det) > 1e-18, det, 1e-18)
        l1 = (dp[:, 0] * d2[:, 1] - d2[:, 0] * dp[:, 1]) / det
        l2 = (d1[:, 0] * dp[:, 1] - dp[:, 0] * d1[:, 1]) / det
        lb = np.stack([1.0 - l1 - l2, l1, l2], axis=1)
        # the frame a viewer rebuilds: per corner normal, tangent and cross(normal, tangent) * w, each normalised,
        # interpolated and normalised again
        cn = N[F[lf]]
        ct = T4[FUV[lf]]
        ctx = unit(ct[..., :3].reshape(-1, 3)).reshape(-1, 3, 3)
        cb = np.cross(cn, ctx) * ct[..., 3:4]
        n_low = unit(np.einsum("ij,ijk->ik", lb, cn))
        t_low = unit(np.einsum("ij,ijk->ik", lb, ctx))
        b_low = unit(np.einsum("ij,ijk->ik", lb, cb))
        keep = 1.0 if share is None else np.clip(np.einsum("ij,ij->i", lb, np.asarray(share, np.float64)[F[lf]]), 0.0, 1.0)
        target, angle = _rotate(n_low, n_low if surface else nb, nr, math.radians(tilt_max_deg), keep)
        angle = angle * keep
        frame = np.stack([t_low, b_low, n_low], axis=2)  # columns T, B, N
        local = np.linalg.solve(frame, target[..., None])[..., 0]
        local[:, 2] = np.maximum(local[:, 2], 1e-3)
        local = unit(local)
        image[index] = np.clip(np.rint((local * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        covered[index] = True
        tilts.append(np.degrees(angle))
    image = gutter(image.reshape(size, size, 3), covered.reshape(size, size))
    tilt = np.concatenate(tilts) if tilts else np.zeros(1)
    info = {"texels": int(covered.sum()), "tiltMeanDeg": float(tilt.mean()), "tiltMaxDeg": float(tilt.max()),
            "tiltP999Deg": float(np.percentile(tilt, 99.9)), "tiltLimitedShare": float((tilt > tilt_max_deg).mean()),
            "sizePx": int(size)}
    return Map(image=image, normals=N, tangents=T4, height=np.asarray(height, np.float64), info=info)


def normal_map(V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, hi: np.ndarray, allow: np.ndarray | None = None,
               size: int = MAP_PX) -> Map:
    """The whole of it for a caller holding the solved skin (its vertices `V` and faces `F` on the skin alone, the carrier's
    `uv` and `FUV`), the fine skin's vertices `hi` (`skin.hi.glb`, as stored) and `allow` per vertex (`allowed`)."""
    fine = subdivided(V, F, uv, FUV, allow)
    h, known = heights(fine, hi)
    cleaned, info = clean(fine, h, known)
    out = bake(V, F, uv, FUV, fine, cleaned, size)
    out.info.update(info)
    return out


# ---------------------------------------------------------------------------------------------------------- the fine skin

SEATED = ("eye_l", "eye_r", "eye_socket_l", "eye_socket_r", "lips", "mouth")  # the rig seats the eyeballs, the teeth and
# the tongue against these base vertices to a fraction of a millimetre: the fine skin keeps the base's surface there
PLACE_REACH_M = 0.002  # metres beyond the second level's own vertex a fine vertex's line may meet that surface (else the
# surface's closest point is taken)
FOLD_KEEP = 0.8  # ... each round also keeping this share of the offset there: where the carrier's triangles are tiny (a
# nipple) averaging alone cannot untangle a move of millimetres, letting it go can
FOLD_ROUNDS = 20  # at most this many further rounds where a fine triangle turns over against the base's own
SEAT_BAND_M = 0.006  # metres over which the fine skin turns from the base's surface (on the seated parts) to the smooth one


@dataclass
class FineSkin:
    """The skin one subdivision finer than the base: the base's vertices and one per edge (`source`: each fine vertex as the
    mean of two base vertices, the same one twice for a base vertex), its faces (each base face's four, `face_parent` the
    base face), the carrier's UVs carried likewise, the relief share `allowed`, and `seat` (1 where the fine skin is the
    base's own surface: the seated parts, fading out over SEAT_BAND_M)."""
    vertices: np.ndarray     # (n1, 3)
    faces: np.ndarray        # (4m, 3)
    uv: np.ndarray           # (T1, 2)
    face_uv: np.ndarray      # (4m, 3)
    source: np.ndarray       # (n1, 2) int: base vertex pair
    face_parent: np.ndarray  # (4m,) int: base face
    allowed: np.ndarray      # (n1,)
    seat: np.ndarray         # (n1,)


def base_to_fine(F: np.ndarray, n: int) -> np.ndarray:
    """(n + edges, 2): the base vertex pair of each vertex of `skin.subdivide`'s first level (a base vertex twice, then each
    edge's ends in the order subdivide numbers its edge vertices)."""
    F = np.asarray(F, np.int64)
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    own = np.arange(n)
    return np.concatenate([np.stack([own, own], axis=1), edges])


def carry(source: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Values on the base's vertices (n, ...) carried onto the fine skin's: each fine vertex the mean of its pair. Offsets
    (face shapes, small moves) and weights carry so; ids carry through `source` itself."""
    values = np.asarray(values)
    return 0.5 * (values[source[:, 0]] + values[source[:, 1]])


def seated(regions: dict[str, np.ndarray], ids: np.ndarray) -> np.ndarray:
    """Per vertex of `ids` (the carrier's vertex ids of the mesh), True on the SEATED parts."""
    held = np.concatenate([np.asarray(regions[r], np.int64) for r in SEATED if r in regions] or [np.zeros(0, np.int64)])
    return np.isin(ids, held)


def fine_skin(V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, hi: np.ndarray, seat: np.ndarray,
              allow: np.ndarray | None = None) -> FineSkin:
    """The fine skin of the base skin (`V`, `F`, the carrier's `uv`, `FUV`): every vertex of the first subdivision on the
    second level `hi` (the `skin.hi` surface, (n2, 3) on the subdivided topology: `skin.detail`'s vertices), so the fine skin
    is a sampling of that surface. A vertex lies where the line through its place on the base's own surface (a
    base vertex where the solve put it, an edge's vertex at its middle) along the second level's normal meets that surface:
    Loop subdivision also slides vertices along the surface (up to 15 mm where the base is coarse and uneven), and a vertex
    the rig weighs and the flesh is grown about must stay where the base has it. Where a fine triangle would turn over
    against the base's own, the offsets about it are averaged until none does. On the `seat` parts (per base vertex) it stays on the base's own
    surface, blended into the offset one over SEAT_BAND_M."""
    from scipy.sparse.csgraph import dijkstra

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    a = np.ones(len(V)) if allow is None else np.asarray(allow, np.float64)
    V1, F1, UV1, FUV1, a1 = solver.subdivide(V, F, np.asarray(uv, np.float64), np.asarray(FUV, np.int64), a)
    source = base_to_fine(F, len(V))
    hi = np.asarray(hi, np.float64)
    if len(source) != len(V1) or len(hi) < len(V1):
        raise ValueError("The fine surface was not made from this skin.")
    linear = carry(source, V)
    # the second level's surface, met along its normals from the base's own places
    import open3d as o3d

    _, F2, *_ = solver.subdivide(V1, F1, UV1, FUV1, a1)
    if len(hi) != int(F2.max()) + 1:
        raise ValueError("The fine surface was not made from this skin.")
    N2 = solver.vertex_normals(hi, F2)[:len(V1)]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(hi.astype(np.float32)), o3d.core.Tensor(F2.astype(np.uint32)))
    reach = np.linalg.norm(hi[:len(V1)] - linear, axis=1) + PLACE_REACH_M
    onto = hi[:len(V1)].copy()
    best = np.full(len(V1), np.inf)
    for sign in (1.0, -1.0):
        rays = np.concatenate([linear - sign * 1e-4 * N2, sign * N2], axis=1).astype(np.float32)  # from just behind: a place
        th = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64) - 1e-4  # on the surface is met too
        got = np.isfinite(th) & (np.abs(th) < reach) & (np.abs(th) < best)
        onto[got] = linear[got] + sign * th[got, None] * N2[got]
        best[got] = np.abs(th[got])
    lost = ~np.isfinite(best)  # no hit near: the surface's closest point (never the second level's own slid vertex)
    if lost.any():
        onto[lost] = scene.compute_closest_points(o3d.core.Tensor(linear[lost].astype(np.float32)))["points"].numpy()
    # where a fine triangle turns over against the base's own (a feature narrower than the fine skin's edges: a nipple on
    # the carrier's tiny triangles, a tight crease), the offsets about it are averaged and let go a little until none does:
    # what the fine skin cannot carry there is the normal map's
    D = onto - linear
    A = solver.adjacency(len(V1), F1)
    deg = np.asarray(A.sum(axis=1)).ravel()
    base_n = np.cross(linear[F1[:, 1]] - linear[F1[:, 0]], linear[F1[:, 2]] - linear[F1[:, 0]])
    for _ in range(FOLD_ROUNDS):
        P = linear + D
        n = np.cross(P[F1[:, 1]] - P[F1[:, 0]], P[F1[:, 2]] - P[F1[:, 0]])
        bad = np.einsum("ij,ij->i", n, base_n) <= 0.0
        if not bad.any():
            break
        near = np.zeros(len(V1), bool)
        near[F1[bad].ravel()] = True
        near |= (A @ near.astype(np.float64)) > 0
        D[near] = FOLD_KEEP * ((A @ D + D) / (deg + 1.0)[:, None])[near]
    on = np.asarray(seat, bool)
    at_seat = on[source[:, 0]] & on[source[:, 1]]
    e = _edges(F1)
    length = np.linalg.norm(linear[e[:, 0]] - linear[e[:, 1]], axis=1)
    G = sp.coo_matrix((length, (e[:, 0], e[:, 1])), shape=(len(V1), len(V1))).tocsr()
    dist = dijkstra(G, directed=False, indices=np.flatnonzero(at_seat), min_only=True, limit=SEAT_BAND_M) if at_seat.any() \
        else np.full(len(V1), np.inf)
    smooth = _smoothstep(dist / SEAT_BAND_M)
    P = linear + smooth[:, None] * D
    return FineSkin(P, F1, UV1, FUV1, source, np.arange(len(F1)) % len(F), a1, 1.0 - smooth)


def fine_normal_map(skin: FineSkin, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, hi: np.ndarray, size: int = MAP_PX,
                    flat_held: bool = False) -> Map:
    """The normal map of the second level `hi` (the cleaned `skin.hi` surface on the subdivided topology, or as
    `skin.hi.glb` stores it) against the fine skin's own interpolated normals and tangents: all the second level and the
    relief hold beyond the fine skin's geometry. `F`, `uv`, `FUV` are the base's (the second level's topology is theirs
    subdivided twice)."""
    level2 = subdivided(np.zeros((int(np.asarray(F).max()) + 1, 3)), F, uv, FUV)  # the topology only
    hi = np.asarray(hi, np.float64)
    if len(hi) != len(level2.vertices):
        pairs = np.unique(np.stack([level2.faces.reshape(-1), level2.face_uv.reshape(-1)], axis=1), axis=0)
        if len(pairs) != len(hi):
            raise ValueError("The fine surface was not made from this skin.")
        on = np.zeros((len(level2.vertices), 3))
        on[pairs[:, 0]] = hi
        hi = on
    raised = Fine(hi, level2.faces, level2.uv, level2.face_uv, solver.vertex_normals(hi, level2.faces),
                  np.arange(len(level2.faces)) % len(skin.faces), level2.allowed)
    return bake(skin.vertices, skin.faces, skin.uv, skin.face_uv, raised, np.zeros(len(hi)), size, surface=True,
                share=skin.allowed if flat_held else None)


def fine_from_npz(data: Any, skin_ids: np.ndarray, base: np.ndarray) -> FineSkin:
    """`skin.fine.npz` (grow_skin's: vertices, faces, uvs, face_uvs, source_a/source_b carrier vertex ids, allowed, seat) as a
    FineSkin on the skin's own vertex numbering (`skin_ids`, the carrier's skin region). It must have been made from `base`
    (the skin's vertices, (n, 3) on the skin's numbering): its topology is the base's first subdivision and its seated vertices
    lie on the base's own surface."""
    ids = np.asarray(skin_ids, np.int64)
    local = np.full(int(max(ids.max(), np.max(data["source_a"]), np.max(data["source_b"]))) + 1, -1, np.int64)
    local[ids] = np.arange(len(ids))
    source = np.stack([local[np.asarray(data["source_a"], np.int64)], local[np.asarray(data["source_b"], np.int64)]], axis=1)
    P = np.asarray(data["vertices"], np.float64)
    seat = np.asarray(data["seat"], np.float64)
    if (source < 0).any() or len(P) != len(source) or not np.all(np.isfinite(P)):
        raise ValueError("skin.fine.npz does not fit this skin: its vertices name ones the skin does not have.")
    if not np.array_equal(source[:len(ids)], np.stack([np.arange(len(ids))] * 2, axis=1)):
        raise ValueError("skin.fine.npz does not start with the skin's own vertices: it was not made from this skin.")
    held = seat >= 1.0
    if held.any() and float(np.abs(P[held] - carry(source, base)[held]).max()) > 1e-5:
        raise ValueError("skin.fine.npz's lids and lips are not on this skin's: it was made from another skin run.")
    faces = np.asarray(data["faces"], np.int64)
    return FineSkin(P, faces, np.asarray(data["uvs"], np.float64), np.asarray(data["face_uvs"], np.int64), source,
                    np.asarray(data["face_parent"], np.int64), np.asarray(data["allowed"], np.float64), seat)
