"""The designed loops of the animation mesh (3d-plan.md B2.8): closed polylines on the detailed surface, placed from the
anatomy's landmarks (`aistudio.landmarks/1`, ids in 3d-plan.md §5b), that the quad remesh keeps as edge loops.

Two kinds, every length in mm in the character frame (+Y up, +Z front):
- rings: a geodesic circle about a landmark, or about a short seed polyline (a stadium: the eye's fissure from corner to corner,
  the mouth's slit, the vulva from clitoris through urethra to introitus), at a radius from the local anatomy (the eye's width,
  the mouth's width and lip height, the nostrils' spacing, the head's breadth between the ears, the nipples' spacing, the hips'
  breadth), at least GAP local edges outside the ring inside it (grown, its twin with it, where the surface brings it closer in
  space: the face's hollows). The distance is the heat method's (potpourri3d) from
  the seeds' nearest vertices, Dijkstra over the edges when the solver cannot be built; the ring is its level set at the radius
  (canonical.section on the distance as a fourth coordinate), the longest closed piece, resampled, smoothed and put back on the
  surface;
- sections: the plane through a joint centre across its limb (the bisector of the bones either side), cut with the surface; the
  smallest loop winding the centre is kept (canonical.ring_around) when its length is at most PERIMETER_SLACK times the circle
  of the centre's depth under the skin (else it runs into the next limb or the trunk) and slid along the limb until it is. Joint
  bands are three sections SPACING-spaced (by the depth, at least SPACING local edges): neck (C4/C5), shoulders, elbows, wrists,
  waist (L2/L3), hips, knees, ankles. Every finger and toe joint the skeleton has gets one section.

Sets, in priority order: eyes (lid margin, mid, orbital rim), mouth (lip line, vermilion border, perioral, outer), nostrils, ear
rims, nipples and areolae, the navel, the genitals by sex (introitus, labia minora, labia majora; or glans, shaft base,
scrotum), the anus, the joint bands, the digits. A set whose landmark is missing is skipped and logged.

`resolve` then keeps the loops apart: two loops closer than SPACING local edges would compete for the mesh's vertices (one could
not be an edge loop beside the other); the design keeps them GAP apart, so they hold SPACING on a mesh coarser than designed.
Rings of one set: the outer one is dropped. Loops of two sets: the larger ring that can shrink without coming within the spacing
of a ring of its own set is remade at SHRINK times its radius (its left/right twin with it, so the face stays symmetric), at most
MAX_SHRINKS times; else the loop of the set with more loops is dropped (the later one when they have as many: each feature keeps
its main ring). A dropped loop's twin is dropped with it, so the topology stays symmetric. A loop shorter than MIN_EDGES local
edges (the design: MIN_EDGES · GAP / SPACING) cannot be an edge loop and is dropped. Every shrink and drop is a log line. The
local edge comes from the caller (`edge_at`: the remesh target and density field).

`density(points)` designs the remesh density boosts ({point, radius, scale}): the face, the hands, the feet and the genitals.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from anatomy.plan.canonical import ring_around, section

SPACING = 1.5  # loops lie at least this many local edges apart (closer, an edge loop could not run beside the other)
GAP = 2.0  # rings of one set are made this many local edges apart in space: SPACING still holds on a mesh GAP / SPACING coarser
GROW = 1.05  # a ring closer than GAP to the ring inside it grows by this factor at a time,
MAX_GROW = 1.5  # to at most this share of its radius
MIN_EDGES = 8  # a loop shorter than this many local edges is too small to be an edge loop
RING_EDGE = 1 / 8  # a ring is drawn on its patch of the surface refined until an edge is at most this share of its radius
RING_REFINE = 3  # ... by at most this many midpoint subdivisions (each quarters the triangles)
SHRINK = 0.85
MAX_SHRINKS = 4
PERIMETER_SLACK = 2.2
BAND_SPACING = 0.4  # joint band rings apart, as a share of the joint's depth under the skin
SLIDE_STEP = 0.05  # a section slides along its bone in steps of this share of the bone
SLIDE_MAX = 0.45  # ... at most this share
DIGIT_SLIDE_MAX = 0.4
RESAMPLE_MM = 1.5
MIN_POINTS = 24
MAX_POINTS = 192
SEED_STEP_MM = 1.0

# (group, centre joint, previous joint, next joint, ring offsets in band spacings, slides distally until the rings are clean)
BANDS: tuple[tuple[str, str, str | None, str | None, tuple[int, ...], bool, bool], ...] = (
    # group, centre, prev, next, offsets, sided, slides
    ("neck", "c4_c5", "c7_t1", "atlanto_occipital", (-1, 0, 1), False, False),
    ("shoulder", "glenohumeral", None, "humeroulnar", (-1, 0, 1), True, True),
    ("elbow", "humeroulnar", "glenohumeral", "wrist", (-1, 0, 1), True, False),
    ("wrist", "wrist", "humeroulnar", None, (-2, -1, 0), True, False),
    ("waist", "l2_l3", "lumbosacral", "t12_l1", (-1, 0, 1), False, False),
    ("hip", "hip", None, "knee", (-1, 0, 1), True, True),
    ("knee", "knee", "hip", "ankle", (-1, 0, 1), True, False),
    ("ankle", "ankle", "knee", None, (-2, -1, 0), True, False),
)

# Every finger and toe joint, its next joint along the digit (None: the last).
DIGIT_NEXT: dict[str, str | None] = {
    "mcp1": "ip1", "ip1": None,
    **{f"mcp{k}": f"pip{k}" for k in range(2, 6)}, **{f"pip{k}": f"dip{k}" for k in range(2, 6)},
    **{f"dip{k}": None for k in range(2, 6)},
    "mtp1": "ip_toe1", "ip_toe1": None,
    **{f"mtp{k}": f"pip_toe{k}" for k in range(2, 6)}, **{f"pip_toe{k}": f"dip_toe{k}" for k in range(2, 6)},
    **{f"dip_toe{k}": None for k in range(2, 6)},
}
DIGIT_PREV: dict[str, str] = {v: k for k, v in DIGIT_NEXT.items() if v}
SIDED = re.compile(r"^(.+)_(L|R)$")


@dataclass(eq=False)
class Loop:
    """One designed loop: `points` (k, 3) mm, closed (the last joins the first); `make(scale)` remakes a ring at a share of its
    radius (None for a section)."""
    id: str
    region: str
    group: str
    kind: str
    points: np.ndarray
    radius: float
    make: Callable[[float], np.ndarray | None] | None = None
    scale: float = 1.0
    shrinks: int = 0

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.roll(self.points, -1, axis=0) - self.points, axis=1).sum())

    @property
    def centre(self) -> np.ndarray:
        return self.points.mean(axis=0)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def resample(loop: np.ndarray, step: float = RESAMPLE_MM) -> np.ndarray:
    """The closed polyline at even arc length, about `step` apart (MIN_POINTS to MAX_POINTS points)."""
    loop = np.asarray(loop, np.float64)
    seg = np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1)
    total = float(seg.sum())
    if total <= 0:
        return loop
    n = int(np.clip(round(total / step), MIN_POINTS, MAX_POINTS))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(n) * total / n
    i = np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(loop) - 1)
    frac = (t - s[i]) / np.maximum(seg[i], 1e-12)
    return loop[i] + frac[:, None] * (loop[(i + 1) % len(loop)] - loop[i])


def _polyline(points: np.ndarray, step: float = SEED_STEP_MM) -> np.ndarray:
    """An open polyline sampled at most `step` apart (one point stays one point)."""
    points = np.atleast_2d(np.asarray(points, np.float64))
    if len(points) == 1:
        return points
    out = []
    for p, q in zip(points, points[1:]):
        count = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
        out.append(p + (q - p) * (np.arange(count) / count)[:, None])
    out.append(points[-1:])
    return np.concatenate(out)


class Surface:
    """The detailed surface the loops are designed on (vertices mm, triangles)."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        from scipy.sparse import coo_matrix
        from scipy.spatial import cKDTree

        from anatomy.ops.raycast import make_scene

        self.V = np.ascontiguousarray(V, np.float64)
        self.F = np.ascontiguousarray(F, np.int64)
        e = np.unique(np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), axis=1), axis=0)
        w = np.linalg.norm(self.V[e[:, 0]] - self.V[e[:, 1]], axis=1) + 1e-9
        n = len(self.V)
        self.graph = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                                shape=(n, n)).tocsr()
        self.tree = cKDTree(self.V)
        self.scene = make_scene(self.V, self.F)
        self.edge = float(w.mean())
        self._heat: Any = None

    def closest(self, points: np.ndarray) -> np.ndarray:
        from anatomy.ops.remesh import project

        return project(self.scene, np.atleast_2d(np.asarray(points, np.float64)))[0]

    def depth(self, point: np.ndarray) -> float:
        """How far the point lies from the surface."""
        return float(np.linalg.norm(self.closest(point)[0] - np.asarray(point, np.float64)))

    def _solver(self) -> Any:
        if self._heat is None:
            try:
                import potpourri3d as pp3d

                self._heat = pp3d.MeshHeatMethodDistanceSolver(self.V, self.F)
            except Exception:  # noqa: BLE001 - no solver (not installed, or the mesh is not manifold): Dijkstra instead
                self._heat = False
        return self._heat or None

    def distance(self, seeds: np.ndarray, limit: float) -> np.ndarray:
        """Per vertex its geodesic distance from the seed vertices (beyond `limit` may read as a large number)."""
        seeds = np.unique(np.asarray(seeds, np.int64))
        solver = self._solver()
        if solver is not None:
            try:
                d = np.asarray(solver.compute_distance_multisource([int(s) for s in seeds]), np.float64)
                if np.isfinite(d[seeds]).all():
                    return np.where(np.isfinite(d), d, 4 * limit)
            except Exception:  # noqa: BLE001 - a failed solve falls back to Dijkstra
                pass
        from scipy.sparse.csgraph import dijkstra

        d = dijkstra(self.graph, indices=seeds, min_only=True, limit=limit)
        return np.where(np.isfinite(d), d, 4 * limit)

    def patch(self, points: np.ndarray, reach: float, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """The surface within `reach` of the points (with two edges to spare), refined by midpoint subdivision until an edge is at
        most RING_EDGE of `radius` (at most RING_REFINE times): a small ring on a coarse surface keeps its shape and its centre."""
        import igl

        near = np.unique(np.concatenate([np.asarray(i, np.int64) for i in self.tree.query_ball_point(points, reach + 2.0 * self.edge)]))
        inside = np.zeros(len(self.V), bool)
        inside[near] = True
        faces = self.F[inside[self.F].all(axis=1)]
        used = np.unique(faces)
        remap = np.full(len(self.V), -1, np.int64)
        remap[used] = np.arange(len(used))
        V, F = self.V[used], remap[faces]
        edge = self.edge
        for _ in range(RING_REFINE):
            if edge <= RING_EDGE * radius or not len(F):
                break
            V, F = igl.upsample(np.ascontiguousarray(V), np.ascontiguousarray(F, np.int64))
            edge *= 0.5
        return np.ascontiguousarray(V, np.float64), np.ascontiguousarray(F, np.int64)

    def ring(self, seeds: np.ndarray, radius: float) -> np.ndarray | None:
        """The geodesic circle at `radius` about the seed polyline (projected onto the surface), or None. It is drawn on the seeds'
        refined patch (`patch`): the distance is measured from the vertices nearest the seeds there, so the circle keeps its
        centre and shape at a radius of a few of the surface's own edges."""
        if radius <= 0:
            return None
        from scipy.spatial import cKDTree

        points = self.closest(_polyline(seeds))
        reach = 1.6 * radius + 1.0
        V, F = self.patch(points, reach, radius)
        if not len(F):
            return None
        index = np.unique(cKDTree(V).query(points)[1])
        d = patch_distance(V, F, index, reach)
        V4 = np.concatenate([(d - radius)[:, None], V], axis=1)
        pieces = [p[:, 1:] for p in section(V4, F, np.zeros(4), np.array([1.0, 0.0, 0.0, 0.0]))]
        if not pieces:
            return None
        best = resample(max(pieces, key=lambda p: float(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).sum())))
        for _ in range(2):
            best = 0.5 * best + 0.25 * (np.roll(best, 1, axis=0) + np.roll(best, -1, axis=0))
            best = self.closest(best)
        return best

    def section(self, origin: np.ndarray, normal: np.ndarray, nearest: bool = False) -> np.ndarray | None:
        """The plane through `origin` across `normal` cut with the surface: the smallest loop winding the origin, or (`nearest`)
        the loop nearest the origin; None when there is none."""
        if nearest:
            loops = section(self.V, self.F, np.asarray(origin, np.float64), _unit(np.asarray(normal, np.float64)))
            if not loops:
                return None
            loop = min(loops, key=lambda p: float(np.linalg.norm(p - origin, axis=1).min()))
        else:
            loop = ring_around(self.V, self.F, np.asarray(origin, np.float64), np.asarray(normal, np.float64))
        return None if loop is None else resample(loop)


def patch_distance(V: np.ndarray, F: np.ndarray, seeds: np.ndarray, limit: float) -> np.ndarray:
    """Per vertex of a patch its geodesic distance from the seed vertices: the heat method, else Dijkstra over the edges (beyond
    `limit` may read as a large number)."""
    try:
        import potpourri3d as pp3d

        d = np.asarray(pp3d.MeshHeatMethodDistanceSolver(V, F).compute_distance_multisource([int(x) for x in seeds]), np.float64)
        if np.isfinite(d[seeds]).all():
            return np.where(np.isfinite(d), d, 4 * limit)
    except Exception:  # noqa: BLE001 - not manifold, or no solver: Dijkstra instead
        pass
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + 1e-9
    n = len(V)
    graph = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n)).tocsr()
    d = dijkstra(graph, indices=seeds, min_only=True, limit=limit)
    return np.where(np.isfinite(d), d, 4 * limit)


def _length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())


def _stadium(a: np.ndarray, b: np.ndarray, radius: float, reach: float) -> np.ndarray:
    """Seeds for a ring that reaches `reach` beyond the points a and b along their line at `radius`: the segment a–b shortened
    by radius − reach at each end (its midpoint when that leaves nothing)."""
    u = b - a
    span = float(np.linalg.norm(u))
    cut = radius - reach
    if span < 1e-6 or 2 * cut >= span:
        return ((a + b) / 2)[None]
    u = u / span
    return np.stack([a + cut * u, b - cut * u])


class Designer:
    """Designs the loops of one surface from its landmarks (see the module docstring)."""

    def __init__(self, surface: Surface, points: dict[str, np.ndarray], joints: set[str], edge_at: Callable[[np.ndarray], float],
                 log: Callable[[str], None]):
        self.s = surface
        self.p = points
        self.joints = joints
        self.edge_at = edge_at
        self.log = log
        self.loops: list[Loop] = []

    def need(self, what: str, *ids: str) -> list[np.ndarray] | None:
        missing = [i for i in ids if i not in self.p]
        if missing:
            self.log(f"{what}: no landmark {', '.join(missing)}; skipped")
            return None
        return [self.p[i] for i in ids]

    def gap(self, at: np.ndarray) -> float:
        return GAP * float(self.edge_at(at))

    def add_ring(self, id: str, region: str, group: str, seeds: Callable[[float], np.ndarray], radius: float) -> bool:
        """A ring of `group` at `radius` (its seeds and radius scale together), grown while it lies closer than GAP local edges in
        space to a ring made before it in its group (from its twin's scale when the twin was made first; a twin smaller than it
        grows with it)."""
        from scipy.spatial import cKDTree

        def make(scale: float) -> np.ndarray | None:
            return self.s.ring(seeds(scale), radius * scale)

        pair = next((x for x in self.loops if x.id == twin(id) != id), None)
        start = scale = pair.scale if pair is not None else 1.0
        points = make(scale)
        if points is None:
            self.log(f"{id}: no closed ring at {radius * scale:.1f} mm; dropped")
            return False
        inner = [x for x in self.loops if x.group == group]
        near = None
        while inner:
            tree = cKDTree(resample(points, step=0.5 * RESAMPLE_MM))
            gaps = [(float(tree.query(_samples(x))[0].min()), x) for x in inner]
            d, near = min(gaps, key=lambda g: g[0])
            limit = GAP * min(float(self.edge_at(points.mean(axis=0))), float(self.edge_at(near.centre)))
            grown = make(scale * GROW) if d < limit and scale * GROW <= MAX_GROW else None
            if grown is None:
                break
            scale, points = scale * GROW, grown
        if scale > start and near is not None:
            self.log(f"{id}: grown to {scale:.2f} of its radius, {GAP:g} edges outside {near.id}")
        self.loops.append(Loop(id, region, group, "ring", points, radius, make, scale))
        if pair is not None and scale > pair.scale and pair.make is not None:
            again = pair.make(scale)
            if again is not None:
                pair.points, pair.scale = again, scale
                self.log(f"{pair.id}: grown with its twin to {scale:.2f} of its radius")
        return True

    def add_section(self, id: str, region: str, group: str, points: np.ndarray) -> None:
        self.loops.append(Loop(id, region, group, "section", points, 0.5 * _length(points) / math.pi))

    def clean_section(self, origin: np.ndarray, axis: np.ndarray) -> np.ndarray | None:
        """The section through `origin` across `axis` when it rings only this limb (PERIMETER_SLACK), else None."""
        loop = self.s.section(origin, axis)
        if loop is None:
            return None
        depth = self.s.depth(origin)
        if depth <= 0 or _length(loop) > PERIMETER_SLACK * 2 * math.pi * depth:
            return None
        return loop

    # ---- the face ----

    def eyes(self) -> None:
        for side in "LR":
            got = self.need(f"eye_{side}", f"eye_inner_{side}", f"eye_outer_{side}")
            if not got:
                continue
            inner, outer = got
            w = float(np.linalg.norm(outer - inner))
            g = self.gap((inner + outer) / 2)
            # (radius, reach beyond the corners: medial, lateral)
            r1, m1, l1 = max(0.18 * w, 0.6 * g), 0.0, 0.0
            r2, m2, l2 = r1 + max(0.22 * w, g), max(0.15 * w, g), max(0.25 * w, g)
            r3, m3, l3 = r2 + max(0.25 * w, g), m2 + max(0.15 * w, g), l2 + max(0.25 * w, g)
            for name, r, m, l in (("lid", r1, m1, l1), ("mid", r2, m2, l2), ("orbit", r3, m3, l3)):
                u = _unit(outer - inner)

                def seeds(scale: float, r=r, m=m, l=l, u=u, inner=inner, outer=outer) -> np.ndarray:
                    a = inner + (r - m) * scale * u
                    b = outer - (r - l) * scale * u
                    return ((a + b) / 2)[None] if (b - a) @ u <= 0 else np.stack([a, b])

                if not self.add_ring(f"eye_{side}.{name}", "eye", f"eye_{side}", seeds, r):
                    break

    def mouth(self) -> None:
        got = self.need("mouth", "mouth_corner_L", "mouth_corner_R")
        if not got:
            return
        left, right = got
        w = float(np.linalg.norm(left - right))
        lips = [self.p[i] for i in ("lip_upper", "lip_lower") if i in self.p]
        height = float(np.linalg.norm(lips[0] - lips[1])) if len(lips) == 2 else 0.3 * w
        g = self.gap((left + right) / 2)
        r1, m1 = max(0.1 * w, g), 0.0
        r2, m2 = max(0.5 * height, r1 + g), max(0.05 * w, g)
        r3, m3 = r2 + max(0.15 * w, g), m2 + max(0.1 * w, g)
        r4, m4 = r3 + max(0.15 * w, g), m3 + max(0.15 * w, g)
        for name, r, m in (("lip_line", r1, m1), ("vermilion", r2, m2), ("perioral", r3, m3), ("outer", r4, m4)):
            if not self.add_ring(f"mouth.{name}", "mouth", "mouth", lambda k, r=r, m=m: _stadium(right, left, r * k, m * k), r):
                break

    def nostrils(self) -> None:
        got = self.need("nostrils", "nostril_L", "nostril_R")
        if not got:
            return
        spacing = float(np.linalg.norm(got[0] - got[1]))
        for side, at in zip("LR", got):
            r = max(0.22 * spacing, self.gap(at))
            self.add_ring(f"nostril_{side}", "nose", f"nostril_{side}", lambda k, at=at: at[None], r)

    def ears(self) -> None:
        got = self.need("ears", "ear_L", "ear_R")
        if not got:
            return
        breadth = float(np.linalg.norm(got[0] - got[1]))
        for side, at in zip("LR", got):
            self.add_ring(f"ear_{side}.rim", "ear", f"ear_{side}", lambda k, at=at: at[None], 0.2 * breadth)

    # ---- the trunk ----

    def breasts(self) -> None:
        got = self.need("nipples", "nipple_L", "nipple_R")
        if not got:
            return
        d = float(np.linalg.norm(got[0] - got[1]))
        for side, at in zip("LR", got):
            g = self.gap(at)
            r1 = max(0.03 * d, g)
            r2 = r1 + max(0.06 * d, g)
            if self.add_ring(f"nipple_{side}", "breast", f"breast_{side}", lambda k, at=at: at[None], r1):
                self.add_ring(f"areola_{side}", "breast", f"breast_{side}", lambda k, at=at: at[None], r2)

    def pelvis_width(self, what: str) -> float | None:
        got = self.need(what, "joint:hip_L", "joint:hip_R")
        return None if not got else float(np.linalg.norm(got[0] - got[1]))

    def navel(self) -> None:
        got = self.need("navel", "navel")
        pw = self.pelvis_width("navel") if got else None
        if got and pw:
            self.add_ring("navel", "navel", "navel", lambda k: got[0][None], max(0.06 * pw, self.gap(got[0])))

    def genitals(self) -> None:
        if "introitus" in self.p:
            got = self.need("vulva", "clitoris", "urethra", "introitus")
            pw = self.pelvis_width("vulva") if got else None
            if not got or not pw:
                return
            clitoris, urethra, introitus = got
            g = self.gap(introitus)
            r1 = max(0.05 * pw, g)
            r2 = max(0.09 * pw, r1 + g)
            r3 = r2 + max(0.08 * pw, g)
            if self.add_ring("introitus", "genitals", "vulva", lambda k: introitus[None], r1):
                line = np.stack([clitoris, urethra, introitus])
                if self.add_ring("labia_minora", "genitals", "vulva", lambda k: line, r2):
                    self.add_ring("labia_majora", "genitals", "vulva", lambda k: line, r3)
        elif "glans_tip" in self.p:
            got = self.need("penis", "glans_tip", "penis_base")
            pw = self.pelvis_width("scrotum")
            if got:
                tip, base = got
                axis = tip - base
                span = float(np.linalg.norm(axis))
                axis = _unit(axis)
                # The glans ring (the corona) a quarter of the length from the tip, the shaft ring near the base; each slides
                # toward the shaft's middle until its section rings the shaft alone (within 0.6 of the length of the axis).
                for name, start, way in (("glans", 0.75, -1), ("shaft_base", 0.12, 1)):
                    loop = None
                    for k in range(6):
                        at = base + (start + way * 0.05 * k) * span * axis
                        cut = self.s.section(at, axis, nearest=True)
                        if cut is not None and float(np.linalg.norm(cut - at, axis=1).max()) <= 0.6 * span:
                            loop = cut
                            break
                    if loop is None:
                        self.log(f"{name}: no section rings the shaft alone; dropped")
                    else:
                        self.add_section(name, "genitals", "penis", loop)
            if pw and "scrotum" in self.p:
                at = self.p["scrotum"]
                self.add_ring("scrotum", "genitals", "scrotum", lambda k: at[None], max(0.2 * pw, self.gap(at)))
            elif "scrotum" not in self.p:
                self.log("scrotum: no landmark scrotum; skipped")
        else:
            self.log("genitals: no landmark introitus or glans_tip; skipped")

    def anus(self) -> None:
        got = self.need("anus", "anus")
        pw = self.pelvis_width("anus") if got else None
        if got and pw:
            self.add_ring("anus", "anus", "anus", lambda k: got[0][None], max(0.05 * pw, self.gap(got[0])))

    # ---- the joints ----

    def bands(self) -> None:
        """Joint bands: rings across each limb's axis at the joint and a band spacing either side. A group that slides moves
        distally in steps until every ring is clean; a sided group slides its left and right together, until every ring also
        stays on its own side of the midline between the two joints (a section at the hip that winds round both thighs and the
        pelvis is not a thigh's ring, however short its perimeter) and the two sides' rings keep GAP local edges apart."""
        from scipy.spatial import cKDTree

        for group, centre, prev, nxt, offsets, sided, slides in BANDS:
            frames: dict[str | None, tuple[str, np.ndarray, np.ndarray, float, list[float]]] = {}
            for side in ("L", "R") if sided else (None,):
                suffix = f"_{side}" if side else ""
                name = f"{group}{suffix}"
                got = self.need(name, f"joint:{centre}{suffix}")
                if not got:
                    continue
                c = got[0]
                dirs, bone = [], 0.0
                for other, sign in ((prev, 1.0), (nxt, -1.0)):
                    q = self.p.get(f"joint:{other}{suffix}") if other else None
                    if q is not None and np.linalg.norm(c - q) > 1e-6:
                        dirs.append(sign * _unit(c - q))
                        bone = max(bone, float(np.linalg.norm(c - q)))
                if not dirs:
                    self.log(f"{name}: no neighbouring joint to give its axis; skipped")
                    continue
                axis = _unit(np.sum(dirs, axis=0))
                spacing = max(BAND_SPACING * self.s.depth(c), self.gap(c))
                bases = [0.0] + ([SLIDE_STEP * bone * k for k in range(1, int(SLIDE_MAX / SLIDE_STEP) + 1)] if slides else [])
                frames[side] = (name, c, axis, spacing, bases)
            if not frames:
                continue

            # the midline between a sided group's joints: each side's rings stay on its own side of it
            middle = 0.5 * (frames["L"][1] + frames["R"][1]) if "L" in frames and "R" in frames else None
            across = _unit(frames["L"][1] - frames["R"][1]) if middle is not None else None

            def own_side(side: str | None, ring: np.ndarray | None) -> np.ndarray | None:
                if ring is None or middle is None or across is None:
                    return ring
                reach = (ring - middle) @ across
                return ring if (reach.min() > 0 if side == "L" else reach.max() < 0) else None

            def rings_at(side: str | None, base: float) -> list[np.ndarray | None]:
                _, c, axis, spacing, _ = frames[side]
                return [own_side(side, self.clean_section(c + (base + k * spacing) * axis, axis)) for k in offsets]

            def apart(left: list[np.ndarray | None], right: list[np.ndarray | None]) -> bool:
                a = [r for r in left if r is not None]
                b = [r for r in right if r is not None]
                if not a or not b:
                    return True
                A, B = np.vstack(a), np.vstack(b)
                limit = GAP * max(float(self.edge_at(A.mean(axis=0))), float(self.edge_at(B.mean(axis=0))))
                return float(cKDTree(A).query(B)[0].min()) >= limit

            steps = max(len(frame[4]) for frame in frames.values())
            placed: dict[str | None, list[np.ndarray | None]] | None = None
            for step in range(steps):
                got = {side: rings_at(side, frame[4][min(step, len(frame[4]) - 1)]) for side, frame in frames.items()}
                clean = all(r is not None for rings in got.values() for r in rings)
                if clean and ("L" not in got or "R" not in got or apart(got["L"], got["R"])):
                    placed = got
                    if step:
                        self.log(f"{group}: slid {step} step{'s' if step > 1 else ''} along the bone to keep its rings clean and apart")
                    break
            if placed is None:
                placed = {side: rings_at(side, 0.0) for side in frames}
                for side, rings in placed.items():
                    for k, r in zip(offsets, rings):
                        if r is None:
                            self.log(f"{frames[side][0]}.{offsets.index(k)}: its section runs into the next limb; dropped")
            for side, rings in placed.items():
                name = frames[side][0]
                for index, ring in enumerate(rings):
                    if ring is not None:
                        self.add_section(f"{name}.{index}", group, name, ring)

    def digits(self) -> None:
        present = sorted(j for j in self.joints if (m := SIDED.match(j)) and m.group(1) in DIGIT_NEXT)
        if not present:
            self.log("digits: the skeleton names no finger or toe joints; skipped")
            return
        for jid in present:
            base, side = SIDED.match(jid).groups()  # type: ignore[union-attr]
            got = self.need(jid, f"joint:{jid}")
            if not got:
                continue
            c = got[0]
            nxt, prev = DIGIT_NEXT.get(base), DIGIT_PREV.get(base)
            q_next = self.p.get(f"joint:{nxt}_{side}") if nxt else None
            q_prev = self.p.get(f"joint:{prev}_{side}") if prev else None
            dirs = [_unit(q - c) for q in (q_next,) if q is not None] + [_unit(c - q) for q in (q_prev,) if q is not None]
            if not dirs:
                self.log(f"{jid}: no neighbouring digit joint to give its axis; skipped")
                continue
            axis = _unit(np.sum(dirs, axis=0))
            bone = float(np.linalg.norm((q_next if q_next is not None else q_prev) - c))
            loop = None
            for k in range(int(DIGIT_SLIDE_MAX / SLIDE_STEP) + 1):
                loop = self.clean_section(c + SLIDE_STEP * k * bone * axis, axis)
                if loop is not None:
                    break
            if loop is None:
                self.log(f"{jid}: its section runs into the next digit; dropped")
                continue
            self.add_section(jid, "toe" if "toe" in base or base.startswith("mtp") else "finger", jid, loop)

    def design(self) -> list[Loop]:
        for part in (self.eyes, self.mouth, self.nostrils, self.ears, self.breasts, self.navel, self.genitals, self.anus,
                     self.bands, self.digits):
            part()
        return self.loops


def twin(id: str) -> str:
    return id.replace("_L", "\0").replace("_R", "_L").replace("\0", "_R")


def _samples(loop: Loop) -> np.ndarray:
    return resample(loop.points, step=0.5 * RESAMPLE_MM)


def resolve(loops: list[Loop], edge_at: Callable[[np.ndarray], float], log: Callable[[str], None],
            spacing: float = SPACING) -> list[Loop]:
    """The loops kept `spacing` local edges apart (the module docstring), in their design order."""
    from scipy.spatial import cKDTree

    kept = list(loops)
    least = MIN_EDGES * spacing / SPACING  # the design's margin holds for lengths too
    small = [x for x in kept if x.length < least * float(edge_at(x.centre))]
    for x in small:
        log(f"{x.id}: {x.length:.0f} mm long, under {least:g} edges of the mesh here; dropped")
    ids = {x.id for x in small}
    for x in kept:
        if x.id not in ids and twin(x.id) in ids:
            log(f"{x.id}: dropped with its twin")
            small.append(x)
    kept = [x for x in kept if x not in small]
    by_id = {x.id: x for x in kept}
    samples = {x.id: _samples(x) for x in kept}
    trees = {x.id: cKDTree(samples[x.id]) for x in kept}

    def remake(x: Loop, scale: float) -> bool:
        points = x.make(scale) if x.make else None
        if points is None or _length(points) < least * float(edge_at(points.mean(axis=0))):
            return False
        x.points, x.scale = points, scale
        x.shrinks += 1
        samples[x.id] = _samples(x)
        trees[x.id] = cKDTree(samples[x.id])
        return True

    def collide(a: Loop, b: Loop) -> bool:
        limit = spacing * min(float(edge_at(a.centre)), float(edge_at(b.centre)))
        sa, sb = samples[a.id], samples[b.id]
        if (sa.min(axis=0) - limit > sb.max(axis=0)).any() or (sb.min(axis=0) - limit > sa.max(axis=0)).any():
            return False
        return bool(trees[a.id].query(sb, distance_upper_bound=limit)[0].min() < limit)

    for _ in range(4 * len(kept) + 8):
        hit = next(((a, b) for i, a in enumerate(kept) for b in kept[i + 1:] if collide(a, b)), None)
        if hit is None:
            break
        a, b = hit
        drop: Loop | None = None
        if a.group == b.group:
            drop = b
        else:
            options = sorted((x for x in (a, b) if x.make and x.shrinks < MAX_SHRINKS), key=lambda x: -x.radius * x.scale)
            shrunk = None
            for x in options:
                before = (x.points, x.scale, x.shrinks)
                scale = x.scale * SHRINK
                if not remake(x, scale):
                    continue
                if not any(collide(x, y) for y in kept if y is not x and y.group == x.group):
                    shrunk = x
                    break
                # shrunk into its own set: put back
                x.points, x.scale, x.shrinks = before
                samples[x.id] = _samples(x)
                trees[x.id] = cKDTree(samples[x.id])
            if shrunk is not None:
                x, scale = shrunk, shrunk.scale
                log(f"{x.id}: within {spacing:g} edges of {(b if x is a else a).id}; shrunk to {scale:.2f} of its radius")
                pair = by_id.get(twin(x.id))
                if pair is not None and pair is not x and pair in kept and pair.scale > scale and remake(pair, scale):
                    log(f"{pair.id}: shrunk with its twin to {scale:.2f} of its radius")
                continue
            # neither can shrink: the ring of the set that keeps more rings gives way (each feature keeps its main ring), else the later
            drop = max((a, b), key=lambda x: (sum(1 for y in kept if y.group == x.group), x is b))
        log(f"{drop.id}: within {spacing:g} edges of {(a if drop is b else b).id}; dropped")
        kept.remove(drop)
        # the face and the body stay symmetric: a loop's left or right twin goes with it
        pair = by_id.get(twin(drop.id))
        if pair is not None and pair is not drop and pair in kept:
            log(f"{pair.id}: dropped with its twin")
            kept.remove(pair)
    return kept


def design(V: np.ndarray, F: np.ndarray, points: dict[str, Any], joints: set[str], edge_at: Callable[[np.ndarray], float],
           log: Callable[[str], None], surface: Surface | None = None) -> list[Loop]:
    """The designed loops of the surface (V mm, F) from the landmarks `points` (id -> mm) and the skeleton's joint ids, kept
    from crossing."""
    pts = {k: np.asarray(v, np.float64) for k, v in points.items()}
    designer = Designer(surface or Surface(V, F), pts, set(joints), edge_at, log)
    return resolve(designer.design(), edge_at, log, GAP)


def density(points: dict[str, Any], log: Callable[[str], None] = lambda text: None) -> list[dict[str, Any]]:
    """The remesh density boosts (mm) from the landmarks: the face (3×, over 0.75 of the head's breadth), the hands (3×, over
    1.4 hand lengths, wrist to the middle knuckle; else 0.35 of the forearm), the feet (2×, over the ankle to the second toe's
    knuckle; else 0.35 of the shin) and the genitals (3×, over half the hips' breadth)."""
    p = {k: np.asarray(v, np.float64) for k, v in points.items()}
    out: list[dict[str, Any]] = []

    def boost(point: np.ndarray, radius: float, scale: float) -> None:
        out.append({"point": [float(x) for x in point], "radius": float(radius), "scale": float(scale)})

    face = [p[i] for i in ("eye_inner_L", "eye_inner_R", "mouth_corner_L", "mouth_corner_R", "nostril_L", "nostril_R") if i in p]
    if face and "ear_L" in p and "ear_R" in p:
        boost(np.mean(face, axis=0), 0.75 * float(np.linalg.norm(p["ear_L"] - p["ear_R"])), 3.0)
    else:
        log("density: the face needs eye, mouth or nostril landmarks and both ears; not raised")
    for side in "LR":
        wrist, elbow, knuckle = (p.get(f"joint:{j}_{side}") for j in ("wrist", "humeroulnar", "mcp3"))
        if wrist is not None and knuckle is not None:
            boost((wrist + knuckle) / 2, 1.4 * float(np.linalg.norm(knuckle - wrist)), 3.0)
        elif wrist is not None and elbow is not None:
            boost(wrist + 0.2 * (wrist - elbow), 0.35 * float(np.linalg.norm(wrist - elbow)), 3.0)
        else:
            log(f"density: hand {side} needs its wrist and elbow joints; not raised")
        ankle, knee, toe = (p.get(f"joint:{j}_{side}") for j in ("ankle", "knee", "mtp2"))
        if ankle is not None and toe is not None:
            boost((ankle + toe) / 2, float(np.linalg.norm(toe - ankle)), 2.0)
        elif ankle is not None and knee is not None:
            boost(ankle, 0.35 * float(np.linalg.norm(ankle - knee)), 2.0)
        else:
            log(f"density: foot {side} needs its ankle and knee joints; not raised")
    genital = [p[i] for i in ("clitoris", "urethra", "introitus", "glans_tip", "penis_base", "scrotum") if i in p]
    if genital and "joint:hip_L" in p and "joint:hip_R" in p:
        boost(np.mean(genital, axis=0), 0.5 * float(np.linalg.norm(p["joint:hip_L"] - p["joint:hip_R"])), 3.0)
    else:
        log("density: the genitals need their landmarks and both hip joints; not raised")
    return out
