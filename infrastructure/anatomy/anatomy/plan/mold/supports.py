"""Silhouette supports (docs/design.md §7.2 step 2): our skin sliced every 10 mm of height, each view's mask intervals matched
against ours, every matched edge a support of one part's horizontal slice.

`Slicer(V, F).at(y)` cuts the skin mesh by the plane of height y into `Loop`s (closed curves; points and segments in the
horizontal plane). `Axes` gives the skeleton's centre line of each part (trunk, neck, thigh_L/R, shank_L/R, and the arms as
blockers) at a height, which names the parts a loop holds. In a `View`, a row at height y gives the drawn and our intervals
(`s` = p·right in world mm, the same unit as a loop's support), `groups` merges intervals that overlap into one component, and
`row_edges` turns each component's edges into `Edge`s: a loop owns the component's edge when its own support h(y, d) = max p·d
over the loop equals our mask's edge there (within three pixels), and the support offset is then drawn − ours at that edge.
A loop that holds a part from another body region (an arm joined at the shoulder) owns only the edges it really forms, so an
arm never pulls the trunk. The directions are ±right of each view, 8 distinct angles at 45° (opposite views measure the same
direction twice: the consistency check). `make_supports` lists the offsets of loops that hold one part (or the two legs) as the
inverse fit's `Support`s; `level_deltas` gathers a level's offsets for the coarse dials; `front_profile` / `protrusion_area` read
the side views' bust.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from . import raster, rig

STEP_MM = 10.0  # rows
EDGE_PX = 3.0  # an edge matches our loop's support within this many pixels
MAX_DELTA_MM = 150.0  # a larger drawn − ours offset is a different pose, not a form
MIN_LOOP_POINTS = 8
PARTS = ("trunk", "neck", "thigh_L", "thigh_R", "shank_L", "shank_R")
BLOCKERS = ("arm_L", "arm_R")
TIE_MM = 10.0  # parts whose axes are this close share an edge of a merged loop


# ------------------------------------------------------------------------------------------------------------- slicing


@dataclass
class Loop:
    """One closed curve of a horizontal slice: its points (n, 3) and its segments in the (x, z) plane (a, b: (s, 2))."""
    pts: np.ndarray
    a: np.ndarray
    b: np.ndarray

    @property
    def xz(self) -> np.ndarray:
        return self.pts[:, [0, 2]]

    def contains(self, x: float, z: float) -> bool:
        za, zb = self.a[:, 1], self.b[:, 1]
        straddle = (za > z) != (zb > z)
        if not straddle.any():
            return False
        dz = np.where(straddle, zb - za, 1.0)
        xi = self.a[:, 0] + (z - za) * (self.b[:, 0] - self.a[:, 0]) / dz
        return bool(np.count_nonzero(straddle & (xi > x)) % 2)

    def support(self, dx: float, dz: float) -> float:
        """max over the loop of p·(dx, dz): the support of the slice in that horizontal direction."""
        return float((self.xz @ np.array([dx, dz])).max())

    def extent(self) -> float:
        xz = self.xz
        return float(np.ptp(xz[:, 0]) * np.ptp(xz[:, 1]))


class Slicer:
    """The plane cuts of a triangle mesh (V mm, F): `at(y)` → its loops, largest first."""

    def __init__(self, V, F):
        self.V = np.asarray(V, np.float64)
        self.F = np.asarray(F, np.int64).reshape(-1, 3)
        self.y = self.V[:, 1][self.F]
        self.ymin, self.ymax = self.y.min(1), self.y.max(1)

    def at(self, y: float) -> list[Loop]:
        sel = np.flatnonzero((self.ymin <= y) & (self.ymax > y))
        if sel.size == 0:
            return []
        above = self.y[sel] > y
        cross = above != np.roll(above, -1, axis=1)
        rows, es = np.nonzero(cross)
        ea, eb = self.F[sel[rows], es], self.F[sel[rows], (es + 1) % 3]
        lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
        _, first, inv = np.unique(lo * len(self.V) + hi, return_index=True, return_inverse=True)
        va, vb = self.V[lo[first]], self.V[hi[first]]
        t = (y - va[:, 1]) / (vb[:, 1] - va[:, 1])
        pts = va + t[:, None] * (vb - va)
        segs = np.asarray(inv).reshape(-1, 2)
        m = len(pts)
        graph = sparse.coo_matrix((np.ones(len(segs)), (segs[:, 0], segs[:, 1])), shape=(m, m))
        n, label = csgraph.connected_components(graph, directed=False)
        loops = []
        for k in range(n):
            mine = label == k
            if int(mine.sum()) < MIN_LOOP_POINTS:
                continue
            own = label[segs[:, 0]] == k
            xz = pts[:, [0, 2]]
            loops.append(Loop(pts[mine], xz[segs[own, 0]], xz[segs[own, 1]]))
        loops.sort(key=lambda l: -len(l.pts))
        return loops


def _along(points: Sequence[np.ndarray], y: float) -> tuple[float, float] | None:
    """(x, z) of the polyline (top to bottom) at height y."""
    for p, q in zip(points[:-1], points[1:]):
        hi, lo = max(p[1], q[1]), min(p[1], q[1])
        if lo <= y <= hi and hi > lo:
            t = (p[1] - y) / (p[1] - q[1])
            r = p + t * (q - p)
            return float(r[0]), float(r[2])
    return None


class Axes:
    """The skeleton's centre line of each part. `joints` maps hip_L/R, knee_L/R, ankle_L/R, glenohumeral_L/R, humeroulnar_L/R,
    wrist_L/R and c7_t1 to their centres (mm); `levels` the form's heights (crotch…); `back(y)` the back's z behind the spine."""

    def __init__(self, joints: Mapping[str, np.ndarray], levels: Mapping[str, float], back: Callable[[float], float]):
        self.j = {k: np.asarray(v, np.float64) for k, v in joints.items()}
        self.lv, self.back = levels, back

    def range(self, part: str) -> tuple[float, float]:
        j, lv = self.j, self.lv
        if part == "trunk":
            return lv["crotch"] + 20.0, float(j["c7_t1"][1])
        if part == "neck":
            return float(j["c7_t1"][1]) + 30.0, float(j["c7_t1"][1]) + 80.0
        side = part[-1]
        if part.startswith("thigh"):
            return float(j[f"knee_{side}"][1]) + 20.0, lv["crotch"] - 10.0
        if part.startswith("shank"):
            return float(j[f"ankle_{side}"][1]) + 20.0, float(j[f"knee_{side}"][1]) - 20.0
        return float(j[f"wrist_{side}"][1]), float(j[f"glenohumeral_{side}"][1])  # arm

    def at(self, part: str, y: float) -> tuple[float, float] | None:
        lo, hi = self.range(part)
        if not lo <= y <= hi:
            return None
        j = self.j
        if part == "trunk":
            return 0.0, float(self.back(y)) + 90.0
        if part == "neck":
            return float(j["c7_t1"][0]), float(j["c7_t1"][2]) + 40.0
        side = part[-1]
        chains = {"thigh": ("hip", "knee"), "shank": ("knee", "ankle"), "arm": ("glenohumeral", "humeroulnar", "wrist")}
        names = chains[part.split("_")[0]]
        return _along([j[f"{n}_{side}"] for n in names], y)


# ------------------------------------------------------------------------------------------------------------- views


@dataclass
class View:
    """One view's drawn and our masks with its camera, read in world millimetres."""
    id: str
    cam: dict[str, Any]
    drawn: np.ndarray
    ours: np.ndarray
    right: np.ndarray = field(init=False)
    centre: np.ndarray = field(init=False)
    mm: float = field(init=False)

    def __post_init__(self) -> None:
        self.right = rig.vec(self.cam, "right")
        self.centre = rig.vec(self.cam, "center")
        self.mm = float(self.cam["mmPerPx"])

    @property
    def width(self) -> int:
        return int(self.cam["width"])

    @property
    def height(self) -> int:
        return int(self.cam["height"])

    def row_of(self, y: float) -> int | None:
        v = self.height / 2.0 - (y - self.centre[1]) / self.mm
        j = int(math.floor(v))
        return j if 0 <= j < self.height else None

    def s_of(self, u: float) -> float:
        """p·right of a pixel column edge u."""
        return float(self.centre @ self.right) + (u - self.width / 2.0) * self.mm

    def intervals(self, mask: np.ndarray, y: float) -> list[tuple[float, float]]:
        j = self.row_of(y)
        if j is None:
            return []
        return [(self.s_of(a), self.s_of(b)) for a, b in raster.runs(mask[j])]


def groups(ours: Sequence[tuple[float, float]], drawn: Sequence[tuple[float, float]]) -> list[dict[str, Any]]:
    """Intervals of both masks merged where they overlap: [{o: [...], d: [...], lo, hi}] in order along s."""
    items = sorted([(a, b, "o") for a, b in ours] + [(a, b, "d") for a, b in drawn])
    out: list[dict[str, Any]] = []
    for a, b, kind in items:
        if out and a < out[-1]["hi"]:
            g = out[-1]
            g["hi"] = max(g["hi"], b)
        else:
            g = {"o": [], "d": [], "lo": a, "hi": b}
            out.append(g)
        g[kind].append((a, b))
    return out


@dataclass(frozen=True)
class Edge:
    """One silhouette edge of one loop: direction (dx, dz), our support h (exact, from the loop), drawn − ours offset delta."""
    view: str
    y: float
    loop: int
    dx: float
    dz: float
    h: float
    delta: float

    @property
    def k(self) -> int:
        """The direction's index: angle atan2(dz, dx) in 45° steps (0 +X the subject's left, 2 +Z the front)."""
        return int(round(math.atan2(self.dz, self.dx) / (math.pi / 4))) % 8


def row_edges(view: View, y: float, loops: Sequence[Loop]) -> list[Edge]:
    """The edges of every loop at height y that form a component's edge in our mask and have a drawn counterpart."""
    O, D = view.intervals(view.ours, y), view.intervals(view.drawn, y)
    if not O or not D:
        return []
    tol = EDGE_PX * view.mm
    rx, rz = float(view.right[0]), float(view.right[2])
    out = []
    for g in groups(O, D):
        if not g["o"] or not g["d"]:
            continue
        o_lo, o_hi = min(a for a, _ in g["o"]), max(b for _, b in g["o"])
        d_lo, d_hi = min(a for a, _ in g["d"]), max(b for _, b in g["d"])
        for li, loop in enumerate(loops):
            s = loop.xz @ np.array([rx, rz])
            lo, hi = float(s.min()), float(s.max())
            if not o_lo - tol <= 0.5 * (lo + hi) <= o_hi + tol:
                continue
            if abs(hi - o_hi) <= tol and abs(d_hi - o_hi) <= MAX_DELTA_MM:
                out.append(Edge(view.id, y, li, rx, rz, hi, d_hi - o_hi))
            if abs(lo - o_lo) <= tol and abs(d_lo - o_lo) <= MAX_DELTA_MM:
                out.append(Edge(view.id, y, li, -rx, -rz, -lo, o_lo - d_lo))
    return out


@dataclass
class Row:
    """Everything at one height: our loops, the parts each holds, the edges of every view."""
    y: float
    loops: list[Loop]
    parts: list[list[str]]
    edges: list[Edge] = field(default_factory=list)


def part_loops(axes: Axes, y: float, loops: Sequence[Loop]) -> list[list[str]]:
    """For each loop the parts (and blockers) whose axis at height y lies inside it (the smallest loop that contains it)."""
    held: list[list[str]] = [[] for _ in loops]
    for part in PARTS + BLOCKERS:
        a = axes.at(part, y)
        if a is None:
            continue
        inside = [i for i, l in enumerate(loops) if l.contains(a[0], a[1])]
        if inside:
            held[min(inside, key=lambda i: loops[i].extent())].append(part)
    return held


def build_rows(slicer: Slicer, axes: Axes, views: Sequence[View], y_lo: float, y_hi: float, step: float = STEP_MM,
               tick: Callable[[int, int], None] | None = None) -> dict[int, Row]:
    """Rows i = round(y / step) for y_lo ≤ y ≤ y_hi: the slice at y with its parts and every view's edges."""
    rows: dict[int, Row] = {}
    first, last = int(math.ceil(y_lo / step)), int(math.floor(y_hi / step))
    for n, i in enumerate(range(first, last + 1)):
        y = i * step
        loops = slicer.at(y)
        row = Row(y, loops, part_loops(axes, y, loops))
        for v in views:
            row.edges += row_edges(v, y, loops)
        rows[i] = row
        if tick:
            tick(n + 1, last - first + 1)
    return rows


def make_supports(rows: Mapping[int, Row], axes: Axes, support_cls: Any, weight: float = 1.0) -> list[Any]:
    """The supports of the loops that hold only support parts (no arm): target = our support + the drawn − ours offset. A loop
    that holds several parts gives an edge to the parts whose axes lie furthest out along it (ties share it by weight)."""
    out = []
    for row in rows.values():
        for e in row.edges:
            held = row.parts[e.loop]
            if not held or any(p in BLOCKERS for p in held):
                continue
            s = {p: (lambda a: a[0] * e.dx + a[1] * e.dz)(axes.at(p, row.y)) for p in held}
            best = max(s.values())
            owners = [p for p in held if s[p] >= best - TIE_MM]
            for p in owners:
                out.append(support_cls(segment=p, height_mm=row.y, direction=(e.dx, e.dz), target_mm=e.h + e.delta,
                                       weight=weight / len(owners), view=e.view))
    return out


def level_deltas(rows: Mapping[int, Row], y: float, x: float, z: float, step: float = STEP_MM) -> dict[int, float]:
    """Mean drawn − ours support offset by direction index k, of the loop containing (x, z) in the rows around height y."""
    acc: dict[int, list[float]] = defaultdict(list)
    i0 = int(round(y / step))
    for i in (i0 - 1, i0, i0 + 1):
        row = rows.get(i)
        if row is None:
            continue
        inside = [n for n, l in enumerate(row.loops) if l.contains(x, z)]
        if not inside:
            continue
        mine = min(inside, key=lambda n: row.loops[n].extent())
        for e in row.edges:
            if e.loop == mine:
                acc[e.k].append(e.delta)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def chord_ratio(views: Sequence[View], y: float, point: Sequence[float]) -> tuple[float, int] | None:
    """Drawn / our width of the component that holds only the limb through `point` at height y (front and back views, where a
    limb in the frontal plane shows its width): the mean ratio and how many views gave one."""
    rs = []
    for v in views:
        if abs(abs(float(v.right[0])) - 1.0) > 1e-3:
            continue
        s = float(v.right[0]) * point[0] + float(v.right[2]) * point[2]
        for g in groups(v.intervals(v.ours, y), v.intervals(v.drawn, y)):
            if len(g["o"]) == 1 and len(g["d"]) == 1 and g["lo"] <= s <= g["hi"]:
                (oa, ob), (da, db) = g["o"][0], g["d"][0]
                if ob - oa > 4.0 * v.mm:
                    rs.append((db - da) / (ob - oa))
    return (float(np.mean(rs)), len(rs)) if rs else None


def front_profile(view: View, mask: np.ndarray, axes: Axes, ys: Sequence[float]) -> np.ndarray:
    """z of the front edge (mm) of the interval that holds the trunk's axis at each height, in a left or right view (nan where
    there is none)."""
    rz = float(view.right[2])
    out = np.full(len(ys), np.nan)
    for n, y in enumerate(ys):
        a = axes.at("trunk", y) or (0.0, 0.0)
        s = a[1] * rz
        for lo, hi in view.intervals(mask, y):
            if lo <= s <= hi:
                out[n] = lo / rz if rz < 0 else hi / rz
    return out


def protrusion_area(ys: Sequence[float], z: np.ndarray, y_lo: float, y_hi: float, step: float = STEP_MM) -> float | None:
    """Area (mm²) in front of the straight line through the front edge at y_lo and y_hi, between them; None without both."""
    ys = np.asarray(ys, np.float64)
    ok = ~np.isnan(z)
    if ok.sum() < 3 or not (ys[ok].min() <= y_lo and ys[ok].max() >= y_hi):
        return None
    zl, zh = float(np.interp(y_lo, ys[ok], z[ok])), float(np.interp(y_hi, ys[ok], z[ok]))
    upper_idx = np.flatnonzero(ok & (ys >= y_lo + 0.65 * (y_hi - y_lo)) & (ys <= y_hi))
    if len(upper_idx):
        k = upper_idx[len(upper_idx) - 1 - int(np.argmin(z[upper_idx][::-1]))]
        if float(z[k]) < zh:
            y_hi, zh = float(ys[k]), float(z[k])
    if y_hi <= y_lo:
        return None
    inner = ok & (ys > y_lo) & (ys < y_hi)
    line = zl + (ys[inner] - y_lo) * (zh - zl) / (y_hi - y_lo)
    return float(np.clip(z[inner] - line, 0.0, None).sum() * step)
