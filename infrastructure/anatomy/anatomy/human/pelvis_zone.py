"""The pelvis zone: the pelvic floor, the perineum, the anus and the external and internal genitalia, grown on the engine's own pelvis at
the fine grid as one skin (docs/peak-human.md sections 3, 4.5 and 4.6; the measured tables are anatomy/plans/human/derived/pelvis_zone.json).

`zone(build, brief, seed, h)` returns a `ZoneMesh` (the box, the skin inside it, the numbers measured on it). The skin is one signed
field: the body's tissue around the pelvis (bones, the muscles of the box, the pelvic cavity, closed and faired into a fascia, a fat
layer over it) with the structures of the sex grown on it as solids joined to it with a short smooth blend, and the lumens (the vestibule
and the vaginal canal, the urethra, the anal canal) cut out of it, so there are no separate parts to leave a seam: whatever the field
encloses is one surface, meshed once. The box faces are open (the skin leaves the zone there); everything else is closed.

What is grown, from the bones outward:
- the pelvic floor: the puborectalis sling from the back of the pubic body round the anorectal junction (a 6.5 mm band), the iliococcygeus
  and pubococcygeus sheets (3.2 mm) from the arcus tendineus to the coccyx, the coccygeus, the perineal body between the vagina or the bulb
  and the anus (17.5 x 9.7 mm), and the superficial perineal muscles on the rami; the hiatus they leave is measured on the field;
- female: the clitoral complex (glans, body, crura on the lower borders of the ischiopubic rami, the vestibular bulbs, the hood), the mons
  pubis and the labia majora as fat pads of the same field as the skin around them, the labia minora as thin folds of measured length and
  width with their natural asymmetry, the vestibule with the urethral meatus and the hymenal ring, the vaginal canal as a lumen whose
  collapsed section widens by the five measured stations (an H at the vault), and the cervix;
- male: the corpora cavernosa from crura on the rami, the corpus spongiosum from the bulb to the glans with its corona, the tunica, the
  meatus, the foreskin as a double fold with a real preputial space, the scrotum around two testes of measured volume, the left hanging lower
  than the right, the dartos and the raphe; flaccid, at the measured length and girth;
- the anus with its folds, the perineum, the natal cleft and the inguinal creases.

Where the literature gives no number the value is a named constant in `CALIBRATION` (and a flagged row in the table file): the report lists
them. Adults only: `anatomy.human.gates.require_adult` refuses an age under 18 first.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from anatomy.human import core as C, fatfield as FF, sat as SAT
from anatomy.human.gates import edge_counts, require_adult
from anatomy.human.zones import ZoneMesh
from anatomy.plan import field as F

TABLE_FILE = Path(__file__).resolve().parent.parent / "plans" / "human" / "derived" / "pelvis_zone.json"
BOX_LO = np.array([-82.0, -100.0, -126.0])   # the box, relative to the symphysis' lower border
BOX_HI = np.array([82.0, 100.0, 104.0])
COARSE_MM = 1.5

# Flagged calibration values: (value, unit, what it sets). The literature gives none of these; each is a designer's choice named here.
CALIBRATION: dict[str, tuple[float, str, str]] = {
    "glans_below_symphysis": (15.0, "mm", "how far below the symphysis' lower border the clitoral glans lies"),
    "glans_ahead_of_pubis": (5.0, "mm", "how far in front of the pubic body's front face the glans lies"),
    "anus_below_tuberosity": (8.0, "mm", "the anal verge's height under the ischial tuberosity's centre"),
    "majora_depth": (17.0, "mm", "how far the labia majora stand out from the vestibular floor"),
    "majora_half_width": (24.0, "mm", "the labia majora's half width"),
    "cleft_gap": (5.0, "mm", "the pudendal cleft's width at the skin at rest (the labia parted a little, as in an atlas plate)"),
    "labia_minora_thickness": (2.6, "mm", "the labia minora's thickness"),
    "min_lumen_gap": (1.2, "mm", "the least open gap of a collapsed lumen: two touching walls would not be a manifold"),
    "meatus_size": (4.0, "mm", "the female urethral meatus' length (a vertical slit)"),
    "urethra_depth": (12.0, "mm", "the depth the urethral lumen is cut"),
    "hymen_ring": (1.6, "mm", "the hymenal remnant's ridge width"),
    "cleft_path_extra": (14.0, "mm", "how much longer the glans-to-anus path is on the vestibule's floor than on the skin outside the cleft"),
    "natal_cleft_depth": (22.0, "mm", "the depth of the cleft between the buttocks above the anus"),
    "anal_fold_amplitude": (1.1, "mm", "the radial folds' depth round the anal verge"),
    "scrotal_rugae": (0.6, "mm", "the scrotal skin's relief amplitude"),
    "testis_stagger": (12.0, "mm", "how much lower the left testis hangs than the right"),
    "penile_skin": (1.3, "mm", "the penile skin's thickness"),
}


@dataclass
class PelvisZone(ZoneMesh):
    """A `ZoneMesh` that also keeps the solids the skin was grown from, so each can be looked at: name -> (vertices, faces)."""
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    targets: dict[str, float] = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------------------------ the tables


def tables() -> dict[str, Any]:
    return json.loads(TABLE_FILE.read_text(encoding="utf-8"))


def dimensions(sex: str, seed: int, *, stature_z: float = 0.0, bmi: float = 22.0) -> dict[str, float]:
    """Every dimension of this sex drawn from its table: the mean plus the SD times a normal deviate cut at +-1.5, held in [lo, hi].
    The seed makes the draw; the body's stature leans the penis' length and the BMI the perineal body's (r about 0.3 and 0.4)."""
    rows = tables()["female" if sex == "female" else "male"]
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 0x9E1F if sex == "female" else 0x3A7D])
    z = np.clip(rng.standard_normal(len(rows)), -1.5, 1.5)
    out: dict[str, float] = {}
    shared = float(np.clip(rng.standard_normal(), -1.5, 1.5))  # one size factor for the vaginal widths, which move together
    for k, (name, row) in enumerate(rows.items()):
        zk = float(z[k])
        if name.startswith("vagina_width_") or name.startswith("vagina_perimeter_"):
            zk = 0.75 * shared + 0.66 * zk
        elif name == "penis_flaccid_length":
            zk = 0.3 * stature_z + 0.95 * zk
        elif name == "perineal_body_length":
            zk = 0.4 * float(np.clip((bmi - 22.0) / 4.0, -1.5, 1.5)) + 0.92 * zk
        v = row["mean"] + row["sd"] * float(np.clip(zk, -1.5, 1.5))
        lo = row.get("lo", row["mean"] - 2.5 * row["sd"])
        hi = row.get("hi", row["mean"] + 2.5 * row["sd"])
        out[name] = float(min(max(v, lo), hi))
    return out


# ------------------------------------------------------------------------------------------------------------------ the grid


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Vox:
    """The fine grid of the box and the sub-boxes things are grown in. The coarse grid shares its origin and every `m`-th fine node."""

    def __init__(self, h: float, origin: np.ndarray):
        self.h = float(h)
        box_lo, box_hi = np.asarray(origin, float) + BOX_LO, np.asarray(origin, float) + BOX_HI
        self.m = max(1, int(round(COARSE_MM / self.h)))
        nc = np.ceil((box_hi - box_lo) / (self.m * self.h)).astype(int) + 1
        self.nc = tuple(int(v) for v in nc)
        self.n = tuple(int((v - 1) * self.m + 1) for v in nc)
        self.lo = box_lo.copy()
        self.hi = self.lo + (np.array(self.n) - 1) * self.h
        self.dev = _device()
        self.grid = C.Grid(self.lo, self.n, self.h, self.dev)
        self.coarse = C.Grid(self.lo, self.nc, self.m * self.h, self.dev)

    def sl(self, lo, hi, pad: float = 0.0):
        i0 = np.maximum(np.floor((np.asarray(lo, float) - pad - self.lo) / self.h).astype(int), 0)
        i1 = np.minimum(np.ceil((np.asarray(hi, float) + pad - self.lo) / self.h).astype(int) + 1, np.array(self.n))
        if np.any(i1 <= i0):
            return None
        return tuple(slice(int(a), int(b)) for a, b in zip(i0, i1))

    def points(self, sl) -> torch.Tensor:
        return self.grid.points(sl)

    def shape(self, sl):
        return tuple(s.stop - s.start for s in sl)


def _sm(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    """Polynomial smooth minimum (the union of two solids blended over k mm)."""
    if k <= 0:
        return torch.minimum(a, b)
    t = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0)
    return b * (1.0 - t) + a * t - k * t * (1.0 - t)


def _sx(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    return -_sm(-a, -b, k)


def _node(vox: Vox, node: F.Node, lo=None, hi=None, pad: float = 6.0):
    """A field node on the sub-box of its bounds (or the given box): (slices, values) or None."""
    if lo is None:
        blo, bhi = (F._vec(x).numpy() for x in node.bounds())
        lo, hi = blo, bhi
    sl = vox.sl(lo, hi, pad)
    if sl is None:
        return None
    with torch.no_grad():
        v = F.evaluate(node, vox.points(sl).to(F.default_device()), band=pad + 4.0)
    return sl, v.reshape(vox.shape(sl)).to(vox.dev, dtype=torch.float32)


def _join(S: torch.Tensor, vox: Vox, node: F.Node, k: float, pad: float = 6.0) -> None:
    got = _node(vox, node, pad=pad + k)
    if got is not None:
        sl, v = got
        S[sl] = _sm(S[sl], v, k)


def _cut(S: torch.Tensor, vox: Vox, node: F.Node, k: float, pad: float = 6.0) -> None:
    got = _node(vox, node, pad=pad + k)
    if got is not None:
        sl, v = got
        S[sl] = _sx(S[sl], -v, k)


def _cut_box(S: torch.Tensor, vox: Vox, c: np.ndarray, half: np.ndarray, k: float) -> None:
    """A rounded box cut out of the field (the room between the thighs)."""
    sl = vox.sl(c - half, c + half, k + 4.0)
    if sl is None:
        return
    p = vox.points(sl).reshape(*vox.shape(sl), 3)
    q = (p - torch.as_tensor(c, dtype=torch.float32, device=p.device)).abs() - torch.as_tensor(half, dtype=torch.float32, device=p.device)
    d = torch.linalg.norm(q.clamp_min(0.0), dim=-1) + q.max(dim=-1).values.clamp_max(0.0)
    S[sl] = _sx(S[sl], -d, k)


def _tube(points, rx, ry=None, up=None, cap: float = 1.0) -> F.Tube:
    P = torch.as_tensor(np.asarray(points, float), dtype=torch.float32)
    rx_ = torch.as_tensor(np.broadcast_to(np.asarray(rx, float), (len(P),)).copy(), dtype=torch.float32)
    ry_ = None if ry is None else torch.as_tensor(np.broadcast_to(np.asarray(ry, float), (len(P),)).copy(), dtype=torch.float32)
    return F.Tube(P, rx_, ry_, up=None if up is None else torch.as_tensor(np.asarray(up, float), dtype=torch.float32), cap=cap)


def _ell(c, r, R=None) -> F.Ellipsoid:
    return F.Ellipsoid(torch.as_tensor(np.asarray(c, float), dtype=torch.float32), torch.as_tensor(np.asarray(r, float), dtype=torch.float32),
                       None if R is None else torch.as_tensor(np.asarray(R, float), dtype=torch.float32))


def _spline(P: np.ndarray, n: int = 8) -> np.ndarray:
    """Catmull-Rom through the points."""
    P = np.asarray(P, float)
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for j in range(n):
            t = j / n
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return np.array(out)


def _arc(P: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _at(P: np.ndarray, s: float) -> np.ndarray:
    a = _arc(P)
    return np.array([np.interp(s, a, P[:, k]) for k in range(3)])


# ------------------------------------------------------------------------------------------------------------------ the body around the pelvis


@dataclass
class Landmarks:
    sb: np.ndarray          # symphysis, lower border (midline)
    st: np.ndarray          # symphysis, upper border
    tub: np.ndarray         # pubic tubercle (left)
    tu: np.ndarray          # ischial tuberosity (left)
    sp: np.ndarray          # ischial spine (left)
    ct: np.ndarray          # coccyx tip
    aa: np.ndarray          # arcus tendineus, anterior end (left)
    ap: np.ndarray          # arcus tendineus, posterior end (left)
    hip: np.ndarray         # hip joint centre (left)
    pubic_front: float


def landmarks(build) -> Landmarks:
    from anatomy.plan.body import named_point

    def p(name, side=None):
        return named_point(build.skel, name, side).detach().cpu().numpy().astype(float)

    sb = 0.5 * (p("hip_bone.symphysis_bottom", "L") + p("hip_bone.symphysis_bottom", "R"))
    st = 0.5 * (p("hip_bone.symphysis_top", "L") + p("hip_bone.symphysis_top", "R"))
    tub = p("hip_bone.pubic_tubercle", "L")
    sb[0] = st[0] = 0.0
    return Landmarks(sb, st, tub, p("hip_bone.ischial_tuberosity", "L"), p("hip_bone.ischial_spine", "L"), p("coccyx.tip"),
                     p("hip_bone.arcus_tendineus_anterior", "L"), p("hip_bone.arcus_tendineus_posterior", "L"), p("hip", "L"), float(tub[2]))


def _bones(build) -> dict[str, F.Node]:
    return {q.id: q.node for q in build.tissue if q.layer == "bone"}


def _expect_crotch(build, brief) -> float:
    from anatomy.plan.prior import load_prior

    prior = load_prior(build.plan, "F" if brief["sex"] == "female" else "M").condition({"stature": brief["stature_mm"], "weightkg": brief["mass_kg"]})
    return float(prior.mean[prior.index("crotchheight")])


def _hull_mask(grid: C.Grid, solid: torch.Tensor) -> torch.Tensor:
    from scipy.spatial import ConvexHull

    pts = torch.nonzero(solid).float().cpu().numpy()
    pts = pts[:: max(1, len(pts) // 40000)]
    eq = torch.as_tensor(ConvexHull(pts).equations, dtype=torch.float32, device=grid.device)
    mask = torch.ones(grid.n, dtype=torch.bool, device=grid.device)
    ax = [torch.arange(k, dtype=torch.float32, device=grid.device) for k in grid.n]
    X, Y = torch.meshgrid(ax[0], ax[1], indexing="ij")
    for j in range(grid.n[2]):
        v = None
        for e in eq:
            val = e[0] * X + e[1] * Y + e[2] * float(j) + e[3]
            mask[:, :, j] &= val <= 0
    return mask


def gross(build, brief, vox: Vox) -> dict[str, torch.Tensor]:
    """The body's tissue in the box on the coarse grid: the fascia's signed distance and the bone field (bones, the muscles of the box
    other than the floor, the pelvic cavity as the hull of the pelvic bones; closed, then the occupancy smoothed so the muscle bellies'
    relief does not print through: what the deep fascia's taut sheet does)."""
    from anatomy.plan.envelope import gaussian_filter_3d_tensor

    g = vox.coarse
    bones = _bones(build)
    names = [k for k in bones if k.startswith(("hip_bone", "sacrum", "coccyx", "femur", "l5"))]
    bf = C.bone_field(g, bones, names)
    inside = bf < 0
    for k, m in build.muscles.items():
        if m.group == "pelvic_floor":
            continue
        got = C.sampled(g, m.node, 0.0)
        if got is not None:
            inside[got[0]] |= got[1] < 0
    inside |= _hull_mask(g, bf < 0)
    closed = C.closed_envelope(g, inside, 13.0)
    occ = gaussian_filter_3d_tensor(closed.float(), 9.0 / g.h)
    smooth = (occ > 0.5) | closed
    E = C.signed_distance(g, smooth, 1.0)
    return {"E": E, "bone": bf}


def fat_field(build, brief, vox: Vox, E: torch.Tensor) -> torch.Tensor:
    """The depot field's fat thickness at every coarse node (the stage's own field, sex and BMI as the stage reads them)."""
    from anatomy.plan import fat as fatplan

    bmi = brief["mass_kg"] / (brief["stature_mm"] / 1000.0) ** 2
    fld = fatplan.depot_field(build.plan, build.res, build.skel, SAT.amplitudes(brief["sex"], bmi, fatplan.depot_amplitudes(build.plan, build.res)))
    g = vox.coarse
    axes = [vox.lo[i] + np.arange(g.n[i]) * g.h for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    t = torch.as_tensor(FF.thickness(fld, pts), dtype=torch.float32, device=vox.dev).reshape(g.n)
    # the perineum and the vulva's floor carry little fat over the pelvic outlet (the depots' blend is a trunk-wide value there): a third of it
    ax = [torch.as_tensor(vox.lo[i] + np.arange(g.n[i]) * g.h, dtype=torch.float32, device=vox.dev) for i in range(3)]
    X, Y, Z = torch.meshgrid(*ax, indexing="ij")
    w = torch.exp(-((X / 50.0) ** 2 + ((Y - 800.0) / 36.0) ** 2 + ((Z - 5.0) / 70.0) ** 2))
    return t * (1.0 - CALIBRATION_PERINEAL_FAT * w)


CALIBRATION_PERINEAL_FAT = 0.65


def skin_base(build, brief, vox: Vox) -> torch.Tensor:
    """The skin's signed field in the box on the fine grid: the fascia offset by the fat and the skin, smoothed over the skin's own
    short wavelengths (the membrane's screening length)."""
    from anatomy.plan.envelope import gaussian_filter_3d_tensor

    g = gross(build, brief, vox)
    t = fat_field(build, brief, vox, g["E"])
    S = gaussian_filter_3d_tensor(g["E"] - (t + 1.8), 5.0 / vox.coarse.h)
    return upsample(vox, S), g


def upsample(vox: Vox, coarse: torch.Tensor) -> torch.Tensor:
    if vox.m == 1:
        return coarse
    return torch.nn.functional.interpolate(coarse[None, None], size=vox.n, mode="trilinear", align_corners=True)[0, 0]


# ------------------------------------------------------------------------------------------------------------------ reading the field


def _sample(S: torch.Tensor, vox: Vox, p: np.ndarray) -> np.ndarray:
    """Trilinear values of S at world points (n, 3)."""
    q = torch.as_tensor((np.atleast_2d(p) - vox.lo) / vox.h, dtype=torch.float32, device=S.device)
    top = torch.tensor(S.shape, dtype=torch.float32, device=S.device) - 1
    g = (q / top * 2 - 1).flip(-1)[None, None, None]
    return torch.nn.functional.grid_sample(S[None, None], g, align_corners=True, padding_mode="border")[0, 0, 0, 0].cpu().numpy().astype(float)


def _grad(S: torch.Tensor, vox: Vox, p: np.ndarray, d: float = 1.0) -> np.ndarray:
    g = np.zeros((len(np.atleast_2d(p)), 3))
    for k in range(3):
        o = np.zeros(3)
        o[k] = d
        g[:, k] = (_sample(S, vox, p + o) - _sample(S, vox, p - o)) / (2 * d)
    return g


def _project(S: torch.Tensor, vox: Vox, p: np.ndarray, iters: int = 8) -> np.ndarray:
    """Points moved onto the zero level of S along its gradient."""
    p = np.array(p, float).reshape(-1, 3)
    for _ in range(iters):
        v = _sample(S, vox, p)
        g = _grad(S, vox, p)
        p = p - (v / np.maximum((g * g).sum(1), 1e-3))[:, None] * g
    return p


def _front_z(S: torch.Tensor, vox: Vox, x: float, y: float) -> float:
    """The z of the outermost front skin at (x, y): the last sign change scanning from the front."""
    zs = np.arange(vox.lo[2], vox.hi[2], vox.h * 0.5)
    v = _sample(S, vox, np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], 1))
    idx = np.nonzero(v < 0)[0]
    if not len(idx):
        return float(vox.lo[2])
    i = int(idx.max())
    j = min(i + 1, len(zs) - 1)
    return float(zs[i] + (zs[j] - zs[i]) * v[i] / (v[i] - v[j] + 1e-9)) if v[j] > 0 else float(zs[i])


def _under_y(S: torch.Tensor, vox: Vox, x: float, z: float, above: float = -1e9) -> float:
    """The y of the skin facing down at (x, z): the lowest sign change scanning up from `above`."""
    ys = np.arange(max(above, vox.lo[1]), vox.hi[1], vox.h * 0.5)
    v = _sample(S, vox, np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1))
    idx = np.nonzero(v < 0)[0]
    if not len(idx):
        return float(above)
    i = int(idx.min())
    j = max(i - 1, 0)
    return float(ys[i] + (ys[j] - ys[i]) * v[i] / (v[i] - v[j] + 1e-9)) if v[j] > 0 else float(ys[i])


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def _frame(t: np.ndarray, n_in: np.ndarray) -> np.ndarray:
    """Columns (tangent, outward normal, lateral +x) as a rotation matrix for an ellipsoid standing on a path point."""
    t = _unit(t)
    n_out = -_unit(n_in - np.dot(n_in, t) * t)
    e = np.cross(t, n_out)
    return np.stack([t, n_out, e], 1)


@dataclass
class Path:
    """The vulva's midline on the skin: points (k, 3) from the mons over the glans to the anus, their arclength s measured from the glans,
    and the inward normal at each."""
    P: np.ndarray
    s: np.ndarray
    n_in: np.ndarray

    def at(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.s, self.P[:, k]) for k in range(3)])

    def normal(self, s: float) -> np.ndarray:
        return _unit(np.array([np.interp(s, self.s, self.n_in[:, k]) for k in range(3)]))

    def tangent(self, s: float) -> np.ndarray:
        return _unit(self.at(s + 1.0) - self.at(s - 1.0))


def _make_path(S: torch.Tensor, vox: Vox, G: np.ndarray, A: np.ndarray, extra_front: float = 30.0) -> Path:
    """Skin points between the glans and the anus: the chord between them dropped onto the skin, then a spline through them; the mons
    above the glans continues up the front skin."""
    pts = [G + (A - G) * f for f in np.linspace(0.0, 1.0, 9)]
    surf = _project(S, vox, np.array(pts))
    surf[0] = _project(S, vox, G[None])[0]
    up = []
    for k in range(1, 5):
        y = G[1] + k * extra_front / 4.0
        up.append([0.0, y, _front_z(S, vox, 0.0, y)])
    P = _spline(np.vstack([up[::-1], surf]), 6)
    P[:, 0] = 0.0
    s = _arc(P)
    s = s - np.interp(float(np.argmin(np.linalg.norm(P - surf[0], axis=1))), np.arange(len(P)), s)
    n_in = -_grad(S, vox, P)
    n_in = n_in / np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-9)
    n_in[:, 0] = 0.0
    return Path(P, s, n_in / np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-9))


# ------------------------------------------------------------------------------------------------------------------ the female


def _ss(x: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


CLEFT_GAP = 8.0         # mm, the pudendal cleft's width at the skin at rest (calibration: the labia parted a little, as in an atlas plate)
MINORA_GAP = 6.0        # mm, between the free edges of the labia minora (calibration)
BAY_HALF = 11.0         # mm, the vestibule's half width at its floor (calibration; the introitus is 26 mm wide at rest, Barnhart 2006)
CALIBRATION.update({"cleft_gap": (CLEFT_GAP, "mm", CALIBRATION["cleft_gap"][2]), "minora_gap": (MINORA_GAP, "mm", "between the free edges of the labia minora at rest"),
                    "vestibule_half_width": (BAY_HALF, "mm", "the vestibule's half width at its floor")})


@dataclass
class Built:
    """What a sex's growth leaves behind: the solids by name (field nodes, for looking at each), the lines the numbers are read along,
    and the numbers."""
    nodes: dict[str, F.Node] = field(default_factory=dict)
    lines: dict[str, np.ndarray] = field(default_factory=dict)
    numbers: dict[str, float] = field(default_factory=dict)
    targets: dict[str, float] = field(default_factory=dict)


def _pcl(lm: Landmarks) -> tuple[np.ndarray, np.ndarray]:
    """The pelvic reference line (symphysis' lower border to the coccyx tip) and the direction at right angles to it, up, in (y, z)."""
    d = _unit(lm.ct - lm.sb)
    d[0] = 0.0
    d = _unit(d)
    up = np.array([0.0, d[2] * -1.0, d[1]])
    if up[1] < 0:
        up = -up
    return d, _unit(up)


def _axis_polyline(start: np.ndarray, lm: Landmarks, angles: list[float], length: float, lean_max: float = 0.12) -> np.ndarray:
    d, up = _pcl(lm)
    pts = [start]
    seg = length / len(angles)
    for a in angles:
        r = math.radians(a)
        v = math.cos(r) * d + math.sin(r) * up
        if v[2] > lean_max:
            v = _unit(np.array([0.0, v[1], lean_max]))
        pts.append(pts[-1] + v * seg)
    return _spline(np.array(pts), 6)


def _lumen_h(axis: np.ndarray, widths: np.ndarray, vault: np.ndarray, gap: float) -> list[F.Node]:
    """A collapsed canal's lumen as the H the MRI shows: the slit across the full width (the walls a `gap` apart) and the two lateral
    vaults the perimeter asks for. `widths`, `vault` (half depths) per axis point."""
    ex = np.array([1.0, 0.0, 0.0])
    out = [_tube(axis, widths / 2.0, np.full(len(axis), gap / 2.0), up=ex)]
    for sgn in (-1.0, 1.0):
        out.append(_tube(axis + sgn * ex[None] * (widths / 2.0 - 3.4)[:, None], 3.4, vault, up=ex))
    return out


def _build_female(S: torch.Tensor, vox: Vox, lm: Landmarks, d: dict[str, float], brief: dict[str, Any], build) -> Built:
    out = Built()
    h = vox.h
    ex = np.array([1.0, 0.0, 0.0])
    agd, af = d["anus_to_clitoris"], d["anus_to_fourchette"]
    # the glans lies under the symphysis' lower border on the midline, on the skin of the front; the anus is where the chord of the measured
    # anogenital distance (a little less than the skin's own length) meets the skin of the perineum
    gy = lm.sb[1] - CALIBRATION["glans_below_symphysis"][0]
    G = np.array([0.0, gy, _front_z(S, vox, 0.0, gy)])
    # the skin's own length from the glans to the anus runs longer than the chord between them (it drops into the cleft and round the
    # perineum): the chord's share is solved so the path comes out at the measured anogenital distance less the cleft's own extra
    chord, z_a = 0.96 * agd, lm.tu[2] + 8.0
    for _ in range(3):
        for _ in range(3):
            y_a = _under_y(S, vox, 0.0, z_a, above=float(vox.lo[1]) + 15)
            z_a = G[2] - math.sqrt(max(chord ** 2 - (G[1] - y_a) ** 2, 400.0))
        A = np.array([0.0, _under_y(S, vox, 0.0, z_a, above=float(vox.lo[1]) + 15), z_a])
        trial = _make_path(S, vox, G, A)
        length = float(trial.s[int(np.argmin(np.linalg.norm(trial.P - A, axis=1)))])
        chord *= float(np.clip((agd - CALIBRATION["cleft_path_extra"][0]) / max(length, 1.0), 0.6, 1.1))
    A = np.array([0.0, _under_y(S, vox, 0.0, z_a, above=float(vox.lo[1]) + 15), z_a])
    path = _make_path(S, vox, G, A)
    s_end = float(path.s[int(np.argmin(np.linalg.norm(path.P - A, axis=1)))])
    s_F = s_end * (1.0 - af / agd)
    # the mons and the labia majora: fat pads of the field itself, standing out of the skin along the path (the fat's own depots give the
    # trunk-wide value here; the pad is the local fullness the pubic and labial fat adds), then the path is laid on the new skin
    mons = d["mons_fat"]
    pads = []
    for sgn in (1.0, -1.0):
        for s_c, along, side, out_mm in ((-14.0, 20.0, 22.0, 0.55 * mons), (s_F * 0.1, 18.0, 15.0, 8.0), (s_F * 0.3, 18.0, 15.0, 8.0), (s_F * 0.5, 18.0, 14.0, 8.0),
                                         (s_F * 0.7, 18.0, 14.0, 7.5), (s_F * 0.9, 16.0, 13.0, 7.0), (s_F + 6.0, 14.0, 12.0, 5.0)):
            t = path.tangent(s_c)
            n_in = path.normal(s_c)
            n_out = -_unit(n_in - np.dot(n_in, t) * t)
            c = path.at(s_c) + ex * sgn * (0.0 if s_c < -5.0 else 9.0) + n_out * (out_mm * 0.15 - 4.0)
            pads.append(_ell(c, [along, out_mm + 5.0, side], np.stack([t, n_out, np.cross(t, n_out)], 1)))
    pad = F.Union(pads, k=5.0)
    _join(S, vox, pad, 7.0)
    out.nodes["mons_and_majora"] = pad
    n_out0 = -np.array([path.normal(s) for s in path.s])
    P2 = _project(S, vox, path.P + n_out0 * 4.0)
    P2[:, 0] = 0.0
    n2 = -_grad(S, vox, P2)
    n2[:, 0] = 0.0
    n2 = n2 / np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    path = Path(P2, path.s, n2)
    out.numbers["mons_fat_mm"] = mons
    s_M = d["glans_to_meatus"]
    out.lines["path"] = path.P
    out.numbers.update({"path_glans_to_anus_mm": s_end, "path_glans_to_fourchette_mm": s_F})
    out.targets.update({"anus_to_clitoris": agd, "anus_to_fourchette": af})
    # the cleft's depth profile along the path
    s_a, s_p = -18.0, s_F + 12.0
    dmax = CALIBRATION["majora_depth"][0]
    depth = lambda s: dmax * _ss((np.asarray(s) - s_a) / 16.0) * (1.0 - _ss((np.asarray(s) - (s_p - 14.0)) / 14.0))
    ss_ = np.arange(s_a - 3.0, s_p + 3.0, 1.0)
    P = np.array([path.at(s) for s in ss_])
    N = np.array([path.normal(s) for s in ss_])
    D = depth(ss_)
    centre = P + N * (D / 2.0 - 3.0)[:, None]
    slit = _tube(centre, np.maximum(CLEFT_GAP / 2.0 * _ss((ss_ - s_a + 4) / 10) * _ss((s_p + 3 - ss_) / 8), 0.7), D / 2.0 + 3.0, up=ex)
    bay_c = P + N * np.maximum(D - 4.5, 0.0)[:, None]
    bay = _tube(bay_c, np.maximum(BAY_HALF * _ss((D - 6.0) / 8.0), 0.6), 4.5 * _ss(D / 6.0) + 0.3, up=ex)
    _cut(S, vox, slit, 3.5)
    _cut(S, vox, bay, 3.0)
    out.nodes["vestibule"] = F.Union([slit, bay])
    floor = lambda s: path.at(s) + path.normal(s) * float(depth(s))
    # labia minora: thin folds standing on the vestibule's lateral wall, their free edges leaning to the midline
    th = CALIBRATION["labia_minora_thickness"][0]
    for sgn, name in ((1.0, "L"), (-1.0, "R")):
        L = d["labia_minora_length"] + sgn * 0.5 * d["labia_minora_length_asym"]
        W = d["labia_minora_width"] + sgn * 0.5 * d["labia_minora_width_asym"]
        s_c = s_F + 2.0 - L / 2.0
        t = path.tangent(s_c)
        n_in = path.normal(s_c)
        n_out = -_unit(n_in - np.dot(n_in, t) * t)
        base = floor(s_c) + ex * sgn * (BAY_HALF - 2.0)
        sin_phi = float(np.clip((BAY_HALF - 2.0 - MINORA_GAP / 2.0) / W, 0.0, 0.9))
        dirW = _unit(n_out * math.sqrt(1 - sin_phi ** 2) - ex * sgn * sin_phi)
        thick = _unit(np.cross(t, dirW))
        R = np.stack([t, dirW, thick], 1)
        c = base + dirW * W / 2.0
        node = _ell(c, [L / 2.0, W / 2.0, th / 2.0], R)
        _join(S, vox, node, 1.4)
        out.nodes[f"labium_minus_{name}"] = node
        out.numbers[f"labia_minora_length_{name}_mm"] = L
        out.numbers[f"labia_minora_width_{name}_mm"] = W
    # the clitoral glans on the vestibule's floor at the front, the hood over it, the body and crura inside
    Gf = floor(0.0) - path.normal(0.0) * 1.5
    gl, gw = d["glans_length"], d["glans_width"]
    t0 = path.tangent(0.0)
    glans = _ell(Gf, [gl / 2.0, gw / 2.0, gw / 2.0], np.stack([t0, _unit(np.cross(ex, t0)), ex], 1))
    _join(S, vox, glans, 1.0)
    out.nodes["glans"] = glans
    out.lines["glans"] = Gf[None]
    pre = d["prepuce_length"]
    hs = np.arange(-pre, 2.0, 1.0)
    hood = _tube(np.array([path.at(s) + path.normal(s) * max(float(depth(s)) - 2.5, 3.0) for s in hs]), 5.0, 3.6, up=ex)
    _join(S, vox, hood, 1.5)
    out.nodes["hood"] = hood
    out.numbers.update({"glans_length_mm": gl, "glans_width_mm": gw, "prepuce_length_mm": pre})
    out.targets.update({"glans_length": gl, "glans_width": gw, "prepuce_length": pre})
    # the vaginal canal: introitus on the floor ahead of the fourchette, five measured stations, the cervix at the vault
    s_I = s_F - 8.0
    I = floor(s_I)
    L_a, L_p = d["vagina_anterior_length"], d["vagina_posterior_length"]
    angles = [d["vagina_axis_deg_1"], d["vagina_axis_deg_2"], d["vagina_axis_deg_3"]]
    axis = _axis_polyline(I, lm, angles, L_p)
    st = _arc(axis) / _arc(axis)[-1]
    w = np.interp(st, [0, 0.25, 0.5, 0.75, 1.0], [d[f"vagina_width_{k}"] for k in range(1, 6)])
    perim = np.interp(st, [0, 0.25, 0.5, 0.75, 1.0], [d[f"vagina_perimeter_{k}"] for k in range(1, 6)])
    vault = np.clip((perim - 2.0 * w) / 2.28, 1.2, 7.0)
    lumen = _lumen_h(axis, w, vault, max(CALIBRATION["min_lumen_gap"][0], 2.2 * vox.h))
    cerv_w = d["cervix_width"]
    a_arc = _arc(axis)
    cerv_pts = axis[a_arc >= L_a - 4.0]
    cervix = _tube(cerv_pts, cerv_w / 2.0, cerv_w / 2.0 * 0.9, up=ex, cap=1.0)
    out.lines["vagina_axis"] = axis
    for k, nd in enumerate(lumen):
        _cut(S, vox, nd, 1.2)
    _join(S, vox, cervix, 2.0)
    out.nodes["vagina"] = F.Union(lumen)
    out.nodes["cervix"] = cervix
    out.numbers.update({f"vagina_width_{k}_target_mm": d[f"vagina_width_{k}"] for k in range(1, 6)})
    out.targets.update({f"vagina_width_{k}": d[f"vagina_width_{k}"] for k in range(1, 6)})
    out.targets.update({"vagina_anterior_length": L_a, "vagina_posterior_length": L_p, "cervix_width": cerv_w})
    # the urethra: a slit at the meatus running up behind the symphysis
    M = floor(s_M)
    uaxis = np.array([M, M + _unit(axis[6] - axis[0]) * CALIBRATION["urethra_depth"][0]])
    urethra = _tube(uaxis, CALIBRATION["meatus_size"][0] / 2.0, 0.7, up=ex)
    _cut(S, vox, urethra, 0.8)
    out.nodes["urethra"] = urethra
    out.numbers["meatus_to_glans_mm"] = s_M
    out.targets["glans_to_meatus"] = s_M
    out.lines["anus"] = A[None]
    _anus_and_cleft(S, vox, lm, A, d["anal_canal_length"], out)
    out.lines["floor"] = np.array([floor(s) for s in ss_])
    return out


# ------------------------------------------------------------------------------------------------------------------ both sexes


def _back_z(S: torch.Tensor, vox: Vox, x: float, y: float) -> float:
    zs = np.arange(vox.lo[2], vox.hi[2], vox.h * 0.5)
    v = _sample(S, vox, np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], 1))
    idx = np.nonzero(v < 0)[0]
    return float(zs[idx.min()]) if len(idx) else float(vox.hi[2])


def _anus_and_cleft(S: torch.Tensor, vox: Vox, lm: Landmarks, A: np.ndarray, canal_len: float, out: Built) -> None:
    """The anal canal as a collapsed Y-shaped lumen rising from the verge, the radial folds round the verge, and the natal cleft above it."""
    ex = np.array([1.0, 0.0, 0.0])
    n_out = _unit(_grad(S, vox, A[None])[0])
    up = _unit(np.array([0.0, 0.85, 0.45]))
    axis = np.array([A - n_out * 1.0, A + up * canal_len * 0.5, A + up * canal_len])
    axis = _spline(axis, 5)
    gap = max(CALIBRATION["min_lumen_gap"][0], 2.2 * vox.h)
    r = np.interp(np.linspace(0, 1, len(axis)), [0, 0.15, 1.0], [6.0, 4.6, 4.0])
    nodes = []
    for k in range(3):
        a = math.radians(60.0 * k)
        v = math.cos(a) * ex + math.sin(a) * np.cross(ex, up)
        nodes.append(_tube(axis, r, gap / 2.0, up=v))
    for nd in nodes:
        _cut(S, vox, nd, 1.0)
    out.nodes["anal_canal"] = F.Union(nodes)
    out.numbers["anal_canal_length_mm"] = canal_len
    out.targets["anal_canal_length"] = canal_len
    out.lines["anal_axis"] = axis
    # radial folds: twelve shallow grooves on the skin round the verge
    t1 = _unit(np.cross(ex, n_out))
    amp = CALIBRATION["anal_fold_amplitude"][0]
    for k in range(12):
        a = 2 * math.pi * k / 12 + 0.13
        dv = math.cos(a) * ex + math.sin(a) * t1
        p0 = A + dv * 4.5
        p1 = A + dv * 11.0
        _cut(S, vox, _tube(np.array([p0, p1]), amp * 0.75, amp * 0.75, up=n_out, cap=0.6), 0.6)
    # the natal cleft: a groove up the back from above the anus, widening as the buttocks part
    ys = np.arange(A[1] + 8.0, float(vox.hi[1]) - 6.0, 2.0)
    depth = CALIBRATION["natal_cleft_depth"][0] * _ss((ys - A[1]) / 40.0)
    pts = np.array([[0.0, y, _back_z(S, vox, 0.0, y)] for y in ys])
    pts = _spline(pts, 2)
    ysm = pts[:, 1]
    dd = np.interp(ysm, ys, depth)
    c = pts + np.array([0.0, 0.0, 1.0]) * (dd / 2.0 - 2.0)[:, None]
    _cut(S, vox, _tube(c, 1.6 + 0.04 * (ysm - A[1]), dd / 2.0 + 2.0, up=ex), 3.0)


def _build_male(S: torch.Tensor, vox: Vox, lm: Landmarks, d: dict[str, float], brief: dict[str, Any], build) -> Built:
    out = Built()
    ex = np.array([1.0, 0.0, 0.0])
    agd = d["anus_to_scrotum"]
    # the anus: on the skin of the perineum under the tuberosities' line
    z_a = lm.tu[2] + 4.0
    A = np.array([0.0, _under_y(S, vox, 0.0, z_a, above=float(vox.lo[1]) + 15), z_a])
    # the testes: ellipsoids of the measured volume and proportions, the left hanging lower, in a sac one wall thick
    wall = d["scrotal_wall"]
    drop = CALIBRATION["testis_stagger"][0]
    y_root = lm.sb[1] - 12.0
    y_low = y_root - d["scrotum_length"]
    z_post = A[2] + agd
    tilt = math.radians(14.0)
    ax = np.array([0.0, -math.cos(tilt), math.sin(tilt)])
    testes = {}
    for sgn, name in ((1.0, "L"), (-1.0, "R")):
        V_ml = d["testis_volume_left" if name == "L" else "testis_volume_right"]
        W = (V_ml * 1000.0 / (0.52 * d["testis_length_to_width"] * d["testis_height_to_width"])) ** (1.0 / 3.0)
        Lh, Hh = W * d["testis_length_to_width"], W * d["testis_height_to_width"]
        out.numbers[f"testis_{name}_volume_ml"] = 0.52 * Lh * W * Hh / 1000.0
        out.targets[f"testis_volume_{'left' if name == 'L' else 'right'}"] = V_ml
        out.numbers[f"testis_{name}_length_mm"] = Lh
        testes[name] = (sgn, W, Lh, Hh)
    sac = []
    solid = []
    for name, (sgn, W, Lh, Hh) in testes.items():
        low = y_low if name == "L" else y_low + drop
        cy = low + wall + 1.5 + 0.5 * Lh * math.cos(tilt) + 0.5 * Hh * math.sin(tilt)
        c = np.array([sgn * (W / 2.0 + wall + 1.4), cy, z_post + wall + 1.5 + 0.5 * Hh + 0.5 * Lh * math.sin(tilt)])
        e1 = _unit(np.cross(ex, ax))
        R = np.stack([ex, ax, e1], 1)
        t_node = _ell(c, [W / 2.0, Lh / 2.0, Hh / 2.0], R)
        pad = wall + 1.5
        s_node = _ell(c, [W / 2.0 + pad, Lh / 2.0 + pad, Hh / 2.0 + pad], R)
        cord = _tube(np.array([c + ax * (-Lh / 2.0 + 4.0), np.array([sgn * 7.0, y_root + 4.0, z_post + 12.0])]), 7.5 + wall * 0.3, 6.5 + wall * 0.3, up=ex)
        sac += [s_node, cord]
        solid.append((name, t_node, c))
        out.nodes[f"testis_{name}"] = t_node
    out.lines["testes"] = np.array([c for _, _, c in solid])
    # the thighs part below the root: the scrotum hangs free between them, a gap off each thigh and off the penis' root
    neck = _ell(np.array([0.0, y_root - 8.0, z_post + 16.0]), [17.0, 13.0, 11.0])
    sac_union = F.Union(sac + [neck], k=5.0)
    half = np.array([37.0, 0.5 * (y_root - 5.0 - (y_low - 8.0)), 60.0])
    _cut_box(S, vox, np.array([0.0, 0.5 * (y_root - 5.0 + y_low - 8.0), z_post - 3.0 + half[2]]), half, 6.0)
    _join(S, vox, sac_union, 3.5)
    out.nodes["scrotum"] = sac_union
    # the penis, flaccid: a shaft of the measured girth hanging from the pubis, the glans with its corona inside a real foreskin
    L = d["penis_flaccid_length"]
    r = d["penis_flaccid_girth"] / (2.0 * math.pi)
    J = np.array([0.0, lm.sb[1] - 2.0, _front_z(S, vox, 0.0, lm.sb[1] - 2.0) - 2.0])
    dp = _unit(np.array([0.0, -0.93, 0.37]))
    glen = d["glans_length"]
    over = d["foreskin_overhang"]
    s_tip = L
    s_tip_glans = L - over
    s_cor = s_tip_glans - glen
    ss_ = np.arange(-18.0, L + 0.1, 1.5)
    axis_p = np.array([J + dp * s for s in ss_])
    rr = np.interp(ss_, [-18.0, 0.0, 10.0, s_cor, L - over, L - over * 0.4, L], [r, r, r * 0.97, r * 1.0, r * 0.82, r * 0.55, 6.0])
    shaft = _tube(axis_p, rr, rr * 0.97, up=ex, cap=0.9)
    _join(S, vox, shaft, 6.0)
    out.nodes["penis"] = shaft
    # the preputial space: the glans dilated by a thin gap, opening through a puckered orifice at the foreskin's tip
    gs = np.arange(s_cor - 6.0, s_tip_glans + 0.1, 1.5)
    gr = np.interp(gs - s_cor, [-6.0, -3.0, 0.0, 4.0, 12.0, 22.0, glen - 2.0, glen], [r - 5.4, r - 5.4, r - 2.9, r - 3.1, r * 0.72, r * 0.5, r * 0.3, r * 0.16])
    glans_axis = np.array([J + dp * s for s in gs])
    glans = _tube(glans_axis, gr, gr * 0.96, up=ex, cap=0.9)
    gap_p = 1.5
    space = F.Offset(glans, gap_p)
    orifice_pts = np.array([J + dp * s for s in (s_tip_glans - 6.0, s_tip + 1.0)])
    orifice = _tube(orifice_pts, 3.6, 3.6, up=ex, cap=0.5)
    _cut(S, vox, F.Union([space, orifice], k=1.0), 0.8)
    _join(S, vox, glans, 0.4)
    out.nodes["glans"] = glans
    meatus = _tube(np.array([J + dp * (s_tip_glans + 1.0), J + dp * (s_tip_glans - 9.0)]), 2.2, 0.7, up=ex)
    _cut(S, vox, meatus, 0.5)
    out.numbers.update({"penis_length_mm": L, "penis_girth_mm": 2.0 * math.pi * r, "y_root": y_root})
    out.targets.update({"penis_flaccid_length": L, "penis_flaccid_girth": 2.0 * math.pi * r})
    out.lines["penis_axis"] = axis_p[np.argsort(ss_)][ss_[np.argsort(ss_)] >= 0.0]
    out.lines["anus"] = A[None]
    _anus_and_cleft(S, vox, lm, A, d["anal_canal_length"], out)
    return out


# ------------------------------------------------------------------------------------------------------------------ the pelvic floor


def _line_first_negative(node: F.Node, p0: np.ndarray, p1: np.ndarray, n: int = 400) -> float | None:
    """The fraction along p0 -> p1 where the node's field first goes negative, or None."""
    t = np.linspace(0.0, 1.0, n)
    pts = torch.as_tensor(p0[None] + (p1 - p0)[None] * t[:, None], dtype=torch.float32)
    with torch.no_grad():
        v = F.evaluate(node, pts.to(F.default_device()), band=30.0).cpu().numpy()
    idx = np.nonzero(v < 0)[0]
    return float(t[idx[0]]) if len(idx) else None


def _pelvic_floor(lm: Landmarks, d: dict[str, float], out: Built) -> None:
    """The levator ani and its neighbours as solids on the bone's attachments, and the hiatus they leave measured on them: the puborectalis
    sling (a band of the measured thickness) from the back of the pubic body (the arcus tendineus' front end, a landmark of the bone) round
    behind the anorectal junction; the iliococcygeus and pubococcygeus sheets (3.2 mm) from the arcus tendineus to the coccyx; the
    coccygeus from the ischial spine to the coccyx; the superficial perineal muscles on the rami and the perineal body."""
    ex = np.array([1.0, 0.0, 0.0])
    th = d["puborectalis_thickness"]
    ap, t_h = d["hiatus_ap"], d["hiatus_t"]
    aa, sp_ = lm.aa, lm.ap
    xc = t_h / 2.0 + th / 2.0
    z_in = lm.sb[2] - ap                       # the sling's inner face behind the anorectal junction
    zc = z_in - th / 2.0
    y0 = aa[1]
    pts = np.array([[aa[0], y0, aa[2]], [xc, y0 - 3.0, aa[2] - 0.30 * (aa[2] - zc)], [xc * 0.97, y0 - 5.0, aa[2] - 0.68 * (aa[2] - zc)],
                    [xc * 0.55, y0 - 6.5, zc + 3.0], [0.0, y0 - 7.0, zc]])
    half = _spline(pts, 6)
    # the left half runs +x, so the full sling goes right origin -> back -> left origin
    sling_pts = np.vstack([half[::-1] * np.array([-1.0, 1.0, 1.0]), half[1:]])
    sling = _tube(sling_pts, 7.0, th / 2.0, up=np.array([0.0, 1.0, 0.0]))
    out.nodes["puborectalis"] = sling
    mid = np.array([0.0, y0 - 5.0, aa[2] - 0.5 * (aa[2] - zc)])
    f = _line_first_negative(sling, mid, mid + ex * 60.0)
    out.numbers["hiatus_t_mm"] = 2.0 * 60.0 * f if f is not None else float("nan")
    f = _line_first_negative(sling, np.array([0.0, y0 - 6.0, lm.sb[2] - 12.0]), np.array([0.0, y0 - 6.0, lm.sb[2] - 112.0]))
    out.numbers["hiatus_ap_mm"] = 12.0 + 100.0 * f if f is not None else float("nan")
    out.numbers["puborectalis_thickness_mm"] = th
    out.targets.update({"hiatus_t": t_h, "hiatus_ap": ap, "puborectalis_thickness": th})
    tc = d["iliococcygeus_thickness"] if "iliococcygeus_thickness" in d else 3.2
    side = []
    for sgn in (1.0, -1.0):
        mirror = np.array([sgn, 1.0, 1.0])
        mid_arc = 0.5 * (aa + sp_)
        raphe = np.array([6.0, mid_arc[1] - 14.0, lm.ct[2] + 10.0])
        axis = np.array([mid_arc, 0.5 * (mid_arc + raphe), raphe]) * mirror
        side.append(_tube(axis, 15.0, tc / 2.0, up=_unit(np.array([0.0, 0.5, 1.0]))))
        pc0 = np.array([aa[0], aa[1], aa[2] - 3.0])
        side.append(_tube(np.array([pc0, np.array([8.0, aa[1] - 12.0, lm.ct[2] + 24.0])]) * mirror, 9.0, tc / 2.0, up=_unit(np.array([0.0, 0.5, 1.0]))))
        side.append(_tube(np.array([sp_, np.array([10.0, lm.ct[1] + 6.0, lm.ct[2] - 6.0])]) * mirror, 8.0, 1.6, up=_unit(np.array([0.0, 1.0, 0.0]))))
        # the superficial muscles on the lower border of the ischiopubic ramus and the transverse perinei
        c0 = np.array([8.0, lm.sb[1] - 5.0, lm.sb[2] - 2.0])
        c1 = np.array([lm.tu[0] - 10.0, lm.tu[1] - 3.0, lm.tu[2] + 12.0])
        side.append(_tube(np.array([c0, 0.5 * (c0 + c1) + np.array([0.0, -3.0, 0.0]), c1]) * mirror, 4.0, 2.2, up=_unit(np.array([0.0, 1.0, 0.0]))))
    out.nodes["levator_and_perineal_muscles"] = F.Union(side)
    out.numbers["iliococcygeus_thickness_mm"] = tc


# ------------------------------------------------------------------------------------------------------------------ measuring the mesh


def section_loops(V: np.ndarray, Fc: np.ndarray, p0: np.ndarray, n: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The mesh cut by the plane through p0 with normal n: every connected curve as (points, segments of point indices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = _unit(n)
    dist = (V - p0) @ n
    sgn = dist > 0
    tri = Fc[(sgn[Fc].any(1)) & (~sgn[Fc].all(1))]
    if not len(tri):
        return []
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = e[sgn[e[:, 0]] != sgn[e[:, 1]]]
    e.sort(axis=1)
    keys, inv = np.unique(e, axis=0, return_inverse=True)
    a, b = V[keys[:, 0]], V[keys[:, 1]]
    da, db = dist[keys[:, 0]], dist[keys[:, 1]]
    pts = a + (b - a) * (da / (da - db))[:, None]
    # each cut triangle owns two of its edges: its segment joins their points
    owner = np.tile(np.arange(len(tri)), 3)
    allE = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    cutmask = sgn[allE[:, 0]] != sgn[allE[:, 1]]
    allE.sort(axis=1)
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    pairs: dict[int, list[int]] = {}
    for t, ed, c in zip(owner, allE, cutmask):
        if c:
            pairs.setdefault(int(t), []).append(lookup[tuple(ed)])
    seg = np.array([v for v in pairs.values() if len(v) == 2])
    if not len(seg):
        return []
    g = coo_matrix((np.ones(len(seg), np.int8), (seg[:, 0], seg[:, 1])), shape=(len(pts), len(pts)))
    k, lab = connected_components(g, directed=False)
    out = []
    for c in range(k):
        m = lab[seg[:, 0]] == c
        if m.any():
            out.append((pts, seg[m]))
    return out


def _loop_length(pts: np.ndarray, seg: np.ndarray) -> float:
    return float(np.linalg.norm(pts[seg[:, 0]] - pts[seg[:, 1]], axis=1).sum())


def _loop_near(loops, p: np.ndarray, reach: float = 8.0, longest: float = 1e9) -> tuple[np.ndarray, np.ndarray] | None:
    """The longest section curve, shorter than `longest`, passing within `reach` of p (marching cubes leaves tiny degenerate curves where
    the field grazes zero, and the skin's own outline is a curve too)."""
    best, bl = None, -1.0
    for pts, seg in loops:
        if float(np.linalg.norm(pts[np.unique(seg)] - p, axis=1).min()) < reach:
            length = _loop_length(pts, seg)
            if length > bl and length < longest:
                best, bl = (pts, seg), length
    return best


def _geodesic(pts: np.ndarray, seg: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """The length along a section curve between the points of it nearest p and q."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    w = np.linalg.norm(pts[seg[:, 0]] - pts[seg[:, 1]], axis=1)
    g = coo_matrix((np.concatenate([w, w]), (np.concatenate([seg[:, 0], seg[:, 1]]), np.concatenate([seg[:, 1], seg[:, 0]]))), shape=(len(pts), len(pts))).tocsr()
    used = np.unique(seg)
    i = used[np.argmin(np.linalg.norm(pts[used] - p, axis=1))]
    j = used[np.argmin(np.linalg.norm(pts[used] - q, axis=1))]
    return float(dijkstra(g, indices=i)[j])


def _mesh(S: torch.Tensor, vox: Vox) -> tuple[np.ndarray, np.ndarray]:
    from skimage.measure import marching_cubes

    V, Fc, _, _ = marching_cubes(S.detach().cpu().numpy(), 0.0, spacing=(vox.h,) * 3, allow_degenerate=False)
    return (V + vox.lo).astype(np.float64), Fc.astype(np.int64)


def _largest(V: np.ndarray, Fc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The biggest connected piece of the mesh: the loose specks marching cubes leaves where the field grazes zero are not the skin."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(V)
    a = np.concatenate([Fc[:, 0], Fc[:, 1], Fc[:, 2]])
    b = np.concatenate([Fc[:, 1], Fc[:, 2], Fc[:, 0]])
    k, lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)
    keep = np.bincount(lab[Fc[:, 0]], minlength=k).argmax()
    Fk = Fc[lab[Fc[:, 0]] == keep]
    used, inv = np.unique(Fk, return_inverse=True)
    return V[used], inv.reshape(-1, 3)


def _part_meshes(nodes: dict[str, F.Node], step: float = 1.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each solid the skin was grown from, meshed on its own box (to look at; not part of the skin)."""
    from skimage.measure import marching_cubes

    out = {}
    for name, node in nodes.items():
        lo, hi = (F._vec(x).numpy() for x in node.bounds())
        lo, hi = lo - 2.0, hi + 2.0
        n = np.ceil((hi - lo) / step).astype(int) + 1
        if np.prod(n) > 6e7:
            continue
        ax = [torch.as_tensor(lo[i] + np.arange(n[i]) * step, dtype=torch.float32) for i in range(3)]
        pts = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        with torch.no_grad():
            v = F.evaluate(node, pts.to(F.default_device()), band=8.0).reshape(*n).cpu().numpy()
        try:
            V, Fc, _, _ = marching_cubes(v, 0.0, spacing=(step,) * 3, allow_degenerate=False)
        except ValueError:
            continue
        out[name] = (V + lo, Fc)
    return out


def _station(V, Fc, axis, f: float) -> tuple[float, float]:
    """The lumen's lateral width and perimeter where the plane at fraction f of the axis' length cuts the mesh."""
    a = _arc(axis)
    i = int(np.searchsorted(a, f * a[-1]))
    i = min(max(i, 1), len(axis) - 2)
    p, n = axis[i], axis[i + 1] - axis[i - 1]
    loop = _loop_near(section_loops(V, Fc, p, n), p, longest=260.0)
    if loop is None:
        return float("nan"), float("nan")
    pts, seg = loop
    u = np.unique(seg)
    return float(np.ptp(pts[u][:, 0])), _loop_length(pts, seg)


STATIONS = (0.08, 0.25, 0.5, 0.75, 0.92)


def _measure(V: np.ndarray, Fc: np.ndarray, built: Built, sex: str, vox: Vox) -> dict[str, float]:
    """Numbers read off the finished mesh, where the design did not set them directly."""
    out: dict[str, float] = {}
    A = built.lines["anus"][0]
    if sex == "female":
        loops = section_loops(V, Fc, np.zeros(3), np.array([1.0, 0.0, 0.0]))
        G = built.lines["glans"][0]
        near = _loop_near(loops, G)
        if near is not None:
            out["glans_to_anus_mm"] = _geodesic(near[0], near[1], G, A)
        ax = built.lines["vagina_axis"]
        for k, f in enumerate(STATIONS, 1):
            w, p = _station(V, Fc, ax, f)
            out[f"vagina_width_{k}_mm"], out[f"vagina_perimeter_{k}_mm"] = w, p
        slit = _loop_near(loops, ax[len(ax) // 2])
        if slit is not None:
            out["vagina_wall_length_mm"] = _geodesic(slit[0], slit[1], ax[0], ax[-1])
    else:
        ax = built.lines["penis_axis"]
        t = _unit(ax[-1] - ax[0])
        rel = V - ax[0]
        along = rel @ t
        radial = np.linalg.norm(rel - along[:, None] * t, axis=1)
        out["penis_length_mm"] = float(along[(radial < 20.0) & (along > 0)].max())
        p = ax[0] + t * 0.4 * float(out["penis_length_mm"])
        around = [(pts, seg) for pts, seg in section_loops(V, Fc, p, t) if _loop_length(pts, seg) > 40.0]
        if around:
            pts, seg = min(around, key=lambda c: float(np.linalg.norm(c[0][np.unique(c[1])].mean(0) - p)))
            out["penis_girth_mm"] = _loop_length(pts, seg)
        low = []
        for name in ("testis_L", "testis_R"):
            # the sac's own surface: the vertices a wall and a little more off the testis, read on its field
            with torch.no_grad():
                sd = F.evaluate(built.nodes[name], torch.as_tensor(V, dtype=torch.float32).to(F.default_device()), band=12.0).cpu().numpy()
            low.append(float(V[(sd > 2.0) & (sd < 5.5), 1].min()))
        out["testis_stagger_mm"] = low[1] - low[0]
        out["scrotum_length_mm"] = float(built.numbers["y_root"] - min(low))
    hole, nonman = edge_counts(Fc)
    rim = np.unique(Fc[np.isin(Fc, np.arange(len(V)))])
    on_box = (np.abs(V - vox.lo) < 1e-3).any(1) | (np.abs(V - vox.hi) < 1e-3).any(1)
    e = np.sort(np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), axis=1)
    keys, counts = np.unique(e, axis=0, return_counts=True)
    bd = keys[counts == 1]
    out["boundary_edges"] = float(len(bd))
    out["boundary_edges_off_box"] = float((~(on_box[bd[:, 0]] & on_box[bd[:, 1]])).sum()) if len(bd) else 0.0
    out["nonmanifold_edges"] = float(nonman)
    return out


def untangle(V: np.ndarray, Fc: np.ndarray, rounds: int = 10) -> np.ndarray:
    """Vertices of the mesh with the few sliver crossings marching cubes leaves relaxed away: each round finds the triangles that cross
    another (Open3D), and moves the vertices within two rings of them half way to their neighbours' mean, never the ones on the open rim."""
    import open3d as o3d
    from scipy.sparse import coo_matrix

    V = V.copy()
    n = len(V)
    a = np.concatenate([Fc[:, 0], Fc[:, 1], Fc[:, 2]])
    b = np.concatenate([Fc[:, 1], Fc[:, 2], Fc[:, 0]])
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel().clip(1.0)
    e = np.sort(np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), axis=1)
    keys, counts = np.unique(e, axis=0, return_counts=True)
    rim = np.zeros(n, bool)
    rim[np.unique(keys[counts == 1])] = True
    for _ in range(rounds):
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(Fc.astype(np.int32)))
        pairs = np.asarray(mesh.get_self_intersecting_triangles())
        if not len(pairs):
            break
        mask = np.zeros(n, bool)
        mask[np.unique(Fc[pairs.ravel()])] = True
        for _ in range(2):
            mask |= (A @ mask.astype(float)) > 0
        mask &= ~rim
        V[mask] = 0.5 * V[mask] + 0.5 * ((A @ V) / deg[:, None])[mask]
    return V


def zone(build, brief: Mapping[str, Any], seed: int, h: float = 0.5) -> PelvisZone:
    """The pelvis zone of this body (see the module docstring). Refuses an age under 18."""
    require_adult(brief["age"])
    sex = "female" if brief["sex"] == "female" else "male"
    lm = landmarks(build)
    vox = Vox(h, lm.sb)
    bmi = brief["mass_kg"] / (brief["stature_mm"] / 1000.0) ** 2
    d = dimensions(sex, seed, stature_z=(brief["stature_mm"] - (1620.0 if sex == "female" else 1755.0)) / 70.0, bmi=bmi)
    S, _ = skin_base(build, brief, vox)
    built = _build_female(S, vox, lm, d, brief, build) if sex == "female" else _build_male(S, vox, lm, d, brief, build)
    _pelvic_floor(lm, d, built)
    # a light blur (0.6 of a voxel) takes the sub-voxel slivers marching cubes would mesh where the field only grazes zero; every opening
    # is at least two voxels wide, so none closes
    from anatomy.plan.envelope import gaussian_filter_3d_tensor

    S = gaussian_filter_3d_tensor(S, 0.6)
    V, Fc = _mesh(S, vox)
    V, Fc = _largest(V, Fc)
    V = untangle(V, Fc)
    numbers = dict(built.numbers)
    numbers.update({f"measured_{k}": v for k, v in _measure(V, Fc, built, sex, vox).items()})
    return PelvisZone("pelvis", vox.lo.copy(), vox.hi.copy(), V, Fc, 20.0, numbers, _part_meshes(built.nodes), dict(built.targets))
