"""The outside-in foot (v3): the skin of one foot as a signed distance field, from about 40 mm above the ankle joint centre (where
it overlaps the shank loft) to the toe tips, standing on the floor plane. Design values: plans/human/skin/foot.json (UNVERIFIED
offsets from the skeleton's landmarks; the targets are ANSUR II women 18-25).

Parts, all in the left foot's frame (+X lateral, +Y up, +Z toward the toes; the right foot is built from its own joints flipped
into it and mirrored back): `hind`, a loft along z from the heel to the ball whose section edges and top follow polylines through
landmarks (medial border, lateral border, dorsum), its bottom a little below the floor so the floor cuts the sole flat; the ankle
column, a vertical loft from the shank's 'ankle+28' station (the same numbers) down through the malleoli into the heel; five toe
lofts along mtp -> pip -> dip -> tip with plantar pads; the medial arch cut from the sole; domes over the malleoli, the Achilles
ridge and its hollows, and toenails as raised plates with groove borders. `Blend` joins them (generous between heel, sole and
ankle, small between the toes). The skeleton must have its landmarks (`bones.make_bones` fills them). Pure geometry.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

from .. import field as F
from ..body import named_point
from . import feature as FT
from . import loft as L
from .form import sized

Tensor = torch.Tensor
UP = np.array([0.0, 1.0, 0.0])
X = np.array([1.0, 0.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
FLIP = np.array([-1.0, 1.0, 1.0])


def design(plan) -> Mapping[str, Any]:
    return plan.meta.get("skin", {}).get("foot") or {}


def _pt(skel, ref: str, side: str) -> np.ndarray:
    """A joint or `bone.landmark` of the side, in the left foot's frame (mm)."""
    p = named_point(skel, ref, side).detach().double().cpu().numpy()
    return p * FLIP if side == "R" else p


def _poly(skel, side, rows, axis: int, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Rows [reference, dz, offset] -> (z, value) sorted by z: z = reference z + dz, value = reference[axis] + offset * fs."""
    pts = sorted(((_pt(skel, r, side)[2] + dz, _pt(skel, r, side)[axis] + off * fs) for r, dz, off in rows), key=lambda t: t[0])
    zs, vs = [], []
    for z, v in pts:
        if zs and z - zs[-1] < 1e-3:
            continue
        zs.append(z)
        vs.append(v)
    return np.array(zs), np.array(vs)


def _smax(a: Tensor, b: Tensor, k: float) -> Tensor:
    h = torch.clamp(k - (a - b).abs(), min=0.0) / k
    return torch.maximum(a, b) + h * h * k * 0.25


class _Carve(F.Node):
    """The base with an ellipsoid cut from it by the quadratic smooth maximum (it only moves the surface inward)."""

    def __init__(self, base: F.Node, cut: F.Node, k: float):
        self.base, self.cut, self.k = base, cut, float(k)

    def sdf(self, p, band=F.FAR):
        d = self.base.sdf(p, band + self.k)
        lo, hi = self.cut.bounds()
        near = ((p >= F._t(lo - self.k - band, p)) & (p <= F._t(hi + self.k + band, p))).all(-1).nonzero().squeeze(1)
        if near.numel() == 0:
            return d
        c = self.cut.sdf(p[near], band + self.k)
        return d.index_put((near,), _smax(d[near], -c, self.k))

    def bounds(self):
        return self.base.bounds()


class _Floor(F.Node):
    """The base kept above the floor plane y = floor (smooth maximum with the half space below it)."""

    def __init__(self, base: F.Node, floor: float, k: float):
        self.base, self.floor, self.k = base, float(floor), float(k)

    def sdf(self, p, band=F.FAR):
        d = self.base.sdf(p, band + self.k)
        return _smax(d, self.floor - p[:, 1], self.k)

    def bounds(self):
        lo, hi = self.base.bounds()
        lo = lo.clone()
        lo[1] = max(float(lo[1]), self.floor - 1.0)
        return lo, hi


class _Mirror(F.Node):
    """The node reflected in x -> -x."""

    def __init__(self, node: F.Node):
        self.node = node

    def sdf(self, p, band=F.FAR):
        return self.node.sdf(p * F._t(FLIP, p), band)

    def bounds(self):
        lo, hi = self.node.bounds()
        return torch.stack([-hi[0], lo[1], lo[2]]), torch.stack([-lo[0], hi[1], hi[2]])


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _hind(skel, side, spec, fs) -> L.Loft:
    h = spec["hind"]
    floor = float(spec["floor"])
    zm, xm = _poly(skel, side, h["medial"], 0, fs)
    zl, xl = _poly(skel, side, h["lateral"], 0, fs)
    zt, yt = _poly(skel, side, h["top"], 1, fs)
    zs = sorted(_pt(skel, r, side)[2] + dz for r, dz in h["stations"])
    keep = [zs[0]]
    for z in zs[1:]:
        if z - keep[-1] >= 2.0:
            keep.append(z)
    nf, nb = h["exponents"]
    bottom = floor - h["sink"] * fs
    sts = []
    for z in keep:
        med, lat, top = np.interp(z, zm, xm), np.interp(z, zl, xl), np.interp(z, zt, yt)
        cv = 0.5 * (top + bottom)
        sts.append(L.Station(s=z, a=max(0.5 * (lat - med), 4.0), df=top - cv, db=cv - bottom, nf=nf, nb=nb, cu=0.5 * (lat + med), cv=cv))
    return L.Loft([0.0, 0.0, 0.0], Z, X, sts, cap0=h["caps"][0], cap1=h["caps"][1], name="foot_hind")


def _column(skel, side, spec, fs, girth: float | None = None) -> tuple[L.Loft, np.ndarray]:
    """The ankle column and the centre of its back at the ankle joint's height (the Achilles' frame). `girth` (mm) replaces
    the design's ankle girth (the shell's calibrated one, so the column meets the shank's station)."""
    a = spec["ankle"]
    A = _pt(skel, "ankle", side)
    mm_med, mm_lat = _pt(skel, "tibia.medial_malleolus", side), _pt(skel, "fibula.lateral_malleolus", side)
    a_s, df_s, db_s = sized(a["girth"] if girth is None else girth, a["aspect"], 1.0 / (1.0 + a["back_ratio"]), a["exponent"], a["exponent"])
    xs = A[0] + a["edge"] - a_s
    xm = 0.5 * (mm_med[0] + mm_lat[0])
    a_m = 0.5 * (mm_lat[0] - mm_med[0]) + a["malleolus_pad"] * fs
    sts, back0 = [], None
    for dy, t, scale, add in a["rows"]:
        a_ = (a_s + (a_m - a_s) * t) * scale
        xc = xs + (xm - xs) * t
        sts.append(L.Station(s=A[1] + dy, a=a_, df=df_s, db=db_s + add, nf=a["exponent"], nb=a["exponent"], cu=-(xc - A[0]), cv=a["forward"]))
        if dy == 0.0:
            back0 = np.array([xc, A[1], A[2] + a["forward"] - db_s - add])
    return L.Loft([A[0], 0.0, A[2]], UP, -X, sts, cap0=a["bottom_cap"], cap1=0.0, name="foot_column"), back0


def _toes(skel, side, spec, fs, tl) -> tuple[list[L.Loft], dict[int, float]]:
    t = spec["toes"]
    floor_gap = t["gap"]
    pts, roles = {}, {}
    for i in range(1, 6):
        names = t["stages"][str(i)]
        chain = []
        for st in names:
            ref = f"toe{i}_distal.toe{i}_tip" if st == "tip" else (f"mtp{i}" if st == "mtp" else (f"ip_toe{i}" if st == "ip" else f"{st}_toe{i}"))
            chain.append(_pt(skel, ref, side))
        p0 = chain[0]
        pts[i] = [p0] + [p0 + (q - p0) * tl for q in chain[1:]]
        roles[i] = [{"mtp": 0, "ip": 1, "pip": 1, "dip": 2, "tip": 3}[s] for s in names]

    def x_at(j, role):
        k = int(np.argmin([abs(r - role) for r in roles[j]]))
        return pts[j][k][0]

    lofts, hw_tip = [], {}
    for i in range(1, 6):
        names = t["stages"][str(i)]
        hws, tops, bots = [], [], []
        for k, st in enumerate(names):
            hw = t["halfwidth"][str(i)][k] * fs
            gap = floor_gap["base"] if roles[i][k] == 0 else floor_gap["other"]
            hw0 = hw
            for j in (i - 1, i + 1):
                if 1 <= j <= 5:
                    other = t["halfwidth"][str(j)][min(k, len(t["halfwidth"][str(j)]) - 1)] * fs
                    avail = abs(pts[i][k][0] - x_at(j, roles[i][k])) - gap
                    if hw0 + other > avail:
                        hw = min(hw, avail * hw0 / (hw0 + other))
            hws.append(max(hw, 2.0))
            tops.append(t["top"][str(i)][k] * fs)
            bots.append(t["bottom"][str(i)][k] * fs)
        hw_tip[i] = hws[-1]
        p0, tip = pts[i][0], pts[i][-1]
        ax = _unit(tip - p0)
        lat = _unit(X - ax * (X @ ax))
        ant = np.cross(ax, lat)
        pulp = t["pulp"][str(i)]
        cap = max(pulp, 0.55 * hws[-1])
        sts = []
        for k, q in enumerate(pts[i]):
            s = float((q - p0) @ ax)
            off = q - p0 - ax * s
            cu, cv = float(off @ lat), float(off @ ant) + 0.5 * (tops[k] - bots[k])
            if k == len(pts[i]) - 1:
                s += pulp - cap
            if k == 0:
                sts.append(L.Station(s=-t["pre"], a=hws[0], df=0.5 * (tops[0] + bots[0]), db=0.5 * (tops[0] + bots[0]), nf=2.8, nb=2.8, cu=cu, cv=cv))
            sts.append(L.Station(s=s, a=hws[k], df=0.5 * (tops[k] + bots[k]), db=0.5 * (tops[k] + bots[k]), nf=2.8, nb=2.8, cu=cu, cv=cv))
        lofts.append(L.Loft(p0, ax, lat, sts, cap0=0.0, cap1=cap, name=f"foot_toe{i}"))
    return lofts, hw_tip


def _features(skel, side, spec, fs, back0, hw_tip) -> list[FT.Feature]:
    out: list[FT.Feature] = []
    m = spec["malleoli"]
    for name, ref, sg in (("medial", "tibia.medial_malleolus", -1.0), ("lateral", "fibula.lateral_malleolus", 1.0)):
        c = _pt(skel, ref, side) + np.array([sg * spec["ankle"]["malleolus_pad"] * fs, 0.0, 0.0])
        out.append(FT.Feature(f"malleolus_{name}", c, [sg, 0, 0], UP, m["height"], ru=tuple(m["radius"]), rv=(m["below"], m["above"]),
                              alpha=(m["alpha"], m["alpha"]), depth=10.0))
    ac = spec["achilles"]
    c = back0 + np.array([0.0, ac["centre_above_ankle"], 0.0])
    r, ho = ac["ridge"], ac["hollow"]
    out.append(FT.Feature("achilles", c, [0, 0, -1], UP, r["height"], kind="groove", path=[(0.0, r["span"][0]), (0.0, r["span"][1])],
                          width=r["width"], fade=ac["fade"], depth=20.0))
    for sg in (-1.0, 1.0):
        out.append(FT.Feature("achilles_hollow", c, [0, 0, -1], UP, ho["height"], kind="groove",
                              path=[(sg * ho["offset"], ho["span"][0]), (sg * ho["offset"], ho["span"][1])], width=ho["width"],
                              fade=ac["fade"], depth=20.0))
    n = spec["nail"]
    for i in range(1, 6):
        ln, w = n["length"][str(i)], n["width_share"] * hw_tip[i]
        c = _pt(skel, f"toe{i}_distal.nail_bed", side) + np.array([0.0, n["surface"] * fs, 0.0])
        out.append(FT.Feature(f"nail{i}", c, UP, Z, n["height"], ru=(w, w), rv=(0.5 * ln, 0.5 * ln), alpha=(n["alpha"], n["alpha"]), depth=5.0))
        fade = min(1.5, ln / 3.0)
        gw = n["groove_width"]
        for sg in (-1.0, 1.0):
            out.append(FT.Feature(f"nail{i}_fold", c, UP, Z, -n["groove"], kind="groove", path=[(sg * (w + 0.9), -0.5 * ln), (sg * (w + 0.9), 0.5 * ln)],
                                  width=gw, fade=fade, depth=5.0))
        out.append(FT.Feature(f"nail{i}_base", c, UP, Z, -n["groove"], kind="groove", path=[(-w, -0.5 * ln - 1.0), (w, -0.5 * ln - 1.0)],
                              width=gw, fade=fade, depth=5.0))
    return out


def _arch(skel, side, spec, arch: float) -> F.Ellipsoid:
    a = spec["arch"]
    z0 = _pt(skel, a["from"][0], side)[2] + a["from"][1]
    z1 = _pt(skel, a["to"][0], side)[2] + a["to"][1]
    xi = _pt(skel, a["x_inner"][0], side)[0] + a["x_inner"][1]
    xo = _pt(skel, a["x_outer"][0], side)[0] + a["x_outer"][1]
    ry = a["height"] * arch + a["below_floor"]
    return F.Ellipsoid([0.5 * (xi + xo), spec["floor"] - a["below_floor"], 0.5 * (z0 + z1)], [0.5 * (xo - xi), ry, 0.5 * (z1 - z0)])


def foot(skel, side: str, spec: Mapping[str, Any], dials: Mapping[str, float] | None = None) -> F.Node:
    """The skin SDF of one foot (see the module docstring). `dials`: foot_size (the soft-tissue bulk around the skeleton: every
    offset from a landmark, the toes' sizes), arch (the arch's height), toe_length (the toes' length from the joints); 1.0 each;
    ankle_girth (mm) replaces the design's ankle girth with the shell's calibrated one."""
    dials = dials or {}
    fs, arch, tl = float(dials.get("foot_size", 1.0)), float(dials.get("arch", 1.0)), float(dials.get("toe_length", 1.0))
    bl = spec["blend"]
    hind = _hind(skel, side, spec, fs)
    column, back0 = _column(skel, side, spec, fs, dials.get("ankle_girth"))
    toes, hw_tip = _toes(skel, side, spec, fs, tl)
    body = L.Blend([L.Blend([hind, column], k=bl["hind"]), L.Blend(toes, k=bl["toes"])], k=bl["ball"])
    carved = _Carve(body, _arch(skel, side, spec, arch), spec["arch"]["k"])
    skin = FT.Displace(carved, _features(skel, side, spec, fs, back0, hw_tip), lip=spec["lip"], name=f"foot_{side}")
    node = _Floor(skin, spec["floor"], bl["floor"])
    return _Mirror(node) if side == "R" else node


def _inside(node, lo, hi, voxel, sg) -> np.ndarray:
    p, _ = F.grid_points(torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64), voxel)
    with torch.no_grad():
        d = F.evaluate(node, p * torch.tensor([sg, 1.0, 1.0]), 2.0)
    return p[d < 0].numpy().astype(float)


def measure(node: F.Node, skel, side: str) -> dict[str, float]:
    """Foot length (heel back to the longest toe tip along the heel -> second toe line), breadth across the metatarsal heads,
    ball-of-foot circumference (tape), heel breadth (widest across the heel within 10-35 % of the length from the back), the
    sole's lowest y, and the heel-ankle circumference (tape over the heel's back and the front of the ankle; approximate)."""
    from ..girths import tape_girth

    sg = -1.0 if side == "R" else 1.0
    hp = _pt(skel, "calcaneus.heel_posterior", side)
    tips = [_pt(skel, f"toe{i}_distal.toe{i}_tip", side) for i in range(1, 6)]
    d = _unit([tips[1][0] - hp[0], 0.0, tips[1][2] - hp[2]])
    e = np.array([d[2], 0.0, -d[0]])
    back = _inside(node, [hp[0] - 35, 0, hp[2] - 15], [hp[0] + 35, 80, hp[2] + 25], 1.0, sg)
    ends = [_inside(node, [t[0] - 14, 0, t[2] - 10], [t[0] + 14, 40, t[2] + 10], 1.0, sg) for t in tips]
    lo = float((back @ d).min())
    hi = max(float((q @ d).max()) for q in ends)
    m1, m5 = _pt(skel, "metatarsal1.mt1_head", side), _pt(skel, "metatarsal5.mt5_head", side)
    ball = _inside(node, [min(m1[0], m5[0]) - 20, 0, min(m1[2], m5[2]) - 2], [max(m1[0], m5[0]) + 20, 60, max(m1[2], m5[2]) + 2], 1.0, sg)
    breadth = float(np.ptp(ball @ e))
    length = hi - lo
    heel = 0.0
    for fr in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35):
        z = hp[2] - 6.0 + fr * length
        s = _inside(node, [hp[0] - 50, 0, z - 0.5], [hp[0] + 50, 40, z + 0.5], 1.0, sg)
        if len(s):
            heel = max(heel, float(np.ptp(s[:, 0])))
    sole = _inside(node, [20, -3, -70], [125, 3, 200], 0.5, sg)
    flipv = torch.tensor([sg, 1.0, 1.0], dtype=torch.float32)

    def girth(c, n, half):
        g = tape_girth(node, torch.tensor(c, dtype=torch.float32) * flipv, torch.tensor(n, dtype=torch.float32) * flipv, half)
        return float(g) if g else 0.0

    c = 0.5 * (m1 + m5)
    c[1] = 25.0
    ball_girth = girth(c, _unit(np.cross(UP, m5 - m1)), 75.0)
    A = _pt(skel, "ankle", side)
    h0, f0 = np.array([hp[0], 18.0, hp[2] - 6.0]), np.array([A[0], A[1] + 12.0, A[2] + 24.0])
    heel_ankle = girth(0.5 * (h0 + f0), _unit(np.cross(X, f0 - h0)), 140.0)
    return {"length": length, "breadth": breadth, "ball_girth": ball_girth, "heel_breadth": heel,
            "sole_y": float(sole[:, 1].min()) if len(sole) else float("nan"), "heel_ankle_girth": heel_ankle}
