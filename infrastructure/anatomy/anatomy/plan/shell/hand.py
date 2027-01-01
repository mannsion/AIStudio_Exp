"""The outside-in hand (v3): the skin of one hand from 25 mm proximal of the wrist joint to the fingertips, lofted from the
skeleton's own joints (design values in the plan's skin meta `hand`, plans/human/skin/hand.json) in whatever pose the skeleton
holds, and enclosing the hand bones with the margins the design sets.

Parts: a wrist block on the forearm's axis (the forearm's wrist section, so the join with the forearm loft is smooth), the palm
(a loft from the wrist section along wrist -> mcp3 to the metacarpal heads and the finger webs: dorsum flatter, palm fuller),
the thenar eminence (a loft along cmc1 -> mcp1) and one loft per phalanx of the thumb and the four fingers. The phalanges of a
digit join by a small quadratic blend, the digits join the palm by a blend whose radius is wide at the webs and falls to
`blend.fingers` along the fingers, so relaxed fingers never web together beyond the web. Details are `feature` grooves and
domes: flexion creases, palm and wrist creases, nail plates and folds, knuckles, the hypothenar. The left hand is authored and
the right is the same code on the right skeleton (the palmar direction and the radial axis come from the hand's own points).

`hand()` calibrates the palm so the breadth between the metacarpale II and V on the finished skin meets the ANSUR II target;
`measure()` reads breadth, length, circumference and the finger girths back off any skin field, for the tests.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch

from .. import field as F
from ..body import named_point
from ..schema import PlanError
from . import contour as C
from . import feature as FT
from . import form
from . import loft as L

Tensor = torch.Tensor
FINGERS = (2, 3, 4, 5)


def design(plan) -> Mapping[str, Any]:
    return plan.meta.get("skin", {}).get("hand") or {}


# ---------------------------------------------------------------------------------------------------------------- the hand's points


def _np(t) -> np.ndarray:
    return t.detach().double().cpu().numpy()


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _dial(dials: Mapping[str, float] | None, name: str) -> float:
    return float((dials or {}).get(name, 1.0))


def _tip(skel, side: str, n: int) -> np.ndarray:
    """The distal phalanx's bone tip: its `tip` landmark, else (bones not generated) the bone's far end along -y."""
    try:
        return _np(named_point(skel, f"finger{n}_distal.tip", side))
    except PlanError:
        M = _np(skel.bones[f"finger{n}_distal_{side}"])
        return M[:3, 3] - M[:3, 1] * float(skel.res[f"finger{n}_distal.length"])


def _across(pd: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u, v) of a segment along A whose palmar direction is about `pd`: v is pd made orthogonal to A and u = v x A, so the
    loft's anterior A x u is v."""
    v = _unit(pd - A * (pd @ A))
    return np.cross(v, A), v


class _Geo:
    """What the hand reads from the skeleton: joint centres, bone tips, the distal axis D (wrist -> mcp3), the radial axis R
    (mcp5 -> mcp2, orthogonal to D) and the palmar normal P. `finger_length` scales the finger joints about their MCP."""

    def __init__(self, skel, side: str, finger_length: float = 1.0):
        self.side = side
        sg = 1.0 if side == "L" else -1.0
        j = lambda name: _np(skel.center(f"{name}_{side}"))
        self.W, self.elbow = j("wrist"), j("humeroulnar")
        self.cmc = {n: j(f"cmc{n}") for n in range(1, 6)}
        self.mcp = {n: j(f"mcp{n}") for n in range(1, 6)}
        k = float(finger_length)
        out = lambda n, p: self.mcp[n] + (p - self.mcp[n]) * k
        self.chain = {n: [self.mcp[n], out(n, j(f"pip{n}")), out(n, j(f"dip{n}")), out(n, _tip(skel, side, n))] for n in FINGERS}
        self.chain[1] = [self.mcp[1], out(1, j("ip1")), out(1, _tip(skel, side, 1))]
        self.D = _unit(self.mcp[3] - self.W)
        r = self.mcp[2] - self.mcp[5]
        self.R = _unit(r - self.D * (r @ self.D))
        self.P = sg * np.cross(self.D, self.R)
        self.row = self.mcp[3]
        self.mid = 0.5 * (self.mcp[2] + self.mcp[5])
        # the thumb is turned a quarter about its axis: its phalanges are drawn in their own bones' palmar direction
        z = lambda bone: _np(skel.bones[f"{bone}_{side}"])[:3, 2]
        self.vdir = {n: [self.P] * 3 for n in FINGERS}
        self.vdir[1] = [z("finger1_proximal"), z("finger1_distal")]


def _pulp(g: _Geo, spec: Mapping[str, Any]) -> float:
    """The pulp beyond the middle finger's bone tip that closes the ANSUR hand length, within the design range."""
    c = g.chain[3]
    path = float(np.linalg.norm(g.row - g.W) + sum(np.linalg.norm(c[i + 1] - c[i]) for i in range(3)))
    lo, hi = spec["pulp"]
    return float(np.clip(spec["target"]["length"] - path, lo, hi))


def _skin_chain(g: _Geo, n: int, pulp: float) -> list[np.ndarray]:
    c = g.chain[n]
    return c[:-1] + [c[-1] + _unit(c[-1] - c[-2]) * pulp]


# ---------------------------------------------------------------------------------------------------------------- lofts


def _loft(origin, A, rows, cap0, cap1, pd, name) -> L.Loft:
    """rows: (s, a, df, db, nf, nb, cu, cv); the palmar direction is about `pd`."""
    u, _ = _across(pd, A)
    sts = [L.Station(s=float(s), a=float(a), df=float(df), db=float(db), nf=float(nf), nb=float(nb), cu=float(cu), cv=float(cv))
           for s, a, df, db, nf, nb, cu, cv in rows]
    return L.Loft(origin, A, u, sts, cap0=float(cap0), cap1=float(cap1), name=name)


def _wrist_section(spec: Mapping[str, Any], dials: Mapping[str, float] | None, z: float = 1.0) -> tuple[float, float, float]:
    w = spec["wrist"]
    girth = float((dials or {}).get("wrist_girth", w["girth"] * z))
    return form.sized(girth, w["aspect"], 0.5, w["nf"], w["nb"])


def _wrist_block(g: _Geo, spec, dials, z: float = 1.0) -> L.Loft:
    """The forearm's wrist section for the last `overlap` mm of the forearm's own axis (the shell's forearm frame)."""
    w = spec["wrist"]
    a, df, db = _wrist_section(spec, dials, z)
    vec = g.W - g.elbow
    length = float(np.linalg.norm(vec))
    u, _ = _across(g.P, vec / length)
    rows = [
        (length - w["overlap"], a * 1.06, df * 1.06, db * 1.06, w["nf"], w["nb"], 0.0, 0.0),
        (length, a, df, db, w["nf"], w["nb"], 0.0, 0.0),
    ]
    stations = [L.Station(s=s, a=a_, df=df_, db=db_, nf=nf, nb=nb) for s, a_, df_, db_, nf, nb, _, _ in rows]
    return L.Loft(g.elbow, vec / length, u, stations, cap0=0.0, cap1=float(w["cap"]), name="wrist_block")


def _row_exponents(spec, z: float) -> tuple[float, float]:
    """The palm row's exponents: the contour of the target breadth and depth whose perimeter is the hand circumference."""
    p, tg = spec["palm"], spec["target"]
    row = next(r for r in p["rows"] if r[0] == 1.0)
    c, _ = C.fit(tg["breadth"] * z, (row[2] + row[3]) * z, tg["circumference"] * z, row[2] / (row[2] + row[3]), p["ratio"])
    return c.nf, c.nb


def _palm(g: _Geo, spec, dials, z: float, adj: float, exps: tuple[float, float]) -> L.Loft:
    p, tg, w = spec["palm"], spec["target"], spec["wrist"]
    dlen = float(np.linalg.norm(g.row - g.W))
    u, v = _across(g.P, g.D)
    off = g.mid - (g.W + g.D * dlen)
    cu, cv = float(off @ u), float(off @ v)
    breadth = tg["breadth"] * z
    wa, wdf, wdb = _wrist_section(spec, dials, z)
    rows = [(0.0, wa, wdf, wdb, w["nf"], w["nb"], 0.0, 0.0)]
    for f, bk, df, db, nf, nb, sh in p["rows"]:
        a = 0.5 * bk * breadth
        if nf is None:
            a += adj
            nf, nb = exps
        rows.append((f * dlen, a, df * z, db * z, nf, nb, cu * sh, cv * sh))
    wb = p["web"]
    rows.append((dlen + wb["past"], 0.5 * wb["bk"] * breadth, wb["df"] * z, wb["db"] * z, wb["nf"], wb["nb"], cu, cv))
    return _loft(g.W, g.D, rows, p["cap0"], wb["cap"], g.P, "palm")


def _thenar(g: _Geo, spec, z: float) -> L.Loft:
    t = spec["thenar"]
    vec = g.mcp[1] - g.cmc[1]
    length = float(np.linalg.norm(vec))
    rows = [(f * length, a * z, df * z, db * z, t["nf"], t["nb"], 0.0, 0.0) for f, a, df, db in t["rows"]]
    return _loft(g.cmc[1], vec / length, rows, t["cap0"], t["cap1"], g.P, "thenar")


def _near(pt: np.ndarray, chains: list[list[np.ndarray]]) -> float:
    """Distance from a point to the nearest of the chains' joint polylines."""
    best = math.inf
    for ch in chains:
        for a, b in zip(ch[:-1], ch[1:]):
            ab = b - a
            t = float(np.clip(((pt - a) @ ab) / (ab @ ab), 0.0, 1.0))
            best = min(best, float(np.linalg.norm(pt - (a + ab * t))))
    return best


def _block(spec, n: int) -> Mapping[str, Any]:
    return spec["thumb"] if n == 1 else spec["finger"]


def _digit(g: _Geo, n: int, spec, z: float, slim: float, pulp: float, b0: float) -> L.Blend:
    """One finger or the thumb as a blend of one loft per phalanx. Half breadths are the design's, held over the bone floor and
    (beyond the web) under half the distance to the neighbouring fingers less the gap."""
    blk = _block(spec, n)
    pts = _skin_chain(g, n, pulp)
    w_full = blk["width"][str(n)] * spec["target"]["breadth"] * z * slim
    ks = blk["scale"][str(n)]
    near = [g.chain[m] for m in (n - 1, n + 1) if n in FINGERS and m in FINGERS]
    travelled = 0.0
    lofts = []
    names = blk["segments"]
    for k, name in enumerate(names):
        c0, c1 = pts[k], pts[k + 1]
        vec = c1 - c0
        length = float(np.linalg.norm(vec))
        A = vec / length
        last = k == len(names) - 1
        prof = blk["profile"][name]

        def rows_for(span: float):
            rows = []
            for f, wf, share, floor_b in prof:
                s = f * span
                a = 0.5 * w_full * wf
                if near and blk["web"] > 0 and travelled + s >= blk["web"]:
                    a = min(a, 0.5 * (_near(c0 + A * s, near) - blk["gap"]))
                a = max(a, floor_b * b0 * ks)
                depth = 2.0 * a / blk["ratio"]
                df = max(share * depth, blk["floor_df"] * b0 * ks)
                db = max((1.0 - share) * depth, blk["floor_db"] * b0 * ks)
                rows.append((s, a, df, db, blk["nf"], blk["nb"], 0.0, 0.0))
            return rows

        if last:
            cap1 = blk["tip_cap"] * 2.0 * rows_for(length)[-1][1]
            rows = rows_for(length - cap1)
            cap1 = blk["tip_cap"] * 2.0 * rows[-1][1]
        else:
            rows = rows_for(length)
            cap1 = blk["joint_cap"] * rows[-1][1]
        cap0 = blk["joint_cap"] * rows[0][1]
        lofts.append(_loft(c0, A, rows, cap0, cap1, g.vdir[n][min(k, len(g.vdir[n]) - 1)], f"digit{n}_{name}_{g.side}"))
        travelled += length
    return L.Blend(lofts, k=spec["blend"]["joint"], name=f"digit{n}_{g.side}")


def _compose(g: _Geo, spec, dials, z: float, slim: float, pulp: float, adj: float, exps, b0: float) -> L.Blend:
    bl = spec["blend"]
    inner = L.Blend([_wrist_block(g, spec, dials, z), _palm(g, spec, dials, z, adj, exps), _thenar(g, spec, z)], k=bl["palm"], name="palm")
    digits = [_digit(g, n, spec, z, slim, pulp, b0) for n in (1, 2, 3, 4, 5)]
    row, axis, past, fall, kweb, kfin = g.row, g.D, bl["web_past"], bl["fall"], bl["web"], bl["fingers"]

    def radius(p: Tensor) -> Tensor:
        t = (p - F._t(row, p)) @ F._t(axis, p)
        x = torch.clamp((t - past) / fall, 0.0, 1.0)
        x = x * x * (3.0 - 2.0 * x)
        return kweb + (kfin - kweb) * x

    return L.Blend([inner] + digits, k=F.Fn(radius, kweb), name="hand_base")


# ---------------------------------------------------------------------------------------------------------------- measuring


def _march(node: F.Node, origins: np.ndarray, dirs: np.ndarray, reach: float, steps: int = 96, refine: int = 24) -> np.ndarray:
    """The distance along each ray (inside point, unit direction) to where it leaves the skin; nan where the origin is not
    inside or the ray stays inside for `reach` mm."""
    o = torch.as_tensor(np.asarray(origins, dtype=np.float64), dtype=torch.float32)
    d = torch.as_tensor(np.asarray(dirs, dtype=np.float64), dtype=torch.float32)
    n = o.shape[0]
    with torch.no_grad():
        ts = torch.linspace(0.0, reach, steps, dtype=torch.float32)
        pts = o[:, None, :] + ts[None, :, None] * d[:, None, :]
        val = node.sdf(pts.reshape(-1, 3), 10.0).reshape(n, steps)
        outside = val > 0
        first = torch.argmax(outside.to(torch.int64), dim=1)
        found = outside.any(dim=1) & (first > 0)
        lo, hi = ts[(first - 1).clamp(min=0)], ts[first]
        for _ in range(refine):
            mid = 0.5 * (lo + hi)
            inside = node.sdf(o + mid[:, None] * d, 10.0) <= 0
            lo = torch.where(inside, mid, lo)
            hi = torch.where(inside, hi, mid)
        t = torch.where(found, 0.5 * (lo + hi), torch.full_like(lo, float("nan")))
    return t.double().numpy()


def _ring(node: F.Node, centre: np.ndarray, e1: np.ndarray, e2: np.ndarray, n: int = 120, reach: float = 70.0) -> float:
    """The perimeter of the skin's section in the plane of e1, e2 about an inside point (rays every 360/n degrees)."""
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    d = np.cos(th)[:, None] * e1[None] + np.sin(th)[:, None] * e2[None]
    t = _march(node, np.repeat(centre[None], n, 0), d, reach)
    ring = centre[None] + t[:, None] * d
    return float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum())


def _breadth(node: F.Node, g: _Geo) -> float:
    """Skin to skin along the line through the MCP2 and MCP5 centres (metacarpale II to V)."""
    line = _unit(g.mcp[2] - g.mcp[5])
    t = _march(node, np.stack([g.mcp[2], g.mcp[5]]), np.stack([line, -line]), 45.0)
    return float(np.linalg.norm(g.mcp[2] - g.mcp[5]) + t.sum())


def measure(node: F.Node, skel, side: str) -> dict[str, float]:
    """The hand read off a skin field: breadth (metacarpale II to V), length (wrist centre to the middle fingertip, along the
    joints), circumference (a tape over those two landmarks) and girth2..girth5 (finger girths at 0.6 of the proximal phalanx)."""
    g = _Geo(skel, side)
    out = {"breadth": _breadth(node, g)}
    c = g.chain[3]
    mid = 0.5 * (c[2] + c[3])
    t = float(_march(node, mid[None], _unit(c[3] - c[2])[None], 45.0)[0])
    out["length"] = float(np.linalg.norm(g.row - g.W) + np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[1])
                          + 0.5 * np.linalg.norm(c[3] - c[2]) + t)
    out["circumference"] = _ring(node, g.mid, g.R, g.P)
    from ..girths import tape_girth

    def to_axis(P: torch.Tensor, n: int) -> torch.Tensor:
        a = torch.tensor(g.chain[n][0], dtype=P.dtype, device=P.device)
        b = torch.tensor(g.chain[n][1], dtype=P.dtype, device=P.device)
        ab = b - a
        t = (((P - a) @ ab) / (ab @ ab)).clamp(0.0, 1.0)
        return torch.linalg.norm(P - (a + t[:, None] * ab), dim=1)

    for n in FINGERS:
        # the tape round the proximal phalanx past the web: its section, each point the nearest finger's (relaxed fingers
        # nearly touch, and a tape goes round one finger)
        c = g.chain[n]
        A = _unit(c[1] - c[0])
        at = torch.tensor(c[0] + 0.6 * (c[1] - c[0]), dtype=torch.float32)
        others = [m for m in FINGERS if m != n]
        keep = lambda P, n=n, others=others: to_axis(P, n) <= torch.stack([to_axis(P, m) for m in others]).min(0).values
        got = tape_girth(node, at, torch.tensor(A, dtype=torch.float32), 16.0, 0.25, keep=keep)
        out[f"girth{n}"] = float("nan") if got is None else float(got)
    return out


# ---------------------------------------------------------------------------------------------------------------- details


def _features(base: F.Node, g: _Geo, spec, z: float, slim: float, pulp: float) -> list[FT.Feature]:
    """Creases, nails, knuckles, wrist and palm details, each laid on the skin where a ray from inside the hand leaves it."""
    det = spec["details"]
    reqs: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict]] = []

    def want(origin, outward, along, **kw):
        reqs.append((np.asarray(origin, float), np.asarray(outward, float), np.asarray(along, float), kw))

    dlen = float(np.linalg.norm(g.row - g.W))
    cr, nl, kn = det["crease"], det["nail"], det["knuckle"]
    for n in (1, 2, 3, 4, 5):
        blk = _block(spec, n)
        pts = _skin_chain(g, n, pulp)
        axes = [_unit(pts[k + 1] - pts[k]) for k in range(len(pts) - 1)]
        vd = g.vdir[n]
        w_full = blk["width"][str(n)] * spec["target"]["breadth"] * z * slim
        half = cr["half"] * w_full

        def crease(name, origin, A, k):
            _, v = _across(vd[min(k, len(vd) - 1)], A)
            want(origin, v, A, name=name, kind="groove", A=cr["A"], center=None, path=[[-half, 0.0], [half, 0.0]],
                 width=cr["width"], fade=cr["fade"], depth=cr["depth"])

        crease(f"crease_mcp{n}_{g.side}", pts[0] + axes[0] * cr["mcp_past"], axes[0], 0)
        for k in range(1, len(pts) - 1):
            crease(f"crease_{n}_{k}_{g.side}", pts[k], _unit(axes[k - 1] + axes[k]), k)
        # the nail on the distal phalanx's dorsal side
        k = len(axes) - 1
        A = axes[k]
        _, v = _across(vd[min(k, len(vd) - 1)], A)
        ld = float(np.linalg.norm(g.chain[n][-1] - g.chain[n][-2]))
        hw, hl = 0.5 * nl["width"] * 0.84 * w_full, 0.25 * nl["length"] * 2.0 * ld
        centre = pts[k] + A * (nl["centre"] * ld)
        want(centre, -v, A, name=f"nail_{n}_{g.side}", kind="dome", A=nl["plate"], ru=(hw, hw), rv=(hl, hl), alpha=(0.2, 0.2),
             depth=nl["depth"])
        want(centre, -v, A, name=f"nail_folds_{n}_{g.side}", kind="groove", A=nl["groove"],
             path=[[-hw, hl], [-hw, -hl], [hw, -hl], [hw, hl]], width=nl["groove_width"], fade=nl["fade"], depth=nl["depth"])
        if n in FINGERS:
            for joint, key in ((0, "mcp"), (1, "pip")):
                Aj = axes[0] if joint == 0 else _unit(axes[0] + axes[1])
                _, v = _across(vd[0], Aj)
                r = kn[key]
                want(pts[joint], -v, Aj, name=f"knuckle_{key}{n}_{g.side}", kind="dome", A=kn["A"], ru=(r, r), rv=(r, r),
                     alpha=(1.0, 1.0), depth=kn["depth"])
    # the palm: creases about the palm axis, the hypothenar on its ulnar border
    pc = det["palm"]
    U = np.cross(g.D, g.P)
    sr = 1.0 if float(U @ g.R) >= 0 else -1.0
    for crs in pc["creases"]:
        at = g.W + g.D * (crs["at"] * dlen)
        path = [[sr * x * z, y * z] for x, y in crs["path"]]
        want(at, g.P, g.D, name=f"palm_{crs['name']}_{g.side}", kind="groove", A=pc["A"], path=path, width=pc["width"],
             fade=pc["fade"], depth=pc["depth"])
    wc = det["wrist"]
    for i, s in enumerate(wc["at"]):
        want(g.W + g.D * s, g.P, g.D, name=f"wrist_crease{i}_{g.side}", kind="groove", A=wc["A"],
             path=[[-wc["half"] * 54.0 * z, 0.0], [wc["half"] * 54.0 * z, 0.0]], width=wc["width"], fade=wc["fade"], depth=wc["depth"])
    ht = det["hypothenar"]
    want(g.W + g.D * (ht["at"] * dlen) + g.R * (ht["radial"] * z), g.P, g.D, name=f"hypothenar_{g.side}", kind="dome", A=ht["A"],
         ru=(ht["ru"] * z, ht["ru"] * z), rv=(ht["rv"] * z, ht["rv"] * z), alpha=(ht["alpha"], ht["alpha"]), depth=ht["depth"])
    t = _march(base, np.stack([r[0] for r in reqs]), np.stack([r[1] for r in reqs]), 60.0)
    out = []
    for (origin, outward, along, kw), ti in zip(reqs, t.tolist()):
        if not math.isfinite(ti):
            continue
        kw = {k: v for k, v in kw.items() if k != "center"}
        out.append(FT.Feature(center=origin + outward * ti, N=outward, V=along, **kw))
    return out


# ---------------------------------------------------------------------------------------------------------------- the hand


def hand(skel, side: str, spec: Mapping[str, Any], dials: Mapping[str, float] | None = None) -> F.Node:
    """The skin field of one hand (see the module docstring). `dials`: hand_size scales every cross-section and the breadth
    target, finger_length scales the finger joints about their MCP, finger_slimness the digits' breadth and depth (all 1.0
    when absent) and wrist_girth (mm) replaces the design's wrist girth with the shell's calibrated one."""
    z, fl, slim = _dial(dials, "hand_size"), _dial(dials, "finger_length"), _dial(dials, "finger_slimness")
    g = _Geo(skel, side, fl)
    b0 = float(skel.res["hand.breadth"])
    pulp = _pulp(g, spec)
    exps = _row_exponents(spec, z)
    cal = spec["calibrate"]
    target = spec["target"]["breadth"] * z
    adj = 0.0
    for i in range(int(cal["rounds"]) + 1):
        base = _compose(g, spec, dials, z, slim, pulp, adj, exps, b0)
        if i == int(cal["rounds"]):
            break
        miss = target - _breadth(base, g)
        if not math.isfinite(miss) or abs(miss) <= cal["tol"]:
            break
        adj = float(np.clip(adj + 0.5 * miss, -cal["limit"], cal["limit"]))
    return FT.Displace(base, _features(base, g, spec, z, slim, pulp), lip=spec["lip"], name=f"hand_{side}")
