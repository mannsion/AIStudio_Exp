"""The aesthetic canons of the design solve (docs/design.md §7.1): named ratios and angles over measurements, each with a band per
sex and style (plans/human/canons/canons.json), and the face measures they read.

A canon has a `kind` (`norm`: a measured population band; `ideal`: an aesthetic ideal, whose band is hand-set around the cited value;
every non-natural style's band is an ideal) and a `form` over its `terms` (measure names; face ones are `face.<name>`):

- `ratio`: the first term over the second; `difference`: the first minus the second;
- `value`: the single term as it is (an angle in degrees);
- `equal`: the largest term over the smallest (1 when they are all equal).

`load_canons` picks the bands of a sex and style: a style with no band for a canon falls back to that canon's `natural` band, a canon
with no band for the sex (the bust drop for men) is left out, and style `none` has no canons. `residual` is 0 inside a band and, outside,
the distance to the nearest edge in band widths, so a residual means the same for every canon. `beauty_residuals` is the same residual as a torch tensor, differentiable in the measures, for the inverse fit's E_beauty (a canon's
`weight` scales it: the phi mask is a soft prior). `canons_from_dials` reads the
`aesthetics` dials (plans/human/dials/aesthetics.json). `face_landmarks` casts the soft-tissue landmarks onto a built head's skin field and `face_measures` turns them (mm) into the
measures the face canons read. Nothing here judges by eye: every value is measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from . import field as F, frames
from .resolve import Resolved
from .schema import Plan, PlanError

Tensor = torch.Tensor
STYLES = ("none", "natural", "athletic", "hourglass", "v_taper", "classical")
DIAL_CANONS = {"whr": ("whr", 1.0), "shoulder_hip": ("shoulder_hip", 1.0), "leg_ratio": ("leg_ratio", 1.0),
               "head_units": ("head_units", 1.0), "navel_ratio": ("navel_ratio", 1.0), "bust_drop_cm": ("bust_drop", 10.0)}  # dial -> (canon, factor to the canon's unit)


@dataclass(frozen=True)
class Canon:
    id: str
    label: str
    scope: str  # "body" | "face"
    form: str  # "ratio" | "difference" | "value" | "equal"
    terms: tuple[str, ...]
    band: tuple[float, float]
    unit: str
    source: str
    unverified: bool
    kind: str = "norm"  # "norm" | "ideal"
    weight: float = 1.0


def load_canons(plan: Plan, sex: str, style: str, overrides: Mapping[str, float] | None = None, tolerance: float = 0.01) -> list[Canon]:
    """The canons of a sex and style; `overrides` ({canon id: target}) replace a band by target ± tolerance·|target|."""
    if style not in STYLES:
        raise PlanError(f"The style must be one of {', '.join(STYLES)}, not {style!r}.")
    if style == "none":
        return []
    overrides = overrides or {}
    out: list[Canon] = []
    for rec in plan.bases("canons").values():
        bands = (rec.get("bands") or {}).get(sex)
        if not bands:
            continue
        key = style if style in bands else "natural"
        if key not in bands:
            continue
        lo, hi = (float(x) for x in bands[key])
        src = (rec.get("srcs") or {}).get(f"{sex}.{key}") or rec.get("src", "")
        unverified = f"{sex}.{key}" in (rec.get("unverified_bands") or [])
        if rec["id"] in overrides:
            v = float(overrides[rec["id"]])
            lo, hi = v - tolerance * abs(v), v + tolerance * abs(v)
            src, unverified = "dial", False
        kind = rec.get("kind", "norm") if key == "natural" else "ideal"
        out.append(Canon(rec["id"], rec.get("label", rec["id"]), rec["scope"], rec["form"], tuple(rec["terms"]), (lo, hi),
                         rec.get("unit", ""), src, unverified, kind, float(rec.get("weight", 1.0))))
    return out


def canons_from_dials(plan: Plan, res: Resolved) -> tuple[list[Canon], float, float]:
    """(canons, beauty weight, face weight) from the `aesthetics` dials of a resolved body."""
    options = plan.get("dials", "style")["options"]
    idx = res.get("dial.style")
    style = options[int(round(float(idx)))] if idx is not None else "natural"
    overrides = {}
    for dial, (canon, factor) in DIAL_CANONS.items():
        v = res.get(f"dial.{dial}")
        if v is not None:
            overrides[canon] = float(v) * factor
    beauty, face = res.get("dial.beauty_weight"), res.get("dial.face_weight")
    return (load_canons(plan, res.sex, style, overrides),
            1.0 if beauty is None else float(beauty), 1.0 if face is None else float(face))


def value(canon: Canon, measures: Mapping[str, float]) -> float | None:
    """The canon's measured value, None when a term is missing (or a divisor is not positive)."""
    if any(t not in measures for t in canon.terms):
        return None
    x = [float(measures[t]) for t in canon.terms]
    if canon.form == "value":
        return x[0]
    if canon.form == "difference":
        return x[0] - x[1]
    if canon.form == "ratio":
        return x[0] / x[1] if x[1] > 0 else None
    if canon.form == "equal":
        return max(x) / min(x) if min(x) > 0 else None
    raise PlanError(f"Canon {canon.id!r} has unknown form {canon.form!r}.")


def residual(canon: Canon, measures: Mapping[str, float]) -> float | None:
    """0 inside the band; outside, the distance to the nearest edge over the band's width (over 5 % of its centre for a zero width)."""
    v = value(canon, measures)
    if v is None:
        return None
    lo, hi = canon.band
    dist = lo - v if v < lo else v - hi if v > hi else 0.0
    if dist == 0.0:
        return 0.0
    width = hi - lo
    scale = width if width > 0 else 0.05 * abs((lo + hi) / 2)
    return dist / (scale if scale > 0 else 1.0)


def beauty_residuals(canons: Sequence[Canon], measures: Mapping[str, Any]) -> Tensor:
    """The residuals of the canons whose terms `measures` all holds, as a (n,) tensor in the canons' order (`usable` names them):
    0 inside the band, outside the distance to the nearest edge over the band's width (as `residual`), times the canon's weight.
    Measures are floats or tensors; the result is differentiable in them (the gradient is the band edge's slope, 0 inside)."""
    out = []
    for c in usable(canons, measures):
        v = _value_t(c, measures)
        lo, hi = c.band
        width = hi - lo
        scale = width if width > 0 else 0.05 * abs((lo + hi) / 2)
        out.append(c.weight * (torch.relu(lo - v) + torch.relu(v - hi)) / (scale if scale > 0 else 1.0))
    return torch.stack(out) if out else torch.zeros(0, dtype=frames.DTYPE)


def usable(canons: Sequence[Canon], measures: Mapping[str, Any]) -> list[Canon]:
    """The canons `beauty_residuals` scores: every term measured (and a divisor positive)."""
    return [c for c in canons if value(c, {k: float(v) if not isinstance(v, torch.Tensor) else float(v.detach()) for k, v in measures.items()
                                           if k in c.terms}) is not None]


def _value_t(canon: Canon, measures: Mapping[str, Any]) -> Tensor:
    x = [torch.as_tensor(measures[t], dtype=frames.DTYPE) for t in canon.terms]
    if canon.form == "value":
        return x[0]
    if canon.form == "difference":
        return x[0] - x[1]
    if canon.form == "ratio":
        return x[0] / x[1]
    s = torch.stack(x)
    return s.max() / s.min()


def score(canons: Sequence[Canon], measures: Mapping[str, float]) -> list[dict]:
    """One row per canon for fit.json: value, band, inside, residual, unit, source; missing terms are named."""
    rows = []
    for c in canons:
        v, r = value(c, measures), residual(c, measures)
        row = {"id": c.id, "label": c.label, "scope": c.scope, "value": v, "band": [c.band[0], c.band[1]],
               "inside": None if v is None else r == 0.0, "residual": r, "unit": c.unit, "src": c.source, "unverified": c.unverified,
               "kind": c.kind}
        if v is None:
            row["missing"] = [t for t in c.terms if t not in measures]
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------------------------ the face

# The head frame of the landmarks (mm): x to the subject's left (`_l` at +x), y up, z forward; the head upright (the Frankfort
# horizontal is the x-z plane, which the Legan-Burstone chin line and the E-line read).
FACE_LANDMARKS = ("trichion", "glabella", "nasion", "subnasale", "pronasale", "labrale_superius", "stomion", "labrale_inferius",
                  "pogonion", "gnathion", "menton", "endocanthion_l", "endocanthion_r", "exocanthion_l", "exocanthion_r", "alare_l",
                  "alare_r", "cheilion_l", "cheilion_r", "zygion_l", "zygion_r", "gonion_l", "gonion_r", "condylion_l", "condylion_r",
                  "cervical")
# measure -> its two landmarks (Farkas 1994, Anthropometry of the Head and Face: tr-g, g-sn, sn-gn, en-en, ex-en, al-al, ch-ch, n-gn, zy-zy;
# tr-gn is the face length of Pallett 2010)
FACE_DISTANCES = {"face.tr_g": ("trichion", "glabella"), "face.g_sn": ("glabella", "subnasale"), "face.sn_gn": ("subnasale", "gnathion"),
                  "face.en_en": ("endocanthion_l", "endocanthion_r"), "face.ex_en_l": ("exocanthion_l", "endocanthion_l"),
                  "face.ex_en_r": ("exocanthion_r", "endocanthion_r"), "face.al_al": ("alare_l", "alare_r"),
                  "face.ch_ch": ("cheilion_l", "cheilion_r"), "face.n_gn": ("nasion", "gnathion"), "face.zy_zy": ("zygion_l", "zygion_r"),
                  "face.tr_gn": ("trichion", "gnathion")}
# landmarks cast from a point of the skeleton (the skeleton point itself when it lies inside the skin) along a direction (head frame),
# or from a construction: fractions of the skeleton's own face height h (nasion to gnathion), d (subnasale to gnathion) and the
# bizygomatic breadth w (Farkas 1994 young-adult proportions: n-sn 0.45 h, tr-g = g-sn, ls 0.12 d, stomion 0.33 d, li 0.47 d,
# en 0.12 w, ex 0.37 w, al 0.13 w, ch 0.19 w); a skeleton landmark of the landmark's own name replaces its construction
LIP_AT = {"labrale_superius": 0.12, "stomion": 0.33, "labrale_inferius": 0.47}
LATERAL_AT = {"endocanthion": 0.12, "exocanthion": 0.37, "alare": 0.13, "cheilion": 0.19}
CAST_REACH = 220.0
CAST_STEPS = 220
CAST_BISECT = 24
SCAN = 7  # heights tried for the most anterior point (pronasale, pogonion)


def _cast(skin: F.Node, origin: Tensor, direction: Tensor, names: Sequence[str]) -> Tensor:
    """Where each ray leaves the skin: origins (N, 3) inside it, unit directions (N, 3). The first sign change of the field along the
    ray is bracketed on a 1 mm march, bisected, and the last secant is taken with gradients, so the point follows the skin's parameters."""
    n = origin.shape[0]
    t = torch.linspace(0.0, CAST_REACH, CAST_STEPS, dtype=frames.DTYPE)
    with torch.no_grad():
        s = F.evaluate(skin, (origin[:, None, :] + t[None, :, None] * direction[:, None, :]).reshape(-1, 3)).reshape(n, CAST_STEPS)
        out = s > 0
        if bool((out[:, 0] | ~out.any(1)).any()):
            bad = [names[i] for i in torch.nonzero(out[:, 0] | ~out.any(1)).flatten().tolist()]
            raise PlanError(f"Face landmark ray does not cross the skin within {CAST_REACH:g} mm (origin outside it, or the skin out of reach): {', '.join(bad)}.")
        hi = out.to(torch.int64).argmax(1)
        lo_t, hi_t = t[hi - 1], t[hi]
        for _ in range(CAST_BISECT):
            mid = 0.5 * (lo_t + hi_t)
            inside = F.evaluate(skin, origin + mid[:, None] * direction) <= 0
            lo_t, hi_t = torch.where(inside, mid, lo_t), torch.where(inside, hi_t, mid)
    p0, p1 = origin + lo_t[:, None] * direction, origin + hi_t[:, None] * direction
    s0, s1 = F.evaluate(skin, p0), F.evaluate(skin, p1)
    w = s0 / torch.where((s0 - s1).abs() < 1e-12, torch.ones_like(s0), s0 - s1)
    return p0 + w[:, None] * (p1 - p0)


def face_landmarks(skin_sdf: F.Node, skeleton_landmarks: Mapping[str, Sequence[float] | Tensor]) -> dict[str, Tensor]:
    """The soft-tissue landmarks of a built head, each a (3,) float64 tensor (mm) cast onto the skin field from a skeleton landmark
    (or a construction, FACE_LANDMARKS' comment) along a stated direction, differentiable in the skin's and the skeleton's parameters.

    `skeleton_landmarks` (head frame, x left, y up, z forward) needs `glabella`, `nasion` and `menton` (`gnathion` defaults to it);
    `zygion_l/r` and `gonion_l/r` are cast outward from the bone (a missing side is the other mirrored; none leaves the landmark out);
    `condylion_l/r` are passed through. Any landmark of FACE_LANDMARKS given as a skeleton point is the origin of its own ray. Casts:
    glabella, nasion, trichion, subnasale, lips, canthi, alare, cheilion, cervical forward (+z); gnathion forward-down; menton down; zygion
    outward (±x); gonion outward-down-back; pronasale and pogonion the most anterior of SCAN forward rays between their bounding heights
    (nasion to subnasale; gnathion to the lower lip). The cervical point is the neck's front at the chin's height less half d, cast from
    a point in the neck; a ray whose origin is not inside the skin raises PlanError."""
    sk = {k: torch.as_tensor(v, dtype=frames.DTYPE).reshape(3) for k, v in skeleton_landmarks.items()}
    for need in ("glabella", "nasion", "menton"):
        if need not in sk:
            raise PlanError(f"face_landmarks needs the skeleton landmark {need!r}.")
    glab, nas, men = sk["glabella"], sk["nasion"], sk["menton"]
    gna = sk.get("gnathion", men)

    def mirrored(name: str) -> Tensor | None:
        got = sk.get(name)
        if got is not None:
            return got
        other = sk.get(name[:-1] + ("r" if name.endswith("l") else "l"))
        return None if other is None else other * torch.tensor([-1.0, 1.0, 1.0], dtype=frames.DTYPE)

    def vec(x, y, z) -> Tensor:
        return torch.stack([torch.as_tensor(v, dtype=frames.DTYPE) for v in (x, y, z)])

    def unit(*v) -> Tensor:
        u = torch.tensor(v, dtype=frames.DTYPE)
        return u / torch.linalg.norm(u)

    fwd = unit(0, 0, 1)
    h = nas[1] - gna[1]
    y_sn = sk["subnasale"][1] if "subnasale" in sk else nas[1] - 0.45 * h
    d = y_sn - gna[1]
    z0 = torch.min(torch.stack([glab[2], nas[2], men[2], gna[2]])) - 20.0
    zyl, zyr = mirrored("zygion_l"), mirrored("zygion_r")
    w = (zyl[0] - zyr[0]) if zyl is not None and zyr is not None else torch.as_tensor(130.0, dtype=frames.DTYPE)
    rays: dict[str, tuple[Tensor, Tensor]] = {
        "glabella": (glab, fwd), "nasion": (nas, fwd),
        "trichion": (vec(0, glab[1] + (glab[1] - y_sn), glab[2] - 40.0), fwd),
        "subnasale": (vec(0, y_sn, z0), fwd),
        "gnathion": (gna, unit(0, -1, 1)), "menton": (men, unit(0, -1, 0)),
        "cervical": (vec(0, men[1] - 0.5 * d, men[2] - 90.0), fwd),
    }
    for name, f in LIP_AT.items():
        rays[name] = (vec(0, y_sn - f * d, z0), fwd)
    for name, f in LATERAL_AT.items():
        y = y_sn + 0.15 * (nas[1] - y_sn) if name == "alare" else nas[1] if name != "cheilion" else y_sn - LIP_AT["stomion"] * d
        for side, sign in (("l", 1.0), ("r", -1.0)):
            rays[f"{name}_{side}"] = (vec(sign * f * w, y, z0), fwd)
    for name in ("zygion", "gonion"):
        for side, sign in (("l", 1.0), ("r", -1.0)):
            bone = mirrored(f"{name}_{side}")
            if bone is not None:
                rays[f"{name}_{side}"] = (bone, unit(sign, 0, 0) if name == "zygion" else unit(sign, -0.5, -0.5))
    for name in list(rays):
        if name in sk and name not in ("glabella", "nasion", "menton", "gnathion"):
            rays[name] = (sk[name], rays[name][1])
    scans = {"pronasale": torch.linspace(0, 1, SCAN, dtype=frames.DTYPE) * (nas[1] - 0.15 * h - (y_sn + 0.1 * d)) + (y_sn + 0.1 * d),
             "pogonion": torch.linspace(0, 1, SCAN, dtype=frames.DTYPE) * ((y_sn - LIP_AT["labrale_inferius"] * d - 0.2 * d) - (gna[1] + 0.1 * d)) + (gna[1] + 0.1 * d)}
    names = list(rays) + [f"{n}#{i}" for n in scans for i in range(SCAN)]
    origins = [rays[n][0] for n in rays] + [vec(0, y, z0) for ys in scans.values() for y in ys]
    dirs = [rays[n][1] for n in rays] + [fwd] * (SCAN * len(scans))
    hits = _cast(skin_sdf, torch.stack(origins), torch.stack(dirs), names)
    out = {n: hits[i] for i, n in enumerate(rays)}
    for k, name in enumerate(scans):
        block = hits[len(rays) + k * SCAN: len(rays) + (k + 1) * SCAN]
        out[name] = block[torch.argmax(block[:, 2])]
    for side in ("l", "r"):
        con = mirrored(f"condylion_{side}")
        if con is not None:
            out[f"condylion_{side}"] = con
    return out


def _angle_deg(vertex: Sequence[float] | Tensor, a: Sequence[float] | Tensor, b: Sequence[float] | Tensor) -> Tensor | None:
    u = torch.as_tensor(a, dtype=frames.DTYPE) - torch.as_tensor(vertex, dtype=frames.DTYPE)
    w = torch.as_tensor(b, dtype=frames.DTYPE) - torch.as_tensor(vertex, dtype=frames.DTYPE)
    nu, nw = torch.linalg.norm(u), torch.linalg.norm(w)
    if float(nu) == 0 or float(nw) == 0:
        return None
    return torch.rad2deg(torch.acos(torch.clamp((u * w).sum() / (nu * nw), -1.0 + 1e-12, 1.0 - 1e-12)))


def face_measures(landmarks: Mapping[str, Sequence[float] | Tensor]) -> dict[str, Any]:
    """The measures the face canons read from soft-tissue landmarks (mm; angles in degrees); a measure with a missing landmark is
    left out. Floats for plain coordinates, tensors (differentiable) when any landmark is one.
    Farkas distances (FACE_DISTANCES); `face.gonial_angle_deg` (gonion between condylion and menton, both sides' mean);
    `face.eye_mouth` (the eyes' centre to the stomion) and `face.interpupillary` (between the centres of the two eye fissures, Pallett 2010);
    `face.pog_sn_perp` (pogonion less subnasale along z: Legan-Burstone, upright head; negative = behind); `face.e_upper` and `face.e_lower`
    (the lips' signed distance in y-z to the line pronasale-pogonion; negative = behind it: Ricketts); `face.nasolabial_deg` (at the
    subnasale between pronasale and labrale superius); `face.goode` (pronasale's z over the alare's mean z, over nasion-pronasale length);
    `face.cervicomental_deg` (at the cervical point between menton and the neck line to `neck_base`, else straight down)."""
    tensors = any(isinstance(v, torch.Tensor) for v in landmarks.values())
    lm = {k: torch.as_tensor(v, dtype=frames.DTYPE).reshape(3) for k, v in landmarks.items()}
    out: dict[str, Tensor] = {}
    for name, (a, b) in FACE_DISTANCES.items():
        if a in lm and b in lm:
            out[name] = torch.linalg.norm(lm[a] - lm[b])
    angles = []
    for s in ("l", "r"):
        if all(k in lm for k in (f"gonion_{s}", f"condylion_{s}", "menton")):
            a = _angle_deg(lm[f"gonion_{s}"], lm[f"condylion_{s}"], lm["menton"])
            if a is not None:
                angles.append(a)
    if angles:
        out["face.gonial_angle_deg"] = sum(angles) / len(angles)
    eyes = {s: (lm[f"endocanthion_{s}"] + lm[f"exocanthion_{s}"]) / 2 for s in ("l", "r") if f"endocanthion_{s}" in lm and f"exocanthion_{s}" in lm}
    if len(eyes) == 2:
        out["face.interpupillary"] = torch.linalg.norm(eyes["l"] - eyes["r"])
        if "stomion" in lm:
            out["face.eye_mouth"] = torch.linalg.norm((eyes["l"] + eyes["r"]) / 2 - lm["stomion"])
    if "pogonion" in lm and "subnasale" in lm:
        out["face.pog_sn_perp"] = lm["pogonion"][2] - lm["subnasale"][2]
    if "pronasale" in lm and "pogonion" in lm:
        t = lm["pronasale"][1:] - lm["pogonion"][1:]  # (y, z), from the chin up to the nose tip
        n = torch.stack([-t[1], t[0]])
        n = n if float(n[1]) >= 0 else -n  # pointing forward
        n = n / torch.linalg.norm(n)
        for key, lip in (("face.e_upper", "labrale_superius"), ("face.e_lower", "labrale_inferius")):
            if lip in lm:
                out[key] = ((lm[lip][1:] - lm["pogonion"][1:]) * n).sum()
        if "subnasale" in lm and "labrale_superius" in lm:
            a = _angle_deg(lm["subnasale"], lm["pronasale"], lm["labrale_superius"])
            if a is not None:
                out["face.nasolabial_deg"] = a
    if "pronasale" in lm and "nasion" in lm and "alare_l" in lm and "alare_r" in lm:
        length = torch.linalg.norm(lm["pronasale"] - lm["nasion"])
        out["face.goode"] = (lm["pronasale"][2] - (lm["alare_l"][2] + lm["alare_r"][2]) / 2) / length
    if "cervical" in lm and "menton" in lm:
        base = lm.get("neck_base", lm["cervical"] - torch.tensor([0.0, 50.0, 0.0], dtype=frames.DTYPE))
        a = _angle_deg(lm["cervical"], lm["menton"], base)
        if a is not None:
            out["face.cervicomental_deg"] = a
    return out if tensors else {k: float(v) for k, v in out.items()}
