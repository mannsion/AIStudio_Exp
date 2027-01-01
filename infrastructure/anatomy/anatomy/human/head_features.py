"""The head's features as real geometry, from the measured tables in plans/human/head/measures.json (docs/peak-human.md section 4.3).

Everything here is a pure function of numbers and torch points (world mm, +x left, +y up, +z anterior, the Frankfurt plane level):

- `tables()`, `Identity`, `identity()`: the tables, and a person's dials sampled in a whitened statistical space around their means
  and spreads (a Cholesky factor of a correlation matrix written out below, a version-pinned generator from the seed), with natural
  left-right asymmetry and a radius cap, so two seeds are two people and one seed is always the same person;
- `depth_table()`: the T-Table rows for a sex and an age, each with its mean, spread and the seed's offset;
- field primitives (`smin`, `smax`, ellipsoid, swept tube, the lens of a fissure, the ear's relief) and the feature solids that
  `head.py` joins into the skin by smooth minimum and maximum: `eye_parts`, `nose_parts`, `lip_fields`, `ear_parts`, `neck_parts`;
- `measure()`: the emergent measures read off a finished mesh (face width, nose width, mouth width, intercanthal, fissure, thirds).

Nothing here knows a mesh template: every surface is a field of the skull's own landmarks and a measured dimension.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

Tensor = torch.Tensor
VERSION = 1          # the sampler's version: a seed gives the same person for as long as this is the same
PERSON_SPREAD = 0.45  # how far from the population's mean a person's features lie, in its spreads: a face far off the mean in several features at once reads as a caricature
RADIUS_CAP = 2.4     # the whitened sample's length, in units of sqrt(dimensions): a person within the bulk of the population
ADULT_REF_AGE = 25.0
_TABLES = Path(__file__).resolve().parent.parent / "plans" / "human" / "head" / "measures.json"


def tables() -> dict[str, Any]:
    return json.loads(_TABLES.read_text())


# ---------------------------------------------------------------------------------------------------------------- identity

# name: (group, correlation partners: [(other, rho)]). The dials a person is made of, in a fixed order; each takes its mean and
# spread from `norms` for the sex (face width and the like are the skull's, not dials). Correlations are the physical ones: a wide
# nose with a wide mouth, a long ear with a wide ear, a full upper lip with a full lower lip; they are design values.
DIALS = ("face_depth", "cheek_fullness", "nose_width", "tip_projection", "nasolabial_angle", "bridge", "tip_size", "nostril", "alar_flare",
         "mouth_width", "upper_vermilion", "lower_vermilion", "philtrum_width", "bow", "upper_lip_height", "chin_projection",
         "fissure_width", "fissure_height", "canthal_tilt", "intercanthal", "globe_protrusion", "crease", "hooding", "brow",
         "ear_length", "ear_width", "ear_protrusion", "lobule", "helix", "neck_fullness", "face_height")
CORRELATIONS = {("nose_width", "mouth_width"): 0.3, ("nose_width", "alar_flare"): 0.5, ("tip_projection", "bridge"): 0.35, ("tip_projection", "tip_size"): -0.2,
                ("upper_vermilion", "lower_vermilion"): 0.5, ("upper_vermilion", "bow"): 0.3, ("mouth_width", "philtrum_width"): 0.3,
                ("fissure_width", "intercanthal"): 0.3, ("fissure_width", "fissure_height"): 0.2, ("fissure_height", "crease"): -0.3,
                ("globe_protrusion", "fissure_height"): 0.25, ("ear_length", "ear_width"): 0.5, ("ear_width", "lobule"): 0.3,
                ("face_depth", "cheek_fullness"): 0.5, ("face_depth", "neck_fullness"): 0.3, ("brow", "hooding"): 0.3, ("chin_projection", "face_depth"): 0.2}
# the left-right difference in mm (degrees for a tilt), sd of the difference of the two sides: measured symmetry studies put facial
# landmarks 0.5 to 1.5 mm off mirror position; these are design values at the low end
ASYMMETRY = {"fissure_height": 0.45, "canthal_tilt": 1.2, "brow": 0.9, "chelion": 0.8, "alar": 0.7, "ear_length": 1.0, "ear_protrusion": 3.0, "tip_deviation": 0.7,
             "malar": 0.6, "eye_y": 0.6, "ear_y": 1.0, "gonion": 0.7}


@dataclass
class Identity:
    """One person's head dials: absolute values in mm (degrees for angles, a factor for the unit-free ones), the left-right
    differences, and the T-Table's offsets in each row's own spreads."""
    sex: str
    age: float
    seed: int
    z: np.ndarray                                   # the whitened sample, one entry per dial
    dials: dict[str, float]
    sides: dict[str, float]                         # name -> (left minus right) / 2, same unit as the dial
    depth_z: dict[str, float]                       # T-Table row id (and id_R for the right side of a pair) -> sd offset
    numbers: dict[str, float] = field(default_factory=dict)

    def side(self, name: str, side: int) -> float:
        """The dial's value on a side (+1 left, -1 right): the dial plus or minus half its left-right difference."""
        return self.dials[name] + side * self.sides.get(name, 0.0)


def _norm(norms: Mapping[str, Any], key: str, sex: str) -> tuple[float, float]:
    row = norms[key]
    m, sd = row[sex] if sex in row else row["both"]
    return float(m), float(sd)


def dial_priors(sex: str, age: float) -> dict[str, tuple[float, float]]:
    """Mean and sd of each dial for a sex and an age (adults: 18 and over). The dials that are measured distances come from the norms,
    the unit-free ones are factors about 1 with the spread the population's own variation suggests (design values, flagged by name)."""
    T = tables()
    n = T["norms"]
    years = max(0.0, age - ADULT_REF_AGE)
    fh_m, fh_sd = _norm(n, "fissure_height", sex)
    # the two fissure-height tables disagree (photogrammetry 11 mm, clinical 8.7 mm): the mean of them, spread of the wider
    rana_m, rana_sd = n["fissure_height"]["also"][sex]
    fh = (0.5 * (fh_m + rana_m) + T["age"]["fissure_height"] * years, max(fh_sd, rana_sd))
    el_m, el_sd = _norm(n, "ear_length", sex)
    return {
        "face_depth": (0.0, 1.0), "cheek_fullness": (0.0, 1.0),
        "nose_width": _norm(n, "nose_width", sex), "tip_projection": _norm(n, "tip_projection", sex),
        "nasolabial_angle": _norm(n, "nasolabial_angle", sex), "bridge": (0.0, 1.0), "tip_size": (1.0, 0.09), "nostril": (1.0, 0.1), "alar_flare": (1.0, 0.1),
        "mouth_width": _norm(n, "mouth_width", sex), "upper_vermilion": (_norm(n, "upper_vermilion", sex)[0] + T["age"]["vermilion"] * years * 6.0, 1.3),
        "lower_vermilion": (_norm(n, "lower_vermilion", sex)[0] + T["age"]["vermilion"] * years * 6.0, 1.4),
        "philtrum_width": _norm(n, "philtrum_width", sex), "bow": (1.0, 0.25), "upper_lip_height": _norm(n, "upper_lip_height", sex), "chin_projection": (0.0, 1.0),
        "fissure_width": _norm(n, "fissure_width", sex), "fissure_height": fh, "canthal_tilt": _norm(n, "canthal_tilt", sex), "intercanthal": _norm(n, "intercanthal", sex),
        "globe_protrusion": _norm(n, "globe_protrusion", sex), "crease": (1.0, 0.2), "hooding": (0.0 + 0.012 * years, 0.5), "brow": (0.0, 1.0),
        "ear_length": (el_m + T["age"]["ear_length"] * years, el_sd), "ear_width": _norm(n, "ear_width", sex), "ear_protrusion": (26.0, 5.5), "lobule": (1.0, 0.18),
        "helix": (1.0, 0.15), "neck_fullness": (0.0, 1.0), "face_height": _norm(n, "menton_sellion", sex),
    }


def _chol() -> np.ndarray:
    k = len(DIALS)
    R = np.eye(k)
    for (a, b), rho in CORRELATIONS.items():
        R[DIALS.index(a), DIALS.index(b)] = R[DIALS.index(b), DIALS.index(a)] = rho
    return np.linalg.cholesky(R)


def identity(sex: str, age: float, seed: int) -> Identity:
    """The person of `seed`: a standard normal sample in the dials' whitened space, capped in length (so nobody is an outlier in every
    dial at once), coloured by the correlation factor and scaled by each dial's spread. Pure in (sex, age, seed, VERSION)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, VERSION, 0x4845]))
    k = len(DIALS)
    z = rng.standard_normal(k)
    limit = RADIUS_CAP * math.sqrt(k) * 0.5 + 1.0
    norm = float(np.linalg.norm(z))
    if norm > limit:
        z *= limit / norm
    z = np.clip(z, -2.6, 2.6)
    coloured = PERSON_SPREAD * (_chol() @ z)
    priors = dial_priors(sex, age)
    dials = {name: float(priors[name][0] + priors[name][1] * coloured[i]) for i, name in enumerate(DIALS)}
    sides = {k_: float(rng.normal(0.0, v) / 2.0) for k_, v in ASYMMETRY.items()}
    # a row of the T-Table: a shared factor (how much soft tissue this person has) and the row's own; a pair shares most of its own
    rows = tables()["t_table"]["landmarks"]
    shared = float(coloured[DIALS.index("face_depth")])
    depth_z: dict[str, float] = {}
    for r in rows:
        own = float(rng.standard_normal())
        if r.get("paired"):
            common = float(rng.standard_normal())
            left, right = rng.standard_normal(2)
            depth_z[r["id"]] = 0.55 * shared + 0.835 * (math.sqrt(0.7) * common + math.sqrt(0.3) * float(left))
            depth_z[r["id"] + "_R"] = 0.55 * shared + 0.835 * (math.sqrt(0.7) * common + math.sqrt(0.3) * float(right))
        else:
            depth_z[r["id"]] = 0.55 * shared + 0.835 * own
    depth_z = {k_: float(np.clip(v, -2.2, 2.2)) for k_, v in depth_z.items()}
    return Identity(sex, float(age), int(seed), z, dials, sides, depth_z)


def depth_table(sex: str, age: float, ident: Identity | None = None) -> list[dict[str, Any]]:
    """The T-Table rows for a sex and an age: `mean` (sex split and age change applied) and `sd`, plus the person's `value`."""
    out = []
    years = max(0.0, age - 22.0)
    for r in tables()["t_table"]["landmarks"]:
        half = 0.5 * float(r["mf"]) * (1.0 if sex == "M" else -1.0)
        mean = (float(r["mean"]) + half) * float(r.get("upright", 1.0)) + float(r["age"]) * years
        row = {**r, "mean": max(mean, 1.5)}
        for side in (("", "_R") if r.get("paired") else ("",)):
            z = 0.0 if ident is None else ident.depth_z[r["id"] + side]
            out.append({**row, "id": r["id"] + side, "side": -1 if side else 1, "value": max(1.5, row["mean"] + float(r["sd"]) * z)})
    return out


# ---------------------------------------------------------------------------------------------------------------- primitives

def smin(a: Tensor, b: Tensor, k: float) -> Tensor:
    """Polynomial smooth minimum: the union of two solids blended over k mm."""
    if k <= 0:
        return torch.minimum(a, b)
    h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def smax(a: Tensor, b: Tensor, k: float) -> Tensor:
    return -smin(-a, -b, k)


def smoothstep(x: Tensor, lo: float, hi: float) -> Tensor:
    t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def vec(x: Sequence[float], like: Tensor) -> Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=like.device, dtype=like.dtype)


def ellipsoid(p: Tensor, c: Sequence[float], r: Sequence[float], axes: np.ndarray | None = None) -> Tensor:
    """Quilez's bound approximation of the signed distance to an ellipsoid (exact on the surface); `axes` the 3x3 whose columns are the
    ellipsoid's x, y and z directions in the world."""
    q = p - vec(c, p)
    if axes is not None:
        q = q @ torch.as_tensor(np.asarray(axes, np.float32), device=p.device)
    rr = vec(r, p)
    k0 = torch.linalg.norm(q / rr, dim=-1)
    k1 = torch.linalg.norm(q / (rr * rr), dim=-1).clamp_min(1e-9)
    # the bound degenerates at the centre: there the distance is the smallest radius, inside
    return torch.where(k0 < 1e-4, -rr.min().expand_as(k0), k0 * (k0 - 1.0) / k1)


def segment_distance(p: Tensor, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Distance from points to the segment ab, and the parameter along it in [0, 1]."""
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum().clamp_min(1e-9)).clamp(0.0, 1.0)
    return torch.linalg.norm(p - (a + t[:, None] * ab), dim=-1), t


def tube(p: Tensor, points: Sequence[Sequence[float]], radii: Sequence[float]) -> Tensor:
    """A swept sphere along a polyline with the radius interpolated between its points (a round cone chain): the nose's cartilages, the
    nostril's channel, the fissure's cleft, the lips' rolls."""
    pts = [vec(q, p) for q in points]
    best = None
    for i in range(len(pts) - 1):
        d, t = segment_distance(p, pts[i], pts[i + 1])
        r = radii[i] + (radii[i + 1] - radii[i]) * t
        d = d - r
        best = d if best is None else torch.minimum(best, d)
    return best


def polyline_distance(p: Tensor, points: np.ndarray) -> Tensor:
    pts = [vec(q, p) for q in points]
    best = None
    for i in range(len(pts) - 1):
        d, _ = segment_distance(p, pts[i], pts[i + 1])
        best = d if best is None else torch.minimum(best, d)
    return best


def bump(d: Tensor, width: float) -> Tensor:
    """A bell of unit height over a distance, zero at `width` (compact, smooth)."""
    x = (1.0 - (d / width) ** 2).clamp_min(0.0)
    return x * x * x


def triangle_distance(p: Tensor, a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> Tensor:
    """Unsigned distance from points to a triangle: the plane distance where the projection falls inside, else the nearest edge."""
    A, B, C = vec(a, p), vec(b, p), vec(c, p)
    v0, v1, v2 = B - A, C - A, p - A
    d00, d01, d11 = (v0 * v0).sum(), (v0 * v1).sum(), (v1 * v1).sum()
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    denom = (d00 * d11 - d01 * d01).clamp_min(1e-12)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    n = torch.linalg.cross(v0, v1)
    n = n / n.norm().clamp_min(1e-9)
    plane = (v2 @ n).abs()
    best = None
    for q0, q1 in ((A, B), (B, C), (A, C)):
        d, _ = segment_distance(p, q0, q1)
        best = d if best is None else torch.minimum(best, d)
    return torch.where(inside, plane, best)


# ---------------------------------------------------------------------------------------------------------------- the eye

@dataclass
class EyeParts:
    globe: Tensor        # sclera and cornea solid (negative inside)
    lids: Tensor         # the lids' solid over the globe: the globe inflated by the lid thickness, thicker away from the margin
    hole: Tensor         # the fissure's lens prism (negative inside): what the lids lose
    crease: Tensor       # displacement (mm, outward positive) of the supratarsal crease and the lower lid's groove
    caruncle: Tensor     # the caruncle and the lacrimal lake's bump, a solid


def fissure_curves(width: float, height: float, tilt_deg: float, upper_share: float = 0.6, medial_peak: float = 0.4):
    """The fissure's margins in its own frame (u along the chord from the medial canthus, v across it): upper `fu(u)` and lower `fl(u)`
    heights, u in [0, width]. The upper margin peaks medial of the middle, the lower is flatter; both leave the medial canthus
    round (a lacrimal lake) and meet at the lateral canthus in a point."""
    hu, hl = height * upper_share, height * (1.0 - upper_share)

    def fu(u):
        s = (u / width).clamp(0.0, 1.0)
        return hu * torch.sin(math.pi * s.clamp_min(1e-6) ** (math.log(0.5) / math.log(medial_peak))).clamp_min(0.0) ** 0.9

    def fl(u):
        s = (u / width).clamp(0.0, 1.0)
        return hl * torch.sin(math.pi * s.clamp_min(1e-6) ** 0.95).clamp_min(0.0) ** 0.9

    return fu, fl


def eye_parts(p: Tensor, centre: Sequence[float], side: int, *, width: float, height: float, tilt_deg: float, radius: float = 11.7, lid_margin: float = 1.0,
              lid_far: float = 3.2, crease: float = 1.0, hooding: float = 0.0, crease_height: float = 8.5) -> EyeParts:
    """The eye at `centre` (the globe's centre, world mm) of a side (+1 left): a sclera sphere with the cornea's cap, the lids as the
    globe inflated by a thickness that grows from `lid_margin` at the fissure to `lid_far` beyond the crease, the fissure's lens
    prism, the supratarsal crease and the caruncle. The fissure's chord runs from the medial canthus, `width` long, tilted
    `tilt_deg` (the lateral canthus higher); its frame is the eye's in the face plane."""
    c = vec(centre, p)
    q = p - c
    rs = radius
    cornea_c = vec([0.0, 0.0, 12.3 - 7.8], p)
    sclera = torch.linalg.norm(q, dim=-1) - rs
    cornea = torch.linalg.norm(q - cornea_c, dim=-1) - 7.8
    # the cornea's cap stands on the sclera: cut where its sphere leaves the limbus (chord 11.8 mm)
    cap = torch.maximum(cornea, -(q[:, 2] - 4.6))
    globe = smin(sclera, cap, 0.9)
    # the fissure frame: u from the medial canthus along the chord (the medial canthus is toward the midline: -side * x)
    a = math.radians(tilt_deg)
    ux, uy = math.cos(a), math.sin(a)                 # the chord in the left-eye frame (x mirrored for the right eye): lateral is +u
    en = np.array([-0.5 * width * ux, -0.5 * width * uy])   # medial canthus in the eye frame
    qx = side * q[:, 0]
    xr, yr = qx - float(en[0]), q[:, 1] - float(en[1])
    u = xr * ux + yr * uy
    v = -xr * uy + yr * ux
    fu, fl = fissure_curves(width, height, tilt_deg)
    upper = v - fu(u.clamp(0.0, width))
    lower = -v - fl(u.clamp(0.0, width))
    lens = torch.maximum(upper, lower)
    # beyond the canthi the lens closes: a smooth cap
    lens = torch.maximum(lens, torch.maximum(-u + 0.3, u - width))
    # a unit-slope estimate: divide the margin's vertical distance by its slope
    lens = lens * 0.85
    # lid thickness: the margin's near the fissure, growing to lid_far by the crease
    d2 = lens.clamp_min(0.0)
    thickness = lid_margin + (lid_far - lid_margin) * smoothstep(d2, 0.5, crease_height + 4.0)
    upper_side = (v > 0).to(p.dtype)
    thickness = thickness + upper_side * hooding * smoothstep(d2, 3.0, crease_height + 2.0)
    lids = sclera - thickness
    hole = lens
    # the crease: a groove along the upper margin's curve offset `crease_height` above, and the lower lid's shallow groove
    fu_u = fu(u.clamp(0.0, width))
    groove_up = torch.exp(-(((v - fu_u - crease_height) / 0.9) ** 2)) * smoothstep(u, 2.0, 6.0) * (1.0 - smoothstep(u, width - 6.0, width + 1.0))
    fl_u = fl(u.clamp(0.0, width))
    groove_lo = torch.exp(-(((-v - fl_u - 6.5) / 1.5) ** 2)) * smoothstep(u, 1.0, 8.0) * (1.0 - smoothstep(u, width - 8.0, width))
    creases = -(0.75 * crease * groove_up + 0.45 * groove_lo)
    # the caruncle: a small mound in the medial canthus on the globe's face
    car = ellipsoid(p, [float(c[0]) + side * (float(en[0]) + 2.6), float(c[1]) + float(en[1]) + 0.9, float(c[2]) + 8.8], [1.8, 2.3, 1.9])
    return EyeParts(globe, lids, hole, creases, car)


# ---------------------------------------------------------------------------------------------------------------- the nose

@dataclass
class NoseSpec:
    """The nose's frame in the skull's landmarks (world mm). `radix` the skin at the root, `rhinion`, `sn` the subnasale on the skin,
    `prn` the pronasale; `alare` (left) the alar base point; the rest are the cartilages' sizes from the tables."""
    radix: np.ndarray
    rhinion: np.ndarray
    sn: np.ndarray
    prn: np.ndarray
    alare: np.ndarray
    ans: np.ndarray
    width: float            # alare to alare, mm
    tip_radius: float
    nostril: float
    flare: float
    medial_crus: float = 12.3
    lateral_crus: float = 18.0
    upper_lateral: float = 14.3
    thickness: float = 0.9
    sheath_dorsum: float = 3.6
    sheath_tip: float = 3.1
    deviation: float = 0.0


def nose_parts(p: Tensor, s: NoseSpec) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """The nose's solid (the cartilage framework dilated by its skin cover, joined by smooth minimum) and its nostrils (a solid to
    carve), plus the framework's own parts. The framework: the septum's dorsal strut and caudal edge, the paired upper lateral
    cartilages (flat triangles hanging from the strut), the paired lower lateral cartilages (medial crus along the columella to the
    dome, lateral crus out and down the alar rim), and the fibrofatty alae that fill between the lateral crus and the alar base."""
    radix, rh, sn, prn, al, ans = (np.asarray(x, float) for x in (s.radix, s.rhinion, s.sn, s.prn, s.alare, s.ans))
    dev = np.array([s.deviation, 0.0, 0.0])
    # the septal angle: just above and behind the dome (the supratip break lies between it and the tip)
    dome = prn + np.array([0.0, -s.tip_radius * 0.55, -s.tip_radius * 0.7]) + dev
    septal_angle = dome + np.array([0.0, 4.2, -2.0])
    mid = 0.5 * (rh + septal_angle) + np.array([0.0, 0.0, 0.7])
    dorsum_pts = [radix + np.array([0.0, 0.0, -s.sheath_dorsum + 0.4]), rh + np.array([0.0, 0.0, -s.sheath_dorsum - 0.3]), mid + dev * 0.5 + np.array([0.0, 0.0, -s.sheath_dorsum]),
                  septal_angle + dev + np.array([0.0, 0.0, -s.sheath_dorsum * 0.8])]
    parts: dict[str, Tensor] = {}
    # the dorsal strut: the septum's upper edge, 2.5 mm thick; the cover makes the dorsum
    strut = tube(p, dorsum_pts, [1.2, 1.6, 1.7, 1.7])
    parts["septum"] = strut
    # the caudal septum and the columella's core between the medial crura, from the dome down to the nasal spine
    col_top = dome + np.array([0.0, -2.5, -1.2])
    col_bot = ans + np.array([0.0, 1.5, 6.0])
    parts["caudal"] = tube(p, [septal_angle + dev, col_top, col_bot], [1.2, 1.2, 1.4])
    sheath = {"septum": s.sheath_dorsum + 0.4, "caudal": 1.4}
    out = None
    shapes: list[Tensor] = []
    # the upper lateral cartilages: triangles from the strut out to the piriform margin and down
    for side in (1, -1):
        sx = np.array([side, 1.0, 1.0])
        a = dorsum_pts[1] + np.array([0.0, 0.0, 0.0])
        b = septal_angle + dev
        c = np.array([side * (0.5 * s.width * 0.62), rh[1] - s.upper_lateral * 0.55, rh[2] - 1.2])
        tri = triangle_distance(p, a, b, c) - 1.0
        parts[f"ulc{side}"] = tri
        shapes.append(tri - (s.sheath_dorsum - 0.3))
        # the lower lateral cartilage: medial crus (footplate to dome), dome, lateral crus (dome out and down along the alar rim)
        dome_s = dome * np.array([1.0, 1.0, 1.0]) + np.array([side * (0.6 + 1.1 * s.tip_radius * 0.45), 0.0, 0.0])
        foot = ans * np.array([1.0, 1.0, 1.0]) + np.array([side * 2.2, 0.8, 5.2])
        medial = tube(p, [foot, 0.5 * (foot + dome_s) + np.array([side * 0.5, 0.0, 0.8]), dome_s], [s.thickness * 0.5 + 0.3, s.thickness * 0.5, s.thickness * 0.5 + 0.2])
        rim_end = np.array([side * (0.5 * s.width - 3.0), al[1] + 4.2, al[2] + 4.0])
        rim_mid = 0.5 * (dome_s + rim_end) + np.array([side * 1.2, -1.6, 1.0])
        lateral = tube(p, [dome_s, rim_mid, rim_end], [s.thickness * 0.5 + 0.2, s.thickness * 0.5, s.thickness * 0.5])
        parts[f"medial{side}"], parts[f"lateral{side}"] = medial, lateral
        shapes.append(medial - 2.35)
        shapes.append(lateral - 2.9)
        # the dome's own bulb: the tip's defining points
        bulb = ellipsoid(p, dome_s + np.array([-side * 0.8, 0.2, 0.3]), [s.tip_radius * 1.15, s.tip_radius * 1.0, s.tip_radius * 1.05])
        shapes.append(bulb)
        # the ala: fibrofatty, from the lateral crus out to the alar base, its crease at the cheek
        alar_c = np.array([side * (0.5 * s.width * s.flare - 3.6), al[1] + 1.8, al[2] + 3.4])
        ala = ellipsoid(p, alar_c, [4.0 * s.flare, 5.6, 5.4])
        parts[f"ala{side}"] = ala
        shapes.append(ala)
    solid = shapes[0]
    for sh in shapes[1:]:
        solid = smin(solid, sh, 3.6)
    solid = smin(solid, strut - (s.sheath_dorsum + 0.4), 2.6)
    solid = smin(solid, parts["caudal"] - 2.6, 2.4)
    # the nostrils: an oval channel from the aperture up and back into the vestibule, 10 mm long, narrowing
    carve = None
    for side in (1, -1):
        a0 = np.array([side * (0.5 * s.width * 0.45), sn[1] + 2.6, sn[2] + 2.4 * 0.0 + 6.0])
        a0[2] = 0.5 * (sn[2] + prn[2]) + 0.5
        a1 = a0 + np.array([side * 0.2, 5.2, -4.8])
        a2 = a1 + np.array([-side * 0.6, 4.5, -2.0])
        nostril = tube(p, [a0 + np.array([0.0, -4.0, 1.6]), a0, a1, a2], [1.4 * s.nostril, 2.6 * s.nostril, 2.4 * s.nostril, 1.4 * s.nostril])
        carve = nostril if carve is None else torch.minimum(carve, nostril)
    return solid, carve, parts


# ---------------------------------------------------------------------------------------------------------------- the ear

@dataclass
class EarSpec:
    meatus: np.ndarray      # the skin over the external acoustic meatus's mouth
    outward: np.ndarray     # unit, out of the head
    up: np.ndarray          # unit, the ear's long axis
    back: np.ndarray        # unit, posterior in the ear's own plane
    length: float
    width: float
    angle: float            # cranioauricular, degrees
    lobule: float
    helix: float


def ear_parts(p: Tensor, e: EarSpec) -> tuple[Tensor, Tensor]:
    """The auricle's solid and the meatus (a solid to carve): a thin plate on an elliptic outline (narrower toward the lobule) that stands
    off the head from its front edge at the cranioauricular angle, with the helix's rim along the outline, the scapha inside it, the
    antihelix's Y, the concha's bowl round the meatus, the tragus and antitragus, and a soft thick lobule with no relief."""
    out, up, back = (torch.as_tensor(np.asarray(x, np.float32), device=p.device) for x in (e.outward, e.up, e.back))
    q = p - vec(e.meatus, p)
    w, u, v = q @ out, q @ up, q @ back
    L, W = e.length, e.width
    uc, vc = 0.04 * L, 0.2 * W
    s = ((u - (uc - 0.5 * L)) / L).clamp(0.0, 1.0)
    ws = 0.7 + 0.3 * smoothstep(s, 0.1, 0.5)
    a_, b_ = (u - uc) / (0.5 * L), (v - vc) / (0.5 * W * ws)
    r = torch.sqrt(a_ * a_ + b_ * b_ + 1e-9)
    outline = (r - 1.0) * 0.5 * W * 0.85
    edge = (-outline).clamp_min(0.0)
    tan_b = math.tan(math.radians(e.angle))
    vb = (v + 0.3 * W).clamp_min(0.0)
    floor = 0.8 + 0.62 * tan_b * vb
    body = smoothstep(s, 0.14, 0.28)
    helix = e.helix * 4.4 * torch.exp(-(((edge - 1.7) / 1.4) ** 2)) * body
    scapha = -1.1 * torch.exp(-(((edge - 5.0) / 1.5) ** 2)) * body
    m = e.meatus
    stem = polyline_distance(p, np.array([m + e.up * (-0.1 * L) + e.back * (0.12 * W), m + e.up * (0.1 * L) + e.back * (0.3 * W), m + e.up * (0.26 * L) + e.back * (0.4 * W)]))
    sup = polyline_distance(p, np.array([m + e.up * (0.26 * L) + e.back * (0.4 * W), m + e.up * (0.38 * L) + e.back * (0.34 * W)]))
    inf = polyline_distance(p, np.array([m + e.up * (0.26 * L) + e.back * (0.4 * W), m + e.up * (0.34 * L) + e.back * (0.55 * W)]))
    antihelix = 3.6 * torch.exp(-((torch.minimum(stem, torch.minimum(sup, inf)) / 2.1) ** 2)) * body
    cdist = torch.sqrt(((u - 0.02 * L) / 1.3) ** 2 + (v - 0.1 * W) ** 2)
    concha = -7.0 * torch.exp(-((cdist / 6.2) ** 2))
    top = floor + helix + scapha + antihelix + concha
    t_plate = 3.0 + 3.0 * (1.0 - smoothstep(s, 0.12, 0.28)) * e.lobule
    plate = torch.maximum(w - top, -(w - (top - t_plate)))
    sdf = torch.maximum(plate * 0.85, outline)
    axes = np.stack([e.back, e.up, e.outward], 1)
    tragus = ellipsoid(p, e.meatus + e.back * (-0.17 * W) + e.up * (0.03 * L) + e.outward * 3.2, [3.4, 4.6, 2.6], axes)
    antitragus = ellipsoid(p, e.meatus + e.back * (0.1 * W) + e.up * (-0.15 * L) + e.outward * 3.6, [3.0, 2.8, 2.2], axes)
    solid = smin(smin(sdf, tragus, 1.6), antitragus, 1.6)
    canal = tube(p, [e.meatus + e.outward * 2.0 + e.back * (0.04 * W), e.meatus - e.outward * 7.0, e.meatus - e.outward * 14.0], [3.0, 3.1, 2.3])
    return solid, canal


# ---------------------------------------------------------------------------------------------------------------- lips and skin folds

@dataclass
class LipSpec:
    """The mouth's frame on the skin (world mm). `fissure` the closure line as skin points from the left corner to the right (x
    descending), `y_sto` its middle, `z_front` the skin's depth at the stomion; the vermilion's heights, the philtrum's width."""
    fissure: np.ndarray
    y_sto: float
    upper: float
    lower: float
    philtrum: float
    bow: float
    y_sn: float
    y_sl: float
    z_sn: float
    mouth_width: float
    fold_depth: float
    fold_path: np.ndarray     # the nasolabial fold's path, left side (the right is its mirror), skin points
    asym: float = 0.0         # the left corner's height less the right's, half each way


def lip_fields(p: Tensor, L: LipSpec) -> tuple[Tensor, Tensor]:
    """`(disp, slot)`: the displacement of the skin (outward positive, mm) over the lips, philtrum, mentolabial sulcus, commissures and
    nasolabial folds, and the closed mouth's closure cleft as a solid to carve. The vermilion's upper border is the Cupid's bow: two
    peaks at the philtral columns and a dip between them, the lower is a single curve; the lips' bodies are rolls whose crown
    lies half way between the border and the closure."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    hw = 0.5 * L.mouth_width
    ax = x.abs()
    xp = 0.5 * L.philtrum
    # the closure line's height: a gull wing, the middle lower than the corners by a millimetre or so, the corners dropping at the end
    yc = L.y_sto + 0.55 * (ax / hw) ** 2 - 1.6 * smoothstep(ax, hw - 3.0, hw + 1.0) + (x / hw).clamp(-1, 1) * L.asym
    border_u = L.y_sto + L.upper + L.bow * (1.3 * torch.exp(-(((ax - xp) / 2.3) ** 2)) - 0.9 * torch.exp(-((x / 1.6) ** 2))) - 0.8 * (ax / hw) ** 2
    border_l = L.y_sto - L.lower - 0.5 * (ax / hw) ** 2 * 0.0 - 0.6 * (ax / hw) ** 2
    along = 1.0 - smoothstep(ax, hw - 4.0, hw + 2.5)
    front = (z > L.z_sn - 12.0).to(p.dtype)
    disp = torch.zeros_like(x)
    # the philtrum: a dimple between two columns from the nasal base to the border, wider toward the lip
    span = smoothstep(y, border_u - 1.0, border_u + 1.0) * (1.0 - smoothstep(y, L.y_sn - 4.0, L.y_sn - 1.0))
    wid = xp * (0.65 + 0.35 * (1.0 - ((y - L.y_sn) / (border_u - L.y_sn).clamp(max=-1.0)).clamp(0.0, 1.0)))
    columns = 0.45 * torch.exp(-(((ax - wid) / 2.0) ** 2))
    dimple = -0.9 * torch.exp(-((x / (0.6 * wid + 0.4)) ** 2))
    disp = disp + (columns + dimple) * span * front
    # the mentolabial sulcus: a shallow groove under the lower lip, and the chin's mound below it
    sulcus = -1.9 * torch.exp(-(((y - L.y_sl) / 2.3) ** 2)) * (1.0 - smoothstep(ax, 0.55 * hw, 0.95 * hw)) * front
    disp = disp + sulcus
    # the commissures: a pit at each corner and the modiolus's mound beside it
    corner = -0.9 * torch.exp(-(((ax - hw) ** 2 + (y - (L.y_sto - 0.8)) ** 2) / 2.2 ** 2)) + 0.8 * torch.exp(-(((ax - hw - 4.5) ** 2 + (y - L.y_sto) ** 2) / 3.5 ** 2))
    disp = disp + corner * front
    # the nasolabial folds: a groove along the fold's path whose depth is the age's and the person's, over a mound above it
    fold = polyline_distance(p, L.fold_path * np.array([1, 1, 1]))
    mirror = polyline_distance(p, L.fold_path * np.array([-1, 1, 1]))
    d = torch.minimum(fold, mirror)
    disp = disp - L.fold_depth * torch.exp(-((d / 2.4) ** 2)) * front
    # the closure cleft: a thin slot from the skin to the teeth along the closure line
    z_s = L.z_sn - 2.0
    rolls = None
    n = 33
    for lip, sgn in (("upper", 1), ("lower", -1)):
        for i in range(n):
            xi = (i / (n - 1) * 2.0 - 1.0) * hw * 0.93
            axi = abs(xi)
            taper = 1.0 - 0.55 * (axi / hw) ** 2
            if sgn > 0:
                bo = L.y_sto + L.upper + L.bow * (1.3 * math.exp(-((axi - 0.5 * L.philtrum) / 2.3) ** 2) - 0.9 * math.exp(-((xi / 1.6) ** 2))) - 0.8 * (axi / hw) ** 2
                yc_i = L.y_sto + 0.55 * (axi / hw) ** 2
                ry = max(1.2, 0.5 * (bo - yc_i) + 0.6)
                cy = yc_i + ry - 0.5
            else:
                bo = L.y_sto - L.lower - 0.6 * (axi / hw) ** 2
                yc_i = L.y_sto + 0.55 * (axi / hw) ** 2
                ry = max(1.4, 0.5 * (yc_i - bo) + 0.7)
                cy = yc_i - ry + 0.5
            zf = float(np.interp(xi, L.fissure[::-1, 0], L.fissure[::-1, 2]))
            rz = (4.2 if sgn > 0 else 4.8) * taper
            prot = 2.0 if sgn > 0 else 2.6
            e = ellipsoid(p, [xi, cy, zf - rz + prot], [2.2 + 0.5 * hw * 2 / (n - 1) * 1.7, ry, rz])
            rolls = e if rolls is None else smin(rolls, e, 2.6)
    pts = L.fissure
    slot = None
    for i in range(len(pts) - 1):
        a0 = pts[i] + np.array([0.0, 0.0, -3.2])
        a1 = pts[i + 1] + np.array([0.0, 0.0, -3.2])
        b0 = pts[i] + np.array([0.0, 0.0, 6.0])
        b1 = pts[i + 1] + np.array([0.0, 0.0, 6.0])
        d0, _ = segment_distance(p, vec(a0, p), vec(a1, p))
        d1, _ = segment_distance(p, vec(b0, p), vec(b1, p))
        # the wedge between: distance to the quad's plane (the slot is a vertical sheet), thin
        sheet = _quad_distance(p, a0, a1, b1, b0)
        dd = sheet - 0.42
        slot = dd if slot is None else torch.minimum(slot, dd)
    return disp, slot, rolls


def _quad_distance(p: Tensor, a, b, c, d) -> Tensor:
    return torch.minimum(triangle_distance(p, a, b, c), triangle_distance(p, a, c, d))


def neck_solid(p: Tensor, axis_top: Sequence[float], axis_bottom: Sequence[float], rx_top: float, rx_bottom: float, rz_top: float, rz_bottom: float, top_y: float) -> Tensor:
    """The neck's skin as a tapered elliptic cylinder about the spine's axis, capped under the jaw."""
    top, bot = np.asarray(axis_top, float), np.asarray(axis_bottom, float)
    t = ((p[:, 1] - float(bot[1])) / float(top[1] - bot[1])).clamp(-0.5, 1.2)
    cx = float(bot[0]) + (float(top[0]) - float(bot[0])) * t
    cz = float(bot[2]) + (float(top[2]) - float(bot[2])) * t
    rx = rx_bottom + (rx_top - rx_bottom) * t
    rz = rz_bottom + (rz_top - rz_bottom) * t
    q = torch.stack([(p[:, 0] - cx) / rx, (p[:, 2] - cz) / rz], -1)
    r = torch.linalg.norm(q, dim=-1)
    g = torch.linalg.norm(torch.stack([q[:, 0] / rx, q[:, 1] / rz], -1), dim=-1).clamp_min(1e-6)
    side = (r - 1.0) * r / g
    return smax(side, p[:, 1] - top_y, 6.0)


# ---------------------------------------------------------------------------------------------------------------- measures

def measure(vertices: np.ndarray, anchors: Mapping[str, np.ndarray]) -> dict[str, float]:
    """The emergent measures of a finished mesh (mm), each read off the surface at the places the tables define it:
    `face_width` the greatest breadth of the face at the zygomatic arches (the bizygomatic breadth) within the band about the skull's
    zygion, `head_width` the greatest breadth of the vault, `head_length` glabella to opisthocranion on the skin. The anchors are the
    skull's landmarks (world)."""
    V = np.asarray(vertices, float)
    out: dict[str, float] = {}
    zy = np.asarray(anchors["zygion"], float)
    band = (np.abs(V[:, 1] - zy[1]) < 12.0) & (V[:, 2] > zy[2] - 4.0) & (V[:, 2] < zy[2] + 16.0)
    out["face_width"] = float(2.0 * np.abs(V[band, 0]).max()) if band.any() else float("nan")
    eu = np.asarray(anchors["euryon"], float)
    band = (V[:, 1] > eu[1] - 6.0) & (V[:, 1] < eu[1] + 25.0) & (V[:, 2] < anchors["glabella"][2] - 20.0) & (V[:, 2] > anchors["opisthocranion"][2] + 10.0) & (np.abs(V[:, 0]) < 95)
    out["head_width"] = float(2.0 * np.abs(V[band, 0]).max()) if band.any() else float("nan")
    mid = np.abs(V[:, 0]) < 1.5
    out["head_length"] = float(V[mid & (np.abs(V[:, 1] - anchors["glabella"][1]) < 25.0), 2].max() - V[mid & (np.abs(V[:, 1] - anchors["opisthocranion"][1]) < 20.0), 2].min())
    return out
