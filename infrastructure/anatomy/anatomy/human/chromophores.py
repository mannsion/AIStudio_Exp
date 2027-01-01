"""Per-texel chromophore maps of a body's skin: melanin (volume fraction of the epidermis), blood (volume fraction of the dermis),
oxygenation and epidermal thickness (the inputs of `skin_optics`' look-up table), from the person's reference values, the site's
measured or calibrated ratio, a seeded multi-scale natural variation, a superficial vein tree and the redness of knees, elbows and
knuckles.

The reference body skin is the fit of the model to Xiao 2017's Caucasian cheek (CIELAB 59.6, 11.8, 14.6: melanosome fraction 1.4 %, blood 0.9 %,
SO2 0.84, epidermis 0.03 mm, Delta E 0.0) with the body's blood lowered to a* 8.6 (the face's a* is above 10 and the body's below: Xiao). SCAPIS'
forearm (`SCAPIS_FOREARM`, in-vivo spectra, fair skin at 50 to 65) is a different measurement of lighter-looking-darker skin under the same model: it
needs 5 % melanin and renders 11 L* darker than Xiao's faces; the two data sets disagree and no preset is "the" truth. Face and forearm are the
measured sites (colour of the face, transport coefficients of the cheek: Weyrich 2006, whose red channel the model misses by 34 %). Every other site's ratio is a calibration value, listed in `SITES_UNMEASURED` and flagged per texel in the `calibrated` map:
no in-vivo spectra or CIELAB for body sites below the neck (only that body a* is below 10 and the face's above 10), none for knuckles,
palms, soles, genitals, nipples. The size of the natural variation within a person is a calibration too.

`vertex_values` blends the site table over the surface (a diffusion over the mesh, so a boundary of regions is not a step) and returns
per-vertex values; `bake` interpolates them over the atlas' texels, adds the variation (3D noise at the texel's own position, so it is
seamless across UV seams) and the veins. A vein lies below the layers the table models, about 1.5 mm down, so it is not more blood in the dermis: it
takes the light that reaches it (Kienle et al. 1996, "Why do veins appear blue?"). Long wavelengths go deepest and so lose the most there, which leaves
the reflectance relatively blue beside the surrounding skin. `vein_transmission` is that loss per channel, from the light's own reach in this skin.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import zlib

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from anatomy.human import uv as U

# the reference body skin: melanin, blood and oxygenation from `skin_optics.fit_site` to Xiao 2017's Caucasian cheek (CIELAB 59.6, 11.8, 14.6) with the
# body's blood lowered until a* is 8.6 (Xiao: body sites a* below 10, face above); `so2` is the table's baseline the person's value offsets from;
# `thickness` is the table's (SCAPIS' 0.063 mm forearm) the person's thickness scales
REFERENCE = {"melanin": 0.014, "blood": 0.006, "so2": 0.5, "thickness": 0.063}
VEIN_DEPTH_MM = 1.5    # superficial veins of the forearm and hand lie about 1-2 mm under the surface
VEIN_RISE_MM = 0.45    # venous pressure tents the skin over a superficial vein by a few tenths of a millimetre (0.3-1.2 where the vein is wider than it is deep)
VEIN_ABSORB = 0.42     # the share of the light reaching a vein's depth that it takes (calibration: blood absorbs nearly all of it, over part of the path's width)
# site -> (melanin ratio, blood ratio, oxygenation, epidermal thickness mm, calibrated?). The face is the fit of `skin_optics.fit_site`.
SITE_TABLE: dict[str, tuple[float, float, float, float, bool]] = {
    "forearm": (1.00, 1.00, 0.50, 0.063, True),
    "face": (1.00, 1.50, 0.50, 0.063, False),
    "scalp": (0.95, 1.20, 0.55, 0.060, True),
    "neck": (1.05, 1.40, 0.55, 0.050, True),
    "chest": (0.80, 1.30, 0.55, 0.055, True),
    "abdomen": (0.70, 1.00, 0.55, 0.065, True),
    "groin": (1.12, 1.10, 0.55, 0.060, True),
    "back_upper": (0.90, 1.00, 0.55, 0.070, True),
    "back_lower": (0.80, 0.95, 0.55, 0.070, True),
    "buttock": (0.85, 1.00, 0.55, 0.075, True),
    "flank": (0.75, 1.00, 0.55, 0.065, True),
    "upper_arm": (0.90, 0.95, 0.50, 0.063, True),
    "elbow": (1.10, 1.45, 0.55, 0.090, True),
    "hand": (1.25, 1.20, 0.50, 0.060, True),
    "palm": (0.45, 1.90, 0.60, 0.150, True),
    "fingers": (1.30, 1.50, 0.50, 0.060, True),
    "knuckles": (1.60, 1.80, 0.50, 0.080, True),
    "thigh": (0.85, 0.95, 0.55, 0.070, True),
    "knee": (1.08, 1.35, 0.55, 0.090, True),
    "shin": (1.00, 0.85, 0.50, 0.065, True),
    "calf": (0.95, 0.90, 0.50, 0.065, True),
    "foot": (1.00, 1.00, 0.50, 0.075, True),
    "sole": (0.50, 1.40, 0.60, 0.150, True),
    "toes": (1.10, 1.50, 0.50, 0.065, True),
    "stray": (1.00, 1.00, 0.50, 0.063, True),
}
SITES_UNMEASURED = tuple(k for k, v in SITE_TABLE.items() if v[4])
# variation within a person (calibration): log-normal sigma and the feature sizes in mm
VARIATION = {"melanin": (0.16, (70.0, 18.0, 2.4)), "blood": (0.13, (40.0, 9.0, 1.6)), "so2": (0.05, (40.0, 12.0, 4.0)), "thickness": (0.05, (30.0, 9.0, 3.0))}
MOLES = 26             # melanocytic naevi on an adult's skin: about 20-30 on a fair adult (calibration of the survey range)
MOLE_RADIUS_MM = (0.5, 2.2)


@dataclass
class Person:
    melanin: float = 0.014
    blood: float = 0.006
    so2: float = 0.84
    thickness: float = 0.035
    veins: float = 0.6      # 0..1: how much the veins show (also hidden by dark skin)
    redness: float = 1.0    # 0..1 scale of the knee, elbow and knuckle redness


# SCAPIS' median forearm (fair skin, age 50 to 65, Sweden): epidermal melanin term 0.16 at 550 nm over 0.063 mm, upper dermis mu_a 0.18 mm^-1,
# SO2 50 %, which with Jacques' constants is 5 % melanosomes and 0.5 % blood; the model renders it at CIELAB 48, 10.7, 21.8 (a tan), 11 L* darker than Xiao's faces
SCAPIS_FOREARM = Person(melanin=0.05, blood=0.0052, so2=0.5, thickness=0.063, veins=0.6)


@dataclass
class VertexValues:
    melanin: np.ndarray
    blood: np.ndarray
    so2: np.ndarray
    thickness: np.ndarray
    calibrated: np.ndarray   # 0..1 share of the value that is a calibration value, not a measurement


def smoothing(F: np.ndarray, n: int, sigma_vertices: float):
    """Factored (I + t L) of the mesh's umbrella Laplacian: applying it blurs vertex values over about `sigma_vertices` edges."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sp.diags(deg) - A
    t = 0.5 * sigma_vertices ** 2 / 2.0
    M = (sp.identity(n) + t * sp.diags(1.0 / np.maximum(deg, 1)) @ L).tocsc()
    return splu(M)


def vertex_values(V: np.ndarray, F: np.ndarray, R: U.Regions, person: Person = Person(), *, blend_mm: float = 14.0, edge_mm: float = 2.0) -> VertexValues:
    n = len(V)
    sites = list(U.SITES)
    weights = np.zeros((n, len(sites)))
    weights[np.arange(n), R.site] = 1.0
    weights = smoothing(F, n, blend_mm / edge_mm).solve(weights)
    weights /= weights.sum(axis=1, keepdims=True)
    table = np.array([SITE_TABLE[s] for s in sites], dtype=np.float64)  # (sites, 5)
    ref = {"melanin": person.melanin, "blood": person.blood}
    mel = np.clip(weights @ table[:, 0] * ref["melanin"], U_MEL[0], U_MEL[1])
    # redness of the joints is the table's blood ratio over the person's blood; `redness` scales how far above 1 it goes
    ratio = weights @ table[:, 1]
    blood = ref["blood"] * (1.0 + (ratio - 1.0) * np.where(ratio > 1.0, person.redness, 1.0))
    so2 = np.clip(weights @ table[:, 2] + (person.so2 - REFERENCE["so2"]), 0.3, 0.97)
    thick = np.clip(weights @ table[:, 3] * person.thickness / REFERENCE["thickness"], 0.03, 0.15)
    return VertexValues(mel, np.clip(blood, 0.002, 0.06), so2, thick, weights @ table[:, 4])


U_MEL = (0.01, 0.43)


# ------------------------------------------------------------------------------------------------------------------------ noise

def _hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.uint32) * np.uint32(73856093)) ^ (iy.astype(np.uint32) * np.uint32(19349663)) ^ (iz.astype(np.uint32) * np.uint32(83492791)) ^ np.uint32(seed * 2654435761 % 2 ** 32)
    h ^= h >> np.uint32(13)
    h *= np.uint32(0x5bd1e995)
    h ^= h >> np.uint32(15)
    return h.astype(np.float64) / 2 ** 32 * 2.0 - 1.0


def value_noise(P: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Smooth 3D value noise in -1..1 at feature size `cell` mm (P (n, 3) mm)."""
    q = P / cell
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3.0 - 2.0 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def variation(P: np.ndarray, name: str, seed: int) -> np.ndarray:
    """Zero-mean multi-scale noise of the named quantity (unit variance times its sigma)."""
    sigma, cells = VARIATION[name]
    total = np.zeros(len(P))
    weights = (0.5, 0.3, 0.2)
    for k, (cell, w) in enumerate(zip(cells, weights)):
        total += w * value_noise(P, cell, seed * 31 + k + zlib.crc32(name.encode()) % 997)
    return sigma * total / (0.37 * float(np.sqrt(sum(w * w for w in weights))))  # one octave of value noise has a standard deviation of 0.37


# ------------------------------------------------------------------------------------------------------------------------ veins

@dataclass
class VeinField:
    """A flat chart the veins live on: `u`, `v` in mm per texel (limb: along the limb from its tip, around it from the outer line;
    chest: x and y), and the veins as segments (p0, p1, width mm, strength)."""
    p0: np.ndarray
    p1: np.ndarray
    width: np.ndarray
    strength: np.ndarray


def _walk(rng: np.random.Generator, start: np.ndarray, heading: float, length: float, step: float, wander: float, pull: float = 0.15) -> np.ndarray:
    pts = [start]
    h = heading
    p = start.copy()
    for _ in range(int(length / step)):
        h = (1 - pull) * h + rng.normal(0.0, wander) * 0.5 + pull * heading * 0.0 + rng.normal(0.0, wander)
        h = float(np.clip(h, heading - 0.7, heading + 0.7))
        p = p + step * np.array([np.cos(h), np.sin(h)])
        pts.append(p.copy())
    return np.array(pts)


def vein_tree(rng: np.random.Generator, roots: np.ndarray, heading: float, length: float, width: float, *, step: float = 5.0, branch: float = 0.12) -> VeinField:
    """Trunks from `roots` ((k, 2) mm) running along `heading` (radians in the (u, v) plane) that merge when they meet (the later one
    stops 5 mm from the earlier) with side branches that thin out; segments of (width) mm."""
    segs: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    taken: list[np.ndarray] = []

    def add(path: np.ndarray, w: float, strength: float, stop_near: bool) -> None:
        if stop_near and taken:
            pool = np.concatenate(taken)
            for i, q in enumerate(path):
                if i > 1 and np.min(np.linalg.norm(pool - q, axis=1)) < 5.0:
                    path = path[:i + 1]
                    break
        for a, b, k in zip(path[:-1], path[1:], range(len(path) - 1)):
            f = 1.0 - 0.35 * k / max(len(path) - 1, 1)
            segs.append((a, b, w * f, strength * f))
        taken.append(path)

    for k, root in enumerate(roots):
        main = _walk(rng, np.asarray(root, float), heading, length * rng.uniform(0.85, 1.1), step, 0.12)
        add(main, width * (1.0 + 0.1 * k), 1.0, k > 0)
        for i in range(2, len(main) - 3):
            if rng.random() < branch:
                side = rng.choice([-1.0, 1.0])
                sub = _walk(rng, main[i], heading + side * rng.uniform(0.35, 0.8), rng.uniform(25.0, 80.0), step, 0.2)
                add(sub, width * 0.55, 0.6, True)
    return VeinField(np.array([s[0] for s in segs]), np.array([s[1] for s in segs]), np.array([s[2] for s in segs]), np.array([s[3] for s in segs]))


def vein_weight(points: np.ndarray, field: VeinField, res: float = 0.25) -> np.ndarray:
    """0..1 at (n, 2) points: the nearest vein's Gaussian profile (full width at half maximum = its width), from a distance field of the
    segments rasterized at `res` mm and sampled bilinearly (zero off the field's extent)."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    pad = float(field.width.max()) * 2.0 + 4.0
    lo = np.minimum(field.p0, field.p1).min(axis=0) - pad
    hi = np.maximum(field.p0, field.p1).max(axis=0) + pad
    w, h = ((hi - lo) / res).astype(int) + 2
    mask = np.zeros((h, w), bool)
    owner = np.zeros((h, w), np.int32)
    for k in range(len(field.p0)):
        n = int(np.linalg.norm(field.p1[k] - field.p0[k]) / (0.5 * res)) + 2
        q = (field.p0[k] + np.linspace(0, 1, n)[:, None] * (field.p1[k] - field.p0[k]) - lo) / res
        x, y = q[:, 0].astype(int), q[:, 1].astype(int)
        mask[y, x] = True
        owner[y, x] = k
    dist, idx = distance_transform_edt(~mask, return_indices=True)
    near = owner[idx[0], idx[1]]
    sigma = field.width[near] / 2.355
    grid = field.strength[near] * np.exp(-0.5 * (dist * res) ** 2 / sigma ** 2)
    q = (np.asarray(points, float) - lo) / res
    return map_coordinates(grid, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=0.0)


def limb_frame(R: U.Regions, V: np.ndarray, side_x: np.ndarray) -> np.ndarray:
    """Per vertex the angle around its limb from the outer line (0) (the radial vector in the plane normal to the limb): (V,)"""
    t = R.tangent
    out_dir = np.stack([side_x, np.zeros_like(side_x), np.zeros_like(side_x)], axis=1)  # the limb's outer side is away from the midline
    e1 = out_dir - (out_dir * t).sum(axis=1, keepdims=True) * t
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-9
    e2 = np.cross(t, e1)
    return np.arctan2((R.radial * e2).sum(axis=1), (R.radial * e1).sum(axis=1))


def vein_fields(V: np.ndarray, R: U.Regions, lm: U.Landmarks, seed: int) -> dict[str, tuple[VeinField, str]]:
    """Vein trees per arm (on the dorsum of the hand and the forearm, from the knuckles toward the elbow, along the outer line and along
    the inner line) and on the chest. Keys 'arm_L_outer', 'arm_L_inner', ..., 'chest'; the value says which flat chart it lives on."""
    fields: dict[str, tuple[VeinField, str]] = {}
    rng = np.random.default_rng(seed + 7)
    for side, name in ((1, "L"), (-1, "R")):
        limb = lm.limbs[f"hand_{name}"]
        hand = limb.joint
        arm_len = limb.end
        # outer line (dorsal): from the knuckles at s~0.45 hand length, four metacarpal veins merging along the hand and forearm
        roots = np.array([[0.42 * hand, v] for v in (-22.0, -8.0, 8.0, 22.0)])
        fields[f"arm_{name}_outer"] = (vein_tree(rng, roots, 0.0, 0.62 * arm_len, 3.4), "outer")
        # inner line (volar): faint veins from the wrist up the forearm
        roots = np.array([[hand + 5.0, v] for v in (-14.0, 0.0, 14.0)])
        fields[f"arm_{name}_inner"] = (vein_tree(rng, roots, 0.0, 0.45 * arm_len, 2.6), "inner")
    chest = U.SITE_ID["chest"]
    sel = R.site == chest
    if sel.any():
        lo, hi = V[sel].min(axis=0), V[sel].max(axis=0)
        top = hi[1] - 15.0
        right = vein_tree(rng, np.array([[x, top - 10.0] for x in (15.0, 40.0)]), -1.0, 0.8 * (hi[1] - lo[1]), 2.2, step=6.0, branch=0.2)
        left = vein_tree(rng, np.array([[x, top - 10.0] for x in (-15.0, -40.0)]), -np.pi + 1.0, 0.8 * (hi[1] - lo[1]), 2.2, step=6.0, branch=0.2)
        fields["chest"] = (VeinField(*(np.concatenate([getattr(left, f), getattr(right, f)]) for f in ("p0", "p1", "width", "strength"))), "front")
    return fields


# ------------------------------------------------------------------------------------------------------------------------ the maps

def bake(texels: U.Texels, atlas: U.Atlas, V: np.ndarray, F: np.ndarray, R: U.Regions, lm: U.Landmarks, vertex: VertexValues, person: Person = Person(), *,
         seed: int = 0, variation_scale: float = 1.0, with_veins: bool = True) -> dict[str, np.ndarray]:
    """The maps over the atlas' texels: melanin, blood, so2, thickness (mm), calibrated (0..1 share), vein (0..1). Texels outside charts are 0."""
    ok = texels.face >= 0
    n = int(ok.sum())
    P = texels.attribute(V, F)[ok].astype(np.float64)
    per_vertex = np.stack([vertex.melanin, vertex.blood, vertex.so2, vertex.thickness, vertex.calibrated], axis=1)
    values = texels.attribute(per_vertex, F)[ok].astype(np.float64)
    mel = values[:, 0] * np.exp(variation_scale * variation(P, "melanin", seed))
    blood = values[:, 1] * np.exp(variation_scale * variation(P, "blood", seed + 1))
    so2 = values[:, 2] + variation_scale * variation(P, "so2", seed + 2)
    thick = values[:, 3] * np.exp(variation_scale * variation(P, "thickness", seed + 3))
    vein = np.zeros(n)
    if with_veins and person.veins > 0:
        vein = _vein_map(texels, ok, atlas, V, F, R, lm, seed) * person.veins * np.clip(1.0 - person.melanin / 0.25, 0.0, 1.0)
    mel = mel * _moles(P, V, F, seed)
    out = {"melanin": mel, "blood": blood, "so2": so2, "thickness": thick, "calibrated": values[:, 4], "vein": vein}
    maps = {}
    lows = {"melanin": U_MEL[0], "blood": 0.002, "so2": 0.3, "thickness": 0.03}
    highs = {"melanin": U_MEL[1], "blood": 0.06, "so2": 0.97, "thickness": 0.15}
    for k, v in out.items():
        m = np.zeros(texels.face.shape, np.float32)
        m[ok] = np.clip(v, lows.get(k, 0.0), highs.get(k, 1.0))
        maps[k] = m
    return maps


def _moles(P: np.ndarray, V: np.ndarray, F: np.ndarray, seed: int) -> np.ndarray:
    """A melanin multiplier at texel positions `P`: the person's moles, placed over the surface by area, the same whichever window asks."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed * 7919 + 13)
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    picked = rng.choice(len(F), MOLES, p=area / area.sum())
    a, b = rng.random(MOLES), rng.random(MOLES)
    flip = a + b > 1.0
    a[flip], b[flip] = 1.0 - a[flip], 1.0 - b[flip]
    centres = tri[picked, 0] + a[:, None] * (tri[picked, 1] - tri[picked, 0]) + b[:, None] * (tri[picked, 2] - tri[picked, 0])
    radius = np.exp(rng.uniform(np.log(MOLE_RADIUS_MM[0]), np.log(MOLE_RADIUS_MM[1]), MOLES))
    strength = rng.uniform(3.0, 9.0, MOLES)
    d, i = cKDTree(centres).query(P)
    x = np.clip(d / radius[i], 0.0, 1.0)
    return 1.0 + (strength[i] - 1.0) * (1.0 - x * x * (3.0 - 2.0 * x))


def vein_transmission(vein: np.ndarray, spread_rgb: np.ndarray) -> np.ndarray:
    """What remains of the reflected light per channel over a vein (Kienle 1996): the light reaches the vein's depth as exp(-depth / reach), and
    the reach is the mean distance scattered light travels in this skin (`skin_optics`' `spread`). `vein` (..,) is 0..1, `spread_rgb` (.., 3) mm; the
    result multiplies the albedo."""
    reach = np.maximum(spread_rgb, 1e-3)
    return 1.0 - VEIN_ABSORB * vein[..., None] * np.exp(-VEIN_DEPTH_MM / reach)


def _vein_map(texels: U.Texels, ok: np.ndarray, atlas: U.Atlas, V: np.ndarray, F: np.ndarray, R: U.Regions, lm: U.Landmarks, seed: int) -> np.ndarray:
    fields = vein_fields(V, R, lm, seed)
    n = int(ok.sum())
    weight = np.zeros(n)
    side_x = np.where(R.side > 0, 1.0, -1.0)
    theta = limb_frame(R, V, side_x)
    attrs = np.stack([R.axial.copy(), np.cos(theta), np.sin(theta), R.radius, R.limb.astype(float), V[:, 0], V[:, 1], (R.site == U.SITE_ID["chest"]).astype(float)], axis=1)
    attrs = np.nan_to_num(attrs, nan=0.0)
    a = texels.attribute(attrs, F)[ok].astype(np.float64)
    s, th, rad, limb = a[:, 0], np.arctan2(a[:, 2], a[:, 1]), a[:, 3], np.rint(a[:, 4]).astype(int)
    for key, (field, kind) in fields.items():
        if key == "chest":
            sel = a[:, 7] > 0.5
            weight[sel] = np.maximum(weight[sel], vein_weight(a[sel][:, 5:7], field) * 0.6)  # the chest's field is the front view, x and y in mm
            continue
        name = key.split("_")[1]
        limb_idx = U.LIMBS.index(f"hand_{name}")
        sel = limb == limb_idx
        if not sel.any():
            continue
        ang = th[sel] if kind == "outer" else (th[sel] - np.pi + np.pi) % (2 * np.pi) - np.pi  # around from the outer line, or from the inner one
        pts = np.stack([s[sel], rad[sel] * ang], axis=1)
        w = vein_weight(pts, field)
        weight[sel] = np.maximum(weight[sel], w * (1.0 if kind == "outer" else 0.45))
    return weight
