"""The genital internals beneath a reconstructed surface and their physiological states (3d-plan.md B2.14; spec/pelvis-genitalia.md
§2-§5; records and gates in plans/human/volumes/pelvic.json, meta `genital_states`).

The external genitalia's surface is the reconstruction's; this module fits what lies beneath it and makes the states as shapes of
that surface. Millimetres throughout, the character frame (Y up, facing +Z, the left side on +X).

- Openings and structures (`find_features`): near each landmark the vertex of greatest concavity (an opening: urethra, introitus,
  anus, the male meatus at the glans tip) or convexity (a structure: the clitoral glans, the glans tip) within `SEARCH` mm,
  measured as the offset of the mean of its neighbours within `PATCH` mm from it along its normal. An opening deeper than
  `MIN_PIT` mm is found and moves its landmark; one that is not is reported missing and the landmark is kept.
- The fit (`fit_female`, `fit_male`): every internal is an analytic part (ellipsoid, capsule or the levator's ring), sized from
  the plan's measured means scaled by the person's own landmarks (the glans-to-meatus distance over Kreklau's mean; the shell's
  flaccid length over Veale's) and placed from the landmarks. Erectile bodies and folds that make the visible shape sit flush
  beneath the skin (`skin_gap` under the nearest skin point along its normal); deep ones at their measured depths.
- The states: arousal engorges the clitoral glans, body and crura, the vestibular bulbs and the labia minora by the records'
  engorgement factors; each inflated part pushes the skin out along its normals until the skin clears it (contact, less any
  overlap the rest pose already had), and the skin around a pushed patch follows as a tension membrane at equilibrium (the
  harmonic solve over the `membrane_band`, zero beyond it). Erection inflates and lengthens the corpora by the Veale ratios of
  means: the shaft's skin in the shaft's own cylindrical frame is carried with them (axial × k, radial × the girth ratio,
  blended in over `base_blend` at the junction; the glans grows by its own `erect_growth`, k chosen so the total length ratio is
  Veale's exactly), the band around it relaxing as a membrane. A state is the per-vertex displacement of the body mesh; every
  vertex outside the pushed patch and its band stays exactly where it was.
- The gates (`gate`): each state's sizes against the measured ranges of `genital_states.gates`; a size outside its range fails.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from anatomy.plan.schema import load_plan

UP = np.array([0.0, 1.0, 0.0])
FORWARD = np.array([0.0, 0.0, 1.0])
LEFT = np.array([1.0, 0.0, 0.0])

SEARCH = 15.0  # mm around a landmark searched for its feature
PATCH = 4.0  # mm: the neighbourhood whose mean measures concavity
MIN_PIT = 0.4  # mm: an opening shallower than this is not found
BISECT = 40

REQUIRED = {"F": ("clitoris", "urethra", "introitus"), "M": ("penis_base", "glans_tip")}
# feature id → (landmark it is searched near, kind)
FEATURES = {
    "F": {"clitoris": ("clitoris", "structure"), "urethra": ("urethra", "opening"), "introitus": ("introitus", "opening"),
          "anus": ("anus", "opening")},
    "M": {"glans_tip": ("glans_tip", "structure"), "meatus": ("glans_tip", "opening"), "anus": ("anus", "opening")},
}


# ---------------------------------------------------------------------------------------------------------------- priors


def _measure(m: Mapping[str, Any], sex: str) -> float:
    pair = m.get(sex) or m.get("both")
    if pair is None:
        raise ValueError(f"A measure has no value for sex {sex!r}.")
    return float(pair[0])


def priors(sex: str, plan: str = "human") -> dict[str, Any]:
    """The fit sizes, engorgement factors, ratios, allowed states and gates for `sex` from the plan's pelvic volumes."""
    if sex not in REQUIRED:
        raise ValueError(f"sex must be F or M, not {sex!r}.")
    p = load_plan(plan)
    meta = (p.meta.get("volumes") or {}).get("genital_states")
    if not meta:
        raise ValueError(f"The plan {plan!r} has no `genital_states` block in its volumes.")
    bases = p.bases("volumes")

    def dim(rid: str, name: str) -> float:
        return _measure(bases[rid]["dims"][name], sex)

    def shape(rid: str, name: str) -> Any:
        return bases[rid]["shape"][name]

    fit = {k: _measure(v, sex) for k, v in meta["fit"].items()}
    out: dict[str, Any] = {"states": list(meta["states"][sex]), "fit": fit, "gates": meta["gates"],
                           "perineal": {k: dim("perineal_body", k) for k in ("length", "height", "width", "depth", "hiatus_ap",
                                                                             "hiatus_t", "iliococcygeus_mm")}}
    if sex == "F":
        out["clitoris"] = {k: dim("clitoris", k) for k in ("glans_length", "glans_width", "body_length", "body_width",
                                                           "crura_length", "crura_width", "bulb_length", "bulb_width",
                                                           "to_meatus_kreklau")}
        out["engorge"] = {"glans": float(shape("clitoris", "glans_engorge")), "body": float(shape("clitoris", "body_engorge")),
                          "bulb": float(shape("clitoris", "bulb_engorge")), "bulb_depth": float(shape("clitoris", "bulb_depth")),
                          "minora_thickness": float(shape("labia", "minora_engorge")),
                          "minora_width": float(shape("labia", "minora_widen"))}
        out["minora_thickness"] = dim("labia", "minora_thickness")
    else:
        out["penis"] = {k: dim("penis", k) for k in ("flaccid_length", "erect_length", "flaccid_circ", "erect_circ",
                                                     "crura_length", "crus_width", "bulb_length", "bulb_width")}
        out["penis"].update({"cavernosa": list(shape("penis", "cavernosa")), "spongiosum": list(shape("penis", "spongiosum")),
                             "inset": float(shape("penis", "inset")), "root_engorge": float(shape("penis", "root_engorge"))})
        out["glans"] = {"length": dim("glans", "length"), "erect_growth": dim("glans", "erect_growth")}
        out["scrotum"] = {"testis_L": dim("scrotum", "testis_L"), "testis_R": dim("scrotum", "testis_R"),
                          "wall": dim("scrotum", "wall"), "clearance": dim("scrotum", "clearance"),
                          "left_drop": dim("scrotum", "left_drop"), "axes": list(shape("scrotum", "testis_axes")),
                          "septum": float(shape("scrotum", "septum"))}
        out["length_ratio"] = out["penis"]["erect_length"] / out["penis"]["flaccid_length"]
        out["girth_ratio"] = out["penis"]["erect_circ"] / out["penis"]["flaccid_circ"]
    return out


# ---------------------------------------------------------------------------------------------------------------- parts


@dataclass(frozen=True)
class Part:
    """An analytic internal. `axes` rows are its unit frame; an ellipsoid has semi-axes `radii` along them about `centre`; a
    capsule runs from `centre` along axes[0] for radii[0] with radius radii[1]; a ring (the levator) has inner semi-axes
    radii[0:2] in the plane of axes[0:2], a sheet width radii[2] and thickness radii[3]. `contact`: it pushes the skin."""
    id: str
    kind: str
    centre: np.ndarray
    axes: np.ndarray
    radii: np.ndarray
    group: str
    contact: bool = False

    def scaled(self, factors: Sequence[float]) -> "Part":
        return replace(self, radii=self.radii * np.asarray(factors, np.float64))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Two landmarks coincide; no direction between them.")
    return v / n


def _frame(a, b_hint) -> np.ndarray:
    """Rows: a, the part of b_hint across a, and their cross product."""
    a = _unit(a)
    b = np.asarray(b_hint, np.float64) - np.dot(b_hint, a) * a
    b = _unit(b)
    return np.stack([a, b, np.cross(a, b)])


def sdf(part: Part, P: np.ndarray) -> np.ndarray:
    """Signed distance (exact for a capsule, its zero set exact for an ellipsoid) of points (k, 3) to the part; rings: +inf."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    q = (P - part.centre) @ part.axes.T
    if part.kind == "capsule":
        x = np.clip(q[:, 0], 0.0, part.radii[0])
        return np.linalg.norm(q - np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1), axis=1) - part.radii[1]
    if part.kind == "ellipsoid":
        return (np.linalg.norm(q / part.radii, axis=1) - 1.0) * float(part.radii.min())
    return np.full(len(P), np.inf)


def volume(part: Part) -> float:
    if part.kind == "capsule":
        L, r = float(part.radii[0]), float(part.radii[1])
        return math.pi * r * r * L + 4.0 / 3.0 * math.pi * r ** 3
    if part.kind == "ellipsoid":
        return 4.0 / 3.0 * math.pi * float(np.prod(part.radii))
    a, b, w, t = (float(x) for x in part.radii)
    return math.pi * ((a + w) * (b + w) - a * b) * t


def _oriented(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    signed = float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum())
    return F[:, [0, 2, 1]] if signed < 0 else F


def _lathe(xs, rs, seg: int) -> tuple[np.ndarray, np.ndarray]:
    """A closed surface of revolution about local x: profile (xs, rs) with poles at both ends."""
    a = 2 * np.pi * np.arange(seg) / seg
    V = [[xs[0], 0.0, 0.0]]
    for x, r in zip(xs[1:-1], rs[1:-1]):
        V += [[x, r * math.cos(t), r * math.sin(t)] for t in a]
    V.append([xs[-1], 0.0, 0.0])
    V = np.asarray(V, np.float64)
    rings, last, F = len(xs) - 2, len(V) - 1, []
    for k in range(seg):
        k1 = (k + 1) % seg
        F.append([0, 1 + k1, 1 + k])
        for i in range(rings - 1):
            s0, s1 = 1 + i * seg, 1 + (i + 1) * seg
            F += [[s0 + k, s0 + k1, s1 + k1], [s0 + k, s1 + k1, s1 + k]]
        sl = 1 + (rings - 1) * seg
        F.append([last, sl + k, sl + k1])
    return V, np.asarray(F, np.int64)


def part_mesh(part: Part, seg: int = 24, rings: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """The part as a closed triangle mesh (world mm), wound outward."""
    if part.kind == "ring":
        ai, bi, w, t = (float(x) for x in part.radii)
        corners = [(0.0, -t / 2), (w, -t / 2), (w, t / 2), (0.0, t / 2)]
        V = []
        for j in range(seg):
            c, s = math.cos(2 * math.pi * j / seg), math.sin(2 * math.pi * j / seg)
            V += [[(ai + dw) * c, (bi + dw) * s, h] for dw, h in corners]
        F = []
        for j in range(seg):
            j1 = (j + 1) % seg
            for c in range(4):
                c1 = (c + 1) % 4
                F += [[4 * j + c, 4 * j1 + c, 4 * j1 + c1], [4 * j + c, 4 * j1 + c1, 4 * j + c1]]
        local, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    elif part.kind == "capsule":
        L, r = float(part.radii[0]), float(part.radii[1])
        phi = np.linspace(0.0, np.pi / 2, rings // 2 + 1)
        xs = np.concatenate([-r * np.cos(phi), L + r * np.sin(phi)])
        rs = np.concatenate([r * np.sin(phi), r * np.cos(phi)])
        local, F = _lathe(xs, rs, seg)
    else:
        t = np.linspace(0.0, np.pi, rings + 1)
        local, F = _lathe(-np.cos(t), np.sin(t), seg)
        local = local * part.radii
    V = part.centre + local @ part.axes
    return V, _oriented(V, F)


# ---------------------------------------------------------------------------------------------------------------- skin


@dataclass
class Skin:
    V: np.ndarray
    F: np.ndarray
    N: np.ndarray
    tree: cKDTree

    def nearest(self, p) -> int:
        return int(self.tree.query(np.asarray(p, np.float64))[1])


def skin(V, F) -> Skin:
    """The mesh with outward, area-weighted vertex normals and a point tree."""
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = _oriented(V, np.asarray(F, np.int64).reshape(-1, 3))
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for i in range(3):
        np.add.at(N, F[:, i], fn)
    length = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.divide(N, length, out=np.tile(UP, (len(V), 1)), where=length > 0)
    return Skin(V, F, N, cKDTree(V))


def concavity(s: Skin, idx: np.ndarray, patch: float = PATCH) -> np.ndarray:
    """Per vertex of `idx`: the mean of its neighbours within `patch` mm less itself along its normal (mm; > 0 in a pit)."""
    out = np.zeros(len(idx))
    for j, i in enumerate(idx):
        near = s.tree.query_ball_point(s.V[i], patch)
        if len(near) > 1:
            out[j] = float(np.dot(s.V[near].mean(0) - s.V[i], s.N[i]))
    return out


def find_features(s: Skin, landmarks: Mapping[str, Sequence[float]], sex: str, search: float = SEARCH,
                  min_pit: float = MIN_PIT) -> dict[str, dict[str, Any]]:
    """Each feature of `sex` whose landmark is given: {kind, found, point (mm), depth (mm, + in a pit), landmark}."""
    out: dict[str, dict[str, Any]] = {}
    for fid, (lid, kind) in FEATURES[sex].items():
        if lid not in landmarks:
            continue
        at = np.asarray(landmarks[lid], np.float64)
        idx = np.asarray(s.tree.query_ball_point(at, search), np.int64)
        if not len(idx):
            idx = np.asarray([s.nearest(at)])
        c = concavity(s, idx)
        best = int(np.argmax(c) if kind == "opening" else np.argmin(c))
        depth = float(c[best])
        found = depth >= min_pit if kind == "opening" else True
        out[fid] = {"kind": kind, "found": bool(found), "point": s.V[idx[best]] if found else at, "depth": depth,
                    "landmark": lid}
    return out


# ---------------------------------------------------------------------------------------------------------------- fits


def _flush(s: Skin, p, extent: float, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """The centre of a part whose outer extent along the skin normal is `extent`, placed `gap` mm beneath the skin nearest `p`,
    and that normal."""
    i = s.nearest(p)
    n = s.N[i]
    return s.V[i] - n * (extent + gap), n


def fit_female(s: Skin, lm: Mapping[str, np.ndarray], pr: Mapping[str, Any]) -> tuple[list[Part], float]:
    """The clitoral glans, body and crura, the vestibular bulbs, the labia minora, Bartholin's glands, the perineal body and
    the levator ring beneath a vulva; and the scale the person's glans-to-meatus distance gives Kreklau's mean."""
    c, u, i = (np.asarray(lm[k], np.float64) for k in ("clitoris", "urethra", "introitus"))
    cl, fit, per = pr["clitoris"], pr["fit"], pr["perineal"]
    scale = float(np.clip(np.linalg.norm(u - c) / cl["to_meatus_kreklau"], 0.5, 2.0))
    gap = fit["skin_gap"]
    n_c = s.N[s.nearest(c)]
    ax = _frame(i - c, n_c)  # rows: midline (front to back), outward, lateral
    mid, out_n, lat = ax[0], ax[1], ax[2]
    if np.dot(lat, LEFT) < 0:
        lat = -lat
    f = np.stack([mid, lat, out_n])  # ellipsoid frames: along the midline, across, outward
    parts: list[Part] = []
    gw = cl["glans_width"] * scale / 2
    centre, _ = _flush(s, c, gw, gap)
    parts.append(Part("clitoral_glans", "ellipsoid", centre, f, np.array([cl["glans_length"] * scale / 2, gw, gw]),
                      "erectile", True))
    if "pubic_symphysis" in lm:
        rise = _unit(np.asarray(lm["pubic_symphysis"], np.float64) - centre)
        body_len = min(cl["body_length"] * scale, float(np.linalg.norm(np.asarray(lm["pubic_symphysis"]) - centre)))
    else:
        rise = _unit(-0.6 * mid - 0.8 * out_n)
        body_len = cl["body_length"] * scale
    parts.append(Part("clitoral_body", "capsule", centre, _frame(rise, lat), np.array([body_len, cl["body_width"] * scale / 2,
                                                                                     cl["body_width"] * scale / 2]),
                      "erectile", True))
    top = centre + rise * body_len
    for side, sign in (("L", 1.0), ("R", -1.0)):
        d = _unit(sign * 0.7 * lat + 0.5 * mid - 0.5 * out_n)
        parts.append(Part(f"clitoral_crus_{side}", "capsule", top, _frame(d, out_n),
                          np.array([cl["crura_length"] * scale, cl["crura_width"] * scale / 2, cl["crura_width"] * scale / 2]),
                          "erectile", True))
    vest = (u + i) / 2
    th = pr["minora_thickness"] * scale / 2
    bw = cl["bulb_width"] * scale / 2
    for side, sign in (("L", 1.0), ("R", -1.0)):
        at = vest + sign * lat * (2 * th + bw)
        centre, _ = _flush(s, at, bw, pr["engorge"]["bulb_depth"] * scale)
        parts.append(Part(f"vestibular_bulb_{side}", "ellipsoid", centre, f, np.array([cl["bulb_length"] * scale / 2, bw, bw]),
                          "erectile", True))
        mw = fit["minora_width"] * scale / 2
        at = (c + i) / 2 + sign * lat * (th + 0.6)
        centre, _ = _flush(s, at, mw, gap)
        parts.append(Part(f"labium_minus_{side}", "ellipsoid", centre, f, np.array([fit["minora_length"] * scale / 2, th, mw]),
                          "fold", True))
        g = fit["bartholin"] * scale / 2
        at = i + mid * 5 * scale + sign * lat * 8 * scale
        centre, _ = _flush(s, at, 0.0, fit["bartholin_depth"] * scale)
        parts.append(Part(f"bartholin_{side}", "ellipsoid", centre, f, np.array([g, g * 0.6, g * 0.6]), "gland"))
    back = np.asarray(lm["anus"], np.float64) if "anus" in lm else i + mid * per["length"] * 2
    parts += _floor(s, i, back, per, fit)
    return parts, scale


def _floor(s: Skin, front: np.ndarray, back: np.ndarray, per: Mapping[str, float], fit: Mapping[str, float]) -> list[Part]:
    """The perineal body between `front` and the anus at its measured depth, and the levator ring above the perineum."""
    ap = _unit(front - back)
    f = _frame(ap, UP)
    f = np.stack([f[0], f[2], f[1]])  # along, across, up
    centre, _ = _flush(s, (front + back) / 2, 0.0, per["depth"])
    body = Part("perineal_body", "ellipsoid", centre, f, np.array([per["length"] / 2, per["width"] / 2, per["height"] / 2]),
                "floor")
    hub = (front + back) / 2 + UP * fit["floor_depth"]
    ring = Part("levator_ani", "ring", hub, np.stack([f[0], f[1], np.cross(f[0], f[1])]),
                np.array([per["hiatus_ap"] / 2, per["hiatus_t"] / 2, fit["floor_width"], per["iliococcygeus_mm"]]), "floor")
    return [body, ring]


@dataclass
class Shaft:
    base: np.ndarray
    axis: np.ndarray
    dorsal: np.ndarray
    lateral: np.ndarray
    length: float
    radius: float  # the skin's median radius over the mid shaft
    glans: float  # glans length
    vertices: np.ndarray  # skin vertex indices of the shaft

    def coords(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(P, np.float64) - self.base
        u = d @ self.axis
        return u, d - np.outer(u, self.axis)


def shaft(s: Skin, base, tip, glans_length: float) -> Shaft:
    """The penis' skin in its own frame: axis base → tip, the skin's radius over the middle, the shaft's skin vertices (flood
    filled over the mesh from the tip inside 1.35 radii of the axis and ahead of the base)."""
    base, tip = np.asarray(base, np.float64), np.asarray(tip, np.float64)
    axis = _unit(tip - base)
    L = float(np.linalg.norm(tip - base))
    ref = UP if abs(float(np.dot(axis, UP))) < 0.9 else FORWARD
    dorsal = _unit(ref - np.dot(ref, axis) * axis)
    lateral = np.cross(dorsal, axis)
    if np.dot(lateral, LEFT) < 0:
        lateral = -lateral
    d = s.V - base
    u = d @ axis
    rho = np.linalg.norm(d - np.outer(u, axis), axis=1)
    middle = (u > 0.3 * L) & (u < 0.7 * L) & (rho < 0.5 * L)
    if middle.sum() < 3:
        raise ValueError("No skin around the middle of the shaft between penis_base and glans_tip.")
    R = float(np.median(rho[middle]))
    R = float(np.median(rho[middle & (rho < 1.5 * R)]))
    inside = (rho < 1.35 * R) & (u > 0.0) & (u < L + R)
    edges = np.concatenate([s.F[:, [0, 1]], s.F[:, [1, 2]], s.F[:, [2, 0]]])
    edges = edges[inside[edges[:, 0]] & inside[edges[:, 1]]]
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(s.V),) * 2)
    _, label = connected_components(A, directed=False)
    seeds = np.flatnonzero(inside & (u > 0.8 * L))
    if not len(seeds):
        raise ValueError("No skin at the glans tip.")
    keep = inside & np.isin(label, np.unique(label[seeds]))
    return Shaft(base, axis, dorsal, lateral, L, R, min(glans_length, 0.35 * L), np.flatnonzero(keep))


def fit_male(s: Skin, lm: Mapping[str, np.ndarray], pr: Mapping[str, Any]) -> tuple[list[Part], float, Shaft]:
    """The corpora cavernosa and spongiosum filling the shaft's skin, the glans, the crura and bulb of the root, the testes,
    the prostate, the perineal body and the levator ring; the scale the shell's flaccid length gives Veale's mean."""
    pe, fit, per = pr["penis"], pr["fit"], pr["perineal"]
    sh = shaft(s, lm["penis_base"], lm["glans_tip"], pr["glans"]["length"])
    scale = float(np.clip(sh.length / pe["flaccid_length"], 0.5, 2.0))
    R = sh.radius - fit["shaft_skin"]
    if R <= 0:
        raise ValueError(f"The shaft's skin radius {sh.radius:.1f} mm leaves no room for the corpora.")
    run = sh.length - sh.glans + pe["inset"]
    start = sh.base - sh.axis * pe["inset"]
    f = np.stack([sh.axis, sh.lateral, sh.dorsal])
    (cx, cy, rc), (sy, rs) = pe["cavernosa"], pe["spongiosum"]
    parts = [Part(f"corpus_cavernosum_{side}", "capsule", start + R * (sign * cx * sh.lateral + cy * sh.dorsal), f,
                  np.array([run, rc * R, rc * R]), "erectile", True) for side, sign in (("L", 1.0), ("R", -1.0))]
    parts.append(Part("corpus_spongiosum", "capsule", start - R * sy * sh.dorsal, f, np.array([run, rs * R, rs * R]),
                      "erectile", True))
    parts.append(Part("glans_penis", "ellipsoid", sh.base + sh.axis * (sh.length - sh.glans / 2), f,
                      np.array([sh.glans / 2, R, R]), "erectile", True))
    for side, sign in (("L", 1.0), ("R", -1.0)):
        d = _unit(-0.6 * FORWARD - 0.5 * UP + sign * 0.6 * LEFT)
        parts.append(Part(f"penile_crus_{side}", "capsule", start, _frame(d, UP),
                          np.array([pe["crura_length"] * scale, pe["crus_width"] * scale / 2, pe["crus_width"] * scale / 2]),
                          "erectile"))
    back = np.asarray(lm["anus"], np.float64) if "anus" in lm else sh.base - FORWARD * 60 * scale - UP * 30 * scale
    ap = _frame(sh.base - back, UP)
    fr = np.stack([ap[0], ap[2], ap[1]])
    bulb_at = sh.base + (back - sh.base) * 0.55 + UP * per["depth"]
    parts.append(Part("penile_bulb", "ellipsoid", bulb_at, fr,
                      np.array([pe["bulb_length"] / 2, pe["bulb_width"] / 2, pe["bulb_width"] * 0.35]) * scale, "erectile"))
    if "scrotum" in lm:
        sc = pr["scrotum"]
        axes = np.asarray(sc["axes"], np.float64) / 2
        at = np.asarray(lm["scrotum"], np.float64)
        n = s.N[s.nearest(at)]
        for side, sign in (("L", 1.0), ("R", -1.0)):
            k = (sc[f"testis_{side}"] * 1000.0 / (4.0 / 3.0 * math.pi * float(np.prod(axes)))) ** (1.0 / 3.0)
            r = axes * k
            centre = (at - n * (r[2] + sc["wall"] + sc["clearance"]) + LEFT * sign * (r[2] + sc["septum"] / 2)
                      - UP * (sc["left_drop"] / 2 if side == "L" else -sc["left_drop"] / 2))
            parts.append(Part(f"testis_{side}", "ellipsoid", centre, np.stack([UP, FORWARD, LEFT]), r, "gland"))
    hub = (sh.base + back) / 2 + UP * (fit["floor_depth"] + fit["prostate_height"] / 2 + per["iliococcygeus_mm"])
    parts.append(Part("prostate", "ellipsoid", hub, np.stack([UP, FORWARD, LEFT]),
                      np.array([fit["prostate_height"], fit["prostate_depth"], fit["prostate_width"]]) / 2, "gland"))
    parts += _floor(s, sh.base - UP * 10 * scale, back, per, fit)
    return parts, scale, sh


# ---------------------------------------------------------------------------------------------------------------- states


def _ray_exit(parts: Sequence[Part], P: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Per point: how far along its normal it must go to clear every part (0 when already outside)."""
    t = np.zeros(len(P))
    if not len(P) or not parts:
        return t

    def inside(Q):
        return np.min(np.stack([sdf(p, Q) for p in parts]), axis=0)

    start = inside(P)
    todo = start < 0
    if not todo.any():
        return t
    reach = 3.0 * max(float(p.radii[:3].max()) for p in parts) + 1.0
    lo, hi = np.zeros(int(todo.sum())), np.full(int(todo.sum()), reach)
    Pt, Nt = P[todo], N[todo]
    for _ in range(BISECT):
        mid = (lo + hi) / 2
        out = inside(Pt + Nt * mid[:, None]) >= 0
        hi = np.where(out, mid, hi)
        lo = np.where(out, lo, mid)
    t[todo] = hi
    return t


def membrane(V: np.ndarray, F: np.ndarray, driven: np.ndarray, disp: np.ndarray, band: float) -> np.ndarray:
    """The skin's displacement at equilibrium of a tension membrane: `driven` vertices move by `disp`, the vertices within
    `band` mm of them solve the graph Laplace equation, every other vertex stays fixed (zero)."""
    n = len(V)
    delta = np.zeros((n, 3))
    if not len(driven):
        return delta
    delta[driven] = disp
    dist, _ = cKDTree(V[driven]).query(V, distance_upper_bound=band)
    free = np.isfinite(dist)
    free[driven] = False
    fi = np.flatnonzero(free)
    if not len(fi):
        return delta
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    W = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    L = (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    Lff = L[fi][:, fi] + sp.identity(len(fi)) * 1e-9
    rhs = -(L[fi][:, driven] @ disp)
    solve = spla.factorized(Lff.tocsc())
    delta[fi] = np.stack([solve(rhs[:, k]) for k in range(3)], 1)
    return delta


def push(s: Skin, rest: Sequence[Part], state: Sequence[Part], band: float) -> np.ndarray:
    """Skin pushed out by the inflated contact parts beyond what the rest parts already pushed, and its membrane band."""
    rest_c = [p for p in rest if p.contact]
    state_c = [p for p in state if p.contact]
    if not state_c:
        return np.zeros_like(s.V)
    reach = max(float(p.radii[:3].max()) for p in state_c) + band
    near = np.flatnonzero(np.min(np.stack([sdf(p, s.V) for p in state_c]), axis=0) < reach)
    t = _ray_exit(state_c, s.V[near], s.N[near]) - _ray_exit(rest_c, s.V[near], s.N[near])
    hit = t > 1e-6
    driven = near[hit]
    return membrane(s.V, s.F, driven, s.N[driven] * t[hit, None], band)


def arousal(s: Skin, parts: Sequence[Part], pr: Mapping[str, Any], level: float = 1.0
            ) -> tuple[np.ndarray, list[Part], dict[str, float]]:
    """Arousal engorgement: the clitoral glans, body and crura, the bulbs and the labia minora inflated by the records'
    factors × `level`; the skin's displacement, the inflated parts and their gated sizes (mm)."""
    en = pr["engorge"]
    out: list[Part] = []
    for p in parts:
        if p.id == "clitoral_glans":
            g = 1 + en["glans"] * level
            out.append(p.scaled([g, g, g]))
        elif p.id.startswith(("clitoral_body", "clitoral_crus")):
            g = 1 + en["body"] * level
            out.append(p.scaled([1, g, g]))
        elif p.id.startswith("vestibular_bulb"):
            g = 1 + en["bulb"] * level
            out.append(p.scaled([1, g, g]))
        elif p.id.startswith("labium_minus"):
            out.append(p.scaled([1, 1 + en["minora_thickness"] * level, 1 + en["minora_width"] * level]))
        else:
            out.append(p)
    delta = push(s, parts, out, pr["fit"]["membrane_band"])
    by = {p.id: p for p in out}
    sizes = {"clitoral_glans_length": 2 * float(by["clitoral_glans"].radii[0]),
             "clitoral_glans_width": 2 * float(by["clitoral_glans"].radii[1])}
    for side in ("L", "R"):
        sizes[f"bulb_width_{side}"] = 2 * float(by[f"vestibular_bulb_{side}"].radii[1])
        sizes[f"minora_width_{side}"] = 2 * float(by[f"labium_minus_{side}"].radii[2])
    sizes["skin_rise"] = float(np.linalg.norm(delta, axis=1).max())
    return delta, out, sizes


def _circumference(sh: Shaft, P: np.ndarray, at: float, slab: float = 3.0) -> float:
    u, r = sh.coords(P)
    ring = r[np.abs(u - at) < slab]
    if len(ring) < 3:
        return float("nan")
    q = np.stack([ring @ sh.lateral, ring @ sh.dorsal], 1)
    return float(ConvexHull(q).area)  # a 2D hull's `area` is its perimeter


def shaft_sizes(sh: Shaft, P: np.ndarray) -> dict[str, float]:
    """Length (base to the farthest shaft vertex along the axis) and the mid-shaft circumference of the shaft's skin `P`."""
    u, _ = sh.coords(P[sh.vertices])
    length = float(u.max())
    return {"length": length, "circ": _circumference(sh, P[sh.vertices], length / 2)}


def erection(s: Skin, parts: Sequence[Part], sh: Shaft, pr: Mapping[str, Any], level: float = 1.0
             ) -> tuple[np.ndarray, list[Part], dict[str, float]]:
    """Erection: the corpora inflated and lengthened by the Veale ratios × `level`, the shaft's skin carried with them and the
    band around it relaxed as a membrane; the displacement, the inflated parts and the gated sizes (mm, the volume ratio)."""
    lr = 1 + (pr["length_ratio"] - 1) * level
    gr = 1 + (pr["girth_ratio"] - 1) * level
    gg = 1 + pr["glans"]["erect_growth"] * level
    blend = pr["fit"]["base_blend"]
    Ls = sh.length - sh.glans
    k = (sh.length * lr - sh.glans * gg) / Ls
    idx = sh.vertices
    u, r = sh.coords(s.V[idx])
    axial = np.where(u <= Ls, u * k, Ls * k + (u - Ls) * gg)
    radial = np.where(u <= Ls, gr, gr + (gg - gr) * np.clip((u - Ls) / (0.3 * sh.glans), 0.0, 1.0))
    radial = 1 + (radial - 1) * np.clip(u / blend, 0.0, 1.0)
    moved = sh.base + np.outer(axial, sh.axis) + r * radial[:, None]
    delta = membrane(s.V, s.F, idx, moved - s.V[idx], pr["fit"]["membrane_band"])
    re = 1 + pr["penis"]["root_engorge"] * level
    out: list[Part] = []
    for p in parts:
        if p.id.startswith(("corpus_cavernosum", "corpus_spongiosum")):
            off = p.centre - sh.base
            along = float(off @ sh.axis)
            centre = sh.base + sh.axis * along + (off - sh.axis * along) * gr
            run = (p.radii[0] + along) * k - along  # the pendulous part lengthens by k from the base
            out.append(replace(p, centre=centre, radii=np.array([run, p.radii[1] * gr, p.radii[2] * gr])))
        elif p.id == "glans_penis":
            out.append(replace(p, centre=sh.base + sh.axis * (Ls * k + sh.glans * gg / 2), radii=p.radii * gg))
        elif p.id.startswith(("penile_crus", "penile_bulb")):
            out.append(p.scaled([1, re, re]))
        else:
            out.append(p)
    corpora = [p.id for p in parts if p.id.startswith(("corpus_", "glans_penis"))]
    by = {p.id: p for p in out}
    before = sum(volume(p) for p in parts if p.id in corpora)
    after = sum(volume(by[i]) for i in corpora)
    size = shaft_sizes(sh, s.V + delta)
    return delta, out, {"erect_length": size["length"], "erect_circ": size["circ"], "volume_ratio": after / before}


# ---------------------------------------------------------------------------------------------------------------- gates


def gate(state: str, sizes: Mapping[str, float], gates: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each gated size of `state`: {id, value, range, ok}. A sided size (`<id>_L`) is gated by its base id's range; a size
    that is not a number fails."""
    rows = []
    ranges = gates.get(state) or {}
    for sid, value in sizes.items():
        base = sid[:-2] if sid[-2:] in ("_L", "_R") else sid
        if base not in ranges:
            continue
        lo, hi = (float(x) for x in ranges[base]["range"])
        ok = bool(np.isfinite(value) and lo <= value <= hi)
        rows.append({"id": sid, "value": float(value), "range": [lo, hi], "ok": ok})
    return rows
