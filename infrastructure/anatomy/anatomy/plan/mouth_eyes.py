"""The eyes and the mouth's insides of a grown head as render meshes (the `face_rig` op's part 2): eyes.glb and mouth.glb.

Every part is built from this head's own skull and plan, never from a template:

- Eyes, per side, at the plan's globe size and position (anatomy/plan/volumes/head.py `_eye`, the same numbers read back
  from skeleton.json's skull frame and anchors and the resolved plan): `sclera_<side>` the measured ellipsoid open at the
  limbus (the ring where the globe's radius is the corneal half-diameter × `dial.eye_size`), `cornea_<side>` a dome of the
  plan's corneal radius from the apex down to that same ring (its own mesh; material `cornea` carries KHR_materials_ior
  1.376 and transmission), `iris_<side>` a disc just behind the limbus with a vertex loop at the pupil's radius,
  `tear_line_<side>` a strip on the globe along both lid margins (measured from the built eyelids in layers.glb: per
  lateral bin the lowest point of the upper lid and the highest of the lower lid, the longest open run between them the
  palpebral fissure) and `caruncle_<side>` at the medial canthus.
- Mouth: one crown per tooth the build grew (`tooth_<U|L><k>_<side>` in layers.glb: 32 with `dial.third_molars`, else 28),
  each stood on its volume's own site (the occlusal extreme along the jaw's root axis, centred in the volume's crown slab,
  the mesiodistal and facial axes from its neighbours along the arch), sized by the plan's widths and crown height and shaped
  by its kind (a thinned incisal edge, a pointed canine cusp, premolar and molar cusps with fissures); `gum_upper` and
  `gum_lower` swept along the crowns' cervical lines (the `gums` record's height and cuff) with the papillae rising
  between the teeth; `tongue` swept along the plan's tongue path (behind the lower central incisors over the floor of the
  mouth to above the hyoid, its section scaled to the sex's mass) with a flat dorsum and the median sulcus, its tip
  resting just behind the incisors.

Each part is a node of its own with POSITION, NORMAL, TEXCOORD_0 (simple per-part UVs) and a material named sclera, cornea,
iris, tear, teeth, gums or tongue; metres, the worker's character frame (layers.glb's). `write` also measures what the
gates read: how close the built lids come to the globe (`lidClearanceMm`, negative when a lid enters it) and how far any
mouth part leaves the skin of body.glb (`penetrationMm`, 0 when every vertex is inside).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MOUTH_GLB, EYES_GLB = "mouth.glb", "eyes.glb"
SCALE = 0.001  # mm → m, as every glb of the worker
CORNEA_IOR = 1.376
TEAR_IOR = 1.336
MATERIALS: dict[str, dict[str, Any]] = {
    "sclera": {"color": (0.92, 0.90, 0.86), "roughness": 0.35},
    "cornea": {"color": (1.0, 1.0, 1.0), "roughness": 0.02, "ior": CORNEA_IOR, "transmission": 1.0, "double": True},
    "iris": {"color": (0.30, 0.22, 0.14), "roughness": 0.5},
    "tear": {"color": (0.86, 0.58, 0.58), "roughness": 0.05, "ior": TEAR_IOR, "alpha": 0.7, "double": True},
    "teeth": {"color": (0.93, 0.90, 0.82), "roughness": 0.25},
    "gums": {"color": (0.80, 0.42, 0.44), "roughness": 0.4},
    "tongue": {"color": (0.78, 0.40, 0.42), "roughness": 0.55},
}
EYE_ROWS, EYE_COLS = 32, 65  # sclera rings (limbus to posterior pole) and columns (the seam column doubled)
CORNEA_ROWS = 14
IRIS_BEHIND_MM = 0.6  # the iris root behind the limbus plane
IRIS_DOME_MM = 0.3  # the pupil margin ahead of the root (the lens under it)
IRIS_INSET_MM = 0.15  # the iris rim inside the limbus ring
PUPIL_R_MM = 1.75  # pupil radius at rest
LID_BIN_MM = 0.75  # the lateral bins the lid margins are read in
LID_OPEN_MM = 0.3  # a bin is open where the margins stand further apart than this
TEAR_IN_MM, TEAR_OUT_MM, TEAR_LIFT_MM = 0.5, 0.3, 0.1  # the tear strip toward the fissure, under the lid, off the globe
CARUNCLE_RADII_MM = (1.5, 1.0, 0.3)  # along the lid line, across it, off the globe
CARUNCLE_IN_MM, CARUNCLE_LIFT_MM = 1.5, 0.3  # its centre lateral of the medial canthus, off the globe
SQUARENESS = {"incisor": (0.9, 0.9), "canine": (0.9, 0.85), "premolar": (0.6, 0.65), "molar": (0.5, 0.55)}
FISSURE = 0.12  # of the crown height: the occlusal fissures below the cusp tips
CERVICAL = 0.18  # the crown's narrowing at the cervix
CROWN_ROWS, CROWN_COLS = 16, 33
PAPILLA_MM = 2.0  # the interdental papillae above the gingival margin
SWEEP_COLS, CAP_RINGS = 33, 5
TONGUE_GROOVE_MM = 0.8  # the median sulcus's depth over the oral part
TONGUE_DORSUM_POWER = 2.6  # superellipse power of the dorsum (2: round)
JAWS = (("upper", "U"), ("lower", "L"))


# ---------------------------------------------------------------------------------------------------------------- inputs


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class Skull:
    """skeleton.json's bone frames and landmarks (mm, world)."""

    def __init__(self, skeleton: Mapping[str, Any]):
        self.bones = skeleton.get("bones") or {}
        self.marks = skeleton.get("landmarks") or {}

    def frame(self, bone: str) -> np.ndarray:
        rec = self.bones.get(bone)
        if rec is None or rec.get("frame") is None:
            raise ValueError(f"skeleton.json has no frame for the {bone}.")
        return np.asarray(rec["frame"], np.float64).reshape(4, 4)

    def axes(self, bone: str, side: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(lateral, up, anterior) of a bone's frame; lateral points to the side's outside (+X is left)."""
        R = self.frame(bone)[:3, :3]
        return R[:, 0] * (-1.0 if side == "R" else 1.0), R[:, 1], R[:, 2]

    def point(self, ref: str, side: str | None = None) -> np.ndarray:
        """A landmark (`skull.orbit_center`); for "R" the left-authored point mirrored across its bone frame's midline."""
        p = self.marks.get(ref)
        if p is None:
            raise ValueError(f"skeleton.json has no landmark {ref!r}.")
        p = np.asarray(p, np.float64)
        if side == "R":
            M = self.frame(ref.partition(".")[0])
            R, o = M[:3, :3], M[:3, 3]
            local = R.T @ (p - o)
            local[0] = -local[0]
            p = o + R @ local
        return p


def _skeleton(skeleton: Any) -> dict[str, Any]:
    if isinstance(skeleton, Mapping):
        return dict(skeleton)
    return json.loads(Path(skeleton).read_text())


def _layers(layers: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """layers.glb's meshes by name (mm), a `volume:` prefix dropped."""
    if isinstance(layers, (str, Path)):
        from .export import read_glb_meshes

        items = read_glb_meshes(layers)
    else:
        items = list(layers)
    out = {}
    for m in items:
        name = str(m["name"])
        if name.startswith("volume:"):
            name = name[len("volume:"):]
        out[name] = (np.asarray(m["vertices_m"], np.float64) / SCALE, np.asarray(m["faces"], np.int64))
    return out


def _body(body: Any) -> tuple[np.ndarray, np.ndarray]:
    """body.glb's skin (mm)."""
    if isinstance(body, (str, Path)):
        from anatomy.mesh import load_mesh

        V, F = load_mesh(body)
    else:
        V, F = body
    return np.asarray(V, np.float64) / SCALE, np.asarray(F, np.int64)


def resolved(skeleton: Mapping[str, Any]):
    """(plan, resolved dials) of the body skeleton.json was grown for."""
    from .resolve import resolve
    from .schema import load_plan

    plan = load_plan(skeleton.get("plan") or "human")
    dials = dict(skeleton.get("dials") or {})
    if "sex" not in dials and skeleton.get("sex"):
        dials["sex"] = skeleton["sex"]
    return plan, resolve(plan, dials, int(skeleton.get("seed") or 0))


def _shape(plan, res, base: str, name: str, side: str | None = None) -> float:
    rec = plan.bases("volumes").get(base)
    spec = None if rec is None else (rec.get("shape") or {}).get(name)
    if isinstance(spec, Mapping) and spec and set(spec) <= {"L", "R"}:
        spec = spec.get(side or "L")
    if spec is None:
        raise ValueError(f"The plan has no volumes {base}.shape.{name}.")
    return float(res.value(spec))


def _num(res, name: str) -> float:
    return float(res[name])


# ---------------------------------------------------------------------------------------------------------------- meshes


def _grid(P: np.ndarray, UV: np.ndarray, pole_first: bool = False, pole_last: bool = False):
    """A (rows, cols) grid of points as triangles; a pole row (all columns one point) drops its degenerate triangles."""
    nr, nc = P.shape[:2]
    idx = np.arange(nr * nc).reshape(nr, nc)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    t1, t2 = np.stack([a, b, c], -1), np.stack([a, c, d], -1)
    k1 = np.ones(a.shape, bool)
    k2 = np.ones(a.shape, bool)
    if pole_first:
        k1[0] = False
    if pole_last:
        k2[-1] = False
    F = np.concatenate([t1[k1], t2[k2]]).astype(np.int64)
    return P.reshape(-1, 3).astype(np.float64), F, UV.reshape(-1, 2).astype(np.float64)


def _orient(V: np.ndarray, F: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """Faces turned to look outward: away from `ref` for an open sheet, by the enclosed volume's sign for a closed one."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    if ref is not None:
        s = float((((a + b + c) / 3.0 - ref) * n).sum())
    else:
        s = float((a * np.cross(b, c)).sum())
    return F if s >= 0 else F[:, [0, 2, 1]]


def _normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals over the welded positions, so seams and poles stay smooth."""
    from .export import vertex_normals

    key = np.round(V / 1e-4).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return vertex_normals(V[first], inv[F])[inv]


def _part(name: str, material: str, V, F, UV, ref=None) -> dict[str, Any]:
    V = np.asarray(V, np.float64)
    F = _orient(V, np.asarray(F, np.int64), None if ref is None else np.asarray(ref, np.float64))
    return {"name": name, "material": material, "V": V, "F": F, "UV": np.asarray(UV, np.float64)}


def _sweep(P: np.ndarray, U: np.ndarray, V: np.ndarray, section, caps: tuple[float, float]):
    """A closed tube along P (K, 3) with section(k, psi) → (a, b) offsets along U and V; each end closed by a rounded cap of
    the given length (rings shrinking to a pole). UV: (arc fraction, angle)."""
    K = P.shape[0]
    psi = np.linspace(0.0, 2.0 * np.pi, SWEEP_COLS)
    T = _unit(np.gradient(P, axis=0))
    rings = []
    for k in range(K):
        a, b = section(k, psi)
        rings.append(P[k][None] + a[:, None] * U[k][None] + b[:, None] * V[k][None])
    rings = np.stack(rings)
    beta = np.linspace(0.0, 0.5 * np.pi, CAP_RINGS + 1)[1:]
    head = [P[0][None] + (rings[0] - P[0][None]) * math.cos(t) - T[0][None] * (caps[0] * math.sin(t)) for t in beta[::-1]]
    tail = [P[-1][None] + (rings[-1] - P[-1][None]) * math.cos(t) + T[-1][None] * (caps[1] * math.sin(t)) for t in beta]
    G = np.concatenate([np.stack(head), rings, np.stack(tail)])
    v = np.linspace(0.0, 1.0, G.shape[0])
    UV = np.stack(np.broadcast_arrays(v[:, None], (psi / (2.0 * np.pi))[None]), -1)
    return _grid(G, UV, pole_first=True, pole_last=True)


def _ellipsoid(centre: np.ndarray, axes: np.ndarray, radii: Sequence[float], rows: int = 10, cols: int = 17):
    th = np.linspace(0.0, np.pi, rows)[:, None]
    ph = np.linspace(0.0, 2.0 * np.pi, cols)[None]
    q = np.stack(np.broadcast_arrays(radii[0] * np.sin(th) * np.cos(ph), radii[1] * np.sin(th) * np.sin(ph),
                                     radii[2] * np.cos(th)), -1)
    P = centre + q @ axes.T
    UV = np.stack(np.broadcast_arrays(ph / (2.0 * np.pi), th / np.pi), -1)
    return _grid(P, UV, pole_first=True, pole_last=True)


# ---------------------------------------------------------------------------------------------------------------- eyes


def globe(plan, res, skull: Skull, side: str) -> dict[str, Any]:
    """One eye at the plan's size and place (as anatomy/plan/volumes/head.py `_eye` builds it): centre `c`, frame `R`
    (columns lateral, up, anterior), radii, limbus half-diameter `a`, cornea centre `dc` ahead of `c` and radius `rc`."""
    lat, up, ant = skull.axes("skull", side)
    size = _shape(plan, res, "eye", "size", side)
    tr, vert, ax = (_num(res, f"eye.globe_{k}") for k in ("transverse", "vertical", "axial"))
    a = _num(res, "eye.cornea_d") * size / 2.0
    rc = _shape(plan, res, "eye", "cornea_radius", side)
    h = math.sqrt(max((ax / 2) ** 2 - a * a, 1.0))
    dc = h - math.sqrt(max(rc * rc - a * a, 0.25))
    apex = dc + rc
    c0 = skull.point("skull.orbit_center", side) + up * _shape(plan, res, "eye", "offset_superior", side) \
        + lat * _shape(plan, res, "eye", "offset_lateral", side)
    rim = skull.point("skull.ectoconchion", side)
    c = c0 + ant * (float((rim - c0) @ ant) + _shape(plan, res, "eye", "apex_ahead_mm", side) - apex)
    return {"side": side, "c": c, "R": np.stack([lat, up, ant], 1), "radii": np.array([tr / 2, vert / 2, ax / 2]), "a": a,
            "rc": rc, "dc": dc, "h": h, "apex_mm": apex, "iris_r": min(a, _num(res, "eye.iris_r_max"))}


def eye_distance(g: Mapping[str, Any], P: np.ndarray) -> np.ndarray:
    """Distance (mm) of world points from the globe ∪ cornea, negative inside (the ellipsoid's by its scaled radius)."""
    q = (np.asarray(P, np.float64) - g["c"]) @ g["R"]
    d_e = (np.linalg.norm(q / g["radii"], axis=1) - 1.0) * float(g["radii"].min())
    d_c = np.linalg.norm(q - np.array([0.0, 0.0, g["dc"]]), axis=1) - g["rc"]
    return np.minimum(d_e, d_c)


def _on_eye(g: Mapping[str, Any], x: np.ndarray, y: np.ndarray, lift: float):
    """Local points on the front of the globe or cornea over (x, y), lifted along their normals; and the normals."""
    rx, ry, rz = g["radii"]
    dc, rc = g["dc"], g["rc"]
    ze = rz * np.sqrt(np.clip(1.0 - (x / rx) ** 2 - (y / ry) ** 2, 0.0, None))
    rr = x * x + y * y
    zc = np.where(rr < rc * rc, dc + np.sqrt(np.clip(rc * rc - rr, 0.0, None)), -np.inf)
    on_c = zc > ze
    q = np.stack([x, y, np.where(on_c, zc, ze)], -1)
    n = _unit(np.where(on_c[..., None], q - np.array([0.0, 0.0, dc]), q / g["radii"] ** 2))
    return q + n * lift, n


def _world(g: Mapping[str, Any], q: np.ndarray) -> np.ndarray:
    return g["c"] + q @ g["R"].T


def _margins(g: Mapping[str, Any], upper: np.ndarray, lower: np.ndarray) -> np.ndarray:
    """The palpebral fissure's outline in the eye's (lateral, up) plane, a closed loop: the medial canthus, the upper margin
    medial to lateral, the lateral canthus, the lower margin back."""
    rx = float(g["radii"][0])
    qu = (upper - g["c"]) @ g["R"]
    ql = (lower - g["c"]) @ g["R"]
    qu, ql = qu[qu[:, 2] > 0.0], ql[ql[:, 2] > 0.0]
    edges = np.arange(-0.95 * rx, 0.95 * rx + 1e-9, LID_BIN_MM)
    xs = 0.5 * (edges[:-1] + edges[1:])
    top = np.full(len(xs), np.nan)
    bot = np.full(len(xs), np.nan)
    for i, (x0, x1) in enumerate(zip(edges[:-1], edges[1:])):
        u = qu[(qu[:, 0] >= x0) & (qu[:, 0] < x1), 1]
        lo = ql[(ql[:, 0] >= x0) & (ql[:, 0] < x1), 1]
        if len(u) and len(lo):
            top[i], bot[i] = u.min(), lo.max()
    open_ = np.nan_to_num(top - bot, nan=-1.0) > LID_OPEN_MM
    best, run, start = (0, 0), 0, 0
    for i, o in enumerate(open_):
        if o:
            if run == 0:
                start = i
            run += 1
            if run > best[1] - best[0]:
                best = (start, i + 1)
        else:
            run = 0
    i0, i1 = best
    if i1 - i0 < 3:
        raise ValueError(f"The {g['side']} eyelids in layers.glb leave no open palpebral fissure over the globe.")
    x, t, b = xs[i0:i1], top[i0:i1].copy(), bot[i0:i1].copy()
    if len(x) > 2:
        t[1:-1] = 0.25 * t[:-2] + 0.5 * t[1:-1] + 0.25 * t[2:]
        b[1:-1] = 0.25 * b[:-2] + 0.5 * b[1:-1] + 0.25 * b[2:]
    medial = [x[0] - LID_BIN_MM / 2, 0.5 * (t[0] + b[0])]
    lateral = [x[-1] + LID_BIN_MM / 2, 0.5 * (t[-1] + b[-1])]
    return np.array([medial, *zip(x, t), lateral, *zip(x[::-1], b[::-1])], np.float64)


def eye_parts(g: Mapping[str, Any], upper_lid: np.ndarray, lower_lid: np.ndarray) -> list[dict[str, Any]]:
    """Sclera, cornea, iris, tear line and caruncle of one eye (mm, world)."""
    s = g["side"]
    rx, ry, rz = g["radii"]
    a, dc, rc, c = g["a"], g["dc"], g["rc"], g["c"]
    ph = np.linspace(0.0, 2.0 * np.pi, EYE_COLS)
    # sclera: the limbus ring (radius a on the globe) to the posterior pole
    theta_l = math.asin(min(a / math.sqrt(rx * ry), 0.99))
    th = np.linspace(theta_l, np.pi, EYE_ROWS)[:, None]
    q = np.stack(np.broadcast_arrays(rx * np.sin(th) * np.cos(ph), ry * np.sin(th) * np.sin(ph), rz * np.cos(th)), -1)
    uv = np.stack(np.broadcast_arrays(ph[None] / (2.0 * np.pi), (th - theta_l) / (np.pi - theta_l)), -1)
    parts = [_part(f"sclera_{s}", "sclera", *_grid(_world(g, q), uv, pole_last=True), ref=c)]
    # cornea: the plan's sphere from the apex to that same ring (the rim's radius eased onto the ring's points)
    ring = q[0]
    cc = np.array([0.0, 0.0, dc])
    d0 = np.array([0.0, 0.0, 1.0])
    dr = _unit(ring - cc)
    alpha = np.arccos(np.clip(dr @ d0, -1.0, 1.0))
    w = _unit(dr - (dr @ d0)[:, None] * d0[None] + np.array([1e-12, 0.0, 0.0]))
    t = np.linspace(0.0, 1.0, CORNEA_ROWS)[:, None]
    dirs = np.cos(t[..., None] * alpha[None, :, None]) * d0 + np.sin(t[..., None] * alpha[None, :, None]) * w[None]
    radius = rc + (np.linalg.norm(ring - cc, axis=1)[None] - rc) * t ** 4
    qc = cc + dirs * radius[..., None]
    uvc = np.stack(np.broadcast_arrays(0.5 + 0.5 * t * np.cos(ph)[None], 0.5 + 0.5 * t * np.sin(ph)[None]), -1)
    parts.append(_part(f"cornea_{s}", "cornea", *_grid(_world(g, qc), uvc, pole_first=True), ref=c))
    # iris: a disc behind the limbus plane, the pupil's loop at its rest radius, its centre domed forward a little
    ri = min(g["iris_r"], a) - IRIS_INSET_MM
    pf = min(PUPIL_R_MM / ri, 0.6)
    tr = np.concatenate([np.linspace(0.0, pf, 5), np.linspace(pf, 1.0, 9)[1:]])[:, None]
    z_root = float(rz * math.cos(theta_l)) - IRIS_BEHIND_MM
    qi = np.stack(np.broadcast_arrays(ri * tr * np.cos(ph)[None], ri * tr * np.sin(ph)[None],
                                      z_root + IRIS_DOME_MM * (1.0 - tr * tr)), -1)
    uvi = np.stack(np.broadcast_arrays(0.5 + 0.5 * tr * np.cos(ph)[None], 0.5 + 0.5 * tr * np.sin(ph)[None]), -1)
    parts.append(_part(f"iris_{s}", "iris", *_grid(_world(g, qi), uvi, pole_first=True), ref=c))
    # tear line: a strip on the globe along the fissure's outline, a little under the lids and a little into the opening
    loop = _margins(g, upper_lid, lower_lid)
    tang = np.roll(loop, -1, 0) - np.roll(loop, 1, 0)
    nrm = _unit(np.stack([-tang[:, 1], tang[:, 0]], -1))
    centre2 = loop.mean(0)
    nrm *= np.where(((centre2 - loop) * nrm).sum(-1) < 0.0, -1.0, 1.0)[:, None]
    loop_c = np.concatenate([loop, loop[:1]])
    nrm_c = np.concatenate([nrm, nrm[:1]])
    rows = np.stack([loop_c - nrm_c * TEAR_OUT_MM, loop_c, loop_c + nrm_c * TEAR_IN_MM])
    qt, _ = _on_eye(g, rows[..., 0], rows[..., 1], TEAR_LIFT_MM)
    u = np.linspace(0.0, 1.0, loop_c.shape[0])
    uvt = np.stack(np.broadcast_arrays(u[None], np.array([0.0, 0.5, 1.0])[:, None]), -1)
    parts.append(_part(f"tear_line_{s}", "tear", *_grid(_world(g, qt), uvt), ref=c))
    # caruncle: lateral of the medial canthus, on the globe
    m = loop[0]
    qk, nk = _on_eye(g, np.array([m[0] + CARUNCLE_IN_MM]), np.array([m[1]]), CARUNCLE_LIFT_MM)
    n = nk[0]
    ex = _unit(np.array([1.0, 0.0, 0.0]) - n[0] * n)
    ey = np.cross(n, ex)
    axes_w = g["R"] @ np.stack([ex, ey, n], 1)
    centre = _world(g, qk)[0]
    parts.append(_part(f"caruncle_{s}", "tear", *_ellipsoid(centre, axes_w, CARUNCLE_RADII_MM)))
    return parts


# ---------------------------------------------------------------------------------------------------------------- mouth


def _tooth_size(res, code: str, name: str) -> float:
    jawbone = "maxilla" if code[0] == "U" else "mandible"
    key = f"{jawbone}.{name}_{code}"
    if res.get(key) is not None:
        return _num(res, key)
    return _num(res, f"tooth_{code}.{name}")


def teeth(meshes: Mapping[str, tuple[np.ndarray, np.ndarray]], skull: Skull, res) -> dict[str, list[dict[str, Any]]]:
    """Per jaw, the grown teeth in arch order (right third molar to left): their crown frames and sizes, read from the
    tooth volumes' own sites."""
    from .volumes.head import KINDS

    out: dict[str, list[dict[str, Any]]] = {}
    for jaw, letter in JAWS:
        root = skull.axes("skull")[1] if jaw == "upper" else -skull.axes("mandible")[1]
        root = _unit(root)
        occl = -root
        items = []
        for k, side in [(k, "R") for k in range(8, 0, -1)] + [(k, "L") for k in range(1, 9)]:
            name = f"tooth_{letter}{k}_{side}"
            if name not in meshes:
                continue
            code = f"{letter}{k}"
            h = _num(res, f"tooth_{code}.crown_h")
            V = meshes[name][0]
            s = V @ occl
            slab = V[s > s.max() - h]
            items.append({"name": name, "code": code, "k": k, "side": side, "kind": KINDS[k], "h": h, "tipS": float(s.max()),
                          "slab": slab, "site": slab.mean(0), "md": _tooth_size(res, code, "md"),
                          "bl": _tooth_size(res, code, "bl")})
        if len(items) < 2:
            raise ValueError(f"layers.glb holds {len(items)} {jaw} tooth volumes; the mouth needs the build's teeth "
                             f"(plan_build layers with volumes).")
        centroid = np.mean([t["site"] for t in items], 0)
        for i, t in enumerate(items):
            prev = items[i - 1]["site"] if i > 0 else 2 * t["site"] - items[i + 1]["site"]
            nxt = items[i + 1]["site"] if i + 1 < len(items) else 2 * t["site"] - items[i - 1]["site"]
            tan = nxt - prev
            tan = _unit(tan - (tan @ root) * root)
            o = _unit(np.cross(tan, root))
            if (t["site"] - centroid) @ o < 0.0:
                o = -o
            T = _unit(np.cross(root, o))
            a, b = t["slab"] @ T, t["slab"] @ o
            tip = T * (0.5 * (a.min() + a.max())) + o * (0.5 * (b.min() + b.max())) + occl * t["tipS"]
            t.update({"T": T, "out": o, "occl": occl, "root": root, "tip": tip, "centre": tip - occl * (t["h"] / 2),
                      "cerv": tip - occl * t["h"]})
            del t["slab"]
        out[jaw] = items
    return out


def crown(t: Mapping[str, Any]):
    """A crown of its kind (mm, world): a superquadric of the tooth's widths and crown height from the cervix to the tip,
    the incisal edge thinned, the canine pointed, premolar and molar cusps raised over their fissures."""
    md, bl, h, kind = t["md"], t["bl"], t["h"], t["kind"]
    e1, e2 = SQUARENESS[kind]
    th = np.linspace(0.0, np.pi, CROWN_ROWS)[:, None]
    ph = np.linspace(0.0, 2.0 * np.pi, CROWN_COLS)[None]

    def f(w, e):
        return np.sign(w) * np.abs(w) ** e

    st, ct = np.sin(th), np.cos(th)
    x = md / 2 * f(st, e1) * f(np.cos(ph), e2)
    z = bl / 2 * f(st, e1) * f(np.sin(ph), e2)
    y = h / 2 * f(ct, e1) * np.ones_like(ph)
    u = np.clip(y / (h / 2), 0.0, 1.0)
    cerv = np.clip(-y / (h / 2), 0.0, 1.0)
    if kind == "incisor":
        z = z * (1.0 - 0.65 * u ** 1.5)
        x = x * (1.0 - 0.08 * u)
    elif kind == "canine":
        x = x * (1.0 - 0.55 * u ** 1.5)
        z = z * (1.0 - 0.3 * u ** 1.5)
    else:
        cusps = [(0.0, bl * 0.22), (0.0, -bl * 0.22)] if kind == "premolar" else \
            [(sx * md * 0.22, sz * bl * 0.22) for sx in (-1.0, 1.0) for sz in (-1.0, 1.0)]
        sigma2 = (0.22 * min(md, bl)) ** 2
        bump = np.max([np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / sigma2) for cx, cz in cusps], axis=0)
        y = y - FISSURE * h * u ** 3 * (1.0 - bump)
    x = x * (1.0 - CERVICAL * cerv ** 2)
    z = z * (1.0 - CERVICAL * cerv ** 2)
    P = t["centre"] + x[..., None] * t["T"] + y[..., None] * t["occl"] + z[..., None] * t["out"]
    UV = np.stack(np.broadcast_arrays(ph / (2.0 * np.pi), th / np.pi), -1)
    return _grid(P, UV, pole_first=True, pole_last=True)


def _curve(C: np.ndarray, k: int) -> np.ndarray:
    import torch

    from .muscles import catmull_rom

    return catmull_rom(torch.as_tensor(C, dtype=torch.float64), k).detach().numpy()


def gum(items: Sequence[Mapping[str, Any]], plan, res) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One jaw's gingiva (mm, world): a tube along the cervical line `height_mm` toward the roots and `cuff_mm` beyond
    the crowns' facial and lingual faces, its occlusal margin rising into a papilla between each pair of teeth."""
    hg = _shape(plan, res, "gums", "height_mm")
    cuff = _shape(plan, res, "gums", "cuff_mm")
    root = items[0]["root"]
    C = np.stack([t["cerv"] + t["root"] * (hg / 2 - 0.5) for t in items])
    ry_c = np.array([t["bl"] / 2 + cuff for t in items])
    P = _curve(C, 12 * len(items))
    chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    sc = chord / max(chord[-1], 1e-9) * arc[-1]
    ry = np.interp(arc, sc, ry_c)
    mids = 0.5 * (sc[:-1] + sc[1:])
    knots = np.concatenate([sc, mids])
    vals = np.concatenate([np.zeros(len(sc)), np.ones(len(mids))])
    order = np.argsort(knots)
    pw = 0.5 - 0.5 * np.cos(np.pi * np.interp(arc, knots[order], vals[order]))
    T = _unit(np.gradient(P, axis=0))
    U = _unit(root[None] - (T @ root)[:, None] * T)
    V = _unit(np.cross(T, U))
    centroid = C.mean(0)
    mid = len(P) // 2
    if (P[mid] - centroid) @ V[mid] < 0.0:
        V = -V
    rx = hg / 2

    def section(k, psi):
        a = rx * np.cos(psi) - PAPILLA_MM * pw[k] * np.clip(-np.cos(psi), 0.0, None) ** 2
        return a, ry[k] * np.sin(psi)

    cap = 0.8 * min(rx, float(ry.min()))
    return _sweep(P, U, V, section, (cap, cap))


def tongue(teeth_lower: Sequence[Mapping[str, Any]], skull: Skull, plan, res) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The tongue (mm, world) along the plan's path (anatomy/plan/volumes/head.py `tongue`): from behind the lower central
    incisors over the floor of the mouth to above the hyoid, its length the measured length, its section scaled so its
    volume is the sex's mass / density; a flatter dorsum with the median sulcus over the oral part, the tip resting
    behind the incisors."""
    import torch

    from .muscles import _along, catmull_rom

    lat, up, ant = skull.axes("mandible")
    p = lambda n: _shape(plan, res, "tongue", n)  # noqa: E731
    l1 = [t for t in teeth_lower if t["k"] == 1]
    if len(l1) != 2:
        raise ValueError("The tongue rests behind the lower central incisors; layers.glb lacks one of them.")
    c1 = 0.5 * (l1[0]["centre"] + l1[1]["centre"])
    behind = p("tip_behind_mm")
    tip = c1 - ant * (l1[0]["bl"] / 2 + behind)
    hy = skull.point("hyoid.body_center") + up * p("root_above_hyoid_mm")
    back = float((tip - hy) @ ant)
    rise = p("dorsum_rise_mm")
    C = np.stack([tip, tip - ant * (0.35 * back) + up * rise,
                  hy + ant * (0.25 * back) + up * (0.6 * rise + 0.25 * float((tip - hy) @ up)), hy])
    Pt = catmull_rom(torch.as_tensor(C, dtype=torch.float64), 24)
    total = float(torch.sqrt(((Pt[1:] - Pt[:-1]) ** 2).sum(-1)).sum())
    frac = min(_num(res, "tongue.length") / max(total, 1e-9), 1.0)
    P = _along(Pt, torch.linspace(0.0, 1.0, 24, dtype=torch.float64) * frac).detach().numpy()
    s = np.linspace(0.0, 1.0, 24)
    prof = np.clip(np.clip(np.sin(np.pi * np.clip(0.08 + 0.92 * s, None, 1.0)), 0.0, None) ** 0.5, 0.25, None)
    rx0, ry0 = p("half_width_mm") * prof, p("half_thickness_mm") * prof
    ds = np.concatenate([[0.0], np.linalg.norm(np.diff(P, axis=0), axis=1)])
    v1 = float((np.pi * rx0 * ry0 * ds).sum())
    target = _num(res, "tongue.mass_g") / p("density") * 1000.0
    k = math.sqrt(target / max(v1, 1.0))
    rx, ry = rx0 * k, ry0 * k
    T = _unit(np.gradient(P, axis=0))
    U = _unit(lat[None] - (T @ lat)[:, None] * T)
    V = _unit(np.cross(T, U))
    if V[len(V) // 2] @ up < 0.0:
        V = -V  # +V is the dorsum
    oral = np.clip(1.0 - np.abs(s - 0.35) / 0.3, 0.0, 1.0)  # the sulcus fades at the tip and the sulcus terminalis

    def section(i, psi):
        c, sn = np.cos(psi), np.sin(psi)
        dorsal = sn > 0.0
        e = np.where(dorsal, 2.0 / TONGUE_DORSUM_POWER, 1.0)
        a = rx[i] * np.sign(c) * np.abs(c) ** e
        b = ry[i] * np.sign(sn) * np.abs(sn) ** e
        b = b - np.where(dorsal, TONGUE_GROOVE_MM * oral[i] * np.exp(-(a / (0.15 * rx[i])) ** 2), 0.0)
        return a, b

    caps = (0.8 * behind, 0.5 * float(rx[-1] + ry[-1]))
    return _sweep(P, U, V, section, caps)


def mouth_parts(meshes, skull: Skull, plan, res) -> tuple[list[dict[str, Any]], int]:
    """Crowns, gums and tongue (mm, world) and the number of crowns."""
    arches = teeth(meshes, skull, res)
    parts = []
    for jaw, _ in JAWS:
        for t in arches[jaw]:
            parts.append(_part(t["name"], "teeth", *crown(t)))
    for jaw, _ in JAWS:
        parts.append(_part(f"gum_{jaw}", "gums", *gum(arches[jaw], plan, res)))
    parts.append(_part("tongue", "tongue", *tongue(arches["lower"], skull, plan, res)))
    return parts, sum(len(v) for v in arches.values())


# ---------------------------------------------------------------------------------------------------------------- files


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def write_glb(path: str | Path, parts: Sequence[Mapping[str, Any]]) -> None:
    """The parts as one GLB: a node per part (POSITION in metres, NORMAL, TEXCOORD_0, uint32 indices), one material per
    material name (KHR_materials_ior / KHR_materials_transmission where the material has them)."""
    from pygltflib import (GLTF2, Accessor, Asset, Attributes, Buffer, BufferView, Material, Mesh, Node,
                           PbrMetallicRoughness, Primitive, Scene)

    FLOAT, UINT, ARRAY, ELEMENT = 5126, 5125, 34962, 34963
    gltf = GLTF2(asset=Asset(version="2.0", generator="aistudio anatomy mouth_eyes"))
    data = bytearray()
    mats: dict[str, int] = {}
    used: set[str] = set()

    def add(values: np.ndarray, kind: str, component: int, target: int, bounds: bool = False) -> int:
        nonlocal data
        data += b"\0" * (-len(data) % 4)
        offset = len(data)
        data += values.tobytes()
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=offset, byteLength=values.nbytes, target=target))
        acc = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=component, count=int(values.shape[0]), type=kind)
        if bounds:
            flat = values.reshape(values.shape[0], -1)
            acc.min = [float(x) for x in flat.min(axis=0)]
            acc.max = [float(x) for x in flat.max(axis=0)]
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    nodes = []
    for part in parts:
        name, mat = str(part["name"]), str(part["material"])
        if mat not in MATERIALS:
            raise ValueError(f"Part {name!r}: no material {mat!r}.")
        if mat not in mats:
            spec = MATERIALS[mat]
            ext: dict[str, Any] = {}
            if "ior" in spec:
                ext["KHR_materials_ior"] = {"ior": spec["ior"]}
            if "transmission" in spec:
                ext["KHR_materials_transmission"] = {"transmissionFactor": spec["transmission"]}
            used.update(ext)
            gltf.materials.append(Material(
                name=mat, alphaMode="BLEND" if "alpha" in spec else "OPAQUE", doubleSided=bool(spec.get("double")),
                extensions=ext or {},
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorFactor=[*(_linear(c) for c in spec["color"]), float(spec.get("alpha", 1.0))],
                    metallicFactor=0.0, roughnessFactor=float(spec["roughness"]))))
            mats[mat] = len(gltf.materials) - 1
        V, F, UV = np.asarray(part["V"], np.float64), np.asarray(part["F"], np.int64), np.asarray(part["UV"], np.float64)
        if len(F) == 0 or F.min() < 0 or F.max() >= len(V) or UV.shape != (len(V), 2):
            raise ValueError(f"Part {name!r} needs triangles over its vertices and one UV per vertex.")
        pos = add(np.ascontiguousarray(V * SCALE, "<f4"), "VEC3", FLOAT, ARRAY, bounds=True)
        nor = add(np.ascontiguousarray(_normals(V, F), "<f4"), "VEC3", FLOAT, ARRAY)
        tex = add(np.ascontiguousarray(UV, "<f4"), "VEC2", FLOAT, ARRAY)
        idx = add(np.ascontiguousarray(F.reshape(-1), "<u4"), "SCALAR", UINT, ELEMENT)
        gltf.meshes.append(Mesh(name=name, primitives=[Primitive(attributes=Attributes(POSITION=pos, NORMAL=nor, TEXCOORD_0=tex),
                                                                  indices=idx, material=mats[mat], mode=4)]))
        gltf.nodes.append(Node(name=name, mesh=len(gltf.meshes) - 1, extras={"material": mat}))
        nodes.append(len(gltf.nodes) - 1)
    if used:
        gltf.extensionsUsed = sorted(used)
    gltf.scenes.append(Scene(name="parts", nodes=nodes))
    gltf.scene = 0
    data += b"\0" * (-len(data) % 4)
    gltf.buffers.append(Buffer(byteLength=len(data)))
    gltf.set_binary_blob(bytes(data))
    Path(path).write_bytes(b"".join(gltf.save_to_bytes()))


def write(job, layers, skeleton, body, feed=None) -> dict[str, Any]:
    """Writes eyes.glb and mouth.glb as the job's outputs from layers.glb (the eyelid and tooth volumes), skeleton.json and
    body.glb (paths, or already loaded: layers as `read_glb_meshes` rows, skeleton as its dict, body as (V, F) in metres).
    `feed` (anatomy/live.py `Feed`), given, shows each part on the `face` layer as it is made. Returns the part counts and
    the measured lid clearance and skin penetration (mm)."""
    sk = _skeleton(skeleton)
    skull = Skull(sk)
    plan, res = resolved(sk)
    meshes = _layers(layers)
    Vb, Fb = _body(body)

    def show(group: str, parts: list[dict[str, Any]], at: int, total: int) -> None:
        if feed is None:
            return
        for i, part in enumerate(parts):
            feed.part("face", f"{group}:{part['name']}", part["V"], part["F"], max_faces=20000,
                      replaces=f"{group}:" if i == 0 and group != "eyes" or at == 0 and i == 0 else None)
        feed.step("mouth_eyes", "Eyes and mouth", at + 1, total)

    eyes: list[dict[str, Any]] = []
    clearance = math.inf
    for i, side in enumerate(("L", "R")):
        job.check()
        g = globe(plan, res, skull, side)
        upper, lower = meshes.get(f"eyelid_{side}"), meshes.get(f"eyelid_lower_{side}")
        if upper is None or lower is None:
            raise ValueError(f"layers.glb has no {side} eyelids (volumes eyelid_{side}, eyelid_lower_{side}): build the "
                             f"skin stage with the volumes layer.")
        made = eye_parts(g, upper[0], lower[0])
        clearance = min(clearance, float(eye_distance(g, np.concatenate([upper[0], lower[0]])).min()))
        show("eyes", made, i, 3)
        eyes += made
    job.check()
    mouth, crowns = mouth_parts(meshes, skull, plan, res)
    show("mouth", mouth, 2, 3)
    from anatomy.math.chamfer import signed_distance

    P = np.concatenate([p["V"] for p in mouth])
    penetration = max(0.0, float(signed_distance(P, Vb, Fb).max()))
    job.check()
    write_glb(job.output(EYES_GLB), eyes)
    write_glb(job.output(MOUTH_GLB), mouth)
    return {"eyeParts": len(eyes), "mouthParts": len(mouth), "teeth": crowns, "lidClearanceMm": round(clearance, 3),
            "penetrationMm": round(penetration, 3)}
