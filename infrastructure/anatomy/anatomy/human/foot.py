"""The foot zone (docs/peak-human.md section 4.4): the skin of one foot and the ankle's shank, grown at its own resolution like the hand's
(`hand.py` holds the shared steps: the turned grid, the digits' sleeves, the packed muscles, the nails, the skin equilibrium).

The frame is the foot's own: origin under the ankle on the floor, y up, z forward along the line from the heel to the second metatarsal head
(level), x = y cross z. The foot stands: every column of tissue whose underside lies within the loaded pad's reach of the floor is filled
down to it, so the heel, the lateral border and the ball carry the weight and the arch, whose bones lie too high for the pad to reach,
does not; the skin is then pressed flat on the floor. Toes are the hand's digits with the pad on the plantar side.

`zone(build, brief, side, h)` is the entry.
"""
from __future__ import annotations

import itertools
from typing import Any, Mapping

import numpy as np
import torch

from anatomy.human import core as C, surface as S, zones as Z
from anatomy.human import hand as H
from anatomy.plan import field as F

TARSALS = ("talus", "calcaneus", "navicular", "cuboid", "cuneiform_medial", "cuneiform_intermediate", "cuneiform_lateral")
SHANK_MM = 60.0
BLEND_MM = 24.0
FLOOR_FILL_MM = 3.5     # the fascia's sole lies this high: the fat and skin under it make up the rest to the floor


def foot_frame(build, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(origin, R): the floor under the ankle joint; x across, y up, z forward (heel to the second metatarsal head, level)."""
    ankle = H._pt(build, "ankle", side)
    heel = H._pt(build, "calcaneus.heel_posterior", side)
    head = H._pt(build, "metatarsal2.mt2_head", side)
    f = head - heel
    f[1] = 0.0
    z = H._unit(f)
    y = np.array([0.0, 1.0, 0.0])
    return np.array([ankle[0], 0.0, ankle[2]]), np.stack([np.cross(y, z), y, z], axis=1)


def _bone_ids(build, side: str) -> list[str]:
    keys = (*TARSALS, "metatarsal", "toe", "tibia", "fibula")
    return [q.id for q in build.tissue if q.layer == "bone" and q.id.endswith(f"_{side}") and any(q.id.startswith(k) for k in keys)]


def _box(build, ids, origin: np.ndarray, R: np.ndarray, h: float, ankle_y: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for i in ids:
        if i.startswith(("tibia", "fibula")):
            continue
        a, b = (F._vec(x).numpy() for x in nodes[i].bounds())
        local = (np.array(list(itertools.product(*zip(a, b)))) - origin) @ R
        lo, hi = np.minimum(lo, local.min(0)), np.maximum(hi, local.max(0))
    lo[1], hi[1] = -6.0, ankle_y + SHANK_MM
    got_lo, n = H.tight_box(nodes, ids, origin, R, lo, hi, np.array([26.0, 0.0, 26.0]), np.array([26.0, 0.0, 26.0]), h)
    got_lo[1] = np.floor(-6.0 / h) * h
    top = got_lo + (np.array(n) - 1) * h
    top[1] = ankle_y + SHANK_MM
    return got_lo, tuple((np.ceil((top - got_lo) / h) + 1).astype(int).tolist())


def load_reach(z_frac: np.ndarray, T: Mapping[str, Any]) -> np.ndarray:
    """How far above the floor a column's underside may lie and still bear weight, along the foot (0 the heel's back, 1 the longest toe):
    the loaded heel pad (the heel's table thickness plus its skin) under the first fifth, little under the arch, the ball's pad under the
    metatarsal heads, nothing under the toes (they carry their own pulps)."""
    heel = float(T["heel_pad_mm"]["value"][0]) + float(T["plantar_skin_mm"]["heel_centre"])
    ball = 8.0 + float(T["plantar_skin_mm"]["mt2_head"])
    arch = 3.5
    knots = np.array([0.0, 0.18, 0.30, 0.45, 0.58, 0.68, 0.80, 0.86, 1.0])
    reach = np.array([heel, heel, arch, arch, ball * 0.8, ball, ball * 0.6, 0.0, 0.0])
    return np.interp(z_frac, knots, reach)


def plantar_skin(z_frac: np.ndarray, T: Mapping[str, Any]) -> np.ndarray:
    """The sole's skin thickness (mm) along the foot from the 11-site map: the heel thickest, the arch thinnest, the ball and toes between."""
    p = T["plantar_skin_mm"]
    knots = np.array([0.0, 0.12, 0.25, 0.40, 0.55, 0.68, 0.78, 1.0])
    values = np.array([p["heel_tuberosity"], p["heel_centre"], p["arch_lateral"], p["arch_medial"], p["mt5_head"], p["mt2_head"], p["toe1"], p["toe3"]])
    return np.interp(z_frac, knots, values)


def zone(build, brief: Mapping[str, Any], side: str, h: float = 0.5, keep: dict | None = None) -> H.HandMesh:
    from anatomy.plan.volumes import build_volumes

    TT = H.tables()
    T = TT["foot"]
    sex = H.sex_of(brief)
    dev = H._device()
    origin, R = foot_frame(build, side)
    ids = _bone_ids(build, side)
    ankle_y = float(H._pt(build, "ankle", side)[1])
    lo, n = _box(build, ids, origin, R, h, ankle_y)
    grid = H.FrameGrid(lo, n, h, dev, origin, R)
    numbers: dict[str, float] = {"voxels_m": float(np.prod(n)) / 1e6, "ankle_y_mm": ankle_y}
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    bones = C.bone_field(grid, {i: nodes[i] for i in ids})
    digits = H.digits_of(build, side, grid, "toe")
    numbers["ankle_bone_breadth_mm"] = float(np.ptp(torch.nonzero((bones[:, int(round((ankle_y - float(grid.lo[1])) / grid.h)), :] < 0).any(dim=1)).cpu().numpy())) * grid.h
    inside = (bones < 0) | H.packed_inside(grid, build, brief, side, ("feet",), ids, nodes, numbers)
    H.digit_sleeves(grid, nodes, digits, inside, T["soft_mm"]["toe_lateral"], float(T["soft_mm"]["toe_plantar_extra"]))

    # the foot's body: each bone swept down by its plantar tissue (the heel's pad, the sole's muscles and fascia, the ball's pad) and up by the
    # thin dorsal layer; the sweep along the grid's y axis is a shift of the bone field
    soft = T["soft_mm"]
    swept = {"calcaneus": float(T["heel_pad_mm"]["value"][0]), "metatarsal": float(soft["metatarsal_plantar"]), "tarsal": float(soft["tarsal_plantar"])}
    dorsal = float(soft["dorsal"])
    for group, depth in swept.items():
        names = {"calcaneus": ("calcaneus",), "metatarsal": tuple(f"metatarsal{k}" for k in range(1, 6)), "tarsal": tuple(x for x in TARSALS if x != "calcaneus")}[group]
        field = C.bone_field(grid, {i: nodes[i] for i in ids if i[: -len(side) - 1] in names})
        for shift in np.linspace(-dorsal, depth, int((depth + dorsal) / grid.h / 2) + 1):
            k = int(round(abs(float(shift)) / grid.h))
            moved = field if k == 0 else (torch.nn.functional.pad(field, (0, 0, 0, k), value=1e3)[:, k:, :] if shift > 0 else torch.nn.functional.pad(field, (0, 0, k, 0), value=1e3)[:, :-k, :])
            inside |= moved < float(soft["sweep_radius"])

    # the ball's width: the first and fifth metatarsal heads' pad stands out to each side of the bones
    heads = {k: grid.to_local(H._pt(build, f"metatarsal{k}.mt{k}_head", side)) for k in (1, 5)}
    out = 1.0 if heads[5][0] > heads[1][0] else -1.0
    for k, sign in ((5, out), (1, -out)):
        bid = f"metatarsal{k}_{side}"
        field = C.bone_field(grid, {bid: nodes[bid]})
        for shift in np.linspace(0.0, float(soft["ball_side"]), 5):
            j = int(round(float(shift) / grid.h))
            moved = field if j == 0 else (torch.nn.functional.pad(field, (0, 0, 0, 0, 0, j), value=1e3)[j:] if sign < 0 else torch.nn.functional.pad(field, (0, 0, 0, 0, j, 0), value=1e3)[:-j])
            inside |= moved < float(soft["sweep_radius"])
    # the shank: tibia and fibula grown by the tendons and muscle around them, thicker up the leg
    ys = torch.arange(grid.n[1], dtype=torch.float32, device=dev) * grid.h + float(grid.lo[1])
    for bid in ids:
        if bid.startswith(("tibia", "fibula")):
            got = C.sampled(grid, nodes[bid], 20.0)
            if got is not None:
                s_, v = got
                reach = 1.5 + 4.0 * ((ys[s_[1]] - ankle_y) / SHANK_MM).clamp(0.0, 1.0)
                inside[s_] |= v < reach[None, :, None]

    # the webs between the toes: thin slabs in the floor's plane from the toes' roots a third of the way along the proximal phalanges
    reach = float(T["web"]["reach_over_proximal_phalanx"])
    yc = float(np.mean([d["joints"][0][1] for d in digits[1:]]))
    for d1, d2 in zip(digits[:-1], digits[1:]):
        quad = np.array([d1["joints"][0][[0, 2]], d1["joints"][0][[0, 2]] + reach * (d1["joints"][1][[0, 2]] - d1["joints"][0][[0, 2]]),
                         d2["joints"][0][[0, 2]] + reach * (d2["joints"][1][[0, 2]] - d2["joints"][0][[0, 2]]), d2["joints"][0][[0, 2]]])
        H.add_slab(grid, inside, quad, yc, float(T["web"]["half_thickness_mm"]), axes=(0, 2, 1))

    vols = build_volumes(build.plan, build.res, build.skel, F.Union([nodes[i] for i in ids]), torch.float32, generators=("fold", "capsule", "ellipsoid"))
    for v in vols.values():
        if v.id.endswith(f"_{side}") and v.id.startswith("pulp_toe"):
            got = C.sampled(grid, v.node, 3.0)
            if got is not None:
                inside[got[0]] |= got[1] < 0

    # the weight on it: under every column of tissue the loaded pad lies down to the floor (as far as its thickness reaches): the sole's
    # height is the underside less the pad, never below the fascia's own floor level, so the heel, the lateral border and the ball come
    # down to the floor and the arch, whose underside is out of the pad's reach, stays up, all on one smooth surface
    zs = torch.arange(grid.n[2], dtype=torch.float32, device=dev) * grid.h + float(grid.lo[2])
    foot_z0 = float(grid.to_local(H._pt(build, "calcaneus.heel_posterior", side))[2])
    toe_z1 = max(float(d["joints"][-1][2]) for d in digits)
    z_frac = ((zs - foot_z0) / max(toe_z1 - foot_z0, 1.0)).clamp(0.0, 1.0).cpu().numpy()
    reach = torch.as_tensor(load_reach(z_frac, T), dtype=torch.float32, device=dev)
    top_j = int(np.ceil((0.8 * ankle_y - float(grid.lo[1])) / grid.h))
    column = inside[:, :top_j, :]
    present = column.any(dim=1)
    # tunnels through the foot (between the metatarsals, under the arch's bones) are tissue too: close the footprint, and fill each new
    # column from the sole to the height of its neighbours' tops
    cells = max(1, int(round(14.0 / grid.h)))
    grown = torch.nn.functional.max_pool2d(present.float()[None, None], 2 * cells + 1, 1, cells)
    closed_map = (-torch.nn.functional.max_pool2d(-grown, 2 * cells + 1, 1, cells))[0, 0] > 0.5
    new = closed_map & ~present & (torch.as_tensor(z_frac, device=dev) < 0.78)[None, :]      # never between the toes
    top = torch.where(present, (top_j - 1 - column.flip(1).float().argmax(dim=1)).float() * grid.h + float(grid.lo[1]), torch.zeros_like(present, dtype=torch.float32))
    top = masked_blur(top, present.float(), 4.0 / grid.h)
    under = torch.where(present, column.float().argmax(dim=1).float() * grid.h + float(grid.lo[1]), torch.zeros_like(present, dtype=torch.float32))
    under = masked_blur(under, present.float(), 8.0 / grid.h)
    present_all = present | new
    sole = torch.clamp(under - reach[None, :] - FLOOR_FILL_MM, min=FLOOR_FILL_MM)
    sole = masked_blur(sole, present_all.float(), 6.0 / grid.h)          # the sole is one smooth surface: no plateau with an edge of its own
    jj = torch.arange(grid.n[1], device=dev, dtype=torch.float32)[None, :, None] * grid.h + float(grid.lo[1])
    inside |= (present_all[:, None, :] & (jj >= sole[:, None, :]) & (jj < under[:, None, :] + 0.5 * grid.h))
    inside |= (new[:, None, :] & (jj >= sole[:, None, :]) & (jj <= top[:, None, :]))
    present = present_all
    numbers["floor_contact_cm2"] = float((present & (sole <= FLOOR_FILL_MM + 0.01)).sum()) * grid.h ** 2 / 100.0

    # the toes touch, they do not fuse: nothing is closed between them
    closed = C.closed_envelope(grid, inside, 3.0)
    toe_zone = (torch.as_tensor(z_frac, device=dev) > 0.72)[None, None, :]
    # the tarsals and metatarsals are one soft mass (muscle, tendons, fascia, fat between and over them): a wide closing there, so they do not read singly
    mid_zone = ((torch.as_tensor(z_frac, device=dev) > 0.10) & (torch.as_tensor(z_frac, device=dev) < 0.72))[None, None, :]
    closed = torch.where(mid_zone, C.closed_envelope(grid, inside, 7.0), closed)
    # the ankle's skin bridges from the Achilles tendon to the malleoli: above the heel nothing stands apart with air behind it
    above_heel = (torch.arange(grid.n[1], dtype=torch.float32, device=dev) * grid.h + float(grid.lo[1]) > 40.0)[None, :, None]
    closed = torch.where(above_heel, C.closed_envelope(grid, inside, 14.0), closed)
    closed = torch.where(toe_zone, inside, closed)
    E = C.signed_distance(grid, closed, 1.2 / h)
    numbers["closed_cm3"] = float((E < 0).sum()) * h ** 3 / 1e3
    Vl, Fc = Z.mesh_of(E, grid)
    Vf = S.faired(Vl, Fc, 2.2)
    if keep is not None:
        keep.update(raw=(grid.to_world(Vl), Fc), fascia=(grid.to_world(Vf), Fc))
    N = S.smooth_normals(Vf, Fc, 3.0)
    t, sk, region = soft_tissue(Vf, N, digits, T, sex, float(brief["bodyfat"]), foot_z0, toe_z1)
    ops = S.cot_operators(Vf, Fc)
    t, sk = H.smoothed_thickness(t, sk, ops)
    t = t * (1.0 - H.membrane(E, grid, Vf, N)) * H.over_bone(bones, grid, Vf)
    mech = S.Mechanics(t_floor=2.0, tension=0.02, mu_fat=6e-3, contact_rounds=0)
    r = S.solve_skin(S.Layer(Vf, Fc, N, t, sk), mech, operators=ops)
    numbers.update(r.numbers)
    X = r.vertices.copy()
    X, detail = toe_nails(X, Fc, digits, T, sex, numbers)
    detail.update(region)
    # pressed on the floor
    floor = X[:, 1] < 0.0
    numbers["floor_pressed_mm_max"] = float(-X[:, 1].min())
    X[floor, 1] = 0.0
    W = grid.to_world(X)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = grid.R, grid.origin
    return H.HandMesh(f"foot_{side}", W.min(0), W.max(0), W, Fc, BLEND_MM, numbers, detail, M, digits)


def masked_blur(value: torch.Tensor, mask: torch.Tensor, sigma_cells: float) -> torch.Tensor:
    """A Gaussian blur of a 2D map over only the cells the mask holds (cells outside take their neighbours' mean)."""
    r = max(1, int(3 * sigma_cells))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=value.device)
    k = torch.exp(-0.5 * (x / max(sigma_cells, 1e-3)) ** 2)
    k = (k / k.sum())

    def blur(a: torch.Tensor) -> torch.Tensor:
        a = a[None, None]
        a = torch.nn.functional.conv2d(torch.nn.functional.pad(a, (0, 0, r, r), mode="replicate"), k.reshape(1, 1, -1, 1))
        return torch.nn.functional.conv2d(torch.nn.functional.pad(a, (r, r, 0, 0), mode="replicate"), k.reshape(1, 1, 1, -1))[0, 0]

    return blur(value * mask) / blur(mask).clamp_min(1e-4)


def soft_tissue(V: np.ndarray, N: np.ndarray, digits: list[dict[str, Any]], T: Mapping[str, Any], sex: str, bodyfat: float, z0: float, z1: float):
    """Per vertex the fat over the fascia and the skin (mm): the sole carries the pads' own volume and the plantar skin map; the dorsum a
    thin layer (the plan's foot dorsum row, scaled by the body's fat), skin 1.17 / 1.34 mm."""
    g = float(np.clip(bodyfat / (28.0 if sex == "F" else 16.0), 0.6, 1.5))
    plantar = H.smooth(-N[:, 1], 0.15, 0.6)
    frac = np.clip((V[:, 2] - z0) / max(z1 - z0, 1.0), 0.0, 1.0)
    dorsal_fat = (2.5 if sex == "F" else 2.0) * g
    near = np.full(len(V), 1e9)
    for d in digits:
        near = np.minimum(near, H.polyline_distance(V, d["joints"]))
    digit = (1.0 - H.smooth(near, 7.0, 11.0)) * H.smooth(V[:, 2], float(np.mean([d["joints"][0][2] for d in digits])) - 4.0, float(np.mean([d["joints"][0][2] for d in digits])))
    fat = np.where(plantar > 0.5, 1.2 * g, dorsal_fat) * (1 - digit) + (0.8 + 0.6 * plantar) * digit
    dorsal_skin = float(T["dorsal_skin_mm"][sex])
    skin = dorsal_skin * (1 - plantar) + plantar_skin(frac, T) * plantar
    return fat, skin, {"digit": digit, "plantar": plantar}


def toe_nails(X: np.ndarray, Fc: np.ndarray, digits: list[dict[str, Any]], T: Mapping[str, Any], sex: str, numbers: dict[str, float]):
    """Toenails on the solved skin: the plate sized from the toe's own width (0.78 of it), thicker than a finger's."""
    N = S.smooth_normals(X, Fc, 1.0)
    lift = np.zeros(len(X))
    weight = np.zeros(len(X))
    nail = T["nail"]
    who = H.digit_coordinates(X, digits)
    for d in digits:
        a, b = d["joints"][-2], d["joints"][-1]
        axis = H._unit(b - a)
        lateral = H._unit(np.cross(axis, d["palmar"]))
        rel = X - a
        total = float(sum(np.linalg.norm(q - p) for p, q in zip(d["joints"][:-1], d["joints"][1:])))
        here = (who["digit"] == d["k"] - 1) & (np.abs(who["u"] - (total - 8.0)) < 1.5)
        if not here.any():
            continue
        toe_width = float(np.ptp(rel[here] @ lateral))
        width = 0.78 * toe_width
        length = width * (0.95 if d["k"] == 1 else 0.85)
        g = H.nail_unit(X, d, length, width, float(nail["thickness_mm"]), float(nail["free_edge_mm"]))
        if g is None:
            continue
        dl, w = H.nail_displacement(X, N, g, H.tables()["hand"]["nail"]["fold_groove_mm"])
        lift += dl
        weight = np.maximum(weight, w)
        numbers[f"toe{d['k']}_nail_width_mm"], numbers[f"toe{d['k']}_nail_length_mm"] = width, length
    return X + N * lift[:, None], {"nail": weight}



def measures(mesh: H.HandMesh, brief: Mapping[str, Any]) -> dict[str, tuple[float, float, float]]:
    """The finished foot against ANSUR II for this sex and stature: {name: (value, expected mean, expected sd)}."""
    T = H.tables()["foot"]["ansur"]
    sex = H.sex_of(brief)
    stature = float(brief["stature_mm"])
    P = H.local_of(mesh)
    foot_part = P[:, 1] < 70.0
    z0, z1 = float(P[foot_part][:, 2].min()), float(P[foot_part][:, 2].max())
    length = z1 - z0
    out: dict[str, tuple[float, float, float]] = {}
    mean_ratio, sd_ratio = T["length_over_stature"][sex]
    out["foot_length_mm"] = (length, mean_ratio * stature, sd_ratio * stature)
    # breadth: the widest the forefoot gets between the ball's start and the toes' roots, toes left out
    widths = []
    for f in np.linspace(0.55, 0.75, 9):
        slab = foot_part & (np.abs(P[:, 2] - (z0 + f * length)) < 1.0) & (P[:, 1] < 40.0)
        if slab.sum() > 10:
            widths.append(float(np.ptp(P[slab][:, 0])))
    breadth = max(widths)
    r_mean, r_sd = T["breadth_over_length"][sex]
    out["foot_breadth_over_length"] = (breadth / length, r_mean, r_sd)
    # the heel: its widest between a twentieth and a fifth of the foot's length in
    heel = []
    for f in np.linspace(0.06, 0.2, 8):
        slab = foot_part & (np.abs(P[:, 2] - (z0 + f * length)) < 1.0) & (P[:, 1] < 45.0)
        if slab.sum() > 10:
            heel.append(float(np.ptp(P[slab][:, 0])))
    out["heel_breadth_mm"] = (max(heel), *T["heel_breadth_mm"][sex])
    # the ankle's width where the malleoli stand (a third of the way up the box's shank)
    ankle_y = float(mesh.numbers.get("ankle_y_mm", 70.0))
    slab = np.abs(P[:, 1] - ankle_y) < 1.5
    out["bimalleolar_breadth_mm"] = (float(np.ptp(P[slab][:, 0])), *T["bimalleolar_breadth_mm"][sex])
    return out
