"""The hand zone (docs/peak-human.md section 4.4): the skin of one hand and the wrist's forearm, grown at its own resolution from the
bones, the packed muscles of the hand and forearm, the digits' soft tissue, the pads and the web folds, then the nails, the creases and
the knuckle skin. No template: every length is the body's own bone, every soft-tissue size a row of `plans/human/tables/hand_foot.json`.

The zone is built in the hand's own frame (origin the wrist joint, y distal along the third ray, z palmar, x = y cross z) on a grid
turned to it, so the box holds the hand and not the air around a tilted one; the mesh leaves in world millimetres.

    bones -> muscles packed in the box -> digit sleeves + pads + webs -> closing -> fascia (thin-plate fairing) -> skin equilibrium
    (fat by region, flexion creases as tethers) -> nails, creases and knuckle wrinkles as displacement of the skin

`zone(build, brief, side, h)` is the entry; `measures(...)` reads the finished mesh against the tables.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from anatomy.human import core as C, surface as S, zones as Z
from anatomy.plan import field as F
from anatomy.plan.body import named_point

TABLES = Path(__file__).resolve().parents[1] / "plans" / "human" / "tables" / "hand_foot.json"
CARPALS = ("scaphoid", "lunate", "triquetrum", "pisiform", "trapezium", "trapezoid", "capitate", "hamate")
FOREARM_MM = 60.0       # how far up the forearm the zone reaches (it leaves through that face)
BLEND_MM = 24.0


@lru_cache(maxsize=1)
def tables() -> dict[str, Any]:
    return json.loads(TABLES.read_text())


def sex_of(brief: Mapping[str, Any]) -> str:
    return "F" if str(brief["sex"]).lower().startswith("f") else "M"


@dataclass
class HandMesh(Z.ZoneMesh):
    """The zone, with the per-vertex weights its detail was laid by (nails, creases, knuckle skin: 0-1) for the look stage."""
    detail: dict[str, np.ndarray] = field(default_factory=dict)
    frame: np.ndarray | None = None      # (4, 4) local to world
    digits: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FrameGrid(C.Grid):
    """A grid in a turned frame: `lo` and `n` are in the frame's millimetres, `points` answer in world millimetres, so the generator's
    fields (which are in the world) sample on it unchanged."""
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    R: np.ndarray = field(default_factory=lambda: np.eye(3))   # columns: the frame's axes in the world

    def to_world(self, local: np.ndarray) -> np.ndarray:
        return self.origin + np.asarray(local, float) @ self.R.T

    def to_local(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, float) - self.origin) @ self.R

    def box(self, node: F.Node, pad: float):
        lo, hi = (F._vec(x).numpy() for x in node.bounds())
        corners = np.array(list(itertools.product(*zip(lo - pad, hi + pad))))
        local = self.to_local(corners)
        i0 = np.maximum(np.floor((local.min(0) - self.lo) / self.h).astype(int), 0)
        i1 = np.minimum(np.ceil((local.max(0) - self.lo) / self.h).astype(int) + 1, np.array(self.n))
        if np.any(i1 <= i0):
            return None
        return slice(i0[0], i1[0]), slice(i0[1], i1[1]), slice(i0[2], i1[2])

    def points(self, s) -> torch.Tensor:
        axes = [torch.arange(q.start, q.stop, dtype=torch.float32, device=self.device) * self.h + float(self.lo[k]) for k, q in enumerate(s)]
        local = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        R = torch.as_tensor(self.R, dtype=torch.float32, device=self.device)
        return local @ R.T + torch.as_tensor(self.origin, dtype=torch.float32, device=self.device)

    def coarser(self, factor: int) -> "FrameGrid":
        return FrameGrid(self.lo, tuple(int(np.ceil(n / factor)) + 1 for n in self.n), self.h * factor, self.device, self.origin, self.R)


def _pt(build, name: str, side: str) -> np.ndarray:
    return named_point(build.skel, name, side).detach().cpu().numpy().astype(np.float64)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def hand_frame(build, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(origin, R): the wrist joint, and the axes (columns) x across the hand, y distal (wrist to the third metacarpal head), z palmar."""
    wrist, m3, knuckle = _pt(build, "wrist", side), _pt(build, "mcp3", side), _pt(build, "metacarpal3.knuckle", side)
    y = _unit(m3 - wrist)
    z = m3 - knuckle
    z = _unit(z - y * float(z @ y))
    return wrist, np.stack([np.cross(y, z), y, z], axis=1)


def digits_of(build, side: str, grid: "FrameGrid", kind: str = "finger") -> list[dict[str, Any]]:
    """Each digit's joint line in the zone's frame: `joints` (base joint, the interphalangeal joints, the bone's tip), `palmar` (the unit
    direction its pad faces, from the nail bed's landmark: a thumb's differs from a finger's by a quarter turn; a toe's is the sole's), the
    bones' ids. `kind` is "finger" or "toe"."""
    out = []
    for k in range(1, 6):
        if kind == "finger":
            names = ["mcp1", "ip1"] if k == 1 else [f"mcp{k}", f"pip{k}", f"dip{k}"]
            tip_name, nail_name, stem = f"finger{k}_distal.tip", f"finger{k}_distal.nail_bed", "finger"
            segs = ["proximal"] + ([] if k == 1 else ["middle"]) + ["distal"]
        else:
            names = ["mtp1", "ip_toe1"] if k == 1 else [f"mtp{k}", f"pip_toe{k}", f"dip_toe{k}"]
            tip_name, nail_name, stem = f"toe{k}_distal.toe{k}_tip", f"toe{k}_distal.nail_bed", "toe"
            segs = ["proximal"] + ([] if k == 1 else ["middle"]) + ["distal"]
        joints = [grid.to_local(_pt(build, n, side)) for n in names]
        tip = grid.to_local(_pt(build, tip_name, side))
        nail = grid.to_local(_pt(build, nail_name, side))
        joints.append(tip)
        axis = _unit(tip - joints[-2])
        dorsal = (nail - joints[-2]) - axis * float((nail - joints[-2]) @ axis)
        palmar = -_unit(dorsal) if np.linalg.norm(dorsal) > 0.3 else np.array([0.0, 0.0, 1.0])
        out.append({"k": k, "joints": np.array(joints), "palmar": palmar, "bones": [f"{stem}{k}_{p}_{side}" for p in segs]})
    return out


def polyline_distance(P: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Per point the distance to a polyline."""
    best = np.full(len(P), 1e9)
    for a, b in zip(line[:-1], line[1:]):
        ab = b - a
        u = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(P - (a + u[:, None] * ab), axis=1))
    return best


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _bone_nodes(build, side: str, names: Sequence[str]) -> dict[str, F.Node]:
    return {q.id: q.node for q in build.tissue if q.layer == "bone" and q.id.endswith(f"_{side}") and q.id[: -len(side) - 1] in names}


def _hand_bone_ids(build, side: str) -> list[str]:
    keys = ("finger", "metacarpal", *CARPALS, "radius", "ulna")
    return [q.id for q in build.tissue if q.layer == "bone" and q.id.endswith(f"_{side}") and any(k in q.id for k in keys)]


def tight_box(nodes: Mapping[str, F.Node], ids: Sequence[str], origin: np.ndarray, R: np.ndarray, lo: np.ndarray, hi: np.ndarray,
              margin_lo: np.ndarray, margin_hi: np.ndarray, h: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    """The zone's box in its frame: the extent of the bones themselves (read on a 2 mm grid of the generous box `lo`..`hi`, whose corners
    are only the nodes' loose bounds) plus the margins, on the zone's resolution."""
    lo, hi = np.floor(lo / 2.0) * 2.0, np.ceil(hi / 2.0) * 2.0
    coarse = FrameGrid(lo, tuple((np.ceil((hi - lo) / 2.0) + 1).astype(int).tolist()), 2.0, _device(), origin, R)
    solid = C.bone_field(coarse, {i: nodes[i] for i in ids}) < 0
    idx = torch.nonzero(solid).cpu().numpy()
    a, b = lo + idx.min(0) * 2.0 - margin_lo, lo + (idx.max(0) + 1) * 2.0 + margin_hi
    a = np.floor(a / h) * h
    return a, tuple((np.ceil((b - a) / h) + 1).astype(int).tolist())


def _box(build, side: str, ids: Sequence[str], origin: np.ndarray, R: np.ndarray, h: float, forearm_mm: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for i in ids:
        if i.startswith(("radius", "ulna")):
            continue
        a, b = (F._vec(x).numpy() for x in nodes[i].bounds())
        local = (np.array(list(itertools.product(*zip(a, b)))) - origin) @ R
        lo, hi = np.minimum(lo, local.min(0)), np.maximum(hi, local.max(0))
    lo[1] = -forearm_mm
    got_lo, n = tight_box(nodes, ids, origin, R, lo, hi, np.array([14.0, 0.0, 22.0]), np.array([14.0, 12.0, 22.0]), h)
    got_lo[1] = np.floor(-forearm_mm / h) * h
    top = got_lo + (np.array(n) - 1) * h
    return got_lo, tuple((np.ceil((top - got_lo) / h) + 1).astype(int).tolist())


def _upsampled_negative(value: torch.Tensor, n: tuple[int, int, int]) -> torch.Tensor:
    """A coarse signed field on the fine grid (trilinear), negative inside."""
    up = torch.nn.functional.interpolate(value[None, None], size=n, mode="trilinear", align_corners=True)[0, 0]
    return up


def _share_in_box(grid: FrameGrid, m: Any) -> float:
    """The share of a muscle's own shape (at no growth) that lies inside the box: a forearm muscle is packed to that share of its volume,
    never to the whole of it."""
    lo, hi = (F._vec(x).numpy() for x in m.node.bounds())
    h = 2.5
    n = tuple((np.ceil((hi - lo) / h) + 1).astype(int).tolist())
    whole = C.Grid(np.floor(lo / h) * h, n, h, grid.device)
    got = C.sampled(whole, m.node, 0.0)
    if got is None:
        return 1.0
    total = float((got[1] < 0).sum()) * h ** 3
    c = grid.coarser(max(1, int(round(h / grid.h))))
    inside = C.sampled(c, m.node, 0.0)
    if inside is None or total <= 0:
        return 1.0
    return float(np.clip(float((inside[1] < 0).sum()) * c.h ** 3 / total, 0.05, 1.0))


def add_capsule(grid: FrameGrid, inside: torch.Tensor, a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> None:
    """Adds a tapered capsule between two points of the grid's frame (radii in mm) to `inside`."""
    dev = grid.device
    r = max(ra, rb) + grid.h
    i0 = np.maximum(np.floor((np.minimum(a, b) - r - grid.lo) / grid.h).astype(int), 0)
    i1 = np.minimum(np.ceil((np.maximum(a, b) + r - grid.lo) / grid.h).astype(int) + 1, np.array(grid.n))
    s = tuple(slice(int(i0[k]), int(i1[k])) for k in range(3))
    axes = [torch.arange(q.start, q.stop, dtype=torch.float32, device=dev) * grid.h + float(grid.lo[k]) for k, q in enumerate(s)]
    P = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    A, B = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (a, b))
    ab = B - A
    u = (((P - A) * ab).sum(-1) / (ab * ab).sum()).clamp(0.0, 1.0)
    inside[s] |= (P - (A + u[..., None] * ab)).norm(dim=-1) < (ra + (rb - ra) * u)


class Lap:
    """Seconds since the last call, by step name (the zone reports where its time goes in `numbers`)."""

    def __init__(self) -> None:
        self.t = time.perf_counter()

    def __call__(self, numbers: dict[str, float], name: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        numbers[f"s_{name}"] = round(now - self.t, 2)
        self.t = now


def add_slab(grid: FrameGrid, inside: torch.Tensor, quad: np.ndarray, centre: float, half_mm: float, axes: tuple[int, int, int] = (0, 1, 2)) -> None:
    """Adds a flat slab to `inside`: the convex quadrilateral `quad` (coordinates on the frame's axes `axes[0]`, `axes[1]`, in order)
    extruded `half_mm` each side of `centre` along `axes[2]`."""
    dev = grid.device
    u, v, w = axes
    lo = np.array([grid.lo[u], grid.lo[v]])
    i0 = np.maximum(np.floor((quad.min(0) - lo) / grid.h).astype(int), 0)
    i1 = np.minimum(np.ceil((quad.max(0) - lo) / grid.h).astype(int) + 1, np.array([grid.n[u], grid.n[v]]))
    k0, k1 = int(max(np.floor((centre - half_mm - grid.lo[w]) / grid.h), 0)), int(min(np.ceil((centre + half_mm - grid.lo[w]) / grid.h) + 1, grid.n[w]))
    xs = torch.arange(int(i0[0]), int(i1[0]), dtype=torch.float32, device=dev) * grid.h + float(lo[0])
    ys = torch.arange(int(i0[1]), int(i1[1]), dtype=torch.float32, device=dev) * grid.h + float(lo[1])
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    ok = torch.ones_like(X, dtype=torch.bool)
    e1, e2 = quad[1] - quad[0], quad[2] - quad[1]
    sign = 1.0 if float(e1[0] * e2[1] - e1[1] * e2[0]) > 0 else -1.0
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        ok &= sign * ((b[0] - a[0]) * (Y - float(a[1])) - (b[1] - a[1]) * (X - float(a[0]))) >= 0
    block = torch.zeros((int(i1[0] - i0[0]), int(i1[1] - i0[1]), k1 - k0), dtype=torch.bool, device=dev)
    block |= ok[:, :, None]
    # back to the frame's axis order
    order = [axes.index(i) for i in range(3)]
    block = block.permute(*order)
    sl = [None, None, None]
    sl[u], sl[v], sl[w] = slice(int(i0[0]), int(i1[0])), slice(int(i0[1]), int(i1[1])), slice(k0, k1)
    inside[tuple(sl)] |= block


def packed_inside(grid: FrameGrid, build, brief: Mapping[str, Any], side: str, groups: Sequence[str], ids: Sequence[str], nodes: Mapping[str, F.Node],
                  numbers: dict[str, float]) -> torch.Tensor:
    """Where the muscles of the groups are once packed to their volumes in the free space between the bones (on a 1 mm grid of the same
    frame; the box's muscles take the share of their volume that lies in it), as a mask on the zone's grid."""
    from anatomy.human import budget as B

    coarse = grid.coarser(max(1, int(round(1.0 / grid.h))))
    muscles = {k: m for k, m in build.muscles.items() if m.group in groups and k.endswith(f"_{side}")}
    volume: dict[str, float] = {}
    for m in build.muscles.values():
        volume[m.group] = volume.get(m.group, 0.0) + float(m.target_volume_mm3) / 1e6
    bud = B.budget(volume, mass_kg=float(brief["mass_kg"]), stature_mm=float(brief["stature_mm"]), bodyfat_pct=float(brief["bodyfat"]))
    targets = {k: float(m.target_volume_mm3) * bud.muscle_scale[m.group] * _share_in_box(coarse, m) for k, m in muscles.items()}
    bone_c = C.bone_field(coarse, {i: nodes[i] for i in ids})
    packed = C.pack(coarse, muscles, targets, bone_c < 0, pad=14.0, iterations=24, taper_mm=6.0)
    numbers.update({f"muscle_{k}": v for k, v in packed.report.numbers.items()})
    value = torch.where(packed.label >= 0, packed.value, torch.full_like(packed.value, 1.0))
    return _upsampled_negative(value, grid.n) < 0


def digit_sleeves(grid: FrameGrid, nodes: Mapping[str, F.Node], digits: list[dict[str, Any]], inside: torch.Tensor, lateral_mm: float | Mapping[str, float], extra_mm: float) -> None:
    """Adds each digit's soft tissue to `inside`: its bones grown by `lateral_mm` (one value, or one per digit by its number), and by
    `extra_mm` more toward the pad's side."""
    Rt = torch.as_tensor(grid.R, dtype=torch.float32, device=grid.device)
    for d in digits:
        pad_world = Rt @ torch.as_tensor(d["palmar"], dtype=torch.float32, device=grid.device)
        for bid in d["bones"]:
            for shift in np.linspace(0.0, extra_mm, 4):
                got = _shifted(grid, nodes[bid], 6.0, pad_world * float(shift))
                if got is not None:
                    inside[got[0]] |= got[1] < (lateral_mm[str(d["k"])] if isinstance(lateral_mm, Mapping) else lateral_mm)


def zone(build, brief: Mapping[str, Any], side: str, h: float = 0.5, keep: dict | None = None) -> HandMesh:
    from anatomy.plan.volumes import build_volumes

    clock = Lap()

    T = tables()["hand"]
    sex = sex_of(brief)
    dev = _device()
    origin, R = hand_frame(build, side)
    ids = _hand_bone_ids(build, side)
    lo, n = _box(build, side, ids, origin, R, h, FOREARM_MM)
    grid = FrameGrid(lo, n, h, dev, origin, R)
    numbers: dict[str, float] = {"voxels_m": float(np.prod(n)) / 1e6}
    nodes = {q.id: q.node for q in build.tissue if q.layer == "bone"}
    bones = C.bone_field(grid, {i: nodes[i] for i in ids})
    digits = digits_of(build, side, grid)

    clock(numbers, "bones")
    inside = (bones < 0) | packed_inside(grid, build, brief, side, ("hands", "forearms"), ids, nodes, numbers)
    clock(numbers, "muscles")
    Rt = torch.as_tensor(grid.R, dtype=torch.float32, device=dev)
    digit_sleeves(grid, nodes, digits, inside, float(T["tissue_mm"]["digit_lateral"]["value"]), float(T["tissue_mm"]["digit_palmar_extra"]["value"]))

    # the palm: the metacarpals and the carpus grown palmar by the palm's depth (flexor tendons, lumbricals, fascia and fat), the forearm's
    # bones by the muscle and tendon around them, thickening up the arm
    ys = torch.arange(grid.n[1], dtype=torch.float32, device=dev) * grid.h + float(grid.lo[1])
    zhat = Rt[:, 2]
    palm = float(T["tissue_mm"]["palm_depth"]["value"])
    palm_ids = [i for i in ids if i[: -len(side) - 1].startswith("metacarpal") and not i.startswith("metacarpal1") or i[: -len(side) - 1] in CARPALS]
    palm_bones = C.bone_field(grid, {i: nodes[i] for i in palm_ids})
    for shift in np.linspace(0.0, palm, int(palm / grid.h / 2) + 1):
        k = int(round(float(shift) / grid.h))
        shifted = palm_bones if k == 0 else torch.nn.functional.pad(palm_bones, (k, 0), value=1e3)[:, :, :-k]
        inside |= shifted < 2.5
    # the thenar and the hypothenar: the first and the fifth metacarpal and the carpal bones under them swept palmar and toward the
    # palm's middle (the short muscles of the thumb and little finger, their fat and fascia)
    mid_x = float(np.mean([d["joints"][0][0] for d in digits[1:]]))
    thenar, hypothenar = float(T["tissue_mm"]["thenar_depth"]["value"]), float(T["tissue_mm"]["hypothenar_depth"]["value"])
    for names, depth, root in ((("metacarpal1", "trapezium", "scaphoid"), thenar, "cmc1"), (("metacarpal5", "hamate", "pisiform", "triquetrum"), hypothenar, "cmc5")):
        c = grid.to_local(_pt(build, root, side))
        way = np.array([np.sign(mid_x - c[0]) * 0.55, 0.1, 0.83])
        way_w = Rt @ torch.as_tensor(way / np.linalg.norm(way), dtype=torch.float32, device=dev)
        for bid in [i for i in ids if i[: -len(side) - 1] in names]:
            for shift in np.linspace(0.0, depth, 5):
                got = _shifted(grid, nodes[bid], 6.0, way_w * float(shift))
                if got is not None:
                    inside[got[0]] |= got[1] < 3.0
    # the webs between the fingers: a thin slab from the MCP row to the middle of the proximal phalanges
    reach = float(T["web"]["reach_over_proximal_phalanx"])
    zc = float(np.mean([d["joints"][0][2] for d in digits[1:]])) + float(T["web"]["palmar_shift_mm"])
    for d1, d2 in zip(digits[1:-1], digits[2:]):
        quad = np.array([d1["joints"][0][:2], d1["joints"][0][:2] + reach * (d1["joints"][1][:2] - d1["joints"][0][:2]),
                         d2["joints"][0][:2] + reach * (d2["joints"][1][:2] - d2["joints"][0][:2]), d2["joints"][0][:2]])
        add_slab(grid, inside, quad, zc, float(T["web"]["half_thickness_mm"]))
    for bid in [i for i in ids if i[: -len(side) - 1] in ("radius", "ulna")]:
        got = C.sampled(grid, nodes[bid], 14.0)
        if got is not None:
            s_, v = got
            reach = 4.0 + 6.0 * ((-ys[s_[1]]) / FOREARM_MM).clamp(0.0, 1.0)
            inside[s_] |= v < reach[None, :, None]
    # the first web: the adductor and the first dorsal interosseous fill the angle between the thumb and the index as a sheet, ruled between
    # the thumb's metacarpal and the index's (rods from points along the one to the matching points along the other)
    thumb_base, thumb_mcp = grid.to_local(_pt(build, "cmc1", side)), digits[0]["joints"][0]
    index_base, index_mcp = grid.to_local(_pt(build, "cmc2", side)), digits[1]["joints"][0]
    for t_ in np.linspace(0.0, 1.0, 9):
        add_capsule(grid, inside, thumb_base + t_ * (thumb_mcp - thumb_base), index_base + t_ * (index_mcp - index_base), 4.5 - 1.5 * t_, 4.5 - 1.5 * t_)
    # the palm's flat: gaps between the metacarpals closed wider than the rest
    y_mcp = float(np.mean([d["joints"][0][1] for d in digits[1:]]))
    region = (ys > -6.0) & (ys < y_mcp)
    wide = C.closed_envelope(grid, inside, 7.0)
    inside |= wide & region[None, :, None]
    # the wrist's tendons run side by side under the fascia and are bridged there
    arm = (ys < 6.0)
    inside |= C.closed_envelope(grid, inside, 6.0) & arm[None, :, None]

    # the pads
    vols = build_volumes(build.plan, build.res, build.skel, F.Union([nodes[i] for i in ids]), torch.float32, generators=("ellipsoid", "capsule"))
    for v in vols.values():
        if v.id.endswith(f"_{side}") and v.id.startswith(("pulp_finger", "pad_thenar", "pad_hypothenar", "pad_palm")):
            got = C.sampled(grid, v.node, 3.0)
            if got is not None:
                inside[got[0]] |= got[1] < 0

    clock(numbers, "tissue")
    closed = C.closed_envelope(grid, inside, 3.0)
    E = C.signed_distance(grid, closed, 1.2 / h)      # the field is smoothed over 1.2 mm whatever the voxel: a voxel's steps never reach the skin
    numbers["closed_cm3"] = float((E < 0).sum()) * h ** 3 / 1e3
    clock(numbers, "closing")
    Vl, Fc = Z.mesh_of(E, grid)
    clock(numbers, "marching")
    Vf = S.faired(Vl, Fc, 2.2)
    clock(numbers, "fairing")
    if keep is not None:
        keep.update(raw=(grid.to_world(Vl), Fc), fascia=(grid.to_world(Vf), Fc))
    N = S.smooth_normals(Vf, Fc, 3.0)
    dig = digit_coordinates(Vf, digits)
    t, sk, region = soft_tissue(Vf, N, digits, dig, T, sex, float(brief["bodyfat"]), y_mcp)
    ops = S.cot_operators(Vf, Fc)
    t, sk = smoothed_thickness(t, sk, ops)
    t = t * (1.0 - membrane(E, grid, Vf, N)) * over_bone(bones, grid, Vf)
    crease = crease_weights(Vf, N, digits, T, y_mcp, dig)
    pinch = 1.0 - 0.7 * crease
    hold = 1.0 + 5.0 * crease
    mech = S.Mechanics(t_floor=2.0, tension=0.02, mu_fat=6e-3, contact_rounds=0)
    clock(numbers, "regions")
    r = S.solve_skin(S.Layer(Vf, Fc, N, t, sk, hold, pinch), mech, operators=ops)
    numbers.update(r.numbers)
    clock(numbers, "skin")
    if keep is not None:
        keep.update(local=(Vf, Fc, N, t, sk, r.vertices))
    Xl, detail = detail_pass(r.vertices, Fc, digits, T, sex, y_mcp, numbers)
    clock(numbers, "detail")
    detail.update(region)
    detail["crease"] = crease
    X = grid.to_world(Xl)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = grid.R, grid.origin
    return HandMesh(f"hand_{side}", X.min(0), X.max(0), X, Fc, BLEND_MM, numbers, detail, M, digits)


def smoothed_thickness(fat: np.ndarray, skin: np.ndarray, ops) -> tuple[np.ndarray, np.ndarray]:
    """The fat and skin thickness with their steps screened out over the surface (2 and 4 mm): the skin's bending stiffness goes with the
    cube of its thickness, and a step in it tears the solve open at the step (spikes at the fingertips)."""
    from anatomy.human import fatfield as FF

    L, A = ops
    return FF.smoothed(fat, L, A, 2.0), FF.smoothed(skin, L, A, 4.0)


def sample_field(E: torch.Tensor, grid: C.Grid, P: np.ndarray) -> np.ndarray:
    """A grid field (trilinear) at points of the grid's frame."""
    dev = E.device
    lo = torch.as_tensor(grid.lo, dtype=torch.float32, device=dev)
    top = torch.tensor(E.shape, dtype=torch.float32, device=dev) - 1
    u = (torch.as_tensor(P, dtype=torch.float32, device=dev) - lo) / grid.h
    out = torch.nn.functional.grid_sample(E[None, None], (u / top * 2 - 1).flip(-1)[None, None, None], align_corners=True, padding_mode="border")[0, 0, 0, 0]
    return out.cpu().numpy().astype(np.float64)


def membrane(E: torch.Tensor, grid: C.Grid, V: np.ndarray, N: np.ndarray) -> np.ndarray:
    """0-1 per vertex: how much of a sheet the tissue is there (a web, the thumb's fold): the field two millimetres inside the surface
    is not inside by more than a millimetre. A sheet takes no fat, the skin lies on it as it is."""
    return smooth(sample_field(E, grid, V - 2.0 * N), -1.2, -0.2)


def over_bone(bones: torch.Tensor, grid: C.Grid, V: np.ndarray, keep: float = 0.45, reach_mm: float = 9.0) -> np.ndarray:
    """The share of the fat that stays over bone: it thins to `keep` where a bone lies right under the fascia (a knuckle, the ulna's head, a
    malleolus, the heel) and is whole 9 mm away, as the body's `fatfield.over_bone` does."""
    d = np.maximum(sample_field(bones, grid, V), 0.0)
    x = np.clip(d / reach_mm, 0.0, 1.0)
    return keep + (1.0 - keep) * x * x * (3.0 - 2.0 * x)


def detail_pass(X: np.ndarray, Fc: np.ndarray, digits: list[dict[str, Any]], T: Mapping[str, Any], sex: str, y_mcp: float,
                numbers: dict[str, float]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The skin's fine geometry on the solved surface: each nail unit and the dorsal knuckle skin, as displacement along the normals."""
    N = S.smooth_normals(X, Fc, 1.0)
    length = float(max(d["joints"][-1][1] for d in digits[2:3]))
    scale = length / float(T["ansur"]["length_mm"][sex][0])
    numbers["hand_length_mm"] = length
    lift = np.zeros(len(X))
    nail_w = np.zeros(len(X))
    for d in digits:
        g = nail_geometry(X, N, d, T, sex, scale)
        if g is None:
            continue
        dl, w = nail_displacement(X, N, g, T["nail"]["fold_groove_mm"])
        lift += dl
        nail_w = np.maximum(nail_w, w)
    wr = wrinkle_displacement(X, N, digits, T)
    lift += wr[0]
    return X + N * lift[:, None], {"nail": nail_w, "wrinkle": wr[1]}


def wrinkle_displacement(X: np.ndarray, N: np.ndarray, digits: list[dict[str, Any]], T: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Dorsal knuckle skin: fine transverse ridges (about 1.7 mm apart, 0.12 mm high) in a band each side of the MCP, PIP and DIP
    centres (the thumb's MCP and IP), where the skin folds when the joint bends; `zone` weights 0-1 are returned for the look stage."""
    half = T["joint_wrinkle_half_mm"]
    dig = digit_coordinates(X, digits)
    zone = np.zeros(len(X))
    lift = np.zeros(len(X))
    for i, d in enumerate(digits):
        j = d["joints"]
        seg = np.concatenate([[0.0], np.cumsum([float(np.linalg.norm(b - a)) for a, b in zip(j[:-1], j[1:])])])
        names = ["mcp", "ip1"] if i == 0 else ["mcp", "pip", "dip"]
        dorsal = smooth(N @ -d["palmar"], 0.2, 0.7)
        lateral = _unit(np.cross(_unit(j[1] - j[0]), d["palmar"]))
        for n_, u0 in zip(names, seg):
            w = np.exp(-0.5 * ((dig["u"] - u0) / (0.55 * float(half[n_]))) ** 2) * (dig["digit"] == i) * dorsal
            phase = 2.0 * np.pi * (dig["u"] - u0) / 1.7 + 1.3 * np.sin(2.0 * np.pi * (X @ lateral) / 8.0)
            lift += 0.12 * w * np.sin(phase)
            zone = np.maximum(zone, w)
    return lift, zone


def smooth(x: np.ndarray, a: float, b: float) -> np.ndarray:
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def soft_tissue(V: np.ndarray, N: np.ndarray, digits: list[dict[str, Any]], dig: Mapping[str, np.ndarray], T: Mapping[str, Any], sex: str, bodyfat: float,
                y_mcp: float):
    """Per vertex, in the frame: the fat over the fascia and the skin's thickness (mm), and the regions they were laid by (weights 0-1:
    `digit` the fingers and thumb, `palmar` the side that faces the palm, `pulp` the fingertip's pad). `dig` is `digit_coordinates`."""
    tm = T["tissue_mm"]
    g = float(np.clip(bodyfat / (28.0 if sex == "F" else 16.0), 0.6, 1.5))
    digit = (1.0 - smooth(dig["r"], 8.5, 13.0)) * smooth(V[:, 1], y_mcp - 2.0, y_mcp + 4.0)
    palmar = smooth(N[:, 2], -0.25, 0.45)
    total = np.array([float(sum(np.linalg.norm(q - p) for p, q in zip(d["joints"][:-1], d["joints"][1:]))) for d in digits])
    last = np.array([float(np.linalg.norm(d["joints"][-1] - d["joints"][-2])) for d in digits])
    who = np.maximum(dig["digit"], 0)
    tip = smooth((dig["u"] - (total[who] - last[who])) / np.maximum(last[who], 1.0), 0.2, 0.9) * (dig["digit"] >= 0)
    dorsum_fat = float(tm["dorsum_fat"][sex][0]) * g
    fat_palm = 3.0 * g
    fat_dig_p, fat_dig_d = 1.4 * g, 0.5
    fat_hand = dorsum_fat * (1 - palmar) + fat_palm * palmar
    fat_dig = fat_dig_d * (1 - palmar) + fat_dig_p * palmar
    fat = fat_hand * (1 - digit) + fat_dig * digit
    skin = float(tm["skin"]["dorsal"]) * (1 - palmar) + float(tm["skin"]["palmar"]) * palmar
    return fat, skin, {"digit": digit, "palmar": palmar, "pulp": tip * palmar}


def _shifted(grid: FrameGrid, node: F.Node, pad: float, shift: torch.Tensor):
    """The node's signed distance on its box, the node moved by `shift` (world mm)."""
    s = grid.box(node, pad + float(shift.norm()))
    if s is None:
        return None
    shape = tuple(q.stop - q.start for q in s)
    with torch.no_grad():
        values = F.evaluate(node, (grid.points(s) - shift).to(F.default_device()), band=pad + 2 * grid.h)
    return s, values.reshape(shape).to(grid.device, dtype=torch.float32)


# ---- the detail laid on the solved skin: tethers, nails, knuckle skin -------------------------------------------------------------

def digit_coordinates(V: np.ndarray, digits: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Per vertex its digit (index into `digits`, -1 beyond 13 mm of every digit's joint line), the distance `u` along that digit from its
    base joint (mm, along the line's own segments) and the distance `r` to the line."""
    near = np.full(len(V), 1e9)
    who = np.full(len(V), -1)
    along = np.zeros(len(V))
    for i, d in enumerate(digits):
        j = d["joints"]
        best = np.full(len(V), 1e9)
        u_best = np.zeros(len(V))
        base = 0.0
        for a, b in zip(j[:-1], j[1:]):
            ab = b - a
            L = float(np.linalg.norm(ab))
            t = np.clip(((V - a) @ ab) / max(L * L, 1e-9), 0.0, 1.0)
            dist = np.linalg.norm(V - (a + t[:, None] * ab), axis=1)
            closer = dist < best
            best = np.where(closer, dist, best)
            u_best = np.where(closer, base + t * L, u_best)
            base += L
        closer = best < near
        near = np.where(closer, best, near)
        who = np.where(closer, i, who)
        along = np.where(closer, u_best, along)
    who = np.where(near < 13.0, who, -1)
    return {"digit": who, "u": along, "r": near}


def crease_weights(V: np.ndarray, N: np.ndarray, digits: list[dict[str, Any]], T: Mapping[str, Any], y_mcp: float, dig: Mapping[str, np.ndarray] | None = None,
                   sigma_mm: float = 0.9) -> np.ndarray:
    """0-1 per vertex: the flexion creases of the palmar side, at the table's offsets from the joint centres (the creases do not lie over
    the joints): per finger the distal digital crease 7-8 mm proximal to the DIP, the middle one 2-3 mm proximal to the PIP and the
    proximal one 14-20 mm distal to the MCP; across the palm the distal transverse crease 6.8-10.3 mm proximal to the MCP row and the
    proximal one 9.1-22.1 mm; the thenar crease around the thenar eminence."""
    off = T["crease_offset_mm"]
    mid = lambda k: 0.5 * float(sum(off[k]))
    dig = digit_coordinates(V, digits) if dig is None else dig
    palmar = smooth(np.einsum("ij,j->i", N, np.array([0.0, 0.0, 1.0])), 0.1, 0.5)
    w = np.zeros(len(V))
    for i, d in enumerate(digits):
        j = d["joints"]
        seg = [float(np.linalg.norm(b - a)) for a, b in zip(j[:-1], j[1:])]
        base = np.concatenate([[0.0], np.cumsum(seg)])
        ids = dig["digit"] == i
        # the joints along the line: base joint, then the interphalangeal ones (a thumb has one, a finger two)
        if i == 0:
            joints_u = {"proximal": base[0] + mid("proximal_digital_distal_of_mcp"), "distal": base[1] - mid("distal_digital_proximal_of_dip")}
        else:
            joints_u = {"proximal": base[0] + mid("proximal_digital_distal_of_mcp"), "middle": base[1] - mid("middle_digital_proximal_of_pip"),
                        "distal": base[2] - mid("distal_digital_proximal_of_dip")}
        for u0 in joints_u.values():
            w = np.maximum(w, np.where(ids, np.exp(-0.5 * ((dig["u"] - u0) / sigma_mm) ** 2), 0.0) * palmar)
    # across the palm: lines in the palm's plane, each a polyline through the metacarpal heads' row
    fingers = [d for d in digits[1:]]
    row = np.array([d["joints"][0] for d in fingers])               # the MCP row, index to little
    distal = row[:, :2] + np.array([0.0, -mid("distal_palmar_proximal_of_mcp")])
    proximal = row[:, :2] + np.array([0.0, -mid("proximal_palmar_proximal_of_mcp")])
    order = np.argsort(row[:, 0])
    thumb_base = digits[0]["joints"][0][:2]
    lines = [distal[order][-3:] if False else distal[order], proximal[order][: max(2, len(order) - 1)]]
    hand_axis_x = float(row[:, 0].mean())
    thenar = np.array([thumb_base + np.array([2.0, 0.0]), thumb_base + np.array([6.0, -14.0]), np.array([hand_axis_x * 0.4, 14.0]), np.array([hand_axis_x * 0.3, 2.0])])
    for line in lines + [thenar]:
        d2 = polyline_distance(np.c_[V[:, :2], np.zeros(len(V))], np.c_[line, np.zeros(len(line))])
        w = np.maximum(w, np.exp(-0.5 * (d2 / (1.3 * sigma_mm)) ** 2) * palmar * (V[:, 1] < y_mcp))
    return w


def nail_geometry(V: np.ndarray, N: np.ndarray, d: dict[str, Any], T: Mapping[str, Any], sex: str, scale: float) -> dict[str, Any] | None:
    """The nail of one digit in its own coordinates (`u` distal along the digit's last segment from the nail's root, `v` across, `w`
    above the line), or None when the mesh has no dorsal skin there. Sizes are the table's (Shirato's rows for the thumb, index and
    middle finger, the middle's by the table's factors for the ring and little), scaled by this hand's length over the sex's mean."""
    nail = T["nail"]
    k = d["k"]
    row = lambda key: nail[key][sex]
    if k <= 3:
        length, width = row("length_mm")[str(k)][0], row("width_mm")[str(k)][0]
    else:
        f = nail["ring_little_factor"]
        length = row("length_mm")["3"][0] * f["ring_length" if k == 4 else "little_length"]
        width = row("width_mm")["3"][0] * f["ring_width" if k == 4 else "little_width"]
    length, width = length * scale, width * scale
    # thickest on the thumb, falling to the little finger by the table's ratio, the five averaging the table's mean
    ratio = float(nail["thickness_mm"]["thumb_over_little"])
    thickness = float(nail["thickness_mm"]["mean"]) * (1.0 + (ratio - 1.0) * (5 - k) / 4.0) / (1.0 + (ratio - 1.0) / 2.0)
    return nail_unit(V, d, length, width, thickness, float(nail["free_edge_mm"]["mean"]))


def nail_unit(V: np.ndarray, d: dict[str, Any], length: float, width: float, thickness: float, free: float) -> dict[str, Any] | None:
    """A nail's frame on the digit's last segment: its free edge at the skin's distal end along the axis, sizes as given."""
    a, b = d["joints"][-2], d["joints"][-1]
    axis = _unit(b - a)
    dorsal = -d["palmar"]
    lateral = _unit(np.cross(axis, dorsal))
    rel = V - a
    u = rel @ axis
    near = np.linalg.norm(rel - u[:, None] * axis, axis=1) < 9.0
    if not near.any():
        return None
    tip_u = float(np.percentile(u[near], 99.9))
    return {"origin": a, "axis": axis, "dorsal": dorsal, "lateral": lateral, "u_free": tip_u + 0.3, "length": length, "width": width,
            "thickness": thickness, "free": free}


def nail_displacement(V: np.ndarray, N: np.ndarray, g: dict[str, Any], fold: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """(displacement along each vertex's normal in mm, weight 0-1 of the nail unit): the plate stands `thickness` above the nail bed,
    the proximal and lateral folds are grooves around it, and the plate's distal margin is a free edge that stands off the fingertip."""
    rel = V - g["origin"]
    u = rel @ g["axis"] - (g["u_free"] - g["length"])          # from the plate's root
    v = rel @ g["lateral"]
    w = rel @ g["dorsal"]
    facing = smooth(N @ g["dorsal"], 0.35, 0.75)
    half = 0.5 * g["width"]
    # signed distance to the plate's outline: straight sides, a straight distal end, the root an elliptical arc
    root = 0.28 * g["width"]
    side = np.abs(v) - half
    arc = (np.sqrt((np.abs(v) / half) ** 2 + ((root - u) / root) ** 2) - 1.0) * half
    sd = np.where(u < root, np.maximum(side, arc), np.maximum(side, u - g["length"]))
    th = g["thickness"]
    plate = smooth(-sd, -0.25, 0.25)
    groove = np.exp(-0.5 * ((sd - 0.5 * fold["width"]) / (0.45 * fold["width"])) ** 2) * (u < g["length"] - 0.5)
    free = smooth(u, g["length"] - g["free"], g["length"]) * (sd < 0.3)
    lift = th * plate + 0.25 * free * plate - float(fold["depth"]) * groove
    # distant vertices (the finger's far side, other digits) are not the nail's
    near = (np.abs(v) < half + 3.0) & (u > -3.0) & (u < g["length"] + 3.0) & (w > -2.0)
    wt = facing * near
    return lift * wt, np.clip((plate + groove) * wt, 0.0, 1.0)


def boundary_vertices(Fc: np.ndarray) -> np.ndarray:
    """The vertices on open edges (the cut where the zone leaves through the wrist or the ankle)."""
    e = np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]])
    e.sort(axis=1)
    keys, counts = np.unique(e, axis=0, return_counts=True)
    return np.unique(keys[counts == 1])


def distal_rays(V: np.ndarray, Fc: np.ndarray, prominence_mm: float = 12.0, beyond: np.ndarray | None = None) -> int:
    """The number of digits (see `ray_peaks`): the peaks that stand at least `prominence_mm` above their saddle, only those at vertices
    where `beyond` is true when it is given (the foot's, which has bumps of its own on the way: the metatarsal heads)."""
    return int(sum(p >= prominence_mm and (beyond is None or bool(beyond[v])) for p, v in ray_peaks(V, Fc)))


def ray_prominences(V: np.ndarray, Fc: np.ndarray) -> list[float]:
    return [p for p, _ in ray_peaks(V, Fc)]


def ray_peaks(V: np.ndarray, Fc: np.ndarray) -> list[tuple[float, int]]:
    """The digits as a topological fact of the mesh: every local maximum of the geodesic distance from the cut (the wrist's or the ankle's
    open boundary) as (persistence in mm, vertex), the highest first. Persistence is the height a peak stands above the saddle where its
    ridge joins a higher one (the superlevel sets' merge tree, a Reeb graph's leaves): a digit is a tall one, while wrinkles, nails and
    creases are a fraction of a millimetre."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(V)
    e = np.unique(np.sort(np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), axis=1), axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    graph = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    g = dijkstra(graph, directed=False, indices=boundary_vertices(Fc), min_only=True)
    g[~np.isfinite(g)] = -1.0        # pieces the cut does not reach are no digit
    order = np.argsort(-g)
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    parent = np.arange(n)
    top = g.copy()            # the highest point of each component, at its root
    where = np.arange(n)      # and the vertex it is at

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    peaks: list[tuple[float, int]] = []
    nbr_lo = np.minimum(rank[e[:, 0]], rank[e[:, 1]])
    nbr_hi = np.maximum(rank[e[:, 0]], rank[e[:, 1]])
    by_hi: dict[int, list[int]] = {}
    for a, b in zip(nbr_lo, nbr_hi):
        by_hi.setdefault(int(b), []).append(int(a))       # edges join a vertex to the already-swept (higher) ones
    for r in range(n):
        v = int(order[r])
        for a in by_hi.get(r, ()):
            ru, rv = find(int(order[a])), find(v)
            if ru == rv:
                continue
            # the lower peak dies here, at the saddle's height g[v]
            if top[ru] < top[rv]:
                ru, rv = rv, ru
            peaks.append((float(top[rv] - g[v]), int(where[rv])))
            parent[rv] = ru
    root = find(int(order[0]))
    return sorted([(float(g.max()), int(where[root])), *peaks], key=lambda p: -p[0])


def local_of(mesh: Z.ZoneMesh) -> np.ndarray:
    """The mesh's vertices in its own frame (`HandMesh.frame` is local to world)."""
    return (mesh.vertices - mesh.frame[:3, 3]) @ mesh.frame[:3, :3]


def measures(mesh: HandMesh, brief: Mapping[str, Any]) -> dict[str, tuple[float, float, float]]:
    """What the finished hand measures, each against what ANSUR II (and the digit table) say for this sex and stature:
    {name: (value, expected mean, expected sd)}. Nothing here is an input of the zone: the bones set the lengths, the soft tissue the rest."""
    T = tables()["hand"]
    sex = sex_of(brief)
    A = T["ansur"]
    stature = float(brief["stature_mm"])
    P = local_of(mesh)
    digits = mesh.digits
    out: dict[str, tuple[float, float, float]] = {}
    length = float(P[:, 1].max())
    mean_ratio, sd_ratio = A["length_over_stature"][sex]
    out["hand_length_mm"] = (length, mean_ratio * stature, sd_ratio * stature)
    # breadth across the metacarpal heads: the row of the four fingers' MCP joints, the thumb left out
    y_row = float(np.mean([d["joints"][0][1] for d in digits[1:]]))
    slab = np.abs(P[:, 1] - y_row) < 1.5
    far = polyline_distance(P[slab], digits[0]["joints"]) > 16.0
    breadth = float(np.ptp(P[slab][far][:, 0]))
    ratio_mean, ratio_sd = A["breadth_over_length"][sex]
    out["hand_breadth_over_length"] = (breadth / length, ratio_mean, ratio_sd)
    # the distal joint's width of the thumb, index and middle finger against Shirato's rows, scaled by this hand's length
    scale = length / A["length_mm"][sex][0]
    who = digit_coordinates(P, digits)["digit"]
    for k in (1, 2, 3):
        d = digits[k - 1]
        j = d["joints"]
        at, back = j[-2], j[-3]
        axis = _unit(at - back)
        lateral = _unit(np.cross(axis, d["palmar"]))
        rel = P - at
        near = (np.abs(rel @ axis) < 1.0) & (np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1) < 14.0) & (who == k - 1)
        width = float(np.ptp(rel[near] @ lateral))
        want = float(T["digit_joint_breadth_mm"][sex][str(k)]) * scale
        out[f"digit{k}_distal_joint_mm"] = (width, want, 0.1 * want)
    # the index finger against the middle: the joint lines' lengths (the bones set them)
    line = lambda d: float(sum(np.linalg.norm(b - a) for a, b in zip(d["joints"][:-1], d["joints"][1:])))
    ratio = line(digits[1]) / line(digits[2])
    out["index_over_middle_finger"] = (ratio, float(T["finger_length_ratio"][sex]["index"]), 0.03)
    return out
