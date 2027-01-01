"""The adult female genital zone as one continuous skin sheet with carved openings (docs/peak-human.md sections 3, 4.5 and 4.6).

`pelvis_zone.py` assembled solids and the join showed: hard slabs with a drilled slot. Skin is not assembled. Here the zone is the head's method (`face.py`,
`sheet.py`): the body's own skin is the base, and every form of the vulva is a height on it, so no part is ever joined to another.

The chart is cylindrical about a left-right axis through a point in the pelvic outlet: u = x in mm, v = angle * R0 (from the front, round under the
perineum to the coccyx), r = the distance from the axis. Seen from inside the pelvis the skin is single valued in it. The BASE is the body's skin read along
those rays; the mons, the labia majora as two soft crests, the interlabial sulci, the labia minora standing from the vestibule's floor, the clitoral hood
and glans, the fourchette and perineal body, the raphe and the natal cleft are curves the sheet is held to (`Holds`, `place`: a height above the base along
a ray; `crease`: a groove or ridge relative to it) and between them it is taut. Only true openings are cut, as 3D carves on the signed field with a smooth
maximum: the vaginal introitus and the canal behind it (the Luo stations: a collapsed H section, the measured length, ending at the fornix), the urethral
meatus and the anus with its canal. The surface inside a carve is the same one skin. Marching cubes on the final field gives the mesh.

The body's thighs meet a few millimetres either side of the midline here (the crotch is a slot a finger wide), which leaves no room for any form: the
slot is opened to `SLOT_HALF_MM` over the vulva (a bowl shaved into the inner thighs, fading out downward and toward the box's faces), and that opened skin is
the base. Away from the vulva the zone's field is the body's own (smoothed over the skin mesh's facets), so the zone joins the body by `compose.py`'s blend.

`compose.py` reads a zone as a solid, and a skin patch that leaves through six box faces cannot be closed by its fan cap: the mesh is closed on the faces of the
box instead (tissue capped flat one voxel outside the zone's share, where the blend has already ended). `PerineumZone.skin` marks the faces that are skin.

Sources: `plans/human/derived/pelvis_zone.json` for every dimension (mean, SD, range and source per row, drawn by `pelvis_zone.dimensions`). Shapes
between the measured sizes are design values and named constants below: they are what a scan set would replace.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import torch

from anatomy.human import pelvis_zone as PZ
from anatomy.human.gates import edge_counts, require_adult
from anatomy.human.sheet import Sheet, sample
from anatomy.human.zones import ZoneMesh
from anatomy.plan import field as F

R0 = 55.0              # the chart's radius: mm of chart per radian
BOX_X = 90.0           # the box's half width: wide enough that no hip or thigh surface lies beside it, where `compose`'s finer planes would show the body field's own 3 mm lattice
BOX_UP, BOX_DOWN = 45.0, 135.0      # the box above and below the symphysis' lower border
BOX_BACK, BOX_FRONT = 128.0, 57.0   # and behind and in front of it
H0 = 1.0               # the body's field and the base are read at this step
STEP = 0.5             # the sheet's cell
WINDOW_U = 26.0        # the sheet's half width
TAPER_MM = 12.0        # forms fade to the base over this much before the sheet's ends along v
SLOT_HALF_MM = 12.0    # the crotch's slot, half width at the roof: the thighs nearly meet, as the body's own do (calibration)
SLOT_DEPTH_MM = 20.0   # and it fades to nothing this far up the thigh
# the vulva's half widths across the skin at its widest (calibration: the literature gives lengths and widths of the folds, not where they stand on the skin)
X_FLOOR, X_MINUS, X_FOOT, X_EDGE, X_CREST, X_SHOULDER = 1.6, 3.3, 4.7, 6.6, 9.4, 12.0
HOLD = 10.0
BEND, TENSION, GROUND = 1.0, 0.003, 1e-5


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ss(x: Any) -> Any:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smax(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    t = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0)
    return torch.lerp(a, b, t) + k * t * (1.0 - t)


@dataclass
class Chart:
    """(u, v, r) of a point: u the x, v the angle from the front (+z) round down to the back (-z) in mm of chart, r the distance from the axis."""
    center: np.ndarray

    def of(self, p: np.ndarray) -> np.ndarray:
        d = np.asarray(p, float).reshape(-1, 3) - self.center
        return np.stack([np.asarray(p, float).reshape(-1, 3)[:, 0], R0 * np.arctan2(-d[:, 1], d[:, 2]), np.hypot(d[:, 1], d[:, 2])], axis=1)

    def dirs(self, v: Any) -> np.ndarray:
        phi = np.asarray(v, float) / R0
        return np.stack([np.zeros_like(phi), -np.sin(phi), np.cos(phi)], axis=-1)

    def at(self, u: Any, v: Any, r: Any) -> np.ndarray:
        u, v, r = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(r, float))
        return self.center + np.asarray(r)[..., None] * self.dirs(v) + np.stack([u, np.zeros_like(u), np.zeros_like(u)], axis=-1)


class Volume:
    """A scalar field on a regular grid: the body's signed distance in the box."""

    def __init__(self, values: torch.Tensor, lo: np.ndarray, h: float) -> None:
        self.values, self.lo, self.h = values, np.asarray(lo, float), float(h)

    def at(self, points: torch.Tensor) -> torch.Tensor:
        lo = torch.as_tensor(self.lo, dtype=points.dtype, device=points.device)
        top = torch.tensor(self.values.shape, dtype=points.dtype, device=points.device) - 1
        g = ((points.reshape(-1, 3) - lo) / self.h / top * 2 - 1).flip(-1)[None, None, None]
        return torch.nn.functional.grid_sample(self.values[None, None], g, align_corners=True, padding_mode="border")[0, 0, 0, 0].reshape(points.shape[:-1])


def box_of(lm: PZ.Landmarks) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([-BOX_X, lm.sb[1] - BOX_DOWN, lm.sb[2] - BOX_BACK])
    hi = np.array([BOX_X, lm.sb[1] + BOX_UP, lm.sb[2] + BOX_FRONT])
    return lo, hi


def body_field(body: tuple[np.ndarray, np.ndarray], lo: np.ndarray, hi: np.ndarray, h: float) -> Volume:
    """The body's signed distance (mm, negative inside) in the box, lightly smoothed over the skin mesh's own facets."""
    import open3d as o3d
    from scipy import ndimage

    V, Fc = body
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(Fc, np.uint32)))
    axes = [np.arange(lo[k], hi[k] + 0.5 * h, h) for k in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    sd = scene.compute_signed_distance(o3d.core.Tensor(pts)).numpy().reshape(X.shape)
    sd = ndimage.gaussian_filter(sd, 2.0 / h)
    return Volume(torch.as_tensor(sd, dtype=torch.float32, device=_device()), lo, h)


def open_slot(vol: Volume) -> tuple[Volume, np.ndarray]:
    """The body with the crotch's slot opened: a bowl shaved into the inner thighs under the roof, fading out downward and toward the box's faces.
    Returns the opened field and the roof's height along z (the midline's lowest tissue)."""
    from scipy import ndimage

    v = vol.values
    nx, ny, nz = v.shape
    ix0 = int(round(-vol.lo[0] / vol.h))
    col = v[ix0].cpu().numpy()                          # (ny, nz)
    inside = col < 0
    first = np.argmax(inside, axis=0)
    j = np.clip(first, 1, ny - 1)
    k = np.arange(nz)
    f0, f1 = col[j - 1, k], col[j, k]
    y = vol.lo[1] + (j - 1 + f0 / np.where(f0 - f1 == 0, 1e-6, f0 - f1)) * vol.h     # the zero crossing between the two voxels
    y[~inside.any(axis=0)] = vol.lo[1] + (ny - 1) * vol.h
    roof = ndimage.gaussian_filter1d(y, 3.0 / vol.h, mode="nearest")
    dev = v.device
    xs = torch.as_tensor(vol.lo[0] + np.arange(nx) * vol.h, dtype=torch.float32, device=dev)[:, None, None]
    ys = torch.as_tensor(vol.lo[1] + np.arange(ny) * vol.h, dtype=torch.float32, device=dev)[None, :, None]
    zs = vol.lo[2] + np.arange(nz) * vol.h
    along = _ss((zs + 52.0 + 0 * zs) / 26.0) * _ss((78.0 - zs) / 22.0)      # open over the vulva, closed behind the anus and at the mons
    along_t = torch.as_tensor(along, dtype=torch.float32, device=dev)[None, None, :]
    roof_t = torch.as_tensor(roof, dtype=torch.float32, device=dev)[None, None, :]
    depth = roof_t - ys
    s = torch.clamp((SLOT_DEPTH_MM - depth) / (0.5 * SLOT_DEPTH_MM), 0.0, 1.0)
    half = SLOT_HALF_MM * along_t * s * s * (3.0 - 2.0 * s)
    inside = _smax(xs.abs() - half, -depth, 2.5)          # < 0 inside the bowl, below the roof
    from scipy import ndimage as ndi

    cut = ndi.gaussian_filter(_smax(v, -inside, 3.0).cpu().numpy(), 1.5 / vol.h)       # the bowl's wall is not a distance: smoothed, it does not print the voxels
    return Volume(torch.as_tensor(cut, dtype=torch.float32, device=dev), vol.lo, vol.h), roof


def base_chart(vol: Volume, chart: Chart, us: np.ndarray, vs: np.ndarray, t_max: float = 170.0, dt: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """The skin's r along every ray of the chart (nearest crossing from inside to out) and whether the ray meets it squarely (a ray that runs
    along a wall, or never leaves, is no part of the sheet)."""
    dev = vol.values.device
    uu, vv = np.meshgrid(us, vs)
    ts = torch.arange(0.0, t_max, dt, device=dev)
    centre = torch.as_tensor(chart.center, dtype=torch.float32, device=dev)
    out_r = np.full(uu.shape, np.nan)
    ok = np.zeros(uu.shape, bool)
    rows = max(1, int(2_000_000 // len(ts) // uu.shape[1]))
    for a in range(0, uu.shape[0], rows):
        u = torch.as_tensor(uu[a:a + rows], dtype=torch.float32, device=dev)
        d = torch.as_tensor(chart.dirs(vv[a:a + rows]), dtype=torch.float32, device=dev)
        p = centre + ts[None, None, :, None] * d[:, :, None, :]
        p[..., 0] = u[:, :, None]
        f = vol.at(p.reshape(-1, 3)).reshape(p.shape[:-1])
        outside = f > 0
        first = outside.float().argmax(dim=-1)
        hit = outside.any(dim=-1) & (first > 0)
        i1 = first.clamp(min=1)
        f0 = torch.gather(f, -1, (i1 - 1)[..., None])[..., 0]
        f1 = torch.gather(f, -1, i1[..., None])[..., 0]
        t = ts[i1 - 1] + dt * (0.0 - f0) / (f1 - f0)
        # the grazing test: the field's gradient against the ray at the crossing
        q = centre + t[..., None] * d
        q[..., 0] = u
        e = 0.8
        grad = torch.stack([(vol.at(q + torch.tensor([e if k == j else 0.0 for k in range(3)], device=dev)) - vol.at(q - torch.tensor([e if k == j else 0.0 for k in range(3)], device=dev))) for j in range(3)], dim=-1)
        cos = (grad * d).sum(-1) / grad.norm(dim=-1).clamp(min=1e-6)
        out_r[a:a + rows] = t.cpu().numpy()
        ok[a:a + rows] = (hit & (cos > 0.55)).cpu().numpy()
    return out_r, ok


def _fill(r: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The base where the skin was met squarely, lightly smoothed; elsewhere the nearest met value, smoothed more, so the sheet has something taut to lie on."""
    from scipy import ndimage

    idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    filled = r[tuple(idx)]
    num = ndimage.gaussian_filter(np.where(ok, r, 0.0), 2.0)
    den = ndimage.gaussian_filter(ok.astype(float), 2.0)
    smooth = np.where(den > 0.2, num / np.maximum(den, 1e-6), filled)
    return np.where(ok, smooth, ndimage.gaussian_filter(filled, 4.0))


class Midline:
    """The skin's midline on the base: arclength s in mm from the anus, forward (toward the mons) positive, and the chart's v for each s."""

    def __init__(self, chart: Chart, vs: np.ndarray, r_mid: np.ndarray, z_anus: float) -> None:
        P = chart.at(0.0, vs, r_mid)
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        rear = (vs > 85.0 / 180.0 * math.pi * R0) & (vs < 155.0 / 180.0 * math.pi * R0)
        k = int(np.argmin(np.where(rear, np.abs(P[:, 2] - z_anus), 1e9)))
        self.s = -(cum - cum[k])
        self.vs = vs
        self.P = P

    def v_of(self, s: Any) -> np.ndarray:
        return np.interp(s, self.s[::-1], self.vs[::-1])


class Forms:
    """Heights the sheet is held to, gathered before it exists: (x, s along the midline, dr above the base along the ray, weight)."""

    def __init__(self) -> None:
        self.rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

    def curve(self, x: Any, s: Any, dr: Any, weight: float = HOLD, sides: tuple[float, ...] = (1.0, -1.0), spacing: float = 0.5) -> None:
        """A curve (x(s), dr(s)) given at a few s; resampled at `spacing` along s. `sides` mirrors it (x -> side * x)."""
        s = np.asarray(s, float)
        n = max(2, int(math.ceil((s.max() - s.min()) / spacing)) + 1)
        t = np.linspace(s.min(), s.max(), n)
        xs = np.interp(t, s, np.broadcast_to(np.asarray(x, float), s.shape))
        ds = np.interp(t, s, np.broadcast_to(np.asarray(dr, float), s.shape))
        for side in sides:
            self.rows.append((side * xs, t, ds, weight))

    def apply(self, sheet: Sheet, base: np.ndarray, line: Midline) -> None:
        for u, s, dr, w in self.rows:
            v = line.v_of(s)
            sheet.curve(np.column_stack([u, v, sample(base, sheet.lo, sheet.step, u, v) + dr]), w)


def _bump(s: Any, a: float, b: float, edge: float) -> Any:
    return _ss((np.asarray(s, float) - a) / edge) * _ss((b - np.asarray(s, float)) / edge)


def _lens(t: Any, power: float = 0.75) -> Any:
    return np.sin(math.pi * np.clip(t, 0.0, 1.0)) ** power


@dataclass
class Plan:
    """Where everything lies along the midline (s from the anus) and how big it is: the table's measures for one person."""
    d: dict[str, float]
    s_F: float
    s_G: float
    s_M: float
    s_I: float
    s_C: float
    floor: float


def _arc_for_chord(line: Midline, target: float) -> float:
    """The arclength s (forward of the anus) at which the straight distance from the anal verge on the base midline equals `target`: a caliper measure."""
    front = line.s > 0.0
    s, chord = line.s[front][::-1], np.linalg.norm(line.P[front] - line.P[np.argmin(np.abs(line.s))], axis=1)[::-1]
    return float(np.interp(target, chord, s))


def plan_of(d: dict[str, float], line: Midline) -> Plan:
    """Where the landmarks lie along the midline: the table's distances to the fourchette and the clitoris are straight (caliper) distances from the anus,
    the glans to the meatus is along the skin."""
    s_F = _arc_for_chord(line, d["anus_to_fourchette"])
    s_G = _arc_for_chord(line, d["anus_to_clitoris"])
    s_M = s_G - d["glans_to_meatus"]
    s_I = min(s_F + 11.0, s_M - 9.0)
    return Plan(d, s_F, s_G, s_M, s_I, s_G + 0.5 * d["prepuce_length"], -7.5)


def vulva(forms: Forms, p: Plan, rng: np.random.Generator) -> None:
    """The labia majora, the interlabial sulci, the labia minora, the vestibule's floor, the clitoral hood and glans, the fourchette, the perineal body."""
    d = p.d
    s_F, s_G, s_C, fl = p.s_F, p.s_G, p.s_C, p.floor
    j = rng.uniform(-1.0, 1.0, 6)           # this person's small differences in where the folds stand
    x_crest, x_edge = X_CREST + 0.5 * j[0], X_EDGE + 0.4 * j[1]
    # the vestibule's floor: down from the fourchette, level, up to the glans
    sf = np.array([s_F - 4.0, s_F - 1.5, s_F + 1.0, s_F + 5.0, s_F + 10.0, s_G - 14.0, s_G - 6.0, s_G - 2.0])
    df = np.array([0.0, 1.0, 0.0, 0.62 * fl, fl, fl, 0.55 * fl, 0.0])
    forms.curve(0.0, sf, df, HOLD * 1.5, sides=(1.0,))
    forms.curve(X_FLOOR, sf, df, HOLD, sides=(1.0, -1.0))
    # the hymenal ring round the introitus
    th = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    ring_x, ring_s = 2.4 * np.cos(np.r_[th, th[:1]]), p.s_I + 5.0 * np.sin(np.r_[th, th[:1]])
    forms.rows.append((ring_x, ring_s, np.full(17, fl + 2.0), HOLD * 0.5))
    forms.rows.append((0.0 * th[:1], np.array([p.s_I]), np.array([fl - 0.6]), HOLD * 0.5))
    # the labia majora: a lens of fat on each side, from behind the fourchette round to the mons
    sa = s_F - 8.0
    t = np.linspace(0.0, 1.0, 25)
    s = sa + (p.s_C - sa) * t
    L = _lens(t)
    forms.curve(1.0 + (x_edge - 1.0) * L, s, 2.6 * L, HOLD * 1.5)
    forms.curve(1.5 + (x_crest - 1.5) * L, s, 5.8 * L, HOLD)
    forms.curve(3.0 + (X_SHOULDER - 3.0) * L, s, 1.8 * L, HOLD * 0.5)
    # and the groove between a majus and the thigh, where the slot's wall begins
    forms.curve(X_SHOULDER + 1.2 * L, s, -0.4 * L, HOLD * 0.5)
    # the labia minora: fins standing from the floor, each as long and wide as its own measure, with a little ruffle on the free edge
    for side, tag, k in ((1.0, "L", 2), (-1.0, "R", 4)):
        length = d["labia_minora_length"] + side * 0.5 * d["labia_minora_length_asym"]
        width = d["labia_minora_width"] + side * 0.5 * d["labia_minora_width_asym"]
        b = s_G + 0.25 * d["prepuce_length"]            # the fins run up the sides of the glans into the hood; the free edge's ruffle makes it a little longer than its run
        a = max(b - length, s_F - 3.0)
        tm = np.linspace(0.0, 1.0, 41)
        sm = a + (b - a) * tm
        stand = np.clip(0.4 * width + 0.8 * j[k], 4.0, 7.5) * _bump(tm, 0.0, 1.0, 0.35) ** 0.9 * (0.55 + 0.45 * _ss(tm / 0.4)) * (1.0 - 0.22 * _ss((tm - 0.55) / 0.45))
        ruffle = 0.9 * np.sin(2.0 * math.pi * sm / (7.5 + 3.0 * j[k + 1]) + 3.0 * j[k]) * _bump(tm, 0.0, 1.0, 0.3)
        wander = 0.5 * np.sin(2.0 * math.pi * tm * 1.3 + 2.0 * j[k]) * _bump(tm, 0.0, 1.0, 0.3)
        floor_at = np.interp(sm, sf, df)
        forms.curve(X_FLOOR, sm, floor_at, HOLD, sides=(side,))
        forms.curve(X_MINUS + wander, sm, floor_at + stand + ruffle, HOLD * 2.0, sides=(side,))
        forms.curve(X_FOOT + wander, sm, floor_at + 0.4 * stand, HOLD * 1.2, sides=(side,))
    # the clitoral glans just under its hood, and the hood: a small ridge joining the minora at the front
    gl, gw = d["glans_length"], d["glans_width"]
    sg = np.linspace(s_G - 0.5 * gl - 1.0, s_G + 0.5 * gl - 1.0, 7)
    forms.curve(0.0, sg, 1.6 * _lens((sg - sg.min()) / (sg.max() - sg.min()), 0.6), HOLD, sides=(1.0,))
    sh = np.linspace(s_G - 1.0, s_G + 0.35 * d["prepuce_length"], 15)
    arch = _bump(sh, s_G - 1.0, s_G + 0.35 * d["prepuce_length"], 4.0)
    for x, h in ((0.0, 3.0), (2.2, 2.4)):
        forms.curve(x, sh, h * arch, HOLD, sides=(1.0, -1.0) if x else (1.0,))
    # the perineal body and the raphe behind the fourchette
    sb = np.linspace(2.0, s_F - 1.5, 13)
    mound = 0.13 * d["perineal_body_height"] * _bump(sb, 2.0, s_F - 1.5, 6.0)
    forms.curve(0.0, sb, mound - 0.7 * _bump(sb, 5.0, s_F - 4.0, 5.0), HOLD, sides=(1.0,))
    forms.curve(6.0, sb, 0.7 * mound, HOLD * 0.5)
    # the natal cleft behind the anus
    sn = np.linspace(-44.0, -8.0, 19)
    forms.curve(0.0, sn, -2.2 * _bump(sn, -44.0, -8.0, 12.0), HOLD, sides=(1.0,))
    # the mons: the fat over the symphysis
    sm_ = np.linspace(s_G + 6.0, s_G + 46.0, 15)
    full = 0.18 * d["mons_fat"] * _bump(sm_, s_G + 6.0, s_G + 46.0, 14.0)
    forms.curve(0.0, sm_, full, HOLD * 0.5, sides=(1.0,))
    forms.curve(9.0, sm_, 0.8 * full, HOLD * 0.5)


def rosette(forms: Forms, folds: int = 11, seed_phase: float = 0.0) -> None:
    """The anal verge: a low ring, the radial folds round it and the funnel into the canal."""
    rho = np.array([0.0, 2.2, 4.0, 6.5, 9.0, 11.5])
    for th in np.linspace(0.0, 2.0 * math.pi, 4 * folds, endpoint=False):
        wave = math.cos(folds * th + seed_phase)
        dr = np.array([-2.2, -1.2, 0.5 + 0.9 * wave, 1.2 + 0.8 * wave, 0.6 + 0.3 * wave, 0.0])
        x, s = rho * math.cos(th), rho * math.sin(th)
        forms.rows.append((x, s, dr, HOLD * 0.7))


def solve_sheet(forms: Forms, base: np.ndarray, valid: np.ndarray, us: np.ndarray, vs: np.ndarray, line: Midline) -> np.ndarray:
    from scipy import ndimage

    sheet = Sheet((float(us[0]), float(vs[0])), (float(us[-1]), float(vs[-1])), STEP)
    forms.apply(sheet, base, line)
    # where the base is not the skin's own, and at the sheet's edge, it stays where it is
    uu, vv = np.meshgrid(us, vs)
    edge = (ndimage.distance_transform_edt(valid) < 4.0) & ~valid
    sheet.hold(uu[edge], vv[edge], base[edge], 1.0)
    for e in (0, -1):
        sheet.hold(us, np.full_like(us, vs[e]), base[e], 3.0)
        sheet.hold(np.full_like(vs, us[e]), vs, base[:, e], 3.0)
    return sheet.solve(base, bend=BEND, tension=TENSION, ground=GROUND)


def field_of(vol: Volume, chart: Chart, base_r: np.ndarray, delta: np.ndarray, us: np.ndarray, vs: np.ndarray, lo: np.ndarray, n: tuple[int, int, int], h: float) -> torch.Tensor:
    """The opened body's field on the box at `h`, moved along every voxel's own ray by the sheet's displacement `delta` (r above the base) where the skin is."""
    dev = vol.values.device
    out = torch.empty(n, dtype=torch.float32, device=dev)
    d_t = torch.as_tensor(delta, dtype=torch.float32, device=dev)[None, None]
    b_t = torch.as_tensor(base_r, dtype=torch.float32, device=dev)[None, None]
    ys = torch.arange(n[1], dtype=torch.float32, device=dev) * h + float(lo[1]) - float(chart.center[1])
    zs = torch.arange(n[2], dtype=torch.float32, device=dev) * h + float(lo[2]) - float(chart.center[2])
    Y, Z = torch.meshgrid(ys, zs, indexing="ij")
    phi = torch.atan2(-Y, Z)
    dirs = torch.stack([torch.zeros_like(phi), -torch.sin(phi), torch.cos(phi)], dim=-1)
    rho = torch.hypot(Y, Z)
    gv = (R0 * phi - float(vs[0])) / float(vs[-1] - vs[0]) * 2 - 1
    for i in range(n[0]):
        x = float(lo[0]) + i * h
        pts = torch.stack([torch.full_like(Y, x), Y + float(chart.center[1]), Z + float(chart.center[2])], dim=-1)
        base = vol.at(pts)
        if abs(x) <= float(us[-1]):
            gu = torch.full_like(gv, (x - float(us[0])) / float(us[-1] - us[0]) * 2 - 1)
            dd = torch.nn.functional.grid_sample(d_t, torch.stack([gu, gv], dim=-1)[None], align_corners=True, padding_mode="zeros")[0, 0]
            grid = torch.stack([gu, gv], dim=-1)[None]
            r_skin = torch.nn.functional.grid_sample(b_t, grid, align_corners=True, padding_mode="border")[0, 0]
            # the whole displacement within a few millimetres of the base skin along the ray, none beyond (a fold's height must not reach the air between the thighs)
            band = torch.clamp((dd.abs() + 6.0 - (rho - r_skin).abs()) / 3.0, 0.0, 1.0)
            # first order along the ray, from the field's own slope there: the sheet's bilinear height is read once per voxel, so a steep wall is a ramp of a cell
            # and a half, never a stair of the opened body's 1 mm lattice
            e = 0.75
            slope = (vol.at(pts + e * dirs) - vol.at(pts - e * dirs)) / (2.0 * e)
            base = base - dd * band * slope
        out[i] = base
    return out


def tubes(field: torch.Tensor, lo: np.ndarray, h: float, nodes: list[F.Node], k: float, solid: bool = False) -> None:
    """Cut each node from the field with a smooth maximum (or, `solid`, join it with a smooth minimum), on the box the node's bounds give."""
    n = field.shape
    for node in nodes:
        blo, bhi = (F._vec(x).numpy() for x in node.bounds())
        i0 = np.maximum(np.floor((blo - 6.0 - lo) / h).astype(int), 0)
        i1 = np.minimum(np.ceil((bhi + 6.0 - lo) / h).astype(int) + 1, np.array(n))
        if np.any(i1 <= i0):
            continue
        sl = tuple(slice(int(i0[a]), int(i1[a])) for a in range(3))
        axes = [torch.arange(q.start, q.stop, dtype=torch.float32, device=field.device) * h + float(lo[a]) for a, q in enumerate(sl)]
        pts = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        with torch.no_grad():
            v = F.evaluate(node, pts.to(F.default_device()), band=10.0).reshape(tuple(q.stop - q.start for q in sl)).to(field.device, dtype=torch.float32)
        region = field[sl]
        field[sl] = -_smin(-region, v, k) if solid is False else _smin(region, v, k)


def _smin(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    t = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0)
    return b * (1.0 - t) + a * t - k * t * (1.0 - t)


class Solved:
    """What the sheet left: the opened body, the chart, the skin's r over it, and where everything lies."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)

    def skin(self, x: float, s: float) -> np.ndarray:
        v = float(self.line.v_of(s))
        r = float(sample(self.final, (float(self.us[0]), float(self.vs[0])), STEP, x, v))
        return self.chart.at(x, v, r)

    def outward(self, s: float) -> np.ndarray:
        return self.chart.dirs(float(self.line.v_of(s)))


def solve_zone(lm: PZ.Landmarks, brief: Mapping[str, Any], seed: int, body: tuple[np.ndarray, np.ndarray], step: Callable[[str, float, float], None]) -> Solved:
    from scipy import ndimage

    bmi = brief["mass_kg"] / (brief["stature_mm"] / 1000.0) ** 2
    d = PZ.dimensions("female", seed, stature_z=(brief["stature_mm"] - 1620.0) / 70.0, bmi=bmi)
    step("the body's skin", 0, 5)
    lo, hi = box_of(lm)
    vol = body_field(body, lo, hi, H0)
    opened, roof = open_slot(vol)
    chart = Chart(np.array([0.0, lm.sb[1] - 20.0, 0.5 * (lm.sb[2] + lm.tu[2])]))
    us = np.arange(-WINDOW_U, WINDOW_U + 0.25 * STEP, STEP)
    v0 = -25.0 / 180.0 * math.pi * R0
    nv = int(round((168.0 / 180.0 * math.pi * R0 - v0) / STEP)) + 1
    vs = v0 + STEP * np.arange(nv)
    step("the base along the chart's rays", 1, 5)
    r, ok = base_chart(opened, chart, us, vs)
    ok &= np.abs(us)[None, :] < WINDOW_U - 2.0
    base = _fill(r, ok)
    i0 = int(np.argmin(np.abs(us)))
    line = Midline(chart, vs, base[:, i0], lm.tu[2] - 22.0)      # the anus lies behind the tuberosities' line, so the vulva's length ends on the underside, not on the pubis
    plan = plan_of(d, line)
    step("the vulva's forms", 2, 5)
    forms = Forms()
    vulva(forms, plan, np.random.default_rng([int(seed) & 0x7FFFFFFF, 0x70D7]))
    rosette(forms, seed_phase=0.3 * (seed % 7))
    height = solve_sheet(forms, base, ok, us, vs, line)
    delta = ndimage.gaussian_filter(height - base, 1.3)       # a skin has no features finer than a millimetre or so: what the curves leave at the cell's size is not drawn
    okf = ndimage.gaussian_filter(ok.astype(float), 4.0)
    near = ndimage.distance_transform_edt(okf > 0.5) * STEP * _ss((okf - 0.45) / 0.3)
    uu, vv = np.meshgrid(us, vs)
    taper = _ss(near / 4.0) * _ss((WINDOW_U - np.abs(uu)) / 8.0) * _ss((vv - vs[0]) / TAPER_MM) * _ss((vs[-1] - vv) / TAPER_MM)
    delta = delta * taper
    return Solved(d=d, plan=plan, lm=lm, lo=lo, hi=hi, vol=opened, chart=chart, us=us, vs=vs, base=base, ok=ok, delta=delta, final=base + delta, line=line, forms=forms, roof=roof)


EX = np.array([1.0, 0.0, 0.0])
MIN_GAP_MM = 1.3       # the least open gap of a collapsed lumen: two touching walls would not be a manifold (calibration, as pelvis_zone's `min_lumen_gap`)


def openings(S: Solved) -> dict[str, Any]:
    """The only true openings, as the nodes to cut: the canal's H section by the five stations, the meatus and the anal canal; and the cervix to join."""
    d, p, lm = S.d, S.plan, S.lm
    out_dir = lambda s: S.outward(s)
    # the vaginal canal from the introitus on the vestibule's floor, a little outside the skin so it opens cleanly
    start = S.skin(0.0, p.s_I) + 2.0 * out_dir(p.s_I)
    angles = [d["vagina_axis_deg_1"], d["vagina_axis_deg_2"], d["vagina_axis_deg_3"]]
    axis = PZ._axis_polyline(start, lm, angles, d["vagina_posterior_length"] + 2.0)
    a = PZ._arc(axis)
    st = a / a[-1]
    w = np.interp(st, [0, 0.25, 0.5, 0.75, 1.0], [d[f"vagina_width_{k}"] for k in range(1, 6)])
    perim = np.interp(st, [0, 0.25, 0.5, 0.75, 1.0], [d[f"vagina_perimeter_{k}"] for k in range(1, 6)])
    w = np.minimum(w, 2.4 + 1.0 * a)          # the introitus opens between the folds, then the canal widens to its stations
    vault = np.minimum(np.clip((perim - 2.0 * w) / 2.28, 1.2, 7.0), 1.8 + 0.7 * a)
    lumen = PZ._lumen_h(axis, w, vault, MIN_GAP_MM)
    cw = d["cervix_width"]
    # the cervix stands in the apex: its rounded tip (a cap as long as its radius) reaches down to the anterior wall's length
    cervix = PZ._tube(axis[a >= d["vagina_anterior_length"] - 2.0 + 0.95 * cw / 2.0], cw / 2.0, cw / 2.0 * 0.9, up=EX, cap=1.0)
    # the urethral meatus: a slit along the skin's length, running up and forward
    ms = S.skin(0.0, p.s_M) + 1.5 * out_dir(p.s_M)
    up = PZ._unit(np.array([0.0, 0.93, 0.37]))
    meatus = PZ._tube(np.array([ms + up * t for t in np.linspace(0.0, 12.0, 8)]), 0.7, 2.0, up=EX, cap=1.0)
    # the anus and its canal: collapsed, up and a little forward
    an = S.skin(0.0, 0.0) + 1.5 * out_dir(0.0)
    anal_axis = np.array([an + up * t for t in np.linspace(0.0, d["anal_canal_length"], 12)])
    depth = np.linspace(0.0, 1.0, 12)
    canal = PZ._tube(anal_axis, 0.75 + 1.0 * _ss(depth / 0.3), 0.9 + 3.6 * _ss(depth / 0.3), up=EX, cap=1.0)       # a pinhole at the verge, the collapsed canal's slit only inside
    return {"lumen": lumen, "cervix": cervix, "meatus": meatus, "anus": canal, "axis": axis, "width": w, "perimeter": perim, "anus_axis": anal_axis, "meatus_at": ms, "anus_at": an}


def build_field(S: Solved, h: float, step: Callable[[str, float, float], None]) -> tuple[torch.Tensor, np.ndarray, dict[str, Any]]:
    lo = np.floor(S.lo / h) * h
    n = tuple((np.ceil((S.hi - lo) / h) + 1).astype(int).tolist())
    step("the skin's field", 3, 5)
    field = field_of(S.vol, S.chart, S.base, S.delta, S.us, S.vs, lo, n, h)
    op = openings(S)
    step("the openings", 4, 5)
    tubes(field, lo, h, op["lumen"], 1.2)
    tubes(field, lo, h, [op["meatus"]], 0.8)
    tubes(field, lo, h, [op["anus"]], 1.0)
    tubes(field, lo, h, [op["cervix"]], 2.0, solid=True)
    return field, lo, op


def mesh_of(field: torch.Tensor, lo: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """The zero surface of the field, closed on the box's faces: `compose` reads a zone as a solid, and a skin patch that leaves through six faces cannot
    be closed by its fan, so the field is padded with air one voxel out and the tissue is capped flat on the box faces, outside the zone's share."""
    from skimage.measure import marching_cubes

    f = np.pad(field.detach().cpu().numpy().astype(np.float32), 1, mode="constant", constant_values=1.0)
    f[f == 0.0] = 1e-6
    V, Fc, _, _ = marching_cubes(f, 0.0, spacing=(h,) * 3, allow_degenerate=False)
    V = (V + lo - h).astype(np.float64)
    # a fold pushed into the thin air between the thighs can leave an island of tissue there: only the zone's main piece is the skin
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([Fc[:, [0, 1]], Fc[:, [1, 2]]])
    _, label = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
    keep = label[Fc[:, 0]] == np.bincount(label[Fc[:, 0]]).argmax()
    used = np.unique(Fc[keep])
    remap = np.zeros(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[Fc[keep]].astype(np.int64)


@dataclass
class PerineumZone(ZoneMesh):
    """A `ZoneMesh` that also says which faces are the skin: the zone is closed on the box's faces (compose reads a zone as a solid), and those caps are
    not skin. `skin[i]` is False for a cap face."""
    skin: np.ndarray = None  # type: ignore[assignment]
    targets: dict[str, float] = None  # type: ignore[assignment]


def skin_faces(vertices: np.ndarray, faces: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    v = vertices[faces]
    outside = ((v < lo[None, None, :]).all(axis=1) | (v > hi[None, None, :]).all(axis=1)).any(axis=1)
    return ~outside


class Skin:
    """The finished mesh read along the chart's rays from outside, nearest hit: r(u, v) of the skin as it came out."""

    def __init__(self, S: Solved, V: np.ndarray, F_: np.ndarray) -> None:
        import open3d as o3d

        self.S = S
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F_.astype(np.uint32)))
        self._o3d = o3d

    def r(self, u: Any, s: Any) -> np.ndarray:
        S = self.S
        u, s = np.broadcast_arrays(np.asarray(u, float), np.asarray(s, float))
        v = S.line.v_of(s)
        r0 = sample(S.base, (float(S.us[0]), float(S.vs[0])), STEP, u, v) + 8.0
        origin = S.chart.at(u, v, r0)
        direction = -S.chart.dirs(v)
        rays = np.concatenate([origin, direction], axis=-1).astype(np.float32).reshape(-1, 6)
        t = self.scene.cast_rays(self._o3d.core.Tensor(rays))["t_hit"].numpy().reshape(u.shape)
        return np.where(np.isfinite(t), r0 - t, np.nan)

    def point(self, u: Any, s: Any) -> np.ndarray:
        u, s = np.broadcast_arrays(np.asarray(u, float), np.asarray(s, float))
        return self.S.chart.at(u, self.S.line.v_of(s), self.r(u, s))


def _length(P: np.ndarray) -> float:
    P = P[np.all(np.isfinite(P), axis=1)]
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


def _station(V: np.ndarray, F_: np.ndarray, axis: np.ndarray, at: float, reach: float = 8.0) -> tuple[float, float]:
    """The canal's lateral width and perimeter where the plane `at` mm along the axis cuts the mesh (the loop that passes within `reach` of the axis)."""
    a = PZ._arc(axis)
    i = min(max(int(np.searchsorted(a, at)), 1), len(axis) - 2)
    p, n = axis[i], axis[i + 1] - axis[i - 1]
    loop = PZ._loop_near(PZ.section_loops(V, F_, p, n), p, reach=reach, longest=260.0)
    if loop is None:
        return float("nan"), float("nan")
    pts, seg = loop
    return float(np.ptp(pts[np.unique(seg)][:, 0])), PZ._loop_length(pts, seg)


def measure(S: Solved, V: np.ndarray, F_: np.ndarray, op: dict[str, Any]) -> dict[str, float]:
    """What the finished mesh measures, against the table's rows (`targets`)."""
    from anatomy.human.gates import components

    sk = Skin(S, V, F_)
    p, out = S.plan, {}
    anus = np.asarray(op["anus_at"]) - 1.5 * S.outward(0.0)
    # the caliper distances: the anal verge's centre to the fourchette's crest and to the glans, the glans to the meatus along the skin
    fourchette = sk.point(0.0, np.array([p.s_F]))[0]
    glans = sk.point(0.0, np.array([p.s_G - 1.0]))[0]
    out["anus_to_fourchette_mm"] = float(np.linalg.norm(fourchette - anus))
    out["anus_to_clitoris_mm"] = float(np.linalg.norm(glans - anus))
    sm = np.linspace(p.s_M, p.s_G - 1.0, 40)
    out["glans_to_meatus_mm"] = _length(sk.point(2.0, sm))             # beside the meatus: on the axis a ray would run up its slit
    # the labia minora: a fin is where the skin beside the vestibule's floor stands over it by 3 mm (the crest, a local maximum of r, over the floor on its inner side;
    # with the majora closed over them the sulcus beside it is too shallow to count); its length is the run of such places along the free edge, and its width the crest's rise over the floor plus the way down
    # the outer side. Read on the finished mesh from outside, so the canal's mouth (a hole in the floor) is the floor's lowest, never its crest.
    for side, tag in ((1.0, "L"), (-1.0, "R")):
        ss = np.arange(p.s_F - 4.0, p.s_G + 0.25 * S.d["prepuce_length"] + 2.0, 1.0)
        xs = np.arange(X_FLOOR, X_EDGE + 0.6, 0.3)
        v = S.line.v_of(ss)
        grid = np.stack([sk.r(side * x, ss) - sample(S.base, (float(S.us[0]), float(S.vs[0])), STEP, side * x, v) for x in xs])          # (x, s) as heights over the base
        grid = np.where(grid > -(abs(p.floor) + 3.0), grid, np.nan)       # a ray down the canal's mouth or the meatus lands far below the floor: a hole, not a skin
        top = np.where(np.isfinite(grid), grid, -1e9)
        k = top[2:-2].argmax(axis=0) + 2
        col = np.arange(len(ss))
        crest = top[k, col]
        left = np.array([crest[i] - np.nanmin(grid[:k[i], i]) if np.isfinite(grid[:k[i], i]).any() else 0.0 for i in col])
        right = np.array([crest[i] - np.nanmin(grid[k[i] + 1:, i]) if np.isfinite(grid[k[i] + 1:, i]).any() else 0.0 for i in col])
        fin = left > 3.0
        fin = np.convolve(np.append(fin, np.zeros(7, bool)).astype(int), np.ones(7, int), mode="full")[3:len(fin) + 3] > 0      # a ruffle may break the crest for a few millimetres
        runs, start = [], None
        for i, f in enumerate(np.append(fin, False)):
            if f and start is None:
                start = i
            if not f and start is not None:
                runs.append((start, i - 1))
                start = None
        if runs:
            a, b = max(runs, key=lambda r: r[1] - r[0])
            a, b = a + 3, b - 3 if b - a > 8 else b
            x_at = side * xs[k[a:b + 1]]
            out[f"labia_minora_length_{tag}_mm"] = _length(sk.point(x_at, ss[a:b + 1]))
            m = a + int(np.argmax(left[a:b + 1]))
            out[f"labia_minora_width_{tag}_mm"] = float(left[m] + right[m])          # up the inner side and down the outer one
            out[f"labia_minora_stand_{tag}_mm"] = float(left[m])
        else:
            out[f"labia_minora_length_{tag}_mm"] = out[f"labia_minora_width_{tag}_mm"] = out[f"labia_minora_stand_{tag}_mm"] = 0.0
    # the labia majora: the crest's height over the base skin where it lies, and where it lies
    s_mid = 0.5 * (p.s_F + p.s_G)
    xm = np.linspace(3.0, 14.0, 45)
    prof = np.nan_to_num(sk.r(xm, np.full(45, s_mid)))
    k = int(np.argmax(prof))
    out["majora_crest_x_mm"] = float(xm[k])
    out["majora_crest_height_mm"] = float(prof[k] - sample(S.base, (float(S.us[0]), float(S.vs[0])), STEP, xm[k], float(S.line.v_of(s_mid))))
    # the canal: its length to the fornix along the axis, and its width and perimeter at the five stations
    axis = op["axis"]
    a = PZ._arc(axis)
    keep = skin_faces(V, F_, S.lo, S.hi)
    used = np.unique(F_[keep])
    from scipy.spatial import cKDTree

    d, idx = cKDTree(axis).query(V[used])
    near = (d < 30.0) & (idx > 2)
    out["vagina_length_mm"] = float(a[idx[near]].max() - 2.0) if near.any() else 0.0
    # five stations along the canal's anterior wall (the cervix stands in the axis beyond it): measured, and what was designed at the same place
    for k, f in enumerate(PZ.STATIONS, 1):
        at = f * (S.d["vagina_anterior_length"] - 2.0)
        w, per = _station(V, F_, axis, at)
        out[f"vagina_width_{k}_mm"], out[f"vagina_perimeter_{k}_mm"] = w, per
        out[f"vagina_width_{k}_designed_mm"] = float(np.interp(at, a, op["width"]))
        out[f"vagina_perimeter_{k}_designed_mm"] = float(np.interp(at, a, op["perimeter"]))
    ax = np.asarray(op["anus_axis"])
    d2, i2 = cKDTree(ax).query(V[used])
    near2 = (d2 < 7.0) & (i2 > 1)
    out["anal_canal_length_mm"] = float(PZ._arc(ax)[i2[near2]].max() - 1.5) if near2.any() else 0.0
    hole, nonmanifold = edge_counts(F_)
    out.update({"boundary_edges": float(hole), "nonmanifold_edges": float(nonmanifold), "pieces": float(components(F_)), "faces": float(len(F_)), "skin_faces": float(keep.sum())})
    return out


def targets_of(d: dict[str, float]) -> dict[str, float]:
    keys = ("anus_to_fourchette", "anus_to_clitoris", "glans_to_meatus", "labia_minora_length", "labia_minora_width", "glans_length", "glans_width", "prepuce_length",
            "anal_canal_length", "vagina_anterior_length", "vagina_posterior_length", "cervix_width", *[f"vagina_width_{k}" for k in range(1, 6)], *[f"vagina_perimeter_{k}" for k in range(1, 6)])
    out = {k: float(d[k]) for k in keys}
    out["labia_minora_length_L"] = d["labia_minora_length"] + 0.5 * d["labia_minora_length_asym"]
    out["labia_minora_length_R"] = d["labia_minora_length"] - 0.5 * d["labia_minora_length_asym"]
    out["labia_minora_width_L"] = d["labia_minora_width"] + 0.5 * d["labia_minora_width_asym"]
    out["labia_minora_width_R"] = d["labia_minora_width"] - 0.5 * d["labia_minora_width_asym"]
    return out


def zone_of(lm: PZ.Landmarks, brief: Mapping[str, Any], seed: int, h: float, body: tuple[np.ndarray, np.ndarray], step: Callable[[str, float, float], None]) -> PerineumZone:
    S = solve_zone(lm, brief, seed, body, step)
    field, lo, op = build_field(S, h, step)
    step("the mesh", 5, 5)
    V, F_ = mesh_of(field, lo, h)
    box_lo, box_hi = box_of(lm)
    numbers = {f"measured_{k}": v for k, v in measure(S, V, F_, op).items()}
    numbers.update({"calibration_slot_half_mm": SLOT_HALF_MM, "calibration_min_lumen_gap_mm": MIN_GAP_MM})
    return PerineumZone("pelvis", box_lo, box_hi, V, F_, blend_mm=14.0, numbers=numbers, skin=skin_faces(V, F_, box_lo, box_hi), targets=targets_of(S.d))


def zone(build, brief: Mapping[str, Any], seed: int, h: float = 0.5, body: tuple[np.ndarray, np.ndarray] | None = None,
         step: Callable[[str, float, float], None] = lambda name, done, total: None) -> PerineumZone:
    """The adult female genital zone of this body on one sheet (see the module docstring). `body` is the whole body's skin from the surface stage,
    (vertices_mm, faces). Refuses an age under 18 first, and a body that is not female."""
    require_adult(brief["age"])
    if str(brief.get("sex", "female"))[0].lower() != "f":
        raise ValueError("the perineum zone is the adult female's; the male zone is not built on the sheet")
    if body is None:
        raise ValueError("the zone is a height on the body's own skin: `body` (vertices_mm, faces) is required")
    return zone_of(PZ.landmarks(build), brief, seed, h, body, step)
