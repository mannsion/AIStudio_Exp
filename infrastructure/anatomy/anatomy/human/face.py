"""The head as one sheet: a single radial height over the head, held to the measured forms of a face and taut everywhere else (`sheet.py`).

A face does not read as real when its parts are solids joined together: a lip is not a rod, it is where one continuous skin rolls. So here there are no
parts. The chart is the direction from a point behind the eyes (every ray leaves the head once, the ears aside, and the rays meet the underside of the nose steeply
because they come down from above it); the skin is r(angle, elevation). It passes through
the skull's vault at its soft-tissue depth, the T-Table's depths over the face, the sagittal profile, and the curves a face is drawn with: the vermilion
borders and the white roll, the philtral columns, the dorsum and the tip's defining points, the alar rim and crease, the lid margins and the tarsal crease, the
jaw. Only three things are not height: the eye's opening (where the height drops from the lid onto the globe), the mouth's line and the nostrils.

Solved twice: over the whole head at 1 mm for the macro form, then over the face at a finer step with the base held at its edge, for the creases.

Sources: `plans/human/head/measures.json` for every distance and angle (Farkas, Ferrario, ANSUR II, the T-Table), Arnett et al. 1999 for the profile's offsets from
the true vertical through subnasale (recalled, flagged). Shapes between measured points are design values; they are what a real scan set would replace.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import torch

from anatomy.human import core as C, head as H, head_features as HF
from anatomy.human.sheet import Sheet, sample
from anatomy.human.zones import ZoneMesh

R0 = 110.0            # the chart's radius: mm of chart per radian
COARSE_MM = 1.0
FINE_MM = 0.33
CENTER_BACK_MM = 115.0  # far enough behind the face that its rays still reach the front of the neck, near enough that they meet the nape squarely
FINE_U = 136.0        # the face's window on the chart, mm either side of the midline
FINE_V = (-138.0, 84.0)
FINE_TAPER_MM = 14.0  # the window's forms fade to the macro sheet over this much at its edge
CHART_V = (-1.42 * R0, 1.55 * R0)
GLOBE_MM = 12.0
LID_CLEAR_MM = 0.9     # the lid's thickness over the globe
SOCKET_MM = 5.0       # how far behind the globe's surface the skin lies inside the opening
LATERAL_SET_BACK_MM = 4.2  # the lateral canthus lies behind the medial
CORNEA_MM = 7.8
LID_SHELF_MM = 1.3     # the lid margin's own thickness, in chart mm across its line (about 1.5 mm of skin turning in to the globe)
CARUNCLE_MM = 3.4
CARUNCLE_RECESS_MM = 0.9
MARGIN_MM = 0.6       # the wet margin of a lid, outside its line
# the surface the lids lie on: far flatter than the globe, since the orbit's fat fills the rim out to it. In a young face the lower lid runs flush into the cheek.
LID_RX, LID_RY, LID_RZ = 24.0, 22.0, GLOBE_MM + 1.5
# the profile's offsets from the true vertical through subnasale, mm forward (Arnett et al. 1999, women; men within a millimetre: recalled, unverified)
ARNETT = {"a": -0.1, "ls": 3.7, "li": 1.9, "b": -5.3, "pg": -2.6}
ARNETT_GLABELLA = 8.5  # glabella behind the vertical through subnasale
UPPER_LIP_TILT_DEG = 16.0
# how hard the macro form is held: soft, since these are sparse and each has its own spread; the sheet between them is what makes it a head
VAULT_WEIGHT = 0.25
NECK_CUT_UNDER_CHIN_MM = 11.0  # the submental plane falls 10-15 degrees from the menton to the cervical point
NECK_CUT_BELOW_CENTER_MM = 30.0
NECK_RINGS_MM = (-16.0, -10.0, -4.0, 2.0, 8.0)  # how far above the cut the body's rings are held
NECK_RING_WEIGHT = 1.0
SUBMENTAL_WEIGHT = 0.5
NOSE_SECTION_POWER = 1.55  # the dorsum's section is a rounded arch: a flat top with steep walls reads as a plate
LIP_ROLL_UPPER_MM = 1.6
LIP_ROLL_LOWER_MM = 2.2
SELLION_BEHIND_GLABELLA_MM = 5.5  # the nasofrontal angle's depth
PLANE_WEIGHT = 0.5
FORM_ZYGION_MM = 62.0  # the half-zygion of the bone the planes' table was drawn for
GONION_SOFT_MM = 2.0   # the skin's half-breadth past the bone at the jaw's angle: Farkas' go-go against the bone's own
TABLE_WEIGHT = 0.012   # a row's spread is millimetres: held hard, each one is a dent or a knob
MACRO_SCALE = 0.01    # the drawn curves in the macro solve: only their general place
FINE_SCALE = 1.0      # and in the fine one
HEAD_BLEND_MM = 22.0  # the head and the body's neck hand over across this much


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Chart:
    """Positions as (u, v, r): u the angle round from the front (toward the person's left is +), v the elevation, both in mm of chart; r the distance."""
    center: np.ndarray

    def of(self, p: np.ndarray) -> np.ndarray:
        d = np.asarray(p, float).reshape(-1, 3) - self.center
        r = np.linalg.norm(d, axis=1)
        return np.stack([R0 * np.arctan2(d[:, 0], d[:, 2]), R0 * np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])), r], axis=1)

    def at(self, u: np.ndarray, v: np.ndarray, r: np.ndarray) -> np.ndarray:
        theta, phi = np.asarray(u) / R0, np.asarray(v) / R0
        c = np.cos(phi)
        return self.center + np.stack([np.asarray(r) * c * np.sin(theta), np.asarray(r) * np.sin(phi), np.asarray(r) * c * np.cos(theta)], axis=-1)


class Holds:
    """3D points the skin passes through, gathered before a sheet exists: absolute (a place) or relative (so far above or below what the macro form has there)."""

    def __init__(self, chart: Chart) -> None:
        self.chart = chart
        self.points: list[tuple[np.ndarray, float]] = []
        self.macro: list[tuple[np.ndarray, float]] = []
        self.relative: list[tuple[np.ndarray, np.ndarray, float]] = []

    def place(self, xyz: Any, weight: float = 10.0, both: bool = True) -> None:
        p = np.asarray(xyz, float).reshape(-1, 3)
        self.points.append((p, weight))
        if both:
            self.points.append((p * np.array([-1.0, 1.0, 1.0]), weight))

    def form(self, xyz: Any, weight: float, both: bool = False) -> None:
        """A point of the head's macro form only: the fine sheet starts from it."""
        p = np.asarray(xyz, float).reshape(-1, 3)
        self.macro.append((p, weight))
        if both:
            self.macro.append((p * np.array([-1.0, 1.0, 1.0]), weight))

    def crease(self, xyz: Any, offset: Any, weight: float = 10.0, both: bool = True) -> None:
        """Move the macro form by `offset` mm along its ray at these points: an offset below 0 is a groove, above 0 a ridge."""
        p = np.asarray(xyz, float).reshape(-1, 3)
        o = np.broadcast_to(np.asarray(offset, float), (len(p),))
        self.relative.append((p, o, weight))
        if both:
            self.relative.append((p * np.array([-1.0, 1.0, 1.0]), o, weight))

    def apply(self, sheet: Sheet, weight_scale: float = 1.0) -> None:
        for p, w in self.points:
            q = self.chart.of(p)
            sheet.hold(q[:, 0], q[:, 1], q[:, 2], w * weight_scale)

    def apply_macro(self, sheet: Sheet) -> None:
        for p, w in self.macro:
            q = self.chart.of(p)
            sheet.hold(q[:, 0], q[:, 1], q[:, 2], w)

    def apply_relative(self, sheet: Sheet, macro: np.ndarray, macro_lo: tuple[float, float], macro_step: float) -> None:
        for p, o, w in self.relative:
            q = self.chart.of(p)
            sheet.hold(q[:, 0], q[:, 1], sample(macro, macro_lo, macro_step, q[:, 0], q[:, 1], wrap_u=True) + o, w)


def _lerp(a: float, b: float, t: Any) -> Any:
    return a + (b - a) * t


def _smooth(t: Any) -> Any:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class Face:
    """The face's measures for a person, in the world's millimetres. Everything a curve is drawn from."""
    y: dict[str, float] = field(default_factory=dict)
    z: dict[str, float] = field(default_factory=dict)
    d: dict[str, float] = field(default_factory=dict)

    def profile(self, y: np.ndarray) -> np.ndarray:
        """The midline's z at heights `y`, between the nose's base and the chin (the lips' skin and vermilion as the sagittal section has them)."""
        keys = ("me", "pg", "b", "li", "lc", "sto", "uc", "ls", "a", "sn")
        return np.interp(y, [self.y[k] for k in keys], [self.z[k] for k in keys])


def measures_of(build, D: Mapping[str, float], *, warp: Any) -> Face:
    """Where a face's points lie for this skull and these dials (identity's mean and spread, or a chosen value)."""
    L = lambda name: warp.point(H._plan_landmark(build, name, 1))
    f = Face()
    y, z, d = f.y, f.z, f.d
    d.update({k: float(v) for k, v in D.items()})
    nasion, glabella = L("skull.nasion"), L("frontal.glabella")
    y["n"], z["n"] = float(nasion[1]), float(nasion[2] + 6.0)
    y["g"], z["g"] = float(glabella[1]), float(glabella[2] + 5.5)
    z["n"] = z["g"] - SELLION_BEHIND_GLABELLA_MM
    # heights down the midline from the sellion: measured lengths, so the skull's height errors do not reach the skin
    y["sn"] = y["n"] - (48.9 if D.get("sex", 0) == 0 else 53.0)
    y["sto"] = y["sn"] - float(D["upper_lip_height"])
    y["ls"] = y["sto"] + float(D["upper_vermilion"])
    y["li"] = y["sto"] - float(D["lower_vermilion"])
    y["me"] = y["n"] - float(D["face_height"])
    y["b"] = y["sn"] - 39.0 * (y["n"] - y["me"]) / 112.5
    y["pg"] = y["me"] + 9.0
    y["a"] = y["sn"] - 7.0
    y["uc"] = y["sto"] + 0.45 * float(D["upper_vermilion"])
    y["lc"] = y["sto"] - 0.5 * float(D["lower_vermilion"])
    # forward of the true vertical through subnasale
    z["sn"] = z["g"] + ARNETT_GLABELLA
    for k, v in ARNETT.items():
        z[k] = z["sn"] + v
    z["pg"] += 1.2 * float(D.get("chin_projection", 0.0))
    z["me"] = z["pg"] - 8.5
    # Arnett's labrale points are the lips' most forward: the crests barely pass them, the mouth's line lies behind
    z["uc"] = z["ls"] + 0.3
    z["sto"] = z["sn"] - 0.5
    z["lc"] = z["li"] + 0.4
    # the tip: its projection forward of subnasale, its rise from the nasolabial angle and the upper lip's tilt
    alpha = math.radians(float(D["nasolabial_angle"]) - 90.0 + UPPER_LIP_TILT_DEG)
    z["prn"] = z["sn"] + float(D["tip_projection"]) + 1.5
    y["prn"] = y["sn"] + (z["prn"] - z["sn"]) * math.tan(alpha) * 0.72
    return f


def lips(hold: Holds, f: Face) -> dict[str, np.ndarray]:
    """The lips as curves on one skin: the borders, the white roll just above the upper one, the crests and the mouth's line."""
    y, z, d = f.y, f.z, f.d
    W = 0.5 * d["mouth_width"]
    px = 0.5 * d["philtrum_width"]
    bow = 1.4 * d.get("bow", 1.0)
    y_ch = y["sto"] + 1.1
    xs = np.linspace(0.0, W, 49)
    t = xs / W
    arch = -(xs ** 2) / (2.0 * 44.0)
    fade = (1.0 - t ** 2.2).clip(0.0) ** 0.7
    level = lambda name: z["sn"] + arch + (z[name] - z["sn"]) * fade - 1.6 * (1.0 - fade)
    s = ((xs - px) / max(W - px, 1.0)).clip(0.0, 1.0)
    upper = np.where(xs < px, y["ls"] + bow * (xs / max(px, 0.1)) ** 1.6, y_ch + (y["ls"] + bow - y_ch) * (1.0 - s) ** 1.2)
    lower = y_ch - (y_ch - y["li"]) * (1.0 - t ** 2.3)
    line = y["sto"] + (y_ch - y["sto"]) * t ** 2.1 - 0.55 * np.exp(-(xs / 3.6) ** 2) + 0.25 * np.exp(-((xs - 7.0) / 4.0) ** 2)
    row = lambda ys, zs: np.stack([xs, ys, zs], axis=1)
    # the upper border and the white roll: skin falls away above it, vermilion swells below it
    hold.place(row(upper, level("ls")), 40.0)
    hold.place(row(upper + 1.1, level("ls") - 0.55 * fade), 25.0)
    hold.place(row(upper + 2.6, level("ls") - 1.15 * fade), 8.0)
    hold.place(row(upper - 0.9, level("ls") + 0.45 * fade), 25.0)
    # the vermilion is a roll: off the midline it stands well proud of its borders, and the mouth's line lies deep behind both
    swell = np.sin(math.pi * t.clip(0.0, 1.0)) ** 0.8
    hold.place(row(line + 0.55 * (upper - line), level("uc") + LIP_ROLL_UPPER_MM * swell), 25.0)
    hold.place(row(line, level("sto") - 0.9 * fade), 25.0)
    hold.place(row(line - 0.5 * (line - lower), level("lc") + LIP_ROLL_LOWER_MM * swell), 25.0)
    hold.place(row(lower + 0.7, level("li") + 0.35 * fade), 25.0)
    hold.place(row(lower, level("li")), 40.0)
    hold.place(row(lower - 1.3, level("li") - 0.9 * fade), 25.0)
    # the sulcus under the lower lip, rising toward the corners
    sx = xs[xs < 0.86 * W]
    tt = sx / W
    hold.place(np.stack([sx, y["b"] + 7.0 * tt ** 2, z["sn"] - (sx ** 2) / 88.0 + (z["b"] - z["sn"]) * (1.0 - tt ** 2) - 2.0 * tt ** 2], axis=1), 8.0)
    # the corner: a small dimple
    corner = np.array([[W + 1.2, y_ch - 0.1, z["sn"] - (W ** 2) / 88.0 - 3.2]])
    hold.place(corner, 15.0)
    return {"xs": xs, "upper": upper, "lower": lower, "line": line, "zline": level("sto") - 0.9 * fade}


def philtrum(hold: Holds, f: Face) -> None:
    """The columns from the bow's peaks up to the nostril sills, the groove between them left on the midline's profile."""
    y, z, d = f.y, f.z, f.d
    px = 0.5 * d["philtrum_width"]
    ys = np.linspace(y["ls"] + 1.4 * d.get("bow", 1.0) + 1.2, y["sn"] - 0.6, 15)
    t = (ys - ys[0]) / (ys[-1] - ys[0])
    mid = f.profile(ys)
    hold.place(np.stack([np.zeros_like(ys), ys, mid], axis=1), 25.0, both=False)
    hold.place(np.stack([_lerp(px, 3.0, t), ys, mid + 0.75], axis=1), 20.0)
    # the upper lip's skin beyond them, on the dental arch: a whole surface of soft points, so nothing streaks
    W = 0.5 * d["mouth_width"]
    for x in np.linspace(0.3, 1.0, 4) * W:
        yy = np.linspace(ys[0] + 1.0, ys[-1] - 1.5, 7)
        hold.place(np.stack([np.full_like(yy, x), yy + 0.06 * x, f.profile(yy) - x ** 2 / 88.0], axis=1), 0.4)


def nose(hold: Holds, f: Face) -> dict[str, float]:
    y, z, d = f.y, f.z, f.d
    Wn = 0.5 * d["nose_width"]
    zt, yt = z["prn"], y["prn"]
    # the dorsum, sellion to supratip: a straight line with the bridge dial's slight hollow, and at every row its whole cross-section: rounded on top, the walls falling in one soft curve to where the cheek takes over.
    # Held only along lines, a sheet makes a plate with two trenches beside it.
    ts = np.linspace(0.0, 1.0, 41)
    ys = _lerp(y["n"], yt + 5.0, ts)
    ridge = _lerp(z["n"], zt - 1.4, ts) - (1.1 - 0.5 * d.get("bridge", 0.0)) * np.sin(math.pi * ts)
    hold.place(np.stack([np.zeros_like(ts), ys, ridge], axis=1), 40.0, both=False)
    foot = np.interp(ts, [0.0, 0.5, 0.6, 1.0], [10.0, 11.0, 11.5, 0.95 * Wn])     # where the wall meets the cheek
    # the skin where it does, in the face's frame: the medial canthus at the root (the lids hold it), the cheek at mid-dorsum, the wing's base at the tip's level
    z_foot = np.interp(ts, [0.0, 0.25, 0.65, 1.0], [z["n"] - 8.0, z["n"] - 6.0, z["n"] - 1.0, z["sn"] - 3.2])
    depth = ridge - z_foot
    for q in np.linspace(0.08, 1.0, 12):
        weight = 6.0 if q < 0.4 else (3.0 if q < 0.8 else 1.0)
        hold.place(np.stack([q * foot, ys, ridge - depth * q ** NOSE_SECTION_POWER], axis=1), weight)
    # past the wall's foot the cheek goes on nearly flat, or the sheet relaxes back toward the macro form there and leaves a ridge along the foot
    keep_on = ts < 0.92
    for q in (1.2, 1.45, 1.8):
        hold.place(np.stack([(q * foot)[keep_on], ys[keep_on], (z_foot - (q - 1.0) * foot * 0.2)[keep_on]], axis=1), 0.8)
    # above the sellion the same section fades into the brow's row: a nose that begins with a full wall at one height makes a T with the brow
    up = np.linspace(0.0, 1.0, 9)[:-1]
    ys_up = _lerp(y["g"], y["n"], up)
    ridge_up = _lerp(z["g"], z["n"], up)
    for q in np.linspace(0.15, 1.0, 7):
        hold.place(np.stack([q * 10.0 * np.ones_like(up), ys_up, ridge_up - _lerp(0.8, 8.5, up ** 1.5) * q ** NOSE_SECTION_POWER], axis=1), 3.0)
    # the tip: the midline over it, its two defining points, the lobule and the soft triangles
    hold.place([[0.0, yt + 2.6, zt - 0.8], [0.0, yt, zt], [0.0, yt - 2.8, zt - 1.0], [0.0, yt - 5.6, zt - 3.8]], 40.0, both=False)
    size = d.get("tip_size", 1.0)
    hold.place([[4.2 * size, yt + 0.8, zt - 1.3], [7.0 * size, yt - 0.2, zt - 4.2], [7.8 * size, yt - 3.2, zt - 6.2]], 25.0)
    # the base: the columella back to subnasale, the sills
    hold.place([[0.0, _lerp(yt - 5.6, y["sn"], 0.5), _lerp(zt - 3.8, z["sn"], 0.55)], [0.0, y["sn"] + 0.3, z["sn"] + 0.8]], 30.0, both=False)
    hold.place([[3.1, y["sn"] + 1.8, z["sn"] + 6.0], [3.0, y["sn"] + 0.2, z["sn"] + 0.5]], 25.0)
    flare = d.get("alar_flare", 1.0)
    hold.place([[0.72 * Wn, y["sn"] - 0.2, z["sn"] - 0.4], [0.97 * Wn * flare, y["sn"] + 1.2, z["sn"] - 3.4]], 25.0)
    # the ala: its rounded wing, with its top running up to the tip
    hold.place([[Wn * flare, y["sn"] + 4.2, z["sn"] - 2.8], [0.93 * Wn * flare, y["sn"] + 7.6, z["sn"] - 0.8], [0.74 * Wn * flare, y["sn"] + 9.4, z["sn"] + 3.2], [0.6 * Wn, y["sn"] + 8.2, z["sn"] + 8.0]], 25.0)
    # the supra-alar groove between the wing and the lobule
    hold.crease([[0.62 * Wn, y["sn"] + 10.6, z["sn"] + 5.0], [0.52 * Wn, y["sn"] + 9.8, z["sn"] + 9.0]], -0.7, 15.0)
    # the alar crease: where the wing meets the cheek, curving round under it
    crease = np.array([[Wn * flare + 0.8, y["sn"] + 9.5, z["sn"] - 6.5], [Wn * flare + 1.4, y["sn"] + 6.0, z["sn"] - 7.5], [Wn * flare + 1.4, y["sn"] + 2.8, z["sn"] - 7.8], [Wn * flare + 0.4, y["sn"] - 0.4, z["sn"] - 6.8]])
    many = np.stack([np.interp(np.linspace(0, 3, 13), np.arange(4), crease[:, k]) for k in range(3)], axis=1)
    hold.crease(many, -1.1, 25.0)
    # the nasolabial fold runs on from it, fading
    fold_t = np.linspace(0.0, 1.0, 21)
    W = 0.5 * d["mouth_width"]
    fold = np.stack([_lerp(Wn * flare + 2.0, W + 6.0, fold_t), _lerp(y["sn"] - 0.5, y["sto"] - 2.0, fold_t), _lerp(z["sn"] - 7.8, z["sn"] - (W + 6.0) ** 2 / 88.0 - 2.5, fold_t)], axis=1)
    hold.crease(fold, -0.55 * (1.0 - fold_t) ** 1.3, 15.0)
    return {"width": Wn * flare}


@dataclass
class Eye:
    center: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    en_x: float = 0.0
    width: float = 30.0


def eye(hold: Holds, f: Face, build, warp: Any) -> Eye:
    """The globe and the lids: margins lying on the globe, the tarsal crease above, the fold, and the lower lid running down into the cheek."""
    d = f.d
    L = lambda name: warp.point(H._plan_landmark(build, name, 1))
    orbit, rim = L("skull.orbit_center"), L("skull.ectoconchion")
    ipd = 2.0 * (d["intercanthal"] / 2.0 + d["fissure_width"] / 2.0)
    apex_z = float(rim[2]) + d["globe_protrusion"]
    cz = apex_z - GLOBE_MM - 1.2
    cy = f.y["n"] - 7.5
    cx = 0.5 * ipd
    center = np.array([cx, cy, cz])
    tilt = math.tan(math.radians(d["canthal_tilt"]))
    s = np.linspace(0.0, 1.0, 41)
    x = d["intercanthal"] / 2.0 + d["fissure_width"] * s
    base = cy + tilt * (x - cx)
    # at rest the upper lid covers the iris's top: margin to pupil 3.5 above and 5.2 below (Rana 2023), scaled by this person's fissure height against the table's mean
    height = d["fissure_height"] / 8.7
    upper = base + 3.5 * height * np.sin(math.pi * s ** 0.82) ** 0.8
    lower = base - 5.2 * height * np.sin(math.pi * s ** 1.18) ** 0.95
    en_x, width = d["intercanthal"] / 2.0, d["fissure_width"]
    def on_lid(xs: np.ndarray, ys: np.ndarray, extra: Any = 0.0) -> np.ndarray:
        # an ellipsoid over the globe, wider than it so the corners lie on it too, with the outer corner set back as the orbit's rim is
        q = ((xs - cx) / LID_RX) ** 2 + ((ys - cy) / LID_RY) ** 2
        back = LATERAL_SET_BACK_MM * np.clip((xs - en_x) / width, 0.0, 1.2)
        return np.stack([xs, ys, cz + LID_RZ * np.sqrt(np.maximum(1.0 - q, 0.02)) - back + extra], axis=1)
    hold.place(on_lid(x, upper), 40.0)
    hold.place(on_lid(x, lower), 40.0)
    # the upper lid up to the tarsal crease, a groove, then the fold under the brow
    rise = 7.8 * d.get("crease", 1.0) * np.sin(math.pi * np.clip(0.04 + 0.92 * s, 0.0, 1.0)) ** 0.6
    hold.place(on_lid(x, upper + 0.5 * rise, 0.1), 15.0)
    hold.crease(on_lid(x, upper + rise, 0.0), -0.75 * np.sin(math.pi * s) ** 0.5, 20.0)
    hold.place(on_lid(x, upper + rise + 2.2, 0.9), 8.0)
    # the lower lid into the cheek
    hold.place(on_lid(x, lower - 2.6, 0.25), 15.0)
    hold.crease(on_lid(x, lower - 3.6, 0.1), -0.18 * np.sin(math.pi * s) ** 0.8, 8.0)
    hold.place(on_lid(x, lower - 6.5, 0.0), 2.0)
    return Eye(center, np.stack([x, upper], axis=1), np.stack([x, lower], axis=1), en_x, width)


def brow(hold: Holds, f: Face, build, warp: Any) -> None:
    """The supraorbital ridge: the forehead's lower edge from the glabella out to the temple, at the T-Table's depth."""
    y, z = f.y, f.z
    L = lambda name: warp.point(H._plan_landmark(build, name, 1))
    hold.place([[0.0, y["g"], z["g"]]], 5.0, both=False)
    hold.place([[14.0, y["g"], z["g"] - 1.1], [26.0, y["g"], z["g"] - 3.7]], 2.0)


def _neck_front(body: tuple[np.ndarray, np.ndarray] | None, y: float) -> float | None:
    """How far forward the body's own neck comes at this height."""
    if body is None:
        return None
    V, F_ = body
    e = np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
    a, b = V[e[:, 0]], V[e[:, 1]]
    cross = (a[:, 1] - y) * (b[:, 1] - y) < 0.0
    q = a[cross] + (b[cross] - a[cross]) * ((y - a[cross][:, 1]) / (b[cross][:, 1] - a[cross][:, 1]))[:, None]
    q = q[np.abs(q[:, 0]) < 40.0]
    return float(q[:, 2].max()) if len(q) else None


def jaw(hold: Holds, f: Face, build, warp: Any, neck_front: float | None = None) -> None:
    """The jaw's lower border as the skin turns under it, and the neck under the chin, which meets the body's own neck."""
    y, z, d = f.y, f.z, f.d
    L = lambda name: warp.point(H._plan_landmark(build, name, 1))
    gonion = L("mandible.gonion")
    me = np.array([0.0, y["me"], z["me"]])
    go = np.array([float(gonion[0]) + GONION_SOFT_MM, float(gonion[1]) - 2.0, float(gonion[2]) - 3.0])
    t = np.linspace(0.0, 1.0, 25)
    border = _jaw_edge(me, go, t)
    hold.place(border[:6], 6.0)
    hold.place(border[6:22] + np.array([-1.0, 1.0, -0.5]), 1.5)  # along the rest the skin rounds over the bone, held a little inside its corner
    # under the chin: the submental plane back to the neck's front
    c_y = y["me"] - NECK_CUT_UNDER_CHIN_MM
    c_z = z["me"] - 48.0 if neck_front is None else neck_front
    hold.place([[0.0, y["me"], z["me"]], [0.0, _lerp(y["me"], c_y, 0.4), _lerp(z["me"], c_z, 0.4)], [0.0, c_y, c_z]], 10.0, both=False)
    corner = np.stack([_lerp(0.0, go[0] - 8.0, t), c_y + 22.0 * t ** 1.6, c_z + (go[2] - 6.0 - c_z) * t], axis=1)
    hold.place(corner, 3.0)
    # the floor of the mouth, all of it, between the jaw's border and that corner: seen from a ray a flat floor is a steep curve, and a stiff sheet left to itself sags right through it
    for share in np.linspace(0.3, 1.0, 7):
        hold.form(border + (corner - border) * share + np.array([0.0, 1.5 * math.sin(math.pi * share), 0.0]), SUBMENTAL_WEIGHT, both=True)
    # the side of the head in front of the ear: the cheek's back edge, from the temple down past the jaw's angle to the neck
    tragion = L("skull.auriculare")
    side = np.array([[float(tragion[0]) + 8.0, float(tragion[1]) + 28.0, float(tragion[2]) + 12.0], [float(tragion[0]) + 7.0, float(tragion[1]), float(tragion[2]) + 14.0],
                     [float(tragion[0]) + 3.0, float(tragion[1]) - 26.0, float(tragion[2]) + 12.0], [go[0] - 1.0, go[1] + 2.0, go[2]]])
    hold.form(side, 0.05, both=True)


@dataclass
class NeckCut:
    """Where the head ends and the body's own neck goes on: a plane from under the chin up to the nape. The rays from the chart's centre run almost along the neck's walls,
    so no height over them can say where a neck is; the head stops before that, and is held at its end to the body's skin."""
    point: np.ndarray
    normal: np.ndarray   # up and forward: the head's side
    along: np.ndarray    # from under the chin to the nape, in the plane
    length: float


def neck_cut(body: tuple[np.ndarray, np.ndarray], f: Face, chart: Chart) -> NeckCut:
    V, F_ = body
    e = np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
    a, b = V[e[:, 0]], V[e[:, 1]]
    def midline(y: float) -> np.ndarray:
        cross = (a[:, 1] - y) * (b[:, 1] - y) < 0.0
        q = a[cross] + (b[cross] - a[cross]) * ((y - a[cross][:, 1]) / (b[cross][:, 1] - a[cross][:, 1]))[:, None]
        return q[np.abs(q[:, 0]) < 40.0]
    y_front, y_back = f.y["me"] - NECK_CUT_UNDER_CHIN_MM, float(chart.center[1]) - NECK_CUT_BELOW_CENTER_MM
    front = np.array([0.0, y_front, float(midline(y_front)[:, 2].max())])
    back = np.array([0.0, y_back, float(midline(y_back)[:, 2].min())])
    along = back - front
    length = float(np.linalg.norm(along))
    along = along / length
    return NeckCut(front, np.array([0.0, -along[2], along[1]]), along, length)


def neck(hold: Holds, f: Face, circumference: float, floor_y: float, body: tuple[np.ndarray, np.ndarray] | None, cut: NeckCut | None = None) -> None:
    """The neck where the head ends. With the body's skin, its own rings on planes either side of the cut, so head and body are one form there; without it, the measured circumference."""
    y = f.y
    if body is not None and cut is not None:
        V, F_ = body
        e = np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
        for offset in NECK_RINGS_MM:
            side = (V - cut.point) @ cut.normal - offset
            a, b = side[e[:, 0]], side[e[:, 1]]
            cross = a * b < 0.0
            q = V[e[cross, 0]] + (V[e[cross, 1]] - V[e[cross, 0]]) * (a[cross] / (a[cross] - b[cross]))[:, None]
            t = (q - cut.point) @ cut.along
            q, t = q[(t > -14.0) & (t < cut.length + 14.0) & (np.abs(q[:, 0]) < 100.0)], t[(t > -14.0) & (t < cut.length + 14.0) & (np.abs(q[:, 0]) < 100.0)]
            if len(q) < 24:
                continue
            # the ring's low harmonics only: the grid's texture is not the neck's form, and held exactly it streaks the sheet
            middle = 0.5 * (t.min() + t.max())
            angle = np.arctan2(q[:, 0], t - middle)
            radius = np.hypot(q[:, 0], t - middle)
            basis = lambda w: np.column_stack([np.ones_like(w)] + [np.cos(k * w) for k in range(1, 7)])  # both sides alike: the body is
            coeff = np.linalg.lstsq(basis(angle), radius, rcond=None)[0]
            at = np.linspace(-math.pi, math.pi, 72, endpoint=False)
            rr = basis(at) @ coeff
            ts = middle + rr * np.cos(at)
            if offset > 0.0:
                # above the cut the front of the ring is the corner under the chin, where the head's own submental plane has already arrived
                keep = ts > 22.0
                at, rr, ts = at[keep], rr[keep], ts[keep]
            hold.form(cut.point + cut.normal * offset + cut.along * ts[:, None] + np.array([1.0, 0.0, 0.0]) * (rr * np.sin(at))[:, None], NECK_RING_WEIGHT)
        return
    base = circumference / (2.0 * math.pi)
    zc = f.z["me"] - 48.0 - 0.86 * base
    for yy, grow in ((y["me"] - 24.0, 1.0), (floor_y, 1.0)):
        for a in np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False):
            hold.form([[1.14 * base * grow * math.sin(a), yy, zc + 0.86 * base * grow * math.cos(a)]], 0.1)


def vault(hold: Holds, chart: Chart, bones: torch.Tensor, grid: C.Grid, scalp_mm: float, vertex: np.ndarray) -> None:
    """The skull's dome at the scalp's thickness: rays from far outside in, down to the first bone."""
    device = bones.device
    us = np.arange(-math.pi * R0, math.pi * R0, 8.0)
    vs = np.arange(-20.0, 150.0, 8.0)
    uu, vv = np.meshgrid(us, vs)
    # down the back only to the nuchal line: below it the skull turns under and the neck's muscles stand off it
    keep = ((np.abs(uu) > 0.58 * math.pi * R0) & (vv > 2.0)) | ((np.abs(uu) > 0.36 * math.pi * R0) & (vv > -10.0) & (np.abs(uu) <= 0.58 * math.pi * R0)) | (vv > 128.0)
    uu, vv = uu[keep], vv[keep]
    radii = torch.arange(190.0, 30.0, -0.75, device=device)
    theta = torch.as_tensor(uu / R0, dtype=torch.float32, device=device)
    phi = torch.as_tensor(vv / R0, dtype=torch.float32, device=device)
    dirs = torch.stack([torch.cos(phi) * torch.sin(theta), torch.sin(phi), torch.cos(phi) * torch.cos(theta)], dim=1)
    origin = torch.as_tensor(chart.center, dtype=torch.float32, device=device)
    lo = torch.as_tensor(grid.lo, dtype=torch.float32, device=device)
    top = torch.tensor(bones.shape, dtype=torch.float32, device=device) - 1
    points = origin + radii[None, :, None] * dirs[:, None, :]
    g = ((points - lo) / grid.h / top * 2 - 1).flip(-1)
    values = torch.nn.functional.grid_sample(bones[None, None], g[None, None], align_corners=True, padding_mode="border")[0, 0, 0]
    first = (values < 0).float().argmax(dim=1)
    found = (values < 0).any(dim=1)
    r = radii[first][found].cpu().numpy()
    q = chart.at(uu[found.cpu().numpy()], vv[found.cpu().numpy()], r + scalp_mm)
    hold.form(q, VAULT_WEIGHT)
    # the crown: every ray near straight up is the same place, so the sheet's top rows share one height (the skull's vertex, not a ray: the midline is a suture)
    r_top = float(np.linalg.norm(vertex - chart.center)) + scalp_mm
    ring = np.arange(-math.pi * R0, math.pi * R0, 4.0)
    for v in (CHART_V[1], CHART_V[1] - 3.0):
        hold.form(chart.at(ring, np.full_like(ring, v), np.full_like(ring, r_top)), 0.5)


def _jaw_edge(me: np.ndarray, go: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The mandible's lower border, chin to angle: narrow at the chin and rising quickly to the angle's breadth."""
    return np.stack([go[0] * (1.0 - (1.0 - t) ** 1.6), me[1] + (go[1] - me[1]) * t ** 1.35, me[2] + (go[2] - me[2]) * t ** 1.35], axis=1)


def planes(hold: Holds, f: Face, build, warp: Any, eye_: "Eye") -> None:
    """The planes of a head, which a sheet held only at its features leaves as a balloon: a table of how far behind the sellion the skin lies, at heights named by the face's own landmarks and at breadths scaled to this skull.
    The table's numbers are design values for a young woman's mean face, consistent with the depth table's malar, temple and zygion points; a scan set would replace them."""
    y, z, d = f.y, f.z, f.d
    L = lambda name: warp.point(H._plan_landmark(build, name, 1))
    full = float(d.get("cheek_fullness", 0.0))
    ridge = float(d.get("brow", 0.0))
    breadth = float(L("skull.zygion")[0]) / FORM_ZYGION_MM
    # each cheek's hollow fills as the face fills, at the rows beside and under the cheekbone
    cheek = 1.5 * full
    rows = (
        (y["g"] + 78.0, 0.0, ((0.0, -30.0), (22.0, -32.0), (42.0, -40.0))),
        (y["g"] + 62.0, 0.0, ((0.0, -13.5), (20.0, -15.5), (38.0, -22.0), (52.0, -33.0))),
        (y["g"] + 42.0, 0.0, ((0.0, -4.5), (18.0, -6.5), (34.0, -12.0), (48.0, -21.0), (57.0, -34.0))),
        (y["g"] + 18.0, 0.0, ((0.0, 4.2), (18.0, 3.0), (34.0, -0.5), (46.0, -6.5), (55.0, -15.5), (62.0, -30.0))),
        (y["g"], ridge, ((14.0, 4.4), (26.0, 1.8), (38.0, -2.5), (48.0, -8.5), (56.0, -18.5), (62.0, -34.0))),
        (eye_.center[1] + 13.0, 0.0, ((20.0, -4.0), (31.0, -4.0), (42.0, -9.0))),
        (eye_.center[1], 0.0, ((52.0, -26.0), (59.0, -42.0), (65.0, -66.0))),
        (eye_.center[1] - 15.0, 0.0, ((23.0, -3.5), (31.0, -5.0), (40.0, -8.0), (48.0, -14.0), (56.0, -28.0), (64.0, -55.0))),
        (y["sn"] + 12.0, 0.0, ((21.0, -1.5), (31.0, -5.0), (40.0, -8.5), (48.0, -14.0), (56.0, -23.0), (63.0, -37.0), (66.0, -55.0))),
        (y["sn"], cheek, ((24.0, 4.5), (32.0, -2.5), (41.0, -9.5), (49.0, -18.0), (57.0, -31.0), (62.0, -49.0))),
        (y["sto"] + 10.0, cheek, ((26.0, 3.5), (34.0, -3.0), (42.0, -12.0), (49.0, -24.0), (55.0, -40.0), (58.0, -60.0))),
        (y["sto"], 0.5 * cheek, ((22.0, 6.5), (29.0, 1.5), (36.0, -5.0), (43.5, -15.0), (49.0, -28.0), (53.0, -48.0))),
        (y["sto"] - 14.0, 0.0, ((18.0, 6.5), (27.0, -1.0), (35.0, -11.0), (41.0, -23.0))),
        (y["pg"], 0.0, ((10.0, 9.5), (18.0, 3.5))),
    )
    for yy, push, row in rows:
        for x, dz in row:
            # the table's breadths are at a 66 mm half-zygion; depths follow the same lean
            hold.form([[x * breadth, yy, z["n"] + dz + (push if x > 26.0 else 0.0)]], PLANE_WEIGHT, both=True)
    # behind the ear the head narrows into the neck over the mastoid: no ball stands out past the lobe
    for yy in (y["sn"] + 12.0, y["sn"], y["sto"]):
        for x, dz in ((61.0, -100.0), (54.0, -122.0), (38.0, -152.0)):
            hold.form([[x * breadth, yy, z["n"] + dz]], PLANE_WEIGHT, both=True)
    # the jaw's edge from the chin to its angle. The skin rides over the bone's border: held a little inside the corner the bone would make, and a clear span either side, so the sheet rounds over it as a fat layer does.
    gonion = L("mandible.gonion")
    go = np.array([float(gonion[0]) + GONION_SOFT_MM, float(gonion[1]) - 2.0, float(gonion[2]) - 3.0])
    me = np.array([0.0, y["me"], z["me"]])
    t = np.linspace(0.0, 1.0, 19)
    edge = _jaw_edge(me, go, t)
    fade = np.stack([np.minimum(t * 3.0, 1.0)] * 3, axis=1)
    hold.form(edge + np.array([-1.5, 1.5, -0.8]) * fade, PLANE_WEIGHT, both=True)
    # up the ramus to the lobe
    lobe = L("skull.mastoidale")
    hold.form([go + np.array([2.5, 10.0, -5.0]), go + np.array([5.0, 20.0, -9.0]), [float(lobe[0]) + 5.0, float(lobe[1]) + 8.0, float(lobe[2]) + 9.0]], PLANE_WEIGHT, both=True)


def t_table(hold: Holds, build, rows: list[dict[str, Any]], warp: Any, skip: tuple[str, ...]) -> None:
    """The face's depths: each row's point on the bone, out along its direction by the person's value."""
    for r in rows:
        base_id = r["id"][:-2] if r["id"].endswith("_R") else r["id"]
        if base_id in skip or ("at" not in r and "between" not in r):
            continue
        p = H._row_point(build, r, r["side"], warp)
        n = np.asarray(r["dir"], float) * np.array([r["side"], 1.0, 1.0])
        n = n / np.linalg.norm(n)
        hold.form((p + n * float(r["value"]))[None], TABLE_WEIGHT)


def _radial_ops(r: np.ndarray, lo: tuple[float, float], step: float, chart: Chart, eyes: list[Eye], mouth: dict[str, np.ndarray], mouth_depth: float = 1.8) -> np.ndarray:
    """What is not a height: the eye's opening drops from the lid onto the globe, the mouth's line is a thin groove."""
    nv, nu = r.shape
    out = r.copy()
    uu, vv = np.meshgrid(lo[0] + step * np.arange(nu), lo[1] + step * np.arange(nv))
    # the globes: where a ray meets the eye's sphere and cornea
    theta, phi = uu / R0, vv / R0
    dirs = np.stack([np.cos(phi) * np.sin(theta), np.sin(phi), np.cos(phi) * np.cos(theta)], axis=-1)
    for eye_ in eyes:
        c = eye_.center - chart.center
        cornea = c + np.array([0.0, 0.0, GLOBE_MM - CORNEA_MM + 1.25])
        def ray_sphere(center: np.ndarray, radius: float) -> np.ndarray:
            b = dirs @ center
            disc = b * b - (center @ center - radius * radius)
            return np.where(disc > 0.0, b + np.sqrt(disc.clip(0.0)), np.nan)
        globe = ray_sphere(c, GLOBE_MM)
        horn = ray_sphere(cornea, CORNEA_MM)
        surface = np.fmax(globe, horn)
        # the lid lies over the eye everywhere it covers it: the globe never comes through
        cover = np.isfinite(surface)
        out[cover] = np.maximum(out[cover], surface[cover] + LID_CLEAR_MM)
        # the opening's polygon on the chart, along the margins
        upper = np.column_stack([eye_.upper, _lid_z(eye_, eye_.upper)])
        lower = np.column_stack([eye_.lower, _lid_z(eye_, eye_.lower)])
        for sign in (1.0, -1.0):
            if np.sign(eye_.center[0]) != sign and eye_.center[0] != 0:
                continue
        qu = chart.of(upper)
        ql = chart.of(lower)
        share = _opening(uu, vv, qu, ql, LID_SHELF_MM)
        shown = share > 0.0
        # the skin goes on behind the eye's own surface: the real globe and cornea are their own objects in the render, seen through this opening. The ramp across each margin is the lid's own thickness, which lies on the globe.
        target = np.where(np.isfinite(surface[shown]), np.minimum(surface[shown] - SOCKET_MM, out[shown]), out[shown] - SOCKET_MM)
        # at the inner corner, where no globe is yet: the caruncle, a small pink mound filling the lacrimal lake
        inner = np.clip(1.0 - np.abs(uu[shown] - qu[0, 0]) / max(float(np.abs(np.interp(eye_.en_x + CARUNCLE_MM, np.abs(upper[:, 0]), qu[:, 0]) - qu[0, 0])), 0.5), 0.0, 1.0)
        target = target + inner * (out[shown] - CARUNCLE_RECESS_MM - target)
        out[shown] = out[shown] + share[shown] * (target - out[shown])
    # the mouth's line
    xs, line, zline = mouth["xs"], mouth["line"], mouth["zline"]
    pts = np.column_stack([np.r_[-xs[::-1], xs[1:]], np.r_[line[::-1], line[1:]], np.r_[zline[::-1], zline[1:]]])
    q = chart.of(pts)
    window = (uu > q[:, 0].min() - 2.0) & (uu < q[:, 0].max() + 2.0) & (vv > q[:, 1].min() - 3.0) & (vv < q[:, 1].max() + 3.0)
    u_w, v_w = uu[window], vv[window]
    centre = np.interp(u_w, q[:, 0], q[:, 1])
    t = np.clip(np.abs(u_w) / np.abs(q[:, 0]).max(), 0.0, 1.0)
    depth = mouth_depth * (1.0 - t ** 6)
    out[window] -= depth * np.exp(-((v_w - centre) / 0.34) ** 2)
    return out


def _lid_z(eye_: Eye, xy: np.ndarray) -> np.ndarray:
    cx, cy, cz = eye_.center
    q = ((xy[:, 0] - cx) / LID_RX) ** 2 + ((xy[:, 1] - cy) / LID_RY) ** 2
    back = LATERAL_SET_BACK_MM * np.clip((np.abs(xy[:, 0]) - eye_.en_x) / eye_.width, 0.0, 1.2)
    return cz + LID_RZ * np.sqrt(np.maximum(1.0 - q, 0.02)) - back


def _opening(uu: np.ndarray, vv: np.ndarray, upper: np.ndarray, lower: np.ndarray, soft_mm: float) -> np.ndarray:
    """0 outside the opening between two curves, 1 inside, ramping over `soft_mm` across each margin: on the chart a margin is a wall one ramp wide, not a stair of cells."""
    order_u, order_l = np.argsort(upper[:, 0]), np.argsort(lower[:, 0])
    lo_u, hi_u = min(upper[:, 0].min(), lower[:, 0].min()), max(upper[:, 0].max(), lower[:, 0].max())
    mask = (uu > lo_u) & (uu < hi_u)
    top = np.interp(uu[mask], upper[order_u, 0], upper[order_u, 1])
    bottom = np.interp(uu[mask], lower[order_l, 0], lower[order_l, 1])
    out = np.zeros(uu.shape)
    out[mask] = np.clip(np.minimum(top - vv[mask], vv[mask] - bottom) / soft_mm, 0.0, 1.0)
    return out * out * (3.0 - 2.0 * out)


def _soft_neck(macro: np.ndarray, lo: tuple[float, float], step: float) -> np.ndarray:
    """The neck and nape round each ray's row: rings are held at a finite number of places, and a plate shows them as ridges down the neck."""
    from scipy.ndimage import gaussian_filter1d

    nv, nu = macro.shape
    vv, uu = np.mgrid[0:nv, 0:nu].astype(float)
    v, u = lo[1] + step * vv, lo[0] + step * uu
    blurred = gaussian_filter1d(macro, 9.0 / step, axis=1, mode="wrap")
    below = _smooth((-v - 58.0) / 30.0)
    behind = _smooth((np.abs(u) - 62.0) / 30.0)
    under_chin = _smooth((-v - 128.0) / 12.0)
    share = np.maximum(below * behind, under_chin)
    return macro + share * (blurred - macro)


def solve_face(build, brief: Mapping[str, Any], seed: int, overrides: Mapping[str, float] | None = None, step: Callable[[str, float, float], None] = lambda name, done, total: None, body: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """The radial sheets and everything drawn on them."""
    sex = "F" if str(brief.get("sex", "female"))[0].lower() == "f" else "M"
    age = float(brief.get("age", 25))
    ident = HF.identity(sex, age, seed)
    dials = {**ident.dials, **(overrides or {}), "sex": 0.0 if sex == "F" else 1.0}
    step("the skull", 0, 4)
    deep = H.deep_layer(build, sex, age, ident)
    warp, gc, bones = deep["warp"], deep["grid"], deep["bones"]
    rows = HF.depth_table(sex, age, ident)
    f = measures_of(build, dials, warp=warp)
    box_lo, box_hi, _ = H.zone_box(build)
    orbit = warp.point(H._plan_landmark(build, "skull.orbit_center", 1))
    # over the neck's axis, far enough back that the rays meet the front of the neck squarely, not along it
    chart = Chart(np.array([0.0, float(orbit[1]) - 5.0, f.z["g"] - CENTER_BACK_MM]))
    hold = Holds(chart)
    # the zone ends on the neck's plane; its box only has to hold that
    box_lo = np.array(box_lo, float)
    box_lo[1] = f.y["me"] - (40.0 if body is not None else 30.0)
    cut = neck_cut(body, f, chart) if body is not None else None
    box_hi = np.array(box_hi, float)
    box_hi[2] = max(float(box_hi[2]), f.z["prn"] + 30.0)
    # the profile above the nose and below it; the T-Table where nothing finer is drawn
    t_table(hold, build, rows, warp, skip=("vertex", "bregma", "lambda", "opisthocranion", "inion", "euryon", "asterion", "nasion", "rhinion", "subnasale", "mid_philtrum", "labrale_sup", "labrale_inf", "sulcus", "pogonion", "gnathion", "menton", "glabella", "metopion", "malar", "zygion_arch", "temple", "gonion", "mid_ramus", "mid_body", "infra_m2", "supra_m2", "supracanine", "infracanine"))
    vault(hold, chart, bones, gc, scalp_mm=5.5, vertex=warp.point(H._plan_landmark(build, "skull.vertex", 1)))
    y, z = f.y, f.z
    profile_up = np.array([[0.0, y["g"], z["g"]], [0.0, 0.5 * (y["g"] + y["n"]), 0.5 * (z["g"] + z["n"]) - 0.3], [0.0, y["n"], z["n"]]])
    hold.place(profile_up, 25.0, both=False)
    ys = np.linspace(y["me"], y["sn"], 57)
    hold.place(np.stack([np.zeros_like(ys), ys, f.profile(ys)], axis=1), 6.0, both=False)
    mouth = lips(hold, f)
    philtrum(hold, f)
    nose_info = nose(hold, f)
    brow(hold, f, build, warp)
    left = eye(hold, f, build, warp)
    planes(hold, f, build, warp, left)
    jaw(hold, f, build, warp, _neck_front(body, f.y["me"] - 20.0))
    neck(hold, f, float(HF.tables()["norms"]["neck_circumference"][sex][0]), float(box_lo[1]), body, cut)
    step("the head's form", 1, 4)
    coarse = Sheet((-math.pi * R0, CHART_V[0]), (math.pi * R0, CHART_V[1]), COARSE_MM, wrap_u=True)
    hold.apply(coarse, MACRO_SCALE)
    hold.apply_macro(coarse)
    start = np.full(coarse.shape, 100.0)
    macro = coarse.solve(start, bend=1.0, tension=0.002, ground=1e-5)
    macro = _soft_neck(macro, coarse.lo, COARSE_MM)
    step("the face's fine forms", 2, 4)
    fine_lo = (-FINE_U, FINE_V[0])
    fine = Sheet(fine_lo, (FINE_U, FINE_V[1]), FINE_MM)
    vv, uu = np.mgrid[0:fine.nv, 0:fine.nu].astype(float)
    base = sample(macro, coarse.lo, COARSE_MM, fine_lo[0] + FINE_MM * uu, fine_lo[1] + FINE_MM * vv, wrap_u=True)
    hold.apply(fine, FINE_SCALE)
    hold.apply_relative(fine, macro, coarse.lo, COARSE_MM)
    # the window's edge stays on the macro form
    edge_u = np.r_[fine_lo[0] + FINE_MM * np.arange(fine.nu), fine_lo[0] + FINE_MM * np.arange(fine.nu), np.full(fine.nv, fine_lo[0]), np.full(fine.nv, FINE_U)]
    edge_v = np.r_[np.full(fine.nu, fine_lo[1]), np.full(fine.nu, FINE_V[1]), fine_lo[1] + FINE_MM * np.arange(fine.nv), fine_lo[1] + FINE_MM * np.arange(fine.nv)]
    fine.hold(edge_u, edge_v, sample(macro, coarse.lo, COARSE_MM, edge_u, edge_v, wrap_u=True), 2.0)
    face_sheet = fine.solve(base, bend=1.0, tension=0.004, ground=1e-5)
    # the fine forms fade out before the window's edge, so the two sheets cannot disagree across it
    fade = _smooth(np.minimum.reduce([FINE_MM * uu, FINE_MM * (fine.nu - 1 - uu), FINE_MM * vv, FINE_MM * (fine.nv - 1 - vv)]) / FINE_TAPER_MM)
    face_sheet = base + fade * (face_sheet - base)
    right = Eye(left.center * np.array([-1.0, 1.0, 1.0]), left.upper * np.array([-1.0, 1.0]), left.lower * np.array([-1.0, 1.0]), left.en_x, left.width)
    final = _radial_ops(face_sheet, fine_lo, FINE_MM, chart, [left, right], mouth)
    return {"chart": chart, "macro": macro, "macro_lo": coarse.lo, "face": final, "face_lo": fine_lo, "f": f, "box": (box_lo, np.array(box_hi, float)), "eyes": (left, right), "mouth": mouth, "nose": nose_info, "ident": ident, "dials": dials, "deep": deep, "cut": cut}


def field_of(sol: Mapping[str, Any], h: float) -> tuple[torch.Tensor, C.Grid]:
    """The head's signed field on its box, at `h` mm: the radial sheet read along every voxel's own ray, the face's fine sheet over the macro one."""
    device = _device()
    box_lo, box_hi = sol["box"]
    lo = np.floor(np.asarray(box_lo) / h) * h
    n = tuple((np.ceil((np.asarray(box_hi) - lo) / h) + 1).astype(int).tolist())
    grid = C.Grid(lo, n, h, device)
    chart: Chart = sol["chart"]
    macro = torch.as_tensor(sol["macro"], dtype=torch.float32, device=device)
    face = torch.as_tensor(sol["face"], dtype=torch.float32, device=device)
    origin = torch.as_tensor(chart.center, dtype=torch.float32, device=device)
    out = torch.empty(n, dtype=torch.float32, device=device)
    mlo, flo = sol["macro_lo"], sol["face_lo"]
    nvm, num = macro.shape
    nvf, nuf = face.shape
    # the wrap: the macro sheet is periodic across u
    macro_w = torch.cat([macro, macro[:, :1]], dim=1)
    ys = torch.arange(n[1], dtype=torch.float32, device=device) * h + float(lo[1]) - origin[1]
    zs = torch.arange(n[2], dtype=torch.float32, device=device) * h + float(lo[2]) - origin[2]
    Y, Z = torch.meshgrid(ys, zs, indexing="ij")
    for i in range(n[0]):
        x = float(lo[0] + i * h - float(origin[0]))
        hyp = torch.sqrt(x * x + Z * Z)
        rho = torch.sqrt(x * x + Y * Y + Z * Z)
        u = R0 * torch.atan2(torch.full_like(Z, x), Z)
        v = R0 * torch.atan2(Y, hyp)
        gm = torch.stack([(u - mlo[0]) / (COARSE_MM * num) * 2 - 1, (v - mlo[1]) / (COARSE_MM * (nvm - 1)) * 2 - 1], dim=-1)[None]
        r = torch.nn.functional.grid_sample(macro_w[None, None], gm, align_corners=True, padding_mode="border")[0, 0]
        gf = torch.stack([(u - flo[0]) / (FINE_MM * (nuf - 1)) * 2 - 1, (v - flo[1]) / (FINE_MM * (nvf - 1)) * 2 - 1], dim=-1)[None]
        inside = (gf[0, ..., 0].abs() <= 1.0) & (gf[0, ..., 1].abs() <= 1.0)
        if bool(inside.any()):
            rf = torch.nn.functional.grid_sample(face[None, None], gf, align_corners=True, padding_mode="border")[0, 0]
            r = torch.where(inside, rf, r)
        out[i] = rho - r
    return out, grid


def nostrils(field: torch.Tensor, grid: C.Grid, f: Face) -> torch.Tensor:
    """The nostrils, carved up and back into the base of the nose: the only openings there, with a true tube's walls."""
    device = field.device
    y, z, d = f.y, f.z, f.d
    Wn = 0.5 * d["nose_width"]
    size = d.get("nostril", 1.0)
    for sign in (1.0, -1.0):
        a = np.array([sign * 0.44 * Wn, y["sn"] + 2.4, z["sn"] + 5.8])     # at the base
        b = np.array([sign * 0.37 * Wn, y["sn"] + 6.5, z["sn"] - 0.5])     # up inside: short of the nose's wall
        lo = np.minimum(a, b) - 9.0
        hi = np.maximum(a, b) + 9.0
        i0 = np.maximum(np.floor((lo - grid.lo) / grid.h).astype(int), 0)
        i1 = np.minimum(np.ceil((hi - grid.lo) / grid.h).astype(int), np.array(grid.n))
        s = tuple(slice(int(i0[k]), int(i1[k])) for k in range(3))
        p = grid.points(s)
        A = torch.as_tensor(a, dtype=torch.float32, device=device)
        B = torch.as_tensor(b, dtype=torch.float32, device=device)
        ab = B - A
        t = (((p - A) * ab).sum(-1) / (ab * ab).sum()).clamp(0.0, 1.0)
        along = p - (A + t[..., None] * ab)
        # an oval, longer front to back than across
        e = torch.tensor([sign * 0.0, 0.5, 0.86], device=device)
        fore = (along * e).sum(-1)
        side = along[..., 0]
        rest = along - fore[..., None] * e - side[..., None] * torch.tensor([1.0, 0.0, 0.0], device=device)
        dist = torch.sqrt((fore / (3.9 * size)) ** 2 + (side / (2.4 * size)) ** 2 + (rest.norm(dim=-1) / (4.0 * size)) ** 2) - 1.0
        dist = dist * 3.0
        shape = tuple(q.stop - q.start for q in s)
        region = field[s]
        carve = -dist.reshape(shape)
        k = 0.7
        m = (0.5 + 0.5 * (carve - region) / k).clamp(0.0, 1.0)
        field[s] = torch.lerp(region, carve, m) + k * m * (1.0 - m)
    return field


def ears(field: torch.Tensor, grid: C.Grid, sol: Mapping[str, Any], build) -> torch.Tensor:
    """The ears joined on: the only forms the chart cannot hold, standing off the head as they do."""
    chart: Chart = sol["chart"]
    ident, D = sol["ident"], sol["dials"]
    warp = sol["deep"]["warp"]
    for side in (1, -1):
        por = warp.point(H._plan_landmark(build, "skull.porion", side))
        q = chart.of(por)[0]
        r = float(sample(sol["macro"], sol["macro_lo"], COARSE_MM, q[0], q[1], wrap_u=True))
        meatus = chart.at(q[0], q[1], r)
        tilt = math.radians(14.0)
        spec = HF.EarSpec(meatus=meatus, outward=np.array([side, 0.0, 0.0]), up=np.array([0.0, math.cos(tilt), -math.sin(tilt)]), back=np.array([0.0, -math.sin(tilt), -math.cos(tilt)]),
                          length=D["ear_length"] + side * ident.sides.get("ear_length", 0.0), width=D["ear_width"], angle=D["ear_protrusion"] + side * ident.sides.get("ear_protrusion", 0.0), lobule=D["lobule"], helix=D["helix"])
        lo = np.minimum(meatus + np.array([-45.0, -45.0, -50.0]), meatus + np.array([45.0, 45.0, 25.0]))
        hi = np.maximum(meatus + np.array([-45.0, -45.0, -50.0]), meatus + np.array([45.0, 45.0, 25.0]))
        i0 = np.maximum(np.floor((lo - grid.lo) / grid.h).astype(int), 0)
        i1 = np.minimum(np.ceil((hi - grid.lo) / grid.h).astype(int), np.array(grid.n))
        where = tuple(slice(int(i0[k]), int(i1[k])) for k in range(3))
        shape = tuple(x.stop - x.start for x in where)
        solid, canal = HF.ear_parts(grid.points(where), spec)
        joined = HF.smin(field[where], solid.reshape(shape), 2.0)
        field[where] = HF.smax(joined, -canal.reshape(shape), 0.5)
    return field


def zone(build, brief: Mapping[str, Any], seed: int, h: float = 0.5, overrides: Mapping[str, float] | None = None, step: Callable[[str, float, float], None] = lambda name, done, total: None, body: tuple[np.ndarray, np.ndarray] | None = None) -> ZoneMesh:
    """The bare head and neck on one sheet, at `h` mm. `body` is the body's skin (its neck is what the head meets)."""
    sol = solve_face(build, brief, seed, overrides, step, body)
    step("the skin's field", 3, 4)
    field, grid = field_of(sol, h)
    field = nostrils(field, grid, sol["f"])
    field = ears(field, grid, sol, build)
    V, Fc = _mesh(field, grid)
    if sol["cut"] is not None:
        V, Fc = _above(V, Fc, sol["cut"])
    box_lo, box_hi = sol["box"]
    y, z, d = sol["f"].y, sol["f"].z, sol["f"].d
    marks = marks_of(V, sol)
    numbers = {"face_height_mm": y["n"] - y["me"], "nose_length_mm": y["n"] - y["sn"], "mouth_width_mm": d["mouth_width"], "upper_lip_mm": y["sn"] - y["sto"], "tip_projection_mm": z["prn"] - z["sn"]}
    numbers.update({"y_g": y["g"], "z_g": z["g"], "y_n": y["n"], "y_me": y["me"], "skull_top": float(V[:, 1].max())})
    made = ZoneMesh("head", np.asarray(box_lo, float), np.asarray(box_hi, float), V, Fc, blend_mm=HEAD_BLEND_MM, numbers=numbers, marks=marks)
    eye = sol["eyes"][0]
    made.extras = {"chart_center": np.asarray(sol["chart"].center, np.float32), "eye_center": np.asarray(eye.center, np.float32), "eye_upper": eye.upper.astype(np.float32), "eye_lower": eye.lower.astype(np.float32)}
    return made


def marks_of(V: np.ndarray, sol: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Which tissue each vertex of the head is: the lips' vermilion between the mouth's borders. The eyes are their own objects in the render."""
    mouth = sol["mouth"]
    x, y_ = np.abs(V[:, 0]), V[:, 1]
    top = np.interp(x, mouth["xs"], mouth["upper"])
    bottom = np.interp(x, mouth["xs"], mouth["lower"])
    W = mouth["xs"][-1]
    z_min = sol["f"].z["sn"] - 22.0
    edge = lambda a: np.clip(a / 0.7, 0.0, 1.0)
    lips = edge(top - y_) * edge(y_ - bottom) * (x < W) * (V[:, 2] > z_min)
    # inside each eye's opening and on the lids' wet margins: conjunctiva and the caruncle, pink and wet, never skin
    eye_ = sol["eyes"][0]
    ux, uy = eye_.upper[:, 0], eye_.upper[:, 1]
    lx, ly = eye_.lower[:, 0], eye_.lower[:, 1]
    inside = np.minimum(np.interp(x, ux, uy) - y_, y_ - np.interp(x, lx, ly))
    along = np.minimum(x - ux[0], ux[-1] - x)
    near = (V[:, 2] > sol["f"].z["g"] - 60.0)
    wet = np.clip((np.minimum(inside, along) + MARGIN_MM) / 0.7, 0.0, 1.0) * near
    return {"lips": lips.astype(np.float32), "mucosa": wet.astype(np.float32)}


def _above(V: np.ndarray, Fc: np.ndarray, cut: NeckCut) -> tuple[np.ndarray, np.ndarray]:
    """The head's mesh on the head's side of the neck's plane: its one open end, which is where the join hands over to the body."""
    keep = ((V - cut.point) @ cut.normal > 0.0)[Fc].all(axis=1)
    faces = Fc[keep]
    used = np.unique(faces)
    remap = np.zeros(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[faces]


def _mesh(field: torch.Tensor, grid: C.Grid) -> tuple[np.ndarray, np.ndarray]:
    from skimage.measure import marching_cubes

    V, Fc, _, _ = marching_cubes(field.detach().cpu().numpy().astype(np.float32), 0.0, spacing=(grid.h,) * 3, allow_degenerate=False)
    return (V + grid.lo).astype(np.float64), Fc.astype(np.int64)
