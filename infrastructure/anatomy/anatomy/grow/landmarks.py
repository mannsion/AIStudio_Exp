"""Landmarks of a standing biped measured by geometric rules (`docs/grow.md`, Landmarks and skeleton). No detector, no model.

`measure(V, F)` reads a closed mesh in the character frame (T or A pose) and returns the raw features:

- the crotch: the lowest height (from 30 %) whose horizontal section has a loop around the middle line;
- each leg's section curve below it (centroid, area, width every 5 mm), from where the legs have parted (a loop each side of
  the middle line) down, never crossing the middle line, each section's extent with it; the foot's heel, toe tip, length
  and width (the lowest 3.5 %); the ankle's crease (`ankle_crease`: where the leg's front turns forward into the instep, down
  from the least section 2 to 12 % up) and the ankle at the middle of the leg's column just above it;
- each arm's axis (the principal direction of what lies past half the span), its sections perpendicular to the axis every 5 mm
  from the fingertip inward until the arm's loop joins the trunk (the armpit station, where its width jumps); the wrist: the
  least width 13 to 40 % of the arm's length in from the tip; the hand's frame: its long axis, palm normal and thumb side
  (wrist to fingertip; the palm's width the principal axis across it of what lies past the wrist; the thumb on the side the
  proximal hand reaches farther);
- the neck: the least horizontal section (the smallest loop around the axis, so hair hanging around it is not counted) between
  the shoulders and the top; the head's sagittal profile (front-most point at x = 0 of that loop, every 5 mm): the chin (the
  top of the profile's largest single rise from the neck up), the nose tip (its most forward point; with pictures, between the mouth and the eye line the front view shows, since a
  stylised head's brow stands farther forward than its nose), the nasion (the deepest point above the
  nose, the eye line; with pictures no higher over the eyes they show than BROW_ABOVE), the mouth (the lips: the most forward point from 30 to 70 % of the way from chin to nose); the eyes (the two most recessed points of a front
  depth map of the face around the eye line, once a smooth surface is taken away; a dip under 1 mm is not an eye);
  the eye's extent runs outward from the deepest point along its row while the recess stays deeper than EYE_EXTENT of it
  (a stylised eye is a large shallow socket or a carved lid line whose deepest point is the inner corner);
- the trunk's levels: bust (most forward), waist (narrowest), hips (widest), and the bust's prominence.

Joint centres are not on the surface; `joints(body, carrier_body, carrier_joints)` places them by the same rules measured on the
carrier, whose joints are known: each joint is its raw point plus the carrier's offset (true joint minus raw point) scaled by the
local size ratio (a limb's section radius there, mold over carrier). Knees and elbows sit at the carrier's proportion between
their neighbours on the limb's axis; the ankle at its crease lowered by the carrier's own share. Across its limb each knee and
elbow then sits where anatomy puts it (`seat`, BEHIND), each shoulder on its upper arm's centre line (`arm_line`), and with
`symmetric` both sides' joints at one place along their own limbs (`even`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from anatomy.grow.sections import Loop, Slicer, basis

STEP = 0.005
NOSE_SIDE = 0.025  # metres either side of the middle line where a step's width is tested
NOSE_STEP = 0.01  # a step whose sides are this far behind it is a nose, not hair
OVERHANG = 0.05  # a step forward of the head's profile larger than this share of the head's height is hair over the face
JOIN = 1.6  # an arm section growing by more than this in one step has joined the trunk
CHIN_NEAR = 0.06  # a step of the profile within this share of the neck-to-top height of the picture's chin is that chin
CHIN_FAR = 0.12  # ... and the profile's largest step, when it is a jaw's underside (CHIN_STEP), is the chin as far as this share from the
# picture's: the body view's face is not a head sculpted on its own to the centimetre (a pictured chin 18 mm under the sculpt's)
CHIN_STEP = 0.02  # metres in one 5 mm section: a jaw's underside (a lip's or a small nose's is under 15 mm; the bodies' jaws read 32 to 53)
CHIN_NOSE = 0.13  # a chin's nose tip stands at least this share of the way from the chin to the top of the head (a drawn anime face: 0.19)
NOSE_BETWEEN = (0.1, 0.15)  # with pictures the nose tip lies between the mouth and the eye line they show: at least the first share of
# that span over the mouth (the lips are not the nose) and the second under the eyes (nor is the brow)
NOSE_NEAR = 0.12  # with only the picture's nose tip: the profile's most forward point within this share of the chin-to-top height of it
BROW_ABOVE = 0.08  # the nasion lies no higher than this share of the chin-to-top height above the eye line the pictures show
EYE_DIP = 0.001  # metres: a recess shallower than this is not an eye
EYE_EXTENT = 0.1  # the eye reaches out to where its recess is this share of its deepest
EYE_SPREAD = (0.2, 0.75)
EYE_TRUST = 0.35  # where an eye is looked for: this share of the jaw's half width from the middle line
CROTCH_BELOW_HIP = 0.25  # with no crotch found, it is this share of the hip-to-knee height below the hips (a human's is about 0.24)
ANKLE_MAX = 0.09  # an ankle seen higher than this share of the height above the floor is not an ankle (a human's is 0.04 to 0.06)
HIP_ABOVE_CROTCH = 0.06  # a hip joint seen more than this share of the height above the crotch is the pelvis's crest, not the joint
SHARE_RANGE = (0.36, 0.64)  # a knee's (an elbow's) share of the way from the ankle up to the hip (the wrist to the shoulder)
MEDIAL_REACH = 1.5  # a picture joint moves to its limb's section centre only when that centre is within this many radii of it
FOOT_TOP = 0.07  # the heel's back is looked for under this share of the height (a heel raised off the floor lies above the forefoot's 3.5 %)
HEEL_PAD = 0.012  # of the height: the heel's pad is what lies this near its back; its lowest point is how far the heel is off the floor
ANKLE_WINDOW = (0.02, 0.12)  # the leg's column (its least section) is looked for between these shares of the height
CREASE_SLOPE = 1.0  # the ankle's crease: where the leg's front comes forward along the foot as fast as it drops (45 degrees)
ANKLE_COLUMN = 0.01  # the column the ankle is centred in: this share of the height above the crease (above the instep's start)
# where anatomy puts a joint across its limb's section (the section across the limb's axis at the joint, its extent side to side
# and front to back): side to side at the middle (between the epicondyles, the malleoli, the wrist's styloids), front to back this
# share of the half depth behind the middle. The knee's axis runs through the femoral condyles' centres: the patella (about 2 cm)
# lies in front of them and the popliteal fossa's fat and vessels (about 2 cm) behind the condyles' back, whose circles' centres
# are about 2 cm in front of it, so the axis sits about a tenth of the knee's depth behind its middle. The elbow's runs through the
# trochlea and the capitulum, with the olecranon (about 2.5 cm of bone and skin) close behind and the flexors and the cubital
# fossa (about 4 to 5 cm) in front: an eighth of the elbow's depth behind its middle
BEHIND = {"knee": 0.2, "elbow": 0.25}
ARM_LINE = (0.2, 0.8)  # the upper arm's centre line is fitted through its sections this share of the way from the shoulder to the elbow


def surface_point(mesh: tuple[np.ndarray, np.ndarray], x: float, y: float) -> np.ndarray | None:
    """The front-most surface point at (x, y), seen from +z."""
    import open3d as o3d

    V, F = mesh
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    z0 = float(V[:, 2].max()) + 0.5
    t = float(scene.cast_rays(o3d.core.Tensor(np.array([[x, y, z0, 0.0, 0.0, -1.0]], np.float32)))["t_hit"].numpy()[0])
    return None if not np.isfinite(t) else np.array([x, y, z0 - t])


def menton(mesh: tuple[np.ndarray, np.ndarray], y: float, rise: float) -> tuple[float, float] | None:
    """The chin's lowest point on the middle line under a jaw whose underside the head's profile steps over at about `y` by
    `rise`: front-most hits every millimetre from just over `y` down (seen from +z), the chin's front taken just over the
    step; the chin ends where the hit falls back by half the step (the neck behind it). Returns its height and the front of
    the chin 8 mm over it, or None when no ray meets the head there."""
    import open3d as o3d

    V, F = mesh
    near = (np.abs(V[:, 0]) < 0.05) & (V[:, 1] > y - 0.06) & (V[:, 1] < y + 0.04)
    keep = near[F].all(axis=1)
    if keep.sum() < 20:
        return None
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F[keep].astype(np.uint32)))
    z0 = float(V[:, 2].max()) + 0.5
    ys = np.arange(y + 0.01, y - 0.04, -0.001)
    rays = np.stack([np.zeros(len(ys)), ys, np.full(len(ys), z0), np.zeros(len(ys)), np.zeros(len(ys)), -np.ones(len(ys))], axis=1)
    z = z0 - scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy().astype(np.float64)
    on = np.isfinite(z)
    if not on[:8].any():
        return None
    front = float(np.nanmax(np.where(on[:8], z[:8], np.nan)))
    low = None
    for k in range(len(ys)):
        if not on[k] or z[k] < front - max(0.5 * rise, 0.01):
            break
        low = k
    if low is None:
        return None
    over = int(np.argmin(np.abs(ys - (ys[low] + 0.008))))
    return float(ys[low]), float(z[over]) if on[over] else front


def fill_eyes(m: Body, c: Body, mesh: tuple[np.ndarray, np.ndarray]) -> None:
    """Eyes the mold does not show, or shows where no eye can be (a recess farther than EYE_TRUST of the eye's spread from
    where the carrier's eye would sit), are placed from the carrier's: its place about the nasion scaled by the face's height,
    on the mold's surface (source `prior`)."""
    for side in ("L", "R"):
        if f"eye_{side}" not in c.points:
            continue
        ce = c.points[f"eye_{side}"]
        k = m.sizes["face_height"] / c.sizes["face_height"]
        y = m.points["nasion"][1] + (ce[1] - c.points["nasion"][1]) * k
        x = ce[0] * k
        found = m.points.get(f"eye_{side}")
        if found is not None and abs(found[0] - x) <= EYE_TRUST * abs(x) and abs(found[1] - y) <= EYE_TRUST * abs(x):
            continue  # the recess is where an eye can be
        m.sizes.pop(f"eye_width_{side}", None)  # a recess elsewhere (hair's edge, a fold) says nothing of the eye's size
        p = surface_point(mesh, x, y)
        if p is None:
            continue
        m.points[f"eye_{side}"] = p
        m.source[f"eye_{side}"] = "prior"
        m.confidence[f"eye_{side}"] = 0.3


@dataclass
class Body:
    top: float
    crotch: float
    points: dict[str, np.ndarray] = field(default_factory=dict)
    sizes: dict[str, float] = field(default_factory=dict)
    curves: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    frames: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    levels: dict[str, float] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    source: dict[str, str] = field(default_factory=dict)


def front_at(loop: Loop, u: float) -> float | None:
    """The largest w where the loop crosses u (for a horizontal section: the front-most z at that x)."""
    a, b = loop.segments[:, 0], loop.segments[:, 1]
    straddle = (a[:, 0] > u) != (b[:, 0] > u)
    if not straddle.any():
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        w = a[:, 1] + (u - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
    return float(w[straddle].max())


def back_at(loop: Loop, u: float) -> float | None:
    """The smallest w where the loop crosses u (for a horizontal section: the back-most z at that x)."""
    a, b = loop.segments[:, 0], loop.segments[:, 1]
    straddle = (a[:, 0] > u) != (b[:, 0] > u)
    if not straddle.any():
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        w = a[:, 1] + (u - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
    return float(w[straddle].min())


def crotch_height(slicer: Slicer, top: float) -> float:
    """The lowest height, from 30 % of the top up, whose section has a loop around the middle line (x = 0)."""
    y = 0.3 * top
    while y < 0.75 * top:
        for loop in slicer.horizontal(y):
            if loop.area > 0 and loop.contains(np.array([0.0, loop.centroid[2]])):
                return y
        y += STEP
    raise ValueError("The legs never meet: no crotch between 30 % and 75 % of the height. Is this a standing biped?")


def arm_axes(V: np.ndarray, crotch: float) -> dict:
    """Each arm's direction (unit, outward) and its angle from hanging, from the vertices past half the span above the crotch."""
    out = {}
    span = float(np.abs(V[:, 0]).max())
    for side, sign in (("L", 1.0), ("R", -1.0)):
        pts = V[(sign * V[:, 0] > 0.5 * span) & (V[:, 1] > crotch)]
        if len(pts) < 50:
            raise ValueError("No arm found: nothing reaches past half the span above the crotch.")
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        d = vt[0] * (1.0 if vt[0][0] * sign > 0 else -1.0)
        deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-d[1])))))
        out[side] = {"direction": [float(x) for x in d], "fromHangingDeg": deg, "elevationDeg": deg - 90.0, "centre": c}
    return out


def _radius(area: float) -> float:
    return math.sqrt(max(area, 0.0) / math.pi)


def _containing(loops: list[Loop], p: np.ndarray) -> Loop | None:
    inside = [l for l in loops if l.area > 0 and l.contains(p)]
    return min(inside, key=lambda l: l.area) if inside else None


def _guide_line(guide: dict | None, names: list[str]) -> np.ndarray | None:
    """The picture joints `names` (in order) that the guide has, as a polyline, or None with fewer than two."""
    if not guide:
        return None
    pts = [np.asarray(guide[n], np.float64) for n in names if n in guide]
    return np.array(pts) if len(pts) >= 2 else None


def _along(line: np.ndarray, y: float) -> np.ndarray:
    """The guide polyline's point at height y (a leg's: its joints run down), clamped to its ends."""
    order = np.argsort(line[:, 1])
    return np.array([np.interp(y, line[order, 1], line[order, k]) for k in range(3)])


def _legs(sl: Slicer, body: Body, V: np.ndarray, guide: dict | None = None) -> None:
    top, crotch = body.top, body.crotch
    for side, sign in (("L", 1.0), ("R", -1.0)):
        line = _guide_line(guide, [f"hip_{side}", f"knee_{side}", f"ankle_{side}"])
        ys, cs, areas, widths, los, his = [], [], [], [], [], []
        prev = None
        y = crotch - STEP
        while y > 0.004:
            # a leg never crosses the middle line: the other leg's loops are not candidates; and a leg starts only where the
            # legs have parted (a loop each side), never on the thighs' joined section just under the crotch
            every = [l for l in sl.horizontal(y) if l.area > 1e-6]
            loops = [l for l in every if sign * l.centroid[0] > 0]
            if prev is None and not (loops and any(sign * l.centroid[0] < 0 for l in every)):
                if y > 0.5 * crotch:
                    y -= STEP
                    continue
                break
            if line is not None and y >= float(line[:, 1].min()):  # pictures first: the loop nearest the joints' line
                g = _along(line, y)
                pick = min(loops, key=lambda l: np.linalg.norm(l.centroid[[0, 2]] - g[[0, 2]])) if loops else None
            elif prev is None:
                pick = max(loops, key=lambda l: l.area) if loops else None
            else:
                pick = min(loops, key=lambda l: np.linalg.norm(l.centroid[[0, 2]] - prev[[0, 2]])) if loops else None
            if pick is None:
                if prev is None and y > 0.5 * crotch:  # the thighs may touch just under the crotch: go on down until they part
                    y -= STEP
                    continue
                break
            ys.append(y)
            cs.append(pick.centroid)
            areas.append(pick.area)
            widths.append(pick.width)
            los.append(pick.lo)
            his.append(pick.hi)
            prev = pick.centroid
            y -= STEP
        ys, cs, areas = np.array(ys[::-1]), np.array(cs[::-1]), np.array(areas[::-1])
        # each section's extent (x, z): lo and hi, for the joints' places across the leg and the ankle's crease
        body.curves[f"leg_{side}"] = {"y": ys, "centroid": cs, "area": areas, "width": np.array(widths[::-1]),
                                      "lo": np.array(los[::-1]).reshape(-1, 2), "hi": np.array(his[::-1]).reshape(-1, 2)}
        if len(ys) < 10:
            raise ValueError(f"The {'left' if sign > 0 else 'right'} leg could not be followed down from the crotch.")
        # the foot first (under the leg's lowest section), then the ankle above it
        ax = cs[0]
        column = V[(sign * V[:, 0] > 0) & (np.abs(V[:, 0] - ax[0]) < 0.07 * top)]
        heel, tip, length, lift = foot_ends(column, top)
        if heel is None:
            raise ValueError(f"No {'left' if sign > 0 else 'right'} foot found under the ankle.")
        foot = column[column[:, 1] < 0.035 * top]  # the forefoot and, on a foot that stands flat, the heel: the foot's width and top
        body.points[f"heel_{side}"] = heel
        body.points[f"toe_tip_{side}"] = tip
        body.sizes[f"foot_length_{side}"] = length
        body.sizes[f"heel_lift_{side}"] = lift
        crease, column = ankle_crease(body.curves[f"leg_{side}"], top, heel, tip)
        body.levels[f"ankle_crease_{side}"] = crease
        if guide and f"ankle_{side}" in guide:  # pictures first: the leg's section at the pictures' ankle
            k = int(np.argmin(np.abs(ys - float(guide[f"ankle_{side}"][1]))))
            body.points[f"ankle_raw_{side}"] = np.array([cs[k][0], ys[k], cs[k][2]])
            body.sizes[f"ankle_{side}"] = _radius(areas[k])
        else:
            # the ankle: at the crease's height, at the middle of the leg's column just above it (between the malleoli, side to
            # side; between the tendons in front and the heel's cord behind, front to back)
            lo, hi = body.curves[f"leg_{side}"]["lo"], body.curves[f"leg_{side}"]["hi"]
            mid = [float(np.interp(column, ys, 0.5 * (lo[:, k] + hi[:, k]))) for k in (0, 1)]
            body.points[f"ankle_raw_{side}"] = np.array([mid[0], crease, mid[1]])
            body.sizes[f"ankle_{side}"] = _radius(float(np.interp(column, ys, areas)))
        j = int(np.argmin(np.abs(ys - (crotch - 0.06 * top))))  # the thigh where the legs have surely parted
        body.sizes[f"thigh_{side}"] = _radius(areas[j])
        near = int(np.argmin(np.abs(ys - (crotch - 0.01))))
        body.points[f"hip_raw_{side}"] = np.array([cs[near][0], crotch, cs[near][2]])
        ax = body.points[f"ankle_raw_{side}"]
        # the foot's top along its length (5 mm bins from heel to toe tip), for joints inside it
        low = V[(V[:, 1] < 0.12 * top) & (sign * V[:, 0] > 0) & (np.abs(V[:, 0] - ax[0]) < 0.07 * top)]
        bins = np.arange(heel[2], tip[2] + STEP, STEP)
        tops = np.array([low[np.abs(low[:, 2] - z) < STEP, 1].max() if (np.abs(low[:, 2] - z) < STEP).any() else np.nan for z in bins])
        body.curves[f"foot_{side}"] = {"z": bins, "top": tops}
        body.sizes[f"foot_width_{side}"] = float(np.percentile(foot[:, 0], 99) - np.percentile(foot[:, 0], 1))


def foot_ends(column: np.ndarray, top: float) -> tuple[np.ndarray | None, np.ndarray | None, float, float]:
    """A foot's heel and toe tip among the vertices of its leg's column, its length and how far its heel is off the floor.
    The toe tip is the foremost point under 3.5 % of the height (the forefoot). The heel is the rearmost point under FOOT_TOP
    of the height, and its pad's lowest point (the points within HEEL_PAD of the height of its back) is the heel's lift. A
    figure drawn floating stands on the balls of its feet with its heels raised (7 cm on a 1.7 m body): under 3.5 % of the
    height there is then only forefoot, whose rearmost point was taken for the heel, and the foot measured two thirds of its
    length. The length is along the sole, heel's back to toe tip: the floor's run and the lift together, so a raised heel
    does not shorten the foot (the fit stands the carrier's foot flat at that length). None when there is no foot."""
    foot = column[column[:, 1] < 0.035 * top]
    if len(foot) < 20:
        return None, None, 0.0, 0.0
    tip = foot[int(np.argmax(foot[:, 2]))]
    back = column[column[:, 1] < FOOT_TOP * top]
    heel = back[int(np.argmin(back[:, 2]))]
    pad = back[back[:, 2] < heel[2] + HEEL_PAD * top]
    lift = max(float(pad[:, 1].min()), 0.0)
    return heel, tip, float(np.hypot(tip[2] - heel[2], lift)), lift


def ankle_crease(curve: dict, top: float, heel: np.ndarray, tip: np.ndarray) -> tuple[float, float]:
    """The ankle's crease: walking down the leg from its least section between ANKLE_WINDOW of the height, the first height where
    the front of the leg's section turns forward into the instep at CREASE_SLOPE (the front's advance along the foot per unit of
    height, linearly between the 5 mm sections), and the height of the leg's column just above it (ANKLE_COLUMN of the height
    higher). The talocrural joint lies just under this crease on every foot (a long alien foot, a broad flat orc foot, a human's),
    where the least section is a shin's narrowing on a body whose lower leg barely tapers. Without a crease (a peg of a foot)
    both are the least section's height."""
    ys, areas, front = curve["y"], curve["area"], curve["hi"][:, 1]
    window = (ys > ANKLE_WINDOW[0] * top) & (ys < ANKLE_WINDOW[1] * top)
    if not window.any():
        raise ValueError("The legs are too short to find the ankles.")
    least = int(np.where(window)[0][int(np.argmin(areas[window]))])
    along = np.asarray(tip, np.float64)[[0, 2]] - np.asarray(heel, np.float64)[[0, 2]]
    cos = abs(float(along[1])) / max(float(np.linalg.norm(along)), 1e-9)  # a turned-out foot's instep comes forward less in z
    limit = CREASE_SLOPE * cos
    prev = None
    for i in range(least, 0, -1):  # down from the least section (ys ascend)
        slope = (front[i - 1] - front[i]) / max(ys[i] - ys[i - 1], 1e-9)
        y = 0.5 * (ys[i] + ys[i - 1])
        if slope >= limit:
            if prev is None:
                return float(y), float(y + ANKLE_COLUMN * top)
            t = (limit - prev[1]) / max(slope - prev[1], 1e-9)
            crease = float(prev[0] + t * (y - prev[0]))
            return crease, crease + ANKLE_COLUMN * top
        prev = (y, slope)
    return float(ys[least]), float(ys[least])


def leg_point(body: Body, side: str, y: float) -> np.ndarray:
    c = body.curves[f"leg_{side}"]
    return np.array([np.interp(y, c["y"], c["centroid"][:, 0]), y, np.interp(y, c["y"], c["centroid"][:, 2])])


def leg_radius(body: Body, side: str, y: float) -> float:
    c = body.curves[f"leg_{side}"]
    return _radius(float(np.interp(y, c["y"], c["area"])))


def _arms(sl: Slicer, body: Body, V: np.ndarray, F: np.ndarray | None = None, guide: dict | None = None) -> None:
    axes = arm_axes(V, body.crotch)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        line = _guide_line(guide, [f"wrist_{side}", f"elbow_{side}", f"shoulder_{side}"])
        d = np.asarray(axes[side]["direction"])
        c = axes[side]["centre"]
        mine = V[(sign * V[:, 0] > 0) & (V[:, 1] > body.crotch)]
        st = (mine - c) @ d
        tip_station = float(st.max())
        tip = mine[int(np.argmax(st))]
        # walk in from the fingertip; past the hand (the outer 30 % of the way to the body's middle) the walk stops where the arm's
        # loop joins the trunk: its area grows by more than JOIN in one step, its width past JOIN of the last ten's, it shrinks
        # below a third (the walk jumped to a small loop), its centre jumps by half the arm's width or leaves the arm's axis
        free = tip_station - 0.3 * (tip_station - float((np.array([0.0, c[1], c[2]]) - c) @ d))
        side_faces = np.where(sign * V[F].mean(axis=1)[:, 0] > 0)[0]
        stations, cents, areas, widths = [], [], [], []
        prev = tip.copy()
        s = tip_station - STEP
        while sign * (c + s * d)[0] > 0.0:
            loops = [l for l in sl.cut(c + s * d, d, side_faces) if l.area > 1e-7]
            if not loops:
                break
            ref = prev
            guided = False
            if line is not None:  # pictures first: the loop nearest the joints' line where it crosses this station
                st_line = (line - c) @ d
                if st_line.min() <= s <= st_line.max():
                    order = np.argsort(st_line)
                    ref = np.array([np.interp(s, st_line[order], line[order, k]) for k in range(3)])
                    guided = True
            pick = min(loops, key=lambda l: float(np.linalg.norm(l.centroid - ref)))
            if s < free and areas:
                # how far the loop's centre has left the arm: from the joints' own line where the pictures give it (an arm that
                # droops or bends at the elbow leaves the straight axis long before it reaches the trunk), else from the axis
                off_axis = (float(np.linalg.norm(pick.centroid - ref)) if guided
                            else float(np.linalg.norm((pick.centroid - c) - ((pick.centroid - c) @ d) * d)))
                if pick.area > JOIN * areas[-1] or pick.area < areas[-1] / 3.0 \
                        or np.linalg.norm(pick.centroid - prev) > 0.5 * widths[-1] \
                        or pick.width > JOIN * float(np.median(widths[-10:])) \
                        or off_axis > max(0.6 * float(np.median(widths[-10:])), 0.03):
                    break
            stations.append(s)
            cents.append(pick.centroid)
            areas.append(pick.area)
            widths.append(pick.width)
            prev = pick.centroid
            s -= STEP
        stations, cents, areas, widths = (np.array(x[::-1]) for x in (stations, cents, areas, widths))
        if len(stations) < 20:
            raise ValueError(f"The {'left' if sign > 0 else 'right'} arm could not be followed to its armpit.")
        body.curves[f"arm_{side}"] = {"station": stations, "centroid": cents, "area": areas, "width": widths, "origin": c, "axis": d}
        armpit = float(stations[0])
        length = tip_station - armpit
        # the wrist: the least width between 45 % of the arm in from the tip and the palm's widest (the hand's flare; the fingers
        # beyond it are narrower still, so they are never taken for the wrist)
        distal = stations > tip_station - 0.45 * length
        palm = np.where(distal)[0][int(np.argmax(widths[distal]))]
        window = distal & (stations < stations[palm])
        if guide and f"wrist_{side}" in guide:  # pictures first: the arm's section at the pictures' wrist
            k = int(np.argmin(np.abs(stations - float((np.asarray(guide[f"wrist_{side}"]) - c) @ d))))
        elif not window.any():
            raise ValueError(f"No wrist found on the {'left' if sign > 0 else 'right'} arm: the hand's widest section is where the "
                             "forearm should be.")
        else:
            k = np.where(window)[0][int(np.argmin(widths[window]))]
        body.points[f"wrist_raw_{side}"] = cents[k]
        body.sizes[f"wrist_{side}"] = _radius(areas[k])
        body.points[f"shoulder_raw_{side}"] = cents[0]
        last = [l for l in sl.cut(c + stations[0] * d, d, side_faces) if l.area > 1e-7]
        root = min(last, key=lambda l: float(np.linalg.norm(l.centroid - cents[0])))
        n, u, w = basis(d)
        seg = root.segments.reshape(-1, 2)
        world = c + stations[0] * d + seg[:, :1] * u + seg[:, 1:] * w
        body.points[f"armpit_{side}"] = world[int(np.argmin(world[:, 1]))]
        j = min(len(areas) - 1, 4)
        body.sizes[f"upperarm_{side}"] = _radius(float(np.median(areas[: j + 1])))
        body.points[f"fingertip_{side}"] = tip
        body.sizes[f"arm_length_{side}"] = length
        # the hand: what lies past the wrist
        wrist_station = float(stations[k])
        hand = mine[st > wrist_station]
        hc = hand.mean(axis=0)
        long_axis = (tip - cents[k]) / np.linalg.norm(tip - cents[k])  # wrist to fingertip
        rel = hand - hc
        flat = rel - np.outer(rel @ long_axis, long_axis)
        _, _, vt = np.linalg.svd(flat, full_matrices=False)
        width_axis = vt[0] - (vt[0] @ long_axis) * long_axis
        width_axis /= np.linalg.norm(width_axis)
        along = rel @ long_axis
        proximal = rel[along < np.percentile(along, 60)] @ width_axis
        thumb = width_axis if abs(proximal.max()) >= abs(proximal.min()) else -width_axis
        palm = sign * np.cross(long_axis, thumb)
        body.frames[f"hand_{side}"] = {"long": long_axis, "thumb": thumb, "palm": palm / np.linalg.norm(palm)}
        body.sizes[f"hand_length_{side}"] = float(np.linalg.norm(tip - body.points[f"wrist_raw_{side}"]))
        body.sizes[f"hand_width_{side}"] = float(np.percentile(rel @ width_axis, 98) - np.percentile(rel @ width_axis, 2))
        body.frames[f"arm_{side}"] = {"direction": d}


def arm_point(body: Body, side: str, station: float) -> np.ndarray:
    c = body.curves[f"arm_{side}"]
    return np.array([np.interp(station, c["station"], c["centroid"][:, i]) for i in range(3)])


def arm_station(body: Body, side: str, p: np.ndarray) -> float:
    c = body.curves[f"arm_{side}"]
    return float((np.asarray(p) - c["origin"]) @ c["axis"])


def arm_radius(body: Body, side: str, station: float) -> float:
    c = body.curves[f"arm_{side}"]
    return _radius(float(np.interp(station, c["station"], c["area"])))


def _trunk(sl: Slicer, body: Body) -> None:
    """The trunk's loop (around the middle line) from the crotch up to the lower shoulder."""
    top, crotch = body.top, body.crotch
    armpit_y = min(body.points["shoulder_raw_L"][1], body.points["shoulder_raw_R"][1])
    ys, fronts, widths, zc, mid_back, mid_front = [], [], [], [], [], []
    ref = None
    y = crotch + STEP
    while y < armpit_y:
        loops = sl.horizontal(y)
        probe = np.array([0.0, ref if ref is not None else np.mean([l.centroid[2] for l in loops if l.area > 0] or [0.0])])
        loop = _containing(loops, probe)
        if loop is not None:
            ys.append(y)
            fronts.append(float(loop.hi[1]))
            widths.append(float(loop.hi[0] - loop.lo[0]))
            zc.append(float(loop.centroid[2]))
            f = front_at(loop, 0.0)
            b = back_at(loop, 0.0)
            mid_front.append(f if f is not None else float(loop.hi[1]))
            mid_back.append(b if b is not None else float(loop.lo[1]))
            ref = float(loop.centroid[2])
        y += STEP
    body.curves["trunk"] = {"y": np.array(ys), "front": np.array(fronts), "width": np.array(widths), "z": np.array(zc),
                            "mid_back": np.array(mid_back), "mid_front": np.array(mid_front)}


def _trunk_and_head(sl: Slicer, body: Body, scene_mesh: tuple[np.ndarray, np.ndarray], chin_seen: float | None = None,
                    face_seen: dict[str, float] | None = None, jaw_first: bool = False) -> None:
    top, crotch = body.top, body.crotch
    shoulder_y = min(body.points["shoulder_raw_L"][1], body.points["shoulder_raw_R"][1])
    armpit_y = shoulder_y - 0.03
    t = body.curves["trunk"]
    below = t["y"] < armpit_y
    ys, fronts, widths, zc = t["y"][below], t["front"][below], t["width"][below], t["z"][below]
    upper = ys > crotch + 0.45 * (armpit_y - crotch)
    bust = int(np.where(upper)[0][int(np.argmax(fronts[upper]))])
    mid = (ys > crotch + 0.1 * (ys[bust] - crotch)) & (ys < ys[bust] - 0.05 * (ys[bust] - crotch))
    waist = int(np.where(mid)[0][int(np.argmin(widths[mid]))])
    low = (ys > crotch) & (ys < ys[waist])
    hips = int(np.where(low)[0][int(np.argmax(widths[low]))])
    body.levels.update({"bust": float(ys[bust]), "waist": float(ys[waist]), "hips": float(ys[hips])})
    under = (ys > ys[waist]) & (ys < ys[bust] - 0.03)
    under_front = float(np.min(fronts[under])) if under.any() else float(fronts[waist])
    body.sizes["bust_prominence"] = float(fronts[bust] - under_front)
    body.sizes["waist_width"] = float(widths[waist])
    body.sizes["hip_width"] = float(widths[hips])
    # neck and head: the smallest loop around the axis
    ref = float(zc[-1]) if len(zc) else 0.0
    hy, harea, hfront, hz, hwidth = [], [], [], [], []
    y = shoulder_y
    while y < top - STEP:
        loop = _containing(sl.horizontal(y), np.array([0.0, ref]))
        if loop is not None:
            f = front_at(loop, 0.0)
            hy.append(y)
            harea.append(loop.area)
            hfront.append(f if f is not None else loop.hi[1])
            hz.append(float(loop.centroid[2]))
            hwidth.append(float(loop.hi[0] - loop.lo[0]))
            ref = float(loop.centroid[2])
        y += STEP
    hy, harea, hfront, hz, hwidth = map(np.array, (hy, harea, hfront, hz, hwidth))
    win = hy < shoulder_y + 0.5 * (top - shoulder_y)
    if chin_seen is not None:
        # pictures first: the neck lies below the chin the front view shows (a bull neck's least section is up at the jaw)
        under = win & (hy < chin_seen - 0.005)
        if int(under.sum()) >= 3:
            win = under
    k = int(np.where(win)[0][int(np.argmin(harea[win]))])
    neck_y = float(hy[k])
    body.points["neck_raw"] = np.array([0.0, neck_y, hz[k]])
    body.sizes["neck"] = _radius(float(harea[k]))
    body.curves["head"] = {"y": hy, "area": harea, "front": hfront, "z": hz}
    above = hy >= neck_y
    py, pf = hy[above], hfront[above]
    # the chin: the top of the largest single rise of the profile from the neck up (the jaw's underside)
    rise = np.diff(pf)
    w = py[1:] < neck_y + 0.45 * (top - neck_y)
    candidates = np.where(w)[0][np.argsort(rise[w])[::-1]] + 1

    def face_above(c: int) -> tuple[float, int, float | None]:
        """The face a chin at profile index `c` would have: where it ends, its nose tip's index, and a nose's overhang."""
        chin_y = float(py[c])
        # the face ends where the profile steps forward (hair over the forehead) or half way to the top
        end = chin_y + 0.5 * (top - chin_y)
        overhang = None
        for i in range(c + 3, len(py)):
            if pf[i] - pf[i - 1] > OVERHANG * (top - chin_y):
                # a wide step is hair over the face; a narrow one (the face beside it well behind) is a nose hanging over the lip
                loop = _containing(sl.horizontal(float(py[i])), np.array([0.0, float(np.interp(py[i], hy, hz))]))
                sides = [front_at(loop, x) for x in (-NOSE_SIDE, NOSE_SIDE)] if loop is not None else []
                if sides and all(f is not None and f < pf[i] - NOSE_STEP for f in sides):
                    overhang = float(py[i])
                    continue
                end = min(end, float(py[i - 1]))
                break
        inside = (py > chin_y + 0.01) & (py <= end)
        if not inside.any():
            return end, c, overhang
        return end, int(np.where(inside)[0][int(np.argmax(pf[inside]))]), overhang

    # a chin has a face above it. On a heavy jaw that runs into a thick neck the largest rise is the lip's or the nose's
    # underside, and the "face" above that is a centimetre tall: the largest rise whose nose tip stands at least CHIN_NOSE of
    # the way up to the top is the chin (the largest of all when none does)
    c = int(candidates[0])
    end, n, overhang = face_above(c)
    jaw_missed = False
    if chin_seen is not None and neck_y < chin_seen < top - 0.25 * (top - neck_y):
        # pictures first: the step of the profile nearest the height the front view shows the chin at; a heavy jaw that has no
        # step there or near it takes the picture's own height
        k, far = int(candidates[0]), abs(float(py[int(candidates[0])]) - chin_seen)
        if rise[k - 1] >= CHIN_STEP and (CHIN_NEAR * (top - neck_y) < far or jaw_first) and far <= CHIN_FAR * (top - neck_y):
            # the profile's largest step is a jaw's underside and the picture's chin misses it by more than a step's tolerance,
            # but not by far: the sculpt gives the face its shape (the pictures only say which step is which), and its chin is
            # measured on it (`menton`)
            c, jaw_missed = k, True
        else:
            near = [int(k) for k in candidates[:12] if abs(py[k] - chin_seen) <= CHIN_NEAR * (top - neck_y)]
            c = min(near, key=lambda k: abs(float(py[k]) - chin_seen)) if near else int(np.argmin(np.abs(py - chin_seen)))
        end, n, overhang = face_above(c)
        body.source["chin"] = "geometry" if jaw_missed else "pictures"
    else:
        for candidate in candidates[:8]:
            found = face_above(int(candidate))
            if py[found[1]] - py[candidate] >= CHIN_NOSE * (top - py[candidate]):
                c, (end, n, overhang) = int(candidate), found
                break
    chin_y = float(py[c])
    chin_front = None
    if jaw_missed:
        measured = menton(scene_mesh, chin_y, float(rise[c - 1]))
        if measured is not None:
            chin_y, chin_front = measured
        body.levels["chin_picture_off"] = float(chin_seen - chin_y)  # how far the picture's chin lies from the sculpt's own
    # pictures first, as for the chin: the nose tip is the profile's most forward point between the mouth and the eye line the
    # front view shows. The most forward point of the whole face is the brow on a stylised head (a round forehead over a small
    # nose), and a face measured from there is half as tall again
    seen = face_seen or {}
    mouth_seen, eyes_seen, nose_seen = seen.get("mouth"), seen.get("eyes"), seen.get("nose_tip")
    between = None
    if mouth_seen is not None and eyes_seen is not None and chin_y < mouth_seen < eyes_seen < top:
        span = eyes_seen - mouth_seen
        between = (py > mouth_seen + NOSE_BETWEEN[0] * span) & (py < eyes_seen - NOSE_BETWEEN[1] * span)
    elif nose_seen is not None and chin_y + 0.01 < nose_seen < top:
        between = (py > chin_y + 0.01) & (np.abs(py - nose_seen) <= NOSE_NEAR * (top - chin_y))
    if between is not None and between.any():
        n = int(np.where(between)[0][int(np.argmax(pf[between]))])
        body.source["nose_tip"] = "pictures"
    if chin_front is None:
        chin_front = float(np.interp(chin_y + 0.008, py, pf))
    body.points["chin"] = np.array([0.0, chin_y, chin_front])
    if overhang is not None:
        body.levels["nose_overhang"] = overhang
    body.levels["face_end"] = end
    body.points["nose_tip"] = np.array([0.0, py[n], pf[n]])
    w = (py > py[n] + 0.005) & (py <= max(end, py[n] + 0.01)) & (py < py[n] + 0.35 * (top - py[n]))
    if eyes_seen is not None and py[n] + 0.005 < eyes_seen < top:
        # the nasion is the eye line's: the deepest point of the profile between the nose and just over the eyes the pictures show
        held = w & (py <= eyes_seen + BROW_ABOVE * (top - chin_y))
        if held.any():
            w = held
            body.source["nasion"] = "pictures"
    if w.any():
        m = int(np.where(w)[0][int(np.argmin(pf[w]))])
        body.points["nasion"] = np.array([0.0, py[m], pf[m]])
    else:
        body.points["nasion"] = np.array([0.0, py[n] + 0.02, pf[n] - 0.015])
        body.source["nasion"] = "prior"
        body.confidence["nasion"] = 0.3
    w = (py > chin_y + 0.3 * (py[n] - chin_y)) & (py < py[n] - 0.3 * (py[n] - chin_y))
    if w.any():  # the lips: the most forward point between the fold above the chin and the nose
        m = int(np.where(w)[0][int(np.argmax(pf[w]))])
        body.points["mouth"] = np.array([0.0, py[m], pf[m]])
    else:
        body.points["mouth"] = 0.5 * (body.points["chin"] + body.points["nose_tip"])
        body.source["mouth"] = "prior"
        body.confidence["mouth"] = 0.3
    body.sizes["jaw_width"] = float(np.interp(chin_y + 0.4 * (py[n] - chin_y), hy, hwidth))
    if "nose_overhang" in body.levels:  # a nose hanging over the lips hides the mouth from the profile
        body.confidence["mouth"] = 0.4
    body.points["vertex"] = np.array([0.0, top, float(np.interp(top - 0.01, hy, hz))])
    body.sizes["face_height"] = float(body.points["nasion"][1] - chin_y)
    body.sizes["head_height"] = float(top - chin_y)
    _eyes(body, scene_mesh)


def _eyes(body: Body, mesh: tuple[np.ndarray, np.ndarray]) -> None:
    """The two most recessed points of the face's front depth around the eye line, a smooth quadratic surface taken away."""
    import open3d as o3d

    V, F = mesh
    nasion, nose, chin = body.points["nasion"], body.points["nose_tip"], body.points["chin"]
    face_h = max(float(nasion[1] - chin[1]), 0.02)
    half = 0.5 * float(body.sizes.get("jaw_width", 1.1 * face_h))
    y0, y1 = float(nose[1]), float(nasion[1] + 0.4 * face_h)
    step = 0.001
    xs = np.arange(-half, half + step / 2, step)
    ys = np.arange(y0, y1 + step / 2, step)
    gx, gy = np.meshgrid(xs, ys)
    scene = o3d.t.geometry.RaycastingScene()
    near = (np.abs(V[:, 0]) < 2 * half) & (V[:, 1] > y0 - 0.05) & (V[:, 1] < y1 + 0.05)
    keep = near[F].all(axis=1)
    if keep.sum() < 100:
        return
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F[keep].astype(np.uint32)))
    z0 = float(V[:, 2].max()) + 0.5
    rays = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z0), np.zeros(gx.size), np.zeros(gx.size), -np.ones(gx.size)], axis=1)
    t = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
    z = (z0 - t).reshape(gx.shape)
    ok = np.isfinite(z) & (z > nasion[2] - 0.45 * face_h)
    if ok.sum() < 50:
        return
    X = np.stack([np.ones(ok.sum()), gx[ok], gy[ok], gx[ok] ** 2, gx[ok] * gy[ok], gy[ok] ** 2], axis=1)
    coef = np.linalg.lstsq(X, z[ok], rcond=None)[0]
    for _ in range(2):
        res = z[ok] - X @ coef
        w = 1.0 / np.maximum(np.abs(res) / 0.002, 1.0)
        coef = np.linalg.lstsq(X * w[:, None], z[ok] * w, rcond=None)[0]
    full = np.stack([np.ones(gx.size), gx.ravel(), gy.ravel(), gx.ravel() ** 2, gx.ravel() * gy.ravel(), gy.ravel() ** 2], axis=1)
    residual = np.where(ok, z - (full @ coef).reshape(gx.shape), np.inf)
    from scipy.ndimage import uniform_filter

    filled = np.where(np.isfinite(residual), residual, 0.0)
    smooth = uniform_filter(filled, size=5)
    band = (gy > nose[1] + 0.3 * (nasion[1] - nose[1])) & (gy < nasion[1] + 0.3 * face_h) & ok
    for side, sign in (("L", 1.0), ("R", -1.0)):
        region = band & (sign * gx > EYE_SPREAD[0] * half) & (sign * gx < EYE_SPREAD[1] * half)
        if not region.any():
            continue
        vals = np.where(region, smooth, np.inf)
        i = np.unravel_index(int(np.argmin(vals)), vals.shape)
        depth = -float(vals[i])
        body.sizes[f"eye_depth_{side}"] = depth
        if depth >= EYE_DIP:
            # the eye's extent: from the deepest point (on a stylised face often the inner corner) outward along its row while
            # the recess stays deeper than EYE_EXTENT of the deepest; the eye's centre is the middle of that run
            rows = np.abs(gy[:, 0] - gy[i]) <= 0.004
            profile = np.min(np.where(region[rows], smooth[rows], np.inf), axis=0)
            j = i[1]
            k = j
            while 0 <= k + int(sign) < len(xs) and profile[k + int(sign)] < -EYE_EXTENT * depth:
                k += int(sign)
            x0, x1 = sorted((float(xs[j]), float(xs[k])))
            centre_x = 0.5 * (x0 + x1)
            centre_z = float(z[i[0], int(round((centre_x - xs[0]) / step))])
            body.points[f"eye_{side}"] = np.array([centre_x, float(gy[i]), centre_z if np.isfinite(centre_z) else float(z[i])])
            body.sizes[f"eye_width_{side}"] = x1 - x0 + step
            body.confidence[f"eye_{side}"] = float(min(1.0, (depth - EYE_DIP) / 0.003 + 0.5))


def measure(V: np.ndarray, F: np.ndarray, guide: dict[str, np.ndarray] | None = None, *, chin_seen: float | None = None,
            face_seen: dict[str, float] | None = None, jaw_first: bool = False) -> Body:
    """The raw features of a standing biped (character frame, closed, outward wound). `guide`: joints triangulated from the
    pictures (`keypoints.triangulate`, names like `knee_L`): the legs' and arms' sections are then followed along them and the
    ankles and wrists taken at them (pictures first); a crotch the rule cannot find comes from the hips and knees. `chin_seen`:
    the height the front view's face points put the chin at (`keypoints.cast`), which says which step of the head's profile
    is the jaw's underside (a heavy jaw's largest step is its lip). `face_seen`: the heights the same points put the mouth
    (`mouth`), the eye line (`eyes`) and the nose tip (`nose_tip`) at: the nose is the profile's most forward point between the
    mouth and the eyes (NOSE_BETWEEN; near the seen tip, NOSE_NEAR, when only that is seen), never a brow that stands farther
    forward, and the nasion lies no higher over the eye line than BROW_ABOVE. `jaw_first`: the profile's largest step, when it is a
    jaw's underside (CHIN_STEP) within CHIN_FAR of the seen chin, is the chin however near the seen chin another step of the profile
    lies (the head ring's picture draws the face a centimetre off the sculpt's, near enough to a smaller step to pick it), and the
    chin is then measured on the sculpt (`menton`)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    sl = Slicer(V, F)
    top = float(V[:, 1].max())
    try:
        crotch = crotch_height(sl, top)
        source = "geometry"
    except ValueError:
        if not guide or not all(f"{j}_{s}" in guide for j in ("hip", "knee") for s in "LR"):
            raise
        hip = 0.5 * (guide["hip_L"][1] + guide["hip_R"][1])
        knee = 0.5 * (guide["knee_L"][1] + guide["knee_R"][1])
        crotch = float(hip - CROTCH_BELOW_HIP * (hip - knee))
        source = "pictures"
    body = Body(top=top, crotch=crotch)
    body.source["crotch"] = source
    _legs(sl, body, V, guide)
    _arms(sl, body, V, F, guide)
    _trunk(sl, body)
    _trunk_and_head(sl, body, (V, F), chin_seen, face_seen, jaw_first)
    for name in body.points:
        body.source.setdefault(name, "geometry")
        body.confidence.setdefault(name, 1.0)
    return body


# ------------------------------------------------------------------------------------------------- joints from the carrier's rules

SPINE = ("spine04", "spine03", "spine02", "spine01")
JOINTS = ("pelvis", "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R", "ball_L", "ball_R", "shoulder_L", "shoulder_R",
          "elbow_L", "elbow_R", "wrist_L", "wrist_R", "neck", "skull")
BONE_OF = {"pelvis": "root", "hip": "upperleg01", "knee": "lowerleg01", "ankle": "foot", "ball": "toe3-1", "shoulder": "upperarm01",
           "elbow": "lowerarm01", "wrist": "wrist", "neck": "neck01", "skull": "head",
           **{b: b for b in ("spine04", "spine03", "spine02", "spine01")}}


def bone_of(joint: str) -> str:
    base, _, side = joint.partition("_")
    return BONE_OF[base] + (f".{side}" if side else "")


def _unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, np.float64) / max(float(np.linalg.norm(v)), 1e-12)


def across(slicer: Slicer, p: np.ndarray, axis: np.ndarray) -> dict | None:
    """The mold's section through p across a limb's `axis` (the loop nearest p, None when none is within MEDIAL_REACH of its
    radius): its radius, and its extent from p along the section's front (+z made square to the axis; +y for a limb that points
    forward) and side (front x axis): {"radius", "front": (lo, hi), "side": (lo, hi), "frontDir", "sideDir"}."""
    axis = _unit(axis)
    loops = [l for l in slicer.cut(p, axis) if l.area > 1e-7]
    if not loops:
        return None
    best = min(loops, key=lambda l: float(np.linalg.norm(l.centroid - p)))
    if np.linalg.norm(best.centroid - p) > MEDIAL_REACH * _radius(best.area):
        return None
    n, u, w = basis(axis)
    pts = best.segments.reshape(-1, 2)
    rel = pts[:, :1] * u + pts[:, 1:] * w  # the loop from p, in the plane
    front = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    if np.linalg.norm(front) < 0.3:
        front = np.array([0.0, 1.0, 0.0]) - axis[1] * axis
    front = _unit(front)
    side = np.cross(axis, front)
    pf, ps = rel @ front, rel @ side
    return {"radius": _radius(best.area), "front": (float(pf.min()), float(pf.max())), "side": (float(ps.min()), float(ps.max())),
            "frontDir": front, "sideDir": side}


def seat(slicer: Slicer, p: np.ndarray, axis: np.ndarray, behind: float) -> np.ndarray:
    """p moved in the plane across `axis` to where anatomy puts a joint in the mold's section there: side to side at the
    section's middle, front to back `behind` of its half depth behind the middle (BEHIND). Unchanged where no section is near."""
    s = across(slicer, p, axis)
    if s is None:
        return np.asarray(p, np.float64)
    (f0, f1), (s0, s1) = s["front"], s["side"]
    return np.asarray(p, np.float64) + (0.5 * (f0 + f1) - behind * 0.5 * (f1 - f0)) * s["frontDir"] + 0.5 * (s0 + s1) * s["sideDir"]


def seat_offset(slicer: Slicer, p: np.ndarray, axis: np.ndarray, behind: float) -> dict | None:
    """How far p lies from where `seat` would put it: millimetres front to back (+: in front) and side to side, and the whole
    distance as a share of the section's radius."""
    s = across(slicer, p, axis)
    if s is None:
        return None
    (f0, f1), (s0, s1) = s["front"], s["side"]
    front = -(0.5 * (f0 + f1) - behind * 0.5 * (f1 - f0))
    side = -0.5 * (s0 + s1)
    return {"frontMm": front * 1000.0, "sideMm": side * 1000.0, "share": float(np.hypot(front, side)) / max(s["radius"], 1e-9),
            "radiusMm": s["radius"] * 1000.0}


def arm_line(m: Body, side: str, shoulder: np.ndarray, elbow: np.ndarray) -> np.ndarray:
    """The shoulder moved onto the upper arm's centre line at its own station: the line through the arm's sections' centres
    ARM_LINE of the way from the shoulder to the elbow (least squares, each coordinate along the arm's axis). Unchanged when
    fewer than four sections lie there."""
    c = m.curves[f"arm_{side}"]
    s0, s1 = arm_station(m, side, shoulder), arm_station(m, side, elbow)
    lo, hi = s0 + ARM_LINE[0] * (s1 - s0), s0 + ARM_LINE[1] * (s1 - s0)
    pick = (c["station"] >= min(lo, hi)) & (c["station"] <= max(lo, hi))
    if pick.sum() < 4:
        return np.asarray(shoulder, np.float64)
    st, cen = c["station"][pick], c["centroid"][pick]
    A = np.stack([np.ones(len(st)), st], axis=1)
    coef = np.linalg.lstsq(A, cen, rcond=None)[0]
    return coef[0] + coef[1] * s0


def even(m: Body, out: dict[str, np.ndarray]) -> None:
    """Both sides' limb joints at one place along their own limbs (in place): each wrist the two sides' mean distance in from
    its own fingertip, each elbow the mean share of the way from its shoulder to its wrist, each knee the mean share of the
    height from its ankle to its hip, every joint on its own limb's section there. A sculpt's two limbs decide where each side's
    joints lie across them (a drawn arm swung a little forward keeps its bones inside it); where they lie along them is one
    answer for both, since pictures and rules read each side's joints with a few centimetres of noise along a limb
    (a picture's wrist 18 mm farther out on one arm whose fingertips the mold has alike)."""
    tip = {s: arm_station(m, s, m.points[f"fingertip_{s}"]) for s in ("L", "R")}
    inward = float(np.mean([tip[s] - arm_station(m, s, out[f"wrist_{s}"]) for s in ("L", "R")]))
    for s in ("L", "R"):
        out[f"wrist_{s}"] = arm_point(m, s, tip[s] - inward)
    shares = {}
    for s in ("L", "R"):
        ss, ws = arm_station(m, s, out[f"shoulder_{s}"]), arm_station(m, s, out[f"wrist_{s}"])
        shares[s] = (ss, ws, (arm_station(m, s, out[f"elbow_{s}"]) - ss) / (ws - ss))
    share = float(np.mean([v[2] for v in shares.values()]))
    for s, (ss, ws, _) in shares.items():
        out[f"elbow_{s}"] = arm_point(m, s, ss + share * (ws - ss))
    rise = {s: (out[f"ankle_{s}"][1], out[f"hip_{s}"][1]) for s in ("L", "R")}
    share = float(np.mean([(out[f"knee_{s}"][1] - a) / (h - a) for s, (a, h) in rise.items()]))
    for s, (a, h) in rise.items():
        out[f"knee_{s}"] = leg_point(m, s, a + share * (h - a))


def joints(m: Body, c: Body, truth: dict[str, np.ndarray], pictures: dict[str, np.ndarray] | None = None,
           rules: dict[str, np.ndarray] | None = None, slicer: Slicer | None = None, symmetric: bool = False) -> dict[str, np.ndarray]:
    """The mold's joint centres: its raw points plus the carrier's offsets (truth minus the carrier's raw points) scaled by the local
    size ratios; knees and elbows at the carrier's proportions along the limbs; the ankle at the crease the carrier's share of its
    own crease lower. With `pictures` (`picture_joints`) the limbs'
    joints are the pictures' (pictures first) and the rules only fill what the pictures lack; a rule that comes out empty
    is left out when the pictures have that joint. With `slicer` (the mold's) each knee and elbow, from either, is then put
    where anatomy puts it across its limb (`seat`, BEHIND) and each shoulder on its upper arm's centre line (`arm_line`). With
    `symmetric` each limb joint's place along its own limb is the two sides' mean first (`even`).
    `rules`, when given, receives every rule's own answer (for the report)."""
    pictures = pictures or {}
    rules = {} if rules is None else rules
    out: dict[str, np.ndarray] = {}

    def place(name: str, rule) -> None:
        try:
            rules[name] = np.asarray(rule(), np.float64)
        except (ValueError, KeyError, IndexError, ZeroDivisionError):
            if name not in pictures:
                raise
        out[name] = np.asarray(pictures[name], np.float64) if name in pictures else rules[name]

    for s in ("L", "R"):
        # the ankle: the middle of the column at the crease (ankle_raw), lowered by the carrier's own share of its crease (its
        # talocrural centre lies that far under the crease the same rule finds on it: the malleoli's tips, just below the joint line)
        place(f"ankle_{s}", lambda s=s: m.points[f"ankle_raw_{s}"] * np.array([1.0, truth[f"ankle_{s}"][1] / c.points[f"ankle_raw_{s}"][1], 1.0]))
        place(f"hip_{s}", lambda s=s: m.points[f"hip_raw_{s}"] + m.sizes[f"thigh_{s}"] / c.sizes[f"thigh_{s}"]
              * (truth[f"hip_{s}"] - c.points[f"hip_raw_{s}"]))

        def knee(s=s):
            # the knee: the carrier's share of the height from ankle to hip, on the leg's axis, plus its offset from that axis
            ca, ch = truth[f"ankle_{s}"][1], truth[f"hip_{s}"][1]
            share = (truth[f"knee_{s}"][1] - ca) / (ch - ca)
            cy = truth[f"knee_{s}"][1]
            ky = out[f"ankle_{s}"][1] + share * (out[f"hip_{s}"][1] - out[f"ankle_{s}"][1])
            k = leg_radius(m, s, ky) / leg_radius(c, s, cy)
            return leg_point(m, s, ky) + k * (truth[f"knee_{s}"] - leg_point(c, s, cy))

        place(f"knee_{s}", knee)

        def ball(s=s):
            # the ball of the foot: the carrier's share from heel to toe tip, its height the carrier's share of the foot's top there
            cl = c.sizes[f"foot_length_{s}"]
            share_z = (truth[f"ball_{s}"][2] - c.points[f"heel_{s}"][2]) / cl
            cz = c.curves[f"foot_{s}"]
            share_y = truth[f"ball_{s}"][1] / float(np.interp(truth[f"ball_{s}"][2], cz["z"], np.nan_to_num(cz["top"], nan=truth[f"ankle_{s}"][1])))
            share_x = (truth[f"ball_{s}"][0] - truth[f"ankle_{s}"][0]) / c.sizes[f"foot_width_{s}"]
            bz = m.points[f"heel_{s}"][2] + share_z * m.sizes[f"foot_length_{s}"]
            mz = m.curves[f"foot_{s}"]
            top_here = float(np.interp(bz, mz["z"], np.nan_to_num(mz["top"], nan=out[f"ankle_{s}"][1])))
            return np.array([out[f"ankle_{s}"][0] + share_x * m.sizes[f"foot_width_{s}"], share_y * top_here, bz])

        place(f"ball_{s}", ball)
        place(f"shoulder_{s}", lambda s=s: m.points[f"shoulder_raw_{s}"] + m.sizes[f"upperarm_{s}"] / c.sizes[f"upperarm_{s}"]
              * (truth[f"shoulder_{s}"] - c.points[f"shoulder_raw_{s}"]))
        place(f"wrist_{s}", lambda s=s: m.points[f"wrist_raw_{s}"] + m.sizes[f"wrist_{s}"] / c.sizes[f"wrist_{s}"]
              * (truth[f"wrist_{s}"] - c.points[f"wrist_raw_{s}"]))

        def elbow(s=s):
            cs, cw = arm_station(c, s, truth[f"shoulder_{s}"]), arm_station(c, s, truth[f"wrist_{s}"])
            ce = arm_station(c, s, truth[f"elbow_{s}"])
            share = (ce - cs) / (cw - cs)
            ms, mw = arm_station(m, s, out[f"shoulder_{s}"]), arm_station(m, s, out[f"wrist_{s}"])
            me = ms + share * (mw - ms)
            k = arm_radius(m, s, me) / arm_radius(c, s, ce)
            return arm_point(m, s, me) + k * (truth[f"elbow_{s}"] - arm_point(c, s, ce))

        place(f"elbow_{s}", elbow)
    if symmetric:
        even(m, out)
    if slicer is not None:
        for s in ("L", "R"):
            # the knee where anatomy puts it across the leg; the shoulder on the upper arm's centre line (the humerus is straight
            # and runs along its middle: its head's centre lies on that line where the arm meets the trunk, not at the top of the
            # shoulder where a picture's point sits), and the elbow where anatomy puts it across the arm
            h, k, a = out[f"hip_{s}"], out[f"knee_{s}"], out[f"ankle_{s}"]
            out[f"knee_{s}"] = seat(slicer, k, _unit(h - k) + _unit(k - a), BEHIND["knee"])
            sh, el, wr = out[f"shoulder_{s}"], out[f"elbow_{s}"], out[f"wrist_{s}"]
            out[f"shoulder_{s}"] = sh = arm_line(m, s, sh, el)
            out[f"elbow_{s}"] = seat(slicer, el, _unit(el - sh) + _unit(wr - el), BEHIND["elbow"])
    # the pelvis: the carrier's offset from the hips' middle, scaled by the hips' spacing
    mh, ch = 0.5 * (out["hip_L"] + out["hip_R"]), 0.5 * (truth["hip_L"] + truth["hip_R"])
    k = float(np.linalg.norm(out["hip_L"] - out["hip_R"]) / np.linalg.norm(truth["hip_L"] - truth["hip_R"]))
    out["pelvis"] = mh + k * (truth["pelvis"] - ch)
    # the neck's base: the carrier's share from the shoulders' height to the neck's least section, its offset scaled by the neck
    k = m.sizes["neck"] / c.sizes["neck"]
    csy = 0.5 * (truth["shoulder_L"][1] + truth["shoulder_R"][1])
    msy = 0.5 * (out["shoulder_L"][1] + out["shoulder_R"][1])
    share = (truth["neck"][1] - csy) / (c.points["neck_raw"][1] - csy)
    ny = msy + share * (m.points["neck_raw"][1] - msy)
    out["neck"] = np.array([0.0, ny, m.points["neck_raw"][2] + k * (truth["neck"][2] - c.points["neck_raw"][2])])
    # the skull's joint: the carrier's share from the neck's least section to the chin, offset from the neck's axis
    share = (truth["skull"][1] - c.points["neck_raw"][1]) / (c.points["chin"][1] - c.points["neck_raw"][1])
    sy = m.points["neck_raw"][1] + share * (m.points["chin"][1] - m.points["neck_raw"][1])
    if not m.points["chin"][1] <= sy <= m.top - 0.25 * (m.top - m.points["chin"][1]):
        # the neck's least section sits far below the chin (hair round the neck): the carrier's height above its chin instead,
        # scaled by the neck's girth
        sy = m.points["chin"][1] + float(np.clip(k, 0.7, 1.4)) * (truth["skull"][1] - c.points["chin"][1])
    out["skull"] = np.array([0.0, sy, m.points["neck_raw"][2] + k * (truth["skull"][2] - c.points["neck_raw"][2])])
    # the spine: each vertebra's joint at the carrier's share of the way from the pelvis up to the neck's base, and at its share
    # of the trunk's depth (back to front at the middle line, where the bust cannot reach) there
    def depth(body: Body, y: float) -> tuple[float, float]:
        t = body.curves["trunk"]
        return float(np.interp(y, t["y"], t["mid_back"])), float(np.interp(y, t["y"], t["mid_front"]))

    for name in SPINE:
        p = truth[name]
        share = (p[1] - truth["pelvis"][1]) / (truth["neck"][1] - truth["pelvis"][1])
        cb, cf = depth(c, float(p[1]))
        dz = (p[2] - cb) / (cf - cb)
        y = out["pelvis"][1] + share * (out["neck"][1] - out["pelvis"][1])
        mb, mf = depth(m, float(y))
        out[name] = np.array([out["pelvis"][0], y, mb + dz * (mf - mb)])
    return out


def _depth_middle(mesh: tuple[np.ndarray, np.ndarray], scene, p: np.ndarray) -> np.ndarray:
    """p with its depth moved to the middle of the mold's front and back at its (x, y) (unchanged where a ray misses)."""
    import open3d as o3d

    V = mesh[0]
    far = float(np.ptp(V[:, 2])) + 1.0
    zc = float(V[:, 2].mean())
    rays = np.array([[p[0], p[1], zc + far, 0, 0, -1], [p[0], p[1], zc - far, 0, 0, 1]], np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    if not np.isfinite(t).all():
        return np.asarray(p, np.float64)
    front, back = zc + far - float(t[0]), zc - far + float(t[1])
    return np.array([p[0], p[1], 0.5 * (front + back)])


def medial(slicer: Slicer, p: np.ndarray, axis: np.ndarray) -> np.ndarray | None:
    """The centre of the mold's section through p across the limb's `axis` (the loop nearest p), or None when no section is
    within MEDIAL_REACH of its radius from p."""
    loops = [l for l in slicer.cut(p, axis) if l.area > 1e-7]
    if not loops:
        return None
    best = min(loops, key=lambda l: float(np.linalg.norm(l.centroid - p)))
    if np.linalg.norm(best.centroid - p) > MEDIAL_REACH * _radius(best.area):
        return None
    return best.centroid


def screen(guide: dict[str, np.ndarray], height: float, crotch: float | None) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The pictures' joints that pass the body's measurable rules, and why the others do not: an ankle at most ANKLE_MAX of the
    height above the floor, a hip between the crotch and HIP_ABOVE_CROTCH above it, a knee (an elbow) within SHARE_RANGE of the
    way between its neighbours. A detector trained on real people puts a stylised long leg's knee and ankle too high; those
    are caught here and the rules place them. A joint is kept only with its other side (a body's two sides come from one
    source)."""
    g = {k: np.asarray(v, np.float64) for k, v in guide.items()}
    why: dict[str, str] = {}
    for s in ("L", "R"):
        if f"ankle_{s}" in g and g[f"ankle_{s}"][1] > ANKLE_MAX * height:
            why[f"ankle_{s}"] = f"seen {g[f'ankle_{s}'][1]:.2f} m above the floor, higher than an ankle can be"
        if f"hip_{s}" in g and crotch is not None and not crotch <= g[f"hip_{s}"][1] <= crotch + HIP_ABOVE_CROTCH * height:
            why[f"hip_{s}"] = f"seen at {g[f'hip_{s}'][1]:.2f} m, not just above the crotch ({crotch:.2f} m)"
        for joint, low, high in (("knee", "ankle", "hip"), ("elbow", "wrist", "shoulder")):
            j = f"{joint}_{s}"
            if j not in g:
                continue
            a = g.get(f"{low}_{s}") if f"{low}_{s}" not in why else None
            b = g.get(f"{high}_{s}") if f"{high}_{s}" not in why else None
            if joint == "knee":
                a = a if a is not None else np.array([0.0, 0.045 * height, 0.0])
                b = b if b is not None else (np.array([0.0, crotch + 0.04 * height, 0.0]) if crotch is not None else None)
            if a is None or b is None:
                continue
            span = float(np.linalg.norm(b - a))
            share = float(np.linalg.norm(g[j] - a)) / max(span, 1e-6) if joint == "elbow" else float((g[j][1] - a[1]) / max(b[1] - a[1], 1e-6))
            if not SHARE_RANGE[0] <= share <= SHARE_RANGE[1]:
                why[j] = f"seen {share * 100:.0f} % of the way from the {low} to the {high}"
    for name in list(why):
        base, _, side = name.rpartition("_")
        other = f"{base}_{'R' if side == 'L' else 'L'}"
        if other in g and other not in why:
            why[other] = "its other side was not seen right"
    for name in g:
        base, _, side = name.rpartition("_")
        if side in ("L", "R") and f"{base}_{'R' if side == 'L' else 'L'}" not in g and name not in why:
            why[name] = "only one side was seen"
    return {k: v for k, v in g.items() if k not in why}, why


def picture_joints(mesh: tuple[np.ndarray, np.ndarray], guide: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The joints from the pictures (`guide`: triangulated), each moved to the middle of the limb it lies in: knees, ankles,
    elbows and wrists to the centre of the mold's section across the limb's axis (hip to ankle, shoulder to wrist); shoulders and
    hips, where the limb joins the trunk and no section is the limb's own, to the middle of the mold's depth at their height.
    Returns the joints and how each was placed (`section`, `depth` or `as seen` when no section was near)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(mesh[0].astype(np.float32)), o3d.core.Tensor(mesh[1].astype(np.uint32)))
    slicer = Slicer(*mesh)
    out: dict[str, np.ndarray] = {}
    how: dict[str, str] = {}
    g = {k: np.asarray(v, np.float64) for k, v in guide.items()}

    def axis(a: str, b: str, default: np.ndarray) -> np.ndarray:
        if a in g and b in g and np.linalg.norm(g[a] - g[b]) > 1e-3:
            return (g[a] - g[b]) / np.linalg.norm(g[a] - g[b])
        return default

    for s, sign in (("L", 1.0), ("R", -1.0)):
        down = np.array([0.0, 1.0, 0.0])
        out_arm = np.array([sign, 0.0, 0.0])
        for joint, ax in ((f"knee_{s}", axis(f"hip_{s}", f"ankle_{s}", down)), (f"ankle_{s}", axis(f"knee_{s}", f"ankle_{s}", down)),
                          (f"elbow_{s}", axis(f"wrist_{s}", f"shoulder_{s}", out_arm)),
                          (f"wrist_{s}", axis(f"wrist_{s}", f"elbow_{s}", out_arm))):
            if joint not in g:
                continue
            c = medial(slicer, g[joint], ax)
            out[joint], how[joint] = (c, "section") if c is not None else (g[joint], "as seen")
        for joint in (f"shoulder_{s}", f"hip_{s}"):
            if joint in g:
                out[joint], how[joint] = _depth_middle(mesh, scene, g[joint]), "depth"
    return out, how


def to_json(body: Body, joint_points: dict[str, np.ndarray]) -> dict:
    """landmarks.json (`aistudio.grow.landmarks/1`)."""
    points = {}
    for name, p in body.points.items():
        if "_raw_" in name or name.endswith("_raw"):
            continue
        points[name] = {"p": [float(x) for x in p], "source": body.source.get(name, "geometry"),
                        "confidence": float(body.confidence.get(name, 1.0)), "kind": "surface"}
    for name, p in joint_points.items():
        points[name] = {"p": [float(x) for x in p], "source": "geometry", "confidence": 1.0, "kind": "joint", "bone": bone_of(name)}
    frames = {k: {kk: [float(x) for x in vv] for kk, vv in v.items()} for k, v in body.frames.items()}
    return {"schema": "aistudio.grow.landmarks/1", "points": points, "levels": {"crotch": body.crotch, "top": body.top, **body.levels},
            "sizes": {k: float(v) for k, v in body.sizes.items()}, "frames": frames}
