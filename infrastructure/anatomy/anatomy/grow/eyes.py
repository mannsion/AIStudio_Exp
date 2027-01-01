"""The rig's eyes (docs/grow.md, Rig): an eyeball per side, sized and seated from the solved skin's lids, with a procedural iris.

The carrier has eyeballs of its own (Anny's `eyeball_l`/`eyeball_r`, 72-vertex shells the lids were modelled around). They are
used, not duplicated: their centre and radius in their own rim on the carrier as designed (the reference: the default fit,
where lids and eyeballs agree) say how an eye sits in its lids, and they are replaced in the file by finer eyeballs placed so.

- The lid rim (`rim`): on the reference, the eye region's skin vertices outside the carrier's eyeball and in front of its centre (the
  lids; the socket's walls behind the centre are not) that share an edge with one inside it (the socket behind the lids): the
  loop where the lids meet the globe.
- Size and seat (`place`, `seat_on_rim`): from the solved rim loop alone, as the carrier's eyeball sits in its own rim: the radius
  scales with the rim's size across the gaze (and at least with its corners' reach, so the ball fills a long opening to its
  corners), the centre sits across the gaze where the carrier's sits relative to its rim and along it where the rim lies on the
  sphere. So any lid opening, a stylised large one included, gets an eye of its size with the
  lids resting on it. Then the open lids are held off it: every lid vertex at least
  CLEARANCE outside the eye's surface (the globe and the cornea's bulge); the eye moves back along the gaze until that holds (at
  most MAX_SINK × r), then the lids still in it are laid out onto it (`conform`, at most MAX_CONFORM × r), and only if one still
  enters it does the eye shrink (to MIN_SCALE × r at the least; `place` alone shrinks right after sinking).
- Shapes over the eye (`clear`): the carrier's lid shapes move the lids along straight lines, so a closing lid passes through a
  round eye (Anny's own blink enters its own eyeball by 6 mm). Every face shape's lid vertices that would end inside the eye are
  moved out along the eye's radius to CLEARANCE outside its surface, so at full weight every shape's lids lie on the eye (a lid
  between open and closed is on the chord between two points on it, inside by r (1 - cos(arc / 2)), well under a millimetre).
- The eye's surface (`radius_at`): the globe's radius r everywhere, plus the cornea's bulge in front: BULGE × r at the centre
  falling smoothly to nothing at the limbus (LIMBUS_DEG from the gaze).
- The mesh, gaze +Z (the eye's own frame; `globe`): a closed polar grid about the gaze whose surface is the eye's surface
  (`radius_at`: the cornea's bulge is the globe's own front, so the clearances, the drawn eye and its highlight are one surface).
  UVs (OpenGL convention, v up): u, v = 0.5 + 0.5 θ/π (cos φ, sin φ), θ from the gaze, so the front is the middle of the texture
  and the back its rim. The eye is opaque and smooth (rig_glb's `eye` material): a viewer's key light makes one small sharp
  highlight on the cornea's bulge and the pupil stays black. A clear cornea over it cannot do that in core glTF: a blended
  layer's light is scaled by its opacity (three.js draws a cornea of opacity 0.08 with 8 % of its highlight), and its rough
  globe under it (roughness 0.3) spread the room's light over the black pupil as a soft grey disc.
- The texture (`texture`): the same polar map, only what belongs to the ball (it turns with the eye): the pupil (PUPIL_SHARE of
  the iris's radius seen from the front), the iris's radial fibres, a darker collarette and a dark limbal ring, its colour set
  so the band the paint reads (IRIS_RING of the radius) has the given colour as its median, the white (SCLERA or the given
  colour) with a faint warm tint toward the back. No highlight and no lid shadow are painted in. The paint stage's `eyes.json`
  may give the colours and the iris's size as a share of the lid opening's width (`iris_limbus`); the limbus (LIMBUS_DEG by
  default) then shapes the texture, the cornea's bulge and every lid clearance alike.
- The lids' shade (`shade`): what the lids do to the eye's light belongs to the lids, not to the ball, so it is a thin shell that
  does not turn with the eye (hung from the eye joint's parent): the eye's surface SHADE_GAP out (inside every lid's
  clearance), black, its opacity per vertex: where the lids cover the eye (skin within SHADE_UNDER × r straight out from it, or
  anywhere straight in front of it along the gaze: what the front cannot see through the opening) SHADE_UPPER under the upper
  lid and SHADE_LOWER under the lower, fading to nothing over SHADE_REACH of the way from the opening's edge to its middle
  (the opening's depth: the farthest an open point lies from a covered one), then smoothed SHADE_SMOOTH times over the shell.
  The viewer draws no shadows; this is the lids' shadow and the corners' depth, baked.
- Seen (`seen_share`): the share of the lid opening (the lid vertices on the socket's rim, seen along the gaze) through which the
  eye is the first thing a ray meets. A lid laid across the eye (Zed's solved lids meet in front of it) leaves the eye unseen.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

LIMBUS_DEG = 27.0
PUPIL_SHARE = 0.42  # the pupil's radius as a share of the iris's, as a picture shows it (the five portraits' pupils: 0.4 to 0.45)
IRIS_RING = (0.55, 0.85)  # the iris's band its colour is read from (paint_eyes.RING): the texture's median there is that colour
FIBRE_DEPTH = 0.12  # a measured iris's radial fibres vary its light by this much
LIMBAL_DARK = 0.4   # the iris's outer edge at this share of its colour: the dark ring every portrait's iris has
LIMBUS_RANGE = (15.0, 55.0)  # degrees an iris sized from eyes.json may take
BULGE = 0.1
CLEARANCE = 0.0003   # metres a lid stays outside the eye
MAX_SINK = 0.1      # of the radius the eye may sink behind its rim to clear the lids
MAX_CONFORM = 0.25  # of the radius a lid may be laid out onto the eye
MIN_SCALE = 0.8
SHADE_GAP = 0.5 * CLEARANCE  # metres the lids' shade lies outside the eye: under every lid, which is CLEARANCE out at least
SHADE_UNDER = 0.4   # of the radius: a lid this close straight out from a point of the eye covers it
SHADE_UPPER = 0.5   # the shade's opacity at the upper lid's edge (the upper lid and its lashes shade the eye from the light above)
SHADE_LOWER = 0.25  # at the lower lid's edge (the lower lid takes the light)
SHADE_REACH = 0.5   # the shade fades out over this share of the way from the opening's edge to its middle
SHADE_STEP_DEG = 1.0  # the shell's rows, degrees apart
SHADE_SMOOTH = 4    # passes of neighbour averaging over the shade (the covered points lie on a grid: no stairs on the white)
SEEN_GRID = 60      # rays across the opening's width (half as many across its height) for `seen_share`
TEXTURE = 1024
DEFAULT_IRIS = "#6b4423"
SCLERA = np.array([0.93, 0.91, 0.88])


@dataclass(frozen=True)
class Eye:
    side: str              # "l" or "r"
    centre: np.ndarray     # (3,) metres, character frame
    radius: float
    bulge: float           # metres the cornea stands out at the centre
    sink: float            # metres the eye was moved back to clear the lids
    shrink: float          # the radius kept when even the deepest seat left a lid in the eye (1: none)
    seat: float            # mean |rim distance to the globe| at rest, metres
    rest_clearance: float  # least lid clearance at rest (metres, negative inside)
    reference: np.ndarray  # (3,) the centre seated on the rim, before sinking
    rim: np.ndarray        # vertex ids of the rim loop
    lids: np.ndarray       # vertex ids of the lids
    limbus: float = LIMBUS_DEG  # degrees from the gaze to the iris's edge


def hex_rgb(value: str, name: str = "irisColor") -> np.ndarray:
    s = str(value).strip()
    try:
        if len(s) != 7 or s[0] != "#":
            raise ValueError
        return np.array([int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)], np.float64) / 255.0
    except ValueError:
        raise ValueError(f"{name} must be #rrggbb, not {value!r}.") from None


def reference(prior: np.ndarray, eyeball: np.ndarray) -> tuple[np.ndarray, float]:
    p = prior[np.asarray(eyeball, np.int64)]
    c = p.mean(axis=0)
    return c, float(np.linalg.norm(p - c, axis=1).mean())


def rim(prior: np.ndarray, faces: np.ndarray, region: np.ndarray, skin: np.ndarray, eyeball: np.ndarray,
        gaze: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rim loop's and the lids' vertex ids, found on the prior against the carrier's eyeball (the socket's walls behind the
    eye's centre are not lids)."""
    c, r = reference(prior, eyeball)
    ids = np.intersect1d(np.asarray(region, np.int64), np.asarray(skin, np.int64))
    outside = np.zeros(len(prior), bool)
    inside = np.zeros(len(prior), bool)
    d = np.linalg.norm(prior[ids] - c, axis=1) - r
    outside[ids[(d >= 0) & ((prior[ids] - c) @ gaze > 0)]] = True
    inside[ids[d < 0]] = True
    f = np.asarray(faces, np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    loop = np.unique(e[outside[e[:, 0]] & inside[e[:, 1]], 0])
    if len(loop) < 6:
        raise ValueError("The carrier's lids do not meet its eyeball; the eye cannot be placed.")
    return loop, np.where(outside)[0]


def radius_at(theta: np.ndarray, r: float, bulge: float, limbus: float = LIMBUS_DEG) -> np.ndarray:
    """The eye's surface radius at angles from the gaze (radians): the globe plus the cornea's bulge inside the limbus."""
    lim = np.radians(limbus)
    k = np.clip(1.0 - (np.asarray(theta) / lim) ** 2, 0.0, None)
    return r + bulge * k * k


def clearance(points: np.ndarray, centre: np.ndarray, r: float, bulge: float, gaze: np.ndarray, limbus: float = LIMBUS_DEG) -> np.ndarray:
    """How far each point is outside the eye's surface (metres; negative inside)."""
    d = points - centre
    dist = np.linalg.norm(d, axis=1)
    theta = np.arccos(np.clip(d @ gaze / np.maximum(dist, 1e-12), -1, 1))
    return dist - radius_at(theta, r, bulge, limbus)


def _plane(g: np.ndarray) -> np.ndarray:
    """Two unit axes across the gaze (2, 3)."""
    u = np.cross(g, [0.0, 1.0, 0.0]) if abs(g[1]) < 0.9 else np.cross(g, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(g, u)])


def _depth(points: np.ndarray, centre_across: np.ndarray, r: float, g: np.ndarray, axes: np.ndarray) -> float:
    """Where along the gaze a sphere of radius r centred across the gaze at `centre_across` best has the points on it."""
    across = points @ axes.T - centre_across
    along = points @ g
    return float(np.mean(along - np.sqrt(np.maximum(r * r - np.sum(across ** 2, axis=1), 0.0))))


def seat_on_rim(ref_rim: np.ndarray, rim_points: np.ndarray, c0: np.ndarray, r0: float, g: np.ndarray) -> tuple[np.ndarray, float]:
    """The eye's centre and radius from the solved rim loop, as the carrier's eyeball sits in its own rim: the radius scales with
    the rim's size across the gaze (its RMS radius about its centroid), the centre sits across the gaze where the carrier's sits
    relative to its rim's centroid (scaled), and along the gaze where the rim lies on the sphere on average. The ball is never
    smaller than the opening's farthest point across the gaze needs (its corners, as far inside the ball's outline as the
    carrier's are in its own): a long almond opening gets a ball that fills it to the corners, no gap beside it. On the carrier's
    own rim this gives the carrier's own eyeball back exactly, whatever the solved opening's size or shape."""
    axes = _plane(g)

    def size(points):
        across = points @ axes.T
        return across.mean(axis=0), float(np.sqrt(np.mean(np.sum((across - across.mean(axis=0)) ** 2, axis=1))))

    m0, k0 = size(ref_rim)
    m1, k1 = size(rim_points)
    s = k1 / max(k0, 1e-12)
    across0 = c0 @ axes.T
    across1 = m1 + s * (across0 - m0)
    reach0 = float(np.linalg.norm(ref_rim @ axes.T - across0, axis=1).max())  # the carrier's corners from its ball's axis
    reach1 = float(np.linalg.norm(rim_points @ axes.T - across1, axis=1).max())
    s = max(s, reach1 / max(reach0, 1e-12))
    r = s * r0
    offset = float(c0 @ g) - _depth(ref_rim, across0, r0, g, axes)  # what the formula misses on the carrier's own rim
    along = _depth(rim_points, across1, r, g, axes) + s * offset
    return across1 @ axes + along * g, float(r)


def place(side: str, solved: np.ndarray, prior: np.ndarray, faces: np.ndarray, region: np.ndarray, skin: np.ndarray,
          eyeball: np.ndarray, gaze=(0.0, 0.0, 1.0), shrink_after: bool = True) -> Eye:
    """Sizes and seats one eye from the solved skin's rim (and shrinks it if a lid is still in it, unless `shrink_after` is
    false: the op lays the lids on it first)."""
    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    c0, r0 = reference(prior, eyeball)
    loop, lids = rim(prior, faces, region, skin, eyeball, g)
    c, r = seat_on_rim(prior[loop], solved[loop], c0, r0, g)
    bulge = BULGE * r
    carried = c.copy()
    open_pts = solved[lids]
    sink = 0.0
    for _ in range(60):
        worst = float(clearance(open_pts, c, r, bulge, g).min())
        if worst >= CLEARANCE or sink >= MAX_SINK * r:
            break
        step = min(CLEARANCE - worst + 1e-5, MAX_SINK * r - sink)
        c = c - step * g
        sink += step
    eye = Eye(side=side, centre=c, radius=float(r), bulge=float(bulge), sink=float(sink), shrink=1.0,
              seat=float(np.mean(np.abs(np.linalg.norm(solved[loop] - c, axis=1) - r))),
              rest_clearance=float(clearance(open_pts, c, r, bulge, g).min()), reference=carried, rim=loop, lids=lids)
    return shrink(eye, solved, g) if shrink_after else eye


def shrink(eye: Eye, solved: np.ndarray, gaze=(0.0, 0.0, 1.0)) -> Eye:
    """The eye made smaller about its centre until no open lid enters it (to MIN_SCALE of its radius at the least)."""
    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    open_pts = solved[eye.lids]
    r = full = eye.radius
    for _ in range(60):
        worst = float(clearance(open_pts, eye.centre, r, BULGE * r, g, eye.limbus).min())
        if worst >= CLEARANCE or r <= MIN_SCALE * full + 1e-12:
            break
        r = max(r - (CLEARANCE - worst + 1e-5), MIN_SCALE * full)
    return Eye(**{**eye.__dict__, "radius": float(r), "bulge": float(BULGE * r), "shrink": float(eye.shrink * r / full),
                  "rest_clearance": float(clearance(open_pts, eye.centre, r, BULGE * r, g, eye.limbus).min()),
                  "seat": float(np.mean(np.abs(np.linalg.norm(solved[eye.rim] - eye.centre, axis=1) - r)))})


def conform(solved: np.ndarray, eye: Eye, faces: np.ndarray, gaze=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, Eye, float]:
    """The bind skin with the lids that still enter the eye at rest laid on it: each such lid vertex moved out along the eye's
    radius to CLEARANCE outside its surface, the move spread over two rings of its lid neighbours at half strength a ring (a
    smooth swell, no step), at most MAX_CONFORM × r. A sculpt's flat stylised eye has its lids closer in than any round eye seated
    on its rim allows; the lids then rest on the eye instead of the eye sinking out of sight. Returns the skin, the eye with its
    clearance measured again, and the largest move (metres)."""
    from anatomy.grow.rig_face import rings

    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    out = np.array(solved, np.float64, copy=True)
    lids = eye.lids
    ring = rings(np.asarray(faces, np.int64), len(out), 1)[lids][:, lids]
    count = np.maximum(np.asarray(ring.sum(axis=1)).reshape(-1), 1)
    moved = np.zeros(len(lids))
    for _ in range(30):
        d = out[lids] - eye.centre
        dist = np.linalg.norm(d, axis=1)
        theta = np.arccos(np.clip(d @ g / np.maximum(dist, 1e-12), -1, 1))
        need = np.maximum(radius_at(theta, eye.radius, eye.bulge, eye.limbus) + CLEARANCE - dist, 0.0)
        if need.max() <= 1e-7:
            break
        spread = need.copy()
        for _k in range(2):
            spread = np.maximum(spread, 0.5 * (ring @ spread) / count)
        spread = np.minimum(spread + 1e-6 * (need > 0), MAX_CONFORM * eye.radius - moved)
        out[lids] += d / np.maximum(dist, 1e-12)[:, None] * spread[:, None]
        moved += spread
    open_pts = out[lids]
    eye = Eye(**{**eye.__dict__, "rest_clearance": float(clearance(open_pts, eye.centre, eye.radius, eye.bulge, g, eye.limbus).min()),
                 "seat": float(np.mean(np.abs(np.linalg.norm(out[eye.rim] - eye.centre, axis=1) - eye.radius)))})
    return out, eye, float(moved.max()) if len(moved) else 0.0


def clear(shapes: np.ndarray, solved: np.ndarray, eye: Eye, gaze=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, float]:
    """The shapes (A, N, 3) with every lid vertex that a shape would put inside the eye moved out along the eye's radius to
    CLEARANCE outside its surface; returns them and the largest move (metres)."""
    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    out = np.array(shapes, np.float64, copy=True)
    lids = eye.lids
    p = solved[lids][None] + out[:, lids]                     # (A, L, 3)
    d = p - eye.centre
    dist = np.linalg.norm(d, axis=2)
    theta = np.arccos(np.clip(np.einsum("alk,k->al", d, g) / np.maximum(dist, 1e-12), -1, 1))
    want = radius_at(theta, eye.radius, eye.bulge, eye.limbus) + CLEARANCE
    inside = (dist < want) & (np.abs(out[:, lids]).max(axis=2) > 0)
    moved = np.where(inside[..., None], eye.centre + d / np.maximum(dist, 1e-12)[..., None] * want[..., None], p)
    out[:, lids] = moved - solved[lids][None]
    push = np.linalg.norm(moved - p, axis=2)
    return out, float(push.max()) if push.size else 0.0


def _grid(thetas: np.ndarray, segments: int, radius_fn, close_back: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    rows = thetas[1:] if thetas[0] == 0 else thetas
    verts = [np.array([[0.0, 0.0, float(radius_fn(np.array(0.0)))]])]
    uvs = [np.array([[0.5, 0.5]])]
    for th in rows:
        rad = float(radius_fn(np.array(th)))
        verts.append(np.stack([rad * np.sin(th) * np.cos(phi), rad * np.sin(th) * np.sin(phi), np.full(segments, rad * np.cos(th))], 1))
        uvs.append(np.stack([0.5 + 0.5 * th / np.pi * np.cos(phi), 0.5 + 0.5 * th / np.pi * np.sin(phi)], 1))
    faces = []
    ring = lambda k: 1 + k * segments + np.arange(segments)  # noqa: E731
    nxt = np.roll(np.arange(segments), -1)
    first = ring(0)
    faces.append(np.stack([np.zeros(segments, np.int64), first, first[nxt]], 1))
    for k in range(len(rows) - 1):
        a, b = ring(k), ring(k + 1)
        faces.append(np.stack([a, b, b[nxt]], 1))
        faces.append(np.stack([a, b[nxt], a[nxt]], 1))
    v = np.concatenate(verts)
    uv = np.concatenate(uvs)
    if close_back:
        pole = len(v)
        v = np.concatenate([v, [[0.0, 0.0, -float(radius_fn(np.array(np.pi)))]]])
        uv = np.concatenate([uv, [[1.0, 0.5]]])
        last = ring(len(rows) - 1)
        faces.append(np.stack([last, np.full(segments, pole), last[nxt]], 1))
    f = np.concatenate(faces).astype(np.int64)
    # wind outward
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if float(np.sum(n * v[f].mean(axis=1))) < 0:
        f = f[:, ::-1].copy()
    return v, f, uv


def globe(r: float, bulge: float = 0.0, segments: int = 64, limbus: float = LIMBUS_DEG, rows: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The eyeball (gaze +Z, centred at the origin), its surface the eye's (`radius_at`: the cornea's bulge in front): vertices,
    faces, UVs. Rows are dense over the cornea, where the highlight lies and its normals must be smooth; `rows` the rows from the limbus to the
    back (the rig draws a finer globe, which the white's lift needs: it varies faster than 7° rows and 64 segments carry)."""
    lim = np.radians(limbus)
    thetas = np.unique(np.concatenate([np.linspace(0, lim, 18), np.linspace(lim, np.pi, rows)[1:-1]]))
    return _grid(thetas, segments, lambda th: radius_at(th, r, bulge, limbus), close_back=True)


def pupil_deg(limbus: float = LIMBUS_DEG, share: float = PUPIL_SHARE) -> float:
    """The pupil's edge (degrees from the gaze) of an iris whose edge is `limbus` degrees out: `share` (PUPIL_SHARE) of its radius."""
    return float(np.degrees(np.arcsin(share * np.sin(np.radians(limbus)))))


def iris_radial(theta_deg: np.ndarray, limbus: float = LIMBUS_DEG) -> np.ndarray:
    """Where a point lies across the iris as a picture of the eye from the front shows it: 0 at the centre, 1 at the limbus."""
    return np.sin(np.radians(np.minimum(theta_deg, 90.0))) / np.sin(np.radians(limbus))


def texture(iris: np.ndarray, size: int = TEXTURE, sclera_rgb: np.ndarray | None = None, limbus: float = LIMBUS_DEG,
            profile: np.ndarray | None = None, glow: float = 0.0, pupil: float | None = None,
            axis: np.ndarray | None = None) -> np.ndarray:
    """The eye's colour (size, size, 3) uint8 in the polar map of `globe` (row 0 at v = 1): the iris to `limbus` degrees from
    the gaze with the pupil (`pupil_deg`) black in it, the sclera `sclera_rgb` (default SCLERA). The iris's shade (fibres, a
    darker collarette by the pupil, the dark limbal ring) is scaled so its median over IRIS_RING is 1: the band the paint read
    the colour from shows that colour.

    With `profile` ((n, 3) sRGB 0..1: eyes.json's `irisProfile`, the iris ring by ring from the pupil's centre to its limbal edge as
    the portrait draws it, catch lights left out) the iris is that pattern instead: each point of it takes the profile's colour at
    its radius, with the radial fibres at FIBRE_DEPTH, the iris's bottom `glow` (eyes.json's `irisGlow`) lighter than its top, and
    its pupil `pupil` of its radius (`pupilShare`); the median over IRIS_RING is the profile's, not scaled.

    `axis` (a unit vector in the eye's frame, gaze +Z): the iris is seated about it instead of the gaze, so the eye looks straight
    ahead (its bones' rest unchanged, its globe and cornea as they are) while its iris sits where the portrait's does in the lids'
    opening (`iris_axis`); the white and its warmth stay about the gaze."""
    white = SCLERA if sclera_rgb is None else np.asarray(sclera_rgb, np.float64)
    j, i = np.meshgrid(np.arange(size), np.arange(size))
    u = (j + 0.5) / size
    v = 1.0 - (i + 0.5) / size
    dx, dy = 2 * (u - 0.5), 2 * (v - 0.5)
    theta = np.degrees(np.minimum(np.hypot(dx, dy), 1.0) * np.pi)
    phi = np.arctan2(dy, dx)
    smooth = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))  # noqa: E731
    theta_gaze = theta
    if axis is not None and float(np.hypot(axis[0], axis[1])) > 1e-6:
        # every texel's direction in the eye's frame, and its angle and turn about the iris's axis
        t = np.radians(theta_gaze)
        d = np.stack([np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t)], axis=-1)
        a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
        e1 = np.cross([0.0, 1.0, 0.0], a)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        theta = np.degrees(np.arccos(np.clip(d @ a, -1.0, 1.0)))
        phi = np.arctan2(d @ e2, d @ e1)
    s = iris_radial(theta, limbus)
    share = PUPIL_SHARE if pupil is None else float(pupil)
    radial = (s - share) / (1.0 - share)
    # Multi-scale organic iris stroma: fine radial collagen fibres, broader crypts/furrows, and delicate collarette ring
    wobble = 0.035 * np.sin(phi * 11.0 + 0.6) + 0.02 * np.cos(phi * 19.0 - 1.1)
    collarette = np.exp(-(((radial - (0.34 + wobble)) / 0.09) ** 2))
    f1 = 0.5 + 0.5 * np.sin(phi * 73 + 2.4 * np.sin(phi * 7) + 3.2 * radial)
    f2 = 0.5 + 0.5 * np.sin(phi * 29 - 4.1 * radial + 1.4 * np.cos(phi * 5))
    f3 = 0.5 + 0.5 * np.sin(phi * 131 + 1.8 * np.sin(phi * 13) - 2.0 * radial)
    crypts = 0.5 + 0.5 * np.sin(phi * 14 + 2.2 * np.sin(phi * 3)) * np.sin(np.pi * np.clip(radial, 0.0, 1.0))
    fibres = 0.44 * f1 + 0.28 * f2 + 0.16 * f3 + 0.12 * crypts
    if profile is None:
        shade = 0.58 + 0.68 * fibres + 0.12 * collarette
        shade *= 1.0 - 0.32 * smooth(0.24, 0.0, radial)                   # darker pupillary ruff
        shade *= 1.0 - (1.0 - LIMBAL_DARK) * smooth(0.70, 1.0, radial)   # crisp limbal ring
        ring = (s >= IRIS_RING[0]) & (s <= IRIS_RING[1])
        shade /= float(np.median(shade[ring]))
        # Subtle warm amber/ochre collarette inner halo on non-monochrome irises
        halo = (0.10 * collarette * smooth(0.6, 0.2, radial))[..., None] * np.array([1.15, 0.96, 0.72])
        iris_rgb = np.clip(iris[None, None, :] * shade[..., None] + iris[None, None, :] * halo, 0, 1)
    else:
        rings = np.asarray(profile, np.float64)
        centres = (np.arange(len(rings)) + 0.5) / len(rings)
        pattern = np.stack([np.interp(np.clip(s, 0.0, 1.0), centres, rings[:, k]) for k in range(3)], axis=-1)
        fibre = 1.0 + FIBRE_DEPTH * ((fibres - 0.5) * 2.0 + 0.22 * collarette)
        up = np.sin(phi)                                           # +1 straight up the eye, -1 straight down (about the iris's axis)
        lit = 1.0 - 0.5 * float(glow) * up * np.clip(s, 0.0, 1.0)  # the bottom lighter, the top darker, none at the pupil
        iris_rgb = np.clip(pattern * (fibre * lit)[..., None], 0, 1)
    warm = smooth(58.0, 160.0, theta_gaze)[..., None]
    # Ultra-delicate biological peripheral scleral warmth & subtle outer capillary micro-tint near eye corners (keeps visible mid-sclera clean)
    vein_band = smooth(57.0, 96.0, theta_gaze)
    vein_w = (0.5 + 0.5 * np.sin(phi * 19.0 + 3.5 * np.sin(theta_gaze * 0.14))) * (0.5 + 0.5 * np.sin(phi * 37.0 - 2.2 * np.cos(theta_gaze * 0.19)))
    capillary = (np.clip((vein_w - 0.68) / 0.32, 0.0, 1.0) ** 2.2 * vein_band * 0.11)[..., None]
    sclera = white * (1 - warm) + white * np.array([0.96, 0.85, 0.82]) * warm
    sclera = np.clip(sclera * (1.0 - capillary * np.array([0.05, 0.42, 0.48])), 0.0, 1.0)
    edge = smooth(limbus - 0.8, limbus + 0.7, theta)[..., None]
    out = iris_rgb * (1 - edge) + sclera * edge
    pdeg = pupil_deg(limbus, share)
    disc = smooth(pdeg + 0.4, pdeg - 0.4, theta)[..., None]
    out = out * (1 - disc) + np.array([0.008, 0.008, 0.010]) * disc
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def iris_limbus(share: float, rim_points: np.ndarray, centre: np.ndarray, r: float, gaze=(0.0, 0.0, 1.0)) -> float:
    """The limbus angle (degrees from the gaze) of an iris whose diameter is `share` of the lid opening's width (the rim's extent
    across the gaze, horizontally), on an eye of radius r: asin(iris radius / r), held to LIMBUS_RANGE."""
    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    across = (rim_points - centre) @ _plane(g)[0]
    width = float(np.percentile(across, 97) - np.percentile(across, 3))
    angle = float(np.degrees(np.arcsin(min(0.5 * share * width / max(r, 1e-9), 0.99))))
    return float(np.clip(angle, *LIMBUS_RANGE))


def exposed(points: np.ndarray, eye: Eye, skin_vertices: np.ndarray, skin_faces: np.ndarray, rim_points: np.ndarray,
            gaze=(0.0, 0.0, 1.0), margin_deg: float = 5.0) -> int:
    """How many of the eye's surface points can be seen from outside other than through the lid opening: the ray from the point
    straight out from the eye's centre meets no skin, and the point is further from the gaze than the rim's widest point (seen
    from the centre) plus `margin_deg`. A point in the socket under the lids or inside the head has skin over it."""
    import open3d as o3d

    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    d = points - eye.centre
    dirs = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    rd = rim_points - eye.centre
    widest = float(np.degrees(np.arccos(np.clip(rd @ g / np.linalg.norm(rd, axis=1), -1, 1))).max())
    angle = np.degrees(np.arccos(np.clip(dirs @ g, -1, 1)))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(skin_vertices, np.float32)), o3d.core.Tensor(np.asarray(skin_faces, np.uint32)))
    rays = np.concatenate([points + 1e-5 * dirs, dirs], axis=1).astype(np.float32)
    hit = np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
    return int(np.sum(~hit & (angle > widest + margin_deg)))



def _ordered(points: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Points across the gaze (n, 2), ordered by their angle about their centroid (a loop about a star-shaped opening)."""
    p = points @ axes.T
    p = p - p.mean(axis=0)
    return p[np.argsort(np.arctan2(p[:, 1], p[:, 0]))]


def _inside(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of points (m, 2) against a closed polygon (n, 2)."""
    x, y = points[:, 0:1], points[:, 1:2]
    a, b = poly, np.roll(poly, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-30, b[:, 1] - a[:, 1])
    return np.sum(crosses & (x < at), axis=1) % 2 == 1


def seen_share(eye: Eye, skin_vertices: np.ndarray, skin_faces: np.ndarray, margin: np.ndarray, gaze=(0.0, 0.0, 1.0)) -> float:
    """The share of the lid opening (the lid margin's points, the loop the lids open on, seen along the gaze) through which a ray
    along the gaze meets the eye before any skin. Open lids on an eye leave nearly all of it (the margin's own slope takes a
    little); lids that meet or lie across in front of the eye leave almost none."""
    import open3d as o3d

    g = np.asarray(gaze, np.float64)
    g /= np.linalg.norm(g)
    axes = _plane(g)
    centre = margin.mean(axis=0)
    poly = _ordered(margin, axes)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], SEEN_GRID), np.linspace(lo[1], hi[1], SEEN_GRID // 2))
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    pts = pts[_inside(pts, poly)]
    if not len(pts):
        return 0.0
    front = float(max((skin_vertices - centre) @ g)) if len(skin_vertices) else 0.0
    origin = centre + pts @ axes + (front + 2 * eye.radius) * g
    scene = o3d.t.geometry.RaycastingScene()
    skin_id = scene.add_triangles(o3d.core.Tensor(np.asarray(skin_vertices, np.float32)), o3d.core.Tensor(np.asarray(skin_faces, np.uint32)))
    gv, gf, _ = globe(eye.radius, eye.bulge, limbus=eye.limbus)
    scene.add_triangles(o3d.core.Tensor((gv + eye.centre).astype(np.float32)), o3d.core.Tensor(gf.astype(np.uint32)))
    rays = np.concatenate([origin, np.broadcast_to(-g, origin.shape)], axis=1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    ids = hit["geometry_ids"].numpy()
    met = np.isfinite(hit["t_hit"].numpy())
    return float(np.mean(met & (ids != skin_id)))


def shade(eye: Eye, skin_vertices: np.ndarray, skin_faces: np.ndarray, segments: int = 128,
          up=(0.0, 1.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The lids' shade over the eye (gaze +Z, about the eye's centre, as `globe`): a polar shell SHADE_GAP outside the eye's
    surface over its front half (what a viewer can see past the lids from any side; a shell that ended nearer the gaze left a
    hard edge on the white seen from three quarters), and its colour per vertex (n, 4): black, the opacity as the module's
    docstring says. Returns vertices, faces, colours and {open: share of the shell seen past the lids, depthDeg:
    the opening's depth (the farthest an open point lies from a covered one), edgeUpper, edgeLower: the opacities used}."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    g = np.array([0.0, 0.0, 1.0])
    thetas = np.radians(np.arange(0.0, 90.0 + 1e-9, SHADE_STEP_DEG))
    v, f, _ = _grid(thetas, segments, lambda th: radius_at(th, eye.radius, eye.bulge, eye.limbus) + SHADE_GAP, close_back=False)
    dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(skin_vertices, np.float32)), o3d.core.Tensor(np.asarray(skin_faces, np.uint32)))
    rays = np.concatenate([v + eye.centre, dirs], axis=1).astype(np.float32)
    covered = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy() <= SHADE_UNDER * eye.radius
    ahead = np.concatenate([v + eye.centre, np.broadcast_to(g, v.shape)], axis=1).astype(np.float32)
    covered |= np.isfinite(scene.cast_rays(o3d.core.Tensor(ahead))["t_hit"].numpy())
    upv = np.asarray(up, np.float64) - np.dot(up, g) * g
    upv /= np.linalg.norm(upv)

    def edge(d: np.ndarray) -> np.ndarray:
        across = d - np.outer(d @ g, g)
        vertical = (across @ upv) / np.maximum(np.linalg.norm(across, axis=1), 1e-9)
        k = np.clip((vertical + 0.3) / 0.6, 0, 1)
        return SHADE_LOWER + (SHADE_UPPER - SHADE_LOWER) * k * k * (3 - 2 * k)

    alpha = edge(dirs)
    open_ = ~covered
    depth = 0.0
    if open_.any() and covered.any():
        tree = cKDTree(dirs[covered])
        chord, near = tree.query(dirs[open_])
        dist = np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1)))
        depth = float(dist.max())
        x = np.clip(dist / max(SHADE_REACH * depth, 1e-9), 0, 1)
        alpha[open_] = edge(dirs[covered][near]) * (1 - x * x * (3 - 2 * x))
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    count = np.bincount(e.ravel(), minlength=len(v)).astype(np.float64)
    for _ in range(SHADE_SMOOTH):
        total = np.bincount(e[:, 0], alpha[e[:, 1]], len(v)) + np.bincount(e[:, 1], alpha[e[:, 0]], len(v))
        alpha = 0.5 * alpha + 0.5 * total / np.maximum(count, 1)
    rgba = np.zeros((len(v), 4))
    rgba[:, 3] = alpha
    info = {"open": float(np.mean(open_)), "depthDeg": depth, "edgeUpper": SHADE_UPPER, "edgeLower": SHADE_LOWER}
    return v, f, rgba, info


# ---------------------------------------------------------------- the iris seated where the portrait has it, the white tucked under the lids

OPENING_SAMPLES = 48    # points on each arc of the lid opening (`opening`)
AXIS_MAX = 0.75         # the iris's centre is at most this share of the radius from the gaze across (a sculpt's opening far from the eye's seat)
LIFT_REACH = 0.006      # a lid wall farther than this outside the globe is not the lid the white tucks under
LIFT_FREE = 0.0       # a margin this far or less outside the globe (the white a sphere gives there looks right) takes no lift
LIFT_MARGIN = 0.0008    # the white stops this far short of the lid's wall
LIFT_SKIRT_DEG = 24.0   # the white falls off into the opening over this angle from the margin,
LIFT_BEHIND_DEG = 22.0  # and behind the lids over this one
LIFT_SPREAD_DEG = 5.0   # the margin's gaps are averaged over this angle
LIFT_THETA_DEG = (75.0, 90.0)  # no lift from the first angle from the gaze, none past the second
LIFT_IRIS_DEG = 4.0     # the white's lift stays this far off the iris's limbus, and rises over as much again
LIFT_STEP_DEG = 1.0
LIFT_CAP_DEG = 8.0      # the lids' walls are bounded below over this angle before the white is held under them
LIFT_SMOOTH_DEG = 2.0   # the lift is smoothed over this angle (the lids' coarse walls would otherwise crease the white and glint)
LIFT_TURN_DEG = 3.0


def opening(skin: np.ndarray, rim: np.ndarray) -> dict[str, np.ndarray]:
    """The lid opening of a skin (vertices (N, 3), the carrier's `eye_opening_*` vertex ids `rim`) as its picture's coordinates ask for
    it: {"upper", "lower": (n, 3) the upper and lower lid's margin, corners included, "x", "xl": their ascending x} (`paint_face.eye_arcs_skin`'s
    arcs, read by x)."""
    from anatomy.grow import paint_face as pf

    up, low, a, b = pf.eye_arcs_skin(skin, rim, OPENING_SAMPLES)
    upper = np.concatenate([a[None], up, b[None]])
    lower = np.concatenate([a[None], low, b[None]])
    return {"x": upper[:, 0], "xl": lower[:, 0], "upper": upper, "lower": lower}


def _along(o: dict[str, np.ndarray], key: str, x: np.ndarray | float) -> np.ndarray:
    along = o["x"] if key == "upper" else o["xl"]
    return np.stack([np.interp(x, along, o[key][:, k]) for k in range(3)], axis=-1)


def opening_point(o: dict[str, np.ndarray], u: float, v: float) -> np.ndarray:
    """The point of an opening `u` of the way across (from its lower-x corner to its higher) and `v` of the way down from the upper
    lid's margin to the lower's at that x: the portrait's `irisSeat`, carried to this skin."""
    x = o["x"][0] + float(u) * (o["x"][-1] - o["x"][0])
    top, bottom = _along(o, "upper", x), _along(o, "lower", x)
    return top + float(v) * (bottom - top)


def opening_coords(o: dict[str, np.ndarray], point: np.ndarray) -> tuple[float, float, float]:
    """(u, v, height) of a point against an opening, the inverse of `opening_point` in x and y (`height`: the opening's height at that x, metres)."""
    p = np.asarray(point, np.float64)
    u = (p[0] - o["x"][0]) / max(float(o["x"][-1] - o["x"][0]), 1e-12)
    top, bottom = _along(o, "upper", p[0]), _along(o, "lower", p[0])
    height = max(float(top[1] - bottom[1]), 1e-9)
    return float(u), float((top[1] - p[1]) / height), height


def iris_axis(eye: Eye, o: dict[str, np.ndarray], seat: tuple[float, float]) -> np.ndarray:
    """The iris's axis in the eye's frame (a unit vector, gaze +Z): from the eye's centre toward the point of the lids' opening the
    portrait's iris sits at (`opening_point` of its `irisSeat`), held within AXIS_MAX of the radius across the gaze. The eye
    itself looks straight ahead; the texture is seated about this axis."""
    d = opening_point(o, *seat) - eye.centre
    across = d[:2].copy()
    reach = float(np.hypot(*across))
    if reach > AXIS_MAX * eye.radius:
        across *= AXIS_MAX * eye.radius / reach
    a = np.array([across[0], across[1], float(np.sqrt(max(eye.radius ** 2 - float(across @ across), 1e-12)))])
    return a / np.linalg.norm(a)


def lift_map(eye: Eye, skin_vertices: np.ndarray, skin_faces: np.ndarray, o: dict[str, np.ndarray],
             axis: np.ndarray | None = None) -> np.ndarray:
    """How far the white must come out to meet the lids' margin: (angles from the gaze, turns about it) metres on a grid of
    LIFT_STEP_DEG by LIFT_TURN_DEG. A sphere seated on a wide stylised opening leaves a pocket at the corners and along the margins
    (the margin stands off it by up to several millimetres), and the pocket shows as the lids' wall against the white, torn at its
    edge. The margin's own points (the opening `o`) say how far: each stands `gap` outside the globe along its line from the eye's
    centre, and the white comes out to LIFT_MARGIN short of the margin, the gaps averaged over LIFT_SPREAD_DEG (Gaussian in angle, a
    normalised sum: smooth, whatever the lids' walls do), falling off into the opening over LIFT_SKIRT_DEG from the margin and behind
    the lids over LIFT_BEHIND_DEG. It never comes out past the lids' own wall (rays from the centre against `skin`: the skin within
    LIFT_REACH outside the globe), so the white never shows through a lid. None past LIFT_THETA_DEG, and none on the iris (within the
    limbus of `axis`, the gaze when it is None, and LIFT_IRIS_DEG about it, falling in over as much again): the iris and the cornea
    keep their round form."""
    import open3d as o3d
    from scipy import ndimage
    from scipy.spatial import cKDTree

    thetas = np.radians(np.arange(0.0, 100.0 + 1e-9, LIFT_STEP_DEG))
    turns = np.radians(np.arange(0.0, 360.0, LIFT_TURN_DEG))
    th, ph = np.meshgrid(thetas, turns, indexing="ij")
    dirs = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=-1).reshape(-1, 3)
    base = radius_at(th.reshape(-1), eye.radius, eye.bulge, eye.limbus)
    # the walls: how far each ray's lid is outside the white (the cap)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(skin_vertices, np.float32)), o3d.core.Tensor(np.asarray(skin_faces, np.uint32)))
    rays = np.concatenate([np.broadcast_to(eye.centre, dirs.shape), dirs], axis=1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    wall = t - base
    cap = np.where(np.isfinite(t) & (wall < LIFT_REACH), np.clip(wall - LIFT_MARGIN, 0.0, LIFT_REACH), np.inf)
    # the margin: its points' gaps, averaged and faded
    rim = np.concatenate([o["upper"], o["lower"]])
    d = rim - eye.centre
    dist = np.linalg.norm(d, axis=1)
    rim_dirs = d / dist[:, None]
    theta_rim = np.arccos(np.clip(rim_dirs[:, 2], -1, 1))
    gap = np.clip(dist - radius_at(theta_rim, eye.radius, eye.bulge, eye.limbus) - LIFT_MARGIN - LIFT_FREE, 0.0, LIFT_REACH)
    pairs = cKDTree(dirs).sparse_distance_matrix(cKDTree(rim_dirs), 2.0 * np.sin(np.radians(1.5 * LIFT_SPREAD_DEG)), output_type="coo_matrix")
    w = np.exp(-0.5 * (pairs.data / np.sin(np.radians(0.5 * LIFT_SPREAD_DEG))) ** 2)
    value = np.divide(np.bincount(pairs.row, w * gap[pairs.col], minlength=len(dirs)), np.bincount(pairs.row, w, minlength=len(dirs)),
                      out=np.zeros(len(dirs)), where=np.bincount(pairs.row, w, minlength=len(dirs)) > 1e-12)
    near, _ = cKDTree(rim_dirs).query(dirs)
    angle = np.degrees(2 * np.arcsin(np.clip(near / 2, 0, 1)))
    front = dirs[:, 2] > 1e-6
    plane = dirs[front, :2] / dirs[front, 2:3]
    outline = np.concatenate([o["upper"], o["lower"][::-1]])
    inside = np.zeros(len(dirs), bool)
    inside[front] = _inside(plane, (outline[:, :2] - eye.centre[:2]) / (outline[:, 2:3] - eye.centre[2]))
    reach = np.where(inside, LIFT_SKIRT_DEG, LIFT_BEHIND_DEG)
    k = np.clip(1.0 - angle / reach, 0.0, 1.0)
    grid = (value * k * k * (3 - 2 * k)).reshape(th.shape)
    grid = ndimage.gaussian_filter(grid, sigma=(LIFT_SMOOTH_DEG / LIFT_STEP_DEG, LIFT_SMOOTH_DEG / LIFT_TURN_DEG), mode=("nearest", "wrap"))
    # under the wall: the walls' lower envelope (eroded, then smoothed as the lift is), so a lid's bumps do not crumple the white
    envelope = np.where(np.isfinite(cap), cap, LIFT_REACH).reshape(th.shape)
    rt, rp = int(LIFT_CAP_DEG / LIFT_STEP_DEG), int(LIFT_CAP_DEG / LIFT_TURN_DEG)
    dt, dp = np.mgrid[-rt:rt + 1, -rp:rp + 1]
    envelope = ndimage.grey_erosion(envelope, footprint=(dt / max(rt, 1)) ** 2 + (dp / max(rp, 1)) ** 2 <= 1.0, mode="wrap")   # a round footprint: no boxy plateaus
    envelope = ndimage.gaussian_filter(envelope, sigma=(LIFT_CAP_DEG / LIFT_STEP_DEG / 2, LIFT_CAP_DEG / LIFT_TURN_DEG / 2), mode=("nearest", "wrap"))
    grid = np.minimum(grid, envelope)
    fade = np.clip((LIFT_THETA_DEG[1] - np.degrees(thetas)) / (LIFT_THETA_DEG[1] - LIFT_THETA_DEG[0]), 0.0, 1.0)
    grid = grid * (fade * fade * (3 - 2 * fade))[:, None]
    a = np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, np.float64) / np.linalg.norm(axis)
    away = np.degrees(np.arccos(np.clip(dirs @ a, -1.0, 1.0))).reshape(th.shape) - (eye.limbus + LIFT_IRIS_DEG)
    k = np.clip(away / LIFT_IRIS_DEG, 0.0, 1.0)
    return grid * (k * k * (3 - 2 * k))


def lifted(vertices: np.ndarray, lift: np.ndarray | None) -> np.ndarray:
    """Vertices about the eye's centre (gaze +Z) pushed out along their own direction by the `lift_map` there (bilinear in angle and turn)."""
    v = np.asarray(vertices, np.float64)
    if lift is None:
        return v
    r = np.linalg.norm(v, axis=1)
    theta = np.degrees(np.arccos(np.clip(v[:, 2] / np.maximum(r, 1e-12), -1, 1)))
    turn = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
    ti = np.clip(theta / LIFT_STEP_DEG, 0, lift.shape[0] - 1.000001)
    pj = turn / LIFT_TURN_DEG
    t0, p0 = ti.astype(int), pj.astype(int) % lift.shape[1]
    t1, p1 = np.minimum(t0 + 1, lift.shape[0] - 1), (p0 + 1) % lift.shape[1]
    ft, fp = ti - t0, pj - np.floor(pj)
    value = (lift[t0, p0] * (1 - ft) * (1 - fp) + lift[t0, p1] * (1 - ft) * fp + lift[t1, p0] * ft * (1 - fp) + lift[t1, p1] * ft * fp)
    return v * (1.0 + value / np.maximum(r, 1e-12))[:, None]


def corner_gaps(eye: Eye, o: dict[str, np.ndarray], lift: np.ndarray | None = None) -> tuple[float, float]:
    """(lower-x corner, higher-x corner) of an opening: how far the corner of the lids' margin lies outside the white along the line
    from the eye's centre (metres), the white lifted by `lift` or a plain globe: the pocket the lids' wall stands over at the corner,
    which shows as the wall's torn edge against the white."""
    out = []
    for corner in (o["upper"][0], o["upper"][-1]):
        d = np.asarray(corner, np.float64) - eye.centre
        dist = float(np.linalg.norm(d))
        surface = lifted((d / dist * float(radius_at(np.arccos(np.clip(d[2] / dist, -1, 1)), eye.radius, eye.bulge, eye.limbus)))[None], lift)[0]
        out.append(dist - float(np.linalg.norm(surface)))
    return out[0], out[1]


def look_through(eye: Eye, globe_vertices: np.ndarray, globe_faces: np.ndarray, skin_vertices: np.ndarray, skin_faces: np.ndarray,
                 o: dict[str, np.ndarray], axis: np.ndarray, step: float = 0.0002) -> dict[str, Any]:
    """What a viewer in front sees through a lid opening, by rays along the gaze (-Z) on a grid of `step` metres inside the
    opening's outline: each cell the lids (skin first), the iris (the globe, within the limbus of `axis`) or the white. The globe's
    vertices are about the eye's centre, as `globe` gives them (lifted or not). Returns {"width", "height": the opening's width and its height at the iris's column (metres), "iris": (u, v) of the iris's centre (`axis`'s
    point on the globe) in the opening's coordinates, "white": (above, below) the white over and under the iris in the column through
    its centre as shares of the opening's height there, "covered": the share of that column's iris diameter the lids hide, "eyeShare":
    the share of the opening's cells that show the eye, "whiteShare": the white's share of the visible eye}."""
    import open3d as o3d

    x0, x1 = float(o["x"][0]), float(o["x"][-1])
    top = np.interp(np.linspace(x0, x1, 400), o["x"], o["upper"][:, 1])
    bottom = np.interp(np.linspace(x0, x1, 400), o["xl"], o["lower"][:, 1])
    xs = np.arange(x0, x1 + step, step)
    ys = np.arange(float(bottom.min()), float(top.max()) + step, step)
    gx, gy = np.meshgrid(xs, ys)
    upper_y, lower_y = np.interp(gx, o["x"], o["upper"][:, 1]), np.interp(gx, o["xl"], o["lower"][:, 1])
    inside = (gy <= upper_y) & (gy >= lower_y)
    scene = o3d.t.geometry.RaycastingScene()
    skin_id = scene.add_triangles(o3d.core.Tensor(np.asarray(skin_vertices, np.float32)), o3d.core.Tensor(np.asarray(skin_faces, np.uint32)))
    eye_id = scene.add_triangles(o3d.core.Tensor((np.asarray(globe_vertices) + eye.centre).astype(np.float32)),
                                 o3d.core.Tensor(np.asarray(globe_faces, np.uint32)))
    front = float(max(skin_vertices[:, 2].max(), eye.centre[2] + 2 * eye.radius)) + 0.05
    origins = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, front)], axis=1)
    rays = np.concatenate([origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1))], axis=1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    ids, t = hit["geometry_ids"].numpy().reshape(gx.shape), hit["t_hit"].numpy().reshape(gx.shape)
    on_eye = inside & np.isfinite(t) & (ids == eye_id)
    point = np.stack([gx.ravel(), gy.ravel(), front - np.nan_to_num(t.ravel(), nan=0.0)], axis=1)
    direction = (point - eye.centre).reshape(gx.shape + (3,))
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
    a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    angle = np.degrees(np.arccos(np.clip(direction @ a, -1.0, 1.0)))
    is_iris = on_eye & (angle < eye.limbus)
    is_white = on_eye & ~is_iris
    # the iris's centre: where its axis meets the globe, in the opening's coordinates
    pole = a * (eye.radius + eye.bulge) + eye.centre
    u, v, height = opening_coords(o, pole)
    column = np.argmin(np.abs(xs - pole[0]))
    cells_up = inside[:, column]
    iris_col, white_col = is_iris[:, column], is_white[:, column]
    rows = np.flatnonzero(cells_up)
    out: dict[str, Any] = {"iris": (u, v), "height": height, "width": x1 - x0}
    if len(rows) and iris_col[rows].any():
        top_row, bottom_row = rows.max(), rows.min()          # rows rise with y: the upper lid is the larger row
        iris_rows = np.flatnonzero(iris_col)
        h = max(float(len(rows)) * step, 1e-9)
        above = float((white_col & (np.arange(len(ys)) > iris_rows.max())).sum()) * step
        below = float((white_col & (np.arange(len(ys)) < iris_rows.min())).sum()) * step
        out["white"] = (above / h, below / h)
        full = 2.0 * eye.radius * float(np.sin(np.radians(eye.limbus)))               # the iris's diameter across the front
        out["covered"] = float(np.clip(1.0 - (len(iris_rows) * step) / max(full, 1e-9), 0.0, 1.0))
    else:
        out["white"], out["covered"] = (float(white_col.sum()) * step / max(len(rows) * step, 1e-9), 0.0), 1.0
    out["eyeShare"] = float(on_eye.sum() / max(inside.sum(), 1))
    out["whiteShare"] = float(is_white.sum() / max(on_eye.sum(), 1))
    return out


# ---------------------------------------------------------------- the opening's shape from the portrait, the blink that still closes it

OPENING_SHAPE_FROM = 0.1  # eyes.json's openingShape is read from this share of the opening's width to the same from the other end
SHAPE_REACH = 0.012     # the lid skin about the margin that follows it: this far (metres) from the margin, smoothly down to none
SHAPE_SPREAD = 0.0008    # the margin's moves are averaged over this distance (Gaussian) for the skin about it
SHAPE_TRIES = (1.0, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1)  # the share of the move tried, the most that turns no triangle over first


def margin_sides(skin: np.ndarray, rim: np.ndarray) -> dict[str, np.ndarray]:
    """An opening's rim vertices (carrier ids `rim`) sorted into the upper margin, the lower margin and the two corners (the rim's
    ends along x): {"upper", "lower": vertex ids by rising x, "corners": (low-x id, high-x id)}, as `paint_face.eye_arcs_skin` sorts
    them (a vertex over the corners' line is upper)."""
    ids = np.asarray(rim, np.int64)
    r = np.asarray(skin, np.float64)[ids]
    a, b = int(np.argmin(r[:, 0])), int(np.argmax(r[:, 0]))
    t = (r[:, 0] - r[a, 0]) / max(float(r[b, 0] - r[a, 0]), 1e-9)
    chord_y = r[a, 1] + t * (r[b, 1] - r[a, 1])
    rest = np.ones(len(ids), bool)
    rest[[a, b]] = False
    up = np.flatnonzero(rest & (r[:, 1] > chord_y))
    low = np.flatnonzero(rest & (r[:, 1] <= chord_y))
    return {"upper": ids[up[np.argsort(r[up, 0])]], "lower": ids[low[np.argsort(r[low, 0])]], "corners": (int(ids[a]), int(ids[b]))}


def opening_height(skin: np.ndarray, rim: np.ndarray) -> tuple[float, float]:
    """(height at the opening's middle, width) in metres of the opening the rim loop makes (`opening`)."""
    o = opening(skin, rim)
    x = 0.5 * (o["x"][0] + o["x"][-1])
    return float(_along(o, "upper", x)[1] - _along(o, "lower", x)[1]), float(o["x"][-1] - o["x"][0])


def shape_opening(skin: np.ndarray, faces: np.ndarray, region: np.ndarray, rim: np.ndarray, up: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """The skin with one eye's opening given the portrait's shape: its margins (`up`, `low`: eyes.json's `openingShape`, the upper
    and lower margin over and under the line between the corners at equal shares of the width, as shares of the width) put onto the
    rim vertices at their own places along it, the corners where they are. The lid skin about each margin (`region`, the skin's
    vertex ids, within SHAPE_REACH of it, on its side of the corners' line) follows by the margin's moves averaged over SHAPE_SPREAD
    and falling to nothing over SHAPE_REACH, in y only, so the lids are eased, never creased. The most of the move that turns no
    triangle of `faces` over is kept (SHAPE_TRIES). Returns the skin and {"before", "after": the opening's height over its width
    at the middle, "moved": the largest move (metres), "share": the share of the move kept, "turned": triangles turned over by it}."""
    from scipy.spatial import cKDTree

    V = np.asarray(skin, np.float64)
    sides = margin_sides(V, rim)
    lo, hi = V[sides["corners"][0]], V[sides["corners"][1]]
    width = float(hi[0] - lo[0])
    before = opening_height(V, rim)[0] / width
    shares = np.linspace(OPENING_SHAPE_FROM, 1.0 - OPENING_SHAPE_FROM, len(up))
    target = np.zeros((len(V), 3))
    drive = np.zeros(len(V))
    key = {"upper": (np.asarray(up, np.float64), 1.0), "lower": (np.asarray(low, np.float64), -1.0)}
    for side, (heights, sign) in key.items():
        ids = sides[side]
        t = (V[ids, 0] - lo[0]) / width
        chord = lo[1] + t * (hi[1] - lo[1])
        want = chord + sign * np.interp(t, np.r_[0.0, shares, 1.0], np.r_[0.0, heights, 0.0]) * width   # the margin's y there (the corners' line at the corners)
        target[ids, 1] = want - V[ids, 1]
        drive[ids] = 1.0
    reg = np.asarray(region, np.int64)
    moved_all = np.zeros((len(V), 3))
    for side in ("upper", "lower"):
        ids = sides[side]
        chord_of = lambda p: lo[1] + (p[:, 0] - lo[0]) / width * (hi[1] - lo[1])  # noqa: E731
        above = V[reg, 1] > chord_of(V[reg])
        mine = reg[above] if side == "upper" else reg[~above]
        tree = cKDTree(V[ids])
        near, _ = tree.query(V[mine])
        keep = near < SHAPE_REACH
        mine, near = mine[keep], near[keep]
        pairs = cKDTree(V[mine]).sparse_distance_matrix(tree, 3.0 * SHAPE_SPREAD, output_type="coo_matrix")
        w = np.exp(-0.5 * (pairs.data / SHAPE_SPREAD) ** 2)
        num = np.bincount(pairs.row, w * target[ids, 1][pairs.col], minlength=len(mine))
        den = np.bincount(pairs.row, w, minlength=len(mine))
        field = np.divide(num, den, out=np.zeros(len(mine)), where=den > 1e-12)
        fade = np.clip(1.0 - near / SHAPE_REACH, 0.0, 1.0)
        moved_all[mine, 1] = field * fade * fade * (3 - 2 * fade)
        moved_all[ids, 1] = target[ids, 1]
    moved_all[list(sides["corners"])] = 0.0
    f = np.asarray(faces, np.int64)

    def turned(P: np.ndarray) -> int:
        n0 = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        n1 = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
        return int((np.einsum("ij,ij->i", n0, n1) < 0).sum())

    out, kept, flips = V, 0.0, 0
    for share in SHAPE_TRIES:
        out = V + share * moved_all
        flips = turned(out)
        if flips == 0:
            kept = share
            break
    else:
        out, kept, flips = V, 0.0, 0
    after = opening_height(out, rim)[0] / width
    return out, {"before": before, "after": after, "moved": float(np.abs(out - V).max()), "share": kept, "turned": flips}


def blink_closure(skin: np.ndarray, shape: np.ndarray, rim: np.ndarray) -> tuple[float, float]:
    """(the opening's height at its middle at rest, with `shape` (N, 3) at full weight), metres: a blink that closes leaves about none."""
    return opening_height(skin, rim)[0], opening_height(np.asarray(skin) + shape, rim)[0]


def close_blink(skin: np.ndarray, shape: np.ndarray, region: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """A blink shape that closes the opening: the shape with its upper and lower rim vertices carried to the line midway between
    the margins (y only; a vertex whose blink already passes it is left), and the skin about them (within SHAPE_REACH, each side
    its own) following by those moves as `shape_opening` does. Returns the shape."""
    from scipy.spatial import cKDTree

    V = np.asarray(skin, np.float64)
    S = np.array(shape, np.float64, copy=True)
    sides = margin_sides(V, rim)
    o = opening(V + S, rim)
    mid = lambda x: 0.5 * (_along(o, "upper", x)[..., 1] + _along(o, "lower", x)[..., 1])  # noqa: E731
    reg = np.asarray(region, np.int64)
    for side, sign in (("upper", 1.0), ("lower", -1.0)):
        ids = sides[side]
        now = V[ids, 1] + S[ids, 1]
        want = mid(V[ids, 0] + S[ids, 0])
        step = np.where(sign * (now - want) > 0, want - now, 0.0)     # only a margin still on its side of the middle moves
        if not np.any(step):
            continue
        tree = cKDTree(V[ids])
        near, _ = tree.query(V[reg])
        mine = reg[(near < SHAPE_REACH) & (((V[reg, 1] + S[reg, 1]) > mid(V[reg, 0] + S[reg, 0])) == (sign > 0)) & ~np.isin(reg, ids)]
        pairs = cKDTree(V[mine]).sparse_distance_matrix(tree, 3.0 * SHAPE_SPREAD, output_type="coo_matrix")
        w = np.exp(-0.5 * (pairs.data / SHAPE_SPREAD) ** 2)
        den = np.bincount(pairs.row, w, minlength=len(mine))
        field = np.divide(np.bincount(pairs.row, w * step[pairs.col], minlength=len(mine)), den, out=np.zeros(len(mine)), where=den > 1e-12)
        d, _ = tree.query(V[mine])
        fade = np.clip(1.0 - d / SHAPE_REACH, 0.0, 1.0)
        S[mine, 1] += field * fade * fade * (3 - 2 * fade)
        S[ids, 1] += step
    return S


SOCKET_SHOW = 0.0002   # the conjunctiva is drawn where the white is lifted by at least this much (metres)
SOCKET_FADE = 0.0012    # its opacity rises from none to full over this much more lift (the part has no edge)
SOCKET_OVER = 0.00004   # and stands this far over the globe (no flicker where the two meet)
SOCKET_PINK = np.array([0.80, 0.52, 0.47])   # the conjunctiva's colour deep in the corners: the white, pinker, in sRGB
SOCKET_SHADE = 0.2     # and darker by this much (the socket's own shadow)
CARUNCLE_DEG = 9.0      # the caruncle's colour covers this angle about the inner corner's direction, fading out over as much again


def socket_part(eye: Eye, globe_vertices: np.ndarray, globe_faces: np.ndarray, lift: np.ndarray, white: np.ndarray,
                inner_corner: np.ndarray, caruncle: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The conjunctiva: the white that follows the lids' margin inward where the globe is far from it, as a surface of its own (the
    globe's triangles where `lift` (`lift_map`) is at least SOCKET_SHOW at a corner, their vertices lifted and then SOCKET_OVER out,
    gaps in the white filled, never the globe itself pushed about) with its colours per vertex (sRGB 0..1): `white`, pinker and
    shadowed as the lift grows, and `caruncle` (the portrait's pink, None for none) in the CARUNCLE_DEG about `inner_corner`'s direction
    from the eye's centre. Its material is rough and blended (rig_glb's `eyeSocket`): no glint where the globe's shine would crease, and no
    edge, its opacity rising over SOCKET_FADE from where the lift begins. Returns (vertices about the eye's centre, triangles, colours
    (n, 3), opacity (n,)), or None when nothing is lifted."""
    v = np.asarray(globe_vertices, np.float64)
    up = lifted(v, lift)
    out = np.linalg.norm(up - v, axis=1)
    f = np.asarray(globe_faces, np.int64)
    shown = np.flatnonzero((out[f] >= SOCKET_SHOW).any(axis=1))
    if not len(shown):
        return None
    used = np.unique(f[shown])
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    r = np.linalg.norm(up[used], axis=1)
    verts = up[used] * (1.0 + SOCKET_OVER / r)[:, None]
    grow = np.clip(out[used] / max(LIFT_REACH, 1e-6), 0.0, 1.0)
    base = np.asarray(white, np.float64)
    colour = base[None] * (1.0 - 0.3 * grow[:, None]) + SOCKET_PINK[None] * (0.3 * grow[:, None])
    colour = colour * (1.0 - SOCKET_SHADE * grow[:, None])
    if caruncle is not None:
        d = np.asarray(inner_corner, np.float64) - eye.centre
        d /= np.linalg.norm(d)
        angle = np.degrees(np.arccos(np.clip(verts @ d / np.linalg.norm(verts, axis=1), -1, 1)))
        k = np.clip(1.0 - (angle - CARUNCLE_DEG) / CARUNCLE_DEG, 0.0, 1.0)
        k = k * k * (3 - 2 * k) * np.clip(grow * 3.0, 0.0, 1.0)
        colour = colour * (1.0 - k[:, None]) + np.asarray(caruncle, np.float64)[None] * k[:, None]
    opacity = np.clip((out[used] - SOCKET_SHOW) / SOCKET_FADE, 0.0, 1.0)
    return verts, remap[f[shown]], np.clip(colour, 0.0, 1.0), opacity * opacity * (3 - 2 * opacity)


# ---------------------------------------------------------------------------------------------------------------- 3D eyelashes & tearline

LASH_COLS = 18         # columns along each eyelid margin
LASH_ROWS = 4          # rows from root (0) to curved tip (3)
LASH_UPPER_LEN = 0.22  # upper lash max length as share of lid opening width (~6–6.8 mm on a 30 mm eye)
LASH_LOWER_LEN = 0.085 # lower lash max length as share of lid opening width (~2.4–2.7 mm, delicate)
LASH_RGB = np.array([0.055, 0.042, 0.036])  # natural dark espresso-charcoal lashes (sRGB)


def lash_texture(colour: np.ndarray | None = None, width: int = 512, height: int = 256, seed: int = 23) -> np.ndarray:
    """Procedural RGBA alpha-cutout eyelash atlas (height, width, 4) uint8.
    Top half (v in [0.5, 1.0]): upper lashes (fuller, longer outer sweep, 96 individual tapered curved hairs with natural clumping).
    Bottom half (v in [0.0, 0.5]): lower lashes (delicate, shorter, sparser hairs).
    Within each band, root is at the band's bottom and tip is at the band's top; u runs inner corner (0) -> outer corner (1)."""
    rng = np.random.default_rng(seed)
    rgb_base = LASH_RGB if colour is None else np.clip(np.asarray(colour, np.float64), 0.02, 0.35)
    alpha = np.zeros((height, width), np.float64)
    shade = np.ones((height, width), np.float64)
    half_h = height // 2

    def draw_band(row_start: int, rows: int, n_hairs: int, min_len: float, max_len: float,
                  root_band: float, sweep: float, width_px: tuple[float, float]) -> None:
        v = np.linspace(1.0, 0.0, rows)[:, None]  # row 0 of band is tip (1), last row is root (0)
        u_px = (np.arange(width) + 0.5)[None, :]
        band_a = np.zeros((rows, width), np.float64)
        band_s = np.ones((rows, width), np.float64)
        # Natural eyelash clump attractors (groups of 2-3 lashes converge delicately near tips)
        n_clumps = max(n_hairs // 4, 8)
        clumps = np.linspace(0.06, 0.95, n_clumps) + rng.uniform(-0.015, 0.015, n_clumps)
        for i in range(n_hairs):
            u0 = 0.04 + 0.92 * (i + rng.uniform(0.1, 0.9)) / n_hairs
            # Arch length profile: shorter near inner corner (u=0), longest around u=0.68..0.85, tapering at outer corner
            profile = 0.42 + 0.58 * np.sin(np.pi * np.clip((u0 - 0.02) / 0.96, 0.0, 1.0) ** 0.72)
            # Natural variation so tips look organic, never trimmed with scissors
            length = np.clip((min_len + (max_len - min_len) * profile) * rng.uniform(0.76, 1.08), 0.18, 0.98)
            clump_u = clumps[int(np.argmin(np.abs(clumps - u0)))]
            tip_u = u0 + (clump_u - u0) * rng.uniform(0.25, 0.55) + sweep * (0.3 + 0.7 * u0) * rng.uniform(0.7, 1.3)
            # Quadratic curve along hair from root u0 to tip_u
            t = np.clip(v / max(length, 1e-6), 0.0, 1.0)
            cx = (u0 + (tip_u - u0) * (t ** 1.35)) * width
            w0 = rng.uniform(*width_px) * (0.7 + 0.3 * profile)
            hw = w0 * (1.0 - 0.82 * (t ** 1.15)) * (v <= length)
            a = np.clip(hw - np.abs(u_px - cx) + 0.55, 0.0, 1.0)
            s_hair = rng.uniform(0.75, 1.15) * (0.78 + 0.22 * t)
            top = a > band_a
            band_s = np.where(top, s_hair, band_s)
            band_a = np.maximum(band_a, a)
        # Soft dark lashline root base fading out cleanly at inner and outer ends
        end_fade = np.clip((u_px / width - 0.03) / 0.08, 0.0, 1.0) * np.clip((0.98 - u_px / width) / 0.06, 0.0, 1.0)
        root_a = np.clip((root_band - v) / max(root_band, 1e-6), 0.0, 1.0) * end_fade
        band_a = np.maximum(band_a, 0.92 * root_a)
        alpha[row_start:row_start + rows] = band_a
        shade[row_start:row_start + rows] = band_s

    # Row 0..half_h is top half of image (v in [0.5, 1.0]): upper lashes (fine tapered hairs, subtle root anchor)
    draw_band(0, half_h, n_hairs=112, min_len=0.38, max_len=0.92, root_band=0.055, sweep=0.030, width_px=(1.15, 1.95))
    # Row half_h..height is bottom half of image (v in [0.0, 0.5]): lower lashes (delicate sparse wisps)
    draw_band(half_h, height - half_h, n_hairs=56, min_len=0.26, max_len=0.72, root_band=0.025, sweep=0.020, width_px=(0.80, 1.35))

    rgb = np.clip(rgb_base[None, None, :] * shade[..., None], 0.0, 1.0)
    return np.round(255.0 * np.concatenate([rgb, alpha[..., None]], axis=-1)).astype(np.uint8)


def _resample_chain(V: np.ndarray, ids: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample an ordered vertex chain `ids` into `n` evenly arc-spaced points.
    Returns (points (n, 3), idx0 (n,), idx1 (n,), frac (n,)) so skinning weights and morphs interpolate linearly."""
    P = V[ids]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    total = max(float(arc[-1]), 1e-9)
    targets = np.linspace(0.0, total, n)
    idx0, idx1, frac = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.float64)
    pts = np.zeros((n, 3), np.float64)
    for k, s in enumerate(targets):
        j = int(np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(ids) - 2))
        span = max(float(arc[j + 1] - arc[j]), 1e-12)
        f = float(np.clip((s - arc[j]) / span, 0.0, 1.0))
        idx0[k], idx1[k], frac[k] = ids[j], ids[j + 1], f
        pts[k] = (1.0 - f) * P[j] + f * P[j + 1]
    return pts, idx0, idx1, frac


def lashes_mesh(V: np.ndarray, carried: np.ndarray, names: list[str], dense_w: np.ndarray,
                feats: dict[str, np.ndarray], placed: dict[str, Eye],
                colour: np.ndarray | None = None) -> Any:
    """Build 3D curved upper and lower eyelash strips for both eyes as one skinned `rig_glb.SkinMesh` (`lashes`)
    inheriting exact eyelid bone weights and all face-shape morph offsets (with smooth downward curl on eyeBlink
    so lashes never poke into the eyeball or float upward when blinking)."""
    from anatomy.grow import rig as R, rig_glb as G

    V = np.asarray(V, np.float64)
    carried = np.asarray(carried, np.float64)
    dense_w = np.asarray(dense_w, np.float64)
    A = len(names)
    verts_all, uvs_all, faces_all, w_all, morph_all = [], [], [], [], []
    v_offset = 0

    for side in ("l", "r"):
        S = side.upper()
        rim = feats.get(f"eye_opening_{S}")
        if rim is None or len(rim) < 6:
            continue
        eye = placed[side]
        sides = margin_sides(V, rim)
        c_lo, c_hi = sides["corners"]
        # Character frame: +x is subject's left, -x is subject's right.
        # Inner corner is closer to x=0: for L eye c_lo is inner, c_hi is outer; for R eye c_hi is inner, c_lo is outer.
        width = max(float(np.linalg.norm(V[c_hi] - V[c_lo])), 0.015)
        blink_idx = names.index(f"eyeBlink{'Left' if side == 'l' else 'Right'}") if f"eyeBlink{'Left' if side == 'l' else 'Right'}" in names else -1
        squint_idx = names.index(f"eyeSquint{'Left' if side == 'l' else 'Right'}") if f"eyeSquint{'Left' if side == 'l' else 'Right'}" in names else -1

        for band, is_upper in (("upper", True), ("lower", False)):
            mid_ids = sides[band]
            if len(mid_ids) < 2:
                continue
            # Order inner -> outer corner
            chain = np.r_[c_lo, mid_ids, c_hi] if side == "l" else np.r_[c_hi, mid_ids[::-1], c_lo]
            # Trim slightly inward from tear duct and outer corner so lashes start cleanly on the lid margin
            pts, i0, i1, f = _resample_chain(V, chain, LASH_COLS + 4)
            sl = slice(2, LASH_COLS + 2) if is_upper else slice(3, LASH_COLS + 1)
            pts, i0, i1, f = pts[sl], i0[sl], i1[sl], f[sl]
            ncols = len(pts)
            u_vals = np.linspace(0.04, 0.96, ncols)

            # Outward vector from eye centre + forward gaze (+Z)
            rad = pts - eye.centre
            rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
            out_dir = 0.65 * np.array([0.0, 0.0, 1.0])[None] + 0.35 * rad
            out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-12)
            # Slight outward fan toward outer corner (+x for L, -x for R)
            side_sign = 1.0 if side == "l" else -1.0
            fan = np.array([side_sign * 0.16, 0.0, 0.0])[None] * u_vals[:, None]
            up_vec = np.array([0.0, 1.0, 0.0])[None]

            length = width * (LASH_UPPER_LEN if is_upper else LASH_LOWER_LEN)
            # Gracefully curved lash profile across 4 rows (root -> mid1 -> mid2 -> tip)
            rows_p = []
            t_rows = np.linspace(0.0, 1.0, LASH_ROWS)
            for t in t_rows:
                if is_upper:
                    # Root anchored 0.15 mm out from lid margin, sweeping forward then curling gently up
                    fwd = (0.00015 + length * (0.86 * t - 0.12 * t * t))[:, None] if isinstance(t, np.ndarray) else (0.00015 + length * (0.86 * t - 0.12 * t * t))
                    curl = length * (-0.06 * t + 0.52 * (t ** 1.85))
                else:
                    # Lower lashes: delicate short forward-downward sweep
                    fwd = 0.00015 + length * (0.85 * t)
                    curl = -length * (0.28 * t + 0.22 * (t ** 1.6))
                d_row = out_dir * fwd + up_vec * curl + fan * (length * t)
                rows_p.append(pts + d_row)
            grid = np.stack(rows_p, axis=0)  # (LASH_ROWS, ncols, 3)

            # UVs (OpenGL v up: upper band in v=[0.52, 0.98], lower band in v=[0.02, 0.48])
            v_lo, v_hi = (0.52, 0.98) if is_upper else (0.02, 0.48)
            v_rows = np.linspace(v_lo, v_hi, LASH_ROWS)
            uu, vv = np.meshgrid(u_vals, v_rows)
            uv = np.stack([uu.ravel(), vv.ravel()], axis=1)

            # Base weights & morphs inherited from margin anchor vertices
            w_row = (1.0 - f)[:, None] * dense_w[i0] + f[:, None] * dense_w[i1]
            m_row = (1.0 - f)[None, :, None] * carried[:, i0] + f[None, :, None] * carried[:, i1]
            w_grid = np.tile(w_row[None, :, :], (LASH_ROWS, 1, 1)).reshape(-1, dense_w.shape[1])
            m_grid = np.tile(m_row[:, None, :, :], (1, LASH_ROWS, 1, 1))  # (A, LASH_ROWS, ncols, 3)

            # On eyeBlink (upper lashes): rotate lash curl smoothly downward as lid shuts so lashes sweep down cleanly
            if is_upper and blink_idx >= 0:
                for r_i, t in enumerate(t_rows):
                    if r_i == 0:
                        continue
                    # Drop the upward curl and tilt forward-downward smoothly with t
                    m_grid[blink_idx, r_i, :, 1] -= length * (0.72 * (t ** 1.4))
                    m_grid[blink_idx, r_i, :, 2] += length * (0.14 * t)
            if is_upper and squint_idx >= 0:
                for r_i, t in enumerate(t_rows):
                    if r_i == 0:
                        continue
                    m_grid[squint_idx, r_i, :, 1] -= length * (0.22 * (t ** 1.4))

            faces = []
            for r_i in range(LASH_ROWS - 1):
                for c_i in range(ncols - 1):
                    a = v_offset + r_i * ncols + c_i
                    b = a + 1
                    c_ = a + ncols
                    d = c_ + 1
                    faces += [(a, b, d), (a, d, c_)]
            f_arr = np.array(faces, np.int64)
            # Ensure every eyelash strip (L/R, upper/lower) winds cleanly outward (+Z / away from eye) so front normals are never flipped
            g_flat = grid.reshape(-1, 3)
            lf = f_arr - v_offset
            fn = np.cross(g_flat[lf[:, 1]] - g_flat[lf[:, 0]], g_flat[lf[:, 2]] - g_flat[lf[:, 0]])
            if float(fn[:, 2].sum()) < 0:
                f_arr = f_arr[:, ::-1].copy()

            verts_all.append(g_flat)
            uvs_all.append(uv)
            faces_all.append(f_arr)
            w_all.append(w_grid)
            morph_all.append(m_grid.reshape(A, -1, 3))
            v_offset += LASH_ROWS * ncols

    if not verts_all:
        return None
    V_l = np.concatenate(verts_all)
    F_l = np.concatenate(faces_all)
    UV_l = np.concatenate(uvs_all)
    W_l = np.concatenate(w_all)
    M_l = np.concatenate(morph_all, axis=1)
    ids, w = R.top_weights(W_l)
    tex = lash_texture(colour=colour)
    surface = G.Surface(base=tex, roughness=0.40, specular=0.30, mask=True, cutoff=0.40, double_sided=True, repeat=False)
    return G.SkinMesh(vertices=V_l, normals=R.vertex_normals(V_l, F_l), uv=UV_l, faces=F_l,
                      joint_ids=ids, weights=G.weights32(w), morph_names=names, morphs=M_l,
                      name="lashes", material="lashes", surface=surface)


def tearline_part(eye: Eye, V: np.ndarray, rim: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Delicate glistening wet tearline meniscus tucked cleanly along the lower eyelid waterline (around `eye.centre`).
    Returns (vertices, faces, rgba linear vertex colours) or None if rim is too short."""
    sides = margin_sides(V, rim)
    low = sides["lower"]
    if len(low) < 3:
        return None
    chain = np.r_[sides["corners"][0], low, sides["corners"][1]]
    pts, _, _, _ = _resample_chain(V, chain, 16)
    # Trim the very corner points so it sits cleanly inside the lower waterline
    pts = pts[1:-1]
    n = len(pts)
    t = np.linspace(0.0, 1.0, n)
    # Soft fade at inner & outer corners
    alpha = np.sin(np.pi * t) ** 0.7 * 0.48
    # Local points relative to eye centre, seated 0.12 mm outside eye surface along lower rim
    rel = pts - eye.centre
    rad_dir = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-12)
    theta = np.arccos(np.clip(rad_dir[:, 2], -1.0, 1.0))
    eye_r = radius_at(theta, eye.radius, eye.bulge, eye.limbus) + 0.00018
    base = rad_dir * eye_r[:, None]
    # Thin 0.7 mm ribbon sitting between eyeball and lower margin
    tang = np.gradient(base, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    up = np.cross(rad_dir, tang)
    if float(up[:, 1].mean()) < 0:
        up = -up
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    # 3 rows across meniscus (concave wet bead catching a crisp specular highlight)
    v0 = base - 0.00025 * up + 0.00015 * rad_dir
    v1 = base + 0.00010 * up + 0.00038 * rad_dir
    v2 = base + 0.00055 * up + 0.00008 * rad_dir
    verts = np.concatenate([v0, v1, v2], axis=0)
    faces = []
    for r in range(2):
        for i in range(n - 1):
            a = r * n + i
            b = a + 1
            c_ = a + n
            d = c_ + 1
            faces += [(a, b, d), (a, d, c_)]
    F = np.array(faces, np.int64)
    # Wind outward toward +z / rad_dir
    fn = np.cross(verts[F[:, 1]] - verts[F[:, 0]], verts[F[:, 2]] - verts[F[:, 0]])
    if float(np.sum(fn * verts[F].mean(axis=1))) < 0:
        F = F[:, ::-1].copy()
    # Pure dark liquid glass meniscus: specular catchlight only (zero bright white/grey opaque diffuse tape)
    a_rows = np.concatenate([0.06 * alpha, 0.30 * alpha, 0.04 * alpha])
    rgba = np.column_stack([np.full(len(verts), 0.04), np.full(len(verts), 0.03), np.full(len(verts), 0.03), a_rows])
    return verts, F, rgba


# ---------------------------------------------------------------------------------------------------------------- 3D eyebrow hair cards

BROW_COLS = 18
BROW_ROWS = 4
BROW_RGB = np.array([0.14, 0.10, 0.08])


def brow_texture(colour: np.ndarray | None = None, width: int = 512, height: int = 192, seed: int = 31) -> tuple[np.ndarray, np.ndarray]:
    """Procedural RGBA alpha-cutout eyebrow hair-card texture + tangent-space normal map (height, width, 4/3) uint8.
    u runs inner brow head (0) -> outer brow tail (1); v runs lower brow edge (0) -> upper brow edge (1).
    Draws ~185 individual angled, tapered brow hairs fanning upward at the inner head, sweeping diagonally across the body,
    and tapering cleanly toward the outer tail."""
    rng = np.random.default_rng(seed)
    rgb_base = BROW_RGB if colour is None else np.clip(np.asarray(colour, np.float64), 0.03, 0.55)
    alpha = np.zeros((height, width), np.float64)
    shade = np.ones((height, width), np.float64)
    hmap = np.full((height, width), 0.25, np.float64)
    u_grid = (np.arange(width) + 0.5)[None, :] / width
    v_grid = 1.0 - (np.arange(height) + 0.5)[:, None] / height  # row 0 is v=1 (top), last row is v=0 (bottom)

    n_hairs = 190
    for i in range(n_hairs):
        u0 = 0.03 + 0.92 * (i + rng.uniform(0.05, 0.95)) / n_hairs
        # Eyebrow fullness envelope: softer feathered inner head, fullest body u=0.18..0.68, fine tapered tail
        env_top = 0.72 + 0.24 * np.sin(np.pi * np.clip(u0 / 0.85, 0.0, 1.0)) * (1.0 - 0.55 * max(0.0, (u0 - 0.65) / 0.35))
        env_bot = 0.14 + 0.26 * max(0.0, (u0 - 0.62) / 0.38) + 0.08 * (1.0 - np.clip(u0 / 0.16, 0.0, 1.0))
        v0 = rng.uniform(env_bot, max(env_bot + 0.08, env_top - 0.12))
        # Natural anatomical growth angle: nearly vertical/up-outward at inner head, diagonal across arch, horizontal-down at tail
        if u0 < 0.20:
            du = rng.uniform(0.015, 0.045)
            dv = rng.uniform(0.24, 0.42)
        elif u0 < 0.68:
            du = rng.uniform(0.055, 0.105)
            dv = rng.uniform(0.10, 0.26) if v0 < 0.52 else rng.uniform(-0.14, 0.06)
        else:
            du = rng.uniform(0.050, 0.095)
            dv = rng.uniform(-0.18, -0.02)
        # Segment distance from every pixel in local bounding box
        u1, v1 = np.clip(u0 + du, 0.01, 0.99), np.clip(v0 + dv, 0.04, 0.96)
        r0 = max(0, int((1.0 - max(v0, v1)) * height) - 6)
        r1 = min(height, int((1.0 - min(v0, v1)) * height) + 7)
        c0 = max(0, int(min(u0, u1) * width) - 6)
        c1 = min(width, int(max(u0, u1) * width) + 7)
        if r1 <= r0 or c1 <= c0:
            continue
        uu = u_grid[:, c0:c1]
        vv = v_grid[r0:r1, :]
        su, sv = u1 - u0, v1 - v0
        len2 = max(su * su + sv * sv, 1e-8)
        t = np.clip(((uu - u0) * su + (vv - v0) * sv) / len2, 0.0, 1.0)
        # Slight organic arch bend
        pu = u0 + su * t
        pv = v0 + sv * t + 0.025 * np.sin(np.pi * t)
        dist_px = np.hypot((uu - pu) * width, (vv - pv) * height)
        hw = rng.uniform(1.1, 2.0) * (0.40 + 0.60 * np.sin(np.pi * np.clip(t * 0.85 + 0.1, 0.0, 1.0))) * (1.0 - 0.65 * t)
        a = np.clip(hw - dist_px + 0.6, 0.0, 1.0)
        # Feather density smoothly at inner start & outer tail
        end_w = np.clip((u0 - 0.02) / 0.08, 0.25, 1.0) * np.clip((0.98 - u0) / 0.14, 0.35, 1.0)
        a *= end_w
        s_val = rng.uniform(0.72, 1.24) * (0.85 + 0.15 * t)
        cyl = np.sqrt(np.clip(1.0 - (dist_px / np.maximum(hw, 0.4)) ** 2, 0.0, 1.0)) * (a > 0)
        sub_a = alpha[r0:r1, c0:c1]
        top = a > sub_a
        shade[r0:r1, c0:c1] = np.where(top, s_val, shade[r0:r1, c0:c1])
        hmap[r0:r1, c0:c1] = np.where(top, 0.35 + 0.65 * cyl, hmap[r0:r1, c0:c1])
        alpha[r0:r1, c0:c1] = np.maximum(sub_a, a)

    rgb = np.clip(rgb_base[None, None, :] * shade[..., None], 0.0, 1.0)
    rgba = np.round(255.0 * np.concatenate([rgb, alpha[..., None]], axis=-1)).astype(np.uint8)
    hr, hx = np.gradient(hmap)
    n = np.stack([-3.8 * hx, 3.8 * hr, np.ones_like(hmap)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nrm = np.round(255.0 * (0.5 + 0.5 * n)).astype(np.uint8)
    return rgba, nrm


def brows_mesh(V: np.ndarray, F: np.ndarray, carried: np.ndarray, names: list[str], dense_w: np.ndarray,
               regions: dict[str, np.ndarray], feats: dict[str, np.ndarray],
               albedo: np.ndarray | None = None, uvs: np.ndarray | None = None, face_uvs: np.ndarray | None = None,
               colour: np.ndarray | None = None,
               drawn_surface: tuple[np.ndarray, np.ndarray] | None = None) -> Any:
    """Build 2-layer curved 3D eyebrow hair-card strips for both eyes as one skinned `rig_glb.SkinMesh` (`brows`),
    fitted directly to the painted eyebrow position on the forehead skin (or carrier brow ridge when unpainted),
    inheriting exact skin bone weights and all 52 ARKit face-shape morph offsets (`browDown`, `browInnerUp`, `browOuterUp`)."""
    import open3d as o3d

    from anatomy.grow import relief, rig as R, rig_glb as G

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    carried = np.asarray(carried, np.float64)
    dense_w = np.asarray(dense_w, np.float64)
    A = len(names)
    face_ids = np.asarray(regions.get("face", []), np.int64)
    if len(face_ids) < 30:
        return None
    skin_f = F[np.isin(F, regions["skin"]).all(axis=1)] if "skin" in regions else F
    V_nrm = R.vertex_normals(V, skin_f)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(skin_f, np.uint32)))
    fine_scene = None
    fine_nrm = None
    fine_v = fine_f = None
    if drawn_surface is not None and len(drawn_surface[0]) and len(drawn_surface[1]):
        fine_v = np.asarray(drawn_surface[0], np.float64)
        fine_f = np.asarray(drawn_surface[1], np.int64)
        fine_nrm = R.vertex_normals(fine_v, fine_f)
        fine_scene = o3d.t.geometry.RaycastingScene()
        fine_scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(fine_v, np.float32)),
                                 o3d.core.Tensor(np.ascontiguousarray(fine_f, np.uint32)))

    # Optional per-vertex albedo luminance on face to lock 3D brow cards dead-on to the portrait's painted eyebrows
    face_luma = None
    face_rgb = None
    if albedo is not None and uvs is not None and face_uvs is not None:
        h_a, w_a = albedo.shape[:2]
        v_uv = np.zeros((len(V), 2), np.float64)
        v_uv[F.ravel()] = np.asarray(uvs, np.float64)[np.asarray(face_uvs, np.int64).ravel()]
        uc = np.clip(np.rint(v_uv[:, 0] * (w_a - 1)).astype(np.int64), 0, w_a - 1)
        ur = np.clip(np.rint((1.0 - v_uv[:, 1]) * (h_a - 1)).astype(np.int64), 0, h_a - 1)
        rgb_v = albedo[ur, uc].astype(np.float64) / 255.0
        face_rgb = rgb_v
        face_luma = 0.2126 * rgb_v[:, 0] + 0.7152 * rgb_v[:, 1] + 0.0722 * rgb_v[:, 2]

    face_pts = V[face_ids]
    verts_all, uvs_all, faces_all, w_all, morph_all = [], [], [], [], []
    sampled_colours = []
    v_offset = 0

    for side in ("l", "r"):
        S = side.upper()
        rim = feats.get(f"eye_opening_{S}")
        if rim is None or len(rim) < 6:
            continue
        sides = margin_sides(V, rim)
        c_lo, c_hi = sides["corners"]
        p_in, p_out = (V[c_lo], V[c_hi]) if side == "l" else (V[c_hi], V[c_lo])
        eye_w = max(float(np.linalg.norm(p_out - p_in)), 0.018)
        eye_y = float(np.max(V[rim, 1]))
        side_sign = 1.0 if side == "l" else -1.0

        # Brow horizontal span: slightly inward from inner eye corner to ~22% past outer corner
        x_in = p_in[0] - side_sign * 0.14 * eye_w
        x_out = p_out[0] + side_sign * 0.24 * eye_w
        u_cols = np.linspace(0.0, 1.0, BROW_COLS)
        x_cols = x_in + (x_out - x_in) * u_cols

        # Baseline anatomical brow arch height above upper eyelid margin
        arch_y = eye_y + eye_w * (0.26 + 0.13 * np.sin(np.pi * np.clip(u_cols / 0.85, 0.0, 1.0))
                                  - 0.08 * np.maximum(0.0, (u_cols - 0.68) / 0.32))
        brow_h = eye_w * (0.24 * (1.0 - 0.42 * (u_cols ** 1.6)) * (0.72 + 0.28 * np.clip(u_cols / 0.16, 0.0, 1.0)))

        # If painted albedo is available, lock arch_y and brow_h tightly to the actual darkest painted brow stripe on the forehead
        if face_luma is not None:
            band_mask = ((face_pts[:, 1] >= eye_y + 0.14 * eye_w) & (face_pts[:, 1] <= eye_y + 0.72 * eye_w)
                         & (face_pts[:, 2] > min(p_in[2], p_out[2]) - 0.03)
                         & ((face_pts[:, 0] - x_in) * side_sign >= -0.006) & ((x_out - face_pts[:, 0]) * side_sign >= -0.006))
            if band_mask.sum() >= 20:
                bp = face_pts[band_mask]
                bl = face_luma[face_ids[band_mask]]
                brgb = face_rgb[face_ids[band_mask]]
                # Reference skin luma from upper half of band (above brow)
                skin_l = float(np.quantile(bl, 0.82))
                dark = bl < skin_l - 0.08
                if dark.sum() >= 8:
                    sampled_colours.append(np.median(brgb[dark], axis=0))
                    # Fit smooth arch Y per column from dark painted brow vertices
                    fit_y = arch_y.copy()
                    for ci, xc in enumerate(x_cols):
                        near_c = dark & (np.abs(bp[:, 0] - xc) <= 0.22 * eye_w)
                        if near_c.sum() >= 2:
                            weights_c = np.maximum(skin_l - bl[near_c], 0.01) ** 2
                            fit_y[ci] = float(np.sum(bp[near_c, 1] * weights_c) / np.sum(weights_c))
                    # Smooth fitted arch curve so cards never jaggedly jump
                    k_sm = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
                    pad_y = np.pad(fit_y, 2, mode="edge")
                    arch_y = np.convolve(pad_y, k_sm, mode="valid")

        # Build 2 curved skin-hugging layers (inner base layer +0.45 mm, outer feathery highlight layer +1.15 mm)
        z_front = float(max(p_in[2], p_out[2])) + 0.06
        for layer_i, lift_m in enumerate((0.00045, 0.00115)):
            t_rows = np.linspace(-0.5, 0.5, BROW_ROWS)
            grid_p = np.zeros((BROW_ROWS, BROW_COLS, 3), np.float64)
            grid_w = np.zeros((BROW_ROWS, BROW_COLS, dense_w.shape[1]), np.float64)
            grid_m = np.zeros((A, BROW_ROWS, BROW_COLS, 3), np.float64)
            # Slight upward fan on outer layer tips for real 3D hair volume off the brow bone
            tip_flare = 0.00045 if layer_i == 1 else 0.00015
            for r_i, tr in enumerate(t_rows):
                ys = arch_y + tr * brow_h * (1.08 if layer_i == 1 else 0.96)
                rays = np.column_stack([x_cols, ys, np.full(BROW_COLS, z_front), np.zeros(BROW_COLS), np.zeros(BROW_COLS), np.full(BROW_COLS, -1.0)]).astype(np.float32)
                ans = scene.cast_rays(o3d.core.Tensor(rays))
                t_hit = ans["t_hit"].numpy().astype(np.float64)
                p_id = ans["primitive_ids"].numpy().astype(np.int64)
                p_uv = ans["primitive_uvs"].numpy().astype(np.float64)
                fine_hit = fine_scene.cast_rays(o3d.core.Tensor(rays)) if fine_scene is not None else None
                ft_hit = fine_hit["t_hit"].numpy().astype(np.float64) if fine_hit is not None else None
                fp_id = fine_hit["primitive_ids"].numpy().astype(np.int64) if fine_hit is not None else None
                fp_uv = fine_hit["primitive_uvs"].numpy().astype(np.float64) if fine_hit is not None else None
                for c_i in range(BROW_COLS):
                    if np.isfinite(t_hit[c_i]) and p_id[c_i] < len(skin_f):
                        tri = skin_f[p_id[c_i]]
                        bu, bv = p_uv[c_i, 0], p_uv[c_i, 1]
                        bw = np.array([1.0 - bu - bv, bu, bv], np.float64)
                        pt = bw @ V[tri]
                        n_s = bw @ V_nrm[tri]
                        n_s /= max(float(np.linalg.norm(n_s)), 1e-9)
                        if fine_scene is not None and np.isfinite(ft_hit[c_i]) and fp_id[c_i] < len(fine_f):
                            ftri = fine_f[fp_id[c_i]]
                            fbu, fbv = fp_uv[c_i, 0], fp_uv[c_i, 1]
                            fbw = np.array([1.0 - fbu - fbv, fbu, fbv], np.float64)
                            pt = fbw @ fine_v[ftri]
                            n_s = fbw @ fine_nrm[ftri]
                            n_s /= max(float(np.linalg.norm(n_s)), 1e-9)
                        flare = tip_flare * max(0.0, tr + 0.5)
                        grid_p[r_i, c_i] = pt + n_s * (lift_m + flare)
                        grid_w[r_i, c_i] = bw @ dense_w[tri]
                        grid_m[:, r_i, c_i] = np.tensordot(bw, carried[:, tri], axes=([0], [1]))
                    else:
                        # Fallback to nearest face vertex
                        q_pt = np.array([x_cols[c_i], ys[c_i], float(p_in[2])])
                        k_near = int(face_ids[np.argmin(np.linalg.norm(face_pts - q_pt, axis=1))])
                        grid_p[r_i, c_i] = V[k_near] + V_nrm[k_near] * lift_m
                        grid_w[r_i, c_i] = dense_w[k_near]
                        grid_m[:, r_i, c_i] = carried[:, k_near]

            uu, vv = np.meshgrid(u_cols, np.linspace(0.02, 0.98, BROW_ROWS))
            uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
            faces = []
            for r_i in range(BROW_ROWS - 1):
                for c_i in range(BROW_COLS - 1):
                    a = v_offset + r_i * BROW_COLS + c_i
                    b = a + 1
                    c_ = a + BROW_COLS
                    d = c_ + 1
                    faces += [(a, b, d), (a, d, c_)]
            f_arr = np.array(faces, np.int64)
            g_flat = grid_p.reshape(-1, 3)
            lf = f_arr - v_offset
            fn = np.cross(g_flat[lf[:, 1]] - g_flat[lf[:, 0]], g_flat[lf[:, 2]] - g_flat[lf[:, 0]])
            if float(fn[:, 2].sum()) < 0:
                f_arr = f_arr[:, ::-1].copy()
            verts_all.append(g_flat)
            uvs_all.append(uv)
            faces_all.append(f_arr)
            w_all.append(grid_w.reshape(-1, dense_w.shape[1]))
            morph_all.append(grid_m.reshape(A, -1, 3))
            v_offset += BROW_ROWS * BROW_COLS

    if not verts_all:
        return None
    V_b = np.concatenate(verts_all)
    F_b = np.concatenate(faces_all)
    UV_b = np.concatenate(uvs_all)
    W_b = np.concatenate(w_all)
    M_b = np.concatenate(morph_all, axis=1)
    ids, w = R.top_weights(W_b)
    brow_col = colour
    if sampled_colours:
        sc = np.mean(sampled_colours, axis=0)
        brow_col = sc if brow_col is None else np.clip(0.65 * sc + 0.35 * np.asarray(brow_col, np.float64), 0.03, 0.55)
    tex, nrm = brow_texture(colour=brow_col)
    n_b = R.vertex_normals(V_b, F_b)
    tang = relief.tangents(V_b, F_b, UV_b, F_b, n_b)
    surface = G.Surface(base=tex, normal=nrm, normal_scale=0.85, roughness=0.38, specular=0.55,
                        mask=True, cutoff=0.36, double_sided=True, repeat=False)
    return G.SkinMesh(vertices=V_b, normals=n_b, uv=UV_b, faces=F_b,
                      joint_ids=ids, weights=G.weights32(w), morph_names=names, morphs=M_b,
                      name="brows", material="brows", surface=surface, tangents=tang)
