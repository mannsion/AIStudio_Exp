"""The bust: the head sculpted as a figure of its own and grafted onto the body's sculpt (`docs/grow.md`, Bust).

The generator reads each of the ten views of a whole figure at 1024 px, where a face is a few dozen pixels wide, so a body's
sculpt has no eyes, tusks or mouth to speak of. The head is drawn again from the portrait as a ring of views of a bust (head, neck,
the shoulders' tops) and sculpted by the same generator on its own, then grafted. Two geometry steps make that possible:

`cut` (op `grow_bust`): from the views stage's quick 3D guess of the whole figure (generator frame: +Y up, front +Z), rebuilt as
one closed solid (`solid`, the shards it carries dropped), measured by sections:
- each arm's axis (`landmarks.arm_axes`) and, walking in from its tip, ARM_STEPS sections across it: the free arm's
  thickness is the median vertical extent of its sections from 25 to 60 % of the way from the middle line to the tip; the arm
  leaves the trunk where its section first stands JOIN_EXTENT times taller than that (the section has taken in the trunk's side).
  The arm's root is half way between the last free section and that one; the armpit is the lowest point of the last free
  section, the shoulders' line its highest;
- the chin: going up from half way between the armpits and the shoulders' line, where the profile at the middle line first steps
  forward by CHIN_STEP neck radii within two sections (the jaw's underside); the neck: the least section around the middle line
  below the chin (hair hanging round it makes a loop of its own and is not counted; a bull neck's least section is up in the face,
  which is why the chin is found first), and with no chin the least between the shoulders' line and half way to the top; its
  base: going down from there, the first section NECK_BASE_WIDTH times as wide (the trapezius and shoulders have begun); the head:
  everything above the neck's least section, its widest section and the face's width (the front half of the section FACE_LEVEL of
  the way from the neck to the top).
The cuts: everything above the armpits' height (a portrait shows the shoulders' tops and the top of the chest), less what lies
beyond each arm's root plane (perpendicular to the arm's axis) below the neck or out past the head's reach (the head's widest
section's half width from the neck's axis, so a hand raised above the neck goes with its arm): a long ear or wide hair beside
the head is never cut. The solid is cut as a signed distance field (the figure's and the cut planes' joined by max) on a grid
of BUST_VOXELS along its longest side and contoured, so it is closed by construction, cuts flat and everything else on the guess's surface.
The unit frame: the frame the guide renderer draws a guess in (`alignedScale` 1.1 about the origin, a frame 1.1 units tall at the
cameras' distance: 1.0 guess unit, 1024 px a view). A whole guess stands with its longest side FRAME_FILL of that (measured: 0.89
to 0.97, the camera rig's rule 1/1.1) about the box's middle, so the bust is scaled to the same longest side and centred on its
box: the same ten cameras and the same renderer draw it as they draw a whole body.

`graft` (op `grow_graft`): the bust's sculpt into the body's sculpt. Both are generator sculpts (double walled shells of a million
triangles, several pieces). Two trimmed similarity registrations (nearest points, the worst share dropped, Umeyama's similarity):
the guess's bust (`bust.glb` back in the guess's frame, times the renderer's 1.1, its flat cuts left out) to the body's sculpt
(the guess and the body's sculpt are two reconstructions), then the bust's sculpt's head (above the neck's least section) to the
body's head, started where the first one and `bust.json` put it. The band is measured on the body's sculpt itself (`band`):
about the neck's least section the guess gives, the longest run of sections that are the neck's alone (no jaw hanging in front, no
shoulder's top beside it) before the neck widens into the shoulders; the cut is a horizontal plane at its bottom, and a band shorter
than BAND_MIN neck radii (a bull neck, its chin on its shoulders) reaches up over the jaw's underside. The head's pieces are the
neck's (crossing the cut within NECK_SEED neck radii of its axis), whatever crosses the cut near it and reaches up past the band
(hair, a shell of its own) and what floats wholly in the head; the body keeps everything below the cut and every other piece (a
shoulder's top the cut grazes, a hand raised above it), the bust gives its head's pieces above the cut. Over the band the bust's
surface is eased onto the body's: each vertex moves toward the nearest point of the body's surface that faces the same way
(outer wall to outer wall, inner to inner, hair to hair), all the way at the cut and not at all at the band's top (smoothstep),
so the union has no step. The bust is cut a body's edge above the body (SEAM_GAP) and the two cut edges are zipped loop to loop
(opposite winding, nearest) by a row of triangles on the body's surface. Whatever crosses the cut
(long hair, the shell's inner wall) is cut, eased and zipped the same way: a loop on one side with no partner on the other (a
hole, or a sheet the other side doubles) is counted, never hidden.
"""

from __future__ import annotations

import math

import numpy as np

from anatomy.grow.landmarks import front_at
from anatomy.grow.sections import Slicer, basis

SCHEMA = "aistudio.grow.bust/1"
GRAFT_SCHEMA = "aistudio.grow.graft/1"
ALIGNED_SCALE = 1.1  # the guide renderer's `alignedScale`: the guess times this is the frame the views and the sculpt are made in
FRAME_FILL = 1.0 / 1.1  # a figure's longest side in the unit frame (the camera rig's FRAME_PAD; guesses measure 0.89 to 0.97)
FRAME_HEIGHT = 1.0  # the views' frame in unit (guess) units: 1.1 units at the cameras' distance, over the renderer's 1.1
VIEW_PX = 1024  # what the generator reads a view at
REBUILD_VOXELS = 500  # voxels along the guess's height when it is rebuilt as one closed solid (its detail is coarser than that)
TAUBIN_ROUNDS = 30  # smoothing rounds after the contour, so no voxel steps remain (the volume kept)
BUST_VOXELS = 256  # grid steps along the bust's longest side for its cut
ARM_STEPS = 200  # sections along an arm, tip to middle line
JOIN_EXTENT = 2.0  # an arm's section this many times taller than the free arm has taken in the trunk's side
NECK_BASE_WIDTH = 2.0  # going down from the neck's least section, a section this many times as wide is the shoulders'
NECK_WINDOW = 0.5  # with no chin found, the neck's least section is looked for from the shoulders' line up this share of the way to the top
CHIN_STEP = 0.5  # neck radii: the profile stepping forward this much within two sections (a quarter of a percent of the height apart) is the jaw's underside
FACE_LEVEL = 0.4  # the face's width is measured this share of the way from the neck's least section to the top
HEAD_OVER_NECK = 0.7  # a head's widest section is at least this many times its neck's width (measured 0.91 for the orc's bull neck, 2 to 2.8 else)
HEAD_SHARE = 0.06  # ... and it stands at least this share of the figure's height above the neck (measured 0.096 to 0.14)

# the graft
TRIM_KEEP = 0.7  # a registration keeps this share of its nearest pairs (the rest: hair that differs, the arms' stumps, caps)
ICP_ROUNDS = 400  # point to point converges slowly along a round head; it stops early once a round moves nothing
SAMPLES = 40_000  # points a registration draws from each side
BAND_NECK = 1.2  # the band reaches at most this many neck radii below the neck's least section ...
BAND_ABOVE_BASE = 0.25  # ... but no lower than this share of the way up to it from the neck's base
FACING = 0.3  # a body point a bust vertex is eased onto faces the same way: their normals' cosine at least this
PULL_NEAR, PULL_FAR = 0.25, 0.5  # neck radii: a bust vertex this far from the body's surface eases fully ... not at all
MATCH = 0.5  # neck radii: two seam loops farther apart than this (mean nearest distance) are not partners
SEAM_GAP = 1.0  # the body's median edges between the body's cut and the bust's (the zip's row of triangles)
SMALL_LOOP = 0.1  # a seam loop shorter than this share of the neck's girth is a crumb (a speck of the shell), not counted
HEAD_COLUMN = 2.5  # the head's pieces at the cut lie within this many head half widths of the neck's axis
BAND_STEP = 0.05  # neck radii between the sections the band is measured at
NECK_GROW = 1.3  # the band ends where the neck's girth has grown by this much (the shoulders have begun)
BAND_MIN = 0.4  # neck radii: the least band; a shorter run of the neck alone reaches up over the jaw's underside to this
NECK_SEED = 2.0  # neck radii: a piece crossing the cut this near the neck's axis is the neck (a neck is no rounder than that)


# ------------------------------------------------------------------------------------------------------------------ helpers


def weld(V: np.ndarray, F: np.ndarray, tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Vertices closer than `tol` merged (a generator's guess comes split at its UV seams) and the faces that collapse dropped."""
    q = np.round(np.asarray(V, np.float64) / tol).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    G = inverse.reshape(-1)[np.asarray(F, np.int64)]
    ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    return np.asarray(V, np.float64)[first], G[ok]


def compact(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(F, return_inverse=True)
    return V[used], inverse.reshape(-1, 3)


def face_components(n: int, F: np.ndarray) -> np.ndarray:
    """Each face's piece (faces sharing a vertex are one piece)."""
    from anatomy.ops.grow_mold import components

    return components(n, F)[F[:, 0]]


def face_normals(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit face normals and face areas."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-30)[:, None], 0.5 * a


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    from anatomy.grow.skin import vertex_normals as normals

    return normals(V, F)


def smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def similarity_matrix(scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = scale * np.asarray(R)
    M[:3, 3] = t
    return M


def apply(M: np.ndarray, P: np.ndarray) -> np.ndarray:
    return np.asarray(P, np.float64) @ M[:3, :3].T + M[:3, 3]


def matrix_scale(M: np.ndarray) -> float:
    return float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))


def matrix_turn_deg(M: np.ndarray) -> float:
    R = M[:3, :3] / matrix_scale(M)
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


# ------------------------------------------------------------------------------------------------------------- the figure


def solid(V: np.ndarray, F: np.ndarray, voxels: int = REBUILD_VOXELS) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """One closed, outward-wound surface of a guess, whatever its triangles are: every triangle, sampled finer than half a voxel,
    marks a voxel shell (`voxels` along the height), the outside is flooded from the grid's corner with no closing, everything
    not reached is inside, and where the flood got in through a hole the voxels it reached are decided by enclosure
    (`grow_mold.enclosed`), so real gaps (an armpit, fingers) stay open; the solid is smoothed (sigma one voxel), contoured by
    marching cubes, Taubin-smoothed (TAUBIN_ROUNDS) and moved back in by the half voxel the contour stands out. A guess is one
    painted surface, not a generator's double-walled sculpt, so this coarse rebuild is all it needs (the mold's own rebuild
    reads a sculpt's two walls on a far finer lattice). Returns the surface, the voxel size and the enclosure's counts."""
    import open3d as o3d
    from scipy import ndimage
    from skimage.measure import marching_cubes

    from anatomy.ops.grow_mold import enclosed, signed_volume

    lo, hi = V.min(axis=0), V.max(axis=0)
    size = float(hi[1] - lo[1]) / voxels
    pad = 4
    origin = lo - pad * size
    dims = np.ceil((hi - lo) / size).astype(int) + 2 * pad + 1
    tri = V[F]
    shell = np.zeros(dims, bool)

    def mark(points: np.ndarray) -> None:
        idx = np.clip(np.floor((points - origin) / size).astype(int), 0, dims - 1)
        shell[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    mark(V)
    longest = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    steps = np.clip(np.ceil(longest / (0.5 * size)).astype(int), 1, 64)
    for k in np.unique(steps):
        group = tri[steps == k]
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = a + b <= k
        u, v = a[keep] / k, b[keep] / k
        chunk = max(1, 4_000_000 // len(u))
        for start in range(0, len(group), chunk):
            g = group[start:start + chunk]
            pts = g[:, None, 0] + u[None, :, None] * (g[:, None, 1] - g[:, None, 0]) + v[None, :, None] * (g[:, None, 2] - g[:, None, 0])
            mark(pts.reshape(-1, 3))
    labels, _ = ndimage.label(~shell)
    outside = labels == labels[0, 0, 0]
    del labels
    inside, enclosure = enclosed(V, F, outside, origin, size)
    field = ndimage.gaussian_filter(inside.astype(np.float32), 1.0)
    verts, faces, _, _ = marching_cubes(field, 0.5)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts.astype(np.float64) * size + origin),
                                     o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh = mesh.filter_smooth_taubin(number_of_iterations=TAUBIN_ROUNDS)
    Vn = np.asarray(mesh.vertices, np.float64)
    Fn = faces.astype(np.int64)
    if signed_volume(Vn, Fn) < 0:
        Fn = Fn[:, ::-1].copy()
    return Vn - 0.5 * size * vertex_normals(Vn, Fn), Fn, size, enclosure


def closed_figure(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """The guess as one closed, outward-wound solid: welded, rebuilt by `solid` (voxels, flood, enclosure), the largest solid
    kept (the shards a pixel-aligned guess carries at the box's edges are dropped and counted)."""
    from anatomy.ops.grow_mold import edge_facts, keep_largest

    Vw, Fw = weld(V, F)
    pieces = int(np.unique(face_components(len(Vw), Fw)).size)
    Vr, Fr, voxel, _ = solid(Vw, Fw, REBUILD_VOXELS)
    Vr, Fr, stray = keep_largest(Vr, Fr)
    return Vr, Fr, {"piecesIn": pieces, "facesIn": int(len(F)), "voxel": float(voxel), "faces": int(len(Fr)),
                    "strayPieces": stray["pieces"], "strayShare": stray["share"], "edges": edge_facts(Fr)}


def _containing(loops, p):
    inside = [l for l in loops if l.area > 0 and l.contains(p)]
    return min(inside, key=lambda l: l.area) if inside else None


def _up_extent(loop, origin: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
    """The lowest and highest world y of a loop cut by the plane (origin, normal)."""
    _, u, w = basis(normal)
    seg = loop.segments.reshape(-1, 2)
    y = origin[1] + seg[:, 0] * u[1] + seg[:, 1] * w[1]
    return float(y.min()), float(y.max())


def measure(V: np.ndarray, F: np.ndarray) -> dict:
    """What the cuts are decided from (module docstring), in the figure's own frame. A rule that finds nothing fails in words."""
    from anatomy.grow.landmarks import arm_axes, crotch_height

    V = np.asarray(V, np.float64)
    floor, top = float(V[:, 1].min()), float(V[:, 1].max())
    height = top - floor
    sl = Slicer(V, F)
    shifted = Slicer(V - np.array([0.0, floor, 0.0]), F)
    crotch = crotch_height(shifted, height) + floor
    axes = arm_axes(V - np.array([0.0, floor, 0.0]), crotch - floor)
    arms = {}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        d = np.asarray(axes[side]["direction"], np.float64)
        c = np.asarray(axes[side]["centre"], np.float64) + np.array([0.0, floor, 0.0])
        tip = float(((V - c) @ d).max())
        middle = float(-(c @ d))  # the station of the middle line (x = 0 on the axis)
        stations = np.linspace(tip - 0.005 * height, middle, ARM_STEPS)
        rows = []
        prev = None
        for s in stations:
            p = c + s * d
            loops = [l for l in sl.cut(p, d) if l.area > 1e-10]
            if not loops:
                continue
            ref = p if prev is None else prev
            loop = min(loops, key=lambda l: float(np.linalg.norm(l.centroid - ref)))
            prev = loop.centroid
            lo, hi = _up_extent(loop, p, d)
            rows.append((float(s), lo, hi, loop.centroid))
        if len(rows) < 20:
            raise ValueError(f"The {'left' if sign > 0 else 'right'} arm could not be followed in from its tip.")
        st = np.array([r[0] for r in rows])
        extent = np.array([r[2] - r[1] for r in rows])
        free = (st - middle >= 0.25 * (tip - middle)) & (st - middle <= 0.6 * (tip - middle))
        if free.sum() < 5:
            raise ValueError("The arms are too short to measure their thickness.")
        thick = float(np.median(extent[free]))
        inward = np.where(st - middle < 0.6 * (tip - middle))[0]
        joined = [k for k in inward if extent[k] > JOIN_EXTENT * thick]
        if not joined or joined[0] == 0:
            raise ValueError(f"The {'left' if sign > 0 else 'right'} arm never meets the trunk: is this a figure in a T or A pose?")
        k = joined[0]
        root = 0.5 * (st[k - 1] + st[k])
        arms[side] = {"direction": d, "centre": c, "rootStation": float(root), "root": c + root * d, "thickness": thick,
                      "armpitY": rows[k - 1][1], "shoulderY": rows[k - 1][2], "tipStation": tip}
    armpit = min(arms["L"]["armpitY"], arms["R"]["armpitY"])
    shoulders = 0.5 * (arms["L"]["shoulderY"] + arms["R"]["shoulderY"])
    # the neck: the least loop about the middle line from the shoulders' line up NECK_WINDOW of the way to the top
    step = height / 400.0
    rows = []
    ref = None
    y = armpit
    while y < top - step:
        loops = sl.horizontal(y)
        if ref is None:
            body = [l for l in loops if l.area > 0]
            ref = float(np.median([l.centroid[2] for l in body])) if body else 0.0
        loop = _containing(loops, np.array([0.0, ref]))
        if loop is not None:
            rows.append((y, loop))
            ref = float(loop.centroid[2])
        y += step
    # the chin: going up from half way between the armpits and the shoulders' line, the first place the profile at the middle
    # line steps forward by CHIN_STEP of the neck's radius within two sections (the jaw's underside); the neck is the least
    # section below it (a bull neck's least section is up in the face, so the face's is never taken for the neck's)
    start = 0.5 * (armpit + shoulders)
    seq = [(y, l) for y, l in rows if y >= start]
    least = min((l.area for y, l in seq if shoulders <= y <= shoulders + NECK_WINDOW * (top - shoulders)), default=None)
    if least is None:
        raise ValueError("No neck was found above the shoulders.")
    chin = None
    fronts = [front_at(l, float(l.centroid[0])) for _, l in seq]
    for k in range(2, len(seq)):
        if fronts[k] is not None and fronts[k - 2] is not None and seq[k][0] < top - 0.5 * (top - shoulders) \
                and fronts[k] - fronts[k - 2] > CHIN_STEP * math.sqrt(least / math.pi):
            chin = seq[k - 2][0]
            break
    if chin is not None and any(y <= chin for y, _ in seq):
        window = [(y, l) for y, l in seq if y <= chin]
    else:
        window = [(y, l) for y, l in rows if shoulders <= y <= shoulders + NECK_WINDOW * (top - shoulders)]
    neck_y, neck = min(window, key=lambda r: r[1].area)
    neck_width = float(neck.hi[0] - neck.lo[0])
    base = shoulders
    for y, l in reversed([r for r in rows if r[0] < neck_y]):
        if l.hi[0] - l.lo[0] > NECK_BASE_WIDTH * neck_width:
            base = y
            break
    above = [(y, l) for y, l in rows if y > neck_y]
    if not above:
        raise ValueError("Nothing stands above the neck: no head was found.")
    widest = max(float(l.hi[0] - l.lo[0]) for _, l in above)
    reach = max(max(abs(float(l.hi[0]) - float(neck.centroid[0])), abs(float(l.lo[0]) - float(neck.centroid[0]))) for _, l in above)
    face_y = neck_y + FACE_LEVEL * (top - neck_y)
    face = _containing(sl.horizontal(face_y), np.array([0.0, float(neck.centroid[2])]))
    face_width = widest
    if face is not None:
        seg = face.segments.reshape(-1, 2)
        front = seg[seg[:, 1] >= float(face.centroid[2])]
        face_width = float(np.ptp(front[:, 0])) if len(front) > 2 else float(face.hi[0] - face.lo[0])
    return {"floor": floor, "top": top, "height": height, "crotch": float(crotch), "armpit": float(armpit),
            "shoulders": float(shoulders), "neck": {"y": float(neck_y), "z": float(neck.centroid[2]), "x": float(neck.centroid[0]),
                                                    "width": neck_width, "radius": math.sqrt(max(neck.area, 0.0) / math.pi)},
            "neckBase": float(base), "chin": None if chin is None else float(chin), "head": {"height": top - float(neck_y), "widest": widest, "reach": reach, "faceWidth": face_width,
                                              "faceY": float(face_y)}, "arms": arms}


def cut_planes(m: dict) -> dict:
    """The cuts as planes {point, normal (out of the kept side)}; an arm's only below the neck's least section (`belowY`) or
    farther than `reach` from the neck's axis (`axisX`)."""
    out = {"bottom": {"point": [0.0, m["armpit"], 0.0], "normal": [0.0, -1.0, 0.0]}}
    for side in ("L", "R"):
        a = m["arms"][side]
        out[f"arm{side}"] = {"point": [float(x) for x in a["root"]], "normal": [float(x) for x in a["direction"]],
                             "belowY": m["neck"]["y"], "axisX": m["neck"]["x"], "reach": 1.1 * m["head"]["reach"]}
    return out


def arm_away(points: np.ndarray, plane: dict) -> np.ndarray:
    """Positive where an arm's cut takes the point away: beyond its plane and below the neck or out past the head's reach (a
    signed distance's bound, so it joins the figure's field by max)."""
    beyond = (points - np.asarray(plane["point"])) @ np.asarray(plane["normal"])
    low_or_out = np.maximum(plane["belowY"] - points[:, 1], np.abs(points[:, 0] - plane["axisX"]) - plane["reach"])
    return np.minimum(beyond, low_or_out)


def _field(points: np.ndarray, scene, planes: dict) -> np.ndarray:
    """The kept bust's signed distance (negative inside): the figure's and the cuts' joined by max."""
    import open3d as o3d

    f = scene.compute_signed_distance(o3d.core.Tensor(points.astype(np.float32))).numpy().astype(np.float64)
    b = planes["bottom"]
    f = np.maximum(f, (points - b["point"]) @ np.asarray(b["normal"]))
    for side in ("L", "R"):
        f = np.maximum(f, arm_away(points, planes[f"arm{side}"]))
    return f


def cut(V: np.ndarray, F: np.ndarray, m: dict, voxels: int = BUST_VOXELS) -> tuple[np.ndarray, np.ndarray, dict]:
    """The bust of the closed figure: the cuts' field contoured on a grid of `voxels` along the bust's longest side, the largest
    piece kept (the rest counted). Closed and outward wound by construction."""
    import open3d as o3d
    from skimage.measure import marching_cubes

    from anatomy.ops.grow_mold import keep_largest, signed_volume

    planes = cut_planes(m)
    keep = V[:, 1] >= m["armpit"]
    for side in ("L", "R"):
        keep &= arm_away(V, planes[f"arm{side}"]) <= 0
    if keep.sum() < 100:
        raise ValueError("Nothing of the figure lies inside the bust's cuts.")
    lo, hi = V[keep].min(axis=0), V[keep].max(axis=0)
    size = float(np.max(hi - lo)) / voxels
    lo, hi = lo - 3 * size, hi + 3 * size
    dims = np.ceil((hi - lo) / size).astype(int) + 1
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    field = np.empty(tuple(dims), np.float32)
    xs = lo[0] + np.arange(dims[0]) * size
    ys = lo[1] + np.arange(dims[1]) * size
    zs = lo[2] + np.arange(dims[2]) * size
    gy, gz = np.meshgrid(ys, zs, indexing="ij")
    for i, x in enumerate(xs):  # one slab at a time keeps the memory flat
        pts = np.stack([np.full(gy.size, x), gy.ravel(), gz.ravel()], axis=1)
        field[i] = _field(pts, scene, planes).reshape(gy.shape)
    field[[0, -1], :, :] = field[:, [0, -1], :] = field[:, :, [0, -1]] = size  # outside at the grid's walls
    verts, faces, _, _ = marching_cubes(field, 0.0)
    Vb = verts.astype(np.float64) * size + lo
    Fb = faces.astype(np.int64)
    Vb, Fb, stray = keep_largest(Vb, Fb)
    if signed_volume(Vb, Fb) < 0:
        Fb = Fb[:, ::-1].copy()
    return Vb, Fb, {"voxel": size, "planes": planes, "stray": stray}


def unit_frame(Vb: np.ndarray) -> dict:
    """The similarity from the bust in the guess's frame to the unit frame: its box's middle to the origin, its longest side to
    FRAME_FILL. Returns the unit-to-guess similarity (scale, translation, matrix) too."""
    lo, hi = Vb.min(axis=0), Vb.max(axis=0)
    middle = 0.5 * (lo + hi)
    longest = float(np.max(hi - lo))
    k = FRAME_FILL / longest  # guess to unit
    to_guess = similarity_matrix(1.0 / k, np.eye(3), middle)
    return {"scale": k, "middle": middle, "longest": longest, "toGuess": to_guess}


def paint(Vb: np.ndarray, parts: list) -> tuple[np.ndarray | None, dict]:
    """The guess's own colours on the bust's vertices (sRGB 0..1, (n, 3)), so the guide renderer draws the bust in colour as it
    draws the whole guess (the view model was trained on colour renders): each vertex (in the guess's frame) takes the colour of
    the nearest point of the guess's surface, read from that triangle's texture at its UV (bilinear; the texture's own sRGB) or
    from its vertex colours. `parts` are the guess's parts as `meshio.read_parts` gives them. A guess with neither has no colours
    to give: (None, facts). Facts: where the colours came from and how far the nearest surface lay (the rebuild smooths a voxel
    or two; a cap of a cut lies inside)."""
    import open3d as o3d

    coloured = [p for p in parts if (p.texture is not None and p.uv is not None) or p.colors is not None]
    if not coloured:
        return None, {"from": None, "vertices": int(len(Vb))}
    Vs, Fs, owner, offsets = [], [], [], []
    offset = 0
    for index, p in enumerate(coloured):
        Vs.append(np.asarray(p.vertices, np.float64))
        Fs.append(np.asarray(p.faces, np.int64) + offset)
        owner.append(np.full(len(p.faces), index))
        offsets.append(offset)
        offset += len(p.vertices)
    V, F, owner = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(owner)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    got = scene.compute_closest_points(o3d.core.Tensor(np.asarray(Vb, np.float32)))
    tri = got["primitive_ids"].numpy().astype(np.int64)
    bary = got["primitive_uvs"].numpy().astype(np.float64)  # (u, v): the point is (1 - u - v) a + u b + v c
    weights = np.stack([1.0 - bary[:, 0] - bary[:, 1], bary[:, 0], bary[:, 1]], axis=1)
    far = np.linalg.norm(got["points"].numpy().astype(np.float64) - Vb, axis=1)
    out = np.zeros((len(Vb), 3), np.float64)
    kinds = set()
    for index, p in enumerate(coloured):
        mine = owner[tri] == index
        if not mine.any():
            continue
        local = F[tri[mine]] - offsets[index]  # the triangle's corners in the part's own indices
        w = weights[mine]
        if p.texture is not None and p.uv is not None:
            kinds.add("texture")
            uv = (np.asarray(p.uv, np.float64)[local] * w[:, :, None]).sum(axis=1)
            out[mine] = sample_texture(p.texture, uv)
        else:
            kinds.add("vertex colours")
            out[mine] = (np.asarray(p.colors, np.float64)[local][:, :, :3] * w[:, :, None]).sum(axis=1)
    return np.clip(out, 0.0, 1.0), {"from": " and ".join(sorted(kinds)), "vertices": int(len(Vb)),
                                    "nearestMedian": float(np.median(far)), "nearestP99": float(np.quantile(far, 0.99))}


def sample_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """A texture's colours (sRGB 0..1) at UVs, bilinear, wrapped as glTF repeats: u to the right, v up from the image's bottom
    row (trimesh's convention for the UVs it reads, the image's rows top to bottom)."""
    image = np.asarray(texture, np.float64)[..., :3] / (255.0 if np.asarray(texture).dtype == np.uint8 else 1.0)
    h, w = image.shape[:2]
    x = np.mod(uv[:, 0], 1.0) * w - 0.5
    y = (1.0 - np.mod(uv[:, 1], 1.0)) * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    x1, y1 = np.clip(x0 + 1, 0, w - 1), np.clip(y0 + 1, 0, h - 1)
    x0, y0 = np.clip(x0, 0, w - 1), np.clip(y0, 0, h - 1)
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def face_pixels(width: float, unit_scale: float = 1.0) -> float:
    """A width in guess units, in the unit frame scaled by `unit_scale`, as pixels of a 1024 px view (the frame is
    FRAME_HEIGHT units tall at the cameras' distance)."""
    return width * unit_scale / FRAME_HEIGHT * VIEW_PX


# ------------------------------------------------------------------------------------------------------- registration


def sample(V: np.ndarray, F: np.ndarray, count: int, faces: np.ndarray | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """`count` points spread over the faces by area (only `faces` when given) and their face normals."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(F)) if faces is None else np.asarray(faces)
    if not len(idx):
        return np.zeros((0, 3)), np.zeros((0, 3))
    n, a = face_normals(V, F[idx])
    pick = rng.choice(len(idx), size=count, p=a / a.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    tri = V[F[idx[pick]]]
    return tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0]), n[pick]


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The similarity (4x4) that best takes src onto dst in least squares (Umeyama 1991)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    cov = b.T @ a / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var)
    return similarity_matrix(s, R, md - s * R @ ms)


def register(src: np.ndarray, dst: np.ndarray, start: np.ndarray, keep: float = TRIM_KEEP, rounds: int = ICP_ROUNDS) -> dict:
    """A trimmed similarity registration of the points `src` onto `dst` from `start` (4x4): each round the nearest `dst` point
    of every moved `src` point, the `keep` share of nearest pairs kept, Umeyama's similarity of those. Returns the matrix and
    the residuals: the kept pairs' RMS and the median of all."""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    M = np.asarray(start, np.float64).copy()
    for _ in range(rounds):
        moved = apply(M, src)
        d, j = tree.query(moved)
        cut_at = np.quantile(d, keep)
        k = d <= cut_at
        step = umeyama(moved[k], dst[j[k]])
        M = step @ M
        if np.abs(step - np.eye(4)).max() < 1e-7:
            break
    d, _ = tree.query(apply(M, src))
    kept = np.sort(d)[: max(1, int(keep * len(d)))]
    return {"matrix": M, "rms": float(np.sqrt(np.mean(kept ** 2))), "median": float(np.median(d)),
            "p90": float(np.quantile(d, 0.9))}


# ------------------------------------------------------------------------------------------------------------- the graft


def band(V: np.ndarray, F: np.ndarray, y1: float, lowest: float, axis: np.ndarray, column: float,
         neck_radius: float) -> tuple[float, float, dict]:
    """The band on the body's sculpt itself, about the neck's least section y1 the guess gives (the two are two
    reconstructions). Sections every BAND_STEP neck radii from `lowest` (at most BAND_NECK neck radii under y1) to BAND_MIN above
    it, within the head's column: a section is the neck's when an outer loop goes round the neck's axis, it has no more other loops
    within NECK_SEED neck radii of the axis than the fewest any section has (a jaw hanging in front, a shoulder's or trapezius's top
    beside it is one more; hair hanging round the neck is in all of them) and no more loops in the column than the fewest of
    those. The band is the longest run of such sections (the one
    nearest y1 among equals), cut short below where the neck's girth has grown by NECK_GROW from the run's top (the shoulders);
    the cut is its bottom. A band shorter than BAND_MIN neck radii (a bull neck: the chin rests on the shoulders) reaches up over
    the jaw's underside to that. Returns the cut, the band's top and what was seen."""
    c = V[F].mean(axis=1)
    near = np.hypot(c[:, 0] - axis[0], c[:, 2] - axis[1]) <= column
    sl = Slicer(V, F[near])
    girth = 2.0 * math.pi * neck_radius
    ks = np.arange(-int(np.floor((y1 - lowest) / (BAND_STEP * neck_radius))), int(round(BAND_MIN / BAND_STEP)) + 1)
    ys = y1 + ks * BAND_STEP * neck_radius
    rows = []
    for y in ys:
        loops = [l for l in sl.horizontal(float(y)) if l.area > 0 and l.perimeter >= SMALL_LOOP * girth]
        about = _containing(loops, np.array([axis[0], axis[1]]))
        beside = sum(1 for l in loops if l is not about
                     and np.hypot(l.centroid[0] - axis[0], l.centroid[2] - axis[1]) <= NECK_SEED * neck_radius)
        rows.append((float(y), about, len(loops), beside))
    if not any(r[1] is not None for r in rows):
        raise ValueError("The body's sculpt has no neck about the axis the guess put it on.")
    least = min(b for _, about, _, b in rows if about is not None)
    fewest = min(n for _, about, n, b in rows if about is not None and b == least)
    runs: list[list[int]] = []
    for i, (_, about, n, b) in enumerate(rows):
        if about is not None and b == least and n == fewest:
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
    best = None
    for run in runs:
        top = run[-1]
        keep = [i for i in reversed(run) if rows[i][1].perimeter <= NECK_GROW * rows[top][1].perimeter]
        keep = keep[: next((k for k in range(1, len(keep)) if keep[k] != keep[k - 1] - 1), len(keep))]
        key = (len(keep), -abs(rows[top][0] - y1))
        if best is None or key > best[0]:
            best = (key, keep[-1], top)
    if best is None:
        return y1, y1 + BAND_MIN * neck_radius, {"clean": False, "sections": len(rows), "loops": fewest, "beside": least, "raised": True}
    y0, top = rows[best[1]][0], rows[best[2]][0]
    return y0, max(top, y0 + BAND_MIN * neck_radius), {"clean": True, "sections": len(rows), "loops": fewest, "beside": least,
                                                         "raised": bool(top < y0 + BAND_MIN * neck_radius), "runTop": top}


def head_faces(V: np.ndarray, F: np.ndarray, y0: float, y1: float, axis: np.ndarray, neck: float, column: float,
               top: float) -> np.ndarray:
    """The faces of the head's pieces above the cut y0 (of the faces reaching above it, in pieces): the piece the neck is (it
    crosses y0 within `neck` of the neck's axis (x, z)), every piece that crosses y0 within `column` of the axis and reaches up
    past the band's top y1 (hair hanging down, a shell of its own), and every piece wholly above y0 within the column and below
    `top` (a bit inside the head). A shoulder's top or a trapezius the cut grazes reaches no higher than the band and stays the
    body's; so does a hand raised above the cut, out of the column."""
    above = np.where(V[F].max(axis=1)[:, 1] > y0)[0]
    out = np.zeros(len(F), bool)
    if not len(above):
        return out
    sub = F[above]
    label = face_components(len(V), sub)
    tri = V[sub]
    straddle = tri[:, :, 1].min(axis=1) <= y0
    centre = tri.mean(axis=1)
    off = np.hypot(centre[:, 0] - axis[0], centre[:, 2] - axis[1])
    count = int(label.max()) + 1
    high = np.zeros(count)
    np.maximum.at(high, label, np.where(off <= column, tri[:, :, 1].max(axis=1), -np.inf))
    far = np.zeros(count)
    np.maximum.at(far, label, off)
    crosses = np.zeros(count, bool)
    crosses[label[straddle]] = True
    is_neck = np.zeros(count, bool)
    is_neck[label[straddle & (off <= neck)]] = True
    near_cross = np.zeros(count, bool)
    near_cross[label[straddle & (off <= column)]] = True
    head = is_neck | (near_cross & (high > y1)) | (~crosses & (far <= column) & (high <= top) & (high > y0))
    out[above[head[label]]] = True
    return out


def clip(V: np.ndarray, F: np.ndarray, y0: float, keep_above: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The faces F cut by the plane y = y0, the side kept (above or below): faces wholly on it kept, faces across it split (a
    new vertex where an edge crosses, shared by the faces of that edge). Returns the vertices (V and the new ones after it),
    the kept faces and the cut's directed boundary edges (in the kept faces' winding)."""
    side = (V[:, 1] > y0) if keep_above else (V[:, 1] <= y0)
    s = side[F]
    whole = F[s.all(axis=1)]
    part = F[s.any(axis=1) & ~s.all(axis=1)]
    new: dict[tuple[int, int], int] = {}
    extra: list[np.ndarray] = []

    def point(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in new:
            pa, pb = V[a], V[b]
            t = (y0 - pa[1]) / (pb[1] - pa[1])
            p = pa + t * (pb - pa)
            p[1] = y0
            new[key] = len(V) + len(extra)
            extra.append(p)
        return new[key]

    faces = [whole]
    edges = []
    ins = side
    for tri in part:
        # rotate so the face's corners run in order; walk it, keeping the kept corners and the crossings
        poly = []
        cut_pts = []
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            if ins[a]:
                poly.append(a)
            if ins[a] != ins[b]:
                c = point(a, b)
                poly.append(c)
                cut_pts.append((len(poly) - 1, ins[a]))
        # the boundary edge runs from the crossing leaving the kept side to the crossing entering it, in the face's order
        leave = [p for p, was_in in cut_pts if was_in][0]
        enter = [p for p, was_in in cut_pts if not was_in][0]
        edges.append((poly[leave], poly[enter]))
        for k in range(1, len(poly) - 1):
            faces.append(np.array([[poly[0], poly[k], poly[k + 1]]], np.int64))
    Vn = np.concatenate([V, np.array(extra).reshape(-1, 3)]) if extra else V.copy()
    Fn = np.concatenate([f.reshape(-1, 3) for f in faces]).astype(np.int64) if faces else np.zeros((0, 3), np.int64)
    return Vn, Fn, np.array(edges, np.int64).reshape(-1, 2)


def loops(edges: np.ndarray) -> list[np.ndarray]:
    """The cut's boundary edges chained into loops (vertex ids in order), walked without regard to their direction (a
    generator's sculpt may be wound both ways in places), then each loop turned to run the way most of its edges do; a chain
    that does not close is kept as it is."""
    from collections import defaultdict

    nb: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        nb[int(a)].append(int(b))
        nb[int(b)].append(int(a))
    forward = {(int(a), int(b)) for a, b in edges}
    seen: set[int] = set()
    out = []
    for start in list(nb):
        if start in seen:
            continue
        chain = [start]
        seen.add(start)
        v = start
        while True:
            nxt = [u for u in nb[v] if u not in seen]
            if not nxt:
                break
            v = nxt[0]
            chain.append(v)
            seen.add(v)
        along = sum((a, b) in forward for a, b in zip(chain, chain[1:] + chain[:1]))
        out.append(np.array(chain if 2 * along >= len(chain) else chain[::-1], np.int64))
    return out


def loop_area(P: np.ndarray) -> float:
    """Signed area of a loop seen from above (x, z), counter-clockwise from +y positive."""
    x, z = P[:, 0], P[:, 2]
    return 0.5 * float(np.sum(z * np.roll(x, -1) - x * np.roll(z, -1)))


def loop_length(P: np.ndarray) -> float:
    return float(np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).sum())


def zip_loops(a: np.ndarray, b: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Triangles closing the band between two loops of the same seam: `a` runs in its faces' winding (below), `b` in its own
    (above, so the other way round the neck). Each new triangle takes a loop's edge the other way round, so the surface stays
    consistently wound; the shorter diagonal is taken at each step."""
    c = b[::-1]
    j0 = int(np.argmin(np.linalg.norm(V[c] - V[a[0]], axis=1)))
    c = np.roll(c, -j0)
    na, nc = len(a), len(c)
    i = j = 0
    out = []
    while i < na or j < nc:
        ai, ai1 = a[i % na], a[(i + 1) % na]
        cj, cj1 = c[j % nc], c[(j + 1) % nc]
        take_a = j >= nc or (i < na and np.linalg.norm(V[ai1] - V[cj]) <= np.linalg.norm(V[cj1] - V[ai]))
        if take_a:
            out.append((ai1, ai, cj))
            i += 1
        else:
            out.append((cj, cj1, ai))
            j += 1
    return np.array(out, np.int64)


def ease(Vs: np.ndarray, Fs: np.ndarray, faces: np.ndarray, body: tuple[np.ndarray, np.ndarray], body_faces: np.ndarray,
         y0: float, y1: float, near: float, far: float) -> tuple[np.ndarray, dict]:
    """The bust's vertices of `faces` in the band (and a band's height under it) moved toward the body's surface (`body_faces`):
    to the nearest body point that faces the same way (FACING), the whole way at and below y0 and none at y1 (smoothstep); a vertex farther than `near` from
    any such point eases less, and none beyond `far` (it has no partner on the body). Returns the moved vertices and counts."""
    from scipy.spatial import cKDTree

    Vb, Fb = body
    n = vertex_normals(Vs, Fs)
    ids = np.unique(Fs[faces])
    ids = ids[(Vs[ids, 1] < y1) & (Vs[ids, 1] > y0 - (y1 - y0))]
    out = Vs.copy()
    if not len(ids) or not len(body_faces):
        return out, {"eased": 0, "unpartnered": 0, "moveMax": 0.0, "moveAtCut": 0.0}
    _, a = face_normals(Vb, Fb[body_faces])
    spacing = 0.25 * float(np.median(np.linalg.norm(Vs[Fs[faces, 0]] - Vs[Fs[faces, 1]], axis=1)))
    count = int(min(2_000_000, max(50_000, a.sum() / max(spacing, 1e-6) ** 2)))
    P, N = sample(Vb, Fb, count, body_faces, seed=3)
    # the nearest body point facing the same way: points with their normals scaled by `far` (opposite normals stand two `far`s
    # apart, so the inner wall a few millimetres behind the outer one is never the outer one's partner)
    # apart); of the 16 nearest so, the nearest in space that faces the same way
    tree = cKDTree(np.concatenate([P, far * N], axis=1))
    _, j = tree.query(np.concatenate([Vs[ids], far * n[ids]], axis=1), k=16)
    p = Vs[ids]
    d = np.linalg.norm(p[:, None] - P[j], axis=2)
    d = np.where(np.einsum("ikc,ic->ik", N[j], n[ids]) >= FACING, d, np.inf)
    s = j[np.arange(len(ids)), np.argmin(d, axis=1)]
    dist = d.min(axis=1)
    ok = np.isfinite(dist)
    target = p - np.einsum("ic,ic->i", p - P[s], N[s])[:, None] * N[s]
    w = smoothstep((y1 - p[:, 1]) / max(y1 - y0, 1e-9))
    reach = np.where(ok, 1.0 - smoothstep((dist - near) / max(far - near, 1e-9)), 0.0)
    move = (w * reach)[:, None] * (target - p)
    move[~ok] = 0.0
    out[ids] = p + move
    at_cut = np.abs(p[:, 1] - y0) <= 0.1 * (y1 - y0)
    length = np.linalg.norm(move, axis=1)
    return out, {"eased": int((length > 0).sum()), "unpartnered": int((reach[at_cut] < 1.0).sum()),
                 "moveMax": float(length.max()), "moveAtCut": float(np.median(length[at_cut])) if at_cut.any() else 0.0,
                 "moveAtCutMax": float(length[at_cut].max()) if at_cut.any() else 0.0}


def hausdorff(P: np.ndarray, Q: np.ndarray) -> tuple[float, float]:
    """The largest and the mean nearest distance between two point sets, both ways."""
    from scipy.spatial import cKDTree

    a, _ = cKDTree(Q).query(P)
    b, _ = cKDTree(P).query(Q)
    return float(max(a.max(), b.max())), float(0.5 * (a.mean() + b.mean()))


def densify(P: np.ndarray, step: float) -> np.ndarray:
    """A closed polyline's points with points added along its edges at most `step` apart."""
    out = []
    for p, q in zip(P, np.roll(P, -1, axis=0)):
        k = max(1, int(np.ceil(np.linalg.norm(q - p) / step)))
        out.append(p + np.linspace(0, 1, k, endpoint=False)[:, None] * (q - p))
    return np.concatenate(out)


def graft(body: tuple[np.ndarray, np.ndarray], bust: tuple[np.ndarray, np.ndarray], *, y0: float, y1: float, axis: np.ndarray,
          column: float, body_top: float, bust_top: float, neck_radius: float) -> dict:
    """The bust's sculpt (already in the body's frame) put in place of the body's head above y0 (module docstring). Returns the
    grafted mesh and everything measured about the seam."""
    Vb, Fb = body
    Vs, Fs = bust
    old = head_faces(Vb, Fb, y0, y1, axis, NECK_SEED * neck_radius, column, body_top + 0.05 * (body_top - y0))
    if not old.any():
        raise ValueError("The body's sculpt has nothing above the cut in its neck: no head to take out.")
    # the bust eased onto the body's own neck over the band (the body's surface there, before anything is taken out), from a
    # band's height under the cut, so whatever easing lifts across the cut is cut with the rest
    reach = head_faces(Vs, Fs, y0 - (y1 - y0), y1, axis, NECK_SEED * neck_radius, column, bust_top + 0.05 * (bust_top - y0))
    if not reach.any():
        raise ValueError("The bust's sculpt has nothing above the cut in the neck: it does not reach the body's neck.")
    band = np.where(old & (Vb[Fb].min(axis=1)[:, 1] < y1 + 0.5 * (y1 - y0)))[0]
    below = np.where(~old & (Vb[Fb].max(axis=1)[:, 1] > y0 - (y1 - y0)) & (Vb[Fb].min(axis=1)[:, 1] <= y0))[0]
    near = np.concatenate([band, below])
    # the bust is cut a body's edge above the body (SEAM_GAP), so the zip between them is a row of triangles on the body's
    # surface, not slivers lying flat in the cut (a viewer weighting normals by angle shades a sliver's vertex by its flat face)
    edge = float(np.median(np.linalg.norm(Vb[Fb[near, 0]] - Vb[Fb[near, 1]], axis=1))) if len(near) else 0.0
    yb = min(y0 + SEAM_GAP * edge, 0.5 * (y0 + y1))
    Ve, ease_facts = ease(Vs, Fs, np.where(reach)[0], (Vb, Fb), near, yb, y1, PULL_NEAR * neck_radius, PULL_FAR * neck_radius)
    new = head_faces(Ve, Fs, yb, y1, axis, NECK_SEED * neck_radius, column, bust_top + 0.05 * (bust_top - y0))
    # the body keeps everything below the cut and every piece that is not its head; the bust gives its head above the cut
    Vk, Fk, Eb = clip(Vb, Fb[old], y0, keep_above=False)
    body_rest = Fb[~old]
    Vh, Fh, Es = clip(Ve, Fs[new], yb, keep_above=True)
    off = len(Vk)
    V = np.concatenate([Vk, Vh])
    body_faces = np.concatenate([body_rest, Fk])
    head = Fh + off
    Es = Es + off
    la = [l for l in loops(Eb) if len(l) >= 3]
    lb = [l for l in loops(Es) if len(l) >= 3]
    girth = 2.0 * math.pi * neck_radius
    big_a = [l for l in la if loop_length(V[l]) >= SMALL_LOOP * girth]
    big_b = [l for l in lb if loop_length(V[l]) >= SMALL_LOOP * girth]
    # partners: opposite winding (one runs below, one above the same wall), nearest by mean distance; the step is how far the
    # bust's edge stands off the body's own surface there (the band brought it onto it)
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(Vb.astype(np.float32)), o3d.core.Tensor(Fb[near].astype(np.uint32)))
    pairs = []
    used: set[int] = set()
    step = 0.02 * neck_radius
    for i, a in enumerate(big_a):
        Pa = densify(V[a], step)
        best = None
        for k, b in enumerate(big_b):
            if k in used or np.sign(loop_area(V[a])) == np.sign(loop_area(V[b])):
                continue
            _, mean = hausdorff(Pa, densify(V[b], step))
            if mean <= MATCH * neck_radius and (best is None or mean < best[1]):
                best = (k, mean)
        if best is not None:
            used.add(best[0])
            off = scene.compute_distance(o3d.core.Tensor(densify(V[big_b[best[0]]], step).astype(np.float32))).numpy()
            pairs.append((i, best[0], float(off.max()), float(off.mean()), best[1]))
    seam = [zip_loops(big_a[i], big_b[k], V) for i, k, _, _, _ in pairs]
    seam_faces = np.concatenate(seam) if seam else np.zeros((0, 3), np.int64)
    lonely_a = [l for i, l in enumerate(big_a) if i not in {p[0] for p in pairs}]
    lonely_b = [l for k, l in enumerate(big_b) if k not in used]
    F = np.concatenate([body_faces, head, seam_faces])
    Vc, Fc = compact(V, F)
    parts_index = np.concatenate([np.zeros(len(body_faces), np.int8), np.ones(len(head), np.int8), np.full(len(seam_faces), 2, np.int8)])
    # what is left of the body above the band within the head's column (the old head's leftovers: only a head stands there)
    rest_tri = Vb[body_rest]
    centre = rest_tri.mean(axis=1)
    left = int(np.count_nonzero((rest_tri[:, :, 1].max(axis=1) > y1)
                                & (np.hypot(centre[:, 0] - axis[0], centre[:, 2] - axis[1]) <= column)))
    return {"V": Vc, "F": Fc, "part": parts_index, "seamAbove": yb, "pairs": [{"step": p[2], "mean": p[3], "apart": p[4],
                                                                                "length": loop_length(V[big_a[p[0]]]),
                                                               "winding": "outer" if loop_area(V[big_a[p[0]]]) < 0 else "inner"}
                                                              for p in pairs],
            "lonelyBody": [loop_length(V[l]) for l in lonely_a], "lonelyBust": [loop_length(V[l]) for l in lonely_b],
            "crumbs": len(la) - len(big_a) + len(lb) - len(big_b), "ease": ease_facts, "oldLeft": left,
            "facesBody": int(len(body_faces)), "facesHead": int(len(head)), "facesSeam": int(len(seam_faces)),
            "oldHead": (Vb, Fb[old]), "newHead": (Vh, Fh)}
