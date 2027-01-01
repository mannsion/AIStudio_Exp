"""The face's shapes for the rig (docs/grow.md, Rig): the carrier's facial actions carried from its rest face to the solved face.

The actions are Anny's 52 ARKit-named face units (`anny.models.facial_actions`, MakeHuman's `faceunits01` targets: vertex
offsets of MakeHuman's base mesh in its own units, decimetres, y up, z front). Anny's model would load them only in a second
configuration (`facial_actions="all"`), which the image's baked cache does not hold and takes half a minute to build; read
directly they are the same numbers: the offset of model vertex i is 0.1 × the target's offset at base vertex
`base_mesh_vertex_indices[i]`, in the character frame as it is (checked against the model's own blend shapes to 1e-15 m).

Carrying a shape (`transfer`): deformation transfer. Each triangle's deformation in the carrier's shape is applied to the solved
face's own triangle, turned by the local frame between the faces (`frames`: per vertex, the rotation and uniform scale that best
map the vectors to its neighbours within FRAME_RINGS rings on the carrier's rest surface, the fit's phenotype unposed, onto the
solved skin's; Kabsch), and the shaped surface is the least-squares fit to those edges. A smile thus follows a face that is
wider, rounder or turned, and a lip keeps the solved lip's thickness. `carry` (each vertex's offset turned and scaled by its own
frame) anchors it weakly and is what a smooth solve would give anyway: on a smoothly reshaped Anny both fold nothing; on the Yuki
fixture's solve (a less even surface) `carry` left 26 new folds over the shapes and `transfer` 7 (two-ring frames: 536). Offsets
are defined on Anny's middle phenotype; another phenotype moves them by about 1 % (measured 0.45 mm of a 34 mm jaw opening).

`tear` measures a shape on a mesh: the largest edge stretch and the triangles it turns over, so a carried shape can be held to
what the carrier's own shape does. `untangle` undoes the folds a carried shape makes that the carrier's own does not (the solved
face's proportions differ: a bigger head on a shorter neck folds the skin under the chin when the jaw opens) by averaging the
offsets there with their neighbours' until none is left.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

UNIT = 0.1  # MakeHuman decimetres to metres
UNTANGLE_ROUNDS = 40
TRANSFER_RINGS = 2   # rings past the moved vertices that a shape may still move
TRANSFER_ANCHOR = 0.01  # pull of each moved vertex toward its frame-carried offset (against the unit edge fit)
FRAME_RINGS = 10  # the neighbourhood a vertex's frame is fitted over: a feature's size, so a crumpled patch turns as a whole


def labels() -> list[str]:
    from anny.models.facial_actions import FACIAL_ACTION_LABELS

    return list(FACIAL_ACTION_LABELS)


def actions(base_vertex_ids: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The facial actions on the carrier's vertices: names and offsets (A, N, 3) float64 metres, character frame."""
    from anny.paths import get_anny_root_dir

    folder = Path(get_anny_root_dir()) / "data/faceunits01/targets/faceunits"
    base = np.asarray(base_vertex_ids, np.int64)
    names = labels()
    out = np.zeros((len(names), len(base), 3))
    where = np.full(int(base.max()) + 1, -1, np.int64)
    where[base] = np.arange(len(base))
    for a, name in enumerate(names):
        path = folder / f"{name}.target"
        if not path.is_file():
            raise FileNotFoundError(f"The carrier's face unit {name} is missing ({path}).")
        rows = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append(line.split())
        data = np.asarray(rows, np.float64).reshape(-1, 4)
        ids = data[:, 0].astype(np.int64)
        keep = ids < len(where)
        ids, data = ids[keep], data[keep]
        model = where[ids]
        ok = model >= 0
        out[a, model[ok]] = UNIT * data[ok, 1:]
    return names, out


def rings(faces: np.ndarray, n: int, depth: int = 2) -> sparse.csr_matrix:
    """The `depth`-ring neighbourhood of every vertex as a 0/1 matrix without the diagonal."""
    f = np.asarray(faces, np.int64)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    a = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    a.data[:] = 1.0
    out = a.copy()
    for _ in range(depth - 1):
        out = out + out @ a
        out.data[:] = 1.0
    out.setdiag(0)
    out.eliminate_zeros()
    return out.tocsr()


def frames(rest: np.ndarray, solved: np.ndarray, faces: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex (or per vertex of `rows`) the rotation (n, 3, 3) and scale (n,) best mapping the vectors to its FRAME_RINGS-ring
    neighbours on the rest surface onto the solved ones."""
    n = len(rest)
    ring = rings(faces, n, FRAME_RINGS)
    if rows is not None:
        ring = ring[np.asarray(rows, np.int64)]
        own = np.asarray(rows, np.int64)
    else:
        own = np.arange(n)
    count = np.asarray(ring.sum(axis=1)).reshape(-1)
    r_sum = ring @ rest
    s_sum = ring @ solved
    rs = ring @ np.einsum("ni,nj->nij", rest, solved).reshape(n, 9)
    ri, si = rest[own], solved[own]
    # sum_j (r_j - r_i)(s_j - s_i)^T
    h = (rs.reshape(-1, 3, 3) - np.einsum("ni,nj->nij", ri, s_sum) - np.einsum("ni,nj->nij", r_sum, si)
         + count[:, None, None] * np.einsum("ni,nj->nij", ri, si))
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", vt.transpose(0, 2, 1), u.transpose(0, 2, 1))))
    fix = np.ones((len(own), 3))
    fix[:, 2] = np.where(d == 0, 1.0, d)
    rot = np.einsum("nji,nj,nkj->nik", vt, fix, u)  # V diag U^T
    rr = np.asarray(ring @ np.sum(rest ** 2, axis=1)).reshape(-1) - 2 * np.einsum("ni,ni->n", ri, r_sum) + count * np.sum(ri ** 2, 1)
    ss = np.asarray(ring @ np.sum(solved ** 2, axis=1)).reshape(-1) - 2 * np.einsum("ni,ni->n", si, s_sum) + count * np.sum(si ** 2, 1)
    scale = np.sqrt(np.maximum(ss, 0.0) / np.maximum(rr, 1e-30))
    return rot, scale


def carry(offsets: np.ndarray, rest: np.ndarray, solved: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The offsets (A, N, 3) defined on `rest` carried to `solved` through each moved vertex's local frame."""
    moved = np.where(np.abs(offsets).max(axis=(0, 2)) > 0)[0]
    out = np.zeros_like(offsets)
    if not len(moved):
        return out
    rot, scale = frames(rest, solved, faces, moved)
    out[:, moved] = np.einsum("nij,anj->ani", rot, offsets[:, moved]) * scale[None, :, None]
    return out


def _gradients(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per triangle [e1, e2, n] (3, 3) columns: two edges and the normal scaled to the square root of the doubled area."""
    e1 = v[faces[:, 1]] - v[faces[:, 0]]
    e2 = v[faces[:, 2]] - v[faces[:, 0]]
    c = np.cross(e1, e2)
    n = c / np.sqrt(np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-30))
    return np.stack([e1, e2, n], axis=-1)


def transfer(offsets: np.ndarray, rest: np.ndarray, solved: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The shapes (A, N, 3) defined on `rest` carried to `solved` by deformation transfer: each triangle's deformation in the
    carrier's shape (Q = W_shaped W_rest^-1, W the triangle's edges and normal) is turned into the solved face's frame there
    (R Q R^T, R the mean of its corners' `frames`) and applied to the solved triangle's own edges; the shaped vertices are the
    least-squares fit to those edges (the vertices TRANSFER_RINGS rings beyond the moved ones and further held where they
    are), pulled by TRANSFER_ANCHOR toward `carry`'s offsets so a piece with nothing held (the tongue) stays put. A shape thus
    keeps the solved face's own lip and lid thickness instead of the carrier's."""
    from scipy.sparse.linalg import splu

    f = np.asarray(faces, np.int64)
    n = len(rest)
    out = np.zeros_like(offsets)
    moved = np.abs(offsets).max(axis=(0, 2)) > 0
    if not moved.any():
        return out
    ring = rings(f, n, 1)
    free = moved.copy()
    for _ in range(TRANSFER_RINGS):
        free |= np.asarray(ring @ free.astype(np.float64)).reshape(-1) > 0
    used = f[free[f].any(axis=1)]
    rot, _ = frames(rest, solved, f, np.arange(n))
    u, _, vt = np.linalg.svd(rot[used].mean(axis=1))
    turn = u @ vt  # per used triangle
    inverse = np.linalg.inv(_gradients(rest, used))
    edges = np.concatenate([used[:, [0, 1]], used[:, [1, 2]], used[:, [2, 0]]])
    owner = np.tile(np.arange(len(used)), 3)
    target = solved[edges[:, 1]] - solved[edges[:, 0]]
    m = len(edges)
    d = sparse.csr_matrix((np.concatenate([-np.ones(m), np.ones(m)]), (np.tile(np.arange(m), 2), edges.T.reshape(-1))), shape=(m, n))
    keep = np.where(free)[0]
    held = np.where(~free)[0]
    d_free, d_held = d[:, keep], d[:, held]
    solver = splu((d_free.T @ d_free + TRANSFER_ANCHOR * sparse.eye(len(keep))).tocsc())
    carried = carry(offsets, rest, solved, f)
    fixed = d_held @ solved[held]
    for a in range(len(offsets)):
        if not np.abs(offsets[a]).max() > 0:
            continue
        q = np.einsum("fij,fjk->fik", _gradients(rest + offsets[a], used), inverse)
        mapped = np.einsum("fij,fjk,flk->fil", turn, q, turn)
        b = np.einsum("eij,ej->ei", mapped[owner], target)
        x = solver.solve(d_free.T @ (b - fixed) + TRANSFER_ANCHOR * (solved[keep] + carried[a, keep]))
        out[a, keep] = x - solved[keep]
    return out


def turned(vertices: np.ndarray, offset: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per triangle: does the shape turn it over (its shaped normal against its neutral one; slivers never count)?"""
    from anatomy.grow.rig import face_normals, visible

    n0, a0 = face_normals(vertices, faces)
    n1, a1 = face_normals(vertices + offset, faces)
    return visible(a0, a0) & (a1 > 0) & (np.einsum("fi,fi->f", n0, n1) < 0)


def own_folds(rest: np.ndarray, offset: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The triangles the carrier's own shape turns over on its own face, and every triangle touching them: the zone where a shape
    folds by design (lids closing, lips pressed together). A fold there on the solved face is the same fold, met a triangle
    sooner or later; a fold outside it is new."""
    f = np.asarray(faces, np.int64)
    own = turned(rest, offset, f)
    touched = np.zeros(int(f.max()) + 1, bool)
    touched[f[own].reshape(-1)] = True
    return touched[f].any(axis=1)


def tear(vertices: np.ndarray, offset: np.ndarray, faces: np.ndarray) -> dict[str, float]:
    """What one shape does to a mesh: the largest edge stretch (shaped length over neutral), the least (compression) and the
    triangles it turns over."""
    f = np.asarray(faces, np.int64)
    moved = np.abs(offset).max(axis=1) > 0
    shaped = vertices + offset
    g = f[moved[f].any(axis=1)]
    if not len(g):
        return {"stretch": 1.0, "squash": 1.0, "flipped": 0}
    e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]])
    l0 = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    l1 = np.linalg.norm(shaped[e[:, 0]] - shaped[e[:, 1]], axis=1)
    ok = l0 > 1e-9
    ratio = l1[ok] / l0[ok]
    return {"stretch": float(ratio.max()), "squash": float(ratio.min()), "flipped": int(turned(vertices, offset, f).sum())}


def untangle(offset: np.ndarray, vertices: np.ndarray, faces: np.ndarray, allowed: np.ndarray,
             rounds: int = UNTANGLE_ROUNDS) -> tuple[np.ndarray, int]:
    """One shape's offsets with the triangles it turns over (other than `allowed`, a mask of the triangles the carrier's own
    shape turns over on its own face) undone: the offsets on them and one ring around averaged with their neighbours', round
    after round, so a fold the solved face's proportions bring spreads out. Returns the round with the fewest such triangles
    (never worse than the shape given) and that count."""
    f = np.asarray(faces, np.int64)
    out = np.array(offset, np.float64, copy=True)
    bad = turned(vertices, out, f) & ~allowed
    if not bad.any():
        return out, 0
    ring = rings(f, len(vertices), 1)
    count = np.maximum(np.asarray(ring.sum(axis=1)).reshape(-1), 1)
    best, fewest = out.copy(), int(bad.sum())
    for _ in range(rounds):
        verts = np.unique(f[bad])
        zone = np.union1d(verts, np.unique(ring[verts].indices))
        mean = (ring @ out) / count[:, None]
        out[zone] = 0.5 * out[zone] + 0.5 * mean[zone]
        bad = turned(vertices, out, f) & ~allowed
        if int(bad.sum()) < fewest:
            best, fewest = out.copy(), int(bad.sum())
        if not fewest:
            break
    return best, fewest


# ---------------------------------------------------------------------------------------------------------------- the mouth
#
# The carrier has a tongue and the mouth's bag (the cavity behind the lips) but no teeth. The rig builds them: two dental arches
# of real teeth (central and lateral incisor, canine, two premolars, two molars a side, with the gum along each arch) sized from
# the solved mouth's cavity against the carrier's (a real adult's), seated in the bag behind the lips (`seat_teeth`: the front teeth in the
# bag's air, the whole arch inside the head), the upper riding the head and the lower the jaw: each jaw shape (JAW_SHAPES)
# moves the lower teeth by the rigid motion it gives the chin (`jaw_motion`, Kabsch over the chin's skin), every other shape
# leaves the teeth alone. The tongue and the teeth are their own parts with their own colours; the bag is coloured by depth in
# the skin's albedo (`paint_mouth`), so neither is painted over by the skin.
#
# At rest the lips are sealed (`seal_lips`): the solve seats the carrier's mouth as one piece, and the carrier's own rest mouth is
# parted (its lips' lines stand 1.7 mm apart at the middle, 3.9 mm at most: 0.091 of its width), so every solved mouth was parted
# by the same share (0.085 to 0.089 of the width on the five bodies) and the teeth showed as a white line between the lips. The
# tongue is the carrier's as designed, which fills the closed mouth up to the palate; riding the jaw rigidly its back hardly
# moves, so an open mouth was filled by it (90 % of what a ray from the front met inside the lips on four bodies, 73 % on the
# fifth). It is seated low (`seat_tongue` with the teeth: its back lowered under the lower teeth's edge, its tip behind the lower
# incisors, inside the lower arch). The viewer casts no shadows, so the inside's shadow is baked into the inner parts' colours
# (`shade_mouth`: how much of the sky each vertex sees with the jaw open), and the teeth are ivory, darker toward the gum and
# between the crowns (`build_teeth`).

REAL_MOUTH_M = 0.050
# per tooth from the middle out: (width along the arch, thickness across it, crown height), metres on a 50 mm mouth
UPPER_TEETH = ((0.0085, 0.0070, 0.0105), (0.0065, 0.0060, 0.0090), (0.0075, 0.0080, 0.0100), (0.0070, 0.0090, 0.0085),
               (0.0065, 0.0090, 0.0080), (0.0100, 0.0110, 0.0075), (0.0090, 0.0110, 0.0070))
LOWER_TEETH = ((0.0055, 0.0060, 0.0090), (0.0060, 0.0065, 0.0095), (0.0070, 0.0075, 0.0105), (0.0070, 0.0080, 0.0080),
               (0.0070, 0.0085, 0.0080), (0.0110, 0.0105, 0.0075), (0.0105, 0.0100, 0.0070))
FRONT_TEETH = 3          # incisors and the canine a side: the teeth a parted mouth shows
ARCH_DEPTH = 0.80        # of the mouth's width, incisors to the last molar (the upper; the lower ARCH_LOWER of it)
ARCH_LOWER = 0.93
SHOW = 0.09              # of the mouth's width: the upper incisors' edge below the lips' line (what an open mouth shows under
#                          the upper lip; at 0.06 the upper lip's own fullness hid them on the goblin with the jaw open)
OVERBITE = 0.04          # of the mouth's width: the lower incisors' edge above the upper's, behind them
OVERJET = 0.01           # of the mouth's width between the upper incisors' back and the lower's front
GUM_HEIGHT = 0.45        # of a central incisor's crown
TOOTH_ROUND = 0.35       # the crown's superellipse exponent (1 an ellipsoid, toward 0 a box)
EDGE_THIN = (0.35, 0.8)  # thickness at the biting edge, front teeth and back teeth (1 at the gum)
SEAT_STEP = 0.0003       # metres the arch steps back while seating
SEAT_CLEAR = 0.0002      # metres a front tooth stays off the bag's walls
SEAT_FORWARD = 0.25      # of the mouth's width the arch may sit in front of the lips' line (the line's middle is ahead of it)
SEAT_SCALES = (1.0, 0.92, 0.84, 0.76, 0.68, 0.6)
SEAT_AIR = 0.9           # the share of the front teeth in the bag's air that settles the size (the rest tucked into the lips)
JAW_SHAPES = ("jawOpen", "jawForward", "jawLeft", "jawRight")
TEETH_RGB = np.array([0.92, 0.88, 0.79])     # enamel's body: natural warm ivory (sRGB), not paper white
TEETH_NECK_RGB = np.array([0.82, 0.72, 0.58])  # at the gum, where the enamel is thin over the dentine
TEETH_EDGE_RGB = np.array([0.84, 0.85, 0.83])  # the biting edge of the front teeth, subtle translucent enamel
TEETH_SIDE_DARK = 0.34   # how much darker a crown's sides are than its middle (crisp interdental embrasure)
GUM_RGB = np.array([0.82, 0.44, 0.46])       # healthy vascular coral-pink gingiva
GUM_ROOT_RGB = np.array([0.66, 0.28, 0.31])  # deeper alveolar mucosa toward the roots
TONGUE_RGB = np.array([0.78, 0.39, 0.41])    # natural healthy moist pink tongue
MOUTH_RGB = np.array([0.42, 0.12, 0.13])
MOUTH_DARK = 0.65        # how much darker the bag's back is than its front
# the lips sealed at rest: lips whose lines stand apart in the mouth's middle half by up to SEAL_GAP of its width (the median) are
# closed, from SEAL_OPEN on left as made (a mouth made open), between them closed in part. The carrier's own rest parting is 0.091 of its
# width at the most and every solved mouth measured 0.085 to 0.089: a mouth sculpted open stands far wider.
SEAL_GAP = 0.12
SEAL_OPEN = 0.20
SEAL_REACH = 0.35        # of the mouth's width: how far from the lips' lines over the lips and the bag the seal's move fades out
SEAL_CORNER = 0.10       # of the mouth's width: from each corner inward the seal eases in (the lines meet at the corner in a wedge
#                          of tiny triangles: eased over 0.05 of the width, 2 to 4 of them turned over on every body; over 0.10
#                          none, the corners' last tenth left a wedge up to 2.7 mm open, as a mouth's corners rest)
# the tongue seated low (with the teeth): its top under the lower incisors' edge by TONGUE_BELOW of the mouth's width, its tip
# TONGUE_BEHIND behind their inner face, its sides TONGUE_BEHIND inside the lower arch's crowns
TONGUE_BELOW = 0.07
TONGUE_BEHIND = 0.02
TONGUE_TIP_BAND = 0.10   # of the mouth's width: the tongue's tip, behind its front, that must stay under the incisors' edge
TONGUE_RIDE = 0.5        # of the tongue's length from its root: from here forward it rides the jaw fully, its root not at all
# the inside's shadow, baked: each vertex of the teeth and the tongue with the jaw open sees SHADE_RAYS directions of its sky
# (cosine weighted); a direction that leaves the head (its skin, the teeth and the tongue) is open. Its colour's light is
# SHADE_FLOOR + (1 - SHADE_FLOOR) × min(1, open / SHADE_FULL), in linear light: a crown's face in the opening sees about a
# third of its sky (the lips and the other row take the rest) and is lit as in the open.
SHADE_RAYS = 96
SHADE_FULL = 0.35
SHADE_FLOOR = 0.04


def mouth_frame(V: np.ndarray, feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """The mouth's frame on the solved skin: origin (the middle of the lips' line), axes (3, 3) rows (across to the subject's
    left, up, out of the face) and the mouth's width (corner to corner, metres)."""
    corners = V[feats["mouth_corners"]]
    left, right = corners[np.argmax(corners[:, 0])], corners[np.argmin(corners[:, 0])]
    x = left - right
    width = float(np.linalg.norm(x))
    x /= max(width, 1e-12)
    y = np.array([0.0, 1.0, 0.0]) - x[1] * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    line = np.concatenate([feats["lip_line_upper"], feats["lip_line_lower"]])
    origin = V[line].mean(axis=0)
    return origin, np.stack([x, y, z]), width


def _along(points: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """A line's points (mouth frame) read at the given x across the mouth, linearly between its vertices."""
    o = np.argsort(points[:, 0])
    p = points[o]
    return np.stack([np.interp(xs, p[:, 0], p[:, k]) for k in range(3)], axis=1)


def lip_gap(V: np.ndarray, feats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """How far apart the lips' lines stand: per vertex of the upper and of the lower line the distance to the other line at the
    same place across the mouth, and the middle point between them there (mouth frame); and the mouth's width."""
    origin, axes, width = mouth_frame(V, feats)
    up = (V[feats["lip_line_upper"]] - origin) @ axes.T
    lo = (V[feats["lip_line_lower"]] - origin) @ axes.T
    gaps, mids = [], []
    for own, other in ((up, lo), (lo, up)):
        there = _along(other, own[:, 0])
        gaps.append(np.linalg.norm(own - there, axis=1))
        mids.append(0.5 * (own + there))
    return np.concatenate(gaps), np.concatenate(mids), np.concatenate([feats["lip_line_upper"], feats["lip_line_lower"]]), width


def seal_lips(V: np.ndarray, faces: np.ndarray, feats: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, Any]]:
    """The skin with its lips sealed at rest, as a closed mouth rests: each vertex of the lips' lines moved to the middle between
    the two lines at its place across the mouth when they stand apart in the mouth's middle half by up to SEAL_GAP of its width
    (the median; in part up to SEAL_OPEN, not at all past it: a mouth made open stays open, its corners too), eased in over
    SEAL_CORNER of the width from each corner. Every vertex within SEAL_REACH of the width of a line over the
    skin (the shortest path along it) takes the move of its nearest line vertex, eased to nothing at that reach (half a cosine,
    so the lip near its line moves as one piece and nothing steps); the upper lip's and the lower's moves are blended by how
    near each line is, so the bag between them, reached from both, eases from one to the other. The face shapes then act on a
    closed mouth. Returns the skin and the numbers: the gap before (median and largest, metres), the
    share sealed (0 to 1), the largest move and the triangles the move turns over."""
    from scipy.sparse.csgraph import dijkstra

    f = np.asarray(faces, np.int64)
    gap, mid, line, width = lip_gap(V, feats)
    origin, axes, _ = mouth_frame(V, feats)
    middle = np.abs(mid[:, 0]) < 0.25 * width  # where a parted mouth and an open one differ (both meet at the corners)
    share = float(np.clip((SEAL_OPEN * width - np.median(gap[middle])) / max((SEAL_OPEN - SEAL_GAP) * width, 1e-12), 0.0, 1.0))
    corner = np.clip((0.5 * width - np.abs(mid[:, 0])) / (SEAL_CORNER * width), 0.0, 1.0)
    target = origin + mid @ axes
    share_in = share
    share = share * corner * corner * (3.0 - 2.0 * corner)  # per line vertex
    step = share[:, None] * (target - V[line])  # per line vertex (the corners twice, both ~0: no gap there)
    n_up = len(feats["lip_line_upper"])
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
    graph = sparse.csr_matrix((np.r_[length, length], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                              shape=(len(V), len(V)))
    reach = SEAL_REACH * width
    fields = []
    for ids, moves in ((line[:n_up], step[:n_up]), (line[n_up:], step[n_up:])):
        dist, _, src = dijkstra(graph, indices=ids, min_only=True, return_predecessors=True, limit=reach)
        at = np.full(int(ids.max()) + 1, -1, np.int64)
        at[ids] = np.arange(len(ids))
        own = np.zeros((len(V), 3))
        ok = np.isfinite(dist) & (src >= 0)
        own[ok] = moves[at[src[ok]]] * (0.5 * (1.0 + np.cos(np.pi * np.clip(dist[ok] / reach, 0.0, 1.0))))[:, None]
        fields.append((np.where(np.isfinite(dist), dist, np.inf), own))
    (d_up, m_up), (d_lo, m_lo) = fields
    both = np.isfinite(d_up) & np.isfinite(d_lo)
    w_up = np.where(np.isfinite(d_up), 1.0, 0.0)
    w_up[both] = d_lo[both] / np.maximum(d_up[both] + d_lo[both], 1e-12)
    fixed_move = w_up[:, None] * m_up + (1.0 - w_up[:, None]) * m_lo
    out = np.array(V, np.float64, copy=True)
    out += fixed_move
    after, _, _, _ = lip_gap(out, feats)
    return out, {"gapMedian": float(np.median(gap)), "gapMax": float(gap.max()), "gapAfter": float(after.max()),
                 "sealed": share_in, "moved": float(np.linalg.norm(fixed_move, axis=1).max()),
                 "turned": int(turned(V, fixed_move, f).sum()), "width": width}


def _superellipsoid(half: np.ndarray, taper: float, segments: int = 16, rings: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """A rounded box (half extents along the arch, up from the biting edge, across) as a closed mesh: x across the tooth, y from
    the biting edge (0) to the gum (1 × 2 half), z thickness, thinning toward the edge by `taper`."""
    e = TOOTH_ROUND
    u = np.linspace(-np.pi / 2, np.pi / 2, rings)
    v = np.linspace(-np.pi, np.pi, segments, endpoint=False)
    sgn = lambda a: np.sign(a) * np.abs(a) ** e  # noqa: E731
    cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
    cv, sv = np.cos(v)[None, :], np.sin(v)[None, :]
    px, py, pz = sgn(cu) * sgn(cv), sgn(su) * np.ones_like(cv), sgn(cu) * sgn(sv)
    h = (py + 1.0) / 2.0  # 0 at the edge, 1 at the gum
    thick = taper + (1.0 - taper) * h
    pts = np.stack([px * half[0], h * 2 * half[1], pz * half[2] * thick], -1).reshape(-1, 3)
    faces = []
    n = segments
    for i in range(rings - 1):
        for j in range(n):
            a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            faces += [(a, c, b), (b, c, d)]
    pts = np.concatenate([pts, [[0.0, 0.0, 0.0], [0.0, 2 * half[1], 0.0]]])
    bottom, top = len(pts) - 2, len(pts) - 1
    for j in range(n):  # the poles' rings collapse to points: fan them closed
        faces += [(bottom, j, (j + 1) % n), (top, (rings - 1) * n + (j + 1) % n, (rings - 1) * n + j)]
    f = np.asarray(faces, np.int64)
    return pts, _outward(pts, f)


def _outward(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    c = v.mean(axis=0)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return f if float(np.sum(n * (v[f].mean(axis=1) - c))) >= 0 else f[:, ::-1].copy()


def _arch(width: float, depth: float, table, upper: bool, scale: float) -> tuple[list, np.ndarray, np.ndarray]:
    """One arch in the mouth's frame (metres; x across, y up, z out, the front teeth's outer face at z = 0, their biting edge
    at y = 0): per tooth (vertices, faces, is front, each vertex's place across the crown (0 middle, 1 side) and up it (0 edge,
    1 gum)), and the arch's curve samples with their thickness (for the gum)."""
    k = width / REAL_MOUTH_M * scale
    teeth = np.asarray(table, np.float64) * k
    half_arc = float(teeth[:, 0].sum())
    D = depth
    # the curve z = -D (x / hw)^2 whose half arc length is the teeth's half width
    def length(hw):
        xs = np.linspace(0.0, hw, 400)
        dz = 2 * D * xs / hw ** 2
        return float(np.trapezoid(np.sqrt(1 + dz * dz), xs))
    lo, hi = 1e-4, 4 * half_arc
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if length(mid) < half_arc else (lo, mid)
    hw = 0.5 * (lo + hi)
    xs = np.linspace(-hw, hw, 801)
    zs = -D * (xs / hw) ** 2
    seg = np.sqrt(np.diff(xs) ** 2 + np.diff(zs) ** 2)
    arc = np.concatenate([[0.0], np.cumsum(seg)]) - half_arc
    out = []
    for side in (-1.0, 1.0):
        s = 0.0
        for i, (w, t, h) in enumerate(teeth):
            centre_arc = side * (s + 0.5 * w)
            s += w
            px = np.interp(centre_arc, arc, xs)
            pz = np.interp(centre_arc, arc, zs)
            tangent = np.array([1.0, 0.0, -2 * D * px / hw ** 2])
            tangent /= np.linalg.norm(tangent)
            outward = np.array([-tangent[2], 0.0, tangent[0]])  # in the plane, away from the arch's inside (the lips, cheeks)
            v, f = _superellipsoid(np.array([0.5 * w * 0.94, 0.5 * h, 0.5 * t]), EDGE_THIN[0] if i < FRONT_TEETH else EDGE_THIN[1])
            sign = 1.0 if upper else -1.0
            local = np.stack([v[:, 0], sign * v[:, 1], v[:, 2]], 1)
            R = np.stack([tangent, np.array([0.0, 1.0, 0.0]), outward], 1)  # columns: the tooth's x, y, z
            base = np.array([px, 0.0, pz]) - outward * 0.5 * t
            across = np.abs(v[:, 0]) / max(0.5 * w * 0.94, 1e-12)  # 0 in the crown's middle, 1 at its sides
            out.append((local @ R.T + base, f if upper else f[:, ::-1].copy(), i < FRONT_TEETH, across, v[:, 1] / max(h, 1e-12)))
    curve = np.stack([xs, np.zeros_like(xs), zs], 1)
    thick = np.interp(np.abs(arc), np.cumsum(teeth[:, 0]) - 0.5 * teeth[:, 0], teeth[:, 1])
    return out, curve, thick


def _gum(curve: np.ndarray, thick: np.ndarray, crown: float, height: float, upper: bool, step: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The gum along an arch: an anatomically scalloped band over the crowns' roots, its gingival margin peaking
    subtly between neighbouring teeth (interdental papillae) and shading smoothly from coral-pink margin to deeper
    mucosa toward the roots. Returns (vertices, faces, sRGB colours)."""
    c = curve[::step]
    t = thick[::step]
    tang = np.gradient(c, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    out = np.stack([-tang[:, 2], np.zeros(len(c)), tang[:, 0]], 1)  # away from the arch's inside (the curve runs along +x)
    mid = c - out * (0.5 * t)[:, None]
    ang = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    sign = 1.0 if upper else -1.0
    seg = np.sqrt(np.diff(c[:, 0]) ** 2 + np.diff(c[:, 2]) ** 2)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    arc -= 0.5 * arc[-1]
    # Gentle gingival scalloping (~14 teeth around the arch -> ~7 cycles per half-arch)
    half_len = max(float(arc[-1]), 1e-6)
    scallop = np.cos(2.0 * np.pi * 7.0 * arc / half_len)  # +1 at interdental papillae, -1 over tooth centers
    rows, cols = [], []
    for k in range(len(c)):
        half_t = 0.57 * t[k]  # snug past the tooth neck on both sides
        y0 = sign * (crown + 0.5 * height)
        # Margin faces toward crown (sin(ang) * sign < 0): dip slightly toward biting edge at papillae
        margin_mask = np.clip(-sign * np.sin(ang), 0.0, 1.0)
        dip = -sign * 0.14 * height * scallop[k] * margin_mask
        ring = mid[k][None] + np.outer(np.cos(ang) * half_t, out[k]) + np.outer(np.sin(ang) * 0.5 * height, [0.0, 1.0, 0.0])
        ring[:, 1] += y0 + dip
        rows.append(ring)
        # Shade paler coral-pink near gingival margin, deeper mucosa toward root & subtle interdental shadow
        root_t = np.clip(0.5 + 0.5 * sign * np.sin(ang), 0.0, 1.0)[:, None]
        papilla_shade = 1.0 - 0.08 * np.maximum(scallop[k], 0.0) * margin_mask[:, None]
        cols.append(np.clip((GUM_RGB * (1.0 - root_t) + GUM_ROOT_RGB * root_t) * papilla_shade, 0.0, 1.0))
    v = np.concatenate(rows)
    col = np.concatenate(cols)
    n = len(ang)
    faces = []
    for k in range(len(c) - 1):
        for j in range(n):
            a, b, cc, d = k * n + j, k * n + (j + 1) % n, (k + 1) * n + j, (k + 1) * n + (j + 1) % n
            faces += [(a, b, cc), (b, d, cc)]
    caps = [len(v), len(v) + 1]
    v = np.concatenate([v, rows[0].mean(axis=0)[None], rows[-1].mean(axis=0)[None]])
    col = np.concatenate([col, GUM_ROOT_RGB[None], GUM_ROOT_RGB[None]])
    for j in range(n):
        faces += [(caps[0], (j + 1) % n, j), (caps[1], (len(c) - 1) * n + j, (len(c) - 1) * n + (j + 1) % n)]
    f = np.asarray(faces, np.int64)
    # wind outward about the band's own centre line
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ring_of = np.minimum(f[:, 0] // n, len(c) - 1)
    centre = mid[ring_of] + np.array([0.0, sign * (crown + 0.5 * height), 0.0])
    if float(np.sum(nrm * (v[f].mean(axis=1) - centre))) < 0:
        f = f[:, ::-1].copy()
    return v, f, col


def tooth_colours(across: np.ndarray, up: np.ndarray, front: bool) -> np.ndarray:
    """A crown's colour per vertex (sRGB) by where it is on the crown: ivory, toward the gum the warmer neck (TEETH_NECK_RGB over
    the gum's third), at a front tooth's biting edge the clearer enamel (TEETH_EDGE_RGB over the edge's fifth), and darker toward
    its sides where it meets its neighbour (TEETH_SIDE_DARK), so each crown reads apart from the next."""
    neck = np.clip((up - 0.6) / 0.4, 0.0, 1.0)[:, None]
    rgb = TEETH_RGB * (1 - neck) + TEETH_NECK_RGB * neck
    if front:
        edge = np.clip(1.0 - up / 0.2, 0.0, 1.0)[:, None]
        rgb = rgb * (1 - edge) + TEETH_EDGE_RGB * edge
    side = 1.0 - TEETH_SIDE_DARK * np.clip(across, 0.0, 1.0)[:, None] ** 3
    return np.clip(rgb * side, 0.0, 1.0)


def build_teeth(width: float, scale: float = 1.0) -> dict[str, Any]:
    """Both arches and their gums in the mouth's frame (metres), for a mouth `width` wide, made `scale` smaller: vertices,
    faces, colours (sRGB, `tooth_colours`; the gums GUM_RGB), which vertices are the lower arch's, which are front teeth and
    which are gum."""
    k = width / REAL_MOUTH_M * scale
    over = OVERBITE * width * scale
    up_y, lo_y = -SHOW * width * scale, -SHOW * width * scale + over
    parts = []  # (vertices, faces, rgb per vertex, lower, front, gum)
    up_teeth, up_curve, up_thick = _arch(width, ARCH_DEPTH * width * scale, UPPER_TEETH, True, scale)
    lo_teeth, lo_curve, lo_thick = _arch(width, ARCH_DEPTH * ARCH_LOWER * width * scale, LOWER_TEETH, False, scale)
    behind = UPPER_TEETH[0][1] * EDGE_THIN[0] * k + OVERJET * width * scale  # the lower incisors behind the upper's edge
    for v, f, front, across, up in up_teeth:
        parts.append((v + [0.0, up_y, 0.0], f, tooth_colours(across, up, front), False, front, False))
    for v, f, front, across, up in lo_teeth:
        parts.append((v + [0.0, lo_y, -behind], f, tooth_colours(across, up, front), True, front, False))
    crown_up, crown_lo = 0.85 * UPPER_TEETH[0][2] * k, 0.85 * LOWER_TEETH[0][2] * k
    gv, gf, gc = _gum(up_curve, up_thick, crown_up, GUM_HEIGHT * UPPER_TEETH[0][2] * k, True)
    parts.append((gv + [0.0, up_y, 0.0], gf, gc, False, False, True))
    gv, gf, gc = _gum(lo_curve, lo_thick, crown_lo, GUM_HEIGHT * LOWER_TEETH[0][2] * k, False)
    parts.append((gv + [0.0, lo_y, -behind], gf, gc, True, False, True))
    V, F, C, lower, front, gum, base = [], [], [], [], [], [], 0
    for v, f, rgb, lo, fr, gm in parts:
        V.append(v)
        F.append(f + base)
        C.append(rgb)
        lower.append(np.full(len(v), lo))
        front.append(np.full(len(v), fr))
        gum.append(np.full(len(v), gm))
        base += len(v)
    return {"vertices": np.concatenate(V), "faces": np.concatenate(F), "colors": np.concatenate(C),
            "lower": np.concatenate(lower), "front": np.concatenate(front), "gum": np.concatenate(gum)}


def _signed(V: np.ndarray, F: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Signed distance of points to a closed mesh (negative inside)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(P, np.float32))).numpy().astype(np.float64)


def closed_body(V: np.ndarray, faces: np.ndarray, regions: dict[str, np.ndarray]) -> np.ndarray:
    """The skin with the mouth's bag closed across its opening (`flesh_fill.harmonic_fill`): the head as a solid that holds the
    bag."""
    from anatomy.grow.flesh_fill import harmonic_fill

    return harmonic_fill(np.asarray(V, np.float64), np.asarray(faces, np.int64), regions["mouth"])


def mouth_size(V: np.ndarray, reference: np.ndarray, regions: dict[str, np.ndarray]) -> float:
    """How large the solved jaw is against the carrier's as designed (a real adult's): the head's box without the ears, per axis,
    solved over reference, geometric mean. Teeth and tongue are sized by it, not by the lips' width or the bag (a face drawn with
    a small mouth still has a jaw of its head's size; the bag is drawn in behind the lips)."""
    ears = np.concatenate([regions[k] for k in ("ear_l", "ear_r") if k in regions])
    head = np.setdiff1d(regions["head"], ears)
    ratio = np.ptp(V[head], axis=0) / np.maximum(np.ptp(reference[head], axis=0), 1e-9)
    return float(np.exp(np.mean(np.log(np.maximum(ratio, 1e-9)))))


def seat_tongue(V: np.ndarray, reference: np.ndarray, offsets: np.ndarray, regions: dict[str, np.ndarray], feats: dict[str, np.ndarray],
                size: float, teeth: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The carrier's tongue as designed, carried into the solved mouth by the similarity between the two mouths' frames (scaled
    by `size`, `mouth_size`), and its shapes (A, n, 3) carried the same way: (vertices, shapes). Given the seated teeth
    (`seat_teeth`), it is then seated low in the lower arch, as a tongue lies in an open mouth: the carrier's tongue fills the
    closed mouth up to the palate and rides the jaw rigidly, so as designed it filled the opened mouth. Its height is drawn in
    toward its floor (its lowest point held, so it goes no deeper into the head) until its top is TONGUE_BELOW of the mouth's
    width under the lower incisors' biting edge, it is moved along the mouth until its tip is TONGUE_BEHIND behind their inner
    face, and drawn in across until the part of it level with the lower crowns is TONGUE_BEHIND inside them; its shapes take
    the same stretch."""
    ids = regions["tongue"]
    o_r, a_r, _ = mouth_frame(reference, feats)
    o_s, a_s, _ = mouth_frame(V, feats)
    turn = a_r.T @ a_s  # row vectors: reference frame coordinates to the solved frame's
    out, shapes = o_s + size * (reference[ids] - o_r) @ turn, size * offsets[:, ids] @ turn
    if teeth is None:
        return out, shapes
    origin, axes = teeth["origin"], teeth["axes"]
    width = float(teeth["widthMm"]) / 1000
    t = (teeth["vertices"] - origin) @ axes.T
    crowns = teeth["lower"] & ~teeth["gum"]
    incisors = crowns & teeth["front"] & (np.abs(t[:, 0]) < 0.12 * width)
    edge = float(t[incisors, 1].max())
    p = (out - origin) @ axes.T
    floor = float(p[:, 1].min())
    top = edge - TONGUE_BELOW * width
    sy = min(1.0, (top - floor) / max(float(p[:, 1].max()) - floor, 1e-9))
    p[:, 1] = floor + (p[:, 1] - floor) * sy
    inner = float(t[incisors, 2].min())
    p[:, 2] += inner - TONGUE_BEHIND * width - float(p[:, 2].max())
    # across: the lower crowns' inner face at each depth (the least |x| of the crowns there), against the tongue's sides at the
    # crowns' level
    level = p[:, 1] > float(t[crowns, 1].min())
    sx = 1.0
    back = crowns & ~teeth["front"]
    if level.any() and back.any():
        bins = np.linspace(float(t[back, 2].min()), float(t[back, 2].max()), 24)
        for a, b in zip(bins[:-1], bins[1:]):
            c = back & (t[:, 2] >= a) & (t[:, 2] < b)
            q = level & (p[:, 2] >= a) & (p[:, 2] < b)
            if c.any() and q.any():
                room = float(np.abs(t[c, 0]).min()) - TONGUE_BEHIND * width
                sx = min(sx, room / max(float(np.abs(p[q, 0]).max()), 1e-9))
    sx = max(sx, 0.3)
    p[:, 0] *= sx
    stretch = axes.T @ np.diag([sx, sy, 1.0]) @ axes  # the same stretch in the character frame
    return origin + p @ axes, shapes @ stretch.T


class _Solid:
    """A closed mesh asked many times for signed distances (negative inside)."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        import open3d as o3d

        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))

    def sd(self, P: np.ndarray) -> np.ndarray:
        return self.scene.compute_signed_distance(self.o3d.core.Tensor(np.ascontiguousarray(P, np.float32))).numpy().astype(np.float64)


def seat_teeth(V: np.ndarray, skin_faces: np.ndarray, regions: dict[str, np.ndarray], feats: dict[str, np.ndarray],
               size: float = 1.0, jaws: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = ()) -> dict[str, Any]:
    """The teeth seated in the solved mouth (character frame, metres), a real set made `size` times as large (`mouth_size`):
    the largest arches (SEAT_SCALES of it) with no vertex outside the head (the skin with the bag closed), at rest and in every
    jaw pose of `jaws` ((the skin so shaped, the jaw's rotation and shift there): the lower teeth moved by it, so a jaw thrust
    forward does not push them through the lip), and at least SEAT_AIR of the front teeth in the bag's air (SEAT_CLEAR off its
    walls), stepped back (SEAT_STEP) from SEAT_FORWARD in front of the lips' line to the first place where all of them are (the
    arch snug behind the lips) or else where most are; with no size reaching SEAT_AIR, the size and place where most are.
    Returns the teeth (`build_teeth` in the character frame) and the seat's numbers."""
    origin, axes, width = mouth_frame(V, feats)
    solids = [(_Solid(closed_body(V, skin_faces, regions), skin_faces), None, None)]
    solids += [(_Solid(closed_body(Vj, skin_faces, regions), skin_faces), Rj, tj) for Vj, Rj, tj in jaws]
    open_skin = _Solid(V, skin_faces)
    best = None
    for scale in SEAT_SCALES:
        t = build_teeth(REAL_MOUTH_M * size, scale)
        local = t["vertices"]
        front = t["front"]
        lower = t["lower"]
        steps = np.arange(-int(SEAT_FORWARD * width / SEAT_STEP), int(0.5 * width / SEAT_STEP) + 1)  # front to back
        chosen = None
        for k in steps:
            P = origin + (local - [0.0, 0.0, k * SEAT_STEP]) @ axes
            out = False
            for solid, Rj, tj in solids:
                Q = P if Rj is None else np.where(lower[:, None], P @ Rj.T + tj, P)
                if (solid.sd(Q) > -SEAT_CLEAR).any():
                    out = True
                    break
            if out:
                continue  # a tooth out of the head: further back
            air = float(np.mean(open_skin.sd(P[front]) > SEAT_CLEAR))
            if chosen is None or air > chosen[1] + 1e-9:
                chosen = (k, air, P)
            if air >= 1.0:
                break
        if chosen is not None and (best is None or chosen[1] > best[2] + 1e-9):
            best = (scale, t, chosen[1], chosen[0], chosen[2])
        if best is not None and best[2] >= SEAT_AIR:
            break
    if best is None:
        raise ValueError("The teeth do not fit inside the head at any size: the mouth or the face around it is too thin.")
    scale, t, air, k, P = best
    return {**t, "vertices": P, "scale": scale, "size": size, "frontInAir": air, "backMm": 1000 * float(k) * SEAT_STEP,
            "widthMm": 1000 * width, "origin": origin, "axes": axes}


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and translation that best take the points P onto Q (least squares)."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    u, _, vt = np.linalg.svd((P - cp).T @ (Q - cq))
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cq - R @ cp


def chin(V: np.ndarray, regions: dict[str, np.ndarray], feats: dict[str, np.ndarray]) -> np.ndarray:
    """The chin's skin (vertex ids): face vertices below the lower lip's border within the mouth's width of the chin point, the
    skin that rides the jaw."""
    _, _, width = mouth_frame(V, feats)
    face = regions["face"]
    below = V[face, 1] < V[feats["lip_border_lower"], 1].min() - 0.1 * width
    near = np.linalg.norm(V[face] - V[feats["chin"]].mean(axis=0), axis=1) < width
    return face[below & near]


def jaw_shapes(V: np.ndarray, reference: np.ndarray, offsets: np.ndarray, names: list[str], regions: dict[str, np.ndarray],
               feats: dict[str, np.ndarray], size: float) -> dict[int, np.ndarray]:
    """The jaw shapes (JAW_SHAPES) on the solved face as the carrier makes them: the jaw's rigid motion in each (Kabsch over the
    carrier's chin) carried into the solved head by the mouths' frames (scaled by `size`, `mouth_size`), and each vertex moved by
    the share of it the carrier's own shape gives that vertex (its offset projected on the motion's own displacement there, 0
    to 1: the chin and the lower lip all of it, the cheeks part, the upper lip none). A lip whose triangles differ from the
    carrier's thus still parts with the jaw. {shape index: offsets (N, 3)}."""
    o_r, a_r, _ = mouth_frame(reference, feats)
    o_s, a_s, _ = mouth_frame(V, feats)
    turn = a_r.T @ a_s
    anchors = chin(reference, regions, feats)
    x_r = o_r + (V - o_s) @ turn.T / max(size, 1e-9)  # the solved vertices in the carrier's mouth
    out = {}
    for a, name in enumerate(names):
        if name not in JAW_SHAPES or len(anchors) < 3:
            continue
        R, t = kabsch(reference[anchors], reference[anchors] + offsets[a, anchors])
        d_ref = reference @ R.T + t - reference
        share = np.einsum("ij,ij->i", offsets[a], d_ref) / np.maximum(np.einsum("ij,ij->i", d_ref, d_ref), 1e-18)
        share = np.where(np.abs(offsets[a]).max(axis=1) > 0, np.clip(share, 0.0, 1.0), 0.0)
        moved = o_s + size * (x_r @ R.T + t - o_r) @ turn
        out[a] = share[:, None] * (moved - V)
    return out


def jaw_motion(V: np.ndarray, shapes: np.ndarray, names: list[str], anchors: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Per shape the offsets (A, n, 3) of `points` riding the jaw: for a jaw shape (JAW_SHAPES) the rigid motion it gives the
    anchors (the chin), for any other none."""
    out = np.zeros((len(names), len(points), 3))
    for a, name in enumerate(names):
        if name in JAW_SHAPES and len(anchors) >= 3:
            R, t = kabsch(V[anchors], V[anchors] + shapes[a, anchors])
            out[a] = points @ R.T + t - points
    return out


def tongue_motion(V: np.ndarray, shapes: np.ndarray, names: list[str], anchors: np.ndarray, tongue: np.ndarray,
                  origin: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Per shape the tongue's offsets (A, n, 3) riding the jaw as a tongue does: its body, from TONGUE_RIDE of its length from the
    root forward, by the jaw's rigid motion (`jaw_motion`), its root, held by the hyoid, not at all, eased between. Ridden whole,
    the root lies behind the jaw's hinge and rose as the jaw opened, the tongue's back standing up into the opening."""
    full = jaw_motion(V, shapes, names, anchors, tongue)
    depth = (tongue - origin) @ axes[2]
    along = (depth - depth.min()) / max(float(np.ptp(depth)), 1e-12)  # 0 at the root, 1 at the tip
    u = np.clip(along / TONGUE_RIDE, 0.0, 1.0)
    return full * (u * u * (3.0 - 2.0 * u))[None, :, None]


def tongue_colours(V: np.ndarray, ids: np.ndarray, origin: np.ndarray, axes: np.ndarray, width: float) -> np.ndarray:
    """The tongue's colour per vertex: natural warm rose-pink with subtle medial sulcus (central groove) shading,
    slightly paler tip and darker toward the pharyngeal root."""
    rel = (V[ids] - origin) @ axes.T
    depth = np.clip(-rel[:, 2] / max(width, 1e-9), 0.0, 1.0)
    # Subtle darker central median sulcus along the tongue's midline
    groove = 1.0 - 0.14 * np.exp(-((rel[:, 0] / max(0.08 * width, 1e-6)) ** 2))
    shade = (1.0 - 0.55 * depth) * groove
    return np.clip(np.outer(shade, TONGUE_RGB), 0.0, 1.0)


def paint_mouth(albedo: np.ndarray, V: np.ndarray, faces: np.ndarray, uvs: np.ndarray, face_uvs: np.ndarray, bag: np.ndarray,
                origin: np.ndarray, axes: np.ndarray, width: float) -> tuple[np.ndarray, int]:
    """The albedo with the mouth's bag (faces whose corners are all in `bag`) painted MOUTH_RGB, darker with depth behind the lips
    (MOUTH_DARK over half the mouth's width), blended strictly behind the lip seam so inner-mouth darkening never bleeds onto
    outer lip vermilion or philtrum skin. Returns the image and the texels painted."""
    out = np.array(albedo, np.float64, copy=True)
    H, W = out.shape[:2]
    mask = np.isin(faces, bag).all(axis=1)
    count = 0
    depth_v = -((V - origin) @ axes[2])
    for f, fu in zip(faces[mask], face_uvs[mask]):
        p = uvs[fu] * [W, H]
        p[:, 1] = H - p[:, 1]  # v up to rows down
        lo = np.maximum(np.floor(p.min(axis=0)).astype(int), 0)
        hi = np.minimum(np.ceil(p.max(axis=0)).astype(int) + 1, [W, H])
        if np.any(hi <= lo):
            continue
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
        q = np.stack([xs.ravel(), ys.ravel()], 1)
        T = np.array([p[1] - p[0], p[2] - p[0]]).T
        if abs(np.linalg.det(T)) < 1e-12:
            continue
        b = np.linalg.solve(T, (q - p[0]).T).T
        w = np.stack([1 - b.sum(axis=1), b[:, 0], b[:, 1]], 1)
        inside = (w >= 0.0).all(axis=1)
        if not inside.any():
            continue
        d = w[inside] @ depth_v[f]
        rel = np.clip(d / max(0.5 * width, 1e-9), 0.0, 1.0)
        rgb = np.outer(1.0 - MOUTH_DARK * rel, MOUTH_RGB) * 255.0
        blend = np.clip((d - 0.05 * width) / max(0.12 * width, 1e-9), 0.0, 1.0)[:, None]
        cx, cy = q[inside, 0].astype(int), q[inside, 1].astype(int)
        out[cy, cx] = out[cy, cx] * (1 - blend) + rgb * blend
        count += int(inside.sum())
    return np.clip(out, 0, 255).astype(np.uint8), count


def teeth_checks(V: np.ndarray, shapes: np.ndarray, names: list[str], skin_faces: np.ndarray, regions: dict[str, np.ndarray],
                 teeth: np.ndarray, teeth_shapes: np.ndarray, front: np.ndarray, out_dir: np.ndarray) -> dict[str, Any]:
    """What the teeth (and the tongue: `teeth` may hold any inner part's points) do in the face: `outside`, per pose checked (rest
    and each jaw shape at full weight; tongueOut puts the tongue out on purpose), the points outside the head (the skin so shaped,
    its bag closed); `seen`, at rest and with the jaw open, the front teeth's vertices a
    ray straight out of the face (`out_dir`) leaves without meeting the skin."""
    import open3d as o3d

    def seen(skin_v: np.ndarray, pts: np.ndarray) -> int:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(skin_v, np.float32)),
                            o3d.core.Tensor(np.ascontiguousarray(skin_faces, np.uint32)))
        rays = np.concatenate([pts + 1e-5 * out_dir, np.tile(out_dir, (len(pts), 1))], axis=1).astype(np.float32)
        return int(np.sum(~np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())))

    poses = [("rest", None)] + [(n, names.index(n)) for n in JAW_SHAPES if n in names]
    outside = {}
    for label, a in poses:
        skin_v = V if a is None else V + shapes[a]
        pts = teeth if a is None else teeth + teeth_shapes[a]
        outside[label] = int(np.sum(_signed(closed_body(skin_v, skin_faces, regions), skin_faces, pts) > 0))
    out = {"outside": outside, "seenRest": seen(V, teeth[front])}
    if "jawOpen" in names:
        a = names.index("jawOpen")
        out["seenOpen"] = seen(V + shapes[a], (teeth + teeth_shapes[a])[front])
    return out


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _sky(k: int) -> np.ndarray:
    """k directions over the hemisphere about +z, cosine weighted (a Fibonacci spiral over the disc, lifted): their mean of
    anything is the share of light a matte surface takes from that much of its sky."""
    i = np.arange(k) + 0.5
    r = np.sqrt(i / k)
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1.0 - r * r, 0.0))], axis=1)


def openness(points: np.ndarray, normals: np.ndarray, meshes: list[tuple[np.ndarray, np.ndarray]], rays: int = SHADE_RAYS) -> np.ndarray:
    """Per point the share of its sky (the hemisphere about its normal, cosine weighted, SHADE_RAYS directions) that meets none
    of `meshes`: 1 in the open, toward 0 deep in a cavity."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    for v, f in meshes:
        scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(v, np.float32)), o3d.core.Tensor(np.ascontiguousarray(f, np.uint32)))
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(n, helper)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(n, t1)
    sky = _sky(rays)
    dirs = sky[None, :, 0:1] * t1[:, None] + sky[None, :, 1:2] * t2[:, None] + sky[None, :, 2:3] * n[:, None]  # (P, K, 3)
    starts = np.repeat(points + 1e-5 * n, rays, axis=0)
    r = np.concatenate([starts, dirs.reshape(-1, 3)], axis=1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy().reshape(len(points), rays)
    return np.mean(~np.isfinite(hit), axis=1)


def shade_mouth(V: np.ndarray, shapes: np.ndarray, names: list[str], skin_faces: np.ndarray, regions: dict[str, np.ndarray],
                teeth: dict[str, Any],
                teeth_shapes: np.ndarray, tongue: np.ndarray, tongue_faces: np.ndarray, tongue_shapes: np.ndarray,
                tongue_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The inside's own shadow baked into the teeth's and the tongue's colours (sRGB): the viewer lights the inside of a mouth
    as it lights a cheek, so with the jaw open (jawOpen at full weight, the pose that shows the inside) each vertex's colour
    takes the light its sky lets in (`openness` against the open head's skin, the teeth and the tongue: a ray that leaves the
    head is open, so the shoulders and chest shade nothing): SHADE_FLOOR + (1 - SHADE_FLOOR) × min(1, open / SHADE_FULL), in
    linear light. Returns the teeth's colours, the tongue's and
    the numbers (the mean open share of the upper front crowns, of the last molars and of the tongue)."""
    from anatomy.grow.rig import vertex_normals

    a = names.index("jawOpen") if "jawOpen" in names else None
    skin = V if a is None else V + shapes[a]
    tv = teeth["vertices"] if a is None else teeth["vertices"] + teeth_shapes[a]
    gv = tongue if a is None else tongue + tongue_shapes[a]
    tf = np.asarray(teeth["faces"], np.int64)
    gf = np.asarray(tongue_faces, np.int64)
    head = np.asarray(skin_faces, np.int64)
    head = head[np.isin(head, regions["head"]).all(axis=1)]
    meshes = [(skin, head), (tv, tf), (gv, gf)]
    open_t = openness(tv, vertex_normals(tv, tf), meshes)
    open_g = openness(gv, vertex_normals(gv, gf), meshes)

    def lit(rgb, share):
        light = SHADE_FLOOR + (1.0 - SHADE_FLOOR) * np.minimum(share / SHADE_FULL, 1.0)
        return _linear_to_srgb(_srgb_to_linear(rgb) * light[:, None])

    local = (teeth["vertices"] - teeth["origin"]) @ teeth["axes"].T
    crowns = ~teeth["gum"]
    up_front = crowns & teeth["front"] & ~teeth["lower"]
    molars = crowns & ~teeth["front"] & (local[:, 2] < np.quantile(local[crowns, 2], 0.1))
    info = {"openFront": float(open_t[up_front].mean()), "openMolars": float(open_t[molars].mean()),
            "openTongue": float(open_g.mean())}
    return lit(teeth["colors"], open_t), lit(tongue_rgb, open_g), info


VIEW_RAYS = 120          # rays across each side of the square (1.2 mouth widths) a view of the mouth is looked at through
VIEWS = ((0.0, 0.0, 1.0), (0.7, 0.05, 0.7), (-0.7, 0.05, 0.7))  # front and both three-quarters, in the mouth's frame


def teeth_in_view(V: np.ndarray, skin_faces: np.ndarray, teeth: np.ndarray, teeth_faces: np.ndarray, origin: np.ndarray,
                  axes: np.ndarray, width: float) -> int:
    """How many of the rays that look at the mouth from the front and from both three-quarters (VIEWS, parallel rays over a square
    1.2 mouth widths a side, VIEW_RAYS a side, from 20 cm out) meet a tooth first. As the viewer draws them, the skin's back faces
    are passed through (a ray that meets a lip from behind goes on), so a gap a picture shows is counted wherever it is, not only
    straight in front of a tooth vertex."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    for v, f in ((V, skin_faces), (teeth, teeth_faces)):
        scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(v, np.float32)), o3d.core.Tensor(np.ascontiguousarray(f, np.uint32)))
    g = np.linspace(-0.6 * width, 0.6 * width, VIEW_RAYS)
    a, b = [x.reshape(-1, 1) for x in np.meshgrid(g, g)]
    count = 0
    for view in VIEWS:
        d = np.asarray(view, np.float64) @ axes
        d /= np.linalg.norm(d)
        side = np.cross(d, axes[1])
        side /= np.linalg.norm(side)
        up = np.cross(side, d)
        rays = np.concatenate([origin + 0.2 * d + a * side + b * up, np.tile(-d, (len(a), 1))], axis=1).astype(np.float32)
        todo = np.arange(len(rays))
        for _ in range(8):
            hit = scene.cast_rays(o3d.core.Tensor(rays[todo]))
            t = hit["t_hit"].numpy()
            ok = np.isfinite(t)
            front = ok & (np.einsum("ij,ij->i", hit["primitive_normals"].numpy(), rays[todo, 3:]) < 0)
            count += int(np.sum(front & (hit["geometry_ids"].numpy() == 1)))
            back = ok & ~front
            rays[todo[back], :3] += (t[back, None] + 1e-5) * rays[todo[back], 3:]
            todo = todo[back]
            if not len(todo):
                break
    return count


def mouth_checks(V: np.ndarray, shapes: np.ndarray, names: list[str], skin_faces: np.ndarray, teeth: dict[str, Any],
                 teeth_shapes: np.ndarray, tongue: np.ndarray, tongue_shapes: np.ndarray) -> dict[str, Any]:
    """What only a mouth that reads wrong fails: `restSeen`, at rest, the rays of `teeth_in_view` that meet a tooth (a closed
    mouth shows none); and with the jaw open (jawOpen at full weight) in the mouth's frame: `upperSeen`, the upper front
    crowns' vertices a ray straight out of the face from leaves without meeting the skin (an open mouth shows its upper teeth
    under the upper lip); `tongueUnder`, how far the tongue's tip (TONGUE_TIP_BAND of the width behind its front) stays under the
    lower incisors' biting edge (metres; negative: the tongue rises over the lower teeth and fills the opening); `lowerSeen`,
    the same count as `upperSeen` for the lower front crowns."""
    import open3d as o3d

    origin, axes, width = teeth["origin"], teeth["axes"], float(teeth["widthMm"]) / 1000
    out = {"restSeen": teeth_in_view(V, skin_faces, teeth["vertices"], teeth["faces"], origin, axes, width)}
    if "jawOpen" not in names:
        return out
    a = names.index("jawOpen")
    skin = V + shapes[a]
    tv = teeth["vertices"] + teeth_shapes[a]
    gv = tongue + tongue_shapes[a]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(skin, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(skin_faces, np.uint32)))

    def seen(mask: np.ndarray) -> int:
        pts = tv[mask]
        rays = np.concatenate([pts + 1e-5 * axes[2], np.tile(axes[2], (len(pts), 1))], axis=1).astype(np.float32)
        return int(np.sum(~np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())))

    crowns = ~teeth["gum"]
    t = (tv - origin) @ axes.T
    g = (gv - origin) @ axes.T
    incisors = crowns & teeth["lower"] & teeth["front"] & (np.abs(((teeth["vertices"] - origin) @ axes.T)[:, 0]) < 0.12 * width)
    edge = float(t[incisors, 1].max())
    tip = g[:, 2] > float(g[:, 2].max()) - TONGUE_TIP_BAND * width
    return {**out, "upperSeen": seen(crowns & teeth["front"] & ~teeth["lower"]),
            "lowerSeen": seen(crowns & teeth["front"] & teeth["lower"]),
            "tongueUnder": edge - float(g[tip, 1].max())}
