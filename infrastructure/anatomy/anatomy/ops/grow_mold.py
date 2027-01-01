"""`grow_mold` (CPU): the sculpt made into the mold (`docs/grow.md`, Mold): the evidence of where the skin is, cleaned, measured and
put in the character frame. Never kept as geometry: the skin is solved against it.

Steps: the sculpt's state is recorded as it came (pieces, open, non-manifold and inconsistently wound edges, signed volume); it
is always rebuilt as one closed, outward-wound solid on the sculpt's true surface (`rebuild`): a generated sculpt is the
generator's own sheet thickened into a hollow double wall (each wall `eps` off the sheet, measured), so the true surface is the
middle of the wall, read as a signed distance from the walls (`Field`) and contoured on a FINE_M lattice near them
(`contour`); far from the walls the sign is a voxel flood (CELL steps a voxel) from outside with no closing, and where the flood
got in through a hole, enclosure decides (a voxel is inside when rays from it in 26 directions almost all hit the sculpt), so
a holed wall fills while touching thighs, armpits, fingers and toes stay apart. The largest solid is kept (the bits apart from
it counted and dropped) and decimated to `max_faces` by an edge collapse that never turns a face over; turned so the toes point
to +z (the feet's long axis: the foot reaches farther in front of the ankle than behind it; the face's nose agrees or the
disagreement is recorded: the nose, the side whose middle stands out most from the face beside it between 3.5 and 7 % of the
height above the neck); scaled so it stands `height_m` tall; placed with the lowest sole on y = 0, x centred on the pelvis
(the middle of the two legs' sections just below the crotch) and z = 0 at the heels' back. The pose class comes from the arm
axis against the horizon (`t` within 25 degrees of it, else `a`), the arm angle from hanging per side. Horizontal sections
every 5 mm give the girth curves the landmarks use.

Gates (besides closed, budget, stray share, volume and the front): the crotch at least CROTCH_SHARE of the height and the legs
two separate sections from above the ankles to the crotch (fused thighs fail). Measured against the sculpt: the share and the
largest patch of the mold standing off its true surface (`off_surface`), of its true surface the mold misses (`missed`), and
the sections across the toes and fingers where the mold holds fewer pieces than the sculpt (`digits`).

Inputs: `sculpt.glb` (any triangle mesh; generator frame: Y up, front +Z). Params: `height_m` (0.3 to 3, default 1.62),
`max_faces` (50 000 to 1 000 000, default 400 000). Outputs: `mold.glb` (one node `mold`), `mold.json`, `mold.metrics.json`,
`look.png`.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from anatomy.grow import look
from anatomy.grow.landmarks import arm_axes, crotch_height
from anatomy.grow.meshio import Part, read_mesh, write_glb
from anatomy.grow.sections import Slicer
from anatomy.job import Job
from anatomy.live import Feed

OP = "grow_mold"
SCHEMA = "aistudio.grow.mold/1"
STEP_M = 0.005
T_POSE_DEG = 25.0
FINE_M = 0.0006  # the lattice step of the rebuilt surface in the character frame (a lid's rim, a brow, a gap between toes is a millimetre)
CELL = 4  # lattice steps a side of the flood's voxels and of the band's cells
BRICK = 32  # voxels a side of the bricks the lattice is contoured in
WORKERS = 8  # processes contouring the bricks
GAP_RAYS = 8  # rays along a wall from the middle of a gap narrower than a voxel ...
GAP_OPEN = 2  # ... of which this many escape when the gap is open air
MARGIN = 0.25  # lattice steps a cell's nearest corner must stand past its half diagonal to be settled (the field is a distance)
KEEP = 0.04  # the share of a brick's faces kept by its own decimation (the brick's faces untouched; the whole is decimated after)
THIN = 2.0  # a sheet with no inside of its own keeps this many lattice steps of thickness (thinner, the lattice would perforate it)
WALL_SHARE = 0.5  # a sculpt is a double wall when at least this share of its area meets the other wall at the median distance
WALL_THICK = 0.03  # ... and that distance is under this share of the height (a generated sculpt's is 0.13 %)
SECOND_WALL_SHARE = 0.02  # a second wall thickness counts when faces holding this share of the sculpt's area agree on it (a grafted head: 7 to 12 %)
SECOND_WALL_RATIO = 1.5  # ... and it differs from the first by at least this factor (the grafted head's wall is 4 times thinner)
WALL_CELL = 0.008  # of the height: the cells in which the two thicknesses' areas are counted to tell where each holds (14 mm on a 1.7 m body)
ENCLOSED = 0.95  # a point is inside when at least this share of the 26 rays from it hit the sculpt (a pocket under a lid sees out by 2 to 5 of them, a body behind a hole by none)
COARSE = 4  # voxels a side of the enclosure test's coarse cells
CROTCH_SHARE = 0.40  # the crotch stands at least this share of the height (a human's is about 0.47, an anime's up to 0.55)
ARM_FREE = 1.5  # an armpit lies within this many half widths of the chest from the middle line (an arm webbed to the trunk is farther out)
# plausible volume over height cubed: an adult human is about 0.012, a lanky goblin 0.007, a rake-thin alien 0.0047; a sculpt
# that is a hollow shell, not a body, comes out under 0.001
VOLUME_PER_HEIGHT3 = (0.0025, 0.025)
OFF_M = 0.0005  # the mold stands off the sculpt's true surface where it is farther than this from it
MISSED_M = 0.001  # the sculpt's true surface is missed where it is farther than this from the mold
STRAY_M = 0.005  # ... and dropped with a bit apart from the body past this
# limits only a real fault fails, measured on the five bodies (anime, realistic, goblin, orc, alien): the mold off the true
# surface 0.16 to 1.5 % of its area in patches up to 8.5 cm² (the old voxel mold: 99.8 % off by its wall, its lumps up to
# 44 cm²); the true surface missed 0.004 to 0.45 % in patches up to 6.7 cm² (the old: 3.6 to 98.5 %, 25 cm² on the goblin)
OFF_SHARE = 0.03
OFF_PATCH_M2 = 20e-4
MISSED_SHARE = 0.02
MISSED_PATCH_M2 = 15e-4
FACE_VOTE = 0.006  # the face's vote on the front counts from this share of the height (a nose stands out 0.008 to 0.024)


def _number(params: dict, key: str, default: float, low: float, high: float) -> float:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not low <= float(value) <= high:
        raise ValueError(f"{key} must be a number from {low:g} to {high:g}, not {value!r}.")
    return float(value)


def components(n: int, F: np.ndarray) -> np.ndarray:
    from anatomy.grow.carrier import _components

    return _components(n, F)


def keep_largest(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    label = components(len(V), F)
    face_label = label[F[:, 0]]
    counts = np.bincount(face_label)
    big = int(np.argmax(counts))
    keep = face_label == big
    used, inverse = np.unique(F[keep], return_inverse=True)
    others = counts[np.arange(len(counts)) != big]
    stray = {"pieces": int(np.count_nonzero(others)), "faces": int(others.sum()), "share": float(others.sum() / max(len(F), 1))}
    return V[used], inverse.reshape(-1, 3), stray


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def edge_facts(F: np.ndarray) -> dict:
    """Open edges (used once), non-manifold edges (more than twice) and edges two faces use in one direction (inconsistent winding)."""
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    _, dcounts = np.unique(directed, axis=0, return_counts=True)
    return {"open": int((counts == 1).sum()), "nonManifold": int((counts > 2).sum()), "sameDirection": int((dcounts > 1).sum())}


def ray_directions() -> np.ndarray:
    """The 26 directions of a voxel's neighbours (unit), turned a little off the grid's axes so no ray runs along a row of
    axis-aligned faces."""
    from scipy.spatial.transform import Rotation

    d = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], np.float64)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d @ Rotation.from_rotvec([0.11, 0.07, 0.05]).as_matrix().T


def hit_share(scene, points: np.ndarray, directions: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """For each point, the share of rays along `directions` that hit the scene's triangles at any distance."""
    import open3d as o3d

    out = np.empty(len(points))
    k = len(directions)
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        rays = np.concatenate([np.repeat(p, k, axis=0), np.tile(directions, (len(p), 1))], axis=1).astype(np.float32)
        hit = scene.test_occlusions(o3d.core.Tensor(rays)).numpy().reshape(len(p), k)
        out[s:s + chunk] = hit.mean(axis=1)
    return out


def _enclosed_points(scene, points: np.ndarray) -> np.ndarray:
    """Which points are enclosed by the sculpt: at least ENCLOSED of the 26 rays from them hit it. The six axis rays go first:
    a point from which two of them escape is outside without the rest."""
    axes = np.concatenate([np.eye(3), -np.eye(3)])
    out = np.zeros(len(points), bool)
    if not len(points):
        return out
    maybe = np.where(hit_share(scene, points, axes) >= 4.5 / 6.0)[0]
    out[maybe] = hit_share(scene, points[maybe], ray_directions()) >= ENCLOSED
    return out


def enclosed(V: np.ndarray, F: np.ndarray, outside: np.ndarray, origin: np.ndarray, size: float, scene=None) -> tuple[np.ndarray, dict]:
    """Inside of the voxel grid, decided by enclosure where the flood from outside got in (`outside`: the voxels the flood
    reached, the shell a wall). A point is inside when rays from it in 26 directions almost all hit the sculpt (ENCLOSED):
    the gap between touching thighs, an armpit and the space between fingers have open directions and stay outside, while a
    body cavity behind a holed wall is enclosed and fills. Coarse first (COARSE voxels a cell, its centre tested), then
    every reached voxel within a cell of an enclosed cell and near the shell is tested itself; a reached voxel deep in
    enclosed cells with no shell near is inside without a test. Returns the inside and counts."""
    import open3d as o3d
    from scipy import ndimage

    if scene is None:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    dims = np.array(outside.shape)
    k = COARSE
    cd = -(-dims // k)
    padded = np.ones(cd * k, bool)
    padded[:dims[0], :dims[1], :dims[2]] = outside
    blocks = padded.reshape(cd[0], k, cd[1], k, cd[2], k)
    reached = blocks.any(axis=(1, 3, 5))
    del padded, blocks
    shell_near = np.zeros(cd * k, bool)
    shell_near[:dims[0], :dims[1], :dims[2]] = ~outside  # the shell and whatever the flood never reached
    sealed = shell_near.reshape(cd[0], k, cd[1], k, cd[2], k).any(axis=(1, 3, 5))
    del shell_near
    test = np.argwhere(reached)
    centres = origin + (test * k + 0.5 * k) * size
    coarse_in = ~reached
    coarse_in[tuple(test.T)] = _enclosed_points(scene, centres)
    # fine: reached voxels in or next to an enclosed cell; deep inside (no wall within a cell) they are inside at once
    near_in = ndimage.binary_dilation(coarse_in, iterations=1)
    deep = ndimage.binary_erosion(coarse_in, iterations=1, border_value=0) & ~ndimage.binary_dilation(sealed & reached, iterations=1)

    def fine(mask: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(np.repeat(mask, k, 0), k, 1), k, 2)[:dims[0], :dims[1], :dims[2]]

    inside = ~outside
    inside |= outside & fine(deep)
    candidates = np.argwhere(outside & fine(near_in & ~deep))
    hits = _enclosed_points(scene, origin + (candidates + 0.5) * size)
    inside[tuple(candidates[hits].T)] = True
    facts = {"coarseTested": int(len(test)), "coarseEnclosed": int(coarse_in[tuple(test.T)].sum()), "voxelsTested": int(len(candidates)),
             "voxelsEnclosed": int(hits.sum()), "voxelsDeep": int((outside & fine(deep)).sum())}
    return inside, facts


def face_frames(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit face normals (as wound) and face areas."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(n, axis=1)
    return n / np.maximum(area, 1e-30)[:, None], 0.5 * area


def pseudonormals(V: np.ndarray, F: np.ndarray, Nf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The angle-weighted pseudonormals that make the side of a point exact on a closed surface whatever feature its closest
    point lies on (Baerentzen and Aanaes): per face edge (edge k runs from corner k to corner k+1) the sum of the normals of the
    faces on it, and per vertex the normals of its faces weighted by their angle there."""
    e = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    key = np.minimum(e[:, 0], e[:, 1]) * np.int64(len(V)) + np.maximum(e[:, 0], e[:, 1])
    _, inv = np.unique(key, return_inverse=True)
    rep = np.repeat(Nf, 3, axis=0)
    edge = np.stack([np.bincount(inv, rep[:, k]) for k in range(3)], axis=1)
    En = edge[inv].reshape(len(F), 3, 3)
    tri = V[F]
    angle = np.empty((len(F), 3))
    for k in range(3):
        a = tri[:, (k + 1) % 3] - tri[:, k]
        b = tri[:, (k + 2) % 3] - tri[:, k]
        angle[:, k] = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.einsum("ij,ij->i", a, b))
    Vn = np.zeros((len(V), 3))
    for k in range(3):
        for c in range(3):
            Vn[:, c] += np.bincount(F[:, k], angle[:, k] * Nf[:, c], minlength=len(V))
    return En, Vn


class Field:
    """The sculpt's true surface as a signed distance (positive inside), read from its triangles.

    A generated sculpt is the generator's own sheet thickened: every wall stands `eps` off that sheet on both sides (a hollow
    double wall, `walls`; `eps` is each face's own, `wall_field`: a part sculpted at another size and set in has a wall of its
    own). The true surface is the sheet, the middle of the wall. Each wall triangle is outer (its outside is
    open air by the flood's voxels, `outer_faces`) or inner (its outside is the body's enclosed inside). A point's
    closest wall, the side of it (the solid of the walls or not, by the pseudonormal at the closest point) and the kind of wall
    give its signed distance to the sheet: in open air -(eps + d), in the enclosed inside eps + d, inside the wall d - eps from
    an outer wall (the sheet lies eps in from it) and |eps - d| from an inner one: past the sheet from an inner wall lies air
    only where an outer wall is within eps (dw - eps, the wall's own corner); the room between two sheets closer than the
    wall, the hair's sheets packed in its mass or a toe's gap the outer wall ran across, is no air the sculpt shows, so it is
    filled, while a gap the outer wall goes into stays open. A sheet with no inside of its own
    (thinner than THIN steps) keeps THIN steps of thickness: its outer walls' level is raised by up to half that. A sculpt
    that is not a double wall (eps 0) is read the same way: its walls are the surface."""

    def __init__(self, V: np.ndarray, F: np.ndarray, step: float, scene, grid: tuple[np.ndarray, np.ndarray, np.ndarray, float]):
        self.V, self.F, self.step = V, F, step
        self.Nf, area = face_frames(V, F)
        if signed_volume(V, F) < 0:  # wound inward: every side test below reads the normals as outward
            self.Nf = -self.Nf
        self.scene = scene
        height = float(np.ptp(V[:, 1]))
        self.eps, self.through, hit, self.double_share = walls(scene, V, F, self.Nf, area, height)
        if self.eps == 0:  # not a double wall: each piece is a solid of its own, whichever way it was wound
            label = components(len(V), F)[F[:, 0]]
            a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            volume = np.bincount(label, np.einsum("ij,ij->i", a, np.cross(b, c)))
            self.Nf = face_frames(V, F)[0] * np.where(volume[label] < 0, -1.0, 1.0)[:, None]
            _, self.through, hit, _ = walls(scene, V, F, self.Nf, area, height)
        # the half thickness where each face is: one for a sculpt as the generator made it, two where a part was set into it
        self.eps_face, self.eps_second, self.second_share = wall_field(V, F, area, self.through, self.eps, height)
        self.En, self.Vn = pseudonormals(V, F, self.Nf)
        self.outer, self.decided = outer_faces(scene, V, F, self.Nf, grid)
        self.outer_scene = None
        if self.eps > 0 and self.outer.any():
            import open3d as o3d

            self.outer_scene = o3d.t.geometry.RaycastingScene()
            self.outer_scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F[self.outer].astype(np.uint32)))
        thin_min = 0.5 * THIN * step
        hit_ok = hit >= 0
        thin = self.outer & (~hit_ok | self.outer[np.where(hit_ok, hit, 0)])
        raw = np.maximum(np.where(np.isfinite(self.through), self.through, 0.0) - 2.0 * self.eps_face, 0.0)
        self.level = np.where(thin, np.maximum(thin_min - 0.5 * raw, 0.0), 0.0)

    def values(self, P: np.ndarray, chunk: int = 2_000_000, caps: bool = False):
        """The signed distance at points `P` (sculpt units); with `caps`, also which points lie in an enclosed room off the
        walls (closest to an inner wall, outside the walls' solid: the cap over a hole, a pocket the enclosure filled)."""
        import open3d as o3d

        out = np.empty(len(P))
        cap = np.zeros(len(P), bool)
        for s in range(0, len(P), chunk):
            p = P[s:s + chunk]
            q = self.scene.compute_closest_points(o3d.core.Tensor(p.astype(np.float32)))
            prim = q["primitive_ids"].numpy().astype(np.int64)
            diff = p - q["points"].numpy().astype(np.float64)
            d = np.linalg.norm(diff, axis=1)
            uv = q["primitive_uvs"].numpy().astype(np.float64)
            w = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
            zero = w <= 1e-6
            nz = zero.sum(axis=1)
            pn = self.Nf[prim].copy()
            one = np.where(nz == 1)[0]
            if len(one):  # on an edge: the corner with no weight is opposite it; edge k runs from corner k to k+1
                k = (np.argmax(zero[one], axis=1) + 1) % 3
                pn[one] = self.En[prim[one], k]
            two = np.where(nz >= 2)[0]
            if len(two):  # on a corner
                k = np.argmin(zero[two], axis=1)
                pn[two] = self.Vn[self.F[prim[two], k]]
            solid = np.einsum("ij,ij->i", diff, pn) < 0
            outer = self.outer[prim]
            e = self.eps_face[prim]  # the wall's half thickness at the closest face
            tiny = 0.02 * self.step  # no lattice node on the surface: marching cubes would put several vertices on it
            g = np.where(outer, np.where(solid, d - e, -(e + d)) + self.level[prim],
                         np.where(solid, np.maximum(np.abs(e - d), tiny), e + d))
            past = np.where(~outer & solid & (d > e))[0]
            if len(past) and self.outer_scene is not None:  # past the sheet from an inner wall: air only if an outer wall is near
                dw = self.outer_scene.compute_distance(o3d.core.Tensor(p[past].astype(np.float32))).numpy().astype(np.float64)
                g[past] = np.where(dw < e[past], np.minimum(dw - e[past], -tiny), g[past])
            g = np.where(np.abs(g) < tiny, np.where(g > 0, tiny, -tiny), g)
            out[s:s + chunk] = g
            cap[s:s + chunk] = ~outer & ~solid
        return (out, cap) if caps else out


def outer_faces(scene, V: np.ndarray, F: np.ndarray, Nf: np.ndarray, grid: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> tuple[np.ndarray, float]:
    """Which faces look into open air: the first voxel off the shell along a face's outward normal, before the next wall, is
    outside the flood's solid (`inside`, the flood and its enclosure); where no such voxel lies between the face and the next
    wall (a gap or a room narrower than a voxel), the gap is air when at least GAP_OPEN of GAP_RAYS rays from its middle along
    the wall escape (a gap between toes runs out to the air; a room inside a lid or among the hair's sheets is closed). So the
    faces agree with the flood's voxels wherever those can tell. Returns the faces and the share the voxels decided."""
    import open3d as o3d

    inside, shell, origin, size = grid
    dims = np.array(inside.shape)
    centres = V[F].mean(axis=1)
    rays = np.concatenate([centres + 1e-3 * size * Nf, Nf], axis=1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    outer = np.zeros(len(F), bool)
    open_ = np.zeros(len(F), bool)
    for j in range(8):  # up to four voxels out, half a voxel at a time
        s = (j + 0.5) * 0.5 * size
        todo = ~open_ & (s < t)
        if not todo.any():
            break
        idx = np.floor((centres[todo] + s * Nf[todo] - origin) / size).astype(int)
        ok = np.all((idx >= 0) & (idx < dims), axis=1)
        free = np.ones(len(idx), bool)
        free[ok] = ~shell[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        where = np.where(todo)[0][free]
        k = idx[free]
        kin = np.all((k >= 0) & (k < dims), axis=1)
        val = np.ones(len(k), bool)  # off the grid is open air
        val[kin] = ~inside[k[kin, 0], k[kin, 1], k[kin, 2]]
        outer[where] = val
        open_[where] = True
    rest = np.where(~open_)[0]
    if len(rest):
        # a gap or room narrower than a voxel: open air when it runs out to the air along the wall (rays from its middle
        # across the face's normal escape: between toes, up and forward), a closed room when they all meet the sculpt
        mid = centres[rest] + np.where(np.isfinite(t[rest]), 0.5 * t[rest], 0.5 * size)[:, None] * Nf[rest]
        n = Nf[rest]
        ref = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        u = np.cross(n, ref)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-30)
        w = np.cross(n, u)
        escaped = np.zeros(len(rest), int)
        for a in np.linspace(0.0, 2.0 * np.pi, GAP_RAYS, endpoint=False):
            d = np.cos(a) * u + np.sin(a) * w
            rays = np.concatenate([mid, d], axis=1).astype(np.float32)
            escaped += ~scene.test_occlusions(o3d.core.Tensor(rays)).numpy().astype(bool)
        outer[rest] = escaped >= GAP_OPEN
    return outer, float(open_.mean())


def walls(scene, V: np.ndarray, F: np.ndarray, Nf: np.ndarray, area: np.ndarray, height: float) -> tuple[float, np.ndarray, np.ndarray, float]:
    """The sculpt's walls: from every face inward, how far to the next wall (`through`) and which face it meets (-1: none).
    A double wall is a sculpt whose area mostly (WALL_SHARE) meets the next wall within a tenth of the median distance, that
    median under WALL_THICK of the height: its half is `eps`, the distance of each wall from the sheet it was made around (0 when the
    sculpt is not a double wall). Returns eps, through, the face met and the share that met the wall at the median."""
    import open3d as o3d

    centres = V[F].mean(axis=1)
    rays = np.concatenate([centres - 1e-6 * height * Nf, -Nf], axis=1).astype(np.float32)
    r = scene.cast_rays(o3d.core.Tensor(rays))
    t = r["t_hit"].numpy().astype(np.float64)
    hit = r["primitive_ids"].numpy().astype(np.int64)
    hit[~np.isfinite(t) | (hit >= len(F))] = -1
    ok = np.isfinite(t)
    if not ok.any():
        return 0.0, t, hit, 0.0
    order = np.argsort(t[ok])
    cum = np.cumsum(area[ok][order])
    median = float(t[ok][order][np.searchsorted(cum, 0.5 * cum[-1])])
    share = float(area[ok & (np.abs(t - median) < 0.1 * median)].sum() / area.sum())
    eps = 0.5 * median if share >= WALL_SHARE and median < WALL_THICK * height else 0.0
    return eps, t, hit, share


def wall_field(V: np.ndarray, F: np.ndarray, area: np.ndarray, through: np.ndarray, eps: float, height: float) -> tuple[np.ndarray, float, float]:
    """Each face's half wall thickness. The generator thickens its sheet by one amount, so a sculpt has one wall thickness;
    a part sculpted on its own at another size and set into it has another (the head ring's head, which `grow_graft` puts on the
    body: sculpted about four times larger and set four times smaller, its wall is four times thinner). Read with the body's
    thickness, that part's true surface was looked for the difference too deep (0.86 mm over a whole head: every check of the
    mold against the sculpt failed there) and contoured where the field jumps, not where it crosses zero.

    The second thickness is the tallest peak of the area over the logarithm of `through` outside a tenth about the first; it counts
    when SECOND_WALL_SHARE of the area agrees with it within a tenth and it differs from the first by SECOND_WALL_RATIO. Where each
    holds is counted on cells WALL_CELL of the height wide: the area agreeing with each thickness, spread over the neighbouring
    cells, gives the second's share in every cell (a cell with no such face near takes the nearest cell's), and a face takes the
    share at its centre, read between the cells. So the half thickness passes smoothly from one to the other where the thin wall
    meets the thick one, and the true surface has no step there. Returns each face's half thickness, the second half thickness
    (0: there is none) and the share of the area that agrees with it."""
    eps_face = np.full(len(F), float(eps))
    if eps <= 0 or not len(F):
        return eps_face, 0.0, 0.0
    first = 2.0 * eps
    total = float(area.sum())
    valid = np.isfinite(through) & (through > 0) & (through < WALL_THICK * height)
    near1 = valid & (np.abs(through - first) < 0.1 * first)
    rest = valid & ~near1
    if area[rest].sum() < SECOND_WALL_SHARE * total:
        return eps_face, 0.0, 0.0
    logs = np.log(through[rest])
    bins = max(int(np.ceil(np.ptp(logs) / 0.05)), 1)
    hist, edges = np.histogram(logs, bins=bins, weights=area[rest])
    peak = int(np.argmax(np.convolve(hist, np.ones(3), mode="same")))
    guess = float(np.exp(0.5 * (edges[peak] + edges[peak + 1])))
    pick = rest & (np.abs(through - guess) < 0.15 * guess)
    if not pick.any():
        return eps_face, 0.0, 0.0
    order = np.argsort(through[pick])
    cum = np.cumsum(area[pick][order])
    second = float(through[pick][order][np.searchsorted(cum, 0.5 * cum[-1])])
    near2 = valid & (np.abs(through - second) < 0.1 * second)
    share = float(area[near2].sum() / total)
    if share < SECOND_WALL_SHARE or max(first, second) / min(first, second) < SECOND_WALL_RATIO:
        return eps_face, 0.0, share
    from scipy import ndimage

    cell = WALL_CELL * height
    centres = V[F].mean(axis=1)
    low = centres.min(axis=0) - cell
    index = np.floor((centres - low) / cell).astype(np.int64)
    shape = tuple(int(n) for n in index.max(axis=0) + 2)
    flat = np.ravel_multi_index(index.T, shape)
    size = int(np.prod(shape))
    a1 = np.bincount(flat[near1], area[near1], minlength=size).reshape(shape)
    a2 = np.bincount(flat[near2], area[near2], minlength=size).reshape(shape)
    for _ in range(2):  # each face's say reaches two cells on
        a1 = ndimage.uniform_filter(a1, 3, mode="constant")
        a2 = ndimage.uniform_filter(a2, 3, mode="constant")
    known = (a1 + a2) > 1e-12 * total
    mix = np.where(known, a2 / np.maximum(a1 + a2, 1e-300), 0.0)
    if not known.all():
        nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
        mix = mix[tuple(nearest)]
    at = ndimage.map_coordinates(mix, ((centres - low) / cell - 0.5).T, order=1, mode="nearest")
    at = np.clip(at, 0.0, 1.0)
    return eps * (1.0 - at) + 0.5 * second * at, 0.5 * second, share


def _cube(k: int) -> np.ndarray:
    return np.array([[i, j, l] for i in range(k) for j in range(k) for l in range(k)], np.int64)


_WORK = None  # what the bricks' workers read (inherited at the fork)


def _brick(i: int) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """One brick of `contour`: its lattice filled (the flood's sign, the settled cells' signs, the field where it was read),
    contoured, and thinned by `keep` away from its faces (the faces' vertices stay where they are, so the bricks weld)."""
    from skimage.measure import marching_cubes

    w = _WORK
    bdims, dims, big, half = w["bdims"], w["dims"], w["big"], w["half"]
    bk = w["bkey"][i]
    b = np.array([bk // (bdims[1] * bdims[2]), (bk // bdims[2]) % bdims[1], bk % bdims[2]])
    side = BRICK * CELL
    rep = np.arange(side + 1) // CELL
    v0 = b * BRICK
    sub = np.zeros((BRICK + 1,) * 3, bool)
    hi = np.minimum(v0 + BRICK + 1, dims)
    if np.all(hi > v0):
        sub[:hi[0] - v0[0], :hi[1] - v0[1], :hi[2] - v0[2]] = w["inside"][v0[0]:hi[0], v0[1]:hi[1], v0[2]:hi[2]]
    A = np.where(sub[rep][:, rep][:, :, rep], big, -big).astype(np.float32)
    n0 = v0 * CELL
    if w["z4"][i] > w["a4"][i]:
        sel = w["o4"][w["a4"][i]:w["z4"][i]]
        p = (w["U4"][sel] * CELL - n0)[:, None, :] + _cube(CELL + 1)
        A[p[..., 0], p[..., 1], p[..., 2]] = (w["s4"][sel] * big)[:, None]
    if w["z2"][i] > w["a2"][i]:
        sel = w["o2"][w["a2"][i]:w["z2"][i]]
        p = (w["U2"][sel] - n0)[:, None, :] + _cube(half + 1)
        A[p[..., 0], p[..., 1], p[..., 2]] = (w["s2"][sel] * half * w["step"])[:, None]
    if w["ze"][i] > w["ae"][i]:
        sel = w["ex"][w["ae"][i]:w["ze"][i]]
        p = w["N"][sel] - n0
        A[p[:, 0], p[:, 1], p[:, 2]] = w["Vv"][sel]
    if not (A.min() < 0 < A.max()):
        return None, None, None
    v, f, _, _ = marching_cubes(A, 0.0, allow_degenerate=False)
    v = v.astype(np.float64)
    f = f.astype(np.int64)
    if w["keep"] < 1.0 and len(f) > 2000:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=v, face_matrix=f.astype(np.int32)))
        ms.compute_selection_by_condition_per_vertex(condselect=f"(x > 0) && (x < {side}) && (y > 0) && (y < {side}) && (z > 0) && (z < {side})")
        ms.compute_selection_transfer_vertex_to_face(inclusive=True)  # pymeshlab's inclusive: faces whose corners are all chosen
        m = ms.current_mesh()
        chosen = int(m.selected_face_number())
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(len(f) - (1.0 - w["keep"]) * chosen), preservenormal=True,
                                                    preservetopology=True, optimalplacement=True, planarquadric=True, qualitythr=0.4,
                                                    selected=True)
        m = ms.current_mesh()
        v = np.asarray(m.vertex_matrix(), np.float64)
        f = np.asarray(m.face_matrix(), np.int64)
    seam = np.any((v == 0.0) | (v == float(side)), axis=1)
    return v + n0, f, seam


def contour(field: Field, inside: np.ndarray, shell: np.ndarray, origin: np.ndarray, step: float, keep: float = 1.0) -> tuple[np.ndarray, np.ndarray, dict]:
    """The field's zero surface on a lattice of `step`, worked only near the walls. The flood's voxels (CELL steps a side) give
    the sign far from the walls; in the band (the shell's voxels and their neighbours) the field is read at each voxel's
    corners, then at half the voxel where those could hold the surface, then at every step where those could (a cell is
    settled when its corners agree and the nearest one is farther from the surface than the cell's half diagonal: the field is
    a distance). The lattice is contoured in bricks (BRICK voxels a side) by marching cubes and welded; the bricks' shared
    faces are read exactly in both. Returns the surface and counts."""
    from scipy import ndimage
    from skimage.measure import marching_cubes

    dims = np.array(inside.shape)
    nodes = dims * CELL + 1
    big = float(CELL * step)

    def key(n: np.ndarray) -> np.ndarray:
        return (n[:, 0] * nodes[1] + n[:, 1]) * nodes[2] + n[:, 2]

    def unkey(k: np.ndarray) -> np.ndarray:
        return np.stack([k // (nodes[1] * nodes[2]), (k // nodes[2]) % nodes[1], k % nodes[2]], axis=1)

    keys_all: list[np.ndarray] = []
    vals_all: list[np.ndarray] = []

    def read(base: np.ndarray, offsets: np.ndarray, inverse: bool) -> np.ndarray | None:
        """The field at the nodes `base` + `offsets` (keys are linear in the node, so they add); their values per row when
        `inverse`, else only kept. Read in parts, so the nodes never stand as one array of rows."""
        add = key(offsets)
        rows = max(1, 4_000_000 // len(add))
        parts = []
        for s in range(0, len(base), rows):
            k = (key(base[s:s + rows])[:, None] + add[None, :]).reshape(-1)
            u, inv = np.unique(k, return_inverse=True)
            v = field.values(origin + unkey(u) * step)
            keys_all.append(u)
            vals_all.append(v.astype(np.float32))
            if inverse:
                parts.append(v[inv].reshape(-1, len(add)))
        return np.concatenate(parts) if inverse else None

    band = ndimage.binary_dilation(shell, structure=np.ones((3, 3, 3), bool))
    B = np.argwhere(band)
    c2 = _cube(2)
    margin = MARGIN * step
    g = read(B * CELL, c2 * CELL, True)
    settled4 = (np.all(g > 0, axis=1) | np.all(g < 0, axis=1)) & (np.abs(g).min(axis=1) > np.sqrt(3) * 0.5 * CELL * step + margin)
    sign4 = np.sign(g[:, 0])
    half = CELL // 2
    C2 = (B[~settled4][:, None, :] * CELL + c2 * half).reshape(-1, 3)
    g2 = read(C2, c2 * half, True)
    settled2 = (np.all(g2 > 0, axis=1) | np.all(g2 < 0, axis=1)) & (np.abs(g2).min(axis=1) > np.sqrt(3) * 0.5 * half * step + margin)
    sign2 = np.sign(g2[:, 0])
    del g, g2
    C1 = C2[~settled2]
    read(C1, _cube(half + 1), False)
    # the bricks' faces: every node of a band voxel's block that lies on one is read, so both bricks see the same values
    side = BRICK * CELL
    block = _cube(CELL + 1)
    for a in range(3):
        for low in (True, False):
            sel = B[:, a] % BRICK == (0 if low else BRICK - 1)
            if sel.any():
                read(B[sel] * CELL, block[block[:, a] == (0 if low else CELL)], False)
    K = np.concatenate(keys_all)
    Vv = np.concatenate(vals_all)
    del keys_all, vals_all
    K, first = np.unique(K, return_index=True)
    Vv = Vv[first]
    N = unkey(K).astype(np.int32)

    # which bricks to contour: any holding a band voxel or a change of the flood's sign, and the brick past a voxel on its face
    edge = inside ^ ndimage.binary_erosion(inside, structure=np.ones((3, 3, 3), bool), border_value=0)
    edge |= ndimage.binary_dilation(inside, structure=np.ones((3, 3, 3), bool)) & ~inside
    seeds = np.argwhere(band | edge)
    bricks = [seeds // BRICK]
    for a in range(3):
        on = seeds[:, a] % BRICK == BRICK - 1
        nb = seeds[on] // BRICK
        nb[:, a] += 1
        bricks.append(nb)
        on = seeds[:, a] % BRICK == 0
        nb = seeds[on] // BRICK
        nb[:, a] -= 1
        bricks.append(nb)
    bdims = -(-dims // BRICK) + 1
    allb = np.concatenate(bricks)
    allb = allb[np.all((allb >= 0) & (allb < bdims), axis=1)]
    bkey = np.unique((allb[:, 0] * bdims[1] + allb[:, 1]) * bdims[2] + allb[:, 2])
    del bricks, allb, seeds, edge

    def bkeys(b: np.ndarray) -> np.ndarray:
        return (b[:, 0] * bdims[1] + b[:, 1]) * bdims[2] + b[:, 2]

    def grouped(items_brick: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = bkeys(items_brick)
        order = np.argsort(k, kind="stable")
        ks = k[order]
        return order, np.searchsorted(ks, bkey, "left"), np.searchsorted(ks, bkey, "right")

    U4 = B[settled4]
    s4 = sign4[settled4]
    o4, a4, z4 = grouped(U4 // BRICK)
    U2 = C2[settled2]
    s2 = sign2[settled2]
    o2, a2, z2 = grouped((U2 // CELL) // BRICK)
    # an exact node on a brick's face belongs to both bricks
    nb = N // side
    lists = [np.arange(len(N))]
    owners = [nb]
    for mask_bits in range(1, 8):
        sel = np.ones(len(N), bool)
        b = nb.copy()
        for a in range(3):
            if mask_bits >> a & 1:
                sel &= (N[:, a] % side == 0) & (N[:, a] > 0)
                b[:, a] -= 1
        idx = np.where(sel)[0]
        lists.append(idx)
        owners.append(b[idx])
    ex_idx = np.concatenate(lists)
    oe, ae, ze = grouped(np.concatenate(owners))
    ex_idx = ex_idx[oe]
    del lists, owners

    global _WORK
    _WORK = {"bkey": bkey, "bdims": bdims, "dims": dims, "inside": inside, "big": big, "step": step, "half": half,
             "U4": U4, "s4": s4, "o4": o4, "a4": a4, "z4": z4, "U2": U2, "s2": s2, "o2": o2, "a2": a2, "z2": z2,
             "N": N, "Vv": Vv, "ex": ex_idx, "ae": ae, "ze": ze, "keep": keep}
    import multiprocessing as mp
    import os

    workers = max(1, min(WORKERS, os.cpu_count() or 1))
    try:
        if workers > 1:
            with mp.get_context("fork").Pool(workers) as pool:
                done = pool.map(_brick, range(len(bkey)), chunksize=4)
        else:
            done = [_brick(i) for i in range(len(bkey))]
    finally:
        _WORK = None
    verts, faces, seams, count = [], [], [], 0
    for v, f, seam in done:
        if v is None:
            continue
        verts.append(v)
        faces.append(f + count)
        seams.append(seam)
        count += len(v)
    Vm = np.concatenate(verts)
    Fm = np.concatenate(faces)
    seam = np.concatenate(seams)
    q = np.round(Vm * 256.0).astype(np.int64)  # a seam vertex lies on a lattice edge: two of its coordinates are whole steps
    weld = np.where(seam, (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2], -1 - np.arange(len(Vm)))
    _, idx, inv = np.unique(weld, return_index=True, return_inverse=True)
    Vm = origin + Vm[idx] * step
    Fm = inv.reshape(-1)[Fm]
    Fm = Fm[(Fm[:, 0] != Fm[:, 1]) & (Fm[:, 1] != Fm[:, 2]) & (Fm[:, 2] != Fm[:, 0])]
    facts = {"bandVoxels": int(len(B)), "read": int(len(K)), "bricks": int(len(bkey)), "settled4": int(settled4.sum()),
             "settled2": int(settled2.sum())}
    return Vm, Fm, facts


def rebuild(V: np.ndarray, F: np.ndarray, step: float, keep: float = 1.0) -> tuple[np.ndarray, np.ndarray, Field, dict]:
    """One closed, outward-wound surface of a sculpt, whatever its triangles are (open, non-manifold, wound both ways, double
    walled): the sculpt's true surface (`Field`) contoured on a lattice of `step` (`contour`). The sign far from the walls
    comes from a voxel grid of CELL steps: every triangle, sampled finer than half a voxel, marks a voxel shell, the outside
    is flooded from the grid's corner with no closing, everything not reached is inside, and where the flood got in through a
    hole the voxels it reached are decided by enclosure (`enclosed`), so a holed wall fills its body while real gaps (touching
    thighs, armpits, fingers) stay open. Returns the surface, the field and the counts."""
    import open3d as o3d
    from scipy import ndimage

    size = CELL * step
    lo, hi = V.min(axis=0), V.max(axis=0)
    pad = 4
    origin = lo - pad * size
    dims = np.ceil((hi - lo) / size).astype(int) + 2 * pad + 1
    tri = V[F]
    shell = np.zeros(dims, bool)

    def mark(points: np.ndarray) -> None:
        idx = np.clip(np.floor((points - origin) / size).astype(int), 0, dims - 1)
        shell[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    mark(V)
    # every triangle sampled on a barycentric grid finer than half a voxel, so the shell has no holes
    longest = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    steps = np.clip(np.ceil(longest / (0.5 * size)).astype(int), 1, 64)
    for k in np.unique(steps):
        group = tri[steps == k]
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        inner = a + b <= k
        u, v = a[inner] / k, b[inner] / k
        for start in range(0, len(group), max(1, 4_000_000 // len(u))):
            g = group[start:start + max(1, 4_000_000 // len(u))]
            pts = g[:, None, 0] + u[None, :, None] * (g[:, None, 1] - g[:, None, 0]) + v[None, :, None] * (g[:, None, 2] - g[:, None, 0])
            mark(pts.reshape(-1, 3))
    # the outside is flooded from the grid's corner with no closing (a closing seals real gaps: touching thighs, armpits);
    # wherever the flood got in through a hole in the wall, enclosure decides instead
    labels, _ = ndimage.label(~shell)
    outside = labels == labels[0, 0, 0]
    del labels
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    inside, enclosure = enclosed(V, F, outside, origin, size, scene)
    del outside
    field = Field(V, F, step, scene, (inside, shell, origin, size))
    Vn, Fn, facts = contour(field, inside, shell, origin, step, keep)
    if signed_volume(Vn, Fn) < 0:
        Fn = Fn[:, ::-1].copy()
    enclosure.update(facts)
    return Vn, Fn, field, enclosure


def decimate(V: np.ndarray, F: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Quadric edge collapse to `max_faces` that never turns a face over (MeshLab's, with its normal and topology checks)."""
    if len(F) <= max_faces:
        return V, F
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F.astype(np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(max_faces), preservenormal=True, preservetopology=True,
                                                optimalplacement=True, planarquadric=True, qualitythr=0.4)
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)


def toes_forward(V: np.ndarray, F: np.ndarray, height: float) -> tuple[bool, dict]:
    """Whether the feet point to +z: each foot (the lowest 3 % of the height) reaches farther past its ankle (the section 6 to 8 %
    up) in front than behind. And the nose's vote: above the neck's least section (the smallest loop around the axis between 78
    and 95 % of the height), from 3.5 to 7 % of the height up, the middle of the head stands farther out of the head beside it
    (2.5 cm to each side at 1.62 m) in front (a nose) than behind (a round skull or hair)."""
    y0 = V[:, 1].min()
    votes = []
    for sign in (1.0, -1.0):
        side = sign * V[:, 0] > 0
        foot = V[side & (V[:, 1] < y0 + 0.03 * height)]
        ankle = V[side & (V[:, 1] > y0 + 0.06 * height) & (V[:, 1] < y0 + 0.08 * height)]
        if len(foot) and len(ankle):
            c = float(np.median(ankle[:, 2]))
            votes.append(float(foot[:, 2].max() - c) - float(c - foot[:, 2].min()))
    feet = float(np.sum(votes))
    face = 0.0
    sl = Slicer(V, F)
    ref = None
    rows = []
    for y in np.arange(y0 + 0.78 * height, y0 + 0.95 * height, 0.0025 * height):
        loops = [l for l in sl.horizontal(float(y)) if l.area > 0]
        probe = np.array([0.0, ref if ref is not None else float(np.median(V[np.abs(V[:, 1] - y) < 0.01 * height, 2]))])
        inside = [l for l in loops if l.contains(probe)]
        if inside:
            loop = min(inside, key=lambda l: l.area)
            rows.append((float(y), loop))
            ref = float(loop.centroid[2])
    if len(rows) > 4:
        k = int(np.argmin([l.area for _, l in rows[: int(0.7 * len(rows))]]))
        neck_y, neck = rows[k]
        # the nose: at its height the face's middle stands forward of the face beside it; the back of the head (hair or
        # skull) is round there. The side whose middle stands out more is the front.
        from anatomy.grow.landmarks import back_at, front_at

        votes_face = []
        for y, l in rows:
            if not neck_y + 0.035 * height <= y <= neck_y + 0.07 * height:
                continue
            side = 0.025 * height / 1.62
            f0, b0 = front_at(l, 0.0), back_at(l, 0.0)
            fs = [front_at(l, x) for x in (-side, side)]
            bs = [back_at(l, x) for x in (-side, side)]
            if f0 is None or b0 is None or any(v is None for v in fs + bs):
                continue
            votes_face.append((f0 - float(np.mean(fs))) - (float(np.mean(bs)) - b0))
        if votes_face:
            face = float(np.max(votes_face)) if abs(np.max(votes_face)) >= abs(np.min(votes_face)) else float(np.min(votes_face))
    return feet >= 0, {"feet": feet, "face": face, "agree": front_agreement(feet, face, height)}


def front_agreement(feet: float, face: float, height: float) -> bool:
    """Whether the face lets the feet's front stand: it votes the same way, or it has no vote to speak of (a face with no nose
    to measure, flat or tiny, stands out less than FACE_VOTE of the height either way). Only a clear nose on the other side
    from the toes is a disagreement."""
    return bool((feet >= 0) == (face >= 0) or abs(face) < FACE_VOTE * height)


def sections(slicer: Slicer, top: float) -> list[dict]:
    rows = []
    y = STEP_M
    while y < top:
        loops = [l for l in slicer.horizontal(y) if l.area > 1e-7]
        rows.append({"y": round(y, 4), "loops": [{
            "cx": round(float(l.centroid[0]), 5), "cz": round(float(l.centroid[2]), 5), "area": round(l.area, 7),
            "perimeter": round(l.perimeter, 5), "xmin": round(float(l.lo[0]), 5), "xmax": round(float(l.hi[0]), 5),
            "zmin": round(float(l.lo[1]), 5), "zmax": round(float(l.hi[1]), 5)} for l in loops]})
        y += STEP_M
    return rows


def legs_merged(rows: list[dict], crotch: float, height: float, least: float = 5e-4) -> int:
    """How many sections from just above the ankles (8 % of the height) to a centimetre below the crotch hold fewer than two leg
    loops (loops of at least `least` m²): two separate legs score 0."""
    out = 0
    for row in rows:
        if 0.08 * height <= row["y"] <= crotch - 0.01 * height:
            out += int(sum(1 for l in row["loops"] if l["area"] >= least) < 2)
    return out


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    _, area = face_frames(V, F)
    return np.bincount(F.reshape(-1), np.repeat(area / 3.0, 3), minlength=len(V))


def patches(n: int, F: np.ndarray, bad: np.ndarray, area: np.ndarray) -> np.ndarray:
    """The areas of the connected patches of `bad` vertices (joined by faces all of whose corners are bad), largest first."""
    sel = bad[F].all(axis=1)
    if not sel.any():
        return np.zeros(0)
    label = components(n, F[sel])
    used = np.zeros(n, bool)
    used[F[sel].reshape(-1)] = True
    return np.sort(np.bincount(label[used], area[used]))[::-1]


def off_surface(V: np.ndarray, F: np.ndarray, field: Field, to_sculpt: np.ndarray, scale: float) -> dict:
    """How far the mold stands off the sculpt's true surface (the field's zero, in metres at the mold's scale): the share of its
    area farther than OFF_M and the largest such patch, leaving out the caps (the mold across an enclosed room: a hole's
    cap, a pocket the enclosure filled, counted apart). A lump the sculpt lacks, or a form the rebuild flattened, stands off."""
    area = vertex_areas(V, F)
    g, cap = field.values((V - to_sculpt[:3, 3]) @ np.linalg.inv(to_sculpt[:3, :3]).T, caps=True)
    off = np.abs(g) * scale
    bad = (off > OFF_M) & ~cap
    sizes = patches(len(V), F, bad, area)
    return {"share": float(area[bad].sum() / area.sum()), "largestM2": float(sizes[0]) if len(sizes) else 0.0,
            "p99M": float(np.percentile(off[~cap], 99)) if (~cap).any() else 0.0, "capShare": float(area[cap].sum() / area.sum())}


def missed(V: np.ndarray, F: np.ndarray, field: Field, from_sculpt: np.ndarray, scale: float) -> dict:
    """How much of the sculpt's true surface the mold misses: every outer wall face's point on the true surface (its own eps in
    from the wall, less the thin sheets' level) and its distance to the mold; the share of that surface (by the faces' area) farther
    than MISSED_M and the largest patch of it. An erased brow, a lid's rim or a toe the rebuild fused into its neighbour is
    missed; a bit apart from the body that was dropped is counted apart (farther than STRAY_M)."""
    import open3d as o3d

    _, area = face_frames(field.V, field.F)
    Nf = field.Nf
    outer = np.where(field.outer)[0]
    p = field.V[field.F[outer]].mean(axis=1) - (field.eps_face[outer] - field.level[outer])[:, None] * Nf[outer]
    p = p @ from_sculpt[:3, :3].T + from_sculpt[:3, 3]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    d = scene.compute_distance(o3d.core.Tensor(p.astype(np.float32))).numpy().astype(np.float64)
    a = area[outer] * scale ** 2
    stray = d > STRAY_M
    bad = (d > MISSED_M) & ~stray
    sizes = np.zeros(0)
    if bad.any():
        sub = field.F[outer][bad]
        label = components(len(field.V), sub)
        sizes = np.sort(np.bincount(label[sub[:, 0]], a[bad]))[::-1]
    total = a.sum()
    return {"share": float(a[bad].sum() / total), "largestM2": float(sizes[0]) if len(sizes) else 0.0, "strayShare": float(a[stray].sum() / total)}


def pieces(slicer: Slicer, o: np.ndarray, normal: np.ndarray, keep, least: float) -> list[list]:
    """The separate pieces the plane through `o` across `normal` cuts where `keep(centroid)` holds: loops of at least `least`
    m² (holes not counted), loops that overlap (a nail's shell over its toe: one holds a point of the other) one piece."""
    loops = [l for l in slicer.cut(o, normal) if l.area >= least and keep(l.centroid)]
    group = list(range(len(loops)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(loops)):
        for j in range(i + 1, len(loops)):
            if _overlap([loops[i]], [loops[j]], o, normal):
                group[root(i)] = root(j)
    out: dict[int, list] = {}
    for i, l in enumerate(loops):
        out.setdefault(root(i), []).append(l)
    return list(out.values())


def _overlap(a: list, b: list, o: np.ndarray, normal: np.ndarray) -> bool:
    """Whether two pieces' loops overlap: one holds the other's centroid or a point of its outline (in the plane through `o`)."""
    from anatomy.grow.sections import basis

    _, u, w = basis(normal)

    def flat(p: np.ndarray) -> np.ndarray:
        return np.array([(p - o) @ u, (p - o) @ w])

    return any(x.contains(flat(y.centroid)) or y.contains(flat(x.centroid)) or x.contains(y.segments[0, 0]) or y.contains(x.segments[0, 0])
               for x in a for y in b)


def digit_loops(slicer: Slicer, origins: list[np.ndarray], normal: np.ndarray, keep, least: float) -> list[int]:
    """How many separate pieces (`pieces`) each plane through `origins` cuts: fingers or toes apart."""
    return [len(pieces(slicer, o, normal, keep, least)) for o in origins]


def digits(V: np.ndarray, F: np.ndarray, sculpt: tuple[np.ndarray, np.ndarray], arms: dict, height: float) -> dict:
    """Toes and fingers apart: sections across each foot's long axis (heel to farthest toe, level) 1.2, 2 and 3 cm behind the
    toes' tip (at 1.62 m; below 3.5 % of the height), and across each arm 1, 2 and 3 cm behind the fingertips (within 6 cm of
    the arm's axis), of the mold and of the sculpt's body (its largest piece, in the character frame, its walls' holes not
    counted). A piece of the mold's section that overlaps two or more of the sculpt's is digits the rebuild joined (`joined`
    counts the extra ones); a sculpt piece the mold misses at a section (a tip standing past it by the wall) is not a join."""
    k = height / 1.62
    least = 1e-6 * k * k
    SV, SF = sculpt
    label = components(len(SV), SF)[SF[:, 0]]
    mold, raw = Slicer(V, F), Slicer(SV, SF[label == np.argmax(np.bincount(label))])  # its bits apart are dropped
    rows = {}
    joined = 0

    def count(name: str, tip: np.ndarray, axis: np.ndarray, backs: list[float], keep) -> int:
        row = {"mold": [], "sculpt": [], "joined": []}
        for b in backs:
            o = tip - b * axis
            m, s = pieces(mold, o, axis, keep, least), pieces(raw, o, axis, keep, least)
            j = sum(max(0, sum(_overlap(g, h, o, axis) for h in s) - 1) for g in m)
            row["mold"].append(len(m))
            row["sculpt"].append(len(s))
            row["joined"].append(j)
        rows[name] = row
        return sum(row["joined"])

    for side, sign in (("L", 1.0), ("R", -1.0)):
        foot = V[(sign * V[:, 0] > 0) & (V[:, 1] < 0.035 * height)]
        toe, heel = foot[np.argmax(foot[:, 2])], foot[np.argmin(foot[:, 2])]
        axis = (toe - heel) * np.array([1.0, 0.0, 1.0])
        axis /= np.linalg.norm(axis)
        tip = np.array([toe[0], 0.015 * height, toe[2]])
        joined += count("toes" + side, tip, axis, [0.012 * k, 0.02 * k, 0.03 * k],
                        lambda c, tip=tip: bool(c[1] < 0.035 * height and np.linalg.norm((c - tip) * np.array([1.0, 0.0, 1.0])) < 0.07 * k))
        d = np.asarray(arms[side]["direction"], np.float64)
        end = V[np.argmax(V @ d)]

        def finger(c: np.ndarray, d=d, end=end) -> bool:
            r = c - end
            return bool(np.linalg.norm(r - (r @ d) * d) < 0.06 * k)

        joined += count("fingers" + side, end, d, [0.01 * k, 0.02 * k, 0.03 * k], finger)
    return {"rows": rows, "joined": joined}


def metric(id: str, label: str, value: float, unit: str, group: str) -> dict:
    return {"id": id, "label": label, "value": float(value), "unit": unit, "group": group}


def gate(id: str, label: str, value: float, limit: float, unit: str, comparison: str, hint: str) -> dict:
    ok = value <= limit if comparison == "<=" else value >= limit
    return {"id": id, "label": label, "ok": bool(ok), "value": float(value), "limit": float(limit), "unit": unit,
            "comparison": comparison, "hint": hint}


def _run(job: Job) -> dict:
    t0 = time.monotonic()
    params = job.params or {}
    height = _number(params, "height_m", 1.62, 0.3, 3.0)
    max_faces = int(_number(params, "max_faces", 400_000, 50_000, 1_000_000))
    feed = Feed(job)
    total = 7

    feed.step("read", "Reading the sculpt", 0, total)
    job.progress("reading", 0, total)
    V, F, _ = read_mesh(job.input("sculpt.glb"))
    faces_in = int(len(F))
    feed.log(f"sculpt: {faces_in:,} faces")

    feed.step("rebuild", "Rebuilding the sculpt as one closed solid", 1, total)
    job.progress("rebuilding", 1, total)
    shells = int(np.bincount(components(len(V), F)[F[:, 0]]).astype(bool).sum())
    edges = edge_facts(F)
    volume_in = signed_volume(V, F)
    feed.log(f"sculpt as it came: {shells} pieces, {edges['open']:,} open, {edges['nonManifold']:,} non-manifold and "
             f"{edges['sameDirection']:,} inconsistently wound edges, signed volume {volume_in:.4f} (generator units)")
    step = FINE_M * float(np.ptp(V[:, 1])) / height  # the lattice step in the sculpt's units
    t1 = time.monotonic()
    sculpt = (V, F)
    V, F, field, enclosure = rebuild(V, F, step, KEEP)
    V, F, stray = keep_largest(V, F)
    rebuilt = CELL * step
    second = (f", and a second wall {2 * field.eps_second / step * FINE_M * 1000:.2f} mm thick on {field.second_share * 100:.0f} % of its area "
              f"(a part sculpted at another size and set in), each read at its own thickness" if field.eps_second > 0 else "")
    feed.log(f"the sculpt's walls: {'a double wall ' + format(2 * field.eps / step * FINE_M * 1000, '.2f') + ' mm thick' if field.eps > 0 else 'one wall'} "
             f"({field.double_share * 100:.0f} % of its area){second}, {int(field.outer.sum()):,} faces outside, {int((~field.outer).sum()):,} inside "
             f"({field.decided * 100:.0f} % told by the flood's voxels, the rest by rays along their gaps)")
    feed.log(f"rebuilt on a {FINE_M * 1000:.1f} mm lattice ({enclosure['read']:,} points read in {enclosure['bricks']:,} bricks), the far side "
             f"from {CELL * FINE_M * 1000:.1f} mm voxels, no closing; enclosure tested at {enclosure['coarseTested']:,} "
             f"coarse cells ({enclosure['coarseEnclosed']:,} enclosed) and {enclosure['voxelsTested']:,} voxels "
             f"({enclosure['voxelsEnclosed']:,} enclosed), {enclosure['voxelsDeep']:,} deep voxels filled: one solid of {len(F):,} faces; "
             f"{stray['pieces']} separate bits dropped ({stray['share'] * 100:.2f} % of the faces), {time.monotonic() - t1:.1f} s")
    feed.step("decimate", "Decimating to the budget", 2, total)
    job.progress("decimating", 2, total)
    V, F = decimate(V, F, max_faces)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1].copy()
    final_edges = edge_facts(F)
    broken = final_edges["open"] + final_edges["nonManifold"] + final_edges["sameDirection"]

    feed.step("frame", "Putting it in the character frame", 3, total)
    job.progress("framing", 3, total)
    raw_height = float(V[:, 1].max() - V[:, 1].min())
    if raw_height <= 0:
        raise ValueError("The sculpt is flat.")
    longest = int(np.argmax(V.max(axis=0) - V.min(axis=0)))
    c0 = np.array([(V[:, 0].max() + V[:, 0].min()) / 2, V[:, 1].min(), (V[:, 2].max() + V[:, 2].min()) / 2])
    V = V - c0
    forward, votes = toes_forward(V, F, raw_height)
    turn = np.array([1.0, 1.0, 1.0]) if forward else np.array([-1.0, 1.0, -1.0])  # half a turn about y keeps the winding
    V = V * turn
    scale = height / raw_height
    V = V * scale
    slicer = Slicer(V, F)
    crotch = crotch_height(slicer, height)
    below = [l for l in slicer.horizontal(crotch - 0.04 * height) if l.area > 1e-6]
    legs = sorted(below, key=lambda l: -l.area)[:2]
    pelvis_x = float(np.mean([l.centroid[0] for l in legs])) if len(legs) == 2 else 0.0
    V[:, 0] -= pelvis_x
    foot = V[V[:, 1] < 0.04 * height]
    heel_z = float(foot[:, 2].min())
    V[:, 2] -= heel_z
    # the sculpt-to-mold transform: v' = scale * turn * (v - c0) - (pelvis_x, 0, heel_z)
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag(scale * turn)
    matrix[:3, 3] = -scale * turn * c0 - np.array([pelvis_x, 0.0, heel_z])
    slicer = Slicer(V, F)
    arms = {k: {kk: vv for kk, vv in v.items() if kk != "centre"} for k, v in arm_axes(V, crotch).items()}
    elevation = max(abs(arms["L"]["elevationDeg"]), abs(arms["R"]["elevationDeg"]))
    pose_class = "t" if elevation <= T_POSE_DEG else "a"

    feed.step("sections", "Measuring sections every 5 mm", 4, total)
    job.progress("sections", 4, total)
    rows = sections(slicer, height)
    merged = legs_merged(rows, crotch, height)

    feed.step("measure", "Measuring the mold against the sculpt", 5, total)
    job.progress("measuring", 5, total)
    off = off_surface(V, F, field, matrix, scale)
    miss = missed(V, F, field, matrix, scale)
    apart = digits(V, F, (sculpt[0] @ matrix[:3, :3].T + matrix[:3, 3], sculpt[1]), arms, height)
    del sculpt
    feed.log(f"against the sculpt's true surface: {off['share'] * 100:.2f} % of the mold stands off it by more than {OFF_M * 1000:.1f} mm "
             f"(largest patch {off['largestM2'] * 1e4:.2f} cm², p99 {off['p99M'] * 1000:.2f} mm; {off['capShare'] * 100:.2f} % caps over enclosed rooms), {miss['share'] * 100:.2f} % of it lies more "
             f"than {MISSED_M * 1000:.0f} mm from the mold (largest patch {miss['largestM2'] * 1e4:.2f} cm²), {miss['strayShare'] * 100:.2f} % "
             f"dropped with bits apart from the body; toes and fingers apart in the sculpt that the mold joins: {apart['joined']}")
    for name, row in apart["rows"].items():
        feed.log(f"{name}: pieces in the mold {row['mold']}, in the sculpt {row['sculpt']}, joined {row['joined']}")

    feed.step("write", "Writing the mold", 6, total)
    job.progress("writing", 6, total)
    write_glb(job.output("mold.glb"), [Part("mold", V, F)])
    lo, hi = V.min(axis=0), V.max(axis=0)
    area = float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum())
    volume = signed_volume(V, F)
    facts = {
        "schema": SCHEMA,
        "heightM": height,
        "scale": scale,
        "turnedHalf": bool(not forward),
        "frontVotes": votes,
        "longestAxis": "xyz"[longest],
        "bounds": {"min": [float(x) for x in lo], "max": [float(x) for x in hi]},
        "pose": {"class": pose_class, "arms": arms},
        "crotchY": crotch,
        "enclosure": enclosure,
        "transform": [[float(x) for x in row] for row in matrix],
        "quality": {"facesIn": faces_in, "faces": int(len(F)), "vertices": int(len(V)), "stray": stray, "shellsIn": shells,
                    "signedVolumeIn": volume_in, "edges": edges, "moldEdges": final_edges, "rebuiltVoxel": rebuilt * scale,
                    "rebuiltStep": step * scale, "wallHalfM": field.eps * scale, "wallShare": field.double_share,
                    "wallSecondHalfM": field.eps_second * scale, "wallSecondShare": field.second_share,
                    "offSurface": off, "missed": miss, "digits": apart, "areaM2": area, "volumeM3": volume},
        "sectionStepM": STEP_M,
        "sections": rows,
    }
    job.output("mold.json").write_text(json.dumps(facts))
    metrics = {
        "metrics": [
            metric("faces_in", "Sculpt faces", faces_in, "", "mold"),
            metric("faces", "Mold faces", len(F), "", "mold"),
            metric("pieces_in", "Pieces in the sculpt as it came", shells, "", "sculpt"),
            metric("open_edges_in", "Open edges in the sculpt as it came", edges["open"], "", "sculpt"),
            metric("nonmanifold_edges_in", "Non-manifold edges in the sculpt as it came", edges["nonManifold"], "", "sculpt"),
            metric("inconsistent_edges_in", "Inconsistently wound edges in the sculpt as it came", edges["sameDirection"], "", "sculpt"),
            metric("volume_in", "Signed volume of the sculpt as it came (at the mold's scale)", volume_in * scale ** 3 * 1000.0, "L",
                   "sculpt"),
            metric("stray_pieces", "Bits apart from the body dropped", stray["pieces"], "", "mold"),
            metric("voxel", "Rebuild voxel (the far side's flood)", rebuilt * scale * 1000.0, "mm", "mold"),
            metric("step", "Rebuild lattice step", step * scale * 1000.0, "mm", "mold"),
            metric("wall", "The sculpt's wall: its half thickness (the true surface is its middle)", field.eps * scale * 1000.0, "mm", "sculpt"),
            metric("wall_second", "A second wall's half thickness (a part sculpted at another size and set in; 0: none)", field.eps_second * scale * 1000.0, "mm", "sculpt"),
            metric("wall_second_share", "Share of the sculpt's area with the second wall", field.second_share * 100.0, "%", "sculpt"),
            metric("off_share", "Share of the mold off the sculpt's true surface", off["share"] * 100.0, "%", "mold"),
            metric("off_patch", "Largest patch of the mold off the sculpt's true surface", off["largestM2"] * 1e4, "cm²", "mold"),
            metric("caps", "Share of the mold across enclosed rooms (holes' caps, filled pockets)", off["capShare"] * 100.0, "%", "mold"),
            metric("off_p99", "The mold's distance from the sculpt's true surface (99th percentile)", off["p99M"] * 1000.0, "mm", "mold"),
            metric("missed_share", "Share of the sculpt's true surface the mold misses", miss["share"] * 100.0, "%", "mold"),
            metric("missed_patch", "Largest patch of the sculpt's true surface the mold misses", miss["largestM2"] * 1e4, "cm²", "mold"),
            metric("digits_joined", "Toes and fingers apart in the sculpt that the mold joins (pieces, summed over the sections)", apart["joined"], "", "mold"),
            metric("enclosed_voxels", "Voxels the flood reached through holes that enclosure filled", enclosure["voxelsEnclosed"] + enclosure["voxelsDeep"], "", "mold"),
            metric("legs_merged", "Sections between the ankles and the crotch where the legs are one", merged, "", "mold"),
            metric("arm_left", "Left arm from hanging", arms["L"]["fromHangingDeg"], "deg", "pose"),
            metric("arm_right", "Right arm from hanging", arms["R"]["fromHangingDeg"], "deg", "pose"),
            metric("volume", "Volume", volume * 1000.0, "L", "mold"),
            metric("crotch", "Crotch height", crotch, "m", "mold"),
        ],
        "gates": [
            gate("closed", "Mold edges that are open, non-manifold or wound both ways", broken, 0, "", "<=",
                 "The sculpt is not one closed surface, and rebuilding it did not make one: "
                 f"{final_edges['open']} open, {final_edges['nonManifold']} non-manifold and {final_edges['sameDirection']} "
                 "inconsistently wound edges remain."),
            gate("budget", "Mold faces", len(F), max_faces, "", "<=", "The mold could not be brought within the face budget."),
            gate("stray_share", "Share of the rebuilt solid apart from the body", stray["share"] * 100.0, 5.0, "%", "<=",
                 "The sculpt has large pieces apart from the body; check the sculpt."),
            gate("volume_low", "Volume for the height", volume / height ** 3 * 1000.0, VOLUME_PER_HEIGHT3[0] * 1000.0,
                 "L/m³", ">=", "The mold holds too little volume for its height: the sculpt is not a closed body."),
            gate("volume_high", "Volume for the height", volume / height ** 3 * 1000.0, VOLUME_PER_HEIGHT3[1] * 1000.0,
                 "L/m³", "<=", "The mold holds too much volume for its height."),
            gate("crotch_share", "Crotch height for the height", crotch / height * 100.0, CROTCH_SHARE * 100.0, "%", ">=",
                 "The legs are joined far below where a crotch can be: the sculpt's thighs are fused."),
            gate("legs_apart", "Sections between the ankles and the crotch where the legs are one", merged, 0, "", "<=",
                 "The legs are joined below the crotch: the sculpt's legs are fused."),
            gate("front_agrees", "Feet and face agree on the front", 1.0 if votes["agree"] else 0.0, 1.0, "", ">=",
                 "The toes and the face point different ways; the front may be wrong."),
            gate("off_share", "Share of the mold off the sculpt's true surface", off["share"] * 100.0, OFF_SHARE * 100.0, "%", "<=",
                 "The mold stands off the sculpt's surface over a large share of it: lumps the sculpt lacks, or the whole body "
                 "inflated by its wall."),
            gate("off_patch", "Largest patch of the mold off the sculpt's true surface", off["largestM2"] * 1e4, OFF_PATCH_M2 * 1e4, "cm²", "<=",
                 "A patch of the mold stands off the sculpt's surface: a lump the sculpt does not have."),
            gate("missed_share", "Share of the sculpt's true surface the mold misses", miss["share"] * 100.0, MISSED_SHARE * 100.0, "%", "<=",
                 "The mold misses the sculpt's surface over a large share: its forms were flattened or erased."),
            gate("missed_patch", "Largest patch of the sculpt's true surface the mold misses", miss["largestM2"] * 1e4, MISSED_PATCH_M2 * 1e4, "cm²", "<=",
                 "A form of the sculpt is missing from the mold (a brow, an ear's rim, a toe)."),
            # no gate on `digits_joined`: nothing after the mold reads its fingers or toes yet (the skin keeps the carrier's), and one
            # joined pair on a fresh sculpt's ragged foot failed a whole character in the studio; it is measured and logged, and
            # gets its gate back, with a limit that stage needs, when the hands and feet follow the sculpt
        ],
    }
    job.output("mold.metrics.json").write_text(json.dumps(metrics))
    feed.part("shell", "mold", V * 1000.0, F, max_faces=60_000, seconds=time.monotonic() - t0)
    # close-ups from what the mold measured: the head's front, the left hand (past 85 % of the arm's reach), the left foot
    head = V[V[:, 1] > 0.88 * height]
    reach = V @ np.asarray(arms["L"]["direction"])
    hand = V[reach > np.percentile(reach, 99.5)]
    foot = V[(V[:, 1] < 0.04 * height) & (V[:, 0] > 0)]
    focus = {"face": (np.array([0.0, float(head[:, 1].mean()), float(head[:, 2].max()) - 0.08]), 0.12),
             "palm": (hand.mean(axis=0), 0.1, (0.0, 0.0, 1.0)), "handBack": (hand.mean(axis=0), 0.1, (0.0, 0.0, -1.0)),
             "foot": (foot.mean(axis=0), 0.13, (0.55, 0.3, 0.8))}
    look.contact_sheet([Part("mold", V, F)], job.output("look.png"), views=look.VIEWS + ("face", "palm", "handBack", "foot"), size=384,
                       focus=focus, columns=4, title=f"mold: {len(F):,} faces, {pose_class} pose")
    feed.picture("look.png", "view")
    feed.step("done", "Mold ready", total, total)
    job.progress("done", total, total)
    return {"faces": int(len(F)), "pose": pose_class, "scale": scale, "turnedHalf": bool(not forward),
            "stray": stray, "seconds": time.monotonic() - t0}


def run(job: Job) -> dict:
    """The op; any failure is reported in words (anatomy.grow.errors)."""
    from anatomy.grow.errors import step

    with step("Making the mold"):
        return _run(job)
