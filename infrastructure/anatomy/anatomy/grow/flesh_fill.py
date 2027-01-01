"""Muscle grown to fill the skin, fat as what is left, and the measures that check it (pure numpy/scipy, millimetres).

- `Grid`: a voxel lattice over the skin's box; `inside(V, F)` marks the cells inside a closed mesh by the parity of its
  crossings along each column (one ray per column, every hit listed).
- `fat_prior(...)`: the fat thickness the skin is laid on, per skin vertex, from a table by region scaled by the body-fat dial
  (FAT_MM at bodyFat 0.5; `FAT_LOW` of it at 0 and `FAT_HIGH` at 1), raised over the breasts by how far each breast vertex stands
  out of the chest wall the breast's rim spans (a harmonic fill of the region from its rim), smoothed on the mesh.
- `grow(...)`: the muscle's room is every cell inside the skin farther from it than the fat prior of its nearest skin vertex,
  outside every bone and outside the thoracic cavity (the ribs' hull, slice by slice). Each cell of the room takes the muscle of
  its nearest fibre surface (a fibre point's distance less its radius: a power diagram of the routed tubes, as
  `anatomy.plan.packing` does with tubes) when that surface is within the reach the muscle dial gives (less near a tendon); a
  cell no fibre reaches is fat. A cell records the fibre point's arc fraction, so a cell beyond its fibre's belly is tendon.
- `surfaces(...)`: each muscle's cells as a smooth closed surface (the mask blurred, marching cubes a little inside the half
  level so neighbours keep a groove and never cross), and the union of muscle and bone cells as the fat's inner boundary.
- `Surface`: a closed surface's signed distance, and points less than `cover` inside it moved in along its normal to `cover`
  (the count is reported).
- `thickness(...)`: each skin vertex's distance to a mesh (the fat's inner boundary and the tissue under it).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

FAT_MM = {  # fat thickness under the skin at bodyFat 0.5 (adult means, rounded; spec/soft-tissue.md ranges)
    "torso": 14.0, "breast": 16.0, "neck": 6.0, "head": 2.5, "face": 3.0, "scalp": 2.5, "ear": 1.0, "lips": 2.0,
    "arm": 8.0, "hand": 2.5, "fingers": 1.5, "leg": 12.0, "foot": 4.0, "toes": 2.0, "armpit": 6.0, "crotch": 8.0,
}
FAT_LOW, FAT_HIGH = 0.35, 1.9  # share of FAT_MM at bodyFat 0 and at 1
SMOOTH_ROUNDS = 12
SEED_SHARE = (0.45, 1.0)  # the fibres' radius share that seeds at muscle 0 and at 1
REACH_MM = (10.0, 60.0)  # how far beyond its fibre a muscle grows at muscle 0 and at 1
TENDON_REACH = 0.25  # the share of the reach past a fibre's belly
SIDE_BIAS_MM = 1.5
NEAR_MM = 4.0  # how far a point short of its cover looks for a deeper place
EYE_CLEAR_MM = 1.0  # room around an eyeball nothing else takes
CLEAR_ROUNDS = 12
CLEAR_REACH_MM = 3.0  # a skin point too close moves the mesh's vertices this far beyond the cover (about one cell)
ISO = 0.56  # a muscle's surface level on its blurred mask (above a half: a groove between neighbours)
BLUR = 0.85  # voxels
DEN_MIN = 0.5  # the least the room's own blur divides a muscle's by (`mesh_mask`): its edge against the room's edge


@dataclass
class Grid:
    lo: np.ndarray  # (3,) the first cell centre, mm
    h: float
    shape: tuple[int, int, int]

    @staticmethod
    def around(V: np.ndarray, h: float, pad: float = 6.0, mirror: bool = False) -> "Grid":
        """A lattice over V's box; with `mirror` its cells pair across x = 0 (the centres at ±h/2, ±3h/2, …), so a body alike
        on both sides is sampled alike on both."""
        lo = V.min(axis=0) - pad
        hi = V.max(axis=0) + pad
        shape = [int(np.ceil((hi[i] - lo[i]) / h)) + 1 for i in range(3)]
        if mirror:
            half = int(np.ceil(max(-lo[0], hi[0], 0.0) / h + 0.5))
            lo[0], shape[0] = -(half - 0.5) * h, 2 * half
        return Grid(lo.astype(np.float64), float(h), tuple(shape))  # type: ignore[arg-type]

    def centres(self, idx: np.ndarray) -> np.ndarray:
        return self.lo + np.asarray(idx, np.float64) * self.h

    def index(self, P: np.ndarray) -> np.ndarray:
        return np.rint((np.asarray(P, np.float64) - self.lo) / self.h).astype(np.int64)


def inside(grid: Grid, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Boolean (shape) of the cells inside the closed mesh (V, F) by crossing parity along +y."""
    import open3d as o3d

    nx, ny, nz = grid.shape
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    ix, iz = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    # a tiny irrational offset keeps the rays off edges and vertices
    x = grid.lo[0] + ix.reshape(-1) * grid.h + 1.3e-3 * grid.h
    z = grid.lo[2] + iz.reshape(-1) * grid.h + 2.1e-3 * grid.h
    y0 = grid.lo[1] - grid.h
    rays = np.zeros((len(x), 6), np.float32)
    rays[:, 0], rays[:, 1], rays[:, 2], rays[:, 4] = x, y0, z, 1.0
    hits = scene.list_intersections(o3d.core.Tensor(rays))
    split = hits["ray_splits"].numpy().astype(np.int64)
    t = hits["t_hit"].numpy().astype(np.float64)
    ray = np.repeat(np.arange(len(x)), np.diff(split))
    toggles = np.zeros((len(x), ny + 1), np.int32)
    j = np.clip(np.ceil((y0 + t - grid.lo[1]) / grid.h).astype(np.int64), 0, ny)
    np.add.at(toggles, (ray, j), 1)
    parity = (np.cumsum(toggles, axis=1)[:, :ny] % 2).astype(bool)
    return parity.reshape(nx, nz, ny).transpose(0, 2, 1)


def mark(grid: Grid, target: np.ndarray, V: np.ndarray, F: np.ndarray) -> None:
    """Sets the cells inside the closed mesh (V, F) in `target` (shape), working on the mesh's own box of the lattice."""
    if not len(F):
        return
    i0 = np.maximum(np.floor((V.min(axis=0) - grid.lo) / grid.h).astype(np.int64) - 1, 0)
    i1 = np.minimum(np.ceil((V.max(axis=0) - grid.lo) / grid.h).astype(np.int64) + 2, np.array(grid.shape))
    if np.any(i1 <= i0):
        return
    sub = Grid(grid.lo + i0 * grid.h, grid.h, tuple(int(x) for x in i1 - i0))  # type: ignore[arg-type]
    target[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] |= inside(sub, V, F)


def _adjacency(n: int, F: np.ndarray):
    from scipy.sparse import coo_matrix

    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def smooth_on(F: np.ndarray, values: np.ndarray, rounds: int, keep: np.ndarray | None = None) -> np.ndarray:
    """Values averaged with their neighbours `rounds` times (vertices in `keep` held)."""
    n = len(values)
    A = _adjacency(n, F)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    v = values.astype(np.float64).copy()
    for _ in range(rounds):
        nv = 0.5 * v + 0.5 * (A @ v) / deg
        if keep is not None:
            nv[keep] = v[keep]
        v = nv
    return v


def harmonic_fill(V: np.ndarray, F: np.ndarray, region: np.ndarray) -> np.ndarray:
    """The vertices with `region` replaced by the harmonic surface its rim spans (the rim held)."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    out = np.asarray(V, np.float64).copy()
    if len(region) < 3:
        return out
    A = _adjacency(len(V), F)
    inner = np.zeros(len(V), bool)
    inner[region] = True
    rim = np.unique(A[region].indices)
    rim = rim[~inner[rim]]
    if not len(rim):
        return out
    idx = np.concatenate([region, rim])
    sub = A[idx][:, idx].tocsr()
    L = (diags(np.asarray(sub.sum(axis=1)).ravel()) - sub).tocsr()
    n = len(region)
    Lii, Lib = L[:n, :n].tocsc(), L[:n, n:]
    for k in range(3):
        out[region, k] = spsolve(Lii, -Lib @ out[rim, k])
    return out


def breast_excess(V: np.ndarray, F: np.ndarray, region: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Per vertex of `region`, how far it stands out (along its normal) of the harmonic surface its rim spans (0 elsewhere)."""
    out = np.zeros(len(V))
    if len(region) < 8:
        return out
    flat = harmonic_fill(V, F, region)
    out[region] = np.maximum(0.0, np.einsum("ij,ij->i", V[region] - flat[region], normals[region]))
    return out


def closed(V: np.ndarray, F: np.ndarray, regions: dict[str, np.ndarray], pockets=("mouth", "eye_socket_l", "eye_socket_r")) -> np.ndarray:
    """The skin with its pockets (the mouth, the eye sockets) closed by membranes across their openings: the body's volume as
    the flesh fills it."""
    out = np.asarray(V, np.float64)
    for name in pockets:
        r = regions.get(name)
        if r is not None and len(r):
            out = harmonic_fill(out, F, r)
    return out


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def region_of(n: int, regions: dict[str, np.ndarray]) -> np.ndarray:
    """Each vertex's fat region name (later entries of the order win)."""
    name = np.full(n, "torso", dtype=object)
    order = ("torso", "neck", "head", "scalp", "face", "lips", "arm", "hand", "fingers", "leg", "foot", "toes", "armpit",
             "crotch", "breast", "ear")
    for key in order:
        for r, ids in regions.items():
            base = r[:-2] if r.endswith(("_l", "_r")) else r
            if base == key:
                name[ids] = key
    return name


def fat_share(body_fat: float) -> float:
    """FAT_MM's multiplier: FAT_LOW at 0, 1 at 0.5, FAT_HIGH at 1, linear between."""
    b = min(max(float(body_fat), 0.0), 1.0)
    return FAT_LOW + (1.0 - FAT_LOW) * b / 0.5 if b < 0.5 else 1.0 + (FAT_HIGH - 1.0) * (b - 0.5) / 0.5


def fat_prior(V: np.ndarray, F: np.ndarray, regions: dict[str, np.ndarray], body_fat: float) -> np.ndarray:
    """Fat thickness (mm) per vertex for the body-fat dial (0–1)."""
    share = fat_share(body_fat)
    names = region_of(len(V), regions)
    base = np.array([FAT_MM[str(k)] for k in names]) * share
    normals = vertex_normals(V, F)
    for side in ("l", "r"):
        r = regions.get(f"breast_{side}")
        if r is not None:
            base += breast_excess(V, F, r, normals)
    skin = regions.get("skin")
    out = smooth_on(F, base, SMOOTH_ROUNDS)
    if skin is not None:
        mask = np.zeros(len(V), bool)
        mask[skin] = True
        out[~mask] = 0.0
    return out


def thoracic_cavity(ribs: np.ndarray) -> np.ndarray:
    """The cells inside the ribs' hull, slice by slice along y (the ribs excluded)."""
    from scipy.spatial import ConvexHull, Delaunay

    out = np.zeros_like(ribs)
    for j in range(ribs.shape[1]):
        pts = np.argwhere(ribs[:, j, :])
        if len(pts) < 8 or np.ptp(pts[:, 0]) < 3 or np.ptp(pts[:, 1]) < 3:
            continue
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        gx, gz = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        q = np.stack([gx.ravel(), gz.ravel()], axis=1)
        tri = Delaunay(pts[hull.vertices])
        inn = tri.find_simplex(q) >= 0
        out[q[inn, 0], j, q[inn, 1]] = True
    # the hull's outer shell is where the ribs and the muscles between them are: keep the cavity a little inside it
    out = ndimage.binary_erosion(out, iterations=2)
    return out & ~ribs


@dataclass
class Fibres:
    points: np.ndarray  # (K, 3) mm, in the character
    radius: np.ndarray  # (K,) mm (the mean of the section's two radii, scaled)
    muscle: np.ndarray  # (K,) int
    s: np.ndarray       # (K,) arc fraction along its fibre
    belly: np.ndarray   # (K,) bool, inside its fibre's belly span
    fibre: np.ndarray   # (K,) int, which fibre (consecutive points of one fibre are joined)


def densify(fib: Fibres, step: float) -> Fibres:
    """Fibre samples no farther than `step` apart (linear between consecutive points of the same fibre)."""
    P, r, m, s, b, f = fib.points, fib.radius, fib.muscle, fib.s, fib.belly, fib.fibre
    seg = np.linalg.norm(P[1:] - P[:-1], axis=1)
    same = f[1:] == f[:-1]
    n = np.maximum(np.where(same, np.ceil(seg / step).astype(np.int64), 1), 1)
    out = [[P[:1]], [r[:1]], [m[:1]], [s[:1]], [b[:1]], [f[:1]]]
    for k in np.unique(n):
        rows = np.nonzero(n == k)[0]
        if k == 1:
            for o, a in zip(out, (P, r, m, s, b, f)):
                o.append(a[rows + 1])
            continue
        t = (np.arange(1, k + 1) / k)[None, :]
        out[0].append((P[rows, None] * (1 - t[..., None]) + P[rows + 1, None] * t[..., None]).reshape(-1, 3))
        out[1].append((r[rows, None] * (1 - t) + r[rows + 1, None] * t).ravel())
        out[2].append(np.repeat(m[rows + 1], k))
        out[3].append((s[rows, None] * (1 - t) + s[rows + 1, None] * t).ravel())
        out[4].append(np.where(t < 0.5, b[rows, None], b[rows + 1, None]).ravel())
        out[5].append(np.repeat(f[rows + 1], k))
    return Fibres(*(np.concatenate(o) for o in out))


def grow(grid: Grid, room: np.ndarray, fib: Fibres, muscle: float, side: np.ndarray | None = None, midline: float = 0.0,
         chunk: int = 400_000, only: np.ndarray | None = None, reach_all: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Labels (shape, int32: -1 none, else the fibre's muscle) and a tendon mask over the room's cells. `side` (per muscle: +1
    left, -1 right, 0 midline) makes a cell on one side of x = `midline` prefer that side's muscle by SIDE_BIAS_MM, so a
    pair meeting on the midline splits there whatever the order. `only` (a mask) limits the cells taken and `reach_all` gives every
    fibre, belly and tendon, that reach: the second pass that covers a bone's cells (`flesh.COVER_*`)."""
    seed_share = SEED_SHARE[0] + (SEED_SHARE[1] - SEED_SHARE[0]) * float(muscle)
    reach = REACH_MM[0] + (REACH_MM[1] - REACH_MM[0]) * float(muscle) if reach_all is None else float(reach_all)
    fib = densify(fib, 0.75 * grid.h)
    tree = cKDTree(fib.points)
    cells = np.argwhere(room if only is None else room & only)
    labels = np.full(room.shape, -1, np.int32)
    tendon = np.zeros(room.shape, bool)
    r = fib.radius * seed_share
    allow = np.where(fib.belly | (reach_all is not None), reach, TENDON_REACH * reach)
    rmax = float(r.max()) if len(r) else 0.0
    k = 12
    for c0 in range(0, len(cells), chunk):
        c = cells[c0:c0 + chunk]
        P = grid.centres(c)
        d, i = tree.query(P, k=k, distance_upper_bound=rmax + reach)
        valid = np.isfinite(d)
        i = np.where(valid, i, 0)
        surf = np.where(valid, d - r[i], np.inf)
        ok = surf <= allow[i]
        if side is not None:
            mine = np.sign(P[:, 0] - midline)[:, None]
            surf = surf + SIDE_BIAS_MM * (side[fib.muscle[i]] * mine < 0)
        surf = np.where(ok, surf, np.inf)
        best = np.argmin(surf, axis=1)
        rows = np.arange(len(c))
        hit = np.isfinite(surf[rows, best])
        j = i[rows, best]
        cc = c[hit]
        labels[cc[:, 0], cc[:, 1], cc[:, 2]] = fib.muscle[j[hit]]
        tendon[cc[:, 0], cc[:, 1], cc[:, 2]] = ~fib.belly[j[hit]]
    return labels, tendon


def alike(labels: np.ndarray, tendon: np.ndarray, twin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two sides of a body alike: the labels of the cells at x > 0 (the left, the plan's authoring side) mirrored onto the cells at
    x < 0 as the twin muscle (`twin`: per muscle, its other side's index, itself on the midline). The grid must pair its cells across
    x = 0 (`Grid.around(mirror=True)`)."""
    n = labels.shape[0]
    mirrored = labels[::-1]
    swapped = np.where(mirrored >= 0, twin[np.maximum(mirrored, 0)], -1).astype(labels.dtype)
    out, ten = labels.copy(), tendon.copy()
    out[: n // 2] = swapped[: n // 2]
    ten[: n // 2] = tendon[::-1][: n // 2]
    return out, ten


def mesh_mask(grid: Grid, mask: np.ndarray, iso: float = ISO, blur: float = BLUR,
              room: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A boolean mask's blurred level set as a closed mesh (mm), cropped to its box. With `room` (the cells the mask may take) the
    blur is normalised by the room's own blur (floored at DEN_MIN): where the room is a layer a cell or two thick between skin and
    bone, a muscle filling it keeps the level it would have in a thick room, so a thin muscle is never blurred away."""
    from skimage.measure import marching_cubes

    idx = np.argwhere(mask)
    if not len(idx):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    pad = 3
    lo = np.maximum(idx.min(axis=0) - pad, 0)
    hi = idx.max(axis=0) + pad + 1
    sub = np.zeros(tuple(int(x) for x in hi - lo), np.float32)
    inner = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sub[:inner.shape[0], :inner.shape[1], :inner.shape[2]] = inner
    f = ndimage.gaussian_filter(sub, blur) if blur > 0 else sub
    if room is not None and blur > 0:
        r = np.zeros_like(sub)
        inner_r = room[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        r[:inner_r.shape[0], :inner_r.shape[1], :inner_r.shape[2]] = inner_r
        f = f / np.maximum(ndimage.gaussian_filter(r, blur), DEN_MIN)
    if f.max() <= iso:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    V, F, _, _ = marching_cubes(f, iso)
    V = grid.lo + (V + lo) * grid.h
    return V, F[:, ::-1].astype(np.int64)  # outward


class Surface:
    """A closed surface (mm) asked many times: signed distance (negative inside, by Open3D's crossing parity) and moving points
    inside it."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        import open3d as o3d

        self.V = np.asarray(V, np.float64)
        self.F = np.asarray(F, np.int64)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(self.V, np.float32)),
                                 o3d.core.Tensor(np.ascontiguousarray(self.F, np.uint32)))
        a, b, c = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        self.sign = 1.0 if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() >= 0 else -1.0  # +1: faces wound outward

    def sd(self, P: np.ndarray) -> np.ndarray:
        import open3d as o3d

        if not len(P):
            return np.zeros(0)
        return self.scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(P, np.float32))).numpy().astype(np.float64)

    def closest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest surface points and the outward unit normals of their faces."""
        import open3d as o3d

        q = self.scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(P, np.float32)))
        cp = q["points"].numpy().astype(np.float64)
        tri = q["primitive_ids"].numpy().astype(np.int64)
        n = np.cross(self.V[self.F[tri, 1]] - self.V[self.F[tri, 0]], self.V[self.F[tri, 2]] - self.V[self.F[tri, 0]])
        n *= self.sign / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return cp, n

    def deepest(self, P: np.ndarray, reach: float = 12.0, step: float = 0.5) -> np.ndarray:
        """Each point moved to the deepest point (least signed distance) on the inward normal of its closest face, within
        `reach` mm: the middle of a part thinner than twice the cover (a slim finger, a toe)."""
        if not len(P):
            return P
        cp, n = self.closest(P)
        ts = np.arange(0.0, reach + 1e-9, step)
        Q = cp[:, None, :] - n[:, None, :] * ts[None, :, None]
        sd = self.sd(Q.reshape(-1, 3)).reshape(len(P), len(ts))
        best = np.argmin(sd, axis=1)
        return Q[np.arange(len(P)), best]

    def deepest_near(self, P: np.ndarray, radius: float = NEAR_MM, step: float = 0.75) -> np.ndarray:
        """Each point moved to the deepest lattice point within `radius` mm of it (itself included): where its depth there is
        under the cover, the part is thinner than twice the cover at that spot."""
        if not len(P):
            return P
        r = np.arange(-radius, radius + 1e-9, step)
        off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        off = off[np.linalg.norm(off, axis=1) <= radius + 1e-9]
        Q = P[:, None, :] + off[None]
        sd = self.sd(Q.reshape(-1, 3)).reshape(len(P), len(off))
        return Q[np.arange(len(P)), np.argmin(sd, axis=1)]

    def toward(self, P: np.ndarray, targets: np.ndarray, samples: int = 24) -> np.ndarray:
        """Each point moved to the deepest of `samples` points on its way to its target (the target included): for a point a
        normal cannot bring in (a part thinner than its cover, faces crossing)."""
        if not len(P):
            return P
        t = np.linspace(0.0, 1.0, samples)
        Q = P[:, None, :] + (targets - P)[:, None, :] * t[None, :, None]
        sd = self.sd(Q.reshape(-1, 3)).reshape(len(P), samples)
        return Q[np.arange(len(P)), np.argmin(sd, axis=1)]

    def push(self, P: np.ndarray, cover: float, rounds: int = 6) -> tuple[np.ndarray, int]:
        """Points less than `cover` (mm) inside moved in along the closest face's inward normal to `cover`, and where the part
        is thinner than twice the cover, to its middle (`deepest`); (points, how many moved)."""
        out = np.asarray(P, np.float64).copy()
        moved = np.zeros(len(out), bool)
        for _ in range(rounds):
            bad = np.nonzero(self.sd(out) > -cover + 1e-3)[0]
            if not len(bad):
                break
            cp, n = self.closest(out[bad])
            out[bad] = cp - n * (cover + 0.05)
            moved[bad] = True
        bad = np.nonzero(self.sd(out) > -cover + 1e-3)[0]
        if len(bad):  # thinner than twice the cover there: to the middle
            out[bad] = self.deepest(out[bad])
        return out, int(moved.sum())


def keep_clear(V: np.ndarray, F: np.ndarray, skin: "Surface", clear: "Clearance", cover: float,
               cycles: int = 3) -> tuple[np.ndarray, int]:
    """Push (`Surface.push`) and clearance (`Clearance.apply`) in turn until neither moves anything: each can undo a little
    of the other in a tight spot; (vertices, how many moved). `cover` is the depth both hold the mesh to (a bone's least tissue
    may be more than the clearance's own cover)."""
    moved = np.zeros(len(V), bool)
    for _ in range(cycles):
        before = np.asarray(V, np.float64).copy()
        V, a = skin.push(V, cover)
        V, b = clear.apply(V, F, cover=cover)
        moved |= np.any(np.abs(V - before) > 1e-9, axis=1)
        if a == 0 and b == 0:
            break
    return V, int(moved.sum())  # the clearance is the last word: what the fat's measure reads


class Clearance:
    """Keeps a tissue mesh at least `cover` mm from every skin point and out of every sphere (the eyeballs, plus EYE_CLEAR_MM):
    a skin point closer than the cover to the mesh (to any of its triangles, not only its vertices: a crease of the skin can
    reach between them) presses the mesh's vertices near it in along its inward normal until they lie the cover below it, a
    little deeper and wider each round; a vertex inside a sphere moves out to its surface first, so the skin has the last
    word; a press that would bring a vertex short of the cover (through a thin part to its other side) is not made. Counted."""

    def __init__(self, points: np.ndarray, spheres: list[tuple[np.ndarray, float]], cover: float,
                 inward: np.ndarray | None = None, surface: "Surface | None" = None):
        self.surface = surface  # given: a press that would leave a vertex short of the cover on the far side is not made
        self.points = np.asarray(points, np.float64)
        self.inward = None if inward is None else np.asarray(inward, np.float64)  # unit inward normal per point
        self.tree = cKDTree(self.points)
        self.eyes = [(np.asarray(c, np.float64), float(r)) for c, r in spheres]
        self.spheres = [(c, r + EYE_CLEAR_MM) for c, r in self.eyes]
        self.cover = float(cover)

    def out_of_spheres(self, V: np.ndarray) -> tuple[np.ndarray, int]:
        """Vertices inside a sphere moved out to its surface, nothing else; (vertices, how many moved)."""
        V = np.asarray(V, np.float64).copy()
        moved = np.zeros(len(V), bool)
        for c, r in self.spheres:
            d = V - c
            n = np.linalg.norm(d, axis=1)
            k = n < r
            V[k] = c + d[k] / np.maximum(n[k, None], 1e-9) * r
            moved |= k
        return V, int(moved.sum())

    def apply(self, V: np.ndarray, F: np.ndarray, rounds: int = CLEAR_ROUNDS, cover: float | None = None) -> tuple[np.ndarray, int]:
        """`cover` (default the clearance's own) is how far under every skin point the mesh is held; the press that would bring
        a vertex short of the clearance's own cover on the far side of a thin part is never made."""
        import open3d as o3d

        need = self.cover if cover is None else max(float(cover), self.cover)
        V = np.asarray(V, np.float64).copy()
        moved = np.zeros(len(V), bool)
        if not len(F):
            return V, 0
        for rnd in range(rounds):
            busy = False
            for c, r in self.spheres:
                d = V - c
                n = np.linalg.norm(d, axis=1)
                k = n < r
                if k.any():
                    V[k] = c + d[k] / np.maximum(n[k, None], 1e-9) * r
                    moved |= k
                    busy = True
            lo, hi = V.min(axis=0) - need - CLEAR_REACH_MM, V.max(axis=0) + need + CLEAR_REACH_MM
            near = np.nonzero(np.all((self.points >= lo) & (self.points <= hi), axis=1))[0]
            if len(near):
                scene = o3d.t.geometry.RaycastingScene()
                scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
                                    o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
                d = scene.compute_distance(o3d.core.Tensor(np.ascontiguousarray(self.points[near], np.float32))).numpy()
                bad = near[d < need]
                if len(bad):
                    busy = True
                    target = need + 0.5 * (rnd + 1)
                    vt = cKDTree(V)
                    was = V.copy()
                    reach = target + CLEAR_REACH_MM + 0.5 * rnd  # a little wider each round
                    for j, idx in zip(bad, vt.query_ball_point(self.points[bad], reach)):
                        if not idx:
                            continue
                        idx = np.asarray(idx)
                        sp = self.points[j]
                        dv = V[idx] - sp
                        if self.inward is not None:  # in under the skin point
                            h = dv @ self.inward[j]
                            k = h < target
                            V[idx[k]] += np.outer(target - h[k], self.inward[j])
                        else:  # away from it
                            n = np.linalg.norm(dv, axis=1)
                            k = n < target
                            V[idx[k]] = sp + dv[k] / np.maximum(n[k, None], 1e-9) * target
                        moved[idx[k]] = True
                    if self.surface is not None:  # a thin part (a hand, a foot): no press through to the other side
                        changed = np.nonzero(np.any(V != was, axis=1))[0]
                        if len(changed):
                            back = changed[self.surface.sd(V[changed]) > -self.cover + 1e-3]
                            V[back] = was[back]
            if not busy:
                break
        return V, int(moved.sum())


def thickness(skinV: np.ndarray, innerV: np.ndarray, innerF: np.ndarray) -> np.ndarray:
    """Each skin vertex's distance (mm) to the fat's inner boundary."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(innerV, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(innerF, np.uint32)))
    return scene.compute_distance(o3d.core.Tensor(np.ascontiguousarray(skinV, np.float32))).numpy().astype(np.float64)


def mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    if not len(F):
        return 0.0
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def lr_difference(left: float, right: float) -> float:
    """|L − R| / mean, as a share (0 when both are 0)."""
    m = 0.5 * (left + right)
    return 0.0 if m <= 0 else abs(left - right) / m


def region_minimum(values: np.ndarray, names: np.ndarray, ids: np.ndarray | None = None) -> dict[str, float]:
    """The least value per region name over `ids` (all vertices when None)."""
    if ids is None:
        ids = np.arange(len(values))
    out: dict[str, float] = {}
    for k in np.unique(names[ids]):
        sel = ids[names[ids] == k]
        out[str(k)] = float(values[sel].min())
    return out

