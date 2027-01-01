"""The rig's arithmetic (docs/grow.md, Rig): joints at the fitted positions, four weights a vertex, poses as rotations, linear
blend skinning, and the skin split into glTF vertices.

Joints: the carrier's bones, parents first, each a rigid world matrix at the solved pose (`carrier.pose(fit).matrices`: the
bone's rotation and its head); the solved pose is the bind pose, so a joint's inverse bind matrix is its matrix inverted. A joint
may be moved (`heads`: the eyes' joints go to the eyeballs' centres) without changing its rotation.

Poses: a pose is one rotation `D_j` per joint about its head, in the character frame's axes as they are at the bind pose, applied
child after parent: joint j's world rotation becomes `G_j R_j` with `G_j = G_parent D_j` (G of the root's parent the identity),
so a delta reads as "turn this joint's subtree about this world axis" (an arm lowered about the front axis, a leg swung about
the side axis) whatever the bone's own frame. A joint's local glTF rotation is `R_parent^T D_j R_j`; its local translation is
fixed. Skinning matrix of joint j: `S_j = W_j B_j^-1` (W its posed world matrix, B its bind matrix).

Weights: the carrier's dense weights cut to the TOP largest a vertex and renormalised (glTF's JOINTS_0/WEIGHTS_0, all three.js
reads); `dense_error` measures what the cut costs in a pose against the dense weights.

The skin's glTF vertices are the distinct (vertex, UV) corners (`split`), so a UV seam keeps its own coordinates; every per-vertex
array follows through `source`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOP = 4  # influences a vertex keeps (glTF's first JOINTS/WEIGHTS set)


@dataclass(frozen=True)
class Joints:
    names: tuple[str, ...]
    parents: np.ndarray  # (B,) int, -1 for the root, parents before children
    bind: np.ndarray     # (B, 4, 4) world matrices at the bind pose (rigid)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(f"The rig has no joint {name!r}.") from None


def joints(names, parents, matrices: np.ndarray, heads: dict[str, np.ndarray] | None = None) -> Joints:
    """The joints from the posed carrier's bone matrices, their rotations made exactly orthonormal (polar decomposition) and the
    joints named in `heads` moved there."""
    m = np.array(matrices, np.float64, copy=True)
    u, _, vt = np.linalg.svd(m[:, :3, :3])
    r = u @ vt
    flip = np.linalg.det(r) < 0
    if flip.any():
        u[flip, :, -1] *= -1
        r = u @ vt
    m[:, :3, :3] = r
    m[:, 3] = [0.0, 0.0, 0.0, 1.0]
    names = tuple(str(n) for n in names)
    for name, head in (heads or {}).items():
        m[names.index(name), :3, 3] = np.asarray(head, np.float64)
    parents = np.asarray(parents, np.int64)
    if any(p >= j for j, p in enumerate(parents)):
        raise ValueError("The joints must be ordered parents first.")
    return Joints(names=names, parents=parents, bind=m)


def local_bind(j: Joints) -> np.ndarray:
    """Each joint's bind matrix relative to its parent's (B, 4, 4)."""
    out = j.bind.copy()
    for k, p in enumerate(j.parents):
        if p >= 0:
            out[k] = np.linalg.inv(j.bind[p]) @ j.bind[k]
    return out


def local_rotations(j: Joints, deltas: np.ndarray) -> np.ndarray:
    """Local rotations (..., B, 3, 3) of world-axis deltas (..., B, 3, 3): R_parent^T D_j R_j."""
    r = j.bind[:, :3, :3]
    parent = np.where(j.parents[:, None, None] >= 0, r[np.maximum(j.parents, 0)], np.eye(3))
    return np.einsum("bji,...bjk,bkl->...bil", parent, deltas, r)


def world(j: Joints, rotations: np.ndarray) -> np.ndarray:
    """Posed world matrices (..., B, 4, 4) from local rotations (..., B, 3, 3) and the fixed local translations."""
    lb = local_bind(j)
    lead = rotations.shape[:-3]
    local = np.broadcast_to(np.eye(4), lead + (len(j.names), 4, 4)).copy()
    local[..., :3, :3] = rotations
    local[..., :3, 3] = lb[:, :3, 3]
    out = np.empty_like(local)
    for k, p in enumerate(j.parents):
        out[..., k, :, :] = local[..., k, :, :] if p < 0 else out[..., p, :, :] @ local[..., k, :, :]
    return out


def skinning(j: Joints, posed_world: np.ndarray) -> np.ndarray:
    """Skinning matrices S_j = W_j B_j^-1 (..., B, 4, 4)."""
    return posed_world @ np.linalg.inv(j.bind)


def pose(j: Joints, deltas: np.ndarray) -> np.ndarray:
    """Skinning matrices of world-axis deltas."""
    return skinning(j, world(j, local_rotations(j, deltas)))


def top_weights(dense: np.ndarray, top: int = TOP) -> tuple[np.ndarray, np.ndarray]:
    """The `top` largest influences of each vertex, largest first, renormalised to sum to one: joints (N, top) int, weights
    (N, top) float64 (an unused slot is joint 0 with weight 0)."""
    w = np.asarray(dense, np.float64)
    order = np.argsort(-w, axis=1, kind="stable")[:, :top]
    kept = np.take_along_axis(w, order, axis=1)
    kept[kept < 0] = 0.0
    total = kept.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("A vertex has no weight.")
    kept = kept / total
    order = np.where(kept > 0, order, 0)
    return order.astype(np.int64), kept


def lbs(vertices: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Linear blend skinning with sparse influences: vertices (N, 3), joint_ids/weights (N, K), skin (B, 4, 4). The blended maps
    as one sparse product of the weights over the joints (the same sums as gathering each vertex's K matrices, far cheaper)."""
    import scipy.sparse as sp

    n, k = joint_ids.shape
    W = sp.csr_matrix((np.asarray(weights, np.float64).reshape(-1), (np.repeat(np.arange(n), k), np.asarray(joint_ids).reshape(-1))),
                      shape=(n, len(skin)))
    m = np.asarray(W @ skin[:, :3, :].reshape(len(skin), 12)).reshape(n, 3, 4)
    return np.einsum("nij,nj->ni", m[:, :, :3], vertices) + m[:, :, 3]


def dense_lbs(vertices: np.ndarray, dense: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Linear blend skinning with every influence: dense (N, B)."""
    m = np.einsum("nb,bij->nij", dense, skin[:, :3, :])
    return np.einsum("nij,nj->ni", m[:, :, :3], vertices) + m[:, :, 3]


def dense_error(vertices: np.ndarray, dense: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray, skin: np.ndarray) -> float:
    """The largest distance (metres) between four-weight and dense skinning in one pose; only vertices with more influences than
    the four kept can differ, so only they are skinned."""
    more = (np.asarray(dense) > 0).sum(axis=1) > joint_ids.shape[1]
    if not more.any():
        return 0.0
    a = lbs(vertices[more], joint_ids[more], weights[more], skin)
    b = dense_lbs(vertices[more], np.asarray(dense, np.float64)[more], skin)
    return float(np.linalg.norm(a - b, axis=1).max())


def split(faces: np.ndarray, face_uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """glTF vertices of a mesh with per-corner UV indices: (source vertex (V,), uv index (V,), faces (F, 3) into them)."""
    pairs = np.stack([np.asarray(faces).reshape(-1), np.asarray(face_uvs).reshape(-1)], axis=1).astype(np.int64)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return unique[:, 0], unique[:, 1], inverse.reshape(-1, 3)


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(length > 1e-20, n / np.maximum(length, 1e-20), np.array([0.0, 1.0, 0.0]))


def face_normals(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit face normals and doubled areas."""
    fn = np.cross(v[..., f[:, 1], :] - v[..., f[:, 0], :], v[..., f[:, 2], :] - v[..., f[:, 0], :])
    area = np.linalg.norm(fn, axis=-1)
    return fn / np.maximum(area, 1e-30)[..., None], area


SLIVER = 0.01  # a triangle smaller than this share of the mesh's median triangle cannot be seen turning over


def visible(area: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Triangles big enough to count: doubled area at least SLIVER × the median of `reference` (doubled areas)."""
    return area >= SLIVER * float(np.median(reference))


def turned_over(rest: np.ndarray, posed: np.ndarray, faces: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray,
                skin: np.ndarray) -> np.ndarray:
    """Per triangle: turned inside out by a pose? The posed normal against the rest normal carried by the triangle's own blend of
    its corners' skinning (the mean of their blended linear maps, so a triangle shared by an arm and the chest is held to the
    turn it shares, not to one joint's); slivers (`visible`) never count."""
    n0, a0 = face_normals(rest, faces)
    n1, a1 = face_normals(posed, faces)
    expected = carried_normals(rest, faces, joint_ids, weights, skin)
    return visible(a0, a0) & (a1 > 0) & (np.einsum("fi,fi->f", expected, n1) < 0)


def carried_normals(rest: np.ndarray, faces: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Each triangle's rest normal carried by the mean of its corners' blended linear maps: where its outside faces in the pose."""
    n0, _ = face_normals(rest, faces)
    m = np.einsum("nk,nkij->nij", weights, skin[joint_ids][:, :, :3, :3])
    blend = (m[faces[:, 0]] + m[faces[:, 1]] + m[faces[:, 2]]) / 3.0
    return np.einsum("fij,fj->fi", blend, n0)


class Skinned:
    """A skinned mesh posed many times (the clips' search and the file's checks): what does not change with the pose held once
    (its four weights as a sparse matrix over the joints, its rest triangles' normals, areas and which can be seen turning
    over, the vertices dense weights skin differently), so each pose costs one sparse product for the blended maps. The same
    arithmetic as `lbs`, `carried_normals`, `turned_over` and `dense_error`."""

    def __init__(self, rest: np.ndarray, faces: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray, joints: int,
                 dense: np.ndarray | None = None, shaped: np.ndarray | None = None):
        import scipy.sparse as sp

        self.rest = np.asarray(rest, np.float64)
        self.faces = np.asarray(faces, np.int64)
        n, k = joint_ids.shape
        self.W = sp.csr_matrix((np.asarray(weights, np.float64).reshape(-1), (np.repeat(np.arange(n), k), np.asarray(joint_ids).reshape(-1))),
                               shape=(n, joints))
        self.joint_ids, self.weights = np.asarray(joint_ids), np.asarray(weights, np.float64)
        self.n0, self.a0 = face_normals(self.rest, self.faces)
        f = self.faces  # each triangle's own blend: the mean of its corners' weights
        self.Wf = ((self.W[f[:, 0]] + self.W[f[:, 1]] + self.W[f[:, 2]]) / 3.0).tocsr()
        self.vis = visible(self.a0, self.a0)
        # the triangles the face shapes can move (`shaped`: per vertex, any shape moves it; None: any may)
        self.touched = None if shaped is None else np.flatnonzero(np.asarray(shaped, bool)[self.faces].any(axis=1))
        self.more = None
        if dense is not None:
            more = (np.asarray(dense) > 0).sum(axis=1) > k
            self.more = np.flatnonzero(more)
            self.dense_more = sp.csr_matrix(np.asarray(dense, np.float64)[more])

    def maps(self, skin: np.ndarray) -> np.ndarray:
        """Each vertex's blended (3, 4) map in a pose (skin: (B, 4, 4)); the pose is held for the triangles' blends."""
        self._skin = skin
        return np.asarray(self.W @ skin[:, :3, :].reshape(len(skin), 12)).reshape(-1, 3, 4)

    def lbs(self, vertices: np.ndarray, maps: np.ndarray) -> np.ndarray:
        return np.einsum("nij,nj->ni", maps[:, :, :3], vertices) + maps[:, :, 3]

    def _rest(self, rest: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """The rest triangles' normals and doubled areas with the pose's face shapes (`rest`): only the triangles the shapes
        move are measured again."""
        if rest is None:
            return self.n0, self.a0
        touched = self.touched
        if touched is None:
            moved = np.flatnonzero(np.any(rest != self.rest, axis=1))
            mask = np.zeros(len(rest), bool)
            mask[moved] = True
            touched = np.flatnonzero(mask[self.faces].any(axis=1))
        if not len(touched):
            return self.n0, self.a0
        n0, a0 = self.n0.copy(), self.a0.copy()
        n0[touched], a0[touched] = face_normals(rest, self.faces[touched])
        return n0, a0

    def carried_normals(self, maps: np.ndarray, rest: np.ndarray | None = None, measured: tuple | None = None) -> np.ndarray:
        n0 = (measured or self._rest(rest))[0]
        skin = self._skin
        blend = np.asarray(self.Wf @ skin[:, :3, :3].reshape(len(skin), 9)).reshape(-1, 3, 3)
        return np.einsum("fij,fj->fi", blend, n0)

    def turned_over(self, posed: np.ndarray, maps: np.ndarray, rest: np.ndarray | None = None) -> np.ndarray:
        """`turned_over` of the posed vertices (rest: the rest with the pose's face shapes, None when it has none)."""
        measured = self._rest(rest)
        vis = self.vis if rest is None else visible(measured[1], measured[1])
        n1, a1 = face_normals(posed, self.faces)
        return vis & (a1 > 0) & (np.einsum("fi,fi->f", self.carried_normals(maps, rest, measured), n1) < 0)

    def dense_error(self, vertices: np.ndarray, skin: np.ndarray, maps: np.ndarray) -> float:
        """`dense_error`: four weights against every influence, on the vertices that have more than four."""
        if self.more is None or not len(self.more):
            return 0.0
        v = vertices[self.more]
        dm = np.asarray(self.dense_more @ skin[:, :3, :].reshape(len(skin), 12)).reshape(-1, 3, 4)
        a = np.einsum("nij,nj->ni", maps[self.more, :, :3], v) + maps[self.more, :, 3]
        b = np.einsum("nij,nj->ni", dm[:, :, :3], v) + dm[:, :, 3]
        return float(np.linalg.norm(a - b, axis=1).max())


def flipped(rest: np.ndarray, posed: np.ndarray, faces: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray,
            skin: np.ndarray) -> int:
    """How many triangles a pose turns inside out (`turned_over`)."""
    return int(turned_over(rest, posed, faces, joint_ids, weights, skin).sum())


def holder(faces: np.ndarray, joint_ids: np.ndarray, weights: np.ndarray, joints: int) -> np.ndarray:
    """Per triangle, the joint that holds it most (its corners' summed weights)."""
    held = np.zeros((len(faces), joints))
    for k in range(3):
        np.add.at(held, (np.repeat(np.arange(len(faces)), joint_ids.shape[1]), joint_ids[faces[:, k]].reshape(-1)),
                  weights[faces[:, k]].reshape(-1))
    return np.argmax(held, axis=1)


def quaternions(m: np.ndarray) -> np.ndarray:
    """Unit quaternions (..., 4) x, y, z, w of rotation matrices (..., 3, 3), w >= 0."""
    m = np.asarray(m, np.float64)
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cand = np.stack([
        np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + t], -1),
        np.stack([1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0],
                  m[..., 2, 1] - m[..., 1, 2]], -1),
        np.stack([m[..., 0, 1] + m[..., 1, 0], 1 + m[..., 1, 1] - m[..., 0, 0] - m[..., 2, 2], m[..., 1, 2] + m[..., 2, 1],
                  m[..., 0, 2] - m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 + m[..., 2, 2] - m[..., 0, 0] - m[..., 1, 1],
                  m[..., 1, 0] - m[..., 0, 1]], -1),
    ], -2)
    diag = np.stack([t, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], -1)
    pick = np.argmax(diag, axis=-1)
    q = np.take_along_axis(cand, pick[..., None, None], axis=-2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., 3:4] < 0, -q, q)


def continuous(q: np.ndarray) -> np.ndarray:
    """Quaternion keys (K, ..., 4) with signs chosen so each key is on the near side of the one before (no long-way slerps)."""
    q = np.array(q, np.float64, copy=True)
    for k in range(1, len(q)):
        q[k] = np.where(np.sum(q[k] * q[k - 1], axis=-1, keepdims=True) < 0, -q[k], q[k])
    return q


def rotation(axis, degrees) -> np.ndarray:
    """Rotation matrices (..., 3, 3) about a fixed axis by angles in degrees (scalar or array)."""
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    t = np.radians(np.asarray(degrees, np.float64))[..., None, None]
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


SEEN_TILT_DEG = 25.0  # the cone a fold is looked at from
SEEN_RAYS = 3         # of the five rays (along its outside and tilted four ways) that must reach open air for a fold to show
SEEN_SHARE = 0.25     # a fold smaller than this share of the mesh's median triangle is a hairline, not a tear


def seen(vertices: np.ndarray, faces: np.ndarray, mask: np.ndarray, outward: np.ndarray,
         others: list[tuple[np.ndarray, np.ndarray]] = ()) -> np.ndarray:
    """Which of the masked triangles (turned over, say) can be seen from outside: of five rays from the triangle's centre, one
    along `outward` (per triangle, where its outside faces when it is not turned over) and four tilted SEEN_TILT_DEG from it, at
    least SEEN_RAYS meet nothing of the mesh or of `others` (the eyes). A fold tucked into a crease, under a closing lid or behind
    an eyeball cannot be seen; one a single grazing ray reaches is not seen either, nor one smaller than SEEN_SHARE of the
    median triangle (a hairline: on the Yuki fixtures the last fold left was a 1.1 mm² sliver of a brow, the median 8.6 mm²)."""
    import open3d as o3d

    _, area = face_normals(vertices, faces)
    idx = np.where(mask & (area >= SEEN_SHARE * float(np.median(area))))[0]
    out = np.zeros(len(faces), bool)
    if not len(idx):
        return out
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(vertices, np.float32)), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    for v, f in others:
        scene.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)), o3d.core.Tensor(np.asarray(f, np.uint32)))
    d = outward[idx] / np.maximum(np.linalg.norm(outward[idx], axis=1, keepdims=True), 1e-20)
    helper = np.where(np.abs(d[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    u = np.cross(d, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(d, u)
    t = np.radians(SEEN_TILT_DEG)
    dirs = [d] + [np.cos(t) * d + np.sin(t) * x for x in (u, -u, w, -w)]
    centre = vertices[faces[idx]].mean(axis=1)
    edge = np.linalg.norm(vertices[faces[idx, 1]] - vertices[faces[idx, 0]], axis=1)
    escapes = np.zeros(len(idx), int)
    for k in dirs:
        rays = np.concatenate([centre + k * np.maximum(0.05 * edge, 1e-5)[:, None], k], axis=1).astype(np.float32)
        escapes += ~np.isfinite(scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
    out[idx] = escapes >= SEEN_RAYS
    return out
