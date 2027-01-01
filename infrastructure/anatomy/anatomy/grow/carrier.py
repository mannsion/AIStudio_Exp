"""The carrier: the designed mesh a solved skin is made of (topology, UVs, joints, weights). The only module that knows it.

For the body plan `human` the carrier is NAVER's Anny (pip `anny` 0.6.2, code Apache-2.0, MakeHuman's CC0 assets) in the
configuration `body_proxy` uses (rig `anny`, topology `anny`, every phenotype, linear blend skinning), so the image's baked asset
cache serves both. 13,718 vertices, 27,420 triangles in four closed pieces: the body (with the eye sockets and the mouth inside
it), the tongue and the two eyeballs; 104 bones.

Frame: the character frame of `docs/grow.md` (metres, +Y up, +Z front, +X the subject's left). Anny's own frame is x left, y back,
z up; `_C` turns it into ours.

`fit.json` (`aistudio.grow.fit/1`) is what `pose()` reads, and nothing else reads it:

    {"schema", "carrier", "pose": "t" | "a" | "fitted", "armDeg",
     "phenotype": {gender, age, muscle, weight, height, proportions, cupsize, firmness, african, asian, caucasian},
     optional "headPhenotype": the head's own build, same keys (`rest_skeleton(phenotype, head)`: the head, its bones and the
               neck's upper part posed from it, blended across the neck by `head_share`; without it the head is the body's),
     "bones": {name: {"rotation": 3x3 world rotation of the bone's rest frame, "length": scale along the bone, "girth": scale
               across it, optional "depth": scale across it toward the front (default the girth; see `depth_axes`)}},
     "scale": the uniform scale about the origin, "translation": [x, y, z] after it}

A bone left out of `bones` keeps its parent's rotation, length 1 and girth 1. Posing is forward kinematics on Anny's rest model of
the phenotype: bone j maps a rest point x to head_j + D_j A_j (x - rest_head_j), with D_j its rotation and A_j its rest frame's
scale, `length` along the bone's axis (toward its primary child's head, else its own y axis) and `girth` across it; a child's head is carried by its parent's map, so lengths chain;
vertices are blended by Anny's weights. Ages are adult only: `age` is never below ADULT_AGE.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NAME = "anny@0.6.2"
SCHEMA = "aistudio.grow.fit/1"
PHENOTYPES = ("gender", "age", "muscle", "weight", "height", "proportions", "cupsize", "firmness", "african", "asian", "caucasian")
ADULT_AGE = 2.0 / 3.0  # Anny's age axis: 2/3 is a young adult; the carrier is never younger
DEFAULT_PHENOTYPE = {"gender": 0.5, "age": 0.7, "muscle": 0.5, "weight": 0.5, "height": 0.5, "proportions": 0.5, "cupsize": 0.5,
                     "firmness": 0.5, "african": 1 / 3, "asian": 1 / 3, "caucasian": 1 / 3}
POSES = {"t": 90.0, "a": 45.0}  # the arm's angle from hanging straight down, degrees
PRIMARY = {"spine01": "neck01"}  # the trunk's fork: the spine goes on up
TWIST_LOWERARM01 = 0.25
TWIST_LOWERARM02 = 0.6

_C = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # Anny (x left, y back, z up) -> character (x left, y up, z front)

# vertices of Anny's base mesh (stable ids; see body_proxy)
_NIPPLE_L = tuple(range(8434, 8450))
_MIRROR_SHIFT = 6672
_MOUTH_CORNERS = (7272, 527)
_LIPS = (538, 540)
_NOSTRILS = (7157, 397)  # the middle of each side of the nose's underside (see body_proxy)


@dataclass(frozen=True)
class Carrier:
    name: str
    faces: np.ndarray
    uvs: np.ndarray
    face_uvs: np.ndarray
    bones: tuple[str, ...]
    parents: np.ndarray
    weights: np.ndarray
    regions: dict[str, np.ndarray]
    mirror: np.ndarray


@dataclass(frozen=True)
class Posed:
    vertices: np.ndarray
    heads: np.ndarray
    tails: np.ndarray
    matrices: np.ndarray


_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------- the model


def model():
    """Anny as a torch module (built once per process). The image's baked cache is read-only; when it lacks this configuration
    the cache moves to a folder under the temporary directory (seeded with what the baked one holds) and the build is retried."""
    if "model" in _STATE:
        return _STATE["model"]
    try:
        from anny import Anny
        from anny import paths
    except ImportError as error:
        raise RuntimeError(f"The carrier needs the `anny` package ({error}).") from error

    def build():
        return Anny(rig="anny", topology="anny", phenotypes="all", skinning_method="lbs")

    try:
        m = build()
    except OSError:
        baked = Path(paths.get_anny_cache_path())
        local = Path(tempfile.gettempdir()) / "anny-cache"
        if baked.is_dir() and not local.exists():
            shutil.copytree(baked, local)
        local.mkdir(parents=True, exist_ok=True)
        paths.set_anny_cache_path(local)
        os.environ["ANNY_CACHE_DIR"] = str(local)
        m = build()
    _STATE["model"] = m
    return m


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("A zero-length direction in the pose.")
    return v / n


def swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation turning direction a onto direction b."""
    a, b = _unit(np.asarray(a, float)), _unit(np.asarray(b, float))
    c = float(a @ b)
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return axis_angle(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]), math.pi)
    v = np.cross(a, b)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = _unit(np.asarray(axis, float))
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def twist(rotation: np.ndarray, axis: np.ndarray) -> float:
    """The angle of `rotation`'s twist about the unit `axis` (swing-twist), in (-pi, pi]."""
    t = float(np.trace(rotation))
    w = math.sqrt(max(0.0, 1.0 + t)) / 2.0
    v = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if w < 1e-9:
        v = np.sqrt(np.maximum(0.0, (np.diag(rotation) + 1.0) / 2.0)) * np.where(v >= 0, 1.0, -1.0)
    else:
        v = v / (4.0 * w)
    angle = 2.0 * math.atan2(float(v @ axis), w)
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _components(n: int, faces: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = faces.reshape(-1)
    cols = np.roll(faces, 1, axis=1).reshape(-1)
    _, label = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return label


def _rest(phenotype: dict[str, float]) -> dict[str, np.ndarray]:
    """Anny's rest model of a phenotype in the character frame: vertices, bone heads, rest frames (columns x, y, z; y along the
    bone), each bone's primary child (the child whose head lies farthest along the bone's y axis, or PRIMARY's; -1 for a leaf), its axis (unit,
    toward that child's head, else its y axis) and its length (to that head, else the reach of the vertices it owns)."""
    key = tuple(round(float(phenotype[k]), 6) for k in PHENOTYPES)
    cache = _STATE.setdefault("rest", {})
    if key in cache:
        return cache[key]
    import torch

    m = model()
    with torch.no_grad():
        out = m(phenotype_kwargs={k: float(phenotype[k]) for k in PHENOTYPES})
    v = out["rest_vertices"][0].numpy().astype(np.float64) @ _C.T
    poses = out["rest_bone_poses"][0].numpy().astype(np.float64)
    heads = poses[:, :3, 3] @ _C.T
    frames = np.einsum("ij,bjk->bik", _C, poses[:, :3, :3])
    carrier = load()
    B = len(carrier.bones)
    lengths = np.zeros(B)
    axes = np.zeros((B, 3))
    primary = np.full(B, -1, np.int64)
    children: dict[int, list[int]] = {}
    for j, p in enumerate(carrier.parents):
        if p >= 0:
            children.setdefault(int(p), []).append(j)
    owner = _STATE["owner"]
    for j in range(B):
        y = frames[j, :, 1]
        reach = [(float((heads[c] - heads[j]) @ y), c) for c in children.get(j, [])]
        reach = [r for r in reach if r[0] > 1e-4]
        if carrier.bones[j] in PRIMARY:
            reach = [(1.0, carrier.bones.index(PRIMARY[carrier.bones[j]]))]
        if reach:
            c = max(reach)[1]
            primary[j] = c
            lengths[j] = float(np.linalg.norm(heads[c] - heads[j]))
            axes[j] = (heads[c] - heads[j]) / lengths[j]
        else:
            mine = np.where(owner == j)[0]
            lengths[j] = max(float(((v[mine] - heads[j]) @ y).max()) if len(mine) else 0.0, 0.01)
            axes[j] = y
    rest = {"vertices": v, "heads": heads, "frames": frames, "lengths": lengths, "axes": axes, "primary": primary}
    if len(cache) > 8:
        cache.pop(next(iter(cache)))
    cache[key] = rest
    return rest


def rest_skeleton(phenotype: dict[str, float] | None = None, head: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """The rest model of a phenotype (unposed, unscaled, character frame): `vertices`, `heads`, `frames`, `axes`, `lengths`,
    `primary` (see `_rest`); with `head`, the head's own build on that body (`_blend`). Read only."""
    body = {**DEFAULT_PHENOTYPE, **(phenotype or {})}
    if head is None:
        return _rest(body)
    head = {**DEFAULT_PHENOTYPE, **head}
    if all(round(float(body[k]), 6) == round(float(head[k]), 6) for k in PHENOTYPES):
        return _rest(body)
    return _blend(body, head)


HEAD_NECK = {"neck02": 1.0 / 3.0, "neck03": 2.0 / 3.0}  # the head's build's share of the skin these neck bones carry (neck01:
# none, the head's bones: all), so the two builds meet smoothly across the neck


def head_bones() -> np.ndarray:
    """(B,) bool: the head's bone and every bone under it (eyes, jaw): posed from the head's build."""
    if "head_bones" not in _STATE:
        c = load()
        out = np.zeros(len(c.bones), bool)
        root = c.bones.index("head")
        for j in range(len(c.bones)):
            k = j
            while k >= 0 and k != root:
                k = int(c.parents[k])
            out[j] = k == root
        _STATE["head_bones"] = out
    return _STATE["head_bones"]


def head_share() -> np.ndarray:
    """(N,) the head's build's share of each vertex: 1 on the head (its region, the eyes and the tongue), 0 below the neck's
    base, between them the share of the vertex's skinning weight its neck bones (HEAD_NECK) and head bones carry."""
    if "head_share" not in _STATE:
        c = load()
        coef = head_bones().astype(np.float64)
        for b, v in HEAD_NECK.items():
            coef[c.bones.index(b)] = v
        h = c.weights.astype(np.float64) @ coef
        for r in ("head", "tongue", "eyeball_l", "eyeball_r"):
            h[c.regions[r]] = 1.0
        _STATE["head_share"] = np.clip(h, 0.0, 1.0)
    return _STATE["head_share"]


def _blend(body: dict[str, float], head: dict[str, float]) -> dict[str, np.ndarray]:
    """The body's rest model with the head's build from the neck up: the head's bones (their offsets, frames, axes and lengths)
    and its skin from `head`'s rest model, moved so the head's bone sits where the body's does; the skin between blended by
    `head_share`. `heads_body` / `heads_head` and `share` let posing take each vertex's offsets from its own build."""
    key = (tuple(round(float(body[k]), 6) for k in PHENOTYPES), tuple(round(float(head[k]), 6) for k in PHENOTYPES))
    cache = _STATE.setdefault("blend", {})
    if key in cache:
        return cache[key]
    b, h = _rest(body), _rest(head)
    c = load()
    hb = head_bones()
    ih = c.bones.index("head")
    shift = b["heads"][ih] - h["heads"][ih]
    share = head_share()
    out = {k: np.array(v, copy=True) for k, v in b.items()}
    heads_head = h["heads"] + shift
    out["heads"][hb] = heads_head[hb]
    for k in ("frames", "axes", "lengths", "primary"):
        out[k][hb] = h[k][hb]
    out["vertices"] = (1.0 - share)[:, None] * b["vertices"] + share[:, None] * (h["vertices"] + shift)
    out["heads_body"] = b["heads"]
    out["heads_head"] = heads_head
    out["share"] = share
    if len(cache) > 8:
        cache.pop(next(iter(cache)))
    cache[key] = out
    return out


# ---------------------------------------------------------------------------------------------------------------- the carrier


def load() -> Carrier:
    """The carrier's constant data (built once per process)."""
    if "carrier" in _STATE:
        return _STATE["carrier"]
    from anny.face_segmentation import get_face_segmentation_mask

    m = model()
    faces = m.faces.numpy().astype(np.int32)
    n = int(m.template_vertices.shape[0])
    template, heads0 = _default_rest(m)
    weights = m.dense_vertex_bone_weights.numpy().astype(np.float64)
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    bones = tuple(str(b) for b in m.bone_labels)
    parents = np.asarray(list(m.bone_parents), np.int32)
    if any(p >= j for j, p in enumerate(parents)):
        raise RuntimeError("The carrier's bones are not ordered parents first.")
    owner = np.argmax(weights, axis=1)
    _STATE["owner"] = owner
    base = m.base_mesh_vertex_indices.numpy().astype(np.int64)
    base_to_model = {int(b): i for i, b in enumerate(base)}

    from scipy.spatial import cKDTree

    _, mirror = cKDTree(template).query(template * np.array([-1.0, 1.0, 1.0]))
    mirror = mirror.astype(np.int64)

    def seg(*labels: str) -> np.ndarray:
        mask = get_face_segmentation_mask(m, list(labels)).numpy()
        return np.unique(faces[mask]).astype(np.int64)

    index = {b: i for i, b in enumerate(bones)}
    label = _components(n, faces.astype(np.int64))
    skin_label = int(np.argmax(np.bincount(label)))
    skin = np.where(label == skin_label)[0]
    regions: dict[str, np.ndarray] = {"skin": skin}

    def owned(pred) -> np.ndarray:
        ids = [i for b, i in index.items() if pred(b)]
        return np.where(np.isin(owner, ids) & (label == skin_label))[0]

    head_seg = np.union1d(seg("head"), np.union1d(seg("eye_cavity.L", "eye_cavity.R"), seg("mouth_cavity")))
    head_seg = head_seg[label[head_seg] == skin_label]
    regions["neck"] = np.setdiff1d(owned(lambda b: b.startswith("neck")), head_seg)
    regions["head"] = head_seg
    regions["mouth"] = seg("mouth_cavity")
    eye_l, eye_r = heads0[index["eye.L"]], heads0[index["eye.R"]]
    eye_z = float(eye_l[2])
    eye_y = float(eye_l[1])
    hv = template[head_seg]
    ear = head_seg[(np.abs(hv[:, 0]) > abs(eye_l[0]) + 0.042) & (hv[:, 2] < eye_z - 0.035) & (hv[:, 1] < eye_y + 0.03)
                   & (hv[:, 1] > eye_y - 0.075)]
    regions["ear_l"] = ear[template[ear, 0] > 0]
    regions["ear_r"] = ear[template[ear, 0] < 0]
    rest_head = np.setdiff1d(head_seg, np.union1d(ear, regions["mouth"]))
    rv = template[rest_head]
    front = (rv[:, 2] > eye_z - 0.045) & (rv[:, 1] < eye_y + 0.04)
    regions["face"] = rest_head[front]
    regions["scalp"] = rest_head[~front & (rv[:, 1] > eye_y - 0.03)]
    for side, centre in (("l", eye_l), ("r", eye_r)):
        socket = seg(f"eye_cavity.{side.upper()}")
        d = np.linalg.norm(template[skin] - centre, axis=1)
        regions[f"eye_{side}"] = np.union1d(socket, skin[(d < 0.024) & (template[skin, 2] > centre[2] - 0.012)])
        regions[f"eye_socket_{side}"] = socket
    corners = template[[base_to_model[i] for i in _MOUTH_CORNERS]]
    lips_mid = template[[base_to_model[i] for i in _LIPS]].mean(axis=0)
    half = 0.5 * float(np.linalg.norm(corners[0] - corners[1])) + 0.004
    rel = template[skin] - lips_mid
    lips = skin[((rel[:, 0] / half) ** 2 + (rel[:, 1] / 0.013) ** 2 < 1.0) & (rel[:, 2] > -0.02)]
    regions["lips"] = np.union1d(lips, regions["mouth"])
    regions["torso"] = np.setdiff1d(owned(lambda b: b == "root" or b.startswith(("pelvis", "spine", "clavicle"))), head_seg)
    for side, s in (("l", "L"), ("r", "R")):
        hand = seg(f"hand.{s}")
        foot = seg(f"foot.{s}")
        regions[f"hand_{side}"] = hand
        regions[f"fingers_{side}"] = np.intersect1d(owned(lambda b, s=s: b.startswith("finger") and b.endswith("." + s)), hand)
        regions[f"arm_{side}"] = np.setdiff1d(owned(lambda b, s=s: b.split(".")[0] in ("shoulder01", "upperarm01", "upperarm02",
                                                                                     "lowerarm01", "lowerarm02") and b.endswith("." + s)), hand)
        regions[f"foot_{side}"] = foot
        regions[f"toes_{side}"] = np.intersect1d(owned(lambda b, s=s: b.startswith("toe") and b.endswith("." + s)), foot)
        regions[f"leg_{side}"] = np.setdiff1d(owned(lambda b, s=s: b.split(".")[0] in ("upperleg01", "upperleg02", "lowerleg01",
                                                                                     "lowerleg02") and b.endswith("." + s)), foot)
        shoulder = heads0[index[f"upperarm01.{s}"]]
        d = np.linalg.norm(template[skin] - (shoulder - np.array([0.0, 0.05, 0.0])), axis=1)
        regions[f"armpit_{side}"] = skin[(d < 0.06) & (template[skin, 1] < shoulder[1] - 0.01)]
    for side, shift in (("l", 0), ("r", _MIRROR_SHIFT)):
        ids = [base_to_model[i - shift] for i in _NIPPLE_L]
        tip = template[ids[int(np.argmax(template[ids, 2]))]]
        tv = template[regions["torso"]]
        near = np.linalg.norm(tv - tip, axis=1) < 0.085
        regions[f"breast_{side}"] = regions["torso"][near & (tv[:, 2] > tip[2] - 0.07)]
    hip = 0.5 * (heads0[index["upperleg01.L"]] + heads0[index["upperleg01.R"]])
    mid = skin[(np.abs(template[skin, 0]) < 0.004) & (template[skin, 1] < hip[1])]
    crotch = template[mid[int(np.argmin(template[mid, 1]))]] if len(mid) else hip
    regions["crotch"] = skin[np.linalg.norm(template[skin] - crotch, axis=1) < 0.07]
    face = regions["face"]
    mid = face[np.abs(template[face, 0]) < 0.004]
    _STATE["features"] = {
        "nose_tip": np.array([mid[int(np.argmax(template[mid, 2]))]]),
        "chin": np.array([mid[int(np.argmax(template[mid, 2] - template[mid, 1]))]]),  # the chin's front-bottom corner
        "mouth": np.array([base_to_model[i] for i in _LIPS]),
        "eye_L": np.setdiff1d(regions["eye_l"], regions["eye_socket_l"]),
        "eye_R": np.setdiff1d(regions["eye_r"], regions["eye_socket_r"]),
        "mouth_corners": np.array([base_to_model[i] for i in _MOUTH_CORNERS]),
        "nostrils": np.array([base_to_model[i] for i in _NOSTRILS]),
    }
    # the lips' seam: the lip vertices on the mouth's rim (a lip vertex sharing a triangle with the mouth's bag)
    bag = np.zeros(n, bool)
    bag[np.setdiff1d(regions["mouth"], lips)] = True
    rim = faces[bag[faces].any(axis=1) & ~bag[faces].all(axis=1)]
    _STATE["features"]["lip_seam"] = np.unique(rim[~bag[rim]])
    # each eye's opening: the lid vertices on the socket's rim (a lid vertex sharing a triangle with the socket)
    for side in ("l", "r"):
        socket = np.zeros(n, bool)
        socket[regions[f"eye_socket_{side}"]] = True
        rim = faces[socket[faces].any(axis=1) & ~socket[faces].all(axis=1)]
        rim = np.unique(rim[~socket[rim]])
        _STATE["features"][f"eye_opening_{side.upper()}"] = rim
    _STATE["features"].update(_face_lines(template, faces.astype(np.int64), regions, _STATE["features"]))
    inner = {"tongue": seg("tongue"), "eyeball_l": seg("eye_front.L", "eye_back.L"), "eyeball_r": seg("eye_front.R", "eye_back.R")}
    regions.update(inner)
    regions = {k: np.ascontiguousarray(np.unique(v).astype(np.int64)) for k, v in regions.items()}

    face_uvs = m.face_texture_coordinate_indices.numpy().astype(np.int32)
    sf = faces[np.isin(faces, skin).all(axis=1)]
    a, b, cc = template[sf[:, 0]], template[sf[:, 1]], template[sf[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, cc)).sum()) < 0:  # wound inward: turn every face outward
        faces = faces[:, ::-1].copy()
        face_uvs = face_uvs[:, ::-1].copy()
    carrier = Carrier(
        name=NAME,
        faces=np.ascontiguousarray(faces),
        uvs=np.ascontiguousarray(m.texture_coordinates.numpy().astype(np.float32)),
        face_uvs=np.ascontiguousarray(face_uvs),
        bones=bones,
        parents=parents,
        weights=np.ascontiguousarray(weights),
        regions=regions,
        mirror=mirror,
    )
    _STATE["carrier"] = carrier
    _STATE["template"] = template
    return carrier


LIP_CONVEX = 90.0  # 1/m: the lips are the convex patch about the lip line where the surface bends more than this (twice the mean curvature)
NOSE_CONVEX = 50.0  # ... and the nose the convex patch about its tip
BROW_BAND = (0.3, 0.9)  # the brow ridge is looked for this many eye widths above the eye's opening
BROW_POINTS = 5
LINE_BINS = 12  # a lip's border is sampled in this many columns between the corners


def _convexity(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per vertex: twice the mean curvature, positive where the surface bulges outward (the cotangent Laplacian against the
    outward vertex normal over the Voronoi area), averaged over two rings so a single bent triangle does not decide."""
    import scipy.sparse as sp

    from anatomy.math.laplacian import edge_weights, mass

    W = edge_weights(V, F, clamp=False)
    L = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:
        n = -n
    M = np.maximum(np.asarray(mass(V, F).diagonal()), 1e-12)
    k = np.einsum("ij,ij->i", np.asarray(L @ V), n) / M
    A = sp.coo_matrix((np.ones(3 * len(F)), (F.ravel(), F[:, [1, 2, 0]].ravel())), shape=(len(V), len(V))).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for _ in range(2):
        k = 0.5 * k + 0.5 * (A @ k) / deg
    return k


def _patch(V: np.ndarray, F: np.ndarray, mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """The vertices of `mask` connected (through `mask`) to any of `seeds`."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    i, j = F.ravel(), F[:, [1, 2, 0]].ravel()
    keep = mask[i] & mask[j]
    _, label = connected_components(sp.coo_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(len(V), len(V))),
                                    directed=False)
    seeds = seeds[mask[seeds]]
    return mask & np.isin(label, np.unique(label[seeds]))


def _face_lines(T: np.ndarray, F: np.ndarray, regions: dict[str, np.ndarray], feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The face's lines on the carrier, found by its geometry (each ordered along +x, the subject's right to left):

    - `lip_line_upper` / `_lower`: the visible line where the lips meet, the edge of the mouth's cavity split at the corners into
      its upper and lower path;
    - `lip_border_upper` / `_lower`: each lip's outer outline (the vermilion border), the edge of the convex patch about the lip
      line (LIP_CONVEX), its highest (lowest) vertex in each of LINE_BINS columns between the corners;
    - `nose`: the nose as the convex patch about its tip (NOSE_CONVEX) below the eyes' tops; `nose_bridge`: four middle-line
      vertices from the eyes' tops down to the tip (iBUG 27-30); `nose_base`: five vertices of the nose patch's lower edge
      (iBUG 31-35: the wings at its extremes across, the middle at its lowest middle vertex, and the two between);
    - `brow_R` / `brow_L`: BROW_POINTS vertices along each brow ridge (the most convex vertex of each column BROW_BAND eye widths
      above the opening, from 15 % of the eye's width outside it to 15 % inside, fitted by a parabola and taken nearest it)."""
    n = len(T)
    out: dict[str, np.ndarray] = {}
    convex = _convexity(T, F)
    mouth = np.zeros(n, bool)
    mouth[regions["mouth"]] = True
    # the lip line: the boundary loop of the cavity's faces, split at the vertices nearest the mouth's corners
    cav = F[mouth[F].all(axis=1)]
    edges = np.sort(np.concatenate([cav[:, [0, 1]], cav[:, [1, 2]], cav[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    rim = unique[count == 1]
    neighbours: dict[int, list[int]] = {}
    for a, b in rim.tolist():
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    loop = np.array(sorted(neighbours))
    corners = T[feats["mouth_corners"]]
    right = int(loop[np.argmin(np.linalg.norm(T[loop] - corners[np.argmin(corners[:, 0])], axis=1))])
    left = int(loop[np.argmin(np.linalg.norm(T[loop] - corners[np.argmax(corners[:, 0])], axis=1))])
    paths = []
    for start in neighbours[right]:
        path = [right, start]
        while path[-1] != left and len(path) <= len(loop):
            step = [w for w in neighbours[path[-1]] if w != path[-2]]
            if not step:
                break
            path.append(step[0])
        if path[-1] == left:
            paths.append(np.array(path, np.int64))
    if len(paths) != 2:
        raise RuntimeError("The carrier's mouth has no single lip line from corner to corner.")
    paths.sort(key=lambda p: -float(T[p, 1].mean()))
    out["lip_line_upper"], out["lip_line_lower"] = paths
    line = np.concatenate(paths)
    x0, x1 = float(T[right, 0]), float(T[left, 0])
    centre = T[line].mean(axis=0)
    half = 0.5 * (x1 - x0)
    near = (np.abs(T[:, 0] - centre[0]) < 1.25 * half) & (np.abs(T[:, 1] - centre[1]) < 0.9 * half) & (T[:, 2] > centre[2] - 0.012)
    i, j = F.ravel(), F[:, [1, 2, 0]].ravel()
    seeds = np.unique(np.concatenate([j[np.isin(i, line)], i[np.isin(j, line)]]))
    lips = _patch(T, F, near & ~mouth & (convex > LIP_CONVEX), seeds)
    outside = np.zeros(n, bool)
    np.logical_or.at(outside, i, lips[i] & ~lips[j])
    np.logical_or.at(outside, j, lips[j] & ~lips[i])
    edge = np.where(outside & lips)[0]
    level = np.interp(T[edge, 0], T[line, 0][np.argsort(T[line, 0])], T[line, 1][np.argsort(T[line, 0])])
    bins = np.linspace(x0, x1, LINE_BINS + 1)
    for name, sign in (("lip_border_upper", 1.0), ("lip_border_lower", -1.0)):
        side = edge[sign * (T[edge, 1] - level) > 0.002]
        picked = []
        for a, b in zip(bins[:-1], bins[1:]):
            col = side[(T[side, 0] >= a) & (T[side, 0] < b)]
            if len(col):
                picked.append(int(col[np.argmax(sign * T[col, 1])]))
        out[name] = np.array(picked, np.int64)
    # the nose
    tip = int(feats["nose_tip"][0])
    top = float(max(T[feats["eye_opening_L"], 1].max(), T[feats["eye_opening_R"], 1].max()))
    zone = (T[:, 1] < top) & (T[:, 1] > T[tip, 1] - 0.03) & (np.abs(T[:, 0]) < 0.03) & (T[:, 2] > T[tip, 2] - 0.04)
    nose = _patch(T, F, zone & (convex > NOSE_CONVEX), np.array([tip]))
    out["nose"] = np.where(nose)[0]
    face = regions["face"]
    middle = face[np.abs(T[face, 0]) < 0.001]
    bridge = []
    for y in np.linspace(top, float(T[tip, 1]), 4):
        band = middle[np.abs(T[middle, 1] - y) < 0.003]
        bridge.append(int(band[np.argmax(T[band, 2])]) if len(band) else tip)
    bridge[-1] = tip
    out["nose_bridge"] = np.array(bridge, np.int64)
    outside = np.zeros(n, bool)
    np.logical_or.at(outside, i, nose[i] & ~nose[j])
    np.logical_or.at(outside, j, nose[j] & ~nose[i])
    low = np.where(outside & nose & (T[:, 1] < T[tip, 1]))[0]
    wing_r, wing_l = int(low[np.argmin(T[low, 0])]), int(low[np.argmax(T[low, 0])])
    mid = low[np.abs(T[low, 0]) < 0.0015]
    base = int(mid[np.argmin(T[mid, 1])]) if len(mid) else int(low[np.argmin(T[low, 1])])
    between = []
    for a in (wing_r, wing_l):
        x = 0.5 * (T[a, 0] + T[base, 0])
        col = low[np.abs(T[low, 0] - x) < 0.003]
        between.append(int(col[np.argmin(T[col, 1])]) if len(col) else a)
    out["nose_base"] = np.array([wing_r, between[0], base, between[1], wing_l], np.int64)
    # the brows
    for side in ("R", "L"):
        rim = T[feats[f"eye_opening_{side}"]]
        w = float(np.ptp(rim[:, 0]))
        top_y = float(rim[:, 1].max())
        xs, ys = [], []
        for x in np.linspace(rim[:, 0].min() - 0.15 * w, rim[:, 0].max() + 0.15 * w, 9):
            col = face[(np.abs(T[face, 0] - x) < 0.002) & (T[face, 1] > top_y + BROW_BAND[0] * w) & (T[face, 1] < top_y + BROW_BAND[1] * w)]
            if len(col):
                best = col[int(np.argmax(convex[col]))]
                xs.append(float(T[best, 0]))
                ys.append(float(T[best, 1]))
        fit = np.polyfit(xs, ys, 2)
        band = face[(T[face, 1] > top_y) & (T[face, 1] < top_y + w) & (T[face, 2] > rim[:, 2].mean() - 0.01)]
        brow = []
        for x in np.linspace(min(xs), max(xs), BROW_POINTS):
            target = np.array([x, np.polyval(fit, x)])
            brow.append(int(band[np.argmin(np.linalg.norm(T[band, :2] - target, axis=1))]))
        out[f"brow_{side}"] = np.array(brow, np.int64)
    return out


def _default_rest(m) -> tuple[np.ndarray, np.ndarray]:
    """The rest vertices and bone heads of the middle phenotype, character frame (where the regions are measured)."""
    import torch

    with torch.no_grad():
        out = m(phenotype_kwargs=dict(DEFAULT_PHENOTYPE))
    return (out["rest_vertices"][0].numpy().astype(np.float64) @ _C.T,
            out["rest_bone_poses"][0, :, :3, 3].numpy().astype(np.float64) @ _C.T)


def features() -> dict[str, np.ndarray]:
    """The carrier's face features as vertex sets whose mean is the feature: `nose_tip`, `chin` (the midline's face
    vertex farthest forward and down), `mouth` (the middle of the lips' line), `eye_L` / `eye_R` (the lids around each opening),
    `eye_opening_L` / `_R` (the lid vertices on the rim of each opening), `mouth_corners` (left, right), `nostrils` (left, right), `lip_seam` (the lip
    vertices on the rim of the mouth's bag), and the face's lines `_face_lines` finds by geometry (`lip_line_upper` / `_lower`,
    `lip_border_upper` / `_lower`, `nose`, `nose_bridge`, `nose_base`, `brow_R` / `brow_L`)."""
    load()
    return dict(_STATE["features"])


NAPE_M = 0.008  # behind the ears a scalp reaches this far above neck01's head (the template's: 0.760 m; the fixtures' sculpt
#                 hair met the nape at 0.767 and 0.781)


def scalp_room() -> np.ndarray:
    """The skin vertices where a scalp can be (hair can grow), measured on the carrier as designed (its middle phenotype, where
    the regions are measured), so it holds for any solved skin on its topology: the head's and the neck's skin without the ears,
    the eyes and their lids, the lips, the mouth and the face (the front of the head below the forehead); in front of the ears'
    back no lower than the ears' lowest point (the cheeks and the jaw a bob lies against are not scalp), behind them down to the
    nape (NAPE_M above neck01's head)."""
    c = load()
    if "scalp_room" in _STATE:
        return _STATE["scalp_room"]
    T = _STATE["template"]
    heads = _default_rest(model())[1]
    R = c.regions
    ids = np.intersect1d(np.union1d(R["head"], R["neck"]), R["skin"])
    for name in ("ear_l", "ear_r", "eye_l", "eye_r", "lips", "mouth", "face"):
        ids = np.setdiff1d(ids, R[name])
    ears = T[np.union1d(R["ear_l"], R["ear_r"])]
    front = T[ids, 2] > ears[:, 2].min()
    low = np.where(front, ears[:, 1].min(), heads[c.bones.index("neck01"), 1] + NAPE_M)
    _STATE["scalp_room"] = np.ascontiguousarray(ids[T[ids, 1] >= low])
    return _STATE["scalp_room"]


def mirror_bone(name: str) -> str:
    """The bone's other side (`x.L` <-> `x.R`); a middle bone is its own mirror."""
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name


# ---------------------------------------------------------------------------------------------------------------- posing


def _phenotype(fit: dict) -> dict[str, float]:
    given = fit.get("phenotype") or {}
    unknown = sorted(set(given) - set(PHENOTYPES))
    if unknown:
        raise ValueError(f"Unknown phenotype {', '.join(unknown)}; the carrier's are {', '.join(PHENOTYPES)}.")
    out = dict(DEFAULT_PHENOTYPE)
    for k, v in given.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"The phenotype {k} must be a number from 0 to 1, not {v!r}.")
        out[k] = float(v)
    if out["age"] < ADULT_AGE:
        raise ValueError(f"The carrier is adult only: age must be at least {ADULT_AGE:.3f}.")
    return out


def _head_phenotype(fit: dict) -> dict[str, float] | None:
    """The head's own build (`headPhenotype`), checked like the body's; None when the fit has none."""
    given = fit.get("headPhenotype")
    if given is None:
        return None
    try:
        return _phenotype({"phenotype": given})
    except ValueError as error:
        raise ValueError(f"The head's build: {error}") from error


def _resolve(fit: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every bone's rotation (3, 3), length and girth, a left-out bone taking its parent's rotation."""
    carrier = load()
    given = fit.get("bones") or {}
    index = {b: i for i, b in enumerate(carrier.bones)}
    unknown = sorted(set(given) - set(index))
    if unknown:
        raise ValueError(f"Unknown bones in the fit: {', '.join(unknown[:5])}.")
    B = len(carrier.bones)
    rot = np.zeros((B, 3, 3))
    length = np.ones(B)
    girth = np.ones(B)
    for j, name in enumerate(carrier.bones):
        entry = given.get(name)
        p = carrier.parents[j]
        if entry is not None and entry.get("rotation") is not None:
            r = np.asarray(entry["rotation"], np.float64)
            if r.shape != (3, 3) or not np.all(np.isfinite(r)):
                raise ValueError(f"The rotation of {name} must be a 3x3 matrix.")
            rot[j] = r
        else:
            rot[j] = rot[p] if p >= 0 else np.eye(3)
        if entry is not None:
            length[j] = float(entry.get("length", 1.0))
            girth[j] = float(entry.get("girth", 1.0))
            if not (0.05 <= length[j] <= 20.0 and 0.05 <= girth[j] <= 20.0):
                raise ValueError(f"The length and girth of {name} must be from 0.05 to 20.")
    return rot, length, girth


def depth_axes(axes: np.ndarray) -> np.ndarray:
    """Each bone's depth direction at rest: the front (+z) made square to its axis, unit; zero where the bone runs nearly
    front to back (a foot, a toe), whose depth is its length."""
    z = np.array([0.0, 0.0, 1.0])
    d = z[None, :] - (axes @ z)[:, None] * axes
    n = np.linalg.norm(d, axis=1)
    return np.where(n[:, None] > 0.3, d / np.maximum(n, 1e-12)[:, None], 0.0)


def _depths(fit: dict, girth: np.ndarray) -> np.ndarray:
    """Every bone's depth scale (its girth where the fit gives none)."""
    carrier = load()
    given = fit.get("bones") or {}
    depth = girth.copy()
    for j, name in enumerate(carrier.bones):
        entry = given.get(name)
        if entry is not None and entry.get("depth") is not None:
            depth[j] = float(entry["depth"])
            if not 0.05 <= depth[j] <= 20.0:
                raise ValueError(f"The depth of {name} must be from 0.05 to 20.")
    return depth


def pose_arrays(fit: dict) -> tuple[Posed, dict[str, np.ndarray]]:
    """`pose(fit)` with the rest model it was posed from (vertices, heads, frames, lengths) and the per-bone maps."""
    carrier = load()
    if fit.get("carrier", NAME) != NAME:
        raise ValueError(f"The fit is for {fit.get('carrier')!r}, not {NAME}.")
    head = _head_phenotype(fit)
    rest = rest_skeleton(_phenotype(fit), head) if head is not None else _rest(_phenotype(fit))
    rot, length, girth = _resolve(fit)
    depth = _depths(fit, girth)
    frames, rh, axes = rest["frames"], rest["heads"], rest["axes"]
    outer = np.einsum("bi,bj->bij", axes, axes)
    scale_local = girth[:, None, None] * np.eye(3)[None] + (length - girth)[:, None, None] * outer
    if np.any(depth != girth):
        d = depth_axes(axes)
        scale_local = scale_local + (depth - girth)[:, None, None] * np.einsum("bi,bj->bij", d, d)
    lin = np.einsum("bij,bjk->bik", rot, scale_local)  # D_j A_j
    heads = np.zeros_like(rh)
    for j, p in enumerate(carrier.parents):
        heads[j] = rh[j] if p < 0 else heads[p] + lin[p] @ (rh[j] - rh[p])
    tails = heads + np.einsum("bij,bj->bi", lin, axes * rest["lengths"][:, None])
    W = carrier.weights.astype(np.float64)
    V = rest["vertices"]
    out = np.zeros_like(V)
    share = rest.get("share")
    for j in np.where(W.max(axis=0) > 0)[0]:
        w = W[:, j]
        nz = np.nonzero(w)[0]
        if share is None:
            out[nz] += w[nz, None] * (heads[j] + (V[nz] - rh[j]) @ lin[j].T)
        else:  # each vertex's offset from the bone in its own build (the head's or the body's, blended across the neck)
            k = share[nz, None]
            anchor = (1.0 - k) * rest["heads_body"][j] + k * rest["heads_head"][j]
            out[nz] += w[nz, None] * (heads[j] + (V[nz] - anchor) @ lin[j].T)
    s = float(fit.get("scale", 1.0))
    if not 0.01 <= s <= 100.0:
        raise ValueError("The fit's scale must be from 0.01 to 100.")
    t = np.asarray(fit.get("translation", [0.0, 0.0, 0.0]), np.float64)
    matrices = np.tile(np.eye(4), (len(rot), 1, 1))
    matrices[:, :3, :3] = np.einsum("bij,bjk->bik", rot, frames)
    matrices[:, :3, 3] = heads * s + t
    posed = Posed(vertices=out * s + t, heads=heads * s + t, tails=tails * s + t, matrices=matrices)
    return posed, {"rest": rest, "linear": lin, "scale": s, "translation": t}


def pose(fit: dict) -> Posed:
    """The carrier posed by a fit (deterministic; the only reader of fit.json)."""
    return pose_arrays(fit)[0]


# ---------------------------------------------------------------------------------------------------------------- default fits


def pose_rotations(phenotype: dict[str, float], arm_deg: float = 90.0, *, leg_x: tuple[float, float] | None = None,
                   arms: dict[str, np.ndarray] | None = None, palms: dict[str, np.ndarray] | None = None,
                   hands: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """World rotations of the bones that make the standing pose: arms straight `arm_deg` from hanging (or along `arms[side]`,
    a direction per side "L"/"R"), palms down for a T and toward the body for an A (or facing `palms[side]`), the hand along
    the arm (or `hands[side]`), the fingers as the carrier holds them at rest (they turn with the wrist, so the hand
    moves as one rigid piece and its skinning cannot fold the knuckles), legs straight (ankles over `leg_x` when given, else under
    the hips), feet flat with the toes forward."""
    carrier = load()
    rest = _rest({**DEFAULT_PHENOTYPE, **phenotype})
    index = {b: i for i, b in enumerate(carrier.bones)}
    H, Fr = rest["heads"], rest["frames"]
    head = lambda n: H[index[n]]  # noqa: E731
    turn: dict[str, np.ndarray] = {}
    a = math.radians(arm_deg)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        d = np.array([sign * math.sin(a), -math.cos(a), 0.0]) if arms is None else _unit(arms[side])
        turn[f"upperarm01.{side}"] = swing(_unit(head(f"lowerarm01.{side}") - head(f"upperarm01.{side}")), d)
        fore = swing(_unit(head(f"wrist.{side}") - head(f"lowerarm01.{side}")), d)
        # the palm: down for a T, toward the body for an A (the normal in the frontal plane, below the arm)
        h = d if hands is None else _unit(hands[side])
        n = np.array([-sign * (-h[1]), -abs(h[0]), 0.0]) if palms is None else np.asarray(palms[side], np.float64)
        n = _unit(n - (n @ h) * h) if np.linalg.norm(n - (n @ h) * h) > 1e-6 else np.array([0.0, -1.0, 0.0])
        wrist = head(f"wrist.{side}")
        f0 = _unit(head(f"finger3-1.{side}") - wrist)
        u = head(f"finger2-1.{side}") - head(f"finger5-1.{side}")
        t0 = _unit(u - (u @ f0) * f0)
        rest_frame = np.stack([f0, t0, sign * np.cross(f0, t0)], axis=1)
        t = sign * np.cross(n, h)
        hand = np.stack([h, t, n], axis=1) @ rest_frame.T
        phi = twist(hand @ fore.T, d)
        turn[f"lowerarm01.{side}"] = axis_angle(d, TWIST_LOWERARM01 * phi) @ fore
        turn[f"lowerarm02.{side}"] = axis_angle(d, TWIST_LOWERARM02 * phi) @ fore
        turn[f"wrist.{side}"] = hand
        hip, knee, ankle = (head(f"{b}.{side}") for b in ("upperleg01", "lowerleg01", "foot"))
        x = hip[0] if leg_x is None else (leg_x[0] if side == "L" else leg_x[1])
        length = float(np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee))
        sin = max(-0.8, min(0.8, (x - hip[0]) / length))
        leg = np.array([sin, -math.sqrt(1.0 - sin * sin), 0.0])
        turn[f"upperleg01.{side}"] = swing(_unit(knee - hip), leg)
        turn[f"lowerleg01.{side}"] = swing(_unit(ankle - knee), leg)
        toe = head(f"toe3-1.{side}") - ankle
        turn[f"foot.{side}"] = axis_angle(np.array([0.0, 1.0, 0.0]), -math.atan2(toe[0], toe[2]))
    return turn


def bones_entry(turn: dict[str, np.ndarray], lengths: dict[str, float] | None = None,
                 girths: dict[str, float] | None = None, depths: dict[str, float] | None = None) -> dict[str, dict]:
    carrier = load()
    out: dict[str, dict] = {}
    rot = {}
    for j, name in enumerate(carrier.bones):
        p = carrier.parents[j]
        r = turn.get(name)
        if r is None:
            r = rot[carrier.bones[p]] if p >= 0 else np.eye(3)
        rot[name] = r
        out[name] = {"rotation": [[round(float(x), 9) for x in row] for row in r],
                     "length": float((lengths or {}).get(name, 1.0)), "girth": float((girths or {}).get(name, 1.0))}
        if name in (depths or {}):
            out[name]["depth"] = float(depths[name])
    return out


def place(fit: dict, *, heel_z: bool = True) -> dict:
    """The fit with its translation set so the body stands on y = 0, x centred between the heels and z = 0 at the heels' back."""
    fit = dict(fit)
    fit["translation"] = [0.0, 0.0, 0.0]
    posed = pose(fit)
    carrier = load()
    v = posed.vertices
    feet = np.union1d(carrier.regions["foot_l"], carrier.regions["foot_r"])
    heel_l = v[carrier.regions["foot_l"]]
    heel_r = v[carrier.regions["foot_r"]]
    x = 0.5 * (float(heel_l[np.argmin(heel_l[:, 2]), 0]) + float(heel_r[np.argmin(heel_r[:, 2]), 0]))
    z = float(v[feet, 2].min()) if heel_z else 0.0
    fit["translation"] = [-x, -float(v[carrier.regions["skin"], 1].min()), -z]
    return fit


def default_fit(height_m: float = 1.62, pose: str = "t") -> dict:
    """The carrier at Anny's middle phenotype (adult), standing in a T or an A pose, scaled to `height_m` and placed in the
    character frame (a fit.json value)."""
    if pose not in POSES:
        raise ValueError(f"The pose must be one of {', '.join(POSES)}, not {pose!r}.")
    if not 0.3 <= float(height_m) <= 3.0:
        raise ValueError("height_m must be from 0.3 to 3.")
    turn = pose_rotations(DEFAULT_PHENOTYPE, POSES[pose])
    fit = {"schema": SCHEMA, "carrier": NAME, "pose": pose, "armDeg": POSES[pose], "phenotype": dict(DEFAULT_PHENOTYPE),
           "bones": bones_entry(turn), "scale": 1.0, "translation": [0.0, 0.0, 0.0]}
    v = globals()["pose"](fit).vertices[load().regions["skin"]]
    fit["scale"] = float(height_m) / float(v[:, 1].max() - v[:, 1].min())
    return place(fit)
