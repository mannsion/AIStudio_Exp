"""The skin solve (`docs/grow.md`, Skin): the carrier's vertices are the unknown, held to the mold where it is trusted, to the
fitted carrier (the prior P) where it is not, and fair everywhere.

    E(V) = sum_i a_i w_i |v_i - t_i|^2 + l_pull sum_j a_j |b_j V - s_j|^2 + l_shape (V-P)' C (V-P) + l_fair (V-P)' C M^-1 C (V-P)
           + l_sym |V - mirror(V)|^2 + l_lm sum_k |mean(v in feature k) - p_k|^2

- t_i: the mold's closest point to skin vertex i, projected onto the mold's tangent plane there (point to plane, with a quarter
  of point to point so nothing slides); s_j: sampled mold points pulled onto the skin's closest point (b_j its barycentric row),
  so volume the prior lacks (a bust, a calf) is reached. a: vertex areas over their mean.
- C: the prior's cotangent Laplacian (weights floored at 0), M its Voronoi mass over its mean, both weighted by region
  (STIFFNESS: the face is held more loosely, so it takes the mold's face at a finer scale). The regularisers act on the
  offset V - P: the offset is smooth (membrane, scale `alpha`) and fair (thin plate, scale `beta`), so the carrier's detail
  survives where trust is low and the mold decides where it is high. Lengths set the weights: l_shape = (alpha / h)^2,
  l_fair = (beta / h)^4 with h the mean edge length.
- Trust w_i = the region's base (BASE_TRUST) x what is measured: normal agreement, distance within the pass's reach, the mold's
  ridges (a mold face whose normal leaves its smoothed neighbourhood: the underwear's edges) and hair (mold above the shoulders
  more than HAIR_OUT outside the head prior, or facing into it) count zero, and a Huber reweighting of the plane residual.
- Where a triangle folds (turns against the prior's) or the skin passes through itself where the prior does not (lip on lip and
  lid on lid are a closed mouth and eye, not a fold), the regularisers there are stiffened by REPAIR_STIFFEN and the final
  scale is solved again (at most REPAIRS rounds), so a feature the mold lacks shrinks as far as it can without folding.
- Symmetry holds a vertex to its mirror only where the mold agrees (its targets mirror within SYM_TOLERANCE).
- Coarse to fine: PASSES passes; beta falls from BETA_START to the final scale set by `fairness`, the reach from REACH_START to
  REACH_END; correspondences are recomputed each pass. Each coordinate is one sparse solve (the symmetry rows only change sign
  with the coordinate).

The inner parts (eyeballs, tongue) move with the mean offset of the skin around them. `detail` subdivides twice (Loop) and raises
the trusted vertices along their normals by the mold's relief where a hit is near and agrees, cleaned as `grow/relief.py` cleans
it (the solve's own offset taken out, faded toward what was not measured and the held parts), so it has no steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

from anatomy.grow import carrier
from anatomy.math.laplacian import edge_weights, mass

BASE_TRUST = {  # applied in order: a later region overrides an earlier one
    "skin": 1.0, "head": 0.8, "face": 1.0, "scalp": 0.6, "neck": 1.0, "torso": 1.0, "breast_l": 1.0, "breast_r": 1.0,
    "arm_l": 1.0, "arm_r": 1.0, "leg_l": 1.0, "leg_r": 1.0, "armpit_l": 0.3, "armpit_r": 0.3, "crotch": 0.3,
    "foot_l": 0.25, "foot_r": 0.25, "hand_l": 0.0, "hand_r": 0.0, "fingers_l": 0.0, "fingers_r": 0.0, "toes_l": 0.0,
    "toes_r": 0.0, "ear_l": 0.5, "ear_r": 0.5, "lips": 0.1, "eye_l": 0.0, "eye_r": 0.0, "mouth": 0.0,
    "eye_socket_l": 0.0, "eye_socket_r": 0.0,
}
AGREE = {"face": 0.0, "head": 0.0}  # the least normal agreement (cos) a correspondence needs by region (0.3 elsewhere)
# the regularisers' weight by region (1 elsewhere), blended across STIFFNESS_RINGS rings so no seam creases: the face follows
# the mold at a finer scale; the lip seam, the lid margins, the mouth and the eye sockets keep the carrier's shape; hands and
# toes move as one piece with the wrist and the foot (their offset is held near constant)
STIFFNESS = {"head": 0.1, "face": 0.05, "lips": 2.0, "eye_l": 2.0, "eye_r": 2.0, "mouth": 2.0, "eye_socket_l": 2.0,
             "eye_socket_r": 2.0, "ear_l": 4.0, "ear_r": 4.0, "hand_l": 40.0, "hand_r": 40.0, "toes_l": 10.0, "toes_r": 10.0}
EAR_QUIET = 4  # rings about an ear where the face's data keeps its area's weight (the goblin's long ears' tips went 1.4 to 9 mm off with it)
FACE_DATA = 10.0  # the face's and head's data weigh this many times their area's share: a face drawn at 4.4 times the detail has a twentieth of a
# body vertex's mass, and against regularisers that do not shrink with it the carrier's nose, brow and jaw were kept (Mara's brow 41 % and outline 43 %
# off the sculpt before this, 4 and 2 after)
STIFFNESS_NOSE = 0.01  # the nose's (carrier.features `nose`): a nose is the feature that differs most between kinds of face
STIFFNESS_RINGS = 3
CAP_WEIGHT = 20.0  # the cranium under a tight cap (`cranium_cap`) is held to its placed form this hard (CRANIUM_WEIGHT otherwise): it is the sculpt's own skull
MOLD_THIN = 0.0015  # metres: a sculpt slab thinner than this is a flap, not surface (0.15 to 0.7 % of the five fixtures' head
# faces, under 4 cm²; a goblin's ear blade, 2 to 3 mm thick, is not)
HAIR_MIN = 0.005  # the scalp lies at least this far inside the hair's surface (thin hair a sculpt paints on is still hair)
CRANIUM_WEIGHT = 4.0  # how hard the cranium under the hair is held to its placed form (`cranium`): four trusted vertices' data,
# so the bare head about it never drags it out through the hair (at 1 it kept the form within 4.6 and 5.6 mm, up to 1.5 mm out)
HAIR_STIFFNESS = 8.0  # the regularisers' weight on the scalp under the hair
HAIR_REACH_SCALP = 0.04  # metres: a head vertex whose nearest mold point is hair this near is under the hair
HAIR_RINGS = 6  # rings over which the scalp's stiffness blends into the face's
EAR_RISE = 0.5  # the mold's ear tip rises above the ear's root at least this share of the carrier's tip's rise
EAR_FORWARD = 0.015  # metres: the mold's ear tip lies at most this far in front of the carrier's
EAR_CLEAR = 0.01  # metres: a mold point this near the hair is the hair's edge, never an ear's tip
SMOOTH_ROUNDS = 40
FEATURE_SIDE = 0.025  # metres to each side of the middle line where a feature's protrusion is measured from
FEATURE_SCALE = (0.3, 1.0)  # a feature's relief may shrink to a stylised one (a bigger one is grown by the data)
MOUTH_SCALE = (0.4, 1.0)
MOUTH_BAG_ROOM = (0.04, 0.018, 0.03)  # the most room the mouth's bag takes behind the seam, above it and below it (metres) ...
MOUTH_BAG_LEAST = 0.004  # ... and the least, where the sculpt has none (a face thinner than a lip)
MOUTH_BAG_NOSE = 0.003  # metres: the bag's top stays this far under the nose's base
MOUTH_BAG_CLEAR = 0.003  # the bag stays this far inside the sculpt
MOUTH_BAG_BACK = 0.006  # the room is measured from a point this far behind the lips' seam
MOUTH_RING = 0.03  # metres about the mouth's middle (seen from the front) where the face's depth sets the mouth's
MOUTH_DEPTH = 0.015  # the mouth moves at most this far in depth  # a stylised mouth is drawn no wider than a realistic one
EAR_SLACK = 0.005
EAR_SCALE = (0.7, 3.0)  # an ear's scale when the pictures' colours told hair from skin (a goblin's long ear is skin)
EAR_SCALE_SHAPE = (0.7, 1.2)  # ... and when only the head's shape did (a strand beside the face may look like an ear)
EAR_FADE = 2
EAR_FREE = 0.15  # an ear takes its scale and turn fully from this share of the way from its root to its tip
NOSE_REACH = 0.05
NOSE_WING_DROP = 0.012
NOSE_HALF = 0.02  # metres: the nose's weight falls off across the face over this  # the nostrils' wings sit this far below the nose tip on the carrier
NOSE_WIDTH_SCALE = (0.5, 2.0)
WING_PER_NOSTRIL = 1.6  # a nose's width between its wings over the spacing of its nostrils' middles  # metres from the nose tip that count as the nose (the bridge up to the brow)  # the skin stays at least this far inside any hair
TRUSTED = ("torso", "breast_l", "breast_r", "arm_l", "arm_r", "leg_l", "leg_r", "neck")  # where deviation is gated
LEVELS = 5  # stiffness levels, coarse to fine
INNER = 2  # solves per level (correspondences and robust weights recomputed before each)
FINAL = 2  # extra solves at the final stiffness
PASSES = LEVELS * INNER + FINAL
REPAIRS = 8  # at most this many stiffen-and-solve-again rounds where the skin folded
REPAIR_STIFFEN = 10.0
REPAIR_EASE = 0.3
BETA_START = 0.08
REACH_START = 0.05
REACH_END = 0.015
FACE_REACH = 0.05
FACE_HUBER = 0.012
HUBER = 0.003
HAIR_OUT = 0.008
HAIR_CROWN_OUT = 0.0015
RIDGE = (0.04, 0.16)  # 1 - cos(normal, smoothed normal): trust falls from 1 to 0 across this range
RIDGE_SPREAD = 4
SYM_TOLERANCE = 0.004
HAIR_VOXEL = 0.002
HAIR_CORE = 0.0015  # mold this far outside the skin, touching hair faces, is hair
HAIR_TUCK = 0.002  # the hair closes this far under the skin
HAIR_REACH = 0.012  # ... within this distance of the hair's core
HAIR_LEAST_M3 = 0.0002  # less hair than this (0.2 L) is none
HAIR_FAIR = 2  # voxels of closing and opening that fair the hair's edge
HAIR_CRUMB = 0.02  # hair pieces smaller than this share of the largest are crumbs
HAIR_FACES = 60_000
CAP_VOXEL = 0.001  # metres: the hair of a head sculpted on its own is a cap a few millimetres thick: drawn in finer voxels,
CAP_CORE = 0.0005  # its core starts this far outside the skin (the skull lies CAP_THICKNESS inside the hair's surface),
CAP_SHEET = 0.0015  # (metres: a hair sheet's own thickness as a solid)
CAP_FAIR = 1  # and only closed (an opening would erase a cap thinner than its radius)
PULL_SAMPLES = 60_000
LANDMARK_WEIGHT = 40.0
EYE_RING_SCALE = (0.7, 2.5)  # the lids' scale across, the mold's eye width over the carrier's opening
EYE_RING_WEIGHT = 2.0
EYE_SPHERE = 0.6  # the eyeball behind the lids: radius over the eye's width
LIP_SEAM_WEIGHT = 20.0
HOLD_WEIGHT = 100.0  # a vertex held where the solve started (the mouth, placed as one piece): a hundred trusted vertices' pull
SEAT_WEIGHT = 1.0  # a seated eye's outer lid (share under 1) is held as lightly as one trusted vertex's data, by its share:
# the sculpt about the eye (the brow, the cheek, the nose's bridge) decides it
HOLD_SEAM = 0.004  # metres from the lips' seam over which the hold rises to full ...
HOLD_LIGHT = 0.02  # ... from this share of it at the seam itself
LIP_GAP = 0.15  # the share of the prior's up-and-down gap between the lip margins kept (so they never cross)
FEATURES = ("nose_tip", "mouth", "eye_L", "eye_R")  # the chin follows the mold's surface (a point pull makes it a V)


@dataclass
class Settings:
    fairness: float = 0.5
    symmetry: float = 0.5
    detail: bool = True

    @property
    def beta(self) -> float:
        """The final thin-plate scale: the size below which the mold's relief is not followed."""
        return 0.004 + 0.018 * self.fairness


@dataclass
class Mold:
    V: np.ndarray
    F: np.ndarray
    face_normals: np.ndarray = field(init=False)
    ridge: np.ndarray = field(init=False)  # per face 0..1
    hair: np.ndarray = field(init=False)  # per face bool
    face: np.ndarray = field(init=False)  # per face bool: the face as seen (`face_patch`), never hair
    skin_seen: np.ndarray | None = field(init=False, default=None)  # per face bool: shown as skin by the pictures' colours
    eye: np.ndarray = field(init=False)  # per face bool: the sculpt's eye (`face.eye_faces`), never followed
    thin: np.ndarray = field(init=False)  # per face bool: a slab thinner than MOLD_THIN (a flap, a fin), never followed
    scene: object = field(init=False)

    def __post_init__(self):
        import open3d as o3d

        self.V = np.asarray(self.V, np.float64)
        self.F = np.asarray(self.F, np.int64)
        tri = self.V[self.F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.face_area = 0.5 * np.linalg.norm(fn, axis=1)
        self.face_normals = fn / np.maximum(2.0 * self.face_area[:, None], 1e-30)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(self.V.astype(np.float32)), o3d.core.Tensor(self.F.astype(np.uint32)))
        self.ridge = ridge_score(self.V, self.F, self.face_normals)
        self.hair = np.zeros(len(self.F), bool)
        self.face = np.zeros(len(self.F), bool)
        self.eye = np.zeros(len(self.F), bool)
        # a slab: the ray in from a face's middle leaves the solid again within MOLD_THIN (a flap on a nose, a lid's rim
        # standing off an eye: no skin is that thin; an ear's blade, 2 mm and more, is followed)
        middle = self.V[self.F].mean(axis=1)
        rays = np.concatenate([middle - 1e-5 * self.face_normals, -self.face_normals], axis=1).astype(np.float32)
        self.thin = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy() < MOLD_THIN

    def shoot(self, P: np.ndarray, N: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """For each point, the nearest hit within `reach` along +N or -N whose face looks the same way as N (cos > 0.3), and
        its face id (-1 where there is none)."""
        import open3d as o3d

        best = np.full(len(P), np.inf)
        signed = np.zeros(len(P))
        face = np.full(len(P), -1, np.int64)
        for sign in (1.0, -1.0):
            rays = np.concatenate([P, sign * N], axis=1).astype(np.float32)
            hit = self.scene.cast_rays(o3d.core.Tensor(rays))
            th = hit["t_hit"].numpy().astype(np.float64)
            f = hit["primitive_ids"].numpy().astype(np.int64)
            ok = np.isfinite(th) & (th < reach)
            ok &= np.einsum("ij,ij->i", self.face_normals[np.where(ok, f, 0)], N) > 0.3
            better = ok & (th < best)
            best[better] = th[better]
            signed[better] = sign * th[better]
            face[better] = f[better]
        return P + signed[:, None] * N, face

    def closest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import open3d as o3d

        out = self.scene.compute_closest_points(o3d.core.Tensor(np.asarray(P, np.float32)))
        return out["points"].numpy().astype(np.float64), out["primitive_ids"].numpy().astype(np.int64)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def adjacency(n: int, F: np.ndarray) -> sp.csr_matrix:
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def ridge_score(V: np.ndarray, F: np.ndarray, face_normals: np.ndarray, rounds: int = 12) -> np.ndarray:
    """Per face, 0..1: how far its normal leaves the normal of its neighbourhood (vertex normals averaged over `rounds` rings).
    A seam, a fold or an edge of cloth scores high; a smooth body form scores 0."""
    n = vertex_normals(V, F)
    A = adjacency(len(V), F)
    deg = np.asarray(A.sum(axis=1)).ravel()
    smooth = n.copy()
    for _ in range(rounds):
        smooth = (A @ smooth + smooth) / (deg + 1.0)[:, None]
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-30)
    face_smooth = smooth[F].mean(axis=1)
    face_smooth /= np.maximum(np.linalg.norm(face_smooth, axis=1, keepdims=True), 1e-30)
    dev = 1.0 - np.einsum("ij,ij->i", face_normals, face_smooth)
    score = np.clip((dev - RIDGE[0]) / (RIDGE[1] - RIDGE[0]), 0.0, 1.0)
    # spread over RIDGE_SPREAD rings (by the faces' corners), so the strip between two folds of cloth is not trusted either
    per_vertex = np.zeros(len(V))
    np.maximum.at(per_vertex, F.ravel(), np.repeat(score, 3))
    for _ in range(RIDGE_SPREAD):
        per_vertex = np.maximum(per_vertex, (A @ per_vertex) / np.maximum(deg, 1.0))
    return np.maximum(score, per_vertex[F].mean(axis=1))


def base_trust(c: carrier.Carrier) -> np.ndarray:
    w = np.zeros(len(c.weights))
    for name, value in BASE_TRUST.items():
        if name in c.regions:
            w[c.regions[name]] = value
    return w


LID_TRUST = (0.001, 0.005)  # metres from a lid's rim or the lip line: the mold's trust rises from none to full across this
NOSTRIL_REACH = 0.005  # metres about each nostril where the mold is not followed (a sculpt's nostril is a smudge)


def face_trust(c: carrier.Carrier, prior: np.ndarray) -> np.ndarray:
    """The region trust when the pictures hold the face (`base_trust` otherwise): the face and its lids follow the mold fully
    but at the edges a sculpt cannot make (within LID_TRUST of a lid's rim the trust falls to none, and within NOSTRIL_REACH
    of a nostril); the lips keep their base trust (a sculpt's mouth is a smooth bump with a painted line: their depth is the
    carrier's profile, posed to the picture's thickness by `face.shape_lips`); the eye sockets and the mouth's inside none."""
    from scipy.spatial import cKDTree

    w = base_trust(c)
    feats = carrier.features()
    for region, edge in (("eye_l", feats["eye_opening_L"]), ("eye_r", feats["eye_opening_R"])):
        ids = np.setdiff1d(c.regions[region], np.concatenate([c.regions["eye_socket_l"], c.regions["eye_socket_r"], c.regions["mouth"]]))
        d, _ = cKDTree(prior[np.asarray(edge, np.int64)]).query(prior[ids])
        w[ids] = np.clip((d - LID_TRUST[0]) / (LID_TRUST[1] - LID_TRUST[0]), 0.0, 1.0)
    face = c.regions["face"]
    d, _ = cKDTree(prior[feats["nostrils"]]).query(prior[face])
    w[face[d < NOSTRIL_REACH]] = 0.0
    return w


def face_patch(mold: Mold, landmarks: dict, levels: dict, step: float = 0.001, jump: float = 0.0025,
               yaws: tuple[float, ...] = (0.0, 35.0, -35.0)) -> int:
    """Marks the face as it is seen: from the front and turned `yaws` degrees each way, an orthographic depth image of the head
    (`step` pixels) is flooded from the nose tip across neighbours whose depth differs by less than `jump` (hair hanging in front
    of the face, the jaw's outline and the bangs' edge are steps, so the flood stops there), between the neck and the top of the
    face. The faces hit inside the flood are the face (never hair). Returns their number."""
    import open3d as o3d
    from scipy.ndimage import label

    nose = np.asarray(landmarks["nose_tip"]["p"], np.float64)
    low = float(landmarks.get("neck", landmarks["chin"])["p"][1])
    high = float(levels.get("face_end", nose[1] + 0.06)) + 0.01
    for yaw in yaws:
        a = np.radians(yaw)
        d = np.array([np.sin(a), 0.0, np.cos(a)])  # where the camera is
        right = np.array([np.cos(a), 0.0, -np.sin(a)])
        us = np.arange(-0.16, 0.16 + step / 2, step)
        vs = np.arange(low, high + step / 2, step)
        gu, gv = np.meshgrid(us, vs)
        centre = np.array([0.0, 0.0, nose[2] - 0.08])
        origin = centre + d * 0.6 + gu[..., None] * right + gv[..., None] * np.array([0.0, 1.0, 0.0])
        rays = np.concatenate([origin.reshape(-1, 3), np.broadcast_to(-d, (origin.size // 3, 3))], axis=1).astype(np.float32)
        hit = mold.scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy().astype(np.float64).reshape(gu.shape)
        fid = hit["primitive_ids"].numpy().astype(np.int64).reshape(gu.shape)
        ok = np.isfinite(t)
        # a pixel joins its neighbour only across a small depth step: label the pixels cut along every large step
        edge = np.zeros_like(ok)
        edge[:, 1:] |= ok[:, :-1] & ok[:, 1:] & (np.abs(np.diff(t, axis=1)) >= jump)
        edge[1:, :] |= ok[:-1, :] & ok[1:, :] & (np.abs(np.diff(t, axis=0)) >= jump)
        regions, _ = label(ok & ~edge)
        rel = nose - centre
        pu, pv = float(rel @ right), float(nose[1])
        iu, iv = int(round((pu - us[0]) / step)), int(round((pv - vs[0]) / step))
        if not (0 <= iv < len(vs) and 0 <= iu < len(us)):
            continue
        window = regions[max(iv - 3, 0):iv + 4, max(iu - 3, 0):iu + 4]
        seeds = window[window > 0]
        if not len(seeds):
            continue
        seed = int(np.bincount(seeds).argmax())
        mold.face[np.unique(fid[regions == seed])] = True
    return int(mold.face.sum())


def mark_hair(mold: Mold, prior: np.ndarray, faces: np.ndarray, above: float, head: np.ndarray | None = None,
              crown: float | None = None) -> int:
    """Marks the mold's hair: faces above `above` whose closest prior face is a `head` face (head and neck; every face when
    None), lying more than HAIR_OUT outside the prior (the head as the carrier has it) or more than 2 mm outside and facing
    into it (the inside of a hair shell). Above `crown` (just over the eye line) a head face more than HAIR_CROWN_OUT outside the
    prior is hair too (hair lying close on the skull); a bald head, on the prior, is not. Returns the number of hair faces."""
    import open3d as o3d

    centre = mold.V[mold.F].mean(axis=1)
    pick = np.where(centre[:, 1] > above)[0]
    if not len(pick):
        return 0
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(prior.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    out = scene.compute_closest_points(o3d.core.Tensor(centre[pick].astype(np.float32)))
    q = out["points"].numpy().astype(np.float64)
    pn = out["primitive_normals"].numpy().astype(np.float64)
    s = np.einsum("ij,ij->i", centre[pick] - q, pn)
    facing = np.einsum("ij,ij->i", mold.face_normals[pick], pn)
    hair = (s > HAIR_OUT) | ((s > 0.002) & (facing < -0.2))
    if crown is not None:  # over the eye line, the mold standing off the head prior at all is hair (a bald head is not)
        hair |= (centre[pick, 1] > crown) & (s > HAIR_CROWN_OUT)
    hair &= ~mold.face[pick]
    if head is not None:
        hair &= head[out["primitive_ids"].numpy().astype(np.int64)]
    mold.hair[pick[hair]] = True
    return int(hair.sum())


@dataclass
class Result:
    vertices: np.ndarray  # (N, 3) every carrier vertex
    trust: np.ndarray  # (N,)
    deviation: np.ndarray  # (N,) signed distance to the mold along its normal (m); NaN where it was not measured
    passes: list[dict]
    cranium: dict = field(default_factory=dict)  # the cranium under the hair (`cranium`'s numbers), empty without hair


def scalp_stiffness(log_rho: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The regularisers' log weight raised toward the scalp's (HAIR_STIFFNESS) by `share` (0 to 1: how far under and near the hair a vertex
    is): none where the share is 0, so the bare face keeps its own (a maximum with log(HAIR_STIFFNESS) x share lifted every weight under 1 to 1
    there, on any mold with hair)."""
    share = np.clip(share, 0.0, 1.0)
    return (1.0 - share) * log_rho + share * np.log(HAIR_STIFFNESS)


CRANIUM_RINGS = 6  # rings about the hair's edge whose bare head places the cranium under the hair
CRANIUM_REACH = 0.015  # metres: a ring vertex's mold point counts only this near (and not hair)
CRANIUM_SCALE = (0.85, 1.15)  # the cranium's scale on each axis stays within these
CRANIUM_KEEP = 0.05  # how firmly each scale is held at 1, a share of the ring's own spread
CRANIUM_ROUNDS = 6  # rounds pushing the cranium inside the hair where it pokes out ...
CRANIUM_POKE = 4.0  # ... each poking vertex weighing this many ring vertices
CRANIUM_EASE = 6  # rings over which what is left poking out is eased in, as a broad dent


def cranium(mold: Mold, P: np.ndarray, F: np.ndarray, covered: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """The cranium under the hair: the fitted skull's own form (`P`, the carrier's head, round, never the hair's) on the
    `covered` vertices, placed by one scale per axis and a shift about the head so the bare head about the hair's edge (`ring`,
    their mold points within CRANIUM_REACH, not hair) is met, each scale held near 1 (CRANIUM_KEEP) and within
    CRANIUM_SCALE, and the whole of it at least HAIR_MIN inside the hair (the vertices poking out pulled in, CRANIUM_ROUNDS
    rounds): the head goes on under the hair as a head, sized by what is seen of it, and a bun, a cone of braids or a flat
    bob's top never shapes it. Returns the covered vertices' places (None without any) and {covered, ring, scale, shiftMm,
    insideMm: the least depth inside the hair's surface, shortShare: the share less than HAIR_MIN inside}."""
    import open3d as o3d

    if not len(covered):
        return None, {}
    N = vertex_normals(P, F)
    ids, q = ring, np.zeros((0, 3))
    if len(ids):
        q, f = mold.closest(P[ids])
        ok = ~mold.hair[f] & (np.linalg.norm(q - P[ids], axis=1) < CRANIUM_REACH)
        ids, q = ids[ok], q[ok]
    centre = P[np.concatenate([covered, ids])].mean(axis=0)
    scale, shift = np.ones(3), np.zeros(3)
    pulled: dict[int, np.ndarray] = {}  # covered vertices poking out of the hair: where they must be
    for _ in range(CRANIUM_ROUNDS + 1):
        rows = np.concatenate([ids, np.array(list(pulled), np.int64)])
        if len(rows) < 6:
            break
        targets = np.concatenate([q.reshape(-1, 3), np.array(list(pulled.values())).reshape(-1, 3)])
        wt = np.concatenate([np.ones(len(ids)), np.full(len(pulled), CRANIUM_POKE)])
        for k in range(3):
            a = P[rows, k] - centre[k]
            b = targets[:, k] - centre[k]
            keep = CRANIUM_KEEP * float((wt * a * a).sum())
            A = np.array([[float((wt * a * a).sum()) + keep, float((wt * a).sum())], [float((wt * a).sum()), float(wt.sum())]])
            rhs = np.array([float((wt * a * b).sum()) + keep, float((wt * b).sum())])
            s, t = np.linalg.solve(A, rhs)
            scale[k] = float(np.clip(s, *CRANIUM_SCALE))
            shift[k] = float(t + (s - scale[k]) * float((wt * a).sum()) / float(wt.sum()))
        X = centre + scale * (P[covered] - centre) + shift
        depth = -mold.scene.compute_signed_distance(o3d.core.Tensor(X.astype(np.float32))).numpy().astype(np.float64)
        short = np.where(depth < HAIR_MIN)[0]
        if not len(short):
            break
        for i in short:
            pulled[int(covered[i])] = X[i] - (HAIR_MIN - depth[i]) * N[covered[i]]
    X = centre + scale * (P[covered] - centre) + shift
    # where the hair lies closer on the head than one scale allows (braids, a parting), the form is eased in under it by a
    # broad smooth dent (the shortfall spread and smoothed over CRANIUM_EASE rings), never a vertex at a time
    A = adjacency(len(P), F)[covered][:, covered]
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for _ in range(CRANIUM_ROUNDS):
        depth = -mold.scene.compute_signed_distance(o3d.core.Tensor(X.astype(np.float32))).numpy().astype(np.float64)
        short = np.maximum(HAIR_MIN - depth, 0.0)
        if not short.any():
            break
        for _ in range(CRANIUM_EASE):
            short = np.maximum(short, (A @ short) / deg)
        for _ in range(CRANIUM_EASE):
            short = 0.5 * short + 0.5 * (A @ short) / deg
        X = X - short[:, None] * N[covered]
    depth = -mold.scene.compute_signed_distance(o3d.core.Tensor(X.astype(np.float32))).numpy().astype(np.float64)
    return X, {"covered": int(len(covered)), "ring": int(len(ids)), "scale": [float(s) for s in scale],
               "shiftMm": float(np.linalg.norm(shift) * 1000.0), "insideMm": float(depth.min() * 1000.0),
               "shortShare": float((depth < HAIR_MIN).mean())}


CAP_BACK = 0.06  # metres: the rays that read the hair cap start this far inside the prior's skull, outward along its normal
CAP_THICKNESS = 0.004  # metres: the hair a head sculpted on its own wears tied back is a cap this thick (the strands are thin sheets
# lying on the skull); the skull lies this far inside the hair's outer surface
CAP_REACH = 0.07  # metres: a ray's hit counts only this far from where it started (the prior's skull lies within this of the sculpt's)
CAP_SMOOTH = (16.0, 4.0, 1.0, 0.3, 0.1)  # the skull's offset is a membrane over the rings, this many times as stiff as one vertex's data, from the stiffest down
CAP_JUDGE = 3  # the first this many (stiffest) stages judge which hits are outliers; the finer ones only follow the rest
CAP_ROUNDS = 3  # reweighting rounds at each stiffness: a bun or a ponytail's base stands tens of millimetres off the cap and is let go
CAP_LIMIT = 0.006  # metres: a hit this far outside the field is on the way to a bun (weight falls as the square), this far inside a poke


def cranium_cap(mold: Mold, P: np.ndarray, F: np.ndarray, covered: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """The cranium under the hair of a head sculpted on its own (`graft.json`: the hair is tied back, a cap CAP_THICKNESS
    thick on the skull, every strand a thin sheet): the skull is where the sculpt says it is, not the fitted skull's own form.
    A ray from CAP_BACK inside each `covered` vertex (and each bare `ring` vertex about the hair's edge, which anchors the field)
    out along the prior's normal meets the sculpt's outer surface; the skull lies CAP_THICKNESS inside a hair hit and on a bare
    one. The offsets along the normals are fitted as one smooth field (a membrane, CAP_SMOOTH) by reweighting (CAP_ROUNDS): hits
    farther out than the field by more than CAP_LIMIT (a bun, a ponytail's base) and nearer in (a poke) count as the square
    of the share less, so the cap is followed and what stands on it is not. Returns the covered vertices' places (None without
    any) and {covered, ring, scale (1: none is fitted), shiftMm: the mean offset, insideMm, shortShare as `cranium`, hitShare:
    the covered vertices whose ray met the sculpt, bunShare: the share let go as standing off the cap}."""
    import open3d as o3d

    if not len(covered):
        return None, {}
    N = vertex_normals(P, F)
    ids = np.concatenate([covered, ring]).astype(np.int64)
    rays = np.concatenate([P[ids] - CAP_BACK * N[ids], N[ids]], axis=1).astype(np.float32)
    hit = mold.scene.cast_rays(o3d.core.Tensor(rays))
    th = hit["t_hit"].numpy().astype(np.float64)
    fid = np.where(np.isfinite(th), hit["primitive_ids"].numpy().astype(np.int64), 0)
    cap = np.where(mold.hair[fid], CAP_THICKNESS, 0.0)  # the hair over the skull at each ray (none on a bare hit)
    want = th - CAP_BACK  # the sculpt's outer surface along the normal from the prior
    ok = np.isfinite(th) & (np.abs(th - CAP_BACK) < CAP_REACH)
    A = adjacency(len(P), F)[ids][:, ids]
    L = (sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsc()
    s = np.full(len(ids), float(np.median(want[ok])) if ok.any() else 0.0)
    w = ok.astype(np.float64)
    for stage, smooth in enumerate(CAP_SMOOTH):  # coarse to fine: the broad shape first (a bun is an outlier against it), then the cap's own form
        for _ in range(CAP_ROUNDS if stage < CAP_JUDGE else 1):
            H = (sp.diags(w) + smooth * L + 1e-6 * sp.identity(len(ids))).tocsc()
            s = factorized(H)(w * np.where(ok, want, 0.0) + 1e-6 * s)
            if stage < CAP_JUDGE:  # what is an outlier is judged against the stiff fields only: a fine field creeps up a bun's flank
                r = np.where(ok, want - s, 0.0)
                w = ok / (1.0 + (np.maximum(np.abs(r) - CAP_LIMIT, 0.0) / CAP_LIMIT) ** 2)
    # the cap's thickness as a smooth field too: the skull is as far inside the surface as the hair is thick there, so the bare
    # forehead and the hair's edge never dent
    thick = factorized((sp.diags(w) + CAP_SMOOTH[-1] * L + 1e-6 * sp.identity(len(ids))).tocsc())(w * cap)
    s = s - thick
    X = P[covered] + N[covered] * s[: len(covered), None]
    depth = -mold.scene.compute_signed_distance(o3d.core.Tensor(X.astype(np.float32))).numpy().astype(np.float64)
    first = np.arange(len(covered))
    return X, {"covered": int(len(covered)), "ring": int(len(ring)), "scale": [1.0, 1.0, 1.0],
               "shiftMm": float(np.abs(s[first]).mean() * 1000.0), "insideMm": float(depth.min() * 1000.0),
               "shortShare": float((depth < HAIR_MIN).mean()), "hitShare": float(ok[first].mean()),
               "bunShare": float((ok[first] & (np.abs(want[first] - s[first] - thick[first]) > CAP_LIMIT)).mean())}


def cap_depth(mold: Mold, V: np.ndarray, F: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """How far inside the sculpt's outer surface each of the vertices `ids` of `V` lies, by a ray from CAP_BACK inside it out along
    its normal to the first surface (as `cranium_cap` reads it; metres, negative where the vertex is outside): unlike the signed
    distance, it does not depend on a sheet-thin hair's inside and outside, which flips by a millimetre or two. A ray that meets
    nothing within CAP_REACH counts as CAP_REACH deep."""
    import open3d as o3d

    N = vertex_normals(V, F)
    rays = np.concatenate([V[ids] - CAP_BACK * N[ids], N[ids]], axis=1).astype(np.float32)
    t = mold.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)
    return np.where(np.isfinite(t), t - CAP_BACK, CAP_REACH)


def symmetric_eyes(landmarks: dict, sizes: dict) -> tuple[dict, dict]:
    """The eyes' landmarks and sizes made mirror images of each other (their mean), for a symmetric solve: one detector view
    often sees one eye a little larger or higher than the other."""
    landmarks, sizes = dict(landmarks), dict(sizes)
    if "eye_L" in landmarks and "eye_R" in landmarks:
        a, b = np.asarray(landmarks["eye_L"]["p"]), np.asarray(landmarks["eye_R"]["p"])
        mean = 0.5 * (a + b * np.array([-1.0, 1.0, 1.0]))
        landmarks["eye_L"] = {**landmarks["eye_L"], "p": list(mean)}
        landmarks["eye_R"] = {**landmarks["eye_R"], "p": list(mean * np.array([-1.0, 1.0, 1.0]))}
    for key in ("eye_width", "eye_height"):
        if f"{key}_L" in sizes and f"{key}_R" in sizes:
            sizes[f"{key}_L"] = sizes[f"{key}_R"] = 0.5 * (sizes[f"{key}_L"] + sizes[f"{key}_R"])
    return landmarks, sizes


def _features(prior: np.ndarray, landmarks: dict, sizes: dict | None = None, *, pictured: bool = False, seated: bool = False
              ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Rows (vertex ids, target, which coordinates, weight) pulling the carrier's face features to the mold's landmarks. An eye
    whose width the landmarks know (`eye_width_L` / `_R`, and `eye_height_*`) also has its lids scaled about the opening's
    centre, across to that width and up and down to that height, one row per lid vertex (front view: x and y), so a stylised
    eye's opening is as large and as open as the mold's. With `pictured` (the pictures' points hold the face, `face.rows`) the
    mouth's point gives way to the pictures' (the nose's tip still goes to the mold's) and the eyes' centre rows are left out (the lids' scaling about the
    picture's outline, from the landmarks and sizes the op sets, stays; with `seated`, the eyes seated as pieces by
    `face.seat_eyes`, it goes too). The lip line is closed (`_lip_seam`)."""
    feats = carrier.features()
    rows = []
    for name in FEATURES:
        point = landmarks.get(name)
        if point is None:
            continue
        coords = np.array([True, True, False]) if name.startswith("eye") else np.array([True, True, True])
        weight = LANDMARK_WEIGHT * float(point.get("confidence", 1.0))
        target = np.asarray(point["p"], np.float64)
        if not pictured or name == "nose_tip":  # with the pictures the nose's tip still goes to the mold's (a goblin's)
            rows.append((feats[name], target, coords, weight))
        width = (sizes or {}).get(f"eye_width_{name[-1]}") if name.startswith("eye") and not seated else None
        if width:
            eye = _eye_rows(prior, feats, name[-1], target, width, (sizes or {}).get(f"eye_height_{name[-1]}"))
            rows += eye
    rows += _lip_seam(prior, feats)
    return rows


def _eye_rows(prior: np.ndarray, feats: dict, side: str, centre_target: np.ndarray, width: float, height: float | None) -> list:
    """The lids opened to the mold's eye: the carrier's own almond opening scaled across to `width` and up and down to `height`
    (EYE_OPEN_MIN of the width when unknown), the upper lid taking two thirds of the change and the lower one third, the scaling
    full at the opening's rim and fading to none at the lids' outer edge (x and y); the opening's rim also held on a sphere about the eye's centre (radius
    EYE_SPHERE times the width, its front at the landmark), so an eyeball fits behind the lids."""
    from anatomy.grow.keypoints import EYE_OPEN_MAX, EYE_OPEN_MIN

    rows = []
    ring = feats[f"eye_{side}"]
    rim = feats[f"eye_opening_{side}"]
    opening = prior[rim]
    centre = opening.mean(axis=0)
    sx = float(np.clip(width / max(float(np.ptp(opening[:, 0])), 1e-4), *EYE_RING_SCALE))
    height = float(np.clip(height if height else EYE_OPEN_MIN * width, EYE_OPEN_MIN * width, EYE_OPEN_MAX * width))
    up = max(float(opening[:, 1].max() - centre[1]), 1e-4)
    down = max(float(centre[1] - opening[:, 1].min()), 1e-4)
    grow = height - (up + down)
    su, sd = (up + 2.0 * grow / 3.0) / up, (down + grow / 3.0) / down
    from scipy.spatial import cKDTree

    near, _ = cKDTree(opening).query(prior[ring])
    fade = np.clip(1.0 - near / max(float(near.max()), 1e-6), 0.0, 1.0)  # 1 at the opening's rim, 0 at the lids' edge
    for v, f in zip(ring, fade):
        d = prior[v] - centre
        scaled = np.array([sx * d[0], d[1] * (su if d[1] > 0 else sd), 0.0])
        flat = np.array([d[0], d[1], 0.0])
        rows.append((np.array([v]), centre_target + flat + f * (scaled - flat), np.array([True, True, False]), EYE_RING_WEIGHT))
    radius = EYE_SPHERE * width
    for v in rim:
        d = prior[v] - centre
        x, y = sx * d[0], d[1] * (su if d[1] > 0 else sd)
        z = centre_target[2] - radius + np.sqrt(max(radius ** 2 - x ** 2 - y ** 2, 0.0))
        rows.append((np.array([v]), np.array([0.0, 0.0, z]), np.array([False, False, True]), EYE_RING_WEIGHT))
    return rows


def _lip_seam(prior: np.ndarray, feats: dict) -> list:
    """Rows that close the mouth: each vertex of the upper lip line (carrier.features `lip_line_upper`, the edge of the mouth's
    cavity) tied to the nearest one of the lower line (their difference across and in depth as the prior has it, LIP_GAP of it
    up and down), with LIP_SEAM_WEIGHT."""
    upper, lower = np.asarray(feats["lip_line_upper"], np.int64), np.asarray(feats["lip_line_lower"], np.int64)
    rows = []
    if not len(upper) or not len(lower):
        return rows
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(prior[lower]).query(prior[upper])
    for u, l in zip(upper, lower[nearest]):
        if u == l:
            continue
        closed = (prior[u] - prior[l]) * np.array([1.0, LIP_GAP, 1.0])  # the lips meet, a hair's breadth apart
        rows.append(((np.array([u, l]), np.array([1.0, -1.0])), closed, np.array([True, True, True]), LIP_SEAM_WEIGHT))
    return rows


def _surface_z(mold: Mold, x: float, y: float) -> float | None:
    import open3d as o3d

    z0 = float(mold.V[:, 2].max()) + 0.5
    t = float(mold.scene.cast_rays(o3d.core.Tensor(np.array([[x, y, z0, 0.0, 0.0, -1.0]], np.float32)))["t_hit"].numpy()[0])
    return None if not np.isfinite(t) else z0 - t


def stylised_prior(mold: Mold, prior: np.ndarray, landmarks: dict, sizes: dict | None = None, *,
                   hair_by_colour: bool = False, pictured: bool = False, mouth_placed: bool = False,
                   ears_found: dict | None = None) -> tuple[np.ndarray, dict]:
    """The prior with its nose and lips scaled to the mold's: each feature's relief (the prior minus the prior smoothed over the
    face, SMOOTH_ROUNDS rounds with everything off the face held) is multiplied by the mold's protrusion over the carrier's at
    that feature (its front at the middle line against the face's surface FEATURE_SIDE to each side, both seen from the front),
    clamped to FEATURE_SCALE; the nose is also scaled across to the landmarks' nose width (`sizes["nose_width"]`, between its
    wings) over the carrier's. The mouth (lips and the bag inside) is scaled as one piece about its centre instead, across by the
    mold's mouth width over the carrier's (`sizes["mouth_width"]`, clamped to MOUTH_SCALE) so the lips stay closed. A realistic
    nose on a stylised face shrinks before the solve instead of folding in it. With `mouth_placed` (`face.shape_lips` seated
    the mouth on the sculpt) the mouth's depth is left as placed. The ears are shaped by `ears`, which fills `ears_found`."""
    c = carrier.load()
    feats = carrier.features()
    face = np.union1d(c.regions["face"], c.regions["lips"])
    A = adjacency(len(prior), c.faces.astype(np.int64))
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    smooth = prior.copy()
    held = np.ones(len(prior), bool)
    held[face] = False
    for _ in range(SMOOTH_ROUNDS):
        avg = (A @ smooth) / deg[:, None]
        smooth[~held] = avg[~held]
    relief = prior - smooth
    scales = {}
    out = prior.copy()
    nose = prior[feats["nose_tip"]].mean(axis=0)
    mouth = prior[feats["mouth"]].mean(axis=0)
    near_nose = face[np.linalg.norm(prior[face] - nose, axis=1) < NOSE_REACH]
    near_nose = np.setdiff1d(near_nose, np.concatenate([c.regions[r] for r in ("eye_l", "eye_r", "eye_socket_l", "eye_socket_r")]))
    for name, centre, ids in (("nose_tip", nose, near_nose), ("mouth", mouth, np.union1d(c.regions["lips"], c.regions["mouth"]))):
        mark = landmarks.get(name)
        if mark is None or not len(ids):
            continue
        p = np.asarray(mark["p"], np.float64)
        side = []
        for sign in (1.0, -1.0):
            zc = _surface_z(mold, sign * FEATURE_SIDE, float(p[1]))
            if zc is not None:
                side.append(zc)
        # the prior's own sides: the face vertices nearest those points seen from the front
        fv = prior[face]
        prior_side = [float(fv[int(np.argmin(np.linalg.norm(fv[:, :2] - np.array([sign * FEATURE_SIDE, centre[1]]), axis=1))), 2])
                      for sign in (1.0, -1.0)]
        if len(side) < 2:
            continue
        mold_up = float(p[2] - np.mean(side))
        prior_up = float(centre[2] - np.mean(prior_side))
        k = float(np.clip(mold_up / max(prior_up, 1e-4), *FEATURE_SCALE))
        if pictured:
            k = 1.0  # the warp took the nose to the mold's tip (face.nose_targets), shape_lips posed the lips to the picture
        scales[name] = k
        w = np.zeros(len(prior))
        if name == "nose_tip":
            # the nose: a smooth weight about the middle line, from just under the tip up the bridge, nothing past the cheeks
            dx = prior[ids, 0] - centre[0]
            dy = prior[ids, 1] - centre[1]
            along = np.where(dy < -NOSE_WING_DROP, np.exp(-((dy + NOSE_WING_DROP) / 0.006) ** 2), 1.0)
            w[ids] = np.exp(-(dx / NOSE_HALF) ** 2) * along
        else:
            w[ids] = 1.0
            for _ in range(3):  # fade the scaling out over three rings
                w = np.maximum(w, 0.5 * (A @ w) / deg)
        if name == "mouth":
            # the mouth as one piece (lips, their seam and the mouth's bag inside): scaled about its centre across, by the
            # mold's mouth width when the detector measured it, and its relief by the protrusion; the lips stay closed
            corners = prior[feats["mouth_corners"]]
            across = float(np.clip((sizes or {}).get("mouth_width", 0.0) / max(float(np.linalg.norm(corners[0] - corners[1])), 1e-4),
                                   *MOUTH_SCALE)) if (sizes or {}).get("mouth_width") and not pictured else 1.0
            scales["mouth_width"] = across
            move = (centre + (prior - centre) * np.array([across, across, 1.0])) - prior
            move[:, 2] = 0.0
            lips = np.setdiff1d(c.regions["lips"], c.regions["mouth"])
            move[lips, 2] = (k - 1.0) * relief[lips, 2]  # the lips' forward relief scaled
            bag = c.regions["mouth"]
            move[bag] = move[lips].mean(axis=0)  # the bag inside follows the lips as one piece
            out += w[:, None] * move
        else:
            out += ((k - 1.0) * w)[:, None] * relief
            nose_width = (sizes or {}).get("nose_width")
            nostrils = prior[feats["nostrils"]]
            carrier_width = WING_PER_NOSTRIL * float(np.linalg.norm(nostrils[0] - nostrils[1]))
            if nose_width and not pictured:
                across = float(np.clip(nose_width / max(carrier_width, 1e-4), *NOSE_WIDTH_SCALE))
                scales["nose_width"] = across
                half = 0.5 * carrier_width
                dx = prior[:, 0] - centre[0]
                # squeezed (or spread) across within the nose's own width only, faded along it from the brow to below the tip
                g = np.exp(-(dx / half) ** 2) * w
                out[:, 0] += (across - 1.0) * dx * g
    # the mouth (lips and the bag inside) set to the depth of the mold's face around it: the face beside and below the lips
    # follows the mold, and a mouth left at the carrier's depth would stand out of a flatter face or sink into a fuller one
    # (its bag then passes through the chin)
    mouth_ids = np.union1d(c.regions["lips"], c.regions["mouth"])
    centre = out[feats["mouth"]].mean(axis=0)
    ring = face[(np.linalg.norm(out[face, :2] - centre[:2], axis=1) < MOUTH_RING) & ~np.isin(face, mouth_ids)]
    depths = []
    for v in ring:
        z = _surface_z(mold, float(out[v, 0]), float(out[v, 1]))
        if z is not None:
            depths.append(z - out[v, 2])
    if len(depths) >= 10 and not mouth_placed:
        dz = float(np.clip(np.median(depths), -MOUTH_DEPTH, MOUTH_DEPTH))
        w = np.zeros(len(prior))
        w[mouth_ids] = 1.0
        for _ in range(3):
            w = np.maximum(w, 0.5 * (A @ w) / deg)
        out[:, 2] += dz * w
        scales["mouth_depth_mm"] = dz * 1000.0
    # the mouth's bag pressed into the room the sculpt has behind the lips: a closed mouth's inside never shows, and the
    # carrier's (a human throat, taller than a small face's whole jaw) would stand out under the chin, a fold the solve could
    # only answer by keeping the chin off the sculpt. From a point MOUTH_BAG_BACK behind the seam's middle the sculpt's room
    # is measured back, up and down (less MOUTH_BAG_CLEAR, MOUTH_BAG_ROOM at most), and each bag vertex's depth behind the
    # seam and height off it is pressed into that room by a curve that never turns back (room * tanh(x / room)): the rings at
    # the seam hardly move and no vertex leaves the room
    seam = feats["lip_seam"]
    bag = np.setdiff1d(c.regions["mouth"], seam)
    if len(bag) and len(seam):
        import open3d as o3d

        ref = out[seam].mean(axis=0)
        point = ref - np.array([0.0, 0.0, MOUTH_BAG_BACK])
        probes = np.array([[*point, 0.0, 0.0, -1.0], [*point, 0.0, 1.0, 0.0], [*point, 0.0, -1.0, 0.0]], np.float32)
        t = mold.scene.cast_rays(o3d.core.Tensor(probes))["t_hit"].numpy().astype(np.float64)
        inside = float(mold.scene.compute_signed_distance(o3d.core.Tensor(point[None].astype(np.float32))).numpy()[0]) < 0
        room = [float(np.clip((t[k] if inside and np.isfinite(t[k]) else 0.0) - MOUTH_BAG_CLEAR, MOUTH_BAG_LEAST, most))
                for k, most in enumerate(MOUTH_BAG_ROOM)]
        # the bag never rises into the nose: its top stays MOUTH_BAG_NOSE under the lowest point of the nose's base (a small face's
        # nose sits close over its lip, and a bag pressed up 18 mm passed through the skin under the nostrils)
        base_y = float(out[np.asarray(feats["nose_base"], np.int64), 1].min())
        back, up, down = room[0] + MOUTH_BAG_BACK, min(room[1], max(base_y - ref[1] - MOUTH_BAG_NOSE, MOUTH_BAG_LEAST)), room[2]

        def press(x: np.ndarray, into: float) -> np.ndarray:
            return into * np.tanh(np.maximum(x, 0.0) / into)

        depth = ref[2] - out[bag, 2]
        height = out[bag, 1] - ref[1]
        out[bag, 2] = ref[2] - np.where(depth > 0, press(depth, back), depth)
        out[bag, 1] = ref[1] + np.where(height > 0, press(height, up), -press(-height, down))
        scales["mouth_bag_back_mm"], scales["mouth_bag_up_mm"], scales["mouth_bag_down_mm"] = back * 1000, up * 1000, down * 1000
    ears(mold, prior, out, scales, landmarks, EAR_SCALE if hair_by_colour else EAR_SCALE_SHAPE, found=ears_found)
    return out, scales


def ears(mold: Mold, prior: np.ndarray, out: np.ndarray, scales: dict, landmarks: dict,
         limits: tuple[float, float] = EAR_SCALE, found: dict | None = None) -> None:
    """A long ear (the sculpt's ear found as a region, `sculpt_ear`, at least EAR_LONG times as long as the carrier's toward
    it, and `limits` letting an ear grow that far: the hair was read from the pictures' colours) is shaped to the sculpt's
    (`shape_ear`) and put in `found` by its side (the sculpt's ear, `follow`, the carrier vertices the solve then lets follow
    the sculpt, `tip_id`, the shaped ear's vertex farthest along the sculpt's, and the scales). Any other ear (with the
    landmarks' nose tip and nasion): the carrier ear turned and scaled about its root (a similarity, faded over EAR_FADE
    rings) so its tip (its point farthest out and up) lands on the mold's ear tip: that point of the mold's head beside the eyes that is not hair (nor within EAR_CLEAR
    of it) and, when the pictures' colours were read, that they show as skin, rising above the ear's root at least EAR_RISE of
    the carrier's tip's rise (a strand's edge hangs down) and at most EAR_FORWARD in front of it, taken only when
    it stands at least as far out as the carrier's tip less EAR_SLACK (a distinct ear, not a cheek); the ear grows out from
    where it joins the head (nothing at its root, all of it from EAR_FREE of the way to the tip, each vertex taking its share
    of the turn and the scale); the inner folds are the carrier's. Ears under hair keep the carrier's, sized with the head. The scale is held within `limits` (EAR_SCALE when the
    hair was read from the pictures' colours, EAR_SCALE_SHAPE when only from the head's shape). Changes `out` in place."""
    c = carrier.load()
    marked = "nose_tip" in landmarks and "nasion" in landmarks
    low = float(landmarks["nose_tip"]["p"][1]) - 0.01 if marked else 0.0
    high = float(landmarks["nasion"]["p"][1]) + 0.1 if marked else 0.0
    hair_vertex = np.zeros(len(mold.V), bool)
    hair_vertex[mold.F[mold.hair].ravel()] = True
    if hair_vertex.any():  # the hair's edge (strands, a fringe the hair's colour did not quite reach) is not an ear
        from scipy.spatial import cKDTree

        near, _ = cKDTree(mold.V[hair_vertex]).query(mold.V, distance_upper_bound=EAR_CLEAR)
        hair_vertex |= np.isfinite(near)
    skin_vertex = np.ones(len(mold.V), bool)
    if mold.skin_seen is not None:  # with the pictures' colours an ear's tip is skin they show, never a surface no view sees
        skin_vertex[:] = False
        skin_vertex[mold.F[mold.skin_seen].ravel()] = True
    A = adjacency(len(prior), c.faces.astype(np.int64))
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for side, sign in (("l", 1.0), ("r", -1.0)):
        ear = c.regions[f"ear_{side}"]
        if not len(ear):
            continue
        sculpt = sculpt_ear(mold, prior, side) if limits[1] >= EAR_LONG else None
        if sculpt is not None and sculpt["length"] >= EAR_LONG * sculpt["carrier"]["length"]:
            move, follow, info = shape_ear(prior, sculpt)
            out += move
            scales[f"ear_{side}"], scales[f"ear_{side}_across"] = info["along"], info["across"]
            if found is not None:  # its tip: the shaped ear's vertex farthest along the sculpt's ear (the solve holds it there)
                shaped = prior[follow] + move[follow]
                tip_id = int(follow[np.argmax((shaped - sculpt["root"]) @ (sculpt["tip"] - sculpt["root"]))])
                found[side] = {**sculpt, "follow": follow, "tip_id": tip_id, **info}
            continue
        if not marked:
            continue
        out_up = lambda P: sign * P[:, 0] + P[:, 1]  # noqa: E731 - the ear's tip: farthest out and up
        tip_c = prior[ear[int(np.argmax(out_up(prior[ear])))]]
        band = (mold.V[:, 1] > low) & (mold.V[:, 1] < high) & (sign * mold.V[:, 0] > 0) & ~hair_vertex & skin_vertex
        if not band.any():
            continue
        cand = mold.V[band]
        tip_m = cand[int(np.argmax(out_up(cand)))]
        if sign * tip_m[0] < sign * tip_c[0] - EAR_SLACK:
            continue
        # the ear's root: its vertices nearest the head's middle
        inward = sign * prior[ear, 0]
        root = prior[ear[inward <= np.percentile(inward, 20)]].mean(axis=0)
        if tip_m[1] < root[1] + (tip_c[1] - root[1]) * EAR_RISE:  # an ear's tip stands up from its root: one lower is hair's edge
            continue
        if tip_m[2] > tip_c[2] + EAR_FORWARD:  # an ear is at the side of the head, never in front of it (the temple, the cheek)
            continue
        a, b = tip_c - root, tip_m - root
        k = float(np.clip(np.linalg.norm(b) / max(np.linalg.norm(a), 1e-6), *limits))
        w = np.zeros(len(prior))
        w[ear] = 1.0
        for _ in range(EAR_FADE):
            w = np.maximum(w, 0.5 * (A @ w) / deg)
        # ... growing out from where the ear joins the head: nothing at its root, all of it from EAR_FREE of the way to the
        # tip (an ear scaled whole about its root spreads its join over the skull and sinks into it)
        along = ((prior - root) @ a) / max(float(a @ a), 1e-12)
        grow = np.clip(along / EAR_FREE, 0.0, 1.0)
        w *= grow * grow * (3.0 - 2.0 * grow)
        # each vertex takes its share of the turn and of the scale (a bend that turns nothing over), not a share of the way
        # between two places
        axis = np.cross(a, b)
        angle = float(np.arctan2(np.linalg.norm(axis), a @ b))
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        rel = prior - root
        th = (angle * w)[:, None]
        turned = rel * np.cos(th) + np.cross(axis, rel) * np.sin(th) + axis * (rel @ axis)[:, None] * (1.0 - np.cos(th))
        out += (root + (1.0 + w * (k - 1.0))[:, None] * turned) - prior
        scales[f"ear_{side}"] = k


EAR_SKULL_REACH = 0.07  # metres about the carrier's ear where the head beside it is sampled for the skull under the ear
EAR_STAND = 0.006  # metres: what stands off that skull more than this is ear
EAR_REACH = 0.15  # metres: a sculpt's ear lies within this of the carrier's ear root
EAR_ROOT_NEAR = 0.03  # metres: the sculpt's ear leaves the head within this of the carrier's ear root
EAR_LEAST = 30  # a sculpt's ear has at least this many vertices
EAR_LONG = 1.5  # a sculpt ear this many times the carrier's length (root to tip) is long: the carrier's ear is shaped to it
# (an orc's pointed ear measured 1.24 to 1.27, a goblin's blade 2.3)
EAR_FOLLOW_TRUST = 1.0  # a long ear shaped to the sculpt's follows it: both faces of its blade have their own sculpt surface ...
EAR_FOLLOW_STIFFNESS = 0.5  # ... at a finer scale than the head (the regularisers' weight there)
EAR_ALONG = (1.0, 5.0)  # a long ear scaled along its length within these
EAR_ACROSS = (0.7, 3.0)  # ... and across its blade within these, slice by slice
EAR_HOLD = 0.003  # metres off the skull: a long ear's shaping moves nothing standing less than this off it, and all of what
# stands as far off it as the ear's tip (the share rises as gently as the ear allows)
EAR_SMOOTH = 16  # rounds a long ear's share is smoothed over it for its widening
EAR_SLICES = 10  # slices along an ear, root to tip, in which its blade's width is measured
EAR_OUTER = 0.5  # the share of the way from a sculpt ear's root to its tip from which its blade is measured against the skin
EAR_TWIST = 45.0  # degrees: a long ear's blade turned about its length at most this far onto the sculpt's
EAR_BASE = 0.003  # metres above EAR_STAND: the band of an ear where it leaves the head (its root)


def _skull(points: np.ndarray, centre: np.ndarray, out: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The head under an ear as a height over the plane square to `out` through `centre`: a quadric fitted to `points` (the head
    about the ear) by least squares, the points farthest off it (the ear's root, a strand) dropped three times. Returns the
    standoff of any points from it along `out`; beyond the points' reach the height is held at the reach (a quadric's far
    side is a guess)."""
    u = np.cross(out, [0.0, 1.0, 0.0])
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(out, u)
    rel = points - centre
    pu, pv, ph = rel @ u, rel @ v, rel @ out
    reach = float(np.sqrt(pu ** 2 + pv ** 2).max()) if len(points) else 0.0

    def basis(a, b):
        return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], axis=1)

    keep = np.ones(len(points), bool)
    coef = np.zeros(6)
    for _ in range(4):
        if keep.sum() < 6:
            break
        coef = np.linalg.lstsq(basis(pu[keep], pv[keep]), ph[keep], rcond=None)[0]
        res = np.abs(ph - basis(pu, pv) @ coef)
        keep = res <= max(3.0 * float(np.median(res[keep])), 0.002)

    def standoff(P: np.ndarray) -> np.ndarray:
        r = np.asarray(P, np.float64) - centre
        a, b = r @ u, r @ v
        rad = np.sqrt(a ** 2 + b ** 2)
        shrink = np.where(rad > reach, reach / np.maximum(rad, 1e-12), 1.0)
        return r @ out - basis(a * shrink, b * shrink) @ coef

    return standoff


def _components(n: int, F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per vertex, its connected piece among the `mask` vertices (by `F`'s edges), -1 off the mask."""
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = e[mask[e[:, 0]] & mask[e[:, 1]]]
    G = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, label = connected_components(G, directed=False)
    return np.where(mask, label, -1)


def _blade(P: np.ndarray, root: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """An ear's blade's normal from its points: square to root to tip and to the points' widest spread across it (the caller
    sets which way it faces)."""
    t = tip - root
    length = max(float(np.linalg.norm(t)), 1e-9)
    t = t / length
    rel = P - root
    flat = rel - np.outer(rel @ t, t)
    _, _, Vt = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    across = Vt[0] - (Vt[0] @ t) * t
    across /= max(float(np.linalg.norm(across)), 1e-12)
    return np.cross(across, t)


def carrier_ear(prior: np.ndarray, side: str, toward: np.ndarray | None = None) -> dict | None:
    """The carrier's ear on `prior` as the sculpt's is found (`sculpt_ear`): the head about it (head and scalp vertices within
    EAR_SKULL_REACH of the ear region, off it) fitted as the skull under it (`_skull`), the ear what stands off that more than
    EAR_STAND (the largest such piece of the ear region), its root the mean of its band within EAR_BASE of that, its tip its
    vertex farthest from the root along `toward` (the sculpt's ear's direction; farthest out and up without one). Returns ids
    (the ear's vertices), root, tip (a point), length, normal (the blade's, out of the head), out (the head's outward direction
    there), skull ids and the skull's standoff function."""
    c = carrier.load()
    sign = 1.0 if side == "l" else -1.0
    region = c.regions[f"ear_{side}"]
    if not len(region):
        return None
    box = 0.5 * (prior[region].min(axis=0) + prior[region].max(axis=0))
    near = np.union1d(c.regions["head"], c.regions["scalp"])
    near = np.setdiff1d(near, np.concatenate([c.regions["ear_l"], c.regions["ear_r"], c.regions["face"]]))
    near = near[(np.linalg.norm(prior[near] - box, axis=1) < EAR_SKULL_REACH) & (sign * prior[near, 0] > 0)]
    if len(near) < 20:
        return None
    F = skin_faces(c)
    n = vertex_normals(prior, F)
    out = n[near].mean(axis=0)
    out /= max(float(np.linalg.norm(out)), 1e-12)
    standoff = _skull(prior[near], box, out)
    s = standoff(prior[region])
    mask = np.zeros(len(prior), bool)
    mask[region[s > EAR_STAND]] = True
    label = _components(len(prior), F, mask)
    if not mask.any():
        return None
    big = np.bincount(label[mask]).argmax()
    ids = np.where(label == big)[0]
    sid = standoff(prior[ids])
    root = prior[ids[sid < EAR_STAND + EAR_BASE]].mean(axis=0)
    rel = prior[ids] - root
    k = int(np.argmax(rel @ toward if toward is not None else sign * rel[:, 0] + rel[:, 1]))
    tip = prior[ids[k]]
    normal = _blade(prior[ids], root, tip)
    if normal @ out < 0:
        normal = -normal
    return {"ids": ids, "root": root, "tip": tip, "length": float(np.linalg.norm(tip - root)), "normal": normal, "out": out,
            "skull": near, "standoff": standoff}


def sculpt_ear(mold: Mold, prior: np.ndarray, side: str, ear_c: dict | None = None) -> dict | None:
    """The sculpt's ear on `side` as a region: the skull under it is the carrier's skull about the ear (`carrier_ear`) moved onto
    the mold (each of its vertices shot along its normal to the mold, hair hits left out) and fitted again (`_skull`); the ear
    is the bare-skin mold (not hair, nor within EAR_CLEAR of it) within EAR_REACH of the carrier's ear root standing off that
    skull more than EAR_STAND, the connected piece whose root (its band within EAR_BASE of the skull) lies nearest the
    carrier's root, within EAR_ROOT_NEAR, with at least EAR_LEAST vertices. Its tip is its point farthest from its root that
    the pictures show as skin (any of its points without them); the tip must not hang below the root nor stand more than
    EAR_FORWARD in front of it. Returns ids (mold vertices) and `points` (theirs), root, tip, length, normal (out of the head)
    and the carrier's ear measured toward the sculpt's tip (`carrier_ear`) as `carrier`; None when the sculpt has no ear there
    (an ear under hair, a head with none)."""
    from scipy.spatial import cKDTree

    ear_c = ear_c if ear_c is not None else carrier_ear(prior, side)
    if ear_c is None:
        return None
    sign = 1.0 if side == "l" else -1.0
    c = carrier.load()
    F = skin_faces(c)
    skull = ear_c["skull"]
    n = vertex_normals(prior, F)[skull]
    hit, fid = mold.shoot(prior[skull], n, 0.03)
    ok = (fid >= 0) & ~mold.hair[np.maximum(fid, 0)]
    if ok.sum() < 20:
        return None
    standoff = _skull(hit[ok], 0.5 * (prior[c.regions[f"ear_{side}"]].min(axis=0) + prior[c.regions[f"ear_{side}"]].max(axis=0)),
                      ear_c["out"])
    hair_vertex = np.zeros(len(mold.V), bool)
    hair_vertex[mold.F[mold.hair].ravel()] = True
    if hair_vertex.any():
        near_hair, _ = cKDTree(mold.V[hair_vertex]).query(mold.V, distance_upper_bound=EAR_CLEAR)
        hair_vertex |= np.isfinite(near_hair)
    root_c = ear_c["root"]
    cand = (np.linalg.norm(mold.V - root_c, axis=1) < EAR_REACH) & (sign * mold.V[:, 0] > 0) & ~hair_vertex
    s = np.full(len(mold.V), -np.inf)
    s[cand] = standoff(mold.V[cand])
    label = _components(len(mold.V), mold.F, cand & (s > EAR_STAND))
    best = None
    for piece in np.unique(label[label >= 0]):
        ids = np.where(label == piece)[0]
        if len(ids) < EAR_LEAST:
            continue
        base = ids[s[ids] < EAR_STAND + EAR_BASE]
        if not len(base):
            continue
        root = mold.V[base].mean(axis=0)
        gap = float(np.linalg.norm(root - root_c))
        if gap < EAR_ROOT_NEAR and (best is None or gap < best[0]):
            best = (gap, ids, root)
    if best is None:
        return None
    _, ids, root = best
    skin_vertex = np.ones(len(mold.V), bool)
    if mold.skin_seen is not None:
        skin_vertex[:] = False
        skin_vertex[mold.F[mold.skin_seen].ravel()] = True
    shown = ids[skin_vertex[ids]] if skin_vertex[ids].any() else ids
    tip = mold.V[shown[int(np.argmax(np.linalg.norm(mold.V[shown] - root, axis=1)))]]
    if tip[1] < root[1] or tip[2] > root[2] + EAR_FORWARD:  # hangs down (a strand's edge) or stands in front (a cheek)
        return None
    normal = _blade(mold.V[ids], root, tip)
    if normal @ ear_c["out"] < 0:
        normal = -normal
    # the carrier's ear measured the same way toward the sculpt's tip
    ear_c = carrier_ear(prior, side, (tip - root) / max(float(np.linalg.norm(tip - root)), 1e-12)) or ear_c
    return {"ids": ids, "points": mold.V[ids], "root": root, "tip": tip, "length": float(np.linalg.norm(tip - root)),
            "normal": normal, "carrier": ear_c}


def ear_measures(V: np.ndarray, faces: np.ndarray, mold: Mold, ear: dict) -> dict:
    """How well a solved long ear (`ears`' `found` entry) took the sculpt's: `tipMm` the sculpt's ear tip's distance from the
    skin (an ear too short or turned away leaves it off), `pastMm` how far the ear reaches past that tip (root to tip),
    `sculptMm` the sculpt's ear's mean distance from the skin, `outerMm` the same over its outer part (from EAR_OUTER of the way
    to its tip: the blade a short or narrow ear leaves far; at its base the head beside a long ear's root takes part, which a
    fin of scalp matches as well as an ear does), `skinMm` the ear's mean distance from the sculpt."""
    import open3d as o3d

    ids = np.asarray(ear["follow"], np.int64)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    points = np.concatenate([ear["tip"][None], mold.V[ear["ids"]]])
    to_skin = scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy().astype(np.float64)
    tip, to_skin = to_skin[0], to_skin[1:]
    axis = ear["tip"] - ear["root"]
    length = max(float(np.linalg.norm(axis)), 1e-12)
    past = max(float(((V[ids] - ear["root"]) @ axis).max()) / length - length, 0.0)
    outer = (mold.V[ear["ids"]] - ear["root"]) @ axis / length ** 2 >= EAR_OUTER
    q, _ = mold.closest(V[ids])
    return {"tipMm": float(tip) * 1000.0, "pastMm": past * 1000.0, "sculptMm": float(to_skin.mean() * 1000.0),
            "outerMm": float(to_skin[outer].mean() * 1000.0) if outer.any() else 0.0,
            "skinMm": float(np.linalg.norm(q - V[ids], axis=1).mean() * 1000.0)}


def _rotate(rel: np.ndarray, axis: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Each row of `rel` turned by its own angle `th` about the unit `axis` (Rodrigues)."""
    th = th[:, None]
    return rel * np.cos(th) + np.cross(axis, rel) * np.sin(th) + axis * (rel @ axis)[:, None] * (1.0 - np.cos(th))


def _slices(along: np.ndarray, q: np.ndarray, low: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per slice of EAR_SLICES from `along` 0 to 1 (a share of the way to the tip), the width (5th to 95th percentile) of the
    points' `q` (across) and an anchor: with `low` (each point's standoff off the skull) the mean `q` of the slice's quarter
    nearest the skull (where the ear holds on to the head), else the slice's middle. A slice with too few points takes its
    neighbours' (interpolated); both are then smoothed over three slices."""
    edges = np.linspace(0.0, 1.0, EAR_SLICES + 1)
    anchor, width = np.full(EAR_SLICES, np.nan), np.full(EAR_SLICES, np.nan)
    for k in range(EAR_SLICES):
        m = (along >= edges[k]) & (along < edges[k + 1])
        if m.sum() >= 3:
            lo, hi = np.percentile(q[m], [5, 95])
            width[k] = hi - lo
            anchor[k] = 0.5 * (lo + hi) if low is None else float(q[m][low[m] <= np.percentile(low[m], 25)].mean())
    ok = np.isfinite(width)
    if not ok.any():
        return np.zeros(EAR_SLICES), np.full(EAR_SLICES, 1e-6)
    x = np.arange(EAR_SLICES)
    anchor, width = np.interp(x, x[ok], anchor[ok]), np.interp(x, x[ok], width[ok])
    smooth = lambda v: np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")  # noqa: E731
    return smooth(anchor), smooth(width)


def shape_ear(prior: np.ndarray, ear: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """The carrier's ear shaped to a long sculpt ear (`sculpt_ear`) before the solve, about the carrier's ear root: scaled along
    its root to tip (the sculpt's tip's distance from that root over the carrier's, within EAR_ALONG) and, slice by slice
    along it (`_slices`), across its blade (the carrier's whole ear, its hollows included, scaled to the sculpt's width there,
    within EAR_ACROSS, about the side where it holds on to the head), its thickness kept, then bent so its tip lands on the
    sculpt's and turned about its length toward the sculpt's blade (at most EAR_TWIST). Each vertex takes a share of that
    (a turn and a scale, never a share of the way between two places): by how far it stands off the skull (`carrier_ear`), from
    none at EAR_HOLD to all of it as far off as the ear's tip (a smooth measure in space, so neighbours take near the same
    share and the ring where the ear joins the head stays), within EAR_FADE rings of the ear; the widening's share smoothed
    over the ear (EAR_SMOOTH rounds); and none at or below the root (the lobe never grows with the blade: the widening's
    smoothing leaves it a millimetre or so), all of it from EAR_FREE of the way to the tip. Returns the move (N, 3), the ids the solve lets follow the sculpt (the ear region: the
    sculpt's ear is bare skin from its lobe to its tip) and the scales."""
    c = carrier.load()
    ec = ear["carrier"]
    side = "l" if ec["out"][0] > 0 else "r"
    region = c.regions[f"ear_{side}"]
    root = ec["root"]
    a = ec["tip"] - root
    t = a / max(float(np.linalg.norm(a)), 1e-12)
    b = ear["tip"] - root
    tm = b / max(float(np.linalg.norm(b)), 1e-12)
    k = float(np.clip(np.linalg.norm(b) / max(float(np.linalg.norm(a)), 1e-6), *EAR_ALONG))
    # the ear itself: the carrier's ear and the hollows it closes round (a part of the ear region not reaching its edge)
    F = skin_faces(c)
    inside = np.zeros(len(prior), bool)
    inside[ec["ids"]] = True
    rest = np.zeros(len(prior), bool)
    rest[region] = True
    rest &= ~inside
    label = _components(len(prior), F, rest)
    A = adjacency(len(prior), F)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    in_region = np.zeros(len(prior), bool)
    in_region[region] = True
    edge = in_region & (A @ (~in_region).astype(float) > 0)
    open_ = np.unique(label[edge & rest])
    inside |= rest & ~np.isin(label, open_)
    follow = np.where(inside)[0]
    normal = _blade(prior[follow], root, ec["tip"])
    if normal @ ec["out"] < 0:
        normal = -normal
    across = np.cross(t, normal)
    across /= max(float(np.linalg.norm(across)), 1e-12)
    # slice by slice along the ear (the same share of the way to the tip on both), the carrier's blade widened (or narrowed)
    # to the sculpt's width, away from where it holds on to the head, which stays
    across_m = np.cross(tm, ear["normal"])
    across_m /= max(float(np.linalg.norm(across_m)), 1e-12)
    rel_m = ear["points"] - root
    anchor_c, width_c = _slices((prior[follow] - root) @ t / np.linalg.norm(a), (prior[follow] - root) @ across,
                                ec["standoff"](prior[follow]))
    _, width_m = _slices(rel_m @ tm / np.linalg.norm(b), rel_m @ across_m)
    gain = np.clip(width_m / np.maximum(width_c, 1e-6), *EAR_ACROSS)
    near = inside.copy()
    for _ in range(EAR_FADE):
        near |= (A @ near.astype(float)) > 0
    w = np.zeros(len(prior))
    full = max(float(ec["standoff"](ec["tip"][None])[0]), EAR_HOLD + EAR_STAND)
    lift = np.clip((ec["standoff"](prior[near]) - EAR_HOLD) / (full - EAR_HOLD), 0.0, 1.0)
    w[near] = lift * lift * (3.0 - 2.0 * lift)
    rel = prior - root
    along = (rel @ t) / max(float(np.linalg.norm(a)), 1e-12)
    grow = np.clip(along / EAR_FREE, 0.0, 1.0)
    w *= grow * grow * (3.0 - 2.0 * grow)
    # across, the share is smoothed over the ear: a rim curled over the hollow inside it widens with it, never through it (at
    # and below the root the smoothing leaves little: the goblin's lobe moves at most 1.3 mm)
    wa = w.copy()
    for _ in range(EAR_SMOOTH):
        wa[near] = ((A @ wa + wa) / (deg + 1.0))[near]
    mids = (np.arange(EAR_SLICES) + 0.5) / EAR_SLICES
    at = np.clip(along, mids[0], mids[-1])
    g, qa = np.interp(at, mids, gain), np.interp(at, mids, anchor_c)
    q = rel @ across
    scaled = rel + (w * (k - 1.0) * (rel @ t))[:, None] * t + (wa * (g - 1.0) * (q - qa))[:, None] * across
    axis = np.cross(t, tm)
    angle = float(np.arctan2(np.linalg.norm(axis), t @ tm))
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    bent = _rotate(scaled, axis, angle * w)
    # the blade turned about its (bent) length toward the sculpt's blade
    n_bent = _rotate(normal[None], axis, np.array([angle]))[0]
    p, q = n_bent - (n_bent @ tm) * tm, ear["normal"] - (ear["normal"] @ tm) * tm
    twist = float(np.arctan2(np.cross(p, q) @ tm, p @ q))
    twist = float(np.clip(twist, -np.radians(EAR_TWIST), np.radians(EAR_TWIST)))
    turned = _rotate(bent, tm, twist * w)
    return root + turned - prior, np.union1d(follow, region), {"along": k, "across": float(np.median(gain)),
                                                               "bendDeg": float(np.degrees(angle)), "twistDeg": float(np.degrees(twist))}


def hold_shares(prior: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """How firmly each held vertex is held (a share of HOLD_WEIGHT): fully, but for the lips' own seam, where within HOLD_SEAM
    of the lip line the hold falls to HOLD_LIGHT, so the rows that close the mouth (`_lip_seam`) bring the lips together
    there, smoothly, and the teeth never show through a mouth at rest."""
    from scipy.spatial import cKDTree

    seam = np.asarray(carrier.features()["lip_seam"], np.int64)
    near, _ = cKDTree(prior[seam]).query(prior[np.asarray(hold, np.int64)])
    return np.clip(near / HOLD_SEAM, HOLD_LIGHT, 1.0)


def solve(mold: Mold, prior: np.ndarray, landmarks: dict, settings: Settings, *, sizes: dict | None = None,
          on_pass: Callable[[int, int, np.ndarray, dict], None] | None = None,
          face_rows: Callable[[np.ndarray], list] | None = None, fitted: np.ndarray | None = None,
          hold: np.ndarray | None = None, follow: np.ndarray | None = None, tips: dict | None = None,
          seat: tuple[np.ndarray, np.ndarray] | None = None, tight_hair: bool = False) -> Result:
    """The skin solve (module docstring). `face_rows(V)`, given, adds rows found again on each pass's vertices (all N):
    [(vertex, target, coordinates, weight)] (`face.rows`: the face held to the pictures' points); the face's trust then
    follows the mold to the lids' and lips' edges (`face_trust`) and the landmarks' nose and mouth points give way to the
    pictures'. `fitted` (the carrier before the face's warp, all N) is what a fold is judged against, so a fold the warp made
    is repaired too. `hold` (vertex ids) stays where `prior` has it (HOLD_WEIGHT; the mold is not followed there): the mouth
    placed as one piece on the sculpt, which the mold's small smooth mouth would otherwise crumple; at the lips' seam the hold
    is light (HOLD_SEAM, HOLD_LIGHT), so the lips still close on each other. `follow` (vertex ids: a long ear shaped to the
    sculpt's, `shape_ear`) follows the mold with EAR_FOLLOW_TRUST and EAR_FOLLOW_STIFFNESS instead of keeping the carrier's form;
    `tips` ({vertex: point}: each long ear's tip vertex and the sculpt's ear tip) holds those vertices there with LANDMARK_WEIGHT
    (a sculpt's thin tip is a ragged edge its surface data cannot hold). `seat` (vertex ids, shares: the eyes seated as pieces,
    `face.seat_eyes`) holds each where `prior` has it, fully seated ones with HOLD_WEIGHT, the outer lids with their share of
    SEAT_WEIGHT, the mold taking the rest of their trust,
    and its lids no stiffer than the face (the lids' own form is the seat's)."""
    c = carrier.load()
    skin = c.regions["skin"]
    N = len(prior)
    local = np.full(N, -1, np.int64)
    local[skin] = np.arange(len(skin))
    keep = np.isin(c.faces, skin).all(axis=1)
    F = local[c.faces[keep]].astype(np.int64)
    P = prior[skin]
    n = len(P)
    head_mask = np.zeros(len(c.weights), bool)
    for r in ("head", "neck", "scalp", "face"):
        head_mask[c.regions[r]] = True
    for r in ("ear_l", "ear_r", "eye_l", "eye_r", "eye_socket_l", "eye_socket_r", "lips", "mouth"):
        head_mask[c.regions[r]] = False  # an ear may stand in front of the hair, and the lids and lips are never pushed under it
    head_mask = head_mask[skin]
    base = (face_trust(c, prior) if face_rows is not None else base_trust(c))[skin]
    if follow is not None and len(follow):
        lf = local[np.asarray(follow, np.int64)]
        base[lf[lf >= 0]] = EAR_FOLLOW_TRUST
    hold_w = np.zeros(n)
    if hold is not None and len(hold):
        hold = np.asarray(hold, np.int64)
        share = hold_shares(prior, hold)
        li = local[hold]
        hold_w[li[li >= 0]] = HOLD_WEIGHT * share[li >= 0]
        base = np.where(hold_w > 0, 0.0, base)
    seat_li, seat_share = np.zeros(0, np.int64), np.zeros(0)
    if seat is not None and len(seat[0]):
        li = local[np.asarray(seat[0], np.int64)]
        on = li >= 0
        seat_li, seat_share = li[on], np.asarray(seat[1])[on]
        base[seat_li] *= 1.0 - seat_share
    floor = np.full(len(c.weights), 0.3)
    for name, value in AGREE.items():
        floor[c.regions[name]] = value
    floor = floor[skin]
    reach_floor = np.zeros(len(c.weights))
    reach_floor[c.regions["face"]] = FACE_REACH  # a caricature's nose or chin stands far off a human face: the face reaches further
    if follow is not None and len(follow):  # a long ear reaches as far as the face: its residuals are form too
        reach_floor[np.asarray(follow, np.int64)] = FACE_REACH
    reach_floor = reach_floor[skin]
    huber_floor = np.where(reach_floor > 0, FACE_HUBER, 0.0)  # the face has no cloth: its residuals are form, not outliers
    W = edge_weights(P, F, clamp=True)
    C0 = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsc()
    M = np.asarray(mass(P, F).diagonal())
    M = np.maximum(M / M.mean(), 1e-3)
    if len(seat_li):  # by each vertex's area, as its data is: a small face vertex held as hard as a body's was a pin
        hold_w[seat_li] = np.maximum(hold_w[seat_li], M[seat_li] * np.where(seat_share >= 1.0, HOLD_WEIGHT, SEAT_WEIGHT * seat_share))
    face_head = np.zeros(n)
    face_head[local[np.union1d(c.regions["face"], c.regions["head"])]] = 1.0
    ear = np.zeros(n)  # ... but not about the ears (EAR_QUIET rings): a long ear is held to the sculpt's on its own terms
    ear[local[np.union1d(c.regions["ear_l"], c.regions["ear_r"])]] = 1.0
    ear_adj = adjacency(n, F)
    for _ in range(EAR_QUIET):
        ear = np.maximum(ear, (ear_adj @ ear > 0).astype(np.float64))
    face_head[ear > 0] = 0.0
    log_rho = np.zeros(len(c.weights))
    for name, value in STIFFNESS.items():
        log_rho[c.regions[name]] = np.log(value)
    log_rho[np.asarray(carrier.features()["nose"], np.int64)] = np.log(STIFFNESS_NOSE)
    if seat is not None and len(seat[0]):  # the seat holds the lids' form: about them the face follows the sculpt as a face
        lids = np.setdiff1d(np.union1d(c.regions["eye_l"], c.regions["eye_r"]), np.union1d(c.regions["eye_socket_l"], c.regions["eye_socket_r"]))
        log_rho[lids] = np.log(STIFFNESS["face"])
    if follow is not None and len(follow):
        log_rho[np.asarray(follow, np.int64)] = np.log(EAR_FOLLOW_STIFFNESS)
    log_rho = log_rho[skin]
    A = adjacency(n, F)
    deg = np.asarray(A.sum(axis=1)).ravel()

    def blend(x: np.ndarray, rings: int) -> np.ndarray:
        for _ in range(rings):
            x = (A @ x + x) / (deg + 1.0)
        return x

    log_rho = blend(log_rho, STIFFNESS_RINGS)
    crown, crown_info, covered = None, {}, np.zeros(0, np.int64)
    if mold.hair.any():  # under the hair the scalp keeps the fitted skull's shape and moves as one (no step at the hairline)
        import open3d as o3d

        ids = np.where(head_mask)[0]
        hq, hf = mold.closest(P[ids])
        near_hair = mold.hair[hf] & (np.linalg.norm(hq - P[ids], axis=1) < HAIR_REACH_SCALP)
        # ... unless skin of the mold lies inward of it (a prior jaw wider than the mold's reaches toward a bob beside it)
        bare = o3d.t.geometry.RaycastingScene()
        bare.add_triangles(o3d.core.Tensor(mold.V.astype(np.float32)), o3d.core.Tensor(mold.F[~mold.hair].astype(np.uint32)))
        nP = vertex_normals(P, F)[ids]
        rays = np.concatenate([P[ids] + 0.002 * nP, -nP], axis=1).astype(np.float32)
        t = bare.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        skin_inward = np.isfinite(t) & (t < HAIR_REACH_SCALP)
        under = np.zeros(n)
        under[ids] = near_hair & ~skin_inward
        # toward the scalp's stiffness by the share under (and near) the hair; the bare face keeps its own (STIFFNESS: the face follows the
        # sculpt at a finer scale, the nose finer still). A maximum with log(8) x share lifted every stiffness under 1 to 1 wherever the share
        # was 0, on any mold with hair: the face was ten to a hundred times stiffer than designed and kept the carrier's flat forehead
        log_rho = scalp_stiffness(log_rho, blend(under, HAIR_RINGS))
        # the cranium under the hair: the fitted skull's own form, placed by the head about it (`cranium`), never the hair's
        covered = np.where(under > 0)[0]
        ring = np.where(head_mask & (under == 0) & (blend(under, CRANIUM_RINGS) > 0))[0]
        crown, crown_info = (cranium_cap if tight_hair else cranium)(mold, P, F, covered, ring)
        if crown is not None:  # the form it was placed as, by carrier vertex, for the op's check
            crown_info = {**crown_info, "ids": skin[covered], "places": crown}
        base[covered] = 0.0  # neither way: the mold over the cranium is the hair's (its uncoloured strands too)

    def operators(log_rho: np.ndarray) -> tuple[sp.csc_matrix, sp.csc_matrix]:
        rho = np.exp(log_rho)
        root = sp.diags(np.sqrt(rho))
        return (root @ C0 @ root).tocsc(), (C0 @ sp.diags(rho / M) @ C0).tocsc()

    C, CMC = operators(log_rho)
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    h = float(np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1).mean())
    mirror = local[c.mirror[skin]]
    if (mirror < 0).any():
        raise RuntimeError("The carrier's mirror leaves the skin.")
    I = sp.identity(n, format="csr")
    Pm = sp.coo_matrix((np.ones(n), (np.arange(n), mirror)), shape=(n, n)).tocsr()
    sym_rows = {+1: (I + Pm).tocsr(), -1: (I - Pm).tocsr()}  # x: x_i + x_m = 0; y, z: y_i - y_m = 0
    lam_sym = 4.0 * settings.symmetry
    feature_rows = []
    if settings.symmetry > 0:
        landmarks, sizes = symmetric_eyes(landmarks, sizes or {})
    for ids, target, coords, weight in _features(prior, landmarks, sizes, pictured=face_rows is not None,
                                                 seated=seat is not None and len(seat[0]) > 0):
        row = np.zeros(n)
        if isinstance(ids, tuple):  # (ids, coefficients): a difference of vertices
            li, coef = local[ids[0]], ids[1]
            if (li < 0).any():
                continue
            np.add.at(row, li, coef)
        else:
            li = local[ids]
            li = li[li >= 0]
            if not len(li):
                continue
            row[li] = 1.0 / len(li)
        feature_rows.append((sp.csr_matrix(row), target, coords, weight))
    for v, target in (tips or {}).items():
        if local[v] >= 0:
            row = np.zeros(n)
            row[local[v]] = 1.0
            feature_rows.append((sp.csr_matrix(row), np.asarray(target, np.float64), np.array([True, True, True]), LANDMARK_WEIGHT))
    # mold samples for the pull: area-uniform over the faces that are neither hair nor ridge
    rng = np.random.default_rng(7)
    ok_faces = np.where(~mold.hair & ~mold.eye & ~mold.thin & (mold.ridge < 0.5))[0]
    prob = mold.face_area[ok_faces] / mold.face_area[ok_faces].sum()
    pick = ok_faces[rng.choice(len(ok_faces), size=min(PULL_SAMPLES, len(ok_faces)), p=prob)]
    r1, r2 = rng.random(len(pick)), rng.random(len(pick))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    tri = mold.V[mold.F[pick]]
    samples = tri[:, 0] + r1[:, None] * (tri[:, 1] - tri[:, 0]) + r2[:, None] * (tri[:, 2] - tri[:, 0])
    sample_normals = mold.face_normals[pick]
    sample_weight = n / len(samples)
    import open3d as o3d

    V = P.copy()
    beta_end = settings.beta
    passes = []

    reference = P if fitted is None else fitted[skin]
    crossing_prior = {tuple(sorted(q)) for q in _crossing(reference, F).tolist()}
    ease = np.ones(n)  # the face rows' weight eased where the skin folded
    contact = contact_vertices(c)[skin]
    seen = seen_faces(c, c.faces[keep].astype(np.int64))
    schedule = [min(k // INNER, LEVELS - 1) / max(LEVELS - 1, 1) for k in range(PASSES)]
    total = PASSES + REPAIRS * FINAL
    k = -1
    repairs = 0
    while k + 1 < len(schedule):
        k += 1
        t = schedule[k]
        beta = BETA_START * (beta_end / BETA_START) ** t
        alpha = 0.3 * beta
        reach = REACH_START * (REACH_END / REACH_START) ** t
        huber = max(HUBER, 0.25 * reach)
        lam_fair = (beta / h) ** 4
        lam_shape = (alpha / h) ** 2
        # skin to mold: along the skin's normal (both ways, the nearest hit that faces the same way), else the closest point
        nv = vertex_normals(V, F)
        q, fid = mold.closest(V)
        shot_q, shot_f = mold.shoot(V, nv, max(reach, FACE_REACH))
        use = shot_f >= 0
        q[use], fid[use] = shot_q[use], shot_f[use]
        nq = mold.face_normals[fid]
        d = q - V
        dist = np.linalg.norm(d, axis=1)
        plane = np.einsum("ij,ij->i", d, nq)
        agree = np.einsum("ij,ij->i", nv, nq)
        w = base * np.clip((agree - floor) / 0.4, 0.0, 1.0) * (dist < np.maximum(reach, reach_floor)) * (1.0 - mold.ridge[fid]) \
            * (~mold.hair[fid]) * (~mold.eye[fid]) * (~mold.thin[fid])
        w *= np.minimum(1.0, np.maximum(huber, huber_floor) / np.maximum(np.abs(plane), 1e-9))
        target = V + 0.75 * plane[:, None] * nq + 0.25 * d
        if crown is not None:  # under the hair the cranium (`cranium`): the mold there is the hair, never the head
            w[covered] = 0.0
            target[covered] = crown
            w[covered] = CAP_WEIGHT if tight_hair else CRANIUM_WEIGHT
        data = M * w
        data = data * (1.0 + (FACE_DATA - 1.0) * face_head)  # (a vertex's data weighs its area: the face's dense vertices weighed a twentieth of a body's)
        # symmetry only where the mold is symmetric: a vertex whose target and its mirror's mirrored target differ by more
        # than SYM_TOLERANCE (an arm a few degrees higher on one side) is let go
        apart = np.linalg.norm(target - target[mirror] * np.array([-1.0, 1.0, 1.0]), axis=1)
        ws = sp.diags(np.exp(-((apart / SYM_TOLERANCE) ** 2)))
        sym = {k: (r.T @ ws @ r).tocsc() for k, r in sym_rows.items()}
        # mold to skin
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        hit = scene.compute_closest_points(o3d.core.Tensor(samples.astype(np.float32)))
        sp_pts = hit["points"].numpy().astype(np.float64)
        sp_tri = hit["primitive_ids"].numpy().astype(np.int64)
        uv = hit["primitive_uvs"].numpy().astype(np.float64)
        bary = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], axis=1)
        tri_ids = F[sp_tri]
        skin_fn = np.cross(V[tri_ids[:, 1]] - V[tri_ids[:, 0]], V[tri_ids[:, 2]] - V[tri_ids[:, 0]])
        skin_fn /= np.maximum(np.linalg.norm(skin_fn, axis=1, keepdims=True), 1e-30)
        gap = samples - sp_pts
        sd = np.einsum("ij,ij->i", gap, sample_normals)
        tw = (base[tri_ids] * bary).sum(axis=1)
        face_tri = (reach_floor[tri_ids] > 0).any(axis=1)
        wp = (np.linalg.norm(gap, axis=1) < np.where(face_tri, max(reach, FACE_REACH), reach)) * np.clip((np.einsum("ij,ij->i", skin_fn, sample_normals) - 0.5) / 0.3, 0, 1) * tw
        wp *= np.minimum(1.0, np.where(face_tri, max(huber, FACE_HUBER), huber) / np.maximum(np.abs(sd), 1e-9)) * sample_weight
        ptarget = sp_pts + 0.75 * sd[:, None] * sample_normals + 0.25 * gap
        B = sp.coo_matrix((bary.ravel(), (np.repeat(np.arange(len(samples)), 3), tri_ids.ravel())), shape=(len(samples), n)).tocsr()
        BtW = B.T @ sp.diags(wp)
        H0 = sp.diags(data + hold_w) + BtW @ B + lam_shape * C + lam_fair * CMC
        rhs0 = data[:, None] * target + hold_w[:, None] * P + BtW @ ptarget + lam_shape * (C @ P) + lam_fair * (CMC @ P)
        Vn = np.empty_like(V)
        dynamic = None
        if face_rows is not None:
            full = prior.copy()
            full[skin] = V
            got = [(local[v], t, co, w * ease[local[v]]) for v, t, co, w in face_rows(full) if local[v] >= 0]
            if got:
                li = np.array([g[0] for g in got])
                dynamic = (li, np.array([g[1] for g in got]), np.array([g[2] for g in got]), np.array([g[3] for g in got]))
        for axis in range(3):
            H = H0 + lam_sym * (sym[+1] if axis == 0 else sym[-1])
            rhs = rhs0[:, axis].copy()
            if dynamic is not None:
                li, tg, co, wd = dynamic
                on = co[:, axis]
                wa = np.where(on, wd, 0.0)
                H = H + sp.coo_matrix((wa, (li, li)), shape=(n, n))
                np.add.at(rhs, li, wa * tg[:, axis])
            for row, target_p, coords, weight in feature_rows:
                if coords[axis]:
                    H = H + weight * (row.T @ row)
                    rhs += weight * target_p[axis] * np.asarray(row.todense()).ravel()
            Vn[:, axis] = factorized(H.tocsc())(rhs)
        V = Vn
        trusted = w > 0.25
        info = {"pass": k + 1, "beta": beta, "reach": reach, "dataVertices": int(trusted.sum()), "pullSamples": int((wp > 0).sum()),
                "meanPlaneMm": float(np.abs(plane[trusted]).mean() * 1000) if trusted.any() else 0.0}
        passes.append(info)
        if on_pass is not None:
            full = prior.copy()
            full[skin] = V
            on_pass(k + 1, total, full, info)
        if k + 1 == len(schedule) and repairs < REPAIRS:
            # where the skin folded (a triangle turned against the prior's) or passes through itself where the prior does not,
            # stiffen there and solve again at the final scale
            # lip on lip and lid on lid is a closed mouth and a closed eye's margin, not a fold
            crossing = [q for q in _crossing(V, F).tolist() if tuple(sorted(q)) not in crossing_prior
                        and not contact[F[q]].all()]
            bad = np.union1d(_flipped_faces(V, reference, F), np.asarray(crossing, np.int64).ravel())
            bad = bad[seen[bad]] if len(bad) else bad  # the mouth's inside is held and never seen: nothing to repair there
            if len(bad):
                repairs += 1
                hit = np.zeros(n)
                hit[np.unique(F[bad])] = 1.0
                log_rho = log_rho + np.log(REPAIR_STIFFEN) * np.minimum(1.0, blend(hit, 2) * 3.0)
                C, CMC = operators(log_rho)
                near_bad = blend(hit, 2) > 0
                # a feature's pull that folds the skin is eased too (a landmark may ask more than the lids can give)
                feature_rows = [(row, target_p, coords, weight * (REPAIR_EASE if near_bad[row.indices].any() else 1.0))
                                for row, target_p, coords, weight in feature_rows]
                ease = np.where(near_bad, ease * REPAIR_EASE, ease)
                schedule += [1.0] * FINAL
                info["stiffened"] = int((hit > 0).sum())
    # final measures
    q, fid = mold.closest(V)
    nq = mold.face_normals[fid]
    dev = np.einsum("ij,ij->i", V - q, nq)
    agree = np.einsum("ij,ij->i", vertex_normals(V, F), nq)
    trust = base * np.clip((agree - floor) / 0.4, 0, 1) * (1.0 - mold.ridge[fid]) * (~mold.hair[fid]) * (~mold.eye[fid]) * (~mold.thin[fid])
    out = prior.copy()
    out[skin] = V
    offset = out - prior
    for inner, around in (("eyeball_l", "eye_socket_l"), ("eyeball_r", "eye_socket_r"), ("tongue", "mouth")):
        if inner in c.regions and around in c.regions:
            out[c.regions[inner]] = prior[c.regions[inner]] + offset[c.regions[around]].mean(axis=0)
    full_trust = np.zeros(N)
    full_trust[skin] = trust
    deviation = np.full(N, np.nan)
    deviation[skin] = dev
    return Result(vertices=out, trust=full_trust, deviation=deviation, passes=passes, cranium=crown_info)


def hair_part(mold: Mold, skin_V: np.ndarray, skin_F: np.ndarray, max_faces: int = HAIR_FACES, cap: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """The mold's hair as a closed solid wearable. On a HAIR_VOXEL grid around the hair faces: the hair's core is what is inside
    the mold, more than HAIR_CORE outside the solved skin and nearer a hair face than any other face of the mold (pieces under
    HAIR_CRUMB of the largest dropped); it is extended HAIR_TUCK under the skin within HAIR_REACH of the core, so it closes just under the scalp
    with no gap; its edge faired (closing and opening over HAIR_FAIR voxels), then smoothed, contoured (marching cubes),
    Taubin-smoothed, wound outward and decimated to `max_faces`.
    Returns vertices, faces (empty when the mold has no hair, or less than HAIR_LEAST_M3 of it: a bald head's brows and shadows
    the colours took for hair) and the counts; it never raises for a head with little or no hair."""
    import open3d as o3d
    from scipy import ndimage
    from skimage.measure import marching_cubes

    empty = (np.zeros((0, 3)), np.zeros((0, 3), np.int64), {"faces": 0, "dropped": 0, "volumeL": 0.0})
    core_out, fair, tuck = (CAP_CORE, CAP_FAIR, HAIR_TUCK) if cap else (HAIR_CORE, HAIR_FAIR, HAIR_TUCK)
    if not mold.hair.any():
        return empty
    centres = mold.V[mold.F[mold.hair]].mean(axis=1)
    lo, hi = centres.min(axis=0) - 0.02, centres.max(axis=0) + 0.02
    size = CAP_VOXEL if cap else HAIR_VOXEL
    dims = np.ceil((hi - lo) / size).astype(int) + 1
    axes = [lo[k] + size * np.arange(dims[k]) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)
    inside = mold.scene.compute_occupancy(o3d.core.Tensor(grid), nsamples=3).numpy().reshape(dims) > 0.5
    skin_scene = o3d.t.geometry.RaycastingScene()
    skin_scene.add_triangles(o3d.core.Tensor(skin_V.astype(np.float32)), o3d.core.Tensor(skin_F.astype(np.uint32)))
    sd = skin_scene.compute_signed_distance(o3d.core.Tensor(grid), nsamples=3).numpy().reshape(dims)
    # hair is where the mold's nearest surface is a hair face (a cheek bulging past the skin is not)
    def distance(mask: np.ndarray) -> np.ndarray:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(mold.V.astype(np.float32)), o3d.core.Tensor(mold.F[mask].astype(np.uint32)))
        return scene.compute_distance(o3d.core.Tensor(grid)).numpy().reshape(dims)

    near_hair = distance(mold.hair)
    if cap:  # a bun's strands and a nape's wisps are sheets enclosing nothing: the hair is also what lies within CAP_SHEET of one
        inside = inside | (near_hair <= CAP_SHEET)
    core = inside & (sd > core_out) & (near_hair <= distance(~mold.hair))
    labels, count = ndimage.label(core)
    if not count:
        return empty
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    keep = sizes >= HAIR_CRUMB * sizes.max()
    keep[0] = False
    dropped = int(((sizes > 0) & ~keep).sum())
    kept = keep[labels]
    band = inside & (sd > -tuck) & ndimage.binary_dilation(kept, iterations=int(round(HAIR_REACH / size)))
    solid = kept | band
    # the cut where the hair meets the skin faired: closed then opened over HAIR_FAIR voxels, smoothed wider
    solid = ndimage.binary_closing(np.pad(solid, fair + 2), iterations=fair)
    solid = ndimage.binary_opening(solid, iterations=fair)[fair:-fair, fair:-fair, fair:-fair] if not cap else solid[fair:-fair, fair:-fair, fair:-fair]
    field = ndimage.gaussian_filter(solid.astype(np.float32), 1.0 if cap else 1.6)
    volume = float(solid.sum()) * size ** 3
    if volume < HAIR_LEAST_M3 or not float(field.min()) < 0.5 < float(field.max()):
        # a bald head's few hair-coloured faces (brows, a shadow) leave less than a wearable: no hair, said in the counts
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), {"faces": 0, "dropped": dropped, "volumeL": volume * 1000.0}
    verts, faces, _, _ = marching_cubes(field, 0.5)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector((verts - 2.0) * size + lo),  # two voxels of padding
                                     o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh = mesh.filter_smooth_taubin(number_of_iterations=30)
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.triangles, np.int64)
    label = carrier._components(len(V), F)[F[:, 0]] if len(F) else np.zeros(0, np.int64)
    if len(F):
        big = np.bincount(label)
        F = F[big[label] >= HAIR_CRUMB * big.max()]
        used, inverse = np.unique(F, return_inverse=True)
        V, F = V[used], inverse.reshape(-1, 3)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    if volume < 0:
        F, volume = F[:, ::-1].copy(), -volume
    if volume < HAIR_LEAST_M3:  # a few wisps where the mold stands off the head are not hair
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), {"faces": 0, "dropped": dropped, "volumeL": volume * 1000.0}
    return V, F[:max_faces], {"faces": int(len(F[:max_faces])), "dropped": dropped, "volumeL": volume * 1000.0}


def hair_covered(points: np.ndarray, HV: np.ndarray, HF: np.ndarray, reach: float = 0.003) -> float:
    """The share of `points` (the sculpt's hair-coloured surface) inside the hair solid or within `reach` of it."""
    if not len(HF) or not len(points):
        return 0.0
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(HV.astype(np.float32)), o3d.core.Tensor(HF.astype(np.uint32)))
    sd = scene.compute_signed_distance(o3d.core.Tensor(points.astype(np.float32)), nsamples=3).numpy()
    return float((sd <= reach).mean())


# ---------------------------------------------------------------------------------------------------------------- checks


def skin_faces(c: carrier.Carrier) -> np.ndarray:
    return c.faces[np.isin(c.faces, c.regions["skin"]).all(axis=1)].astype(np.int64)


def seen_faces(c: carrier.Carrier, faces: np.ndarray) -> np.ndarray:
    """Which of `faces` (N-indexed) can ever be seen from outside: all but those wholly on the mouth's bag (the pocket behind
    the lips' seam). A triangle turned over in there is no fold of the skin, and is never a reason to ease the lips."""
    bag = np.zeros(len(c.weights), bool)
    bag[c.regions["mouth"]] = True
    return ~bag[faces].all(axis=1)


def local_skin_faces(c: carrier.Carrier) -> np.ndarray:
    """The skin's faces numbered over the skin's own vertices (`regions["skin"]` order)."""
    skin = c.regions["skin"]
    local = np.full(len(c.weights), -1, np.int64)
    local[skin] = np.arange(len(skin))
    return local[skin_faces(c)]


def head_faces(c: carrier.Carrier, faces: np.ndarray) -> np.ndarray:
    """Which of `faces` lie on the head or the neck (every corner)."""
    ids = np.unique(np.concatenate([c.regions[r] for r in ("head", "neck", "ear_l", "ear_r", "scalp", "face")]))
    return np.isin(faces, ids).all(axis=1)


UNFOLD_ROUNDS = 16
UNFOLD_RINGS = 3


def unfold(before: np.ndarray, after: np.ndarray, faces: np.ndarray, contact: np.ndarray | None = None,
           toward: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """`after` with every triangle turned over against `before`, and every pair of triangles crossing that does not cross in
    `before` (but lip on lip and lid on lid: `contact`, per vertex), undone: about each, the move is halved (blended over
    UNFOLD_RINGS rings), at most UNFOLD_ROUNDS times. The move is the one from `toward` (a sound surface near `after`: the
    solve's own start, with the face already placed) when given, else from `before`: a fold in a lip must never send the
    mouth back to the fitted body's, centimetres off the sculpt. Returns the vertices and how many vertices were eased."""
    n = len(before)
    A = adjacency(n, faces)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    out = after.copy()
    eased = np.zeros(n, bool)
    crossing_before = {tuple(sorted(q)) for q in _crossing(before, faces).tolist()}
    home = before if toward is None else toward
    for _ in range(UNFOLD_ROUNDS):
        bad = list(_flipped_faces(out, before, faces))
        for q in _crossing(out, faces).tolist():
            if tuple(sorted(q)) not in crossing_before and (contact is None or not contact[faces[q]].all()):
                bad += q
        if not bad:
            break
        m = np.zeros(n)
        m[np.unique(faces[np.asarray(bad, np.int64)])] = 1.0
        for _ in range(UNFOLD_RINGS):
            m = np.maximum(m, (A @ m) / deg)
        eased |= m > 0
        out -= 0.5 * m[:, None] * (out - home)
    return out, int(eased.sum())


TURN_RINGS = 2  # rings over which a neighbourhood's turn is read (a fold a few triangles wide does not set its own)
TURN_STEADY = 0.03  # the share of "no turn" mixed into each neighbourhood's reading


def local_turns(before: np.ndarray, after: np.ndarray, faces: np.ndarray, rings: int = TURN_RINGS) -> np.ndarray:
    """Per vertex, the rotation (3, 3) that best takes its neighbourhood's edges in `before` onto `after`'s (the proper
    rotation nearest the sum of their outer products over `rings` rings): how the surface about it turned, whatever a single
    triangle did."""
    n = len(before)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    db, da = before[e[:, 1]] - before[e[:, 0]], after[e[:, 1]] - after[e[:, 0]]
    S = np.zeros((n, 9))
    np.add.at(S, e[:, 0], (db[:, :, None] * da[:, None, :]).reshape(-1, 9))
    size = np.zeros(n)
    np.add.at(size, e[:, 0], np.linalg.norm(db, axis=1) * np.linalg.norm(da, axis=1))
    A = adjacency(n, faces)
    for _ in range(rings):
        S = S + A @ S
        size = size + A @ size
    # a neighbourhood squashed nearly flat or to a line says little of its turn: a little of "no turn" steadies it
    S = S.reshape(n, 3, 3) + (TURN_STEADY * size)[:, None, None] * np.eye(3)
    U, _, Vt = np.linalg.svd(S)
    R = np.einsum("nji,nkj->nik", Vt, U)  # V U^T
    bad = np.linalg.det(R) < 0
    if bad.any():
        Vt = Vt.copy()
        Vt[bad, 2] *= -1.0
        R = np.einsum("nji,nkj->nik", Vt, U)
    return R


def _flipped_faces(V: np.ndarray, prior: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The faces of `V` turned over against `prior`'s: a face whose normal opposes the prior's once that is carried by the
    turn of the surface about it (`local_turns`). An ear swung out by more than a right angle is turned, not turned over; a
    triangle pushed through its neighbours is."""
    a = np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])
    b = np.cross(prior[faces[:, 1]] - prior[faces[:, 0]], prior[faces[:, 2]] - prior[faces[:, 0]])
    R = local_turns(prior, V, faces)
    carried = np.einsum("fkij,fj->fi", R[faces], b)  # the prior's normal, turned as each corner's neighbourhood turned
    return np.where(np.einsum("ij,ij->i", a, carried) < 0)[0]


def flipped(V: np.ndarray, prior: np.ndarray, faces: np.ndarray) -> int:
    """Faces turned over against the prior's (`_flipped_faces`)."""
    return int(len(_flipped_faces(V, prior, faces)))


def folds_about(V: np.ndarray, prior: np.ndarray, faces: np.ndarray, seen: np.ndarray, ids: np.ndarray,
                contact: np.ndarray) -> int:
    """How many triangles touching the vertices `ids` are turned over against `prior` (of the `seen` faces) or pass through
    the skin where `prior` does not (lip on lip and lid on lid, `contact`, aside)."""
    about = np.zeros(len(V), bool)
    about[np.asarray(ids, np.int64)] = True
    near = about[faces].any(axis=1)
    flips = _flipped_faces(V, prior, faces[seen & near])
    crossing = {tuple(sorted(q)) for q in _crossing(V, faces).tolist()} - {tuple(sorted(q)) for q in _crossing(prior, faces).tolist()}
    crossing = [q for q in crossing if (near[list(q)].any()) and not contact[faces[list(q)]].all()]
    return int(len(flips) + len(crossing))


def contact_vertices(c: carrier.Carrier) -> np.ndarray:
    """(N,) bool: the lips, the mouth and the lids, where the skin meets itself on purpose (a closed mouth, a closed eye's
    margin)."""
    out = np.zeros(len(c.weights), bool)
    for r in ("lips", "mouth", "eye_l", "eye_r", "eye_socket_l", "eye_socket_r"):
        out[c.regions[r]] = True
    return out


def self_intersections(V: np.ndarray, faces: np.ndarray, prior: np.ndarray | None = None, contact: np.ndarray | None = None) -> int:
    """Pairs of triangles that cross; with `prior`, only the pairs that do not cross in the prior too; with `contact` (per
    vertex), not the pairs whose corners are all contact vertices (lip on lip, lid on lid)."""
    pairs = {tuple(sorted(q)) for q in _crossing(V, faces).tolist()}
    if prior is not None:
        pairs -= {tuple(sorted(q)) for q in _crossing(prior, faces).tolist()}
    if contact is not None:
        pairs = {q for q in pairs if not contact[faces[list(q)]].all()}
    return len(pairs)


GAP_ROWS = 14  # heights between the jaw's top and the skull's top at which the head's sides are compared with the sculpt's
GAP_AHEAD = (0.03, 0.03)  # metres: the rays run between the skin's back and front less these (the face's and the nape's rounding)
GAP_TOP = 0.025  # metres under the head's top where the last row is (rays that graze the crown measure nothing)
GAP_EAR = 0.015  # metres: a ray whose sculpt hit lies this far outside the skin's is an ear, a wisp or a bun, not the head's side


def head_gaps(V: np.ndarray, faces: np.ndarray, mold: Mold, ids: np.ndarray) -> dict:
    """How far the skin's head lies inside the sculpt's, at its sides, row by row: at GAP_ROWS heights over the head vertices
    `ids` (without the ears), x-rays from both sides at many depths meet the skin and the sculpt (any face of it: the hair's
    outer surface where the hair covers the head, the bare head where it does not); the gap is the sculpt's distance from the
    middle plane less the skin's. Rays whose skin hit is on an ear's vertices, or whose gap is past GAP_EAR (an ear, a wisp, a bun)
    are left out; a row needs 5 rays. Returns {rows: [(y, median gap in metres)], worstMm: the largest |median|, outsideMm: the
    most the skin stands outside the sculpt at any row (0 when none), medianMm: the median of the medians}."""
    import open3d as o3d

    c = carrier.load()
    ear = np.zeros(len(V), bool)
    ear[np.concatenate([c.regions["ear_l"], c.regions["ear_r"]])] = True
    skin = o3d.t.geometry.RaycastingScene()
    skin.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(np.asarray(faces, np.uint32)))
    head = V[ids]
    lo, hi = float(np.percentile(head[:, 1], 25)), float(head[:, 1].max()) - GAP_TOP
    rows = []
    for y in np.linspace(lo, hi, GAP_ROWS):
        near = head[np.abs(head[:, 1] - y) < 0.01]
        if len(near) < 8:
            continue
        zs = np.linspace(float(near[:, 2].min()) + GAP_AHEAD[0], float(near[:, 2].max()) - GAP_AHEAD[1], 24)
        gaps = []
        for side in (1.0, -1.0):
            o = np.array([[side * 0.5, y, z] for z in zs], np.float32)
            d = np.tile(np.array([[-side, 0.0, 0.0]], np.float32), (len(zs), 1))
            ts = skin.cast_rays(o3d.core.Tensor(np.concatenate([o, d], axis=1)))
            tm = mold.scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], axis=1)))
            a, b = ts["t_hit"].numpy().astype(np.float64), tm["t_hit"].numpy().astype(np.float64)
            f = ts["primitive_ids"].numpy().astype(np.int64)
            ok = np.isfinite(a) & np.isfinite(b)
            ok[ok] &= ~ear[np.asarray(faces)[f[ok]]].any(axis=1)
            gap = a - b  # the skin's hit comes later along the ray (farther from the side) when it lies inside the sculpt
            ok &= gap < GAP_EAR
            gaps += list(gap[ok])
        if len(gaps) >= 5:
            rows.append((float(y), float(np.median(gaps))))
    meds = np.array([m for _, m in rows]) if rows else np.zeros(0)
    return {"rows": rows, "worstMm": float(np.abs(meds).max() * 1000.0) if len(meds) else 0.0,
            "outsideMm": float(max(-meds.min(), 0.0) * 1000.0) if len(meds) else 0.0,
            "medianMm": float(np.median(meds) * 1000.0) if len(meds) else 0.0}


COVER_REACH = 0.05  # metres: an outward ray from a skin vertex looks this far for flesh standing out past it
COVER_START = 0.0001  # metres: the ray starts this far off the vertex along its normal


def tissue_cover(V: np.ndarray, F: np.ndarray, ids: np.ndarray, core: tuple[np.ndarray, np.ndarray],
                 fat: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
    """What lies under the skin vertices `ids` of the surface `V` (faces `F`, N-indexed): `core` the muscles' and bones' triangles joined
    (vertices, faces) and `fat` the fat's inner boundary. Per vertex: `coverMm`, the distance to the nearest muscle or bone surface (the
    least thickness of tissue under it: fat and skin), negative where that flesh stands out past the skin; `fatMm` the same to the fat's
    inner boundary; `coreOut`, `fatOut` whether flesh stands out past it. Standing out is read by a ray from the vertex out along its
    normal (COVER_REACH): it leaves a solid it is inside of through a face that turns the way the ray goes (a closed muscle or bone, or the
    fat's boundary, whose faces turn out toward the skin); a ray that meets another body part from outside meets a face turned against it."""
    import open3d as o3d

    N = vertex_normals(V, F)[ids]
    P = V[ids]
    out = {}
    for name, (fv, ff) in (("core", core), ("fat", fat)):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(fv.astype(np.float32)), o3d.core.Tensor(ff.astype(np.uint32)))
        dist = scene.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy().astype(np.float64)
        rays = np.concatenate([P + COVER_START * N, N], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))
        t = hit["t_hit"].numpy().astype(np.float64)
        pid = np.where(np.isfinite(t), hit["primitive_ids"].numpy().astype(np.int64), 0)
        tri = fv[ff[pid]]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        standing = np.isfinite(t) & (t < COVER_REACH) & (np.einsum("ij,ij->i", fn, N) > 0)
        out[name] = (dist, standing)
    core_d, core_out = out["core"]
    fat_d, fat_out = out["fat"]
    return {"coverMm": np.where(core_out, -core_d, core_d) * 1000.0, "fatMm": np.where(fat_out, -fat_d, fat_d) * 1000.0,
            "coreOut": core_out, "fatOut": fat_out}


def digits_apart(V: np.ndarray, gap: float = 0.0003) -> dict[str, int]:
    """Per hand and foot, how many digits are apart from their neighbours (their last bones' vertices more than `gap` from the
    next digit's): five each when the carrier's digits survived."""
    from scipy.spatial import cKDTree

    c = carrier.load()
    owner = np.argmax(c.weights, axis=1)
    out = {}
    for kind, names in (("fingers", lambda k, s: [f"finger{k}-2.{s}", f"finger{k}-3.{s}"]),
                        ("toes", lambda k, s: [f"toe{k}-2.{s}"] + ([f"toe{k}-3.{s}"] if k > 1 else []))):
        for s in ("L", "R"):
            groups = []
            for k in range(1, 6):
                ids = [c.bones.index(b) for b in names(k, s)]
                groups.append(V[np.isin(owner, ids)])
            apart = 0
            for k in range(5):
                near = [groups[j] for j in (k - 1, k + 1) if 0 <= j < 5]
                ok = all(len(groups[k]) and len(g) and cKDTree(g).query(groups[k])[0].min() > gap for g in near)
                apart += int(ok)
            out[f"{kind}_{s}"] = apart
    return out


def _crossing(V: np.ndarray, faces: np.ndarray) -> np.ndarray:
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(faces.astype(np.int32)))
    return np.asarray(mesh.get_self_intersecting_triangles()).reshape(-1, 2)


def roughness(V: np.ndarray, prior: np.ndarray, faces: np.ndarray, ids: np.ndarray) -> float:
    """The offset field's roughness: the 95th percentile over `ids` of |L(L(V - P))| with L the uniform graph Laplacian (m). A
    smooth bump of any size scores near zero; a bump a few edges wide (noise, a crease) scores its height."""
    A = adjacency(len(V), faces)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)

    def lap(x: np.ndarray) -> np.ndarray:
        return x - (A @ x) / deg[:, None]

    bi = lap(lap(V - prior))
    return float(np.percentile(np.linalg.norm(bi[ids], axis=1), 95)) if len(ids) else 0.0


# ---------------------------------------------------------------------------------------------------------------- detail


def subdivide(V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, extra: np.ndarray) -> tuple:
    """One Loop subdivision of a closed mesh: positions by Loop's masks, UVs (and the per-vertex `extra` values) at edge middles."""
    n = len(V)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    edges, inv = np.unique(E, axis=0, return_inverse=True)
    m = len(F)
    e01, e12, e20 = inv[:m], inv[m:2 * m], inv[2 * m:]
    # the vertex opposite each edge in each face
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    opp_sum = np.zeros((len(edges), 3))
    np.add.at(opp_sum, inv, V[opp])
    count = np.bincount(inv, minlength=len(edges))
    edge_pts = np.where((count == 2)[:, None], 0.375 * (V[edges[:, 0]] + V[edges[:, 1]]) + 0.125 * opp_sum,
                        0.5 * (V[edges[:, 0]] + V[edges[:, 1]]))
    A = adjacency(n, F)
    k = np.asarray(A.sum(axis=1)).ravel()
    beta = np.where(k > 3, 3.0 / (8.0 * np.maximum(k, 1)), 3.0 / 16.0)
    newV = (1.0 - k * beta)[:, None] * V + beta[:, None] * (A @ V)
    Vout = np.concatenate([newV, edge_pts])
    Xout = np.concatenate([extra, 0.5 * (extra[edges[:, 0]] + extra[edges[:, 1]])])
    a, b, cc = F[:, 0], F[:, 1], F[:, 2]
    x, y, z = n + e01, n + e12, n + e20
    Fout = np.concatenate([np.stack([a, x, z], 1), np.stack([x, b, y], 1), np.stack([z, y, cc], 1), np.stack([x, y, z], 1)])
    # UVs: one new UV per UV edge
    EU = np.sort(np.concatenate([FUV[:, [0, 1]], FUV[:, [1, 2]], FUV[:, [2, 0]]]), axis=1)
    uedges, uinv = np.unique(EU, axis=0, return_inverse=True)
    nu = len(uv)
    UVout = np.concatenate([uv, 0.5 * (uv[uedges[:, 0]] + uv[uedges[:, 1]])])
    ua, ub, uc = FUV[:, 0], FUV[:, 1], FUV[:, 2]
    ux, uy, uz = nu + uinv[:m], nu + uinv[m:2 * m], nu + uinv[2 * m:]
    FUVout = np.concatenate([np.stack([ua, ux, uz], 1), np.stack([ux, ub, uy], 1), np.stack([uz, uy, uc], 1), np.stack([ux, uy, uz], 1)])
    return Vout, Fout, UVout, FUVout, Xout


DETAIL_NORMAL_ROUNDS = 4
DETAIL_REACH = 0.008  # metres either side of the base's own surface a ray looks for the mold: on the five bodies two thirds of
# the trusted sculpt the fine surface missed by more than 1.5 mm with 4 mm lay over 4 mm off the base (a pectoral, a
# thigh's mass); a hit on another layer is caught by the normals' agreement, the jump test and the fit's outlier test


def detail(mold: Mold, V: np.ndarray, F: np.ndarray, uv: np.ndarray, FUV: np.ndarray, trust: np.ndarray,
           reach: float = DETAIL_REACH, allow: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """The skin subdivided twice and moved onto the mold. A vertex is measured where a ray along its normal meets the mold
    within `reach` of the base's own surface there (the subdivision pulls a coarse surface inward by up to centimetres at a
    ridge, so the window is centred where the base is, not where the subdivision put the vertex), agreeing in normal and
    neither ridge nor hair, on the trusted skin (trust above 0.4, faded in up to 0.8) and where `allow` (per vertex,
    `relief.allowed`: 0 on the parts the solve shapes itself or the carrier keeps) lets it. The height is `relief.fit`'s: the
    mold's offset followed in full where measured (its outliers dropped, its grain under a few millimetres not chased), carried
    on smoothly and dying away to the base's own surface where it was not, with no step."""
    import open3d as o3d

    from anatomy.grow import relief

    share = np.clip((np.asarray(trust, np.float64) - 0.4) / 0.4, 0.0, 1.0)
    if allow is not None:
        share = share * np.asarray(allow, np.float64)
    fine = relief.subdivided(V, F, uv, FUV, share)
    # the direction a vertex moves along: its normal averaged over a few rings, so neighbours about a crease (an elbow, an
    # armpit, a lid) do not part or cross when moved together
    A = adjacency(len(fine.vertices), fine.faces)
    deg = np.asarray(A.sum(axis=1)).ravel()
    nv = fine.normals
    for _ in range(DETAIL_NORMAL_ROUNDS):
        nv = (A @ nv + nv) / (deg + 1.0)[:, None]
    nv = nv / np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-30)
    fine.shrink = np.einsum("ij,ij->i", fine.shrink[:, None] * fine.normals, nv)
    fine.normals = nv
    P = fine.vertices
    centre = P + fine.shrink[:, None] * nv
    disp = np.zeros(len(P))
    ok = np.zeros(len(P), bool)
    live = np.where(fine.allowed > 0)[0]
    for sign in (1.0, -1.0):
        rays = np.concatenate([centre[live] - sign * nv[live] * reach, sign * nv[live]], axis=1).astype(np.float32)
        hit = mold.scene.cast_rays(o3d.core.Tensor(rays))
        th = hit["t_hit"].numpy().astype(np.float64)
        fid = hit["primitive_ids"].numpy().astype(np.int64)
        good = np.isfinite(th) & (th < 2 * reach)
        fid = np.where(good, fid, 0)
        good &= (np.abs(np.einsum("ij,ij->i", mold.face_normals[fid], nv[live])) > 0.8) & (mold.ridge[fid] < 0.3) & ~mold.hair[fid]
        d = sign * (th - reach)  # from the base's own surface
        better = good & (~ok[live] | (np.abs(d) < np.abs(disp[live] - fine.shrink[live])))
        disp[live[better]] = fine.shrink[live[better]] + d[better]
        ok[live[better]] = True
    height, fitted = relief.fit(fine, disp, ok)
    info = {"vertices": int(len(P)), "faces": int(len(fine.faces)), "measured": int(ok.sum()),
            "measuredMeanMm": float(np.abs(disp[ok] - fine.shrink[ok]).mean() * 1000) if ok.any() else 0.0, **fitted}
    return P + height[:, None] * nv, fine.faces, fine.uv, fine.face_uv, info
