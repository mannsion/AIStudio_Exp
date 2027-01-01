"""`body_proxy` (CPU): the person as a smooth parametric body, built before anything is drawn (the pose phase's body proxy). The body is
NAVER's Anny (pip `anny`, code Apache-2.0, MakeHuman's CC0 assets: default `anny` rig of 104 bones, `anny` topology) driven by its
phenotype values, posed in the engine's A-pose and put in the character frame (metres, +Y up from the soles at y = 0, +Z the front, +X
the subject's left, centred over the origin: the bounding box of the body is centred in x and z).

The pose: arms straight `armDeg` out from the sides in the body's plane, palms facing forward (thumbs outward), the four fingers
straight and fanned a little apart; legs straight with the ankle centres `ankleGapM` apart, feet flat and the toes forward; spine,
neck and head as the model's rest pose has them. It is written as one world rotation per bone (Anny's "world" pose
parameterization: bone poses, one 4x4 each), each bone turned about its own head so the chain meets: the shoulder swings the arm to
the direction, the elbow the forearm, the forearm's twist to the palm is shared between the two forearm bones and the wrist, each
finger's bones are aimed along the finger's own direction.

Height is solved: the `height` phenotype is moved (secant steps on the stature, which is linear in it) until the body stands
`statureM` tall within 0.5 mm (the contract says 2 mm); a stature Anny cannot reach with the other phenotypes is refused with the
range it can. With `fit`, the `free` phenotype values (in that order, never `height`) are moved by a bounded coordinate search (steps
0.25 down to 0.015, at most FIT_BODIES bodies, each with its height solved again) until every measure is inside its band (searched
35 % inside each band's ends, so a body lands in the middle third of each band, never at an end; judged against the band itself); `inBand` says whether they all are, `iterations` how many bodies were made.

Phenotype names are the engine's, one to one with Anny's labels: gender, age, muscle, weight, height, proportions, cupsize, firmness,
each in [0, 1]; a name left out keeps Anny's middle value (0.5), except gender, which takes the sex's end (female 1, male 0) so
the sex always matches the body. Anny's own axes: gender 0 male, 1 female; age 0 baby, 1/3 child, 2/3 young adult, 1 old (0.5 is a
teenager); weight, muscle, proportions, cupsize and firmness run from least to most. Anny's race labels and local shape changes are
not used (race stays at Anny's equal mix).

Measures (all on the posed body, metres and kilograms): mass is the closed surface's volume at 985 kg/m^3; BMI mass over stature
squared. The chest, waist and hip circumferences are the perimeter of the torso's own cross-section loop at a height (the loop of the
slice that encloses the spine's centre line at that height, so the arms are never in it; a height where an arm joins that loop is refused): the chest at the nipples, the waist the narrowest loop between 30 % and 80 % of the way
from the hips up to the nipples, the hips the widest loop within 3 cm of the buttocks' most backward point. The shoulder width is
acromion to acromion (the highest surface point on each side over the shoulder joint, within the deltoid's lateral band), the hip
width the widest x-extent of the torso loop around the hips (front view).

Outputs: `proxy.glb` (metres, character frame): the body plus the two eyeball shells, three closed outward-wound pieces (the eye
sockets are 3 cm pits without the eyeballs, which a depth pass would draw as holes); Anny's tongue (inside the mouth) is left out.
Every other piece of the glTF is one mesh of vertices and triangles as Anny makes them (13.3 k vertices and 26.7 k faces for the body).
`landmarks.json` ({"schema": "aistudio.landmarks/1", "points": {id: [x, y, z]}}) with the COCO-WholeBody body and feet names Anny's own
keypoint regressor gives (nose, left_eye, ..., left_ankle, left_big_toe, left_small_toe, left_heel, and the right ones), each hand's 21
points `<side>_hand_0`..`<side>_hand_20` (OpenPose order: 0 the wrist, 1-4 the thumb, 5-8 the index, 9-12 the middle, 13-16 the ring,
17-20 the little finger, base to tip: the bones' heads, the tips on the surface), the face ids (eye_inner_L/R, eye_outer_L/R, ear_L/R,
mouth_corner_L/R, lip_upper, lip_lower, nostril_L/R), nipple_L/R, navel, pubic_symphysis, anus, buttock_L/R and the sex's genital
points (female clitoris, introitus; male penis_base, glans_tip, scrotum). Every landmark but the joints (shoulders, elbows, wrists,
hips, knees, ankles, the hand joints other than the tips) is a point on the surface. Anny has no genitals: the genital points,
the pubic symphysis and the anus are placed on the midline of the body's own surface by their height over the crotch (the highest
point between the legs; the symphysis at 55 % of the way up to the hip joint; female clitoris at 55 % and introitus at 12 % of that
rise, male penis_base at 85 %, glans_tip 45 %, scrotum 20 %; the anus on the back at 12 %). `body.json` is the result.

Params: `sex`, `phenotype`, `statureM`, `armDeg`, `ankleGapM`, `fit` ({bands, free} or null). Result: `BodyProxyResult` (contracts/api.ts).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.mesh import save_glb

OP = "body_proxy"

GLB = "proxy.glb"
LANDMARKS = "landmarks.json"
BODY = "body.json"

PHENOTYPES = ("gender", "age", "muscle", "weight", "height", "proportions", "cupsize", "firmness")
MEASURES = ("bmi", "waistToHeight", "waistToHip", "chestToWaist", "shoulderToHip")
DENSITY = 985.0  # kg/m^3
STATURE_TOLERANCE = 0.0005  # metres; the contract's 2 mm with room to spare
HEIGHT_STEPS = 12
FIT_BODIES = 48
FIT_STEPS = (0.25, 0.12, 0.06, 0.03, 0.015)
FIT_SWEEPS = 3
BAND_MARGIN = 0.35  # the search aims this share of a band's width inside each end: the middle third (a body at a band's end looked gaunt, 2026-11-03)

# the fingers fanned a little apart: degrees from the middle finger's direction in the palm plane, toward the thumb positive
FAN_DEG = {2: 6.0, 3: 0.0, 4: -6.0, 5: -13.0}
# the forearm's twist to the palm: the share each bone takes (the wrist and the hand take all of it)
TWIST_LOWERARM01 = 0.25
TWIST_LOWERARM02 = 0.6

# vertices of Anny's `anny` topology by the base mesh's own index (stable across phenotypes and poses); found on the model's mesh
NIPPLE_L = tuple(range(8434, 8450))  # the small dense cluster that is the nipple; the right side is 6672 lower
MIRROR = 6672
NAVEL = 4121
EYE_INNER_L, EYE_OUTER_L = 7796, 7782  # the left eye opening's nearest and farthest lid-margin vertices to the midline
EYE_INNER_R, EYE_OUTER_R = 1104, 1090
MOUTH_CORNER_L, MOUTH_CORNER_R = 7272, 527
LIP_UPPER, LIP_LOWER = 538, 540  # the mouth line's middle vertices
NOSTRIL_L, NOSTRIL_R = 7157, 397  # the middle of each side of the nose's underside

# genital placement: height over the crotch as a share of the rise from the crotch to the symphysis (see the docstring)
SYMPHYSIS_OF_HIP = 0.55
GENITAL_RISE = {"clitoris": 0.55, "introitus": 0.12, "penis_base": 0.85, "glans_tip": 0.45, "scrotum": 0.20}
ANUS_RISE = 0.12

JOINT_IDS = {f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
FINGERS = (1, 2, 3, 4, 5)  # Anny's finger numbers: 1 the thumb, 2 the index ... 5 the little finger


# ---------------------------------------------------------------------------------------------------------------- rotations


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("A zero-length direction in the pose.")
    return v / n


def _swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation matrix turning the unit vector a onto the unit vector b."""
    a, b = _unit(a), _unit(b)
    c = float(a @ b)
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        axis = _unit(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]))
        return _axis_angle(axis, math.pi)
    v = np.cross(a, b)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = _unit(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _twist(rotation: np.ndarray, axis: np.ndarray) -> float:
    """The angle of `rotation`'s twist about the unit `axis` (swing-twist decomposition), in (-pi, pi]."""
    t = float(np.trace(rotation))
    w = math.sqrt(max(0.0, 1.0 + t)) / 2.0
    if w < 1e-9:
        x = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
        v = np.sqrt(np.maximum(0.0, (np.diag(rotation) + 1.0) / 2.0)) * np.where(x >= 0, 1.0, -1.0)
    else:
        v = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]) / (4.0 * w)
    angle = 2.0 * math.atan2(float(v @ axis), w)
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------------------------- the model


_MODEL: dict[str, Any] = {}


def load_model() -> dict[str, Any]:
    """Anny with its constants, built once per process (the first time parses MakeHuman's assets unless ANNY_CACHE_DIR holds them)."""
    if _MODEL:
        return _MODEL
    try:
        import torch
        from anny import Anny, KeypointsRegressor
        from anny.face_segmentation import get_face_segmentation_mask
    except ImportError as error:
        raise RuntimeError(f"The body proxy needs the `anny` package ({error}).") from error
    model = Anny(rig="anny", topology="anny", phenotypes="all", skinning_method="lbs")
    faces = model.faces.numpy().astype(np.int64)
    base = model.base_mesh_vertex_indices.numpy().astype(np.int64)
    base_to_model = {int(b): i for i, b in enumerate(base)}
    tongue = get_face_segmentation_mask(model, ["tongue"]).numpy()
    kept = faces[~tongue]
    used = np.unique(kept)
    renumber = np.full(len(base), -1, np.int64)
    renumber[used] = np.arange(len(used))
    labels = {label: i for i, label in enumerate(model.bone_labels)}
    regressor = KeypointsRegressor.coco(model)
    _MODEL.update(torch=torch, model=model, faces=faces, base_to_model=base_to_model, kept_vertices=used, kept_faces=renumber[kept],
                  labels=labels, parents=list(model.bone_parents), regressor=regressor, coco=list(regressor.labels))
    return _MODEL


def _vertex(base_id: int) -> int:
    return _MODEL["base_to_model"][int(base_id)]


def _to_character(v: np.ndarray) -> np.ndarray:
    """Anny's frame (x left, y back, z up) in the character frame (x left, y up, z front)."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def _from_character(v: np.ndarray) -> np.ndarray:
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)


# ---------------------------------------------------------------------------------------------------------------- the pose


def _bone(name: str) -> int:
    return _MODEL["labels"][name]


class _Pose:
    """One body's rest model and the bone rotations that put it in the A-pose."""

    def __init__(self, rest: dict[str, Any], arm_deg: float, ankle_gap: float):
        self.heads = rest["rest_bone_heads"][0].numpy()
        self.rest_poses = rest["rest_bone_poses"][0].numpy()
        self.arm = math.radians(arm_deg)
        self.gap = ankle_gap
        self.turn: dict[int, np.ndarray] = {}

    def head(self, name: str) -> np.ndarray:
        return self.heads[_bone(name)]

    def axis(self, name: str, toward: str | None = None) -> np.ndarray:
        """A bone's rest direction: its head to `toward`'s head, else the bone's own y-axis."""
        if toward is not None:
            return _unit(self.head(toward) - self.head(name))
        return _unit(self.rest_poses[_bone(name), :3, 1])

    def aim(self, name: str, rest_direction: np.ndarray, direction: np.ndarray) -> None:
        self.turn[_bone(name)] = _swing(rest_direction, direction)

    def matrices(self) -> np.ndarray:
        """Bone j's transform of the rest model: its parents' times a rotation about its own rest head, so that its world rotation is the one asked for (a bone
        with none follows its parent)."""
        parents = _MODEL["parents"]
        out = np.zeros((len(parents), 4, 4))
        for j, p in enumerate(parents):
            above = out[p] if p >= 0 else np.eye(4)
            if j not in self.turn:
                out[j] = above
                continue
            r = above[:3, :3].T @ self.turn[j]
            d = np.eye(4)
            d[:3, :3] = r
            d[:3, 3] = self.heads[j] - r @ self.heads[j]
            out[j] = above @ d
        return out

    def build(self, foot_x: tuple[float, float]) -> None:
        """Sets the arms, hands, legs and feet. `foot_x` are the x of the two foot bones' heads (left, right) after the legs are straightened."""
        s = math.sin(self.arm)
        c = math.cos(self.arm)
        front = np.array([0.0, -1.0, 0.0])
        for side, sign in (("L", 1.0), ("R", -1.0)):
            direction = np.array([sign * s, 0.0, -c])
            # the arm: the shoulder turns the upper arm, the elbow the forearm
            self.aim(f"upperarm01.{side}", self.axis(f"upperarm01.{side}", f"lowerarm01.{side}"), direction)
            fore = _swing(self.axis(f"lowerarm01.{side}", f"wrist.{side}"), direction)
            # the hand: its rest frame (fingers, thumb side, palm) onto the wanted one (fingers along the arm, palm forward)
            wrist = self.head(f"wrist.{side}")
            f0 = _unit(self.head(f"finger3-1.{side}") - wrist)
            u = self.head(f"finger2-1.{side}") - self.head(f"finger5-1.{side}")
            t0 = _unit(u - (u @ f0) * f0)
            rest_frame = np.stack([f0, t0, sign * np.cross(f0, t0)], axis=1)
            t = sign * np.cross(front, direction)
            hand = np.stack([direction, t, front], axis=1) @ rest_frame.T
            phi = _twist(hand @ fore.T, direction)
            self.turn[_bone(f"lowerarm01.{side}")] = _axis_angle(direction, TWIST_LOWERARM01 * phi) @ fore
            self.turn[_bone(f"lowerarm02.{side}")] = _axis_angle(direction, TWIST_LOWERARM02 * phi) @ fore
            self.turn[_bone(f"wrist.{side}")] = hand
            for k, fan in FAN_DEG.items():
                finger = _axis_angle(front, sign * math.radians(fan)) @ direction
                for j in (1, 2, 3):
                    name = f"finger{k}-{j}.{side}"
                    nxt = f"finger{k}-{j + 1}.{side}"
                    self.aim(name, self.axis(name, nxt if j < 3 else None), finger)
            # the leg: the hip turns the thigh, the knee the shin, both onto the line from the hip to where the foot goes
            hip, knee, ankle = (self.head(f"{n}.{side}") for n in ("upperleg01", "lowerleg01", "foot"))
            length = float(np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee))
            x = foot_x[0] if side == "L" else foot_x[1]
            sin = (x - hip[0]) / length
            if abs(sin) > 0.8:
                raise ValueError(f"The ankles cannot be {self.gap:.2f} m apart on legs {length:.2f} m long.")
            leg = np.array([sin, 0.0, -math.sqrt(1.0 - sin * sin)])
            self.aim(f"upperleg01.{side}", _unit(knee - hip), leg)
            self.aim(f"lowerleg01.{side}", _unit(ankle - knee), leg)
            # the foot: flat on the ground and its toes forward, about the ankle
            toe = self.head(f"toe3-1.{side}") - ankle
            self.turn[_bone(f"foot.{side}")] = _axis_angle(np.array([0.0, 0.0, 1.0]), -math.pi / 2 - math.atan2(toe[1], toe[0]))


@dataclass
class _Body:
    """A made body in the character frame, grounded and centred."""

    phenotype: dict[str, float]
    vertices: np.ndarray  # every model vertex (n, 3)
    heads: np.ndarray  # the posed bones' heads
    coco: np.ndarray  # (23, 3) Anny's keypoints
    stature: float
    surface: tuple[np.ndarray, np.ndarray] = field(default=None)  # the exported vertices and faces


def make_body(phenotype: dict[str, float], arm_deg: float, ankle_gap: float) -> _Body:
    """The body of these phenotype values (every one given) in the A-pose, in the character frame."""
    torch = _MODEL["torch"]
    model = _MODEL["model"]
    values = {name: float(phenotype[name]) for name in PHENOTYPES}
    rest = model(phenotype_kwargs=values)
    pose = _Pose(rest, arm_deg, ankle_gap)
    target = (ankle_gap / 2.0, -ankle_gap / 2.0)
    coco = _MODEL["coco"]
    foot_x = None
    for attempt in range(3):
        if foot_x is None:
            # the foot bones' heads: the ankle keypoint sits a little off the bone in the rest model, and moves with it
            keypoints = _MODEL["regressor"]({"vertices": rest["rest_vertices"]})[0].numpy()
            offset = [keypoints[coco.index(f"{s}_ankle")][0] - pose.head(f"foot.{n}")[0] for s, n in (("left", "L"), ("right", "R"))]
            foot_x = (target[0] - offset[0], target[1] - offset[1])
        pose.turn.clear()
        pose.build(foot_x)
        matrices = pose.matrices()
        out = model(pose_parameters=torch.as_tensor(matrices @ pose.rest_poses)[None], phenotype_kwargs=values, pose_parameterization="world")
        keypoints = _MODEL["regressor"](out)[0].numpy()
        error = [keypoints[coco.index(f"{s}_ankle")][0] - t for s, t in (("left", target[0]), ("right", target[1]))]
        if max(abs(e) for e in error) < 2e-4:
            break
        foot_x = (foot_x[0] - error[0], foot_x[1] - error[1])
    vertices = _to_character(out["vertices"][0].numpy())
    heads = _to_character(out["bone_poses"][0, :, :3, 3].numpy())
    keypoints = _to_character(keypoints)
    kept = vertices[_MODEL["kept_vertices"]]
    shift = np.array([-(kept[:, 0].max() + kept[:, 0].min()) / 2, -kept[:, 1].min(), -(kept[:, 2].max() + kept[:, 2].min()) / 2])
    vertices, heads, keypoints = vertices + shift, heads + shift, keypoints + shift
    surface_v = vertices[_MODEL["kept_vertices"]]
    surface_f = _MODEL["kept_faces"]
    if _volume(surface_v, surface_f) < 0:
        surface_f = surface_f[:, ::-1]
    return _Body(values, vertices, heads, keypoints, float(surface_v[:, 1].max()), (surface_v, np.ascontiguousarray(surface_f)))


def solve_height(phenotype: dict[str, float], stature: float, arm_deg: float, ankle_gap: float, guess: tuple[float, float] | None = None) -> _Body:
    """The body whose stature is `stature` (the height phenotype by secant steps; stature is linear in it). `guess` is a (height, slope) from the last body."""
    values = dict(phenotype)
    h = min(max(values["height"], 0.0), 1.0)
    slope = guess[1] if guess else 0.3
    seen: list[tuple[float, float]] = []
    for _ in range(HEIGHT_STEPS):
        values["height"] = h
        body = make_body(values, arm_deg, ankle_gap)
        seen.append((h, body.stature))
        error = stature - body.stature
        if abs(error) <= STATURE_TOLERANCE:
            return body
        if len(seen) > 1 and abs(seen[-1][0] - seen[-2][0]) > 1e-9:
            slope = (seen[-1][1] - seen[-2][1]) / (seen[-1][0] - seen[-2][0])
        nxt = h + error / slope
        if nxt < 0.0 or nxt > 1.0:
            nxt = min(max(nxt, 0.0), 1.0)
            if abs(nxt - h) < 1e-9:  # already at the end it was sent to
                low = make_body({**values, "height": 0.0}, arm_deg, ankle_gap).stature
                high = make_body({**values, "height": 1.0}, arm_deg, ankle_gap).stature
                raise ValueError(f"A stature of {stature:.3f} m is outside what these phenotypes can make: {low:.3f} to {high:.3f} m with height 0 to 1.")
        h = nxt
    raise ValueError(f"The height phenotype did not settle on a stature of {stature:.3f} m.")


# ---------------------------------------------------------------------------------------------------------------- measures


def _volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


class _Slice:
    """The plane y = const through the surface: segments in (x, z) and the loop (connected piece) each belongs to."""

    def __init__(self, v: np.ndarray, f: np.ndarray, y: float):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        d = v[:, 1] - y - 1e-9
        above = d > 0
        fa = above[f]
        cut = fa.any(axis=1) & ~fa.all(axis=1)
        tri = f[cut]
        edges = np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1)  # (k, 3, 2)
        crossing = fa[cut][:, [0, 1, 2]] != fa[cut][:, [1, 2, 0]]
        pick = np.argsort(~crossing, axis=1, kind="stable")[:, :2]
        rows = np.arange(len(tri))[:, None]
        e = edges[rows, pick]  # (k, 2, 2): the two crossing edges of each triangle
        a, b = e[..., 0], e[..., 1]
        t = d[a] / (d[a] - d[b])
        p = v[a][..., [0, 2]] + t[..., None] * (v[b][..., [0, 2]] - v[a][..., [0, 2]])
        key = np.minimum(a, b).astype(np.int64) * len(v) + np.maximum(a, b)
        unique, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.reshape(key.shape)
        graph = coo_matrix((np.ones(len(tri)), (inverse[:, 0], inverse[:, 1])), shape=(len(unique), len(unique)))
        _, label = connected_components(graph, directed=False)
        self.p0, self.p1 = p[:, 0], p[:, 1]
        self.loop = label[inverse[:, 0]]
        self.loops = int(label.max()) + 1 if len(label) else 0

    def perimeter(self, loop: np.ndarray | int) -> float:
        mask = self.loop == loop if np.isscalar(loop) else np.isin(self.loop, loop)
        return float(np.linalg.norm(self.p0[mask] - self.p1[mask], axis=1).sum())

    def enclosing(self, x: float, z: float) -> int | None:
        """The loop that encloses the point (x, z) (the largest, when loops lie in one another), or None."""
        a, b = self.p0, self.p1
        straddle = (a[:, 1] > z) != (b[:, 1] > z)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = a[:, 0] + (z - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        hit = straddle & (at > x)
        inside = [k for k in range(self.loops) if int(np.count_nonzero(hit & (self.loop == k))) % 2 == 1]
        if not inside:
            return None
        return max(inside, key=self.perimeter)

    def extent(self, loop: int) -> tuple[float, float]:
        m = self.loop == loop
        xs = np.concatenate([self.p0[m, 0], self.p1[m, 0]])
        return float(xs.min()), float(xs.max())

    def across(self, loop: int | None, x: float) -> tuple[float, float]:
        """The back-most and front-most z where the loop (every loop when None) crosses x."""
        m = np.ones(len(self.loop), bool) if loop is None else self.loop == loop
        a, b = self.p0[m], self.p1[m]
        straddle = (a[:, 0] > x) != (b[:, 0] > x)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = a[:, 1] + (x - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
        z = z[straddle]
        if not len(z):
            raise ValueError("The body has no surface at the middle there.")
        return float(z.min()), float(z.max())


class _Measure:
    """The landmarks and measures of one made body."""

    def __init__(self, body: _Body):
        self.body = body
        self.v, self.f = body.surface
        self.heads = body.heads
        spine = ["root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01"]
        pts = np.array([self.head(n) for n in spine])
        order = np.argsort(pts[:, 1])
        self.spine_y, self.spine_z = pts[order, 1], pts[order, 2]
        self.crotch = self._crotch()

    def head(self, name: str) -> np.ndarray:
        return self.heads[_bone(name)]

    def slice(self, y: float) -> _Slice:
        return _Slice(self.v, self.f, y)

    def torso(self, s: _Slice, y: float) -> int:
        loop = s.enclosing(0.0, float(np.interp(y, self.spine_y, self.spine_z)))
        if loop is None:
            raise ValueError(f"The body has no torso at {y:.2f} m.")
        return loop

    def _crotch(self) -> float:
        """The highest point between the legs: the first height, going up from 40 % of the stature, where the surface crosses the middle line."""
        y = 0.4 * self.body.stature
        while y < 0.62 * self.body.stature:
            try:
                self.slice(y).across(None, 0.0)
                return y
            except ValueError:
                y += 0.004
        raise ValueError("The legs do not meet the body: no crotch.")

    def nipples(self) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for shift in (0, MIRROR):
            ids = [self.body_index(i - shift) for i in NIPPLE_L]
            out.append(self.body.vertices[ids[int(np.argmax(self.body.vertices[ids, 2]))]])
        return out[0], out[1]

    def body_index(self, base_id: int) -> int:
        return _vertex(base_id)

    def circumference(self, y: float) -> float:
        """The perimeter of the torso's loop at height y. A loop that reaches past the shoulder joint's x by 5 cm has an arm joined to it (the
        arms are too close to the body for this height): refused, never measured with the arm in it."""
        s = self.slice(y)
        loop = self.torso(s, y)
        lo, hi = s.extent(loop)
        reach = abs(float(self.head("upperarm01.L")[0])) + 0.05
        if hi > reach or -lo > reach:
            raise ValueError(f"An arm joins the torso at {y:.2f} m: the arms are too close to the body to measure it; raise armDeg.")
        return s.perimeter(loop)

    def run(self) -> dict[str, float]:
        v, stature = self.v, self.body.stature
        mass = abs(_volume(v, self.f)) * DENSITY
        nl, nr = self.nipples()
        y_nipple = float((nl[1] + nr[1]) / 2)
        # the hips: the widest loop within 3 cm of the buttocks' most backward point
        low, high = self.crotch + 0.02, self.crotch + 0.2 * stature
        zone = np.where((np.abs(v[:, 0]) < 0.25) & (v[:, 1] > low) & (v[:, 1] < high))[0]
        y_back = float(v[zone[int(np.argmin(v[zone, 2]))], 1])
        hip_ys = [y_back + k * 0.01 for k in range(-3, 4)]
        hip_loops = [(y, self.circumference(y)) for y in hip_ys]
        y_hip, hip = max(hip_loops, key=lambda t: t[1])
        # the waist: the narrowest loop between 30 % and 80 % of the way from the hips up to the nipples
        span = y_nipple - y_hip
        waist_ys = np.linspace(y_hip + 0.3 * span, y_hip + 0.8 * span, 11)
        y_waist, waist = min(((float(y), self.circumference(float(y))) for y in waist_ys), key=lambda t: t[1])
        chest = self.circumference(y_nipple)
        shoulder = self.shoulder_width()
        hip_width = self.hip_width(low, y_back + 0.03)
        return {
            "statureM": stature, "massKg": mass, "bmi": mass / (stature * stature),
            "chestM": chest, "waistM": waist, "hipM": hip, "shoulderWidthM": shoulder, "hipWidthM": hip_width,
            "waistToHeight": waist / stature, "waistToHip": waist / hip, "chestToWaist": chest / waist, "shoulderToHip": shoulder / hip_width,
        }

    def acromion(self, side: str) -> np.ndarray:
        sign = 1.0 if side == "L" else -1.0
        joint = self.body.coco[_MODEL["coco"].index("left_shoulder" if side == "L" else "right_shoulder")]
        v = self.v
        near = np.where((sign * v[:, 0] > sign * joint[0] - 0.02 * sign * sign) & (np.abs(v[:, 0] - joint[0]) < 0.03)
                        & (np.abs(v[:, 2] - joint[2]) < 0.05) & (v[:, 1] > joint[1]))[0]
        return v[near[int(np.argmax(v[near, 1]))]]

    def shoulder_width(self) -> float:
        return float(self.acromion("L")[0] - self.acromion("R")[0])

    def hip_width(self, low: float, high: float) -> float:
        best = 0.0
        for y in np.arange(low, high, 0.01):
            s = self.slice(float(y))
            loop = s.enclosing(0.0, float(np.interp(y, self.spine_y, self.spine_z)))
            if loop is None:
                continue
            lo, hi = s.extent(loop)
            best = max(best, hi - lo)
        return best


# ---------------------------------------------------------------------------------------------------------------- landmarks


def _closest(v: np.ndarray, f: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The closest point on the surface to each point (the triangles around its nearest vertices)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(v)
    incident: dict[int, list[int]] = {}
    for t, tri in enumerate(f):
        for i in tri:
            incident.setdefault(int(i), []).append(t)
    out = np.empty_like(points)
    for k, p in enumerate(points):
        _, near = tree.query(p, k=6)
        tris = np.unique(np.concatenate([incident[int(i)] for i in near]))
        best, best_d = p, math.inf
        for t in tris:
            q = _triangle_point(p, v[f[t, 0]], v[f[t, 1]], v[f[t, 2]])
            d = float(np.linalg.norm(q - p))
            if d < best_d:
                best, best_d = q, d
        out[k] = best
    return out


def _triangle_point(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The closest point of the triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + (c - b) * w
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


def landmarks(sex: str, m: _Measure) -> dict[str, list[float]]:
    body = m.body
    coco = _MODEL["coco"]
    points: dict[str, np.ndarray] = {name: body.coco[i] for i, name in enumerate(coco)}
    surface = {name for name in points if name not in JOINT_IDS}
    # the hands: the bones' heads, the tips on the surface
    for side, name in (("L", "left"), ("R", "right")):
        points[f"{name}_hand_0"] = m.head(f"wrist.{side}")
        for k in FINGERS:
            base = 1 + 4 * (k - 1)
            chain = [m.head(f"finger{k}-{j}.{side}") for j in (1, 2, 3)]
            for j, p in enumerate(chain):
                points[f"{name}_hand_{base + j}"] = p
            direction = _unit(chain[2] - chain[1])
            rel = m.v - chain[2]
            along = rel @ direction
            across = np.linalg.norm(rel - along[:, None] * direction, axis=1)
            tip = np.where((across < 0.012) & (along > 0) & (along < 0.07))[0]
            tip = tip[int(np.argmax(along[tip]))] if len(tip) else int(np.argmax(rel @ direction))
            points[f"{name}_hand_{base + 3}"] = m.v[tip]
            surface.add(f"{name}_hand_{base + 3}")
    # the face, from Anny's own vertices
    vert = lambda i: body.vertices[_vertex(i)]  # noqa: E731
    points.update({
        "eye_inner_L": vert(EYE_INNER_L), "eye_inner_R": vert(EYE_INNER_R), "eye_outer_L": vert(EYE_OUTER_L), "eye_outer_R": vert(EYE_OUTER_R),
        "ear_L": points["left_ear"], "ear_R": points["right_ear"], "mouth_corner_L": vert(MOUTH_CORNER_L), "mouth_corner_R": vert(MOUTH_CORNER_R),
        "lip_upper": vert(LIP_UPPER), "lip_lower": vert(LIP_LOWER), "nostril_L": vert(NOSTRIL_L), "nostril_R": vert(NOSTRIL_R),
        "navel": vert(NAVEL),
    })
    surface.update({"eye_inner_L", "eye_inner_R", "eye_outer_L", "eye_outer_R", "ear_L", "ear_R", "mouth_corner_L", "mouth_corner_R",
                    "lip_upper", "lip_lower", "nostril_L", "nostril_R", "navel"})
    points["nipple_L"], points["nipple_R"] = m.nipples()
    surface.update({"nipple_L", "nipple_R"})
    # the buttocks: each side's most backward point over the hips
    low, high = m.crotch + 0.02, m.crotch + 0.2 * body.stature
    for side, sign in (("L", 1.0), ("R", -1.0)):
        zone = np.where((sign * m.v[:, 0] > 0.02) & (np.abs(m.v[:, 0]) < 0.25) & (m.v[:, 1] > low) & (m.v[:, 1] < high))[0]
        points[f"buttock_{side}"] = m.v[zone[int(np.argmin(m.v[zone, 2]))]]
        surface.add(f"buttock_{side}")
    # the midline: the symphysis, the genitals and the anus by their height over the crotch
    hip_joint = float((body.coco[coco.index("left_hip")][1] + body.coco[coco.index("right_hip")][1]) / 2)
    rise = SYMPHYSIS_OF_HIP * (hip_joint - m.crotch)

    def midline(height: float, back: bool = False) -> np.ndarray:
        y = m.crotch + height * rise
        z_back, z_front = m.slice(y).across(None, 0.0)
        return np.array([0.0, y, z_back if back else z_front])

    points["pubic_symphysis"] = midline(1.0)
    points["anus"] = midline(ANUS_RISE, back=True)
    names = ("clitoris", "introitus") if sex == "female" else ("penis_base", "glans_tip", "scrotum")
    for name in names:
        points[name] = midline(GENITAL_RISE[name])
    surface.update({"pubic_symphysis", "anus", *names})
    snap = [n for n in coco if n not in JOINT_IDS] + ["ear_L", "ear_R"]
    if snap:
        closest = _closest(m.v, m.f, np.array([points[n] for n in snap]))
        for n, p in zip(snap, closest):
            points[n] = p
    return {name: [float(x) for x in p] for name, p in points.items()}


# ---------------------------------------------------------------------------------------------------------------- the op


def _validate(params: dict[str, Any]) -> tuple[str, dict[str, float], float, float, float, dict | None]:
    sex = params.get("sex")
    if sex not in ("female", "male"):
        raise ValueError(f"sex must be 'female' or 'male', not {sex!r}.")
    given = params.get("phenotype") or {}
    if not isinstance(given, dict):
        raise ValueError("phenotype must be an object of names and values.")
    unknown = sorted(str(k) for k in given if k not in PHENOTYPES)
    if unknown:
        raise ValueError(f"Unknown phenotype {', '.join(repr(k) for k in unknown)}; Anny's are {', '.join(PHENOTYPES)}.")
    phenotype = {name: 0.5 for name in PHENOTYPES}
    phenotype["gender"] = 1.0 if sex == "female" else 0.0
    for name, value in given.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"The phenotype {name} must be a number from 0 to 1, not {value!r}.")
        phenotype[name] = float(value)

    def number(key: str, low: float, high: float) -> float:
        value = params.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not low <= float(value) <= high:
            raise ValueError(f"{key} must be a number from {low:g} to {high:g}, not {value!r}.")
        return float(value)

    stature = number("statureM", 0.4, 2.6)
    arm = number("armDeg", 15.0, 85.0)
    gap = number("ankleGapM", 0.05, 0.6)
    fit = params.get("fit")
    if fit is not None:
        if not isinstance(fit, dict) or not isinstance(fit.get("bands"), dict) or not isinstance(fit.get("free"), list):
            raise ValueError("fit needs bands (measure: [low, high]) and free (the phenotype names to move).")
        for name in fit["free"]:
            if name not in PHENOTYPES:
                raise ValueError(f"Unknown phenotype {name!r} in fit.free; Anny's are {', '.join(PHENOTYPES)}.")
            if name == "height":
                raise ValueError("height is solved from statureM; it cannot be a free phenotype.")
        for name, band in fit["bands"].items():
            if name not in MEASURES:
                raise ValueError(f"Unknown measure {name!r} in fit.bands; they are {', '.join(MEASURES)}.")
            if not (isinstance(band, list) and len(band) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in band) and band[0] <= band[1]):
                raise ValueError(f"The band of {name} must be [low, high] with low at most high.")
        if fit["bands"] and not fit["free"]:
            raise ValueError("fit has bands but no free phenotype to move.")
    return sex, phenotype, stature, arm, gap, fit


def _score(measured: dict[str, float], bands: dict[str, list[float]], margin: float) -> float:
    """How far outside the bands (each narrowed by `margin` of its width at both ends) the measures are, each in units of half the band's width."""
    total = 0.0
    for name, (low, high) in bands.items():
        width = high - low
        lo, hi = low + margin * width, high - margin * width
        half = max(width / 2.0, 0.01 * abs((low + high) / 2.0), 1e-6)
        value = measured[name]
        total += max(lo - value, value - hi, 0.0) / half
    return total


def run(job: Job) -> dict:
    t0 = time.monotonic()
    sex, phenotype, stature, arm, gap, fit = _validate(job.params or {})
    feed = Feed(job)
    bands = {k: [float(x) for x in v] for k, v in (fit or {}).get("bands", {}).items()}
    free = list((fit or {}).get("free", []))

    feed.step("model", "Loading Anny", 0, 4)
    job.progress("loading", 0, 4)
    load_model()

    feed.step("height", "Making the body", 1, 4)
    job.progress("body", 1, 4)
    made = 0
    guess: tuple[float, float] | None = None

    def build(values: dict[str, float]) -> tuple[_Body, _Measure, dict[str, float]]:
        nonlocal made, guess
        body = solve_height(values, stature, arm, gap, guess)
        made += 1
        measure = _Measure(body)
        measured = measure.run()
        return body, measure, measured

    body, measure, measured = build(phenotype)
    values = dict(body.phenotype)
    feed.log(f"stature {measured['statureM']:.3f} m, mass {measured['massKg']:.1f} kg, BMI {measured['bmi']:.1f}")
    if bands:
        feed.step("fit", "Fitting the measures", 2, 4)
        job.progress("fitting", 2, 4)
        score = _score(measured, bands, BAND_MARGIN)
        best = (score, body, measure, measured, values)
        for step in FIT_STEPS:
            if best[0] <= 0.0 or made >= FIT_BODIES:
                break
            for _ in range(FIT_SWEEPS):
                improved = False
                for name in free:
                    for sign in (1.0, -1.0):
                        if best[0] <= 0.0 or made >= FIT_BODIES:
                            break
                        value = min(max(best[4][name] + sign * step, 0.0), 1.0)
                        if abs(value - best[4][name]) < 1e-9:
                            continue
                        trial = {**best[4], name: value}
                        b, m, ms = build(trial)
                        s = _score(ms, bands, BAND_MARGIN)
                        feed.log(f"{name} {value:.3f}: " + ", ".join(f"{k} {ms[k]:.3f}" for k in bands) + f" (score {s:.2f})")
                        job.progress("fitting", made, FIT_BODIES)
                        if s < best[0] - 1e-9:
                            best = (s, b, m, ms, dict(b.phenotype))
                            improved = True
                if not improved or best[0] <= 0.0 or made >= FIT_BODIES:
                    break
        _, body, measure, measured, values = best
    in_band = all(bands[k][0] <= measured[k] <= bands[k][1] for k in bands)
    if bands and not in_band:
        feed.log("not every measure reached its band: " + ", ".join(f"{k} {measured[k]:.3f} (band {bands[k][0]:g} to {bands[k][1]:g})" for k in bands))

    feed.step("write", "Writing the body", 3, 4)
    job.progress("writing", 3, 4)
    points = landmarks(sex, measure)
    v, f = body.surface
    save_glb(job.output(GLB), v, f)
    job.output(LANDMARKS).write_text(json.dumps({"schema": "aistudio.landmarks/1", "points": points}))
    feed.part("skin", "proxy", v * 1000.0, f, max_faces=len(f), seconds=time.monotonic() - t0)
    feed.measured([{"id": k, "on": "proxy", "value": measured[k]} for k in ("statureM", "massKg", "bmi", "waistM", "hipM", "chestM")])
    result = {
        "phenotype": {name: round(values[name], 5) for name in PHENOTYPES},
        "measured": {k: float(x) for k, x in measured.items()},
        "inBand": bool(in_band),
        "iterations": int(made),
        "vertices": int(len(v)),
        "faces": int(len(f)),
        "seconds": time.monotonic() - t0,
    }
    job.output(BODY).write_text(json.dumps(result))
    feed.step("done", "Body ready", 4, 4)
    job.progress("done", 4, 4)
    return result
