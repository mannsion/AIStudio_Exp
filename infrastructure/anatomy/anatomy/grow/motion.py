"""Motion from a motion model onto a rigged character (docs/grow.md, Rig): the rig the motion models move, the motion carried onto
the character's own skeleton, the feet planted on its own soles, the clip added to its `character.glb`, and what is measured of it.

The motion models (infrastructure/engines: Kimodo from words, FlowHMR from a video) move a Mixamo rig of 52 joints named
`mixamorig:*` and write `clip.glb` and `curves.json`: each joint's local rotation per frame (quaternions x, y, z, w) and the hips'
translation. They read of `rig.glb` its nodes' names, hierarchy and rest transforms (common/soma.py `retarget`, flowhmr/retarget.py
`Rig`) and, for Kimodo's `clear_arms`, the skin's POSITION, JOINTS_0 and WEIGHTS_0 of the first skinned primitive with the first skin's
joints; nothing else (no normals, no materials, no animation).

**The rig** (`engine_rig`, `write_engine_rig`): the character's own bind pose with the carrier's joints renamed. Every Mixamo joint sits
at the head of its carrier partner (`PRIMARY`), every node's rotation is the identity, so a joint's world rotation in the clip is its
turn from the bind pose about the character frame's axes, which is what a pose is in this rig (anatomy/grow/rig.py). Hips = root,
Spine = spine04, Spine1 = spine02, Spine2 = spine01 (the clavicles hang from it), Neck = neck01, Head = head, Shoulder = clavicle,
Arm = upperarm01, ForeArm = lowerarm01, Hand = wrist, UpLeg = upperleg01, Leg = lowerleg01, Foot = foot, ToeBase = the toes' first
joints' middle (the ball), and each finger's three joints the carrier's (thumb finger1, index finger2 ... little finger5). The skin is
the character's own, its weights moved to the Mixamo partners by `SHARES`.

**The carry** (`carry`): a joint with a partner takes the partner's world rotation, rotation by rotation, since both rigs are the same
bones in the same bind pose. A carrier joint with no partner shares the turn of its neighbours by `SHARES`: pelvis.L/R and spine05 turn
with the hips, spine03 with Spine (the engines' skeleton is the partners' bones, each rigid, so the spine's partners stand where the engines'
put them: a joint turned half way between two would bend the chain and lean the trunk up to 5° off the model's), neck02 and neck03 a third
and two thirds of the way from Neck to Head, the clavicle's shoulder01 turns with it, the toes' further joints with their first, the metacarpals with the hand, the eyes with the head
(so they look straight ahead in the head), the hair's joints are simulated. The limbs' second segments take the twist by TWIST_CHAINS
(`deform.spread_twist`): the segment holding the partner's rotation keeps it, the ones before it take their share of the twist about the
limb's bind axis, so a turning hand does not wring the forearm into a candy.

**The feet** (`plant`): the engines plant their feet on their own legs and give the character's soles no floor. Where a foot is down
(its lowest skin points are within PLANT_HEIGHT_M of the lowest they get and the skin there moves slower than PLANT_SPEED m/s) it is
held: the skin points on the floor stay where they touched it, and the lowest sole point is put on the floor (the bind's lowest sole
point, where the studio's floor is), by two-bone IK of the leg with the foot's rotation kept and the pelvis lowered where a leg would
have to stretch. A foot in the air is never let through the floor.

The clip is `Clip` (anatomy/grow/clips.py): world-axis deltas per joint, the face shapes at rest, the root's offset; the hair's chains
are simulated against it by `clips.hair` (the op, grow_motion.py).
"""
from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from anatomy.grow import clips as C, deform as D, rig as R, rig_glb as G

FPS = C.FPS
PREFIX = "mixamorig:"
SCHEMA_RIG = "aistudio.grow.motion.rig/1"
SCHEMA_MOTION = "aistudio.grow.motion/1"

# ---------------------------------------------------------------------------------------------------------------- the joint map

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
CARRIER_FINGER = {"Thumb": 1, "Index": 2, "Middle": 3, "Ring": 4, "Pinky": 5}
SIDES = {"Left": "L", "Right": "R"}
ORDER = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
PARENT: dict[str, str | None] = {"Hips": None, "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck"}
PRIMARY: dict[str, str] = {"Hips": "root", "Spine": "spine04", "Spine1": "spine02", "Spine2": "spine01", "Neck": "neck01", "Head": "head"}
for _side, _s in SIDES.items():
    for _bone, _parent, _carrier in (("Shoulder", "Spine2", "clavicle"), ("Arm", f"{_side}Shoulder", "upperarm01"), ("ForeArm", f"{_side}Arm", "lowerarm01"),
                                     ("Hand", f"{_side}ForeArm", "wrist")):
        ORDER.append(f"{_side}{_bone}")
        PARENT[f"{_side}{_bone}"] = _parent
        PRIMARY[f"{_side}{_bone}"] = f"{_carrier}.{_s}"
    for _finger in FINGERS:
        for _n in (1, 2, 3):
            _name = f"{_side}Hand{_finger}{_n}"
            ORDER.append(_name)
            PARENT[_name] = f"{_side}Hand" if _n == 1 else f"{_side}Hand{_finger}{_n - 1}"
            PRIMARY[_name] = f"finger{CARRIER_FINGER[_finger]}-{_n}.{_s}"
for _side, _s in SIDES.items():
    for _bone, _parent, _carrier in (("UpLeg", "Hips", "upperleg01"), ("Leg", f"{_side}UpLeg", "lowerleg01"), ("Foot", f"{_side}Leg", "foot"),
                                     ("ToeBase", f"{_side}Foot", "")):
        ORDER.append(f"{_side}{_bone}")
        PARENT[f"{_side}{_bone}"] = _parent
        PRIMARY[f"{_side}{_bone}"] = f"{_carrier}.{_s}" if _carrier else f"toe*-1.{_s}"  # the ball: the toes' first joints' middle
assert len(ORDER) == 52 and set(ORDER) == set(PARENT) == set(PRIMARY)

# a carrier joint's turn from the Mixamo joints: ((Mixamo joint, share), ...), the shares summing to one; two joints are the
# rotation `share` of the way from the first to the second. A joint missing here is a hair joint (simulated) or an eye (the head's).
SHARES: dict[str, tuple[tuple[str, float], ...]] = {
    "root": (("Hips", 1.0),), "spine05": (("Hips", 1.0),), "spine04": (("Spine", 1.0),),
    "spine03": (("Spine", 1.0),), "spine02": (("Spine1", 1.0),), "spine01": (("Spine2", 1.0),),
    "neck01": (("Neck", 1.0),), "neck02": (("Neck", 2 / 3), ("Head", 1 / 3)), "neck03": (("Neck", 1 / 3), ("Head", 2 / 3)), "head": (("Head", 1.0),),
}
for _side, _s in SIDES.items():
    SHARES.update({
        f"pelvis.{_s}": (("Hips", 1.0),),
        f"clavicle.{_s}": ((f"{_side}Shoulder", 1.0),), f"shoulder01.{_s}": ((f"{_side}Shoulder", 0.88), (f"{_side}Arm", 0.12)),
        f"upperarm01.{_s}": ((f"{_side}Arm", 1.0),), f"upperarm02.{_s}": ((f"{_side}Arm", 1.0),),
        f"lowerarm01.{_s}": ((f"{_side}ForeArm", 1.0),), f"lowerarm02.{_s}": ((f"{_side}ForeArm", 1.0),),
        f"wrist.{_s}": ((f"{_side}Hand", 1.0),),
        f"upperleg01.{_s}": ((f"{_side}UpLeg", 1.0),), f"upperleg02.{_s}": ((f"{_side}UpLeg", 1.0),),
        f"lowerleg01.{_s}": ((f"{_side}Leg", 1.0),), f"lowerleg02.{_s}": ((f"{_side}Leg", 1.0),), f"foot.{_s}": ((f"{_side}Foot", 1.0),),
    })
    for _k in range(1, 5):
        SHARES[f"metacarpal{_k}.{_s}"] = ((f"{_side}Hand", 1.0),)
    for _finger in FINGERS:
        for _n in (1, 2, 3):
            SHARES[f"finger{CARRIER_FINGER[_finger]}-{_n}.{_s}"] = ((f"{_side}Hand{_finger}{_n}", 1.0),)
    for _k in range(1, 6):
        for _n in (1, 2, 3):
            SHARES[f"toe{_k}-{_n}.{_s}"] = ((f"{_side}ToeBase", 1.0),)
EYES = {"eye.L": "head", "eye.R": "head"}

# ------------------------------------------------------------------------------------------------------------------- the body


@dataclass
class Body:
    """The rigged character as the motion reads it: every joint of the file (the hair's after the carrier's), the skin drawn."""
    joints: R.Joints
    carrier: int             # joints before the hair's
    positions: np.ndarray    # (V, 3) the skin at the bind pose
    faces: np.ndarray
    ids: np.ndarray          # (V, 4) joints
    weights: np.ndarray      # (V, 4) float64
    morphs: list[str]
    floor: float             # the bind's lowest sole point: the studio's floor
    feet: dict[str, np.ndarray]  # per side, the skin rows the foot and its toes hold at least half of

    def head(self, name: str) -> np.ndarray:
        return self.joints.bind[self.joints.index(name), :3, 3]

    def has(self, name: str) -> bool:
        return name in self.joints.names

    @property
    def hair_joints(self) -> list[str]:
        return list(self.joints.names[self.carrier:])


def joints_of(loaded: G.Loaded) -> R.Joints:
    """The file's joints (the skin's joint order) with their bind matrices from the inverse bind matrices."""
    nodes = [int(j) for j in loaded.joints]
    where = {n: k for k, n in enumerate(nodes)}
    names = tuple(loaded.gltf.nodes[n].name for n in nodes)
    parents = np.array([where.get(int(loaded.parents[n]), -1) for n in nodes], np.int64)
    if any(p >= k for k, p in enumerate(parents)):
        raise ValueError("The file's joints are not ordered parents first.")
    return R.Joints(names=names, parents=parents, bind=np.linalg.inv(loaded.inverse_bind))


def body_of(loaded: G.Loaded) -> Body:
    """The character in a rig file. Names it lacks (a rig that is not the carrier's) are said in words."""
    joints = joints_of(loaded)
    missing = sorted({j for joint in PRIMARY.values() for j in ([joint] if "*" not in joint else [])} - set(joints.names))
    missing += [f"toe{k}-1.{s}" for s in "LR" for k in range(1, 6) if f"toe{k}-1.{s}" not in joints.names]
    if missing:
        raise ValueError(f"This rig is not the carrier's: its joints lack {', '.join(sorted(set(missing))[:6])}.")
    carrier = len(joints.names) - sum(1 for n in joints.names if n.startswith("hair_"))
    feet = {}
    for s in "LR":
        held = [k for k, n in enumerate(joints.names) if n == f"foot.{s}" or (n.startswith("toe") and n.endswith(f".{s}"))]
        feet[s] = np.where((loaded.weights * np.isin(loaded.joint_ids, held)).sum(axis=1) >= 0.5)[0]
    floor = float(min(loaded.positions[feet[s], 1].min() for s in "LR"))
    return Body(joints=joints, carrier=carrier, positions=np.asarray(loaded.positions, np.float64), faces=np.asarray(loaded.faces, np.int64),
                ids=np.asarray(loaded.joint_ids, np.int64), weights=np.asarray(loaded.weights, np.float64), morphs=list(loaded.morph_names),
                floor=floor, feet=feet)


# --------------------------------------------------------------------------------------------------------------- the engines' rig


def rest_positions(body: Body) -> np.ndarray:
    """The 52 Mixamo joints' places (52, 3): their carrier partners' heads, the ball the middle of the toes' first joints."""
    out = np.zeros((52, 3))
    for k, name in enumerate(ORDER):
        carrier = PRIMARY[name]
        if "*" in carrier:
            side = carrier[-1]
            out[k] = np.mean([body.head(f"toe{n}-1.{side}") for n in range(1, 6)], axis=0)
        else:
            out[k] = body.head(carrier)
    return out


def mixamo_weights(body: Body) -> tuple[np.ndarray, np.ndarray]:
    """The skin's four joints and weights moved to the Mixamo joints (52 indices into ORDER): each carrier joint's weight goes to its
    partners by SHARES (the eyes to the head, a hair joint to the head), the four largest a vertex kept and renormalised."""
    share = np.zeros((len(body.joints.names), 52))
    for k, name in enumerate(body.joints.names):
        for mixamo, w in (("Head", 1.0),) if name in EYES or name.startswith("hair_") else SHARES[name]:
            share[k, ORDER.index(mixamo)] += w
    dense = np.zeros((len(body.positions), 52))
    for slot in range(body.ids.shape[1]):
        np.add.at(dense, np.arange(len(dense)), body.weights[:, slot, None] * share[body.ids[:, slot]])
    ids, w = R.top_weights(dense)
    return ids, w


def write_engine_rig(path: str | Path, body: Body) -> dict[str, Any]:
    """`rig.glb` for the motion models and the joint map it was made with (`rig.json`'s content)."""
    where = rest_positions(body)
    ids, w = mixamo_weights(body)
    b = G._Builder()
    nodes: list[dict] = []
    for k, name in enumerate(ORDER):
        parent = PARENT[name]
        offset = where[k] if parent is None else where[k] - where[ORDER.index(parent)]
        nodes.append({"name": PREFIX + name, "translation": [float(x) for x in offset], "rotation": [0.0, 0.0, 0.0, 1.0]})
    for k, name in enumerate(ORDER):
        if PARENT[name] is not None:
            nodes[ORDER.index(PARENT[name])].setdefault("children", []).append(k)
    nodes.append({"name": "skin", "mesh": 0, "skin": 0})
    ibm = np.tile(np.eye(4), (52, 1, 1))
    ibm[:, :3, 3] = -where
    n = len(body.positions)
    attributes = {
        "POSITION": b.add(body.positions, "VEC3", target=G.ARRAY_BUFFER, bounds=True),
        "NORMAL": b.add(R.vertex_normals(body.positions, body.faces), "VEC3", target=G.ARRAY_BUFFER),
        "JOINTS_0": b.add(ids.astype(np.uint8), "VEC4", G.UBYTE, G.ARRAY_BUFFER),
        "WEIGHTS_0": b.add(G.weights32(w), "VEC4", target=G.ARRAY_BUFFER),
    }
    primitive = {"attributes": attributes, "indices": b.add(body.faces.reshape(-1), "SCALAR", G.UINT, G.ELEMENT_ARRAY_BUFFER), "mode": 4}
    skin = {"name": "mixamo", "joints": list(range(52)), "inverseBindMatrices": b.add(ibm, "MAT4"), "skeleton": 0}
    b.data += b"\0" * (-len(b.data) % 4)
    tree = {"asset": {"version": "2.0", "generator": "aistudio anatomy grow_motion_rig"}, "scene": 0, "scenes": [{"nodes": [0, 52]}],
            "nodes": nodes, "meshes": [{"name": "skin", "primitives": [primitive]}], "skins": [skin], "accessors": b.accessors,
            "bufferViews": b.views, "buffers": [{"byteLength": len(b.data)}]}
    size = G._glb(path, tree, b)
    carrier = {name: (PRIMARY[name] if "*" not in PRIMARY[name] else [f"toe{n}-1.{PRIMARY[name][-1]}" for n in range(1, 6)]) for name in ORDER}
    mapped = {n for n in SHARES} | set(EYES)
    return {"schema": SCHEMA_RIG, "prefix": PREFIX, "rest": "the character's bind pose, every node's rotation the identity",
            "joints": carrier, "shares": {k: [[m, round(float(w_), 6)] for m, w_ in v] for k, v in SHARES.items()}, "eyes": EYES,
            "unmapped": [n for n in body.joints.names[:body.carrier] if n not in mapped], "hair": body.hair_joints,
            "vertices": n, "sizeBytes": size}


def check_engine_rig(path: str | Path, body: Body, tol_m: float = 1e-4) -> None:
    """Whether a `rig.glb` is this character's engine rig (the motion was made on it): the same 52 joints in the same places."""
    from anatomy.gltf_rig import load_gltf, world_matrices

    gltf, _ = load_gltf(path)
    names = {n.name: i for i, n in enumerate(gltf.nodes)}
    missing = [PREFIX + m for m in ORDER if PREFIX + m not in names]
    if missing:
        raise ValueError(f"rig.glb is not the engines' rig: it lacks {', '.join(missing[:4])}.")
    world = world_matrices(gltf)
    off = float(np.abs(np.stack([world[names[PREFIX + m], :3, 3] for m in ORDER]) - rest_positions(body)).max())
    if off > tol_m:
        raise ValueError(f"The motion was made on another character's rig (its joints are {1000 * off:.1f} mm from this one's): make it again on this rig.")


# ------------------------------------------------------------------------------------------------------------------------ the take


@dataclass
class Take:
    """What an engine's `curves.json` holds: per frame each driven Mixamo joint's local rotation and the hips' place (metres, the rig's
    frame, Y up and +Z front). Joints the engine did not drive stay at rest."""
    fps: float
    names: list[str]
    quats: np.ndarray    # (T, K, 4) x, y, z, w
    hips: np.ndarray     # (T, 3)

    @property
    def frames(self) -> int:
        return len(self.hips)


def bone_key(name: str) -> str:
    """'mixamorig:LeftArm', 'mixamorig_LeftArm' and 'LeftArm' are one joint."""
    for prefix in ("mixamorig:", "mixamorig_", "mixamorig"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def read_take(doc: Any) -> Take:
    """The take of an engine's `curves.json` (Kimodo's `translation`, FlowHMR's `translations`); what is not one says so in words."""
    if not isinstance(doc, dict):
        raise ValueError("curves.json is not an object.")
    names = [bone_key(str(n)) for n in doc.get("bones") or []]
    unknown = [n for n in names if n not in PARENT]
    if not names or unknown:
        raise ValueError("curves.json names " + (f"joints the rig does not have ({', '.join(unknown[:4])})." if unknown else "no joints."))
    if "Hips" not in names:
        raise ValueError("curves.json does not drive the hips.")
    quats = np.asarray(doc.get("rotations"), np.float64)
    hips = np.asarray(doc.get("translation", doc.get("translations")), np.float64)
    fps = float(doc.get("fps") or 0.0)
    if quats.ndim != 3 or quats.shape[1:] != (len(names), 4) or hips.shape != (len(quats), 3):
        raise ValueError(f"curves.json's rotations are {quats.shape} and its hips {hips.shape}: frames × {len(names)} joints × 4 and frames × 3 were expected.")
    if len(quats) < 2 or not (fps > 0) or not (np.isfinite(quats).all() and np.isfinite(hips).all()):
        raise ValueError("curves.json has fewer than two frames, no frame rate, or numbers that are not numbers.")
    norm = np.linalg.norm(quats, axis=2, keepdims=True)
    if norm.min() < 1e-6:
        raise ValueError("curves.json has a rotation that is not one (a quaternion of zero length).")
    return Take(fps=fps, names=names, quats=quats / norm, hips=hips)


def resampled(take: Take, fps: float = FPS) -> Take:
    """The take at `fps` (rotations slerped, the hips linear); the same take when it already is."""
    if abs(take.fps - fps) < 1e-6:
        return take
    seconds = (take.frames - 1) / take.fps
    frames = int(math.floor(seconds * fps + 1e-9)) + 1
    t = np.arange(frames) / fps
    u = np.clip(t * take.fps, 0, take.frames - 1)
    lo = np.minimum(np.floor(u).astype(int), take.frames - 2)
    f = (u - lo)[:, None]
    quats = np.empty((frames, len(take.names), 4))
    for k in range(len(take.names)):
        a, b = Rot.from_quat(take.quats[lo, k]), Rot.from_quat(take.quats[lo + 1, k])
        quats[:, k] = (a * Rot.from_rotvec(f * (a.inv() * b).as_rotvec())).as_quat()
    hips = take.hips[lo] * (1 - f) + take.hips[lo + 1] * f
    return Take(fps=fps, names=take.names, quats=quats, hips=hips)


def engine_world(take: Take) -> np.ndarray:
    """Each Mixamo joint's world rotation per frame (T, 52, 3, 3) in ORDER: the local rotations down the hierarchy (every rest rotation
    is the identity). A joint the take does not drive keeps its parent's."""
    T = take.frames
    local = np.broadcast_to(np.eye(3), (T, 52, 3, 3)).copy()
    for k, name in enumerate(take.names):
        local[:, ORDER.index(name)] = Rot.from_quat(take.quats[:, k]).as_matrix()
    world = np.empty_like(local)
    for k, name in enumerate(ORDER):
        parent = PARENT[name]
        world[:, k] = local[:, k] if parent is None else world[:, ORDER.index(parent)] @ local[:, k]
    return world


# ------------------------------------------------------------------------------------------------------------------------ the carry


def _blend(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    """The rotation `u` of the way from a to b, per frame."""
    return a @ Rot.from_rotvec(u * Rot.from_matrix(np.swapaxes(a, -1, -2) @ b).as_rotvec()).as_matrix()


def accumulated(body: Body, world: np.ndarray) -> np.ndarray:
    """The carrier joints' accumulated world rotations G (T, B, 3, 3) from the engines' (T, 52, 3, 3): the partners' own, the shares of
    SHARES where a joint has none, the eyes the head's, a hair joint the identity (simulated afterwards)."""
    T = len(world)
    G_ = np.broadcast_to(np.eye(3), (T, len(body.joints.names), 3, 3)).copy()
    for k, name in enumerate(body.joints.names[:body.carrier]):
        if name in EYES:
            continue
        shares = SHARES.get(name)
        if shares is None:
            raise ValueError(f"The joint {name} has no partner and no share: the carry does not know it.")
        first = world[:, ORDER.index(shares[0][0])]
        G_[:, k] = first if len(shares) == 1 else _blend(first, world[:, ORDER.index(shares[1][0])], shares[1][1])
    for name, head in EYES.items():
        if name in body.joints.names:
            G_[:, body.joints.index(name)] = G_[:, body.joints.index(head)]
    return G_


def relaxed_hands(body: Body, G_: np.ndarray) -> np.ndarray:
    """G with each hand's fingers held as the rig holds them in every clip but rest and a-pose (clips._Body.hand: the fingers curled a little, more toward
    the little finger, drawn in from the bind's splay, the thumb resting, all within the fingers' ranges), on the wrist's own turn."""
    out = G_.copy()
    b = C._Body(body.joints)
    for s in "LR":
        wrist = body.joints.index(f"wrist.{s}")
        for f in range(len(G_)):
            g: dict[int, np.ndarray] = {wrist: G_[f, wrist]}
            b.hand(g, s)
            for k, m in g.items():
                if k != wrist:
                    out[f, k] = m
    return out


def carried(body: Body, world: np.ndarray, hands: str = "take") -> tuple[np.ndarray, np.ndarray]:
    """The carrier joints' accumulated rotations G (T, B, 3, 3) and their world-axis deltas of the engines' rotations: the partners' own, the limbs'
    twist shared along their segments by the rig's own rule (deform.spread_twist, TWIST_CHAINS). `hands`: `take` keeps the fingers the take has
    (a video's, read from the hands in it); `relaxed` holds them as the rig does (Kimodo gives only a relaxed pose of its own, which is another
    hand's: its curl axes and spread put the fingers through one another and a thumb 20° past its range on this carrier)."""
    G_ = accumulated(body, world)
    if hands == "relaxed":
        G_ = relaxed_hands(body, G_)
    elif hands != "take":
        raise ValueError(f"hands must be take or relaxed, not {hands!r}.")
    deltas = D.spread_twist(body.joints, deltas_of(body.joints, G_))
    return D.accumulate(body.joints, deltas), deltas


def deltas_of(joints: R.Joints, G_: np.ndarray) -> np.ndarray:
    """Per-joint world-axis deltas (T, B, 3, 3) of accumulated rotations: D_j = G_parent^T G_j."""
    D = np.empty_like(G_)
    for b, p in enumerate(joints.parents):
        D[:, b] = G_[:, b] if p < 0 else np.swapaxes(G_[:, p], -1, -2) @ G_[:, b]
    return D


def posed(joints: R.Joints, deltas: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Skinning matrices (T, B, 4, 4) of a clip's frames, the root's offset in them."""
    skin = R.pose(joints, deltas)
    skin[..., :3, 3] += offsets[:, None, :]
    return skin


def facing(hips: np.ndarray) -> np.ndarray:
    """The way the hips face per frame (T, 3): their forward turned flat, so a lean is measured the way the body faces whatever way it walks."""
    forward = np.einsum("tij,j->ti", hips, np.array([0.0, 0.0, 1.0]))
    forward[:, 1] = 0.0
    return forward / np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-9)


def stance(body: Body, world: np.ndarray, hips: np.ndarray, skin: np.ndarray) -> dict[str, float]:
    """How far the carried body stands from the way the motion model stood it. The model's own skeleton is the partners' bones on the carrier's
    heads (what the engines' retarget builds: each bone rigid, its offset the carrier's), turned by `world` (the engines' world rotations, or
    those after `stance_taken_out`) and put where `hips` are; `skin` (T, B, 4, 4) is the carried clip's skinning matrices. Both are read as the carrier joints' places. `trunkDeg`: the most
    the hips-to-neck vector's lean from vertical (forward and back, in the model's facing) differs, over the frames. `reachCm`: at the frame a
    hand is highest over the head in the model's skeleton, how far that hand's height over the head's differs in the carried body."""
    ix = {n: i for i, n in enumerate(ORDER)}
    names = [n for n in ORDER if n != "ToeBase" and not n.endswith("ToeBase")]
    model: dict[str, np.ndarray] = {}
    for n in names:
        parent = PARENT[n]
        model[n] = hips if parent is None else model[parent] + np.einsum("tij,j->ti", world[:, ix[parent]], body.head(PRIMARY[n]) - body.head(PRIMARY[parent]))

    def carried_at(n: str) -> np.ndarray:
        k = body.joints.index(PRIMARY[n])
        return np.einsum("tij,j->ti", skin[:, k, :3, :3], body.head(PRIMARY[n])) + skin[:, k, :3, 3]

    face = facing(world[:, ix["Hips"]])

    def lean(v: np.ndarray) -> np.ndarray:
        return np.degrees(np.arctan2((v * face).sum(axis=1), v[:, 1]))

    given = lean(model["Neck"] - model["Hips"])
    trunk = np.abs(given - lean(carried_at("Neck") - carried_at("Hips")))
    head_m, head_c = model["Head"][:, 1], carried_at("Head")[:, 1]
    over = {s: model[f"{s}Hand"][:, 1] - head_m for s in ("Left", "Right")}
    side = max(over, key=lambda s: float(over[s].max()))
    top = int(np.argmax(over[side]))
    reach = abs(float(over[side][top]) - float(carried_at(f"{side}Hand")[top, 1] - head_c[top]))
    return {"trunkDeg": float(trunk.max()), "reachCm": 100 * reach, "reachFrame": top, "reachHand": side, "leanMeanDeg": float(given.mean())}


def trunk_offset_removed(body: Body, world: np.ndarray, offset_deg: float) -> np.ndarray:
    """The engines' retarget leaves the hips-to-neck lean off the source skeleton's by a constant (the spine's segments are the character's lengths,
    the source's directions: Kimodo -8°, FlowHMR +5° on this carrier), which the engine measures against its own skeleton and writes as
    `stance.trunkOffsetDeg` (forward positive, the rig's lean minus the source's). The upper body (the neck, head, the spine above the first
    segment and what hangs from the chest) is turned back about the hips' lateral axis, in the facing of the hips in each frame, by the angle that
    moves the whole hips-to-neck lean by exactly the offset (the first segment stays with the hips)."""
    if abs(offset_deg) < 1e-9:
        return world
    ix = {n: i for i, n in enumerate(ORDER)}
    chain = ("Hips", "Spine", "Spine1", "Spine2", "Neck")
    first = np.einsum("tij,j->ti", world[:, ix["Hips"]], body.head(PRIMARY["Spine"]) - body.head(PRIMARY["Hips"]))
    rest = sum(np.einsum("tij,j->ti", world[:, ix[a]], body.head(PRIMARY[b]) - body.head(PRIMARY[a])) for a, b in zip(chain[1:], chain[2:]))
    face = facing(world[:, ix["Hips"]])
    along = lambda v: ((v * face).sum(axis=1), v[:, 1])  # noqa: E731
    (a0, b0), (a1, b1) = along(first), along(rest)
    goal = np.arctan2(a0 + a1, b0 + b1) - np.radians(offset_deg)
    low, high = np.full(len(world), -np.pi / 2), np.full(len(world), np.pi / 2)
    for _ in range(50):
        theta = 0.5 * (low + high)
        lean = np.arctan2(a0 + a1 * np.cos(theta) + b1 * np.sin(theta), b0 + b1 * np.cos(theta) - a1 * np.sin(theta))
        up = lean < goal   # more forward lean needs more turn forward
        low, high = np.where(up, theta, low), np.where(up, high, theta)
    theta = 0.5 * (low + high)
    side = np.cross(np.array([0.0, 1.0, 0.0]), face)
    k = np.zeros((len(world), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -side[:, 2], side[:, 1], side[:, 2], -side[:, 0], -side[:, 1], side[:, 0]
    # a turn that leans the body forward is about the axis across it (up x facing = the body's left, rotating the up vector toward the facing)
    turn = np.eye(3) + np.sin(theta)[:, None, None] * k + (1 - np.cos(theta))[:, None, None] * (k @ k)
    out = world.copy()
    for name in (*STANCE_JOINTS, *CHEST_HANGS):
        i = ix[name]
        out[:, i] = turn @ world[:, i]
    return out


def reference_numbers(loaded: G.Loaded, body: Body) -> dict[str, float]:
    """The reference pose's own trunk lean (forward positive, from vertical) and head pitch (down positive): what the film should read."""
    pose = next((name for name in REFERENCE_POSES if name in loaded.clips), None)
    _, worlds, _ = G.pose_at(loaded, pose, 0.0)
    at = lambda n: np.asarray(worlds[body.joints.index(PRIMARY[n])])  # noqa: E731
    trunk = at("Neck")[:3, 3] - at("Hips")[:3, 3]
    head = body.joints.index(PRIMARY["Head"])
    face = at("Head")[:3, :3] @ body.joints.bind[head, :3, :3].T @ np.array([0.0, 0.0, 1.0])   # the head's turn from the bind, whose face is level
    return {"trunkLeanDeg": float(np.degrees(np.arctan2(trunk[2], trunk[1]))), "headPitchDeg": float(np.degrees(np.arcsin(np.clip(-face[1], -1, 1))))}


def knee_bends(body: Body, skin: np.ndarray) -> np.ndarray:
    """Each knee's bend per frame (T, 2: left, right; straight is 0°) from the carried hip, knee and ankle joints."""
    out = []
    for side in "LR":
        a, b, c = (np.einsum("tij,j->ti", skin[:, body.joints.index(f"{n}.{side}"), :3, :3], body.head(f"{n}.{side}")) + skin[:, body.joints.index(f"{n}.{side}"), :3, 3]
                   for n in ("upperleg01", "lowerleg01", "foot"))
        u, v = a - b, c - b
        cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        out.append(180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, axis=1)


def posture(body: Body, skin: np.ndarray) -> dict[str, float]:
    """What the carried body does, read off its skinning matrices (T, B, 4, 4): the hips-to-neck lean (forward positive, from vertical) and the
    head's pitch (down positive, its own forward) per frame, as mean and extremes; and the highest a hand's fingers get over the top of the head
    (the highest skin point of the bind pose that the head joint owns, carried with the head), in cm."""
    def place_joint(joint: str) -> np.ndarray:
        k = body.joints.index(joint)
        return np.einsum("tij,j->ti", skin[:, k, :3, :3], body.head(joint)) + skin[:, k, :3, 3]

    place = lambda name: place_joint(PRIMARY[name])  # noqa: E731
    trunk = place("Neck") - place("Hips")
    lean = np.degrees(np.arctan2((trunk * facing(skin[:, body.joints.index(PRIMARY["Hips"]), :3, :3])).sum(axis=1), trunk[:, 1]))
    head = body.joints.index(PRIMARY["Head"])
    face = np.einsum("tij,j->ti", skin[:, head, :3, :3], np.array([0.0, 0.0, 1.0]))
    pitch = np.degrees(np.arcsin(np.clip(-face[:, 1], -1, 1)))
    owned = body.ids[np.arange(len(body.ids)), body.weights.argmax(1)] == head
    top = body.positions[owned][np.argmax(body.positions[owned][:, 1])] - body.head(PRIMARY["Head"])
    top_y = place("Head")[:, 1] + np.einsum("tij,j->ti", skin[:, head, :3, :3], top)[:, 1]
    reach = -np.inf
    for side in "LR":
        for finger in (2, 3):
            name = f"finger{finger}-3.{side}"
            k = body.joints.index(name)
            tip = np.einsum("tij,j->ti", skin[:, k, :3, :3], body.head(name)) + skin[:, k, :3, 3]
            reach = max(reach, float((tip[:, 1] - top_y).max()))
    bend = []
    for side in "LR":
        a, b, c = (place_joint(f"{n}.{side}") for n in ("upperleg01", "lowerleg01", "foot"))
        u, v = a - b, c - b
        cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        bend.append(180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1))))
    bend = np.concatenate(bend)
    return {"kneeBendMinDeg": float(bend.min()), "kneeBendMeanDeg": float(bend.mean()), "trunkLeanMeanDeg": float(lean.mean()), "trunkLeanMaxDeg": float(lean.max()), "trunkLeanMinDeg": float(lean.min()),
            "headPitchMeanDeg": float(pitch.mean()), "headPitchMaxDeg": float(pitch.max()), "headPitchMinDeg": float(pitch.min()),
            "waveTipOverHeadTopCm": 100 * reach}


STANCE_JOINTS = ("Spine", "Spine1", "Spine2", "Neck", "Head")   # what a film's reading of the stance can be wrong in: the trunk, the neck, the head
CHEST_HANGS = tuple(n for n in ORDER if n.startswith(("LeftShoulder", "RightShoulder", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")))


def reference_stance(loaded: G.Loaded, body: Body) -> dict[str, np.ndarray]:
    """The world rotation of each of `STANCE_JOINTS` in the pose the reference picture is drawn in (the first of REFERENCE_POSES the file has, else
    the bind pose: the identity): the character's stance as a film made from that picture starts."""
    pose = next((name for name in REFERENCE_POSES if name in loaded.clips), None)
    if pose is None:
        return {n: np.eye(3) for n in STANCE_JOINTS}
    _, worlds, _ = G.pose_at(loaded, pose, 0.0)
    out = {}
    for n in STANCE_JOINTS:
        k = body.joints.index(PRIMARY[n])
        # the file's nodes carry their bind orientation (bone frames, tens of degrees off the axes): the pose's turn is the world rotation taken off the bind's
        m = np.asarray(worlds[k])[:3, :3] @ body.joints.bind[k, :3, :3].T
        u, _, vt = np.linalg.svd(m)
        out[n] = u @ vt
    return out


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """The rotation nearest (chordal mean) a set of rotations (T, 3, 3)."""
    u, _, vt = np.linalg.svd(rotations.sum(axis=0))
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def stance_taken_out(world: np.ndarray, reference: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
    """A motion model reads a film's stance with a bias of its own (FlowHMR: head and trunk hung forward 10 to 57° for a woman standing upright, hair
    over her face), the same in every frame. A film made from the reference picture starts, and on average stays, in the reference pose, so each of
    `STANCE_JOINTS` is turned (in world axes) by what takes its mean rotation over the clip onto the reference's, the motion about the mean kept; the
    arms and hands hang from the chest and are turned with Spine2. Returns the new world rotations and the turn taken out of each joint, in degrees."""
    out = world.copy()
    taken: dict[str, float] = {}
    for n in STANCE_JOINTS:
        k = ORDER.index(n)
        turn = reference[n] @ mean_rotation(world[:, k]).T
        out[:, k] = turn @ world[:, k]
        taken[n] = float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))))
        if n == "Spine2":
            for name in CHEST_HANGS:
                i = ORDER.index(name)
                out[:, i] = turn @ world[:, i]
    return out, taken


def _turns(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotations (T, 3, 3) about axes (T, 3) by angles (T) in radians."""
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    k = np.zeros((len(axis), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def _wrapped(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


ROLL_MAX_DEG = 100.0     # the upper arm is rolled this far at most to take the forearm's excess twist


def clamp_pronation(body: Body, world: np.ndarray, margin_deg: float = 0.5) -> tuple[np.ndarray, dict[str, Any]]:
    """The forearm's twist (the hand's turn against the upper arm about the forearm's bind axis, what `out_of_range` reads as pronation, and what
    `deform.spread_twist` shares between the forearm's two twist bones, a quarter and three quarters) held inside the plan's range. A motion model's
    hand rolls past it (a wave with the palm turned out): the excess is not dropped. It goes first to the upper arm, rolled about its own axis (the elbow
    does not move, nor the hand: only the skin's twist moves up the arm, where `spread_twist` shares it with the shoulder's twist bone), found per frame so that the
    twist lands on the limit (the roll turns the twist by about its share of the elbow's bend, so a bent elbow takes more); what a roll of ROLL_MAX_DEG
    cannot take goes to the wrist, the hand turned about the forearm by it. Returns the new world rotations and per side the degrees over the plan's range
    before and after, the upper arm's roll and the hand's turn at their most."""
    lo, hi = (np.radians(x) for x in plan_ranges()["pronation"])
    out = world.copy()
    ix = {n: i for i, n in enumerate(ORDER)}
    report: dict[str, Any] = {"overBeforeDeg": 0.0, "overAfterDeg": 0.0, "upperArmRollDeg": 0.0, "wristTurnDeg": 0.0}
    for mixamo, short in (("Left", "L"), ("Right", "R")):
        axis = body.head(f"wrist.{short}") - body.head(f"lowerarm01.{short}")
        axis = axis / np.linalg.norm(axis)
        upper = body.head(f"lowerarm01.{short}") - body.head(f"upperarm01.{short}")
        upper = upper / np.linalg.norm(upper)
        arm, hand = out[:, ix[f"{mixamo}Arm"]], out[:, ix[f"{mixamo}Hand"]]
        tau = D.twist_angle(np.swapaxes(arm, -1, -2) @ hand, axis)
        report["overBeforeDeg"] = max(report["overBeforeDeg"], float(np.degrees(max(tau.max() - hi, lo - tau.min(), 0.0))))
        goal = np.clip(tau, lo + np.radians(margin_deg), hi - np.radians(margin_deg))
        pole = np.einsum("tij,j->ti", arm, upper)

        def twist_at(roll: np.ndarray) -> np.ndarray:
            return D.twist_angle(np.swapaxes(_turns(pole, roll) @ arm, -1, -2) @ hand, axis)

        roll = np.zeros(len(arm))
        for _ in range(5):
            now = twist_at(roll)
            slope = _wrapped(twist_at(roll + 0.05) - now) / 0.05
            slope = np.where(np.abs(slope) < 0.25, np.where(slope < 0, -0.25, 0.25), slope)
            roll = np.clip(roll - _wrapped(now - goal) / slope, -np.radians(ROLL_MAX_DEG), np.radians(ROLL_MAX_DEG))
        left = _wrapped(twist_at(roll) - goal)
        rolled = _turns(pole, roll) @ arm
        forearm = np.einsum("tij,j->ti", out[:, ix[f"{mixamo}ForeArm"]], axis)
        turn = _turns(forearm, -left)
        out[:, ix[f"{mixamo}Arm"]] = rolled
        for name in ORDER:
            if name.startswith(f"{mixamo}Hand"):
                out[:, ix[name]] = turn @ out[:, ix[name]]
        after = D.twist_angle(np.swapaxes(out[:, ix[f"{mixamo}Arm"]], -1, -2) @ out[:, ix[f"{mixamo}Hand"]], axis)
        report["overAfterDeg"] = max(report["overAfterDeg"], float(np.degrees(max(after.max() - hi, lo - after.min(), 0.0))))
        report["upperArmRollDeg"] = max(report["upperArmRollDeg"], float(np.degrees(np.abs(roll).max())))
        report["wristTurnDeg"] = max(report["wristTurnDeg"], float(np.degrees(np.abs(left).max())))
    return out, report


# --------------------------------------------------------------------------------------------------------------------- the feet

PLANT_HEIGHT_M = 0.03   # a sole whose lowest skin point is this near the lowest it gets is down
PLANT_SPEED = 0.12      # m/s: the skin on the floor moves slower than this while a foot is down
PATCH_M = 0.01          # the skin this near a foot's lowest point is the part on the floor
PLANT_MIN = 3           # frames a foot is down at least
RELEASE = 5             # frames a held foot is let go over after it leaves the floor
REACH = 0.999           # a leg is never asked to stretch past this share of its length


def _runs(flag: np.ndarray, cyclic: bool) -> list[np.ndarray]:
    """The stretches where `flag` holds, as frame numbers in order; in a cycle a stretch may run round the end."""
    n = len(flag)
    if not flag.any():
        return []
    if flag.all():
        return [np.arange(n)]
    start = int(np.nonzero(~flag)[0][0]) if cyclic else 0
    found, current = [], []
    for f in (start + np.arange(n)) % n if cyclic else range(n):
        if flag[f]:
            current.append(f)
        elif current:
            found.append(np.array(current))
            current = []
    if current:
        found.append(np.array(current))
    return found


def sole_points(body: Body, skin: np.ndarray) -> dict[str, np.ndarray]:
    """Per side, the foot's skin points per frame (T, n, 3)."""
    out = {}
    for s in "LR":
        rows = body.feet[s]
        ids, w, v = body.ids[rows], body.weights[rows], body.positions[rows]
        out[s] = np.stack([R.lbs(v, ids, w, m) for m in skin])
    return out


def contact(points: np.ndarray, cyclic: bool) -> dict[str, np.ndarray]:
    """What a foot's skin does per frame: its lowest point `low`, the horizontal step of the skin on the floor `step` (T, 2: the mean of
    the points within PATCH_M of the lowest, to the next frame) and its speed."""
    T = len(points)
    low = points[..., 1].min(axis=1)
    nxt = (np.arange(T) + 1) % T if cyclic else np.minimum(np.arange(T) + 1, T - 1)
    step = np.zeros((T, 2))
    for t in range(T):
        on = points[t, :, 1] <= low[t] + PATCH_M
        step[t] = (points[nxt[t]][on][:, [0, 2]] - points[t][on][:, [0, 2]]).mean(axis=0)
    return {"low": low, "step": step, "speed": np.linalg.norm(step, axis=1) * FPS}


def planted(c: dict[str, np.ndarray], reference: float, cyclic: bool) -> tuple[np.ndarray, list[np.ndarray]]:
    """The frames a foot is down and the stretches of them (PLANT_MIN frames at least); the frames of shorter ones are not."""
    flag = (c["low"] - reference <= PLANT_HEIGHT_M) & (c["speed"] <= PLANT_SPEED)
    spans = [s for s in _runs(flag, cyclic) if len(s) >= PLANT_MIN]
    down = np.zeros(len(flag), bool)
    for s in spans:
        down[s] = True
    return down, spans


def slide(c: dict[str, np.ndarray], spans: list[np.ndarray]) -> float:
    """The most the skin on the floor travels in any one stretch a foot is down (metres): the path of its mean point."""
    worst = 0.0
    for span in spans:
        worst = max(worst, float(np.linalg.norm(c["step"][span[:-1]], axis=1).sum()))
    return worst


def _ease(count: int, total: int) -> np.ndarray:
    """A stretch's share per frame: 1 inside, eased in and out over a couple of frames (all of a cycle that is down throughout)."""
    ramp = max(1, min(2, count // 3))
    j = np.arange(count)
    s = np.ones(count) if count == total else np.minimum(1.0, np.minimum(j + 1, count - j) / (ramp + 1))
    return s * s * (3 - 2 * s)


def _swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return C._swing(a, b)


def two_bone(root: np.ndarray, joint: np.ndarray, goal: np.ndarray, first: float, second: float, bend: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a two-bone limb's middle joint goes so that its end reaches `goal` (as near as it can within REACH of its length); the joint
    leans the way it did, else toward `bend`. Returns the joint and the goal as reached."""
    across = goal - root
    far = float(np.linalg.norm(across))
    nearest = abs(first - second) + 1e-6 * (first + second)
    distance = float(np.clip(far, nearest, REACH * (first + second)))
    goal = root + across * distance / max(far, 1e-12)
    along = (goal - root) / distance
    a = (first * first - second * second + distance * distance) / (2 * distance)
    pole = (joint - root) - ((joint - root) @ along) * along
    size = float(np.linalg.norm(pole))
    lean = bend - (bend @ along) * along
    lean_size = float(np.linalg.norm(lean))
    if size < 1e-6 or (lean_size > 1e-3 and float(pole @ lean) < 0 and size < 0.15 * min(first, second)):
        pole, size = lean, lean_size
    pole = pole / max(size, 1e-9)
    return root + along * a + pole * math.sqrt(max(first * first - a * a, 0.0)), goal


def plant(body: Body, world: np.ndarray, hips: np.ndarray, cyclic: bool, say=lambda text: None) -> dict[str, Any]:
    """Plants the feet (module docstring): the engines' world rotations `world` (T, 52, 3, 3) and the hips' offsets `hips` (T, 3: the
    root joint's, from its bind place) are changed in place, the pelvis lowered where a leg would stretch. Returns what was done:
    per side the frames down (`frames`), the stretches (`spans`) and the frames held whole (`core`), the slide before, the most a goal moved
    (mm) and how far the pelvis was lowered."""
    j = body.joints
    T = len(world)
    ids = {s: {n: j.index(f"{n}.{s}") for n in ("upperleg01", "lowerleg01", "foot")} for s in "LR"}
    mix = {s: {n: ORDER.index(f"{'Left' if s == 'L' else 'Right'}{n}") for n in ("UpLeg", "Leg", "Foot")} for s in "LR"}

    def frames():
        _, d = carried(body, world)
        return d, posed(j, d, hips)

    def heads(skin, name):
        m = skin[:, j.index(name)]
        return np.einsum("tij,j->ti", m[:, :3, :3], j.bind[j.index(name), :3, 3]) + m[:, :3, 3]

    deltas, skin = frames()
    pts = sole_points(body, skin)
    cons = {s: contact(pts[s], cyclic) for s in "LR"}
    # the lowest sole point of the clip is the floor the feet stand on, unless it is under the character's own floor (a reader that pushes the feet 2 cm
    # through it for a stride would leave every standing frame 4 cm "above" it and nothing planted)
    reference = max(float(min(cons[s]["low"].min() for s in "LR")), body.floor)
    info: dict[str, Any] = {"before": {}, "frames": {}, "spans": {}, "core": {}, "movedMm": 0.0, "pelvisLoweredMm": 0.0}
    goals, ankle, hip = {}, {}, {}
    for s in "LR":
        down, spans = planted(cons[s], reference, cyclic)
        info["frames"][s] = int(down.sum())
        info["before"][s] = slide(cons[s], spans)
        info["spans"][s] = spans
        share, hold, drift = np.zeros(T), np.zeros(T), np.zeros((T, 2))
        for span in spans:
            share[span] = _ease(len(span), T)
            drift[span] = np.concatenate([[np.zeros(2)], np.cumsum(cons[s]["step"][span[:-1]], axis=0)])
            # the hold is whole inside the stretch from its first frame, and let go over the frames after it, so that the foot does not jump
            # back to where it was going as it leaves the floor
            hold[span] = np.minimum(1.0, (np.arange(len(span)) + 1) / (min(2, len(span) // 3) + 1))
            hold[span] = hold[span] * hold[span] * (3 - 2 * hold[span]) if len(span) != T else 1.0
            for k in range(1, RELEASE + 1):
                f = (span[-1] + k) % T if cyclic else span[-1] + k
                if f >= T or hold[f] > 0 or down[f]:
                    break
                u = 1.0 - k / (RELEASE + 1)
                hold[f] = u * u * (3 - 2 * u)
                drift[f] = drift[span[-1]]
        low = cons[s]["low"]
        info["core"][s] = share >= 0.999  # held whole: the frames inside a stretch, not its eased ends
        ankle[s] = heads(skin, f"foot.{s}")
        hip[s] = heads(skin, f"upperleg01.{s}")
        goal = ankle[s].copy()
        goal[:, [0, 2]] -= drift * hold[:, None]
        # the sole is put on the floor wherever the foot is at its floor and slow, not only inside the eased stretch
        height, slow = np.clip((PLANT_HEIGHT_M + 0.01 - (low - reference)) / 0.03, 0, 1), np.clip(1 - cons[s]["speed"] / (2 * PLANT_SPEED), 0, 1)
        lowered = np.maximum(share, height * height * (3 - 2 * height) * slow)
        goal[:, 1] += lowered * (body.floor - low) + (1 - lowered) * np.maximum(body.floor - low, 0.0)
        goals[s] = goal
    # a leg is never asked to stretch: the pelvis goes down instead, eased so that it does not bob
    from scipy import ndimage

    need = np.zeros(T)
    for s in "LR":
        first = float(np.linalg.norm(body.head(f"lowerleg01.{s}") - body.head(f"upperleg01.{s}")))
        second = float(np.linalg.norm(body.head(f"foot.{s}") - body.head(f"lowerleg01.{s}")))
        across = hip[s] - goals[s]
        flat = np.linalg.norm(across[:, [0, 2]], axis=1)
        room = np.sqrt(np.maximum((REACH * (first + second)) ** 2 - flat * flat, 0.0))
        need = np.maximum(need, across[:, 1] - room)
    need = np.maximum(need, 0.0)
    edge = "wrap" if cyclic else "nearest"
    drop = np.maximum(ndimage.gaussian_filter1d(ndimage.maximum_filter1d(need, 9, mode=edge), 2.0, mode=edge), need)
    hips[:, 1] -= drop
    info["pelvisLoweredMm"] = 1000 * float(drop.max())
    for _ in range(2):
        deltas, skin = frames()
        for s in "LR":
            first = float(np.linalg.norm(body.head(f"lowerleg01.{s}") - body.head(f"upperleg01.{s}")))
            second = float(np.linalg.norm(body.head(f"foot.{s}") - body.head(f"lowerleg01.{s}")))
            v_thigh = body.head(f"lowerleg01.{s}") - body.head(f"upperleg01.{s}")
            v_shin = body.head(f"foot.{s}") - body.head(f"lowerleg01.{s}")
            h, k, a = heads(skin, f"upperleg01.{s}"), heads(skin, f"lowerleg01.{s}"), heads(skin, f"foot.{s}")
            facing = np.einsum("tij,j->ti", world[:, ORDER.index("Hips")], np.array([0.0, 0.0, 1.0]))
            moved = np.linalg.norm(goals[s] - a, axis=1)
            info["movedMm"] = max(info["movedMm"], 1000 * float(moved.max()))
            for t in np.nonzero(moved > 1e-7)[0]:
                new_knee, aim = two_bone(h[t], k[t], goals[s][t], first, second, facing[t])
                turn = _swing(k[t] - h[t], new_knee - h[t])
                world[t, mix[s]["UpLeg"]] = turn @ world[t, mix[s]["UpLeg"]]
                shin = turn @ world[t, mix[s]["Leg"]]
                world[t, mix[s]["Leg"]] = _swing(shin @ v_shin, aim - new_knee) @ shin
    return info


# ---------------------------------------------------------------------------------------------------------------- joint ranges


def plan_ranges() -> dict[str, tuple[float, float]]:
    """The plan's hard limits (anatomy/plans/human/joints) the carry is held to, degrees: the elbow's and the knee's flexion
    (humeroulnar and knee `limits.dofs.flexion`), the forearm's pronation (radioulnar), the wrist's flexion and the fingers'
    (the rig's own, clips.FINGER_RANGE_DEG and THUMB_RANGE_DEG)."""
    folder = Path(__file__).resolve().parent.parent / "plans" / "human" / "joints"
    out = {}
    for file in ("arm.json", "leg.json", "hand.json"):
        for record in json.loads((folder / file).read_text())["records"]:
            limits = record.get("limits") or {}
            if record["id"] in ("humeroulnar", "knee") and "dofs" in limits:
                out[record["id"]] = tuple(float(x) for x in limits["dofs"]["flexion"])
            elif record["id"] == "radioulnar" and "dofs" in limits:
                out["pronation"] = tuple(float(x) for x in limits["dofs"]["pronation"])
            elif record["id"] == "wrist":
                out["wrist"] = tuple(float(x) for x in next(d["norm"]["both"] for d in record["dofs"] if d["name"] == "flexion"))
    missing = {"humeroulnar", "knee", "pronation", "wrist"} - set(out)
    if missing:
        raise ValueError(f"The plan has no limits for {', '.join(sorted(missing))}.")
    return out




def _dir(joints: R.Joints, G_: np.ndarray, a: str, b: str) -> np.ndarray:
    v = joints.bind[joints.index(b), :3, 3] - joints.bind[joints.index(a), :3, 3]
    return np.einsum("tij,j->ti", G_[:, joints.index(a)], v / np.linalg.norm(v))


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.einsum("ti,ti->t", u, v), -1.0, 1.0)))


def out_of_range(joints: R.Joints, G_: np.ndarray) -> dict[str, float]:
    """Per joint kind, the most degrees any frame is past its limit (0 when within): the
    elbow's and knee's bend (the angle between its two bones, so flexion from a straight limb), the forearm's twist against the upper
    arm's (pronation, about the forearm), the wrist's bend, and the fingers' bends against the rig's own ranges."""
    limits = plan_ranges()
    worst: dict[str, float] = {}
    for s in "LR":
        elbow = _angle(_dir(joints, G_, f"upperarm01.{s}", f"lowerarm01.{s}"), _dir(joints, G_, f"lowerarm01.{s}", f"wrist.{s}"))
        knee = _angle(_dir(joints, G_, f"upperleg01.{s}", f"lowerleg01.{s}"), _dir(joints, G_, f"lowerleg01.{s}", f"foot.{s}"))
        wrist = _angle(_dir(joints, G_, f"lowerarm01.{s}", f"wrist.{s}"), _dir(joints, G_, f"wrist.{s}", f"finger3-1.{s}"))
        axis = joints.bind[joints.index(f"wrist.{s}"), :3, 3] - joints.bind[joints.index(f"lowerarm01.{s}"), :3, 3]
        axis /= np.linalg.norm(axis)
        pronation = np.degrees(D.twist_angle(np.swapaxes(G_[:, joints.index(f"upperarm02.{s}")], -1, -2) @ G_[:, joints.index(f"wrist.{s}")], axis))
        for kind, value, (lo, hi) in (("elbow", elbow, limits["humeroulnar"]), ("knee", knee, limits["knee"]),
                                      ("wrist", wrist, (-max(abs(limits["wrist"][0]), abs(limits["wrist"][1])), max(abs(x) for x in limits["wrist"])))):
            worst[kind] = max(worst.get(kind, 0.0), float(max(value.max() - hi, lo - value.min(), 0.0)))
        worst["forearmTwist"] = max(worst.get("forearmTwist", 0.0), float(max(pronation.max() - limits["pronation"][1], limits["pronation"][0] - pronation.min(), 0.0)))
        for k, name in enumerate(joints.names):
            if name.startswith("finger") and name.endswith(f".{s}"):
                p = joints.parents[k]
                rel = np.swapaxes(G_[:, p], -1, -2) @ G_[:, k] if p >= 0 else G_[:, k]
                angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
                n = int(name.split("-")[1].split(".")[0])
                limit = C.THUMB_RANGE_DEG if name.startswith("finger1-") else C.FINGER_RANGE_DEG[n]
                worst["fingers"] = max(worst.get("fingers", 0.0), float(max(angle.max() - limit, 0.0)))
    return worst


# ------------------------------------------------------------------------------------------------------------------ measures


def rotation_faults(deltas: np.ndarray, body: int | None = None) -> dict[str, float]:
    """Frames whose rotations (any joint's) are not finite rotations, and the largest turn between two frames of the first `body` joints
    (degrees; a flip is more than 90 in one frame). The hair's spring joints are left out of the second: a link of a chain turns as far as
    its sim says (the rig's own clips have links turning 170° between frames)."""
    finite = np.isfinite(deltas).all(axis=(2, 3))
    safe = np.where(finite[..., None, None], deltas, np.eye(3))
    orth = np.abs(np.einsum("tbij,tbkj->tbik", safe, safe) - np.eye(3)).max(axis=(2, 3))
    det = np.linalg.det(safe)
    bad = ~finite | (orth > 1e-5) | (np.abs(det - 1) > 1e-5)
    mine = safe[:, :body]
    step = np.einsum("tbji,tbjk->tbik", mine[:-1], mine[1:])
    angle = np.degrees(np.arccos(np.clip((np.trace(step, axis1=2, axis2=3) - 1) / 2, -1, 1)))
    return {"badFrames": float(bad.any(axis=1).sum()), "maxStepDeg": float(angle.max()) if len(angle) else 0.0}


def seam(deltas: np.ndarray, offsets: np.ndarray, joints: R.Joints) -> float:
    """How far a loop's last frame runs into its first compared with the steps inside it: the largest joint-position step across the
    seam over the median of the largest steps inside (1 is like any other two frames)."""
    skin = posed(joints, deltas, offsets)
    heads = np.einsum("tbij,bj->tbi", skin[..., :3, :3], joints.bind[:, :3, 3]) + skin[..., :3, 3]
    inside = np.linalg.norm(np.diff(heads, axis=0), axis=2).max(axis=1)
    across = np.linalg.norm(heads[0] - heads[-1], axis=1).max()
    return float(across / max(float(np.median(inside)), 1e-6))


def clip_name(words: str, taken: set[str]) -> str:
    """A clip's name from the words that asked for it: lower case, words joined by hyphens, at most 40 characters cut at a word, never
    one a clip of the file already has ('walk' becomes 'walk-2')."""
    text = re.sub(r"[^a-z0-9]+", "-", words.lower()).strip("-")
    text = re.sub(r"^(a-person-|the-person-|person-)", "", text)
    if len(text) > 40:
        cut = text[:41]
        text = cut[:cut.rfind("-")] if "-" in cut[:40] and cut[40] != "-" else cut[:40]
        text = text.strip("-")
    text = text or "motion"
    name, n = text, 2
    while name in taken:
        suffix = f"-{n}"
        name = text[:40 - len(suffix)].rstrip("-") + suffix
        n += 1
    return name


# ---------------------------------------------------------------------------------------------------------------- the file


def corrective_weights(body: Body, deltas: np.ndarray) -> np.ndarray:
    """The face shapes' weights per frame (T, A): the face at rest, the correctives (shapes named `corr_…`, when the rig has them) keyed
    from the joint angles by the rule the rig states (anatomy/grow/deform.py)."""
    weights = np.zeros((len(deltas), len(body.morphs)))
    corr = [k for k, n in enumerate(body.morphs) if n.startswith("corr_")]
    if not corr:
        return weights
    keyed = D.weights_of(body.joints, deltas)
    names = [n for n, *_ in D.corrective_names(body.joints)]
    for k in corr:
        if body.morphs[k] not in names:
            raise ValueError(f"The rig's shape {body.morphs[k]} is not one the rule keys.")
        weights[:, k] = keyed[:, names.index(body.morphs[k])]
    return weights


def add_clip(path_in: str | Path, path_out: str | Path, loaded: G.Loaded, clip: C.Clip, sparse: bool = True) -> int:
    """`character.glb` with one more animation, written the way grow_rig writes its clips (rig_glb.write: a rotation channel on every
    joint, the root joint's translation, a `weights` channel on every node that plays the face shapes), the rest of the file untouched.
    Returns its size in bytes."""
    data = Path(path_in).read_bytes()
    text_length = struct.unpack_from("<I", data, 12)[0]
    tree = json.loads(data[20:20 + text_length])
    bin_at = 20 + text_length
    blob_length = struct.unpack_from("<I", data, bin_at)[0]
    b = G._Builder(sparse)
    b.data = bytearray(data[bin_at + 8:bin_at + 8 + blob_length])
    b.views, b.accessors = tree["bufferViews"], tree["accessors"]
    joints = joints_of(loaded)
    B = len(joints.names)
    times = np.asarray(clip.times, np.float64)
    track = b.add(times, "SCALAR", bounds=True)
    ends = b.add(np.array([times[0], times[-1]]), "SCALAR", bounds=True)
    q = R.continuous(R.quaternions(R.local_rotations(joints, clip.deltas)))
    samplers, channels = [], []
    for k in range(B):
        keys = q[:, k]
        if np.allclose(keys, keys[0], atol=1e-7):
            samplers.append({"input": ends, "output": b.add(np.stack([keys[0], keys[0]]), "VEC4"), "interpolation": "LINEAR"})
        else:
            samplers.append({"input": track, "output": b.add(keys, "VEC4"), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": int(loaded.joints[k]), "path": "rotation"}})
    for k in [k for k, p in enumerate(joints.parents) if p < 0]:
        keys = joints.bind[k, :3, 3] + clip.root()
        samplers.append({"input": track, "output": b.add(keys, "VEC3"), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": int(loaded.joints[k]), "path": "translation"}})
    A = len(loaded.morph_names)
    if A:
        w = np.asarray(clip.morphs, np.float64)
        if np.allclose(w, w[0], atol=1e-9):
            samplers.append({"input": ends, "output": b.add(np.concatenate([w[0], w[0]]), "SCALAR"), "interpolation": "LINEAR"})
        else:
            samplers.append({"input": track, "output": b.add(w.reshape(-1), "SCALAR"), "interpolation": "LINEAR"})
        targets = sorted({int(ch[0]) for clip_ in loaded.clips.values() for ch in clip_["channels"] if ch[1] == "weights"})
        for node in targets or [loaded.skin_node]:
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": "weights"}})
    animation = {"name": clip.name, "samplers": samplers, "channels": channels}
    if clip.extras:
        animation["extras"] = json.loads(json.dumps(clip.extras, allow_nan=False))
    tree["animations"] = [*tree.get("animations", []), animation]
    extras = (tree["scenes"][0].get("extras") or {}).get("aistudioRig")
    if extras is not None:
        extras["clips"] = [*extras.get("clips", []), clip.name]
    b.data += b"\0" * (-len(b.data) % 4)
    tree["buffers"] = [{"byteLength": len(b.data)}]
    return G._glb(path_out, tree, b)


# ------------------------------------------------------------------------------------------------------------------ the picture

LOOK_SIZE = 256
LOOK_FRAMES = 8


def _srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(linear, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def surface_of(loaded: G.Loaded, material: str) -> G.Surface | None:
    index = next((i for i, m in enumerate(loaded.gltf.materials) if m.name == material), None)
    return G.read_surface(loaded.gltf, loaded.blob, index)


def posed_parts(loaded: G.Loaded, clip: str | None, t: float, tag: str, shift: np.ndarray, without: tuple[str, ...] = ()) -> tuple[list[Any], dict[str, Any], np.ndarray]:
    """The character posed by a clip of its file at a time (None: the bind pose), as the sheet's parts and styles: skin, eyes, teeth, tongue and
    hair as the viewer shows them (but the inner parts named in `without`), set apart by `shift`. Also the posed skin."""
    from anatomy.grow import look
    from anatomy.grow.meshio import Part

    node = loaded.gltf.nodes[loaded.skin_node]
    uv = G.accessor(loaded.gltf, loaded.blob, loaded.gltf.meshes[node.mesh].primitives[0].attributes.TEXCOORD_0)
    uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1)
    skin_surface, eye_surface, scalp_surface, lashes_surface = (
        surface_of(loaded, "skin"), surface_of(loaded, "eye"), surface_of(loaded, "scalp"), surface_of(loaded, "lashes")
    )
    parts, styles = [], {}
    v, worlds, weights = G.pose_at(loaded, clip, t)
    parts.append(Part(f"skin{tag}", v + shift, loaded.faces, uv=uv, face_uv=loaded.faces, texture=None if skin_surface is None else skin_surface.base))
    styles[f"skin{tag}"] = look.Style(color=(0.80, 0.63, 0.53))
    for part_name, part in loaded.inner.items():
        if part_name in without:
            continue
        pv = G.pose_part(loaded, part_name, worlds, weights)
        name = f"{part_name}_{tag}"
        if part_name == "scalp" and scalp_surface is not None and scalp_surface.base is not None:
            centre_uv = part["uv"][part["faces"]].mean(axis=1)
            opaque = look.sample(scalp_surface.base, centre_uv)[:, 3] >= 0.5
            parts.append(Part(name, pv + shift, part["faces"][opaque], uv=part["uv"], face_uv=part["faces"][opaque], texture=scalp_surface.base[..., :3]))
            styles[name] = look.Style(color=tuple(G.HAIR_RGB))
            continue
        if part_name == "lashes":
            if lashes_surface is not None and lashes_surface.base is not None and part["uv"] is not None:
                centre_uv = part["uv"][part["faces"]].mean(axis=1)
                opaque = look.sample(lashes_surface.base, centre_uv)[:, 3] >= 0.25
                if opaque.any():
                    parts.append(Part(name, pv + shift, part["faces"][opaque], uv=part["uv"], face_uv=part["faces"][opaque], texture=lashes_surface.base[..., :3]))
                    styles[name] = look.Style(color=(0.08, 0.06, 0.05), double_sided=True)
            continue
        colors = None if part["colors"] is None else _srgb(part["colors"][:, :3])
        parts.append(Part(name, pv + shift, part["faces"], colors=colors))
        styles[name] = look.Style(color=(0.9, 0.88, 0.84), double_sided=part_name == "hair")  # the hair's cards are one-sided: their backs are the same hair
    for rigid, prims in loaded.rigid.items():
        for j, (pv, pf, puv, mat, pcol) in enumerate(prims):
            material = loaded.gltf.materials[mat].name
            if material in ("eyeShade", "eyeSocket", "eyeTearline"):
                continue  # a shade per vertex the sheet cannot draw (its opacity is one per part)
            own_surface = surface_of(loaded, material) if material != "eye" else eye_surface  # each eye may carry its own seated iris
            world = worlds[rigid]
            name = f"{loaded.gltf.nodes[rigid].name}_{j}_{tag}"
            parts.append(Part(name, pv @ world[:3, :3].T + world[:3, 3] + shift, pf, uv=np.stack([puv[:, 0], 1 - puv[:, 1]], 1), face_uv=pf,
                              texture=None if own_surface is None else own_surface.base))
            styles[name] = look.Style(color=(0.9, 0.9, 0.9))
    return parts, styles, v


def filmstrip(path: str | Path, loaded: G.Loaded, clip: str, title: str, size: int = LOOK_SIZE, shown: int = LOOK_FRAMES) -> list[float]:
    """Eight frames of a clip, from the file's own data, each from the front and from the side, in one picture: the first row the front, the
    second the side. Returns the times drawn."""
    from anatomy.grow import look

    end = loaded.clips[clip]["end"]
    times = [float(t) for t in np.linspace(0.0, end, shown, endpoint=False if loaded.clips[clip]["extras"].get("loop") else True)]
    parts, styles, focus, views = [], {}, {}, []
    tile = 0
    for view in ("front", "side"):
        for t in times:
            shift = np.array([3.0 * tile, 0.0, -3.0 * tile])
            more, more_styles, v = posed_parts(loaded, clip, t, str(tile), shift)
            parts += more
            styles.update(more_styles)
            lo, hi = v.min(axis=0), v.max(axis=0)
            label = f"{view} {t:.2f}s"
            focus[label] = (0.5 * (lo + hi) + shift, 0.58 * float(np.max(hi - lo)), look.DIRECTIONS[view])
            views.append(label)
            tile += 1
    look.contact_sheet(parts, path, views=views, size=size, mode="color", styles=styles, focus=focus, title=title, columns=shown)
    return times


# ------------------------------------------------------------------------------------------------------- the reference picture

REFERENCE_GREY = 0.5      # the plain mid-grey the video model is shown the character on
REFERENCE_FILL = 0.84     # of the picture's height (or width, if that is less) the character fills: feet and head stay inside with a margin
REFERENCE_WITHOUT = ("hair", "scalp")  # the picture is drawn without the hair: a motion reader given a face covered by bangs reads the head hung down
REFERENCE_POSES = ("idle", "a-pose")  # the rig's own clips the picture is drawn in, the first the file has: arms hanging, so the figure is as narrow as it stands


CONTACT_MIN_M = 0.003     # skin buried less than this is left alone
CONTACT_LEVER_M = 0.05    # skin this near a limb's root (the armpit, the groin) is the correctives' and the weights' to mend: a swing about the root cannot move it
CONTACT_GAIN = 1.5        # a limb is pushed cleanly past the depth it was buried (the surface it passed through, and a little margin)
CONTACT_SIGMA_S = 0.14    # tighter low-pass so quick arm swings keep full contact clearance without smearing back into the torso
CONTACT_CAP_DEG = 24.0    # enough swing range to keep waving arms/hands clear of torso/hips (still natural)
CONTACT_STEP = 2          # every 2nd frame checked for tight contact tracking
CONTACT_TRIES = 6         # more clearance rounds per looked-at frame


def _limb_of(name: str) -> tuple[str, str] | None:
    """The limb a carrier joint belongs to, ('arm' | 'leg', side), or None (the trunk, the head, the hair, the eyes: never pushed)."""
    base, _, side = name.partition(".")
    if side not in ("L", "R"):
        return None
    if base.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal")):
        return "arm", side
    if base.startswith(("upperleg", "lowerleg", "foot", "toe")):
        return "leg", side
    return None


def contact_pass(body: Body, world: np.ndarray, offsets: np.ndarray, replant: Any, morphs: np.ndarray | None = None, wrist_cap_m: float | None = None) -> dict[str, Any]:
    """Skin through skin pushed out, by the crossing measure's own geometry (`deform.crossings`: a buried vertex is buried in a part it passed through, back
    along its inward normal by its depth). At every CONTACT_STEP-th frame the buried vertices of each limb (an arm with its hand and fingers, a leg: the
    carrier's joints name it) are gathered, those that a swing about the limb's root can move (CONTACT_LEVER_M from it); the limb is swung about the root
    (the shoulder, the hip) so that the depth-weighted centre of what is buried moves back by its push (CONTACT_GAIN, at most CONTACT_CAP_DEG), and the swing is
    kept, and tried again, only while it leaves the skin less buried than before (halved once if not). The swings are interpolated to every frame and low-passed
    (CONTACT_SIGMA_S) so nothing jitters. An arm turns whole; a leg's thigh does, and the feet are planted again after (`replant`: planted feet never leave their plant: `plant` solves the knee from the foot,
    so the push is what the knee can take of it). The trunk and the head are never pushed. `morphs` (A, V, 3) are the file's corrective shapes: the skin is
    looked at as the file poses it (the correctives' weights keyed from the same angles), since linear blending alone buries the armpit by centimetres the file
    does not. `wrist_cap_m`: when something else holds the hands where they are (a film's points), an arm is swung only as far as moves its wrist this far. Returns the deepest vertex (mm) among the frames looked at before and after, and the limb-frames pushed."""
    from scipy.ndimage import gaussian_filter1d

    from anatomy.grow import carrier as CA

    j = body.joints
    ix = {n: i for i, n in enumerate(ORDER)}
    frames = len(world)
    looked = np.unique(np.r_[np.arange(0, frames, CONTACT_STEP), frames - 1])
    owner = body.ids[np.arange(len(body.ids)), body.weights.argmax(1)]
    limb = np.array([("%s%s" % _limb_of(j.names[o])) if _limb_of(j.names[o]) else "" for o in owner])
    rows = np.flatnonzero(D.crossings(body.positions, body.faces, np.arange(len(body.positions))) <= 0)   # not already inside at the bind
    bones = {("arm", "L"): [n for n in ORDER if n.startswith(("LeftArm", "LeftForeArm", "LeftHand"))],
             ("arm", "R"): [n for n in ORDER if n.startswith(("RightArm", "RightForeArm", "RightHand"))],
             ("leg", "L"): ["LeftUpLeg"], ("leg", "R"): ["RightUpLeg"]}
    roots = {("arm", "L"): "upperarm01.L", ("arm", "R"): "upperarm01.R", ("leg", "L"): "upperleg01.L", ("leg", "R"): "upperleg01.R"}
    cap = np.radians(CONTACT_CAP_DEG)

    def look(wf: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Frame f's world rotations wf: the skin posed as the file would, the depth of each of `rows`, the vertex normals and the skinning matrices."""
        _, d = carried(body, wf[None], "take")
        skin = posed(j, d, offsets[f:f + 1])[0]
        shape = 0.0 if morphs is None else np.tensordot(corrective_weights(body, d)[0], morphs, axes=1)
        P = R.lbs(body.positions + shape, body.ids, body.weights, skin)
        return P, D.crossings(P, body.faces, rows), R.vertex_normals(P, body.faces), skin

    def energy(depth: np.ndarray) -> float:
        return float((depth[depth > CONTACT_MIN_M] ** 2).sum())

    limb_rows = np.flatnonzero(limb != "")

    def pushes(P, depth, normal, skin):
        """Per limb the swing about its root that undoes what is buried: its own buried vertices (pushed back along their inward normal), and the trunk's
        buried vertices (the chest under an arm, the belly under a hand): the nearest limb's skin is what they are in, and it goes out along their outward normal."""
        from scipy.spatial import cKDTree

        out = {}
        buried = rows[depth > CONTACT_MIN_M]
        if not len(buried):
            return out
        weight = depth[depth > CONTACT_MIN_M]
        own = limb[buried] != ""
        points, vectors, weights, keys = [P[buried[own]]], [-normal[buried[own]]], [weight[own]], [limb[buried[own]]]
        if (~own).any():
            tree = cKDTree(P[limb_rows])
            gap, nearest = tree.query(P[buried[~own]])
            near = gap < 0.10
            points.append(P[buried[~own]][near]); vectors.append(normal[buried[~own]][near]); weights.append(weight[~own][near]); keys.append(limb[limb_rows[nearest[near]]])
        points, vectors, weights, keys = np.concatenate(points), np.concatenate(vectors), np.concatenate(weights), np.concatenate(keys)
        for key in bones:
            mine = keys == "%s%s" % key
            if not mine.any():
                continue
            k = j.index(roots[key])
            root = skin[k, :3, :3] @ body.head(roots[key]) + skin[k, :3, 3]
            far = mine & (np.linalg.norm(points - root, axis=1) > CONTACT_LEVER_M)
            if not far.any():
                continue
            w = weights[far]
            heavy = w ** 3                                                              # the deepest vertices decide the direction, and the length is theirs too:
            push = (vectors[far] * heavy[:, None]).sum(axis=0) / heavy.sum()
            push *= float(w.max()) * 1.0 / max(np.linalg.norm(push), 1e-9)              # a limb is pushed out of its deepest burial, not its mean one
            centre = (points[far] * w[:, None]).sum(axis=0) / w.sum()
            out[key] = Rot.from_matrix(CA.swing(centre - root, centre + CONTACT_GAIN * push - root)).as_rotvec()
        return out

    swings = {key: np.zeros((len(looked), 3)) for key in bones}
    reach_of = {key: float(np.linalg.norm(body.head(f"wrist.{key[1]}") - body.head(roots[key]))) for key in bones if key[0] == "arm"}
    arc = {key: cap if wrist_cap_m is None or key[0] == "leg" else min(cap, wrist_cap_m / reach_of[key]) for key in bones}
    before = 0.0
    for n, f in enumerate(looked):
        wf = world[f].copy()
        P, depth, normal, skin = look(wf, f)
        before = max(before, float(depth.max()))
        for _ in range(CONTACT_TRIES):
            wants = pushes(P, depth, normal, skin)
            if not wants:
                break
            for scale in (1.0, 0.5):
                trial = wf.copy()
                made = {}
                for key, vec in wants.items():
                    size = np.linalg.norm(vec * scale)
                    vec = vec * scale * min(1.0, arc[key] / max(size, 1e-9))
                    # the total swing of the limb about its root, kept for every later frame's interpolation
                    turn = Rot.from_rotvec(vec).as_matrix()
                    for name in bones[key]:
                        trial[ix[name]] = turn @ trial[ix[name]]
                    made[key] = vec
                P2, depth2, normal2, skin2 = look(trial, f)
                if energy(depth2) < 0.95 * energy(depth):
                    wf, P, depth, normal, skin = trial, P2, depth2, normal2, skin2
                    for key, vec in made.items():
                        total = Rot.from_rotvec(vec) * Rot.from_rotvec(swings[key][n])
                        swings[key][n] = total.as_rotvec()
                    break
            else:
                break
    pushed = 0
    legs = False
    for key, names in bones.items():
        if not swings[key].any():
            continue
        full = np.stack([np.interp(np.arange(frames), looked, swings[key][:, c]) for c in range(3)], axis=1)
        full = gaussian_filter1d(full, CONTACT_SIGMA_S * FPS, axis=0, mode="nearest")
        size = np.linalg.norm(full, axis=1, keepdims=True)
        full = full * np.minimum(1.0, arc[key] / np.maximum(size, 1e-9))
        turn = Rot.from_rotvec(full).as_matrix()
        for name in names:
            world[:, ix[name]] = turn @ world[:, ix[name]]
        pushed += int((size[:, 0] > 1e-4).sum())
        legs = legs or key[0] == "leg"
    if legs:
        replant()
    after = max(float(look(world[f].copy(), f)[1].max()) for f in looked)
    return {"passMm": [1000 * before, 1000 * after], "framesPushed": pushed}


def reference_picture(path: str | Path, loaded: G.Loaded, width: int, height: int) -> dict[str, Any]:
    """The character from the front, whole, in the first of REFERENCE_POSES the file has (else the bind pose), on plain mid-grey, as a width × height
    picture (H3's canvas shape): the CPU renderer of the contact sheets (anatomy/grow/look.py) drawn square at the height and cut to the width.
    Returns what was measured of it: the margins in shares of the picture (the least of the four) and the pose used."""
    from PIL import Image
    from anatomy.grow import look

    pose = next((name for name in REFERENCE_POSES if name in loaded.clips), None)
    parts, styles, v = posed_parts(loaded, pose, 0.0, "ref", np.zeros(3), REFERENCE_WITHOUT)
    lo, hi = v.min(axis=0), v.max(axis=0)
    # pixels to the metre: the whole of the figure inside REFERENCE_FILL of the shorter side
    per_metre = REFERENCE_FILL * min(height / float(hi[1] - lo[1]), width / float(hi[0] - lo[0]))
    centre = 0.5 * (lo + hi)
    kept = look.BACKGROUND
    look.BACKGROUND = np.full(3, REFERENCE_GREY)
    try:
        tile = look.render(parts, "front", size=height, mode="color", styles=styles, focus={"front": (centre, 0.5 * height / per_metre, look.DIRECTIONS["front"])})
    finally:
        look.BACKGROUND = kept
    left = (height - width) // 2
    picture = np.ascontiguousarray(tile[:, left:left + width])
    Image.fromarray(picture).save(path)
    grey = int(round(REFERENCE_GREY * 255))
    drawn = np.abs(picture.astype(np.int16) - grey).max(axis=2) > 6
    rows, columns = np.nonzero(drawn.any(axis=1))[0], np.nonzero(drawn.any(axis=0))[0]
    if not len(rows) or not len(columns):
        raise ValueError("The character was not drawn: the picture is plain grey.")
    margins = {"top": rows[0] / height, "bottom": (height - 1 - rows[-1]) / height, "left": columns[0] / width, "right": (width - 1 - columns[-1]) / width}
    forward, right, up = look._basis(look.DIRECTIONS["front"])
    half = 0.5 * height / per_metre
    return {"pose": pose, "margins": {k: float(m) for k, m in margins.items()}, "width": width, "height": height, "perMetre": float(per_metre),
            "hair": False, "note": "drawn without hair so the motion reader sees the face",
            # the camera the picture was drawn with, exactly (anatomy/grow/look.py `_Scene.render`): orthographic, the rays parallel to `forward`, the
            # square tile of `tile` pixels spanning `centre ± half` along `right` and `up`, the picture its `cropLeft`.. columns: a metre point p lands at
            # u = (tile - 1) / 2 + ((p - centre) . right) * perMetre - cropLeft,  v = (tile - 1) / 2 - ((p - centre) . up) * perMetre
            "camera": {"kind": "orthographic", "direction": list(map(float, look.DIRECTIONS["front"])), "forward": [float(x) for x in forward], "right": [float(x) for x in right],
                       "up": [float(x) for x in up], "centre": [float(x) for x in centre], "half": float(half), "tile": int(height), "cropLeft": int(left),
                       "pixelsPerMetre": float(per_metre), "intrinsics": None, "pose": "looks along forward from centre - forward * (4 half + 10), no perspective"}}
