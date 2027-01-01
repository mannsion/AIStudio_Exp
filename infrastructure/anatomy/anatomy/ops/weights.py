"""`weights`: production skin weights of the topology mesh from our own skeleton (`WeightsParams` / `WeightsResult`).

Inputs: `body` (the topology's body.glb, metres, the character frame; its vertex order, UVs and primitives are kept) and
`skeleton` (skeleton.json, `aistudio.body-skeleton/1`, posed world mm). Params: `maxInfluences` { body, face }.

- Handles: the deform groups of the plan skeleton.json names (anatomy.plan.rig.deform_skeleton), each group's segment from its
  bone's frame origin to the mean of its child groups' origins (a leaf: to the centre of its bones' landmarks, or 20 mm down
  its −Y without any). Twist helpers take the distal half of the upper arm (glenohumeral), forearm (radioulnar, else
  humeroulnar) and thigh (hip) segments; volume helpers are point handles at the elbow (humeroulnar), knee and wrist joint
  centres, every other handle clipped out of a ball of half the skin's distance there, so each helper owns its own vertices.
- Solve: anatomy.plan.rig.bbw_weights: the cage op's fTetWild tet mesh of the body with a hollow capsule per handle, igl `bbw`
  with each handle's pinned cage vertices as its boundary condition (anatomy/ops/bbw.py), carried to the skin by the cage's
  barycentric embedding. The tet budget is the plan's rig record `tets`.
- Caps: per vertex the strongest `body` influences, `face` where the vertex's nearest handle lies in the head's subtree
  (atlanto-occipital and below), weights under 0.001 dropped, renormalised (anatomy/tets.py keep_top).
- Leaks: a vertex is on a finger when its nearest handle is one of that finger's bones (past the first half of the finger's
  first bone: the knuckle and the web are shared with the palm and the neighbours). A finger bone's weight above 0.02 on
  another finger's vertices is a leak, listed with the bone's largest such weight.

Outputs: `body.glb`: the input with a skin added (one joint node per handle named by its id, parented as the handles, at their
bind frames, inverse bind matrices; JOINTS_k/WEIGHTS_k sets of four per vertex as the caps need; the helpers under the scene's
`extras.aistudioRig`); `weights.json` (`aistudio.body-weights/1`: the handles, helpers, caps, measured influences, leaks).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.tets import CHUNK, keep_top, segment_distance

OP = "weights"

SCHEMA = "aistudio.body-weights/1"
SKELETON_SCHEMA = "aistudio.body-skeleton/1"
BODY_GLB, WEIGHTS_JSON = "body.glb", "weights.json"
LEAK = 0.02  # a finger bone's weight on another finger's vertex above this is a leak
PRUNE = 1e-3  # weights below this are dropped before renormalising
MAX_CAP = 16  # four JOINTS/WEIGHTS sets
ROOT_T = 0.5  # the share of a finger's first bone that is knuckle and web, not finger
LEAF_MM = 20.0
VOLUME_SHARE = 0.5  # a volume helper's ball radius as a share of the skin's distance at its joint centre
TWISTS = (("upperarm", ("glenohumeral",)), ("forearm", ("radioulnar", "humeroulnar")), ("thigh", ("hip",)))
VOLUMES = (("elbow", "humeroulnar"), ("knee", "knee"), ("wrist", "wrist"))
FACE_ROOTS = ("atlanto_occipital",)
FINGER = re.compile(r"(cmc|mcp|pip|dip|ip)(\d)")
U16, ARRAY_BUFFER = 5123, 34962
STEPS = 5


@dataclass
class Handle:
    """One skin joint's handle: id (the GLB joint name), parent handle (-1 root), kind (group | twist | volume), the joint (or
    root bone) it follows, head and tail (mm, world; a volume helper's are equal), its bind frame (4×4 mm), the finger it
    belongs to (side + digit, e.g. "L2") and whether it is in the face region."""
    id: str
    parent: int
    kind: str
    of: str
    head: np.ndarray
    tail: np.ndarray
    frame: np.ndarray
    finger: str | None = None
    face: bool = False


# ---------------------------------------------------------------------------------------------------------------- handles


def clip_out(head: np.ndarray, tail: np.ndarray, centre: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """The segment head→tail with an end that lies inside the ball (centre, radius) moved along it to the ball's surface. A
    segment with both ends inside, or neither, is returned as it is."""
    head, tail = np.asarray(head, np.float64), np.asarray(tail, np.float64)
    d = tail - head
    a = float(d @ d)
    head_in = float(np.linalg.norm(head - centre)) < radius
    tail_in = float(np.linalg.norm(tail - centre)) < radius
    if a <= 1e-18 or head_in == tail_in:
        return head, tail
    b = 2.0 * float(d @ (head - centre))
    c = float((head - centre) @ (head - centre)) - radius * radius
    root = math.sqrt(max(b * b - 4 * a * c, 0.0))
    if head_in:
        return head + ((-b + root) / (2 * a)) * d, tail
    return head, head + ((-b - root) / (2 * a)) * d


def finger_of(base: str, side: str | None) -> str | None:
    """The finger a deform joint belongs to ("L2": left index), None for any other joint."""
    m = FINGER.fullmatch(base)
    return None if m is None else f"{side or ''}{m.group(2)}"


def handles_of(skeleton: dict[str, Any], deform: Any, sides: list[str | None], V_mm: np.ndarray) -> list[Handle]:
    """The handles of a deform skeleton (anatomy.plan.rig.Deform) from skeleton.json, with the twist and volume helpers."""
    from scipy.spatial import cKDTree

    bones = skeleton.get("bones") or {}
    joints = skeleton.get("joints") or {}
    missing = [b for b in deform.bones if b not in bones or not bones[b].get("frame")]
    if missing:
        raise ValueError(f"skeleton.json has no frame for the bones {', '.join(missing[:5])}.")
    frames = np.stack([np.asarray(bones[b]["frame"], np.float64).reshape(4, 4) for b in deform.bones])
    heads = frames[:, :3, 3]
    landmarks: dict[str, list[np.ndarray]] = {}
    for key, point in (skeleton.get("landmarks") or {}).items():
        landmarks.setdefault(str(key).split(".", 1)[0], []).append(np.asarray(point, np.float64).reshape(3))
    out: list[Handle] = []
    kids = deform.children()
    for j, gid in enumerate(deform.ids):
        if kids[j]:
            tail = heads[kids[j]].mean(axis=0)
        else:
            points = [p for b in (deform.members[j] if deform.members else [deform.bones[j]]) for p in landmarks.get(b, [])]
            centre = np.mean(points, axis=0) if points else None
            tail = centre if centre is not None and float(np.linalg.norm(centre - heads[j])) > 2.0 else heads[j] - LEAF_MM * frames[j, :3, 1]
        out.append(Handle(gid, deform.parents[j], "group", gid, heads[j].copy(), np.asarray(tail, np.float64), frames[j],
                          finger_of(deform.bases[j], sides[j])))
    face = set()
    for j, base in enumerate(deform.bases):
        if base in FACE_ROOTS or deform.parents[j] in face:
            face.add(j)
    for j in face:
        out[j].face = True

    groups = len(out)
    for name, bases in TWISTS:
        for base in bases:
            picked = [j for j in range(groups) if deform.bases[j] == base]
            if not picked:
                continue
            for j in picked:
                g = out[j]
                mid = (g.head + g.tail) / 2
                frame = g.frame.copy()
                frame[:3, 3] = mid
                out.append(Handle(f"twist_{name}" + (f"_{sides[j]}" if sides[j] else ""), j, "twist", g.id, mid, g.tail.copy(), frame))
                g.tail = mid
            break

    tree = cKDTree(np.asarray(V_mm, np.float64))
    for name, base in VOLUMES:
        for j in range(groups):
            joint = joints.get(deform.ids[j]) or {}
            if deform.bases[j] != base or joint.get("center") is None:
                continue
            centre = np.asarray(joint["center"], np.float64).reshape(3)
            radius = VOLUME_SHARE * float(tree.query(centre)[0])
            for h in out:
                if h.kind != "volume":
                    h.head, h.tail = clip_out(h.head, h.tail, centre, radius)
            frame = np.asarray(joint["frame"], np.float64).reshape(4, 4) if joint.get("frame") else out[j].frame.copy()
            frame = frame.copy()
            frame[:3, 3] = centre
            parent = deform.parents[j] if deform.parents[j] >= 0 else j
            out.append(Handle(f"volume_{name}" + (f"_{sides[j]}" if sides[j] else ""), parent, "volume", deform.ids[j],
                              centre, centre.copy(), frame))
    return out


# ---------------------------------------------------------------------------------------------------------------- solve


def solve(V_mm: np.ndarray, F: np.ndarray, handles: list[Handle], tets: int) -> np.ndarray:
    """Dense bounded biharmonic weights (n, handles) on the body's tet cage, each handle's segment its boundary condition."""
    from anatomy.plan import rig

    deform = rig.Deform(ids=[h.id for h in handles], bases=[h.of for h in handles], bones=[h.of for h in handles],
                        parents=[h.parent for h in handles])
    heads = np.stack([h.head for h in handles])
    tails = np.stack([h.tail for h in handles])
    W = rig.bbw_weights(np.asarray(V_mm, np.float64), np.asarray(F, np.int64), deform, heads, tails, int(tets))
    if not np.isfinite(W).all() or (W.sum(axis=1) <= 0).any():
        raise RuntimeError("The bounded biharmonic solve left vertices without weight.")
    return W


def nearest_handles(V_mm: np.ndarray, handles: list[Handle]) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex its nearest handle and where along that handle's segment (0 head, 1 tail) its nearest point lies."""
    V = np.asarray(V_mm, np.float64)
    heads = np.stack([h.head for h in handles])
    tails = np.stack([h.tail for h in handles])
    near = np.empty(len(V), np.int64)
    for start in range(0, len(V), CHUNK):
        near[start:start + CHUNK] = segment_distance(V[start:start + CHUNK], heads, tails).argmin(axis=1)
    axis = tails[near] - heads[near]
    t = np.einsum("ij,ij->i", V - heads[near], axis) / np.maximum(np.einsum("ij,ij->i", axis, axis), 1e-30)
    return near, np.clip(t, 0.0, 1.0)


def cap_weights(W: np.ndarray, face: np.ndarray, body_cap: int, face_cap: int) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex the strongest `body_cap` (`face_cap` where `face`) weights, sorted down, those under PRUNE dropped, rows
    renormalised: joints (n, width) int64 and weights (n, width) float64, zero-padded; width is the larger cap in use."""
    W = np.asarray(W, np.float64)
    face = np.asarray(face, bool)
    width = face_cap if face.any() else body_cap
    joints = np.zeros((len(W), width), np.int64)
    weights = np.zeros((len(W), width))
    for mask, slots in ((~face, body_cap), (face, face_cap)):
        if not mask.any():
            continue
        j, w = keep_top(W[mask], slots)
        w = w.astype(np.float64)
        w[w < PRUNE] = 0.0
        w /= w.sum(axis=1, keepdims=True)
        j = j.astype(np.int64)
        j[w == 0] = 0
        joints[mask, :slots] = j
        weights[mask, :slots] = w
    return joints, weights


def finger_leaks(joints: np.ndarray, weights: np.ndarray, near: np.ndarray, t: np.ndarray, handles: list[Handle],
                 limit: float = LEAK) -> tuple[list[dict[str, Any]], int]:
    """The finger bones whose weight on another finger's vertices exceeds `limit` ({bone, share} with the largest such weight,
    worst first) and the count of vertices on fingers."""
    fingers = np.array([h.finger or "" for h in handles])
    root = np.array([bool(h.finger) and (h.parent < 0 or handles[h.parent].finger != h.finger) for h in handles])
    own = fingers[near]
    on = (own != "") & (~root[near] | (t >= ROOT_T))
    share = np.zeros(len(handles))
    for k in range(joints.shape[1]):
        j, w = joints[:, k], weights[:, k]
        m = on & (w > 0) & (fingers[j] != "") & (fingers[j] != own)
        np.maximum.at(share, j[m], w[m])
    leaks = [{"bone": handles[i].id, "share": float(share[i])} for i in np.argsort(-share, kind="stable") if share[i] > limit]
    return leaks, int(on.sum())


# ---------------------------------------------------------------------------------------------------------------- GLB


@dataclass
class Body:
    gltf: Any
    blob: bytes
    node: int
    V: np.ndarray  # world, metres, the GLB's vertex order
    F: np.ndarray
    world: np.ndarray  # the mesh node's world matrix
    blocks: list[tuple[int, int, int]]  # (POSITION accessor, first vertex, count)
    primitives: list[tuple[int, int]]  # (primitive index, block index)


def read_body(path: str | Path) -> Body:
    """The first mesh node of a GLB: its triangle primitives' vertices concatenated in order (a POSITION accessor shared by
    several primitives counts once), in world space, and its triangles."""
    from anatomy.gltf_rig import TRIANGLES, accessor, load_gltf, world_matrices

    gltf, blob = load_gltf(path)
    node = next((i for i, n in enumerate(gltf.nodes) if n.mesh is not None), None)
    if node is None:
        raise ValueError(f"{Path(path).name} has no mesh.")
    if gltf.nodes[node].skin is not None:
        raise ValueError(f"{Path(path).name} is already skinned; give the topology's body.glb.")
    world = world_matrices(gltf)[node]
    blocks: list[tuple[int, int, int]] = []
    primitives: list[tuple[int, int]] = []
    positions, faces = [], []
    for p, primitive in enumerate(gltf.meshes[gltf.nodes[node].mesh].primitives):
        attrs = primitive.attributes
        if attrs.POSITION is None:
            continue
        block = next((b for b, (acc, _, _) in enumerate(blocks) if acc == attrs.POSITION), None)
        if block is None:
            v = accessor(gltf, blob, attrs.POSITION)
            block = len(blocks)
            blocks.append((attrs.POSITION, sum(c for _, _, c in blocks), len(v)))
            positions.append(v)
        primitives.append((p, block))
        if (primitive.mode if primitive.mode is not None else TRIANGLES) != TRIANGLES:
            continue
        count = blocks[block][2]
        index = accessor(gltf, blob, primitive.indices).reshape(-1) if primitive.indices is not None else np.arange(count)
        faces.append(index.reshape(-1, 3).astype(np.int64) + blocks[block][1])
    if not positions or not faces:
        raise ValueError(f"{Path(path).name}'s mesh has no triangles.")
    V = np.concatenate(positions)
    V = V @ world[:3, :3].T + world[:3, 3]
    return Body(gltf, blob, node, V, np.concatenate(faces), world, blocks, primitives)


def _rigid(frame: np.ndarray) -> np.ndarray:
    """The frame (4×4, metres) with its rotation made orthonormal and proper (a mirrored frame flips its X axis)."""
    u, _, vt = np.linalg.svd(frame[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = frame[:3, 3]
    return out


def _add_joints(out: Any, values: np.ndarray) -> int:
    """A u16 VEC4 accessor appended to the GLB buffer (glTF JOINTS_k)."""
    from pygltflib import Accessor, BufferView

    data = np.ascontiguousarray(values, "<u2")
    out.data += b"\0" * (-len(out.data) % 4)
    offset = len(out.data)
    out.data += data.tobytes()
    out.gltf.bufferViews.append(BufferView(buffer=0, byteOffset=offset, byteLength=data.nbytes, target=ARRAY_BUFFER))
    out.gltf.accessors.append(Accessor(bufferView=len(out.gltf.bufferViews) - 1, componentType=U16, count=int(len(data)), type="VEC4"))
    return len(out.gltf.accessors) - 1


def write_skinned(path: str | Path, body: Body, handles: list[Handle], joints: np.ndarray, weights: np.ndarray,
                  extras: dict[str, Any]) -> dict[str, Any]:
    """Writes the body with a skin of the handles: joint nodes at their bind frames (mm → metres), inverse bind matrices that
    map the mesh's own space to each joint, JOINTS_k/WEIGHTS_k per vertex block, `extras` under the scene's `aistudioRig`."""
    from pygltflib import Attributes, Node, Scene, Skin

    from anatomy.gltf_rig import _Appender, _with_extras, matrix_to_quaternion, node_matrix

    gltf = body.gltf
    out = _Appender(gltf, body.blob)
    sets = max(1, math.ceil(joints.shape[1] / 4))
    J = np.zeros((len(joints), 4 * sets), np.int64)
    W = np.zeros((len(joints), 4 * sets))
    J[:, :joints.shape[1]] = joints
    W[:, :weights.shape[1]] = weights
    per_block = []
    for _, first, count in body.blocks:
        ids = {}
        for k in range(sets):
            ids[f"JOINTS_{k}"] = _add_joints(out, J[first:first + count, 4 * k:4 * k + 4])
            ids[f"WEIGHTS_{k}"] = out.add(W[first:first + count, 4 * k:4 * k + 4], "VEC4", ARRAY_BUFFER)
        per_block.append(ids)
    mesh = gltf.meshes[gltf.nodes[body.node].mesh]
    for p, block in body.primitives:
        attrs = mesh.primitives[p].attributes
        if not isinstance(attrs, Attributes):
            attrs = Attributes(**dict(attrs))
            mesh.primitives[p].attributes = attrs
        for name, index in per_block[block].items():
            setattr(attrs, name, index)

    first_node = len(gltf.nodes)
    world: list[np.ndarray] = []
    for i, h in enumerate(handles):
        bind = h.frame.astype(np.float64).copy()
        bind[:3, 3] /= 1000.0  # the joint's own origin (a clipped handle's head moved, its joint did not)
        bind = _rigid(bind)
        local = bind if h.parent < 0 else np.linalg.inv(world[h.parent]) @ bind
        q = matrix_to_quaternion(local[:3, :3])
        world.append((np.eye(4) if h.parent < 0 else world[h.parent]) @ node_matrix(local[:3, 3], q, np.ones(3)))
        gltf.nodes.append(Node(name=h.id, translation=[float(x) for x in local[:3, 3]], rotation=[float(x) for x in q], children=[]))
    for i, h in enumerate(handles):
        if h.parent >= 0:
            gltf.nodes[first_node + h.parent].children.append(first_node + i)
    ibm = np.stack([np.linalg.inv(m) @ body.world for m in world])
    roots = [first_node + i for i, h in enumerate(handles) if h.parent < 0]
    gltf.skins.append(Skin(name="body", joints=list(range(first_node, first_node + len(handles))), skeleton=roots[0],
                           inverseBindMatrices=out.add(ibm.transpose(0, 2, 1).reshape(len(handles), 16), "MAT4")))
    gltf.nodes[body.node].skin = len(gltf.skins) - 1
    if not gltf.scenes:
        gltf.scenes.append(Scene(nodes=[body.node]))
        gltf.scene = 0
    gltf.scenes[gltf.scene or 0].nodes = list(gltf.scenes[gltf.scene or 0].nodes or []) + roots
    out.finish()
    data = b"".join(gltf.save_to_bytes())
    Path(path).write_bytes(_with_extras(data, gltf.scene or 0, {"aistudioRig": extras}))
    return {"joints": len(handles), "sets": sets}


# ---------------------------------------------------------------------------------------------------------------- op


def _caps(params: dict[str, Any]) -> tuple[int, int]:
    caps = params.get("maxInfluences")
    if not isinstance(caps, dict):
        raise ValueError("The weights params need maxInfluences: { body, face }.")
    body, face = caps.get("body"), caps.get("face")
    if not isinstance(body, int) or not isinstance(face, int) or not 1 <= body <= face <= MAX_CAP:
        raise ValueError(f"maxInfluences needs whole numbers with 1 ≤ body ≤ face ≤ {MAX_CAP}.")
    return body, face


def _step(job: Job, feed: Feed, name: str, label: str, done: int) -> None:
    feed.step(name, label, done, STEPS)
    job.progress(name, done, STEPS)


def run(job: Job) -> dict[str, Any]:
    from anatomy.plan import rig
    from anatomy.plan.schema import load_plan

    started = time.monotonic()
    params = job.params or {}
    body_name, skeleton_name = params.get("body"), params.get("skeleton")
    if not isinstance(body_name, str) or not isinstance(skeleton_name, str):
        raise ValueError("The weights params need body and skeleton, the uploaded files' names.")
    body_cap, face_cap = _caps(params)
    feed = Feed(job)

    _step(job, feed, "read", "Reading the body and the skeleton", 0)
    skeleton = json.loads(job.input(skeleton_name).read_text())
    if skeleton.get("schema") != SKELETON_SCHEMA:
        raise ValueError(f"{skeleton_name} is not a {SKELETON_SCHEMA} file.")
    plan = load_plan(skeleton.get("plan") or "human")
    deform = rig.deform_skeleton(plan)
    sides = [plan.joints[i].get("side") if i in plan.joints else None for i in deform.ids]
    body = read_body(job.input(body_name))
    V_mm = body.V * 1000.0
    handles = handles_of(skeleton, deform, sides, V_mm)
    helpers = [h for h in handles if h.kind != "group"]
    feed.log(f"{body_name}: {len(body.V)} vertices, {len(body.F)} triangles; {len(handles) - len(helpers)} deform joints, "
             f"{len(helpers)} helpers ({', '.join(h.id for h in helpers) or 'none'})")

    _step(job, feed, "solve", "Tet mesh and bounded biharmonic solve", 1)
    moment = time.monotonic()
    W = solve(V_mm, body.F, handles, int(rig.record(plan).get("tets", rig.TETS)))
    feed.log(f"bounded biharmonic weights for {len(handles)} handles, {time.monotonic() - moment:.1f} s")

    _step(job, feed, "caps", "Keeping the strongest influences", 2)
    near, t = nearest_handles(V_mm, handles)
    face = np.array([h.face for h in handles])[near]
    joints, weights = cap_weights(W, face, body_cap, face_cap)
    used = (weights > 0).sum(axis=1)
    most = {"body": int(used[~face].max()) if (~face).any() else 0, "face": int(used[face].max()) if face.any() else 0}
    partition = float(np.abs(weights.sum(axis=1) - 1).max())
    feed.log(f"influences: at most {most['body']} on the body (cap {body_cap}), {most['face']} on the face (cap {face_cap}, "
             f"{int(face.sum())} vertices)")

    _step(job, feed, "leaks", "Finger leak test", 3)
    leaks, on_fingers = finger_leaks(joints, weights, near, t, handles)
    feed.log(f"finger leaks above {LEAK}: {len(leaks)} over {on_fingers} finger vertices"
             + (f" (worst {leaks[0]['bone']} {leaks[0]['share']:.3f})" if leaks else ""))
    feed.measured([{"id": "weights.bones", "on": None, "value": len(handles)},
                   {"id": "weights.influences", "on": "body", "value": most["body"]},
                   {"id": "weights.influences", "on": "face", "value": most["face"]},
                   {"id": "weights.partition", "on": None, "value": partition},
                   {"id": "weights.leaks", "on": None, "value": len(leaks)}]
                  + [{"id": "weights.leak", "on": leak["bone"], "value": leak["share"]} for leak in leaks])

    _step(job, feed, "write", "Writing the skinned body", 4)
    described = [{"id": h.id, "parent": handles[h.parent].id if h.parent >= 0 else None, "kind": h.kind, "of": h.of,
                  "head": (h.head / 1000).tolist(), "tail": (h.tail / 1000).tolist(), "finger": h.finger, "face": h.face}
                 for h in handles]
    caps = {"body": body_cap, "face": face_cap}
    write_skinned(job.output(BODY_GLB), body, handles, joints, weights,
                  {"helpers": [d for d in described if d["kind"] != "group"], "caps": caps})
    job.output(WEIGHTS_JSON).write_text(json.dumps({
        "schema": SCHEMA, "units": "metres, body.glb's frame", "plan": plan.name, "bones": described,
        "helpers": [h.id for h in helpers], "caps": caps, "maxInfluences": most, "faceVertices": int(face.sum()),
        "partitionError": partition, "leakLimit": LEAK, "fingerVertices": on_fingers, "leaks": leaks,
    }, indent=1))
    _step(job, feed, "done", "Skinned", STEPS)
    feed.flush()
    return {"bones": len(handles), "leaks": leaks, "seconds": time.monotonic() - started}
