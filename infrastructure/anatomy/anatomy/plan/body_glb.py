"""The skinned body GLB of a body plan (docs/design.md §6 step 12, spec/geometry.md §8), written with pygltflib.

One skinned mesh in metres, Y-up: one primitive per UDIM tile (material `skin.<tile>`, all sharing one vertex buffer), the
vertices split only where a corner's UV differs; POSITION, NORMAL (area weighted), TEXCOORD_0 (glTF UDIM: u + tile − 1001),
JOINTS_0 (u16) and WEIGHTS_0 (≤ 4, rows summing to 1). The skin's joints are nodes named by joint id, parented as the deform
skeleton, placed at their bind frames, with inverse bind matrices. The scene's `extras.aistudioBody` holds the plan, sex, dials
and the joint limits per DOF ({joint: {dof: [lo, hi]}}), written as plain JSON (anatomy/gltf_rig.py `_with_extras`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from anatomy.gltf_rig import _with_extras, matrix_to_quaternion

FLOAT, U16, U32 = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
FIRST_TILE = 1001


def _arr(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def write_body_glb(path: str | Path, V_mm, faces, uv, tiles, joints: list[str], parents, bind, weights, joint_indices,
                   extras: dict[str, Any]) -> dict[str, Any]:
    """Writes the GLB. `V_mm` (n, 3), `faces` (m, 3), `uv` (m, 3, 2) per corner, `tiles` (m,), `joints` names, `parents`
    (j,) (-1 root), `bind` (j, 4, 4) world mm, `weights` / `joint_indices` (n, ≤ 4). Returns counts."""
    from pygltflib import (GLTF2, Accessor, Asset, Attributes, Buffer, BufferView, Material, Mesh, Node,
                           PbrMetallicRoughness, Primitive, Scene, Skin)

    V = _arr(V_mm).astype(np.float64) / 1000.0
    faces = _arr(faces).astype(np.int64)
    uv = _arr(uv).astype(np.float64).reshape(len(faces), 3, 2)
    tiles = _arr(tiles).astype(np.int64).reshape(-1)
    parents = [int(p) for p in _arr(parents).reshape(-1)]
    bind = _arr(bind).astype(np.float64).copy()
    bind[:, :3, 3] /= 1000.0
    W = _arr(weights).astype(np.float64)
    JI = _arr(joint_indices).astype(np.int64)
    if len(joints) != len(parents) or len(bind) != len(joints):
        raise ValueError("joints, parents and bind need one entry per joint.")
    if W.shape != JI.shape or W.shape[0] != len(V) or W.shape[1] > 4:
        raise ValueError("weights and joint_indices are (vertices, ≤ 4).")
    if JI.min() < 0 or JI.max() >= len(joints):
        raise ValueError("A joint index points at no joint.")
    local_u = uv[..., 0] - (tiles - FIRST_TILE)[:, None]
    if local_u.min() < -1e-4 or local_u.max() > 1 + 1e-4:
        raise ValueError("Every corner's u must lie inside its face's tile.")
    W = np.pad(W, ((0, 0), (0, 4 - W.shape[1])))
    JI = np.pad(JI, ((0, 0), (0, 4 - JI.shape[1])))
    W = np.clip(W, 0.0, None)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-30)
    JI[W == 0] = 0

    # Normals per welded vertex, then vertices split where the corners' UVs differ.
    a, b, c = V[faces[:, 0]], V[faces[:, 1]], V[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, faces[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    corner_v = faces.reshape(-1)
    q = np.round(uv.reshape(-1, 2) * (1 << 20)).astype(np.int64)
    key = np.stack([corner_v, q[:, 0], q[:, 1]], 1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    src = corner_v[first]
    out_faces = inverse.reshape(-1, 3)
    pos = V[src].astype("<f4")
    nrm = N[src].astype("<f4")
    tex = uv.reshape(-1, 2)[first].astype("<f4")
    jnt = JI[src].astype("<u2")
    wts = W[src].astype("<f4")

    gltf = GLTF2(asset=Asset(version="2.0", generator="aistudio anatomy body_glb"))
    blob = bytearray()

    def add(values: np.ndarray, kind: str, component: int, target: int | None, bounds: bool = False) -> int:
        nonlocal blob
        blob += b"\0" * (-len(blob) % 4)
        data = np.ascontiguousarray(values)
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=target))
        blob += data.tobytes()
        flat = data.reshape(len(data), -1)
        acc = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=component, count=int(len(data)), type=kind)
        if bounds:
            acc.min = [float(x) for x in flat.min(axis=0)]
            acc.max = [float(x) for x in flat.max(axis=0)]
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    attrs = Attributes(POSITION=add(pos, "VEC3", FLOAT, ARRAY_BUFFER, bounds=True), NORMAL=add(nrm, "VEC3", FLOAT, ARRAY_BUFFER),
                       TEXCOORD_0=add(tex, "VEC2", FLOAT, ARRAY_BUFFER), JOINTS_0=add(jnt, "VEC4", U16, ARRAY_BUFFER),
                       WEIGHTS_0=add(wts, "VEC4", FLOAT, ARRAY_BUFFER))
    primitives = []
    present = sorted(set(tiles.tolist()))
    for tile in present:
        idx = out_faces[tiles == tile].reshape(-1).astype("<u4")
        gltf.materials.append(Material(name=f"skin.{tile}", extras={"udim": int(tile)},
                                       pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=[0.8, 0.8, 0.8, 1.0],
                                                                                 metallicFactor=0.0, roughnessFactor=0.6)))
        primitives.append(Primitive(attributes=attrs, indices=add(idx, "SCALAR", U32, ELEMENT_ARRAY_BUFFER),
                                    material=len(gltf.materials) - 1, mode=4))
    gltf.meshes.append(Mesh(name="body", primitives=primitives))

    roots = [i for i, p in enumerate(parents) if p < 0]
    if len(roots) != 1:
        raise ValueError("The skeleton needs exactly one root joint.")
    for i, name in enumerate(joints):
        p = parents[i]
        local = bind[i] if p < 0 else np.linalg.inv(bind[p]) @ bind[i]
        gltf.nodes.append(Node(name=str(name), translation=[float(x) for x in local[:3, 3]],
                               rotation=[float(x) for x in matrix_to_quaternion(local[:3, :3])]))
    for i, p in enumerate(parents):
        if p >= 0:
            gltf.nodes[p].children.append(i)
    ibm = np.linalg.inv(bind).transpose(0, 2, 1).reshape(len(joints), 16).astype("<f4")  # glTF matrices are column-major
    gltf.skins.append(Skin(name="body", joints=list(range(len(joints))), skeleton=roots[0],
                           inverseBindMatrices=add(ibm, "MAT4", FLOAT, None)))
    gltf.nodes.append(Node(name="body", mesh=0, skin=0))
    gltf.scenes.append(Scene(nodes=[roots[0], len(gltf.nodes) - 1]))
    gltf.scene = 0
    blob += b"\0" * (-len(blob) % 4)
    gltf.buffers.append(Buffer(byteLength=len(blob)))
    gltf.set_binary_blob(bytes(blob))
    data = b"".join(gltf.save_to_bytes())
    Path(path).write_bytes(_with_extras(data, 0, {"aistudioBody": extras}))
    return {"vertices": int(len(pos)), "triangles": int(len(out_faces)), "joints": len(joints), "tiles": present}


def body_extras(body: Any, deform: Any) -> dict[str, Any]:
    """`aistudioBody`: plan, sex, dials and the joint limits of a body."""
    from .canonical import _plain
    from .rig import joint_limits

    return {"plan": body.plan.name, "sex": body.res.sex, "dials": _plain(dict(body.res.dials or {})),
            "limits": joint_limits(body.plan, body.res, deform)}


def export(path: str | Path, canon: Any, body: Any, V_mm=None) -> dict[str, Any]:
    """A body as its GLB on the canonical topology: `V_mm` (the conformed vertices; the canonical mesh's own when None),
    bound at the body's group frames."""
    from .rig import bind_frames

    V = canon.vertices if V_mm is None else V_mm
    bind = bind_frames(canon.deform, body.skel)
    return write_body_glb(path, V, canon.faces, canon.uv, canon.tiles, canon.deform.ids, canon.deform.parents, bind,
                          canon.weights, canon.joints, body_extras(body, canon.deform))
