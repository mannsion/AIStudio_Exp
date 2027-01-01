"""A rigged, textured GLB as plain arrays and back (pygltflib), for the ops that read a skinned body and hand it on.

`read_rig` takes the first node that has both a mesh and a skin: its triangle primitives' vertices concatenated in order (a
POSITION accessor shared by several primitives counts once; this is "the GLB's vertex order" every per-vertex output follows),
their normals, first UVs, triangles, skin influences (JOINTS_0/WEIGHTS_0 … JOINTS_2/WEIGHTS_2 merged into up to 12 per vertex,
indexing the skin's joints), the skin's joints (node names, parent joint, rest local TRS, inverse bind matrices, bind positions)
and the images as raw bytes. Vertices are in the mesh's bind space, which the inverse bind matrices also map into, so joint
bind positions (the inverse bind matrices' translations) and vertices share one frame.

`write_rig` writes the same file back untouched (mesh, materials, textures, skeleton) plus what an op adds: float SCALAR vertex
attributes named `_NAME` (glTF's application-specific attributes; Three.js reads `_SOFTNESS` as `geometry.attributes._softness`),
JSON under the scene's `extras` (Three.js: `gltf.scene.userData`), and animations: per animation one time track and channels of
`translation`, `rotation` (quaternions x, y, z, w) or `scale` on joint nodes, LINEAR. An animated node given as a matrix is
rewritten as its TRS (glTF animates TRS only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
FLOAT = 5126
ARRAY_BUFFER = 34962
TRIANGLES = 4
PATHS = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3"}
SLOTS = 12  # influences per vertex read: three JOINTS/WEIGHTS sets (the weights op gives the face 12)


@dataclass
class Rig:
    """A skinned mesh as arrays. Per vertex: positions (n, 3) f64, normals (n, 3) or None, uvs (n, 2) or None, joints (n, 8)
    i64 and weights (n, 8) f64 (unused slots 0). faces (m, 3) i64. Per joint (the skin's joint order): names, parents (index
    or -1), rest local translation (j, 3), rotation (j, 4, x y z w), scale (j, 3), inverse bind matrices (j, 4, 4) row-major,
    bind positions (j, 3). images: (mimeType, bytes) per image. `gltf` and `blob` are the file itself, kept for writing back."""
    positions: np.ndarray
    normals: np.ndarray | None
    uvs: np.ndarray | None
    faces: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    names: list[str]
    parents: np.ndarray
    nodes: list[int]
    translation: np.ndarray
    rotation: np.ndarray
    scale: np.ndarray
    inverse_bind: np.ndarray
    bind: np.ndarray
    images: list[tuple[str | None, bytes]]
    attributes: dict[str, np.ndarray] = field(default_factory=dict)
    animations: list[str] = field(default_factory=list)
    gltf: Any = None
    blob: bytes = b""
    blocks: list[tuple[int, int, int]] = field(default_factory=list)  # (POSITION accessor, first vertex, count)
    primitives: list[tuple[int, int]] = field(default_factory=list)  # (primitive index, block index) of the mesh

    @property
    def vertex_count(self) -> int:
        return int(len(self.positions))


def accessor(gltf: Any, blob: bytes, index: int) -> np.ndarray:
    """An accessor's values (count, width) as float64 (normalized integers scaled to [0, 1] or [-1, 1]) or int64; a MAT4
    accessor comes back as (count, 4, 4) row-major."""
    a = gltf.accessors[index]
    if a.sparse is not None and getattr(a.sparse, "count", 0):
        raise ValueError("Sparse accessors are not supported.")
    dtype = np.dtype(COMPONENTS[a.componentType]).newbyteorder("<")
    width = WIDTHS[a.type]
    if a.bufferView is None:
        out = np.zeros((a.count, width), dtype)
    else:
        view = gltf.bufferViews[a.bufferView]
        if view.buffer != 0 or gltf.buffers[0].uri is not None:
            raise ValueError("Only a GLB's own binary buffer is supported.")
        start = (view.byteOffset or 0) + (a.byteOffset or 0)
        stride = view.byteStride or dtype.itemsize * width
        out = np.ndarray((a.count, width), dtype, buffer=blob, offset=start, strides=(stride, dtype.itemsize)).copy()
    if a.componentType == FLOAT:
        values = out.astype(np.float64)
    elif a.normalized:
        values = np.maximum(out.astype(np.float64) / float(np.iinfo(dtype).max), -1.0)
    else:
        values = out.astype(np.int64)
    if a.type == "MAT4":
        return values.reshape(-1, 4, 4).transpose(0, 2, 1)  # glTF matrices are column-major
    return values


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) given x, y, z, w."""
    q = np.asarray(q, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-30)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_quaternion(m: np.ndarray) -> np.ndarray:
    """The unit quaternion (x, y, z, w, w ≥ 0) of a rotation matrix (3, 3)."""
    m = np.asarray(m, np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a ⊗ b for quaternions (..., 4) in x, y, z, w (b applied first)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Quaternions (k, 4) x, y, z, w turning `angle` (k,) radians about the unit `axis` (3,)."""
    axis = np.asarray(axis, np.float64)
    axis = axis / np.maximum(np.linalg.norm(axis), 1e-30)
    half = np.asarray(angle, np.float64).reshape(-1) / 2
    return np.concatenate([np.sin(half)[:, None] * axis[None], np.cos(half)[:, None]], axis=1)


def node_trs(node: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A node's rest translation, rotation (x, y, z, w) and scale, decomposing its matrix when it has one."""
    if node.matrix is not None:
        m = np.asarray(node.matrix, np.float64).reshape(4, 4).T
        scale = np.linalg.norm(m[:3, :3], axis=0)
        rotation = m[:3, :3] / np.maximum(scale, 1e-30)[None]
        if np.linalg.det(rotation) < 0:
            scale[0] *= -1
            rotation[:, 0] *= -1
        return m[:3, 3].copy(), matrix_to_quaternion(rotation), scale
    t = np.asarray(node.translation if node.translation is not None else [0, 0, 0], np.float64)
    r = np.asarray(node.rotation if node.rotation is not None else [0, 0, 0, 1], np.float64)
    s = np.asarray(node.scale if node.scale is not None else [1, 1, 1], np.float64)
    return t, r, s


def node_matrix(translation: np.ndarray, rotation: np.ndarray, scale: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quaternion_to_matrix(rotation) * np.asarray(scale, np.float64)[None]
    m[:3, 3] = translation
    return m


def node_parents(gltf: Any) -> np.ndarray:
    parents = np.full(len(gltf.nodes), -1, np.int64)
    for index, node in enumerate(gltf.nodes):
        for child in node.children or []:
            parents[child] = index
    return parents


def world_matrices(gltf: Any) -> np.ndarray:
    """Every node's rest world matrix (nodes, 4, 4)."""
    parents = node_parents(gltf)
    local = np.stack([node_matrix(*node_trs(n)) for n in gltf.nodes]) if gltf.nodes else np.zeros((0, 4, 4))
    world: list[np.ndarray | None] = [None] * len(gltf.nodes)

    def resolve(i: int, depth: int = 0) -> np.ndarray:
        if world[i] is None:
            if depth > len(gltf.nodes):
                raise ValueError("The node tree has a cycle.")
            p = parents[i]
            world[i] = local[i] if p < 0 else resolve(int(p), depth + 1) @ local[i]
        return world[i]

    return np.stack([resolve(i) for i in range(len(gltf.nodes))]) if gltf.nodes else local


def load_gltf(path: str | Path) -> tuple[Any, bytes]:
    from pygltflib import GLTF2

    data = Path(path).read_bytes()
    gltf = GLTF2.load_from_bytes(data)
    return gltf, bytes(gltf.binary_blob() or b"")


def read_rig(path: str | Path) -> Rig:
    gltf, blob = load_gltf(path)
    node_index = next((i for i, n in enumerate(gltf.nodes) if n.mesh is not None and n.skin is not None), None)
    if node_index is None:
        raise ValueError(f"{Path(path).name} has no skinned mesh.")
    node = gltf.nodes[node_index]
    mesh = gltf.meshes[node.mesh]
    skin = gltf.skins[node.skin]

    blocks: list[tuple[int, int, int]] = []
    primitives: list[tuple[int, int]] = []
    positions, normals, uvs, joints, weights, faces = [], [], [], [], [], []
    have_normals = have_uvs = True
    custom: dict[str, list[np.ndarray]] = {}
    for p, primitive in enumerate(mesh.primitives):
        attrs = primitive.attributes
        if attrs.POSITION is None:
            continue
        block = next((b for b, (acc, _, _) in enumerate(blocks) if acc == attrs.POSITION), None)
        if block is None:
            v = accessor(gltf, blob, attrs.POSITION)
            block = len(blocks)
            blocks.append((attrs.POSITION, sum(c for _, _, c in blocks), len(v)))
            positions.append(v)
            normal = getattr(attrs, "NORMAL", None)
            uv = getattr(attrs, "TEXCOORD_0", None)
            have_normals &= normal is not None
            have_uvs &= uv is not None
            if normal is not None:
                normals.append(accessor(gltf, blob, normal))
            if uv is not None:
                uvs.append(accessor(gltf, blob, uv))
            j = np.zeros((len(v), SLOTS), np.int64)
            w = np.zeros((len(v), SLOTS))
            for k in range(SLOTS // 4):
                ja, wa = getattr(attrs, f"JOINTS_{k}", None), getattr(attrs, f"WEIGHTS_{k}", None)
                if ja is not None and wa is not None:
                    j[:, 4 * k:4 * k + 4] = accessor(gltf, blob, ja)
                    w[:, 4 * k:4 * k + 4] = accessor(gltf, blob, wa)
            joints.append(j)
            weights.append(w)
            for name, value in vars(attrs).items():
                if name.startswith("_") and value is not None:
                    custom.setdefault(name, []).append(accessor(gltf, blob, value)[:, 0])
        primitives.append((p, block))
        if (primitive.mode if primitive.mode is not None else TRIANGLES) != TRIANGLES:
            continue
        count = blocks[block][2]
        index = accessor(gltf, blob, primitive.indices).reshape(-1) if primitive.indices is not None else np.arange(count)
        faces.append(index.reshape(-1, 3).astype(np.int64) + blocks[block][1])
    if not positions or not faces:
        raise ValueError(f"{Path(path).name}'s skinned mesh has no triangles.")

    parents_all = node_parents(gltf)
    joint_nodes = [int(j) for j in skin.joints]
    where = {n: i for i, n in enumerate(joint_nodes)}
    parents = np.array([where.get(int(parents_all[n]), -1) for n in joint_nodes], np.int64)
    trs = [node_trs(gltf.nodes[n]) for n in joint_nodes]
    if skin.inverseBindMatrices is not None:
        inverse_bind = accessor(gltf, blob, skin.inverseBindMatrices)
    else:
        inverse_bind = np.repeat(np.eye(4)[None], len(joint_nodes), axis=0)
    bind = np.linalg.inv(inverse_bind)[:, :3, 3]
    images = []
    for image in gltf.images:
        data = b""
        if image.bufferView is not None:
            view = gltf.bufferViews[image.bufferView]
            data = blob[(view.byteOffset or 0):(view.byteOffset or 0) + view.byteLength]
        images.append((image.mimeType, bytes(data)))
    attributes = {name: np.concatenate(parts) for name, parts in custom.items() if len(parts) == len(blocks)}
    return Rig(
        positions=np.concatenate(positions),
        normals=np.concatenate(normals) if have_normals and normals else None,
        uvs=np.concatenate(uvs) if have_uvs and uvs else None,
        faces=np.concatenate(faces),
        joints=np.concatenate(joints),
        weights=np.concatenate(weights),
        names=[gltf.nodes[n].name or f"joint{i}" for i, n in enumerate(joint_nodes)],
        parents=parents,
        nodes=joint_nodes,
        translation=np.stack([t for t, _, _ in trs]),
        rotation=np.stack([r for _, r, _ in trs]),
        scale=np.stack([s for _, _, s in trs]),
        inverse_bind=inverse_bind,
        bind=bind,
        images=images,
        attributes=attributes,
        animations=[a.name or f"animation{i}" for i, a in enumerate(gltf.animations)],
        gltf=gltf,
        blob=blob,
        blocks=blocks,
        primitives=[(p, b) for p, b in primitives],
    )


class _Appender:
    """Appends typed arrays to the GLB's binary buffer as new buffer views and accessors."""

    def __init__(self, gltf: Any, blob: bytes):
        self.gltf = gltf
        self.data = bytearray(blob)

    def add(self, values: np.ndarray, kind: str, target: int | None = None, bounds: bool = False) -> int:
        from pygltflib import Accessor, BufferView

        values = np.ascontiguousarray(values, "<f4")
        self.data += b"\0" * (-len(self.data) % 4)
        offset = len(self.data)
        self.data += values.tobytes()
        self.gltf.bufferViews.append(BufferView(buffer=0, byteOffset=offset, byteLength=values.nbytes, target=target))
        flat = values.reshape(len(values), -1)
        acc = Accessor(bufferView=len(self.gltf.bufferViews) - 1, componentType=FLOAT, count=int(len(values)), type=kind)
        if bounds:
            acc.min = [float(x) for x in flat.min(axis=0)]
            acc.max = [float(x) for x in flat.max(axis=0)]
        self.gltf.accessors.append(acc)
        return len(self.gltf.accessors) - 1

    def finish(self) -> None:
        from pygltflib import Buffer

        self.data += b"\0" * (-len(self.data) % 4)
        if not self.gltf.buffers:
            self.gltf.buffers.append(Buffer())
        self.gltf.buffers[0].byteLength = len(self.data)
        self.gltf.set_binary_blob(bytes(self.data))


def write_rig(path: str | Path, rig: Rig, *, attributes: dict[str, np.ndarray] | None = None,
              extras: dict[str, Any] | None = None, animations: list[dict[str, Any]] | None = None) -> None:
    """Writes `rig`'s file with float vertex attributes added (name → (n,) per vertex in the rig's vertex order, the name
    starting with `_`), `extras` merged into the scene's extras, and `animations`: { name, times (k,) seconds, channels:
    [{ joint (index into the rig's joints), path ('translation'|'rotation'|'scale'), values (k, 3|4) }] }."""
    import copy

    from pygltflib import Animation, AnimationChannel, AnimationChannelTarget, AnimationSampler, Attributes

    gltf = copy.deepcopy(rig.gltf)
    out = _Appender(gltf, rig.blob)
    node = next(n for n in gltf.nodes if n.mesh is not None and n.skin is not None)
    mesh = gltf.meshes[node.mesh]
    for name, values in (attributes or {}).items():
        if not name.startswith("_"):
            raise ValueError(f"A custom vertex attribute must start with '_', not {name!r}.")
        values = np.asarray(values, np.float64).reshape(-1)
        if len(values) != rig.vertex_count:
            raise ValueError(f"{name} needs one value per vertex ({rig.vertex_count}), not {len(values)}.")
        per_block = [out.add(values[first:first + count], "SCALAR", ARRAY_BUFFER) for _, first, count in rig.blocks]
        for p, block in rig.primitives:
            attrs = mesh.primitives[p].attributes
            if not isinstance(attrs, Attributes):
                attrs = Attributes(**dict(attrs))
                mesh.primitives[p].attributes = attrs
            setattr(attrs, name, per_block[block])
    if extras and not gltf.scenes:
        raise ValueError("The file has no scene to hold the extras.")
    for animation in animations or []:
        times = np.asarray(animation["times"], np.float64).reshape(-1)
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError(f"The animation {animation['name']!r} needs increasing times.")
        track = out.add(times, "SCALAR", bounds=True)
        built = Animation(name=animation["name"])
        for channel in animation["channels"]:
            kind = PATHS[channel["path"]]
            values = np.asarray(channel["values"], np.float64)
            if values.shape != (len(times), WIDTHS[kind]):
                raise ValueError(f"A {channel['path']} channel of {animation['name']!r} needs ({len(times)}, {WIDTHS[kind]}) values.")
            target = rig.nodes[int(channel["joint"])]
            animated = gltf.nodes[target]
            if animated.matrix is not None:
                t, r, s = node_trs(animated)
                animated.matrix = None
                animated.translation, animated.rotation, animated.scale = t.tolist(), r.tolist(), s.tolist()
            built.samplers.append(AnimationSampler(input=track, output=out.add(values, kind), interpolation="LINEAR"))
            built.channels.append(AnimationChannel(sampler=len(built.samplers) - 1,
                                                   target=AnimationChannelTarget(node=target, path=channel["path"])))
        gltf.animations.append(built)
    out.finish()
    data = b"".join(gltf.save_to_bytes())
    Path(path).write_bytes(_with_extras(data, gltf.scene or 0, extras) if extras else data)


def _with_extras(glb: bytes, scene: int, extras: dict[str, Any]) -> bytes:
    """The GLB with `extras` merged into one scene's extras, written as plain JSON (pygltflib drops empty lists and nulls
    from extras, which would lose a region list with no entries or a frequency that could not be measured)."""
    import json
    import struct

    magic, version, _ = struct.unpack_from("<III", glb, 0)
    length, kind = struct.unpack_from("<II", glb, 12)
    if kind != 0x4E4F534A:
        raise ValueError("The GLB's first chunk is not its JSON.")
    tree = json.loads(glb[20:20 + length].decode("utf-8"))
    target = tree["scenes"][scene]
    target["extras"] = {**target.get("extras", {}), **extras}
    text = json.dumps(tree, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    rest = glb[20 + length:]
    return struct.pack("<III", magic, version, 12 + 8 + len(text) + len(rest)) + struct.pack("<II", len(text), kind) + text + rest
