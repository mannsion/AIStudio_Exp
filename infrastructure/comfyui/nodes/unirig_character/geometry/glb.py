from pathlib import Path
import struct

import numpy as np


_DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _load(path):
    from pygltflib import GLTF2

    with Path(path).open("rb") as stream:
        header = stream.read(12)
    if len(header) != 12 or struct.unpack("<III", header) != (0x46546C67, 2, Path(path).stat().st_size):
        raise ValueError("Character mesh requires a complete GLB version 2 file.")
    gltf = GLTF2().load_binary(str(path))
    if len(gltf.buffers) != 1 or gltf.buffers[0].uri or not gltf.binary_blob():
        raise ValueError("Character mesh requires a self-contained GLB with one embedded buffer.")
    if any(image.uri for image in gltf.images):
        raise ValueError("Character mesh requires embedded texture images.")
    return gltf, gltf.binary_blob()


def _read(gltf, blob, index):
    if not isinstance(index, int) or not 0 <= index < len(gltf.accessors):
        raise ValueError("GLB references a missing accessor.")
    accessor = gltf.accessors[index]
    if accessor.sparse or accessor.bufferView is None or not 0 <= accessor.bufferView < len(gltf.bufferViews):
        raise ValueError("Character mesh validation requires ordinary embedded accessors.")
    view = gltf.bufferViews[accessor.bufferView]
    if view.buffer != 0 or accessor.componentType not in _DTYPES or accessor.type not in _COMPONENTS:
        raise ValueError("GLB accessor has an unsupported buffer or component layout.")
    dtype = np.dtype(_DTYPES[accessor.componentType])
    components = _COMPONENTS[accessor.type]
    row = dtype.itemsize * components
    stride = view.byteStride or row
    start = (view.byteOffset or 0) + (accessor.byteOffset or 0)
    count = accessor.count
    end = start + (count - 1) * stride + row
    if count < 1 or stride < row or start < 0 or end > len(blob) or end > (view.byteOffset or 0) + view.byteLength:
        raise ValueError("GLB accessor exceeds its embedded buffer range.")
    values = np.ndarray((count, components), dtype=dtype, buffer=blob, offset=start, strides=(stride, dtype.itemsize)).copy()
    if dtype.kind == "f" and not np.isfinite(values).all():
        raise ValueError("GLB accessor contains nonfinite values.")
    if accessor.normalized:
        if dtype.kind == "u":
            values = values.astype(np.float64) / np.iinfo(dtype).max
        elif dtype.kind == "i":
            values = np.maximum(values.astype(np.float64) / np.iinfo(dtype).max, -1)
    return values


def _parents(gltf):
    parents = {}
    for index, node in enumerate(gltf.nodes):
        for child in node.children or ():
            if not isinstance(child, int) or not 0 <= child < len(gltf.nodes) or child in parents:
                raise ValueError("GLB node hierarchy has a missing or multiply parented node.")
            parents[child] = index
    for index in range(len(gltf.nodes)):
        seen = set()
        while index in parents:
            if index in seen:
                raise ValueError("GLB node hierarchy contains a cycle.")
            seen.add(index)
            index = parents[index]
    return parents


def _unit(values, name):
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (lengths < 1e-12).any():
        raise ValueError(f"GLB {name} contains invalid directions.")
    return values / lengths


def _world_matrix(gltf, parents, index, cache):
    if index in cache:
        return cache[index]
    node = gltf.nodes[index]
    if node.matrix is not None:
        local = np.asarray(node.matrix, dtype=np.float64).reshape(4, 4).T
    else:
        x, y, z, w = node.rotation or (0, 0, 0, 1)
        rotation = np.array([
            [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
        ])
        local = np.eye(4)
        local[:3, :3] = rotation @ np.diag(node.scale or (1, 1, 1))
        local[:3, 3] = node.translation or (0, 0, 0)
    if index in parents:
        local = _world_matrix(gltf, parents, parents[index], cache) @ local
    if not np.isfinite(local).all() or abs(np.linalg.det(local[:3, :3])) < 1e-12:
        raise ValueError("GLB node transform is nonfinite or singular.")
    cache[index] = local
    return local


def load_surface(path):
    gltf, blob = _load(path)
    if gltf.skins:
        raise ValueError("UniRig requires the unskinned source GLB.")
    parents, cache = _parents(gltf), {}
    parts, vertices, normals, faces = [], [], [], []
    used_meshes = set()
    offset = 0
    for node_index, node in enumerate(gltf.nodes):
        if node.mesh is None:
            continue
        if node.mesh in used_meshes or not 0 <= node.mesh < len(gltf.meshes):
            raise ValueError("UniRig requires valid distinct mesh objects, without shared mesh instances.")
        used_meshes.add(node.mesh)
        matrix = _world_matrix(gltf, parents, node_index, cache)
        for primitive_index, primitive in enumerate(gltf.meshes[node.mesh].primitives):
            if primitive.mode not in (None, 4):
                raise ValueError("UniRig requires triangle surfaces.")
            points = _read(gltf, blob, primitive.attributes.POSITION).astype(np.float64)
            if points.shape[1] != 3 or len(points) < 3:
                raise ValueError("GLB POSITION must describe a nonempty triangle surface.")
            world = points @ matrix[:3, :3].T + matrix[:3, 3]
            indices = _read(gltf, blob, primitive.indices).reshape(-1) if primitive.indices is not None else np.arange(len(points), dtype=np.uint32)
            if indices.dtype.kind not in "ui" or len(indices) < 3 or len(indices) % 3 or indices.min() < 0 or indices.max() >= len(points):
                raise ValueError("GLB triangle indices do not match the original surface.")
            triangles = indices.reshape(-1, 3).astype(np.int64)
            incident = np.cross(world[triangles[:, 1]] - world[triangles[:, 0]], world[triangles[:, 2]] - world[triangles[:, 0]])
            derived = np.zeros_like(world)
            for corner in range(3):
                np.add.at(derived, triangles[:, corner], incident)
            if primitive.attributes.NORMAL is not None:
                directions = _read(gltf, blob, primitive.attributes.NORMAL).astype(np.float64)
                if directions.shape != points.shape:
                    raise ValueError("GLB NORMAL must match POSITION.")
                directions = directions @ np.linalg.inv(matrix[:3, :3])
            else:
                directions = derived
            # Raw reconstructions can carry stray vertices with no usable
            # normal; inference only needs a unit direction for them.
            invalid = ~np.isfinite(directions).all(axis=1) | (np.linalg.norm(directions, axis=1) < 1e-12)
            directions[invalid] = derived[invalid]
            invalid = np.linalg.norm(directions, axis=1) < 1e-12
            directions[invalid] = (0.0, 1.0, 0.0)
            directions = _unit(directions, "surface normals")
            parts.append({"node": node_index, "primitive": primitive_index, "matrix": matrix, "offset": offset, "count": len(points)})
            vertices.append(world)
            normals.append(directions)
            faces.append(triangles + offset)
            offset += len(points)
    if not parts:
        raise ValueError("GLB contains no usable original surface.")
    return {"gltf": gltf, "blob": blob, "parts": parts,
            "vertices": np.concatenate(vertices).astype(np.float32),
            "normals": np.concatenate(normals).astype(np.float32), "faces": np.concatenate(faces)}


def _append_accessor(gltf, blob, values, component, kind, target=None):
    from pygltflib import Accessor, BufferView

    while len(blob) % 4:
        blob.append(0)
    values = np.ascontiguousarray(values)
    start = len(blob)
    payload = values.tobytes()
    blob.extend(payload)
    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=start, byteLength=len(payload), target=target))
    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=component, count=len(values), type=kind))
    return len(gltf.accessors) - 1


def _hierarchy(joints, parents, names):
    if joints.ndim != 2 or joints.shape[1] != 3 or not 2 <= len(joints) <= 65535 or not np.isfinite(joints).all():
        raise ValueError("UniRig requires finite skeleton joint positions.")
    if parents.shape != (len(joints),) or (parents < -1).any() or (parents >= len(joints)).any() or np.count_nonzero(parents == -1) != 1:
        raise ValueError("UniRig requires one valid skeleton root and parent for every joint.")
    if len(names) != len(joints) or not all(isinstance(name, str) and name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("UniRig requires distinct nonempty skeleton joint labels.")
    for index in range(len(joints)):
        seen = set()
        while index >= 0:
            if index in seen:
                raise ValueError("UniRig skeleton hierarchy contains a cycle.")
            seen.add(index)
            index = int(parents[index])


def attach_rig(surface, joints, parents, names, weights, path):
    from pygltflib import Node, Skin

    joints = np.asarray(joints, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    _hierarchy(joints, parents, names)
    weights = np.asarray(weights)
    if weights.shape != (len(surface["vertices"]), len(joints)) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("UniRig skin weights must be finite and match the original vertices and skeleton.")
    order = np.argsort(-weights, axis=1, kind="stable")[:, :min(4, len(joints))]
    top_weights = np.take_along_axis(weights, order, axis=1).astype(np.float64)
    sums = top_weights.sum(axis=1, keepdims=True)
    if (sums <= 1e-12).any():
        raise ValueError("UniRig left original vertices without skin influences.")
    packed_joints = np.zeros((len(weights), 4), dtype=np.uint16)
    packed_weights = np.zeros((len(weights), 4), dtype=np.float32)
    packed_joints[:, :order.shape[1]] = order
    packed_weights[:, :order.shape[1]] = top_weights / sums
    gltf, blob = surface["gltf"], bytearray(surface["blob"])
    joint_base = len(gltf.nodes)
    for index, name in enumerate(names):
        parent = int(parents[index])
        translation = joints[index] - joints[parent] if parent >= 0 else joints[index]
        children = (np.flatnonzero(parents == index) + joint_base).tolist()
        gltf.nodes.append(Node(name=name, translation=translation.tolist(), children=children or None))
    root = joint_base + int(np.flatnonzero(parents == -1)[0])
    skin_for_node = {}
    for part in surface["parts"]:
        node_index = part["node"]
        node = gltf.nodes[node_index]
        if node_index not in skin_for_node:
            inverse_bind = np.tile(np.eye(4), (len(joints), 1, 1))
            inverse_bind[:, :3, 3] = -joints
            # Preserve each original mesh/node transform. At bind, jointWorld
            # times inverseBind equals meshWorld, so local positions stay intact.
            inverse_bind = inverse_bind @ part["matrix"]
            matrices = inverse_bind.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32)
            reference = _append_accessor(gltf, blob, matrices, 5126, "MAT4")
            skin_for_node[node_index] = len(gltf.skins)
            gltf.skins.append(Skin(inverseBindMatrices=reference, skeleton=root, joints=list(range(joint_base, joint_base+len(joints)))))
            node.skin = skin_for_node[node_index]
        primitive = gltf.meshes[node.mesh].primitives[part["primitive"]]
        rows = slice(part["offset"], part["offset"]+part["count"])
        primitive.attributes.JOINTS_0 = _append_accessor(gltf, blob, packed_joints[rows], 5123, "VEC4", 34962)
        primitive.attributes.WEIGHTS_0 = _append_accessor(gltf, blob, packed_weights[rows], 5126, "VEC4", 34962)
    if not gltf.scenes:
        raise ValueError("GLB requires a scene for the original surface and skeleton.")
    for scene in gltf.scenes:
        scene.nodes = list(scene.nodes or []) + [root]
    while len(blob) % 4:
        blob.append(0)
    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    gltf.save_binary(str(path))


def validate_rig(source_path, target_path):
    source, original_blob = _load(source_path)
    target, blob = _load(target_path)
    if source.skins or not target.skins or len(target.meshes) != len(source.meshes):
        raise ValueError("Rig output must add skinning to the original unskinned surface.")
    if len(target.bufferViews) < len(source.bufferViews):
        raise ValueError("Rig output lost original embedded surface or texture buffers.")
    for index, original in enumerate(source.bufferViews):
        result = target.bufferViews[index]
        if result.byteLength < original.byteLength or original_blob[(original.byteOffset or 0):(original.byteOffset or 0)+original.byteLength] != blob[(result.byteOffset or 0):(result.byteOffset or 0)+original.byteLength]:
            raise ValueError("Rig output changed original surface or texture payloads.")
    for name in ("materials", "textures", "images", "samplers"):
        if [value.to_dict() for value in getattr(source, name)] != [value.to_dict() for value in getattr(target, name)]:
            raise ValueError(f"Rig output changed original {name}.")
    source_parents, target_parents = _parents(source), _parents(target)
    source_cache, target_cache = {}, {}
    vertex_count = 0
    joint_count = set()
    for index, original_node in enumerate(source.nodes):
        if original_node.mesh is None:
            continue
        node = target.nodes[index]
        if node.mesh != original_node.mesh or node.skin is None or not 0 <= node.skin < len(target.skins):
            raise ValueError("Rig output lost an original mesh or skin attachment.")
        original_matrix = _world_matrix(source, source_parents, index, source_cache)
        matrix = _world_matrix(target, target_parents, index, target_cache)
        if not np.allclose(matrix, original_matrix, atol=1e-6):
            raise ValueError("Rig output changed an original mesh transform.")
        skin = target.skins[node.skin]
        if len(skin.joints) < 2 or len(set(skin.joints)) != len(skin.joints) or skin.skeleton not in skin.joints:
            raise ValueError("Rig output contains an invalid skeleton or skin root.")
        inverse_bind = _read(target, blob, skin.inverseBindMatrices)
        if inverse_bind.shape != (len(skin.joints), 16) or target.accessors[skin.inverseBindMatrices].type != "MAT4":
            raise ValueError("Rig inverse bind matrices do not match the skeleton.")
        labels = []
        for joint_index, joint_node in enumerate(skin.joints):
            if not isinstance(joint_node, int) or not 0 <= joint_node < len(target.nodes):
                raise ValueError("Rig output references missing joint nodes.")
            joint_count.add(joint_node)
            labels.append(target.nodes[joint_node].name)
            bind = inverse_bind[joint_index].reshape(4, 4).T
            if not np.allclose(np.linalg.inv(matrix) @ _world_matrix(target, target_parents, joint_node, target_cache) @ bind, np.eye(4), atol=1e-4):
                raise ValueError("Rig inverse bind matrices do not preserve the original rest pose.")
        if not all(labels) or len(set(labels)) != len(labels):
            raise ValueError("Rig skeleton labels must be distinct and nonempty.")
        primitives = source.meshes[original_node.mesh].primitives
        results = target.meshes[node.mesh].primitives
        if len(primitives) != len(results):
            raise ValueError("Rig output changed original surface primitives.")
        for original, result in zip(primitives, results):
            if original.material != result.material or original.mode != result.mode or original.indices != result.indices:
                raise ValueError("Rig output changed original materials or triangle topology.")
            for attribute, reference in vars(original.attributes).items():
                if reference is None:
                    continue
                if getattr(result.attributes, attribute, None) != reference or not np.array_equal(_read(source, original_blob, reference), _read(target, blob, reference)):
                    raise ValueError(f"Rig output changed original {attribute} values.")
            positions = _read(target, blob, result.attributes.POSITION)
            vertex_count += len(positions)
            joints = _read(target, blob, result.attributes.JOINTS_0)
            weights = _read(target, blob, result.attributes.WEIGHTS_0)
            if joints.shape != (len(positions), 4) or joints.dtype.kind != "u" or joints.max() >= len(skin.joints):
                raise ValueError("Rig joint indices do not match the original surface and skeleton.")
            if weights.shape != joints.shape or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1, atol=1e-5):
                raise ValueError("Rig weights must be finite, nonnegative and normalized.")
    if vertex_count < 3:
        raise ValueError("Rig output has no original skinned triangle surface.")
    return {"joints": len(joint_count), "vertices": vertex_count, "skins": len(target.skins)}

