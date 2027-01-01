"""Checks a rigged GLB against the surface it was rigged from: nothing but a skin may have been added."""

import hashlib
import json

import numpy as np


_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_NORMALIZED_MAX = {5121: 255.0, 5123: 65535.0}


def _read(model, blob, index):
    """Accessor `index` as a (count, components) array (packed or strided; normalized integers as floats)."""
    accessor = model.accessors[index]
    if accessor.sparse is not None or accessor.bufferView is None:
        raise ValueError("The GLB uses sparse or empty accessors, which cannot be checked.")
    dtype = np.dtype(_DTYPES[accessor.componentType])
    components = _COMPONENTS[accessor.type]
    view = model.bufferViews[accessor.bufferView]
    offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
    stride = view.byteStride or components * dtype.itemsize
    if accessor.count and offset + stride * (accessor.count - 1) + components * dtype.itemsize > len(blob):
        raise ValueError("A GLB accessor reaches past its buffer.")
    values = np.ndarray((accessor.count, components), dtype=dtype, buffer=blob, offset=offset, strides=(stride, dtype.itemsize)).copy()
    if accessor.normalized and accessor.componentType in _NORMALIZED_MAX:
        return values.astype(np.float64) / _NORMALIZED_MAX[accessor.componentType]
    return values


def _local(node):
    if node.matrix:
        return np.array(node.matrix, dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    if node.rotation:
        x, y, z, w = node.rotation
        matrix[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    if node.scale:
        matrix[:3, :3] = matrix[:3, :3] @ np.diag(node.scale)
    if node.translation:
        matrix[:3, 3] = node.translation
    return matrix


def _world_matrices(model):
    parents = {}
    for index, node in enumerate(model.nodes):
        for child in node.children or []:
            if child in parents:
                raise ValueError("A GLB node has two parents.")
            parents[child] = index
    world = {}

    def resolve(index, depth=0):
        if depth > len(model.nodes):
            raise ValueError("The GLB node hierarchy has a cycle.")
        if index not in world:
            local = _local(model.nodes[index])
            world[index] = resolve(parents[index], depth + 1) @ local if index in parents else local
        return world[index]

    return [resolve(index) for index in range(len(model.nodes))]


def _surface(model, blob, skinned):
    """Every mesh node's vertices in scene space, in node order. A skinned mesh's node transform is ignored (glTF)."""
    world = _world_matrices(model)
    parts = []
    for index, node in enumerate(model.nodes):
        if node.mesh is None:
            continue
        matrix = np.eye(4) if skinned else world[index]
        for primitive in model.meshes[node.mesh].primitives:
            positions = _read(model, blob, primitive.attributes.POSITION).astype(np.float64)
            parts.append(positions @ matrix[:3, :3].T + matrix[:3, 3])
    if not parts:
        raise ValueError("The GLB has no mesh.")
    return np.vstack(parts)


def _looks(model, blob):
    """Materials, textures, samplers and image bytes, and which material each primitive uses."""
    images = []
    for image in model.images or []:
        data = b""
        if image.bufferView is not None:
            view = model.bufferViews[image.bufferView]
            data = bytes(blob[(view.byteOffset or 0):(view.byteOffset or 0) + view.byteLength])
        images.append((image.uri, image.mimeType, hashlib.sha256(data).hexdigest()))
    uses = [[primitive.material for primitive in model.meshes[node.mesh].primitives] for node in model.nodes if node.mesh is not None]
    return json.dumps({
        "materials": [material.to_dict() for material in model.materials or []],
        "textures": [texture.to_dict() for texture in model.textures or []],
        "samplers": [sampler.to_dict() for sampler in model.samplers or []],
        "images": images,
        "uses": uses,
    }, sort_keys=True, default=str)


def validate_transfer(source, target):
    """The rigged GLB must be the source surface (same scene-space positions, materials and textures) with one skin
    whose weights are normalized, whose joint indices are in range and whose bind matrices undo each joint's rest pose."""
    from pygltflib import GLTF2

    original = GLTF2().load_binary(str(source))
    rigged = GLTF2().load_binary(str(target))
    original_blob = original.binary_blob() or b""
    rigged_blob = rigged.binary_blob() or b""
    if original.skins:
        raise ValueError("SkinTokens needs an unrigged source mesh.")
    if len(rigged.skins or []) != 1:
        raise ValueError("The rigged GLB must have exactly one skin.")
    skin = rigged.skins[0]
    joints = list(skin.joints or [])
    if len(joints) < 2 or len(set(joints)) != len(joints) or skin.inverseBindMatrices is None:
        raise ValueError("The rigged GLB has an incomplete skin.")
    if any(node.mesh is not None and node.skin != 0 for node in rigged.nodes):
        raise ValueError("Every mesh of the rigged GLB must use its skin.")

    expected = _surface(original, original_blob, skinned=False)
    actual = _surface(rigged, rigged_blob, skinned=True)
    extent = max(1.0, float(np.ptp(expected, axis=0).max()) if len(expected) else 1.0)
    if expected.shape != actual.shape or not np.allclose(actual, expected, rtol=0, atol=1e-4 * extent):
        raise ValueError("SkinTokens changed the surface positions.")
    if _looks(original, original_blob) != _looks(rigged, rigged_blob):
        raise ValueError("SkinTokens changed the surface materials or textures.")

    for node in rigged.nodes:
        if node.mesh is None:
            continue
        for primitive in rigged.meshes[node.mesh].primitives:
            if primitive.attributes.JOINTS_0 is None or primitive.attributes.WEIGHTS_0 is None:
                raise ValueError("A rigged primitive has no skin weights.")
            indices = _read(rigged, rigged_blob, primitive.attributes.JOINTS_0)
            weights = _read(rigged, rigged_blob, primitive.attributes.WEIGHTS_0).astype(np.float64)
            if indices.shape != weights.shape or len(indices) != len(_read(rigged, rigged_blob, primitive.attributes.POSITION)):
                raise ValueError("A rigged primitive's skin does not cover its vertices.")
            if not np.isfinite(weights).all() or (weights < -1e-6).any() or not np.allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-3):
                raise ValueError("The skin weights are not normalized.")
            if (indices < 0).any() or (indices >= len(joints)).any():
                raise ValueError("The skin has joint indices outside its skeleton.")

    world = _world_matrices(rigged)
    binds = _read(rigged, rigged_blob, skin.inverseBindMatrices).astype(np.float64)
    if binds.shape != (len(joints), 16):
        raise ValueError("The skin needs one bind matrix per joint.")
    binds = binds.reshape(-1, 4, 4).transpose(0, 2, 1)
    for joint, bind in zip(joints, binds):
        product = world[joint] @ bind
        if not np.isfinite(product).all() or not np.allclose(product, np.eye(4), rtol=0, atol=1e-4 * extent):
            raise ValueError("The bind matrices do not match the skeleton's rest pose.")
    return {"joints": len(joints), "vertices": int(len(actual)), "skins": len(rigged.skins)}


__all__ = ["validate_transfer"]
