"""Exact surface correspondence across glTF vertex splits."""
import math
from mathutils.kdtree import KDTree


def surface_uvs(mesh):
    layer = mesh.uv_layers.active
    if layer is None:
        raise ValueError('Surface has no UV map')
    result = [set() for _ in mesh.vertices]
    for loop in mesh.loops:
        uv = layer.data[loop.index].uv
        if not math.isfinite(uv.x) or not math.isfinite(uv.y):
            raise ValueError('Surface has non-finite UV coordinates')
        result[loop.vertex_index].add((float(uv.x), float(uv.y)))
    return result


def match_surface(source_points, source_uvs, target_points, target_uvs, tolerance, uv_tolerance=2e-6):
    tree = KDTree(len(source_points))
    for index, point in enumerate(source_points):
        tree.insert(point, index)
    tree.balance()
    matched = []
    for index, (point, uvs) in enumerate(zip(target_points, target_uvs)):
        candidates = []
        for _, source_index, distance in tree.find_range(point, tolerance):
            if all(any(abs(u - a) <= uv_tolerance and abs(v - b) <= uv_tolerance
                       for a, b in source_uvs[source_index]) for u, v in uvs):
                candidates.append((distance, source_index))
        if not uvs or not candidates:
            raise ValueError(f'No position and UV match for body vertex {index}')
        candidates.sort()
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] <= tolerance * .025:
            raise ValueError(f'Ambiguous position and UV match for body vertex {index}')
        matched.append(candidates[0][1])
    return matched


def require_neutral_defaults(objects, names):
    """All facial meshes must export with every expression at zero."""
    for obj in objects:
        keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else None
        for name in names:
            key = keys.get(name) if keys else None
            if key is None or abs(key.value) > 1e-8:
                raise ValueError(f'{obj.name} must have neutral default for facial target {name}')
