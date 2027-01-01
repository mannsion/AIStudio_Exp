"""Persist and resolve authored outer garment hems across glTF vertex splits."""
import json

import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree


PROPERTY = 'aistudio_hem_uv_v1'
UV_TOLERANCE = 2e-6


def atlas_signature(mesh):
    layer = mesh.uv_layers.active
    if layer is None:
        raise ValueError('Authored hem requires a UV atlas')
    mesh.calc_loop_triangles()
    values = np.asarray([[layer.data[index].uv[:] for index in triangle.loops]
                         for triangle in mesh.loop_triangles], dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Authored hem requires finite UV triangles')
    flat = values.reshape(-1, 2)
    a, b = values[:, 1] - values[:, 0], values[:, 2] - values[:, 0]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return {'triangles': len(values), 'min': flat.min(axis=0).tolist(), 'max': flat.max(axis=0).tolist(),
            'mean': flat.mean(axis=0).tolist(), 'meanSquare': np.square(flat).mean(axis=0).tolist(),
            'area': float(area.sum())}


def capture(obj, hem_edges, outer_faces):
    """Record UV corners of known outer-panel hem edges at authoring time."""
    mesh = obj.data
    layer = mesh.uv_layers.active
    if layer is None:
        raise ValueError('Authored hem requires a UV atlas')
    wanted = {tuple(sorted(map(int, edge))) for edge in hem_edges}
    if not wanted:
        raise ValueError('Authored garment has no outer hem edges')
    found = {}
    for polygon in mesh.polygons:
        if polygon.index not in outer_faces:
            continue
        loops = list(polygon.loop_indices)
        for first, second in zip(loops, loops[1:] + loops[:1]):
            a, b = mesh.loops[first].vertex_index, mesh.loops[second].vertex_index
            key = tuple(sorted((a, b)))
            if key in wanted:
                if key in found:
                    raise ValueError('Authored outer hem edge belongs to multiple panel faces')
                found[key] = [list(layer.data[first].uv), list(layer.data[second].uv)]
    if set(found) != wanted:
        raise ValueError('Authored outer hem is not fully represented by panel UV corners')
    obj[PROPERTY] = json.dumps({'version': 1, 'atlas': atlas_signature(mesh),
                                'edges': [found[key] for key in sorted(found)]}, separators=(',', ':'))
    return len(found)


def resolve(obj, mesh):
    """Resolve recorded hem UV corners on the evaluated imported mesh."""
    raw = obj.get(PROPERTY)
    if raw is None:
        return None
    try:
        reference = json.loads(raw)
        edges = np.asarray(reference['edges'], dtype=np.float64)
        atlas = reference['atlas']
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError('Authored hem metadata is invalid') from error
    if reference.get('version') != 1 or edges.ndim != 3 or edges.shape[1:] != (2, 2) or not len(edges) or not np.isfinite(edges).all():
        raise ValueError('Authored hem metadata has invalid edges')
    actual = atlas_signature(mesh)
    if actual['triangles'] != atlas.get('triangles'):
        raise ValueError('Authored hem atlas triangle count changed')
    for key in ('min', 'max', 'mean', 'meanSquare', 'area'):
        if key not in atlas or not np.allclose(actual[key], atlas[key], atol=UV_TOLERANCE, rtol=1e-6):
            raise ValueError(f'Authored hem atlas signature changed: {key}')
    tree = KDTree(len(edges) * 2)
    for index, pair in enumerate(edges):
        tree.insert(Vector((pair[0, 0], pair[0, 1], 0)), index * 2)
        tree.insert(Vector((pair[1, 0], pair[1, 1], 0)), index * 2 + 1)
    tree.balance()
    layer = mesh.uv_layers.active.data
    resolved = {}
    for polygon in mesh.polygons:
        loops = list(polygon.loop_indices)
        for first, second in zip(loops, loops[1:] + loops[:1]):
            a, b = np.asarray(layer[first].uv), np.asarray(layer[second].uv)
            for _, slot, _ in tree.find_range(Vector((a[0], a[1], 0)), UV_TOLERANCE * 2):
                index, side = divmod(slot, 2)
                if np.max(np.abs(a - edges[index, side])) > UV_TOLERANCE or np.max(np.abs(b - edges[index, 1 - side])) > UV_TOLERANCE:
                    continue
                pair = (mesh.loops[first].vertex_index, mesh.loops[second].vertex_index)
                resolved.setdefault(index, set()).add(tuple(sorted(pair)))
    if len(resolved) != len(edges):
        raise ValueError(f'Authored hem edges are missing after import: {len(resolved)} of {len(edges)}')
    points = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
    position_tolerance = max(float(np.max(np.ptp(points, axis=0))) * 2e-6, 1e-9)
    result = set()
    for index, candidates in resolved.items():
        positions = [[np.asarray(mesh.vertices[vertex].co) for vertex in pair] for pair in candidates]
        origin = positions[0]
        for current in positions[1:]:
            direct = max(np.linalg.norm(origin[i] - current[i]) for i in (0, 1))
            reverse = max(np.linalg.norm(origin[i] - current[1 - i]) for i in (0, 1))
            if min(direct, reverse) > position_tolerance:
                raise ValueError(f'Authored hem UV identifies different surface edges: {index}')
        result.update(candidates)
    return sorted(result)
