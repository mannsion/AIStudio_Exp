"""A single-material painting copy with original triangle positions and UVs unchanged."""
import numpy as np
import trimesh


def parts(path, material_name=None):
    scene = trimesh.load(path, process=False)
    if isinstance(scene, trimesh.Trimesh):
        name = getattr(getattr(scene.visual, 'material', None), 'name', None)
        if material_name is not None and name != material_name:
            raise ValueError(f'No mesh uses material {material_name}.')
        return [scene]
    result = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        part = scene.geometry[name]
        if material_name is not None and getattr(getattr(part.visual, 'material', None), 'name', None) != material_name:
            continue
        if not np.allclose(transform, np.eye(4), atol=1e-8, rtol=0):
            raise ValueError('Painting requires identity mesh transforms; refusing to change coordinate frames.')
        result.append(part)
    if not result:
        raise ValueError('The mesh contains no geometry.')
    return result


def one_material(path, material=None, material_name=None):
    vertices, faces, uvs = [], [], []
    offset = 0
    for part in parts(path, material_name=material_name):
        uv = getattr(part.visual, 'uv', None)
        if uv is None or len(uv) != len(part.vertices) or not np.isfinite(uv).all():
            raise ValueError('Every painting mesh primitive needs finite per-vertex UVs.')
        vertices.append(np.asarray(part.vertices))
        faces.append(np.asarray(part.faces, dtype=np.int64) + offset)
        uvs.append(np.asarray(uv))
        offset += len(part.vertices)
    mesh = trimesh.Trimesh(vertices=np.concatenate(vertices), faces=np.concatenate(faces), process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.concatenate(uvs), material=material)
    return mesh


def triangle_corners(path):
    """Canonicalized float32 triangle corners, including UV seams; preserves multiplicity."""
    triangles = []
    for part in parts(path):
        uv = getattr(part.visual, 'uv', None)
        if uv is None or len(uv) != len(part.vertices):
            raise ValueError('A primitive has no per-vertex UVs.')
        values = np.column_stack((np.asarray(part.vertices, dtype=np.float32), np.asarray(uv, dtype=np.float32)))
        if not np.isfinite(values).all():
            raise ValueError('A primitive contains non-finite position or UV values.')
        for face in np.asarray(part.faces):
            triangles.append(tuple(sorted(tuple(float(x) for x in values[index]) for index in face)))
    return sorted(triangles)


def oriented_triangles(path, material_name=None):
    """Canonical corners and winding parity, preserving each triangle's cyclic orientation."""
    triangles = []
    parity = []
    positions = []
    for part in parts(path, material_name=material_name):
        uv = getattr(part.visual, 'uv', None)
        if uv is None or len(uv) != len(part.vertices):
            raise ValueError('A primitive has no per-vertex UVs.')
        values = np.column_stack((np.asarray(part.vertices, dtype=np.float32), np.asarray(uv, dtype=np.float32)))
        if not np.isfinite(values).all():
            raise ValueError('A primitive contains non-finite position or UV values.')
        positions.append(values[:, :3])
        for face in np.asarray(part.faces):
            corners = values[face]
            # UVs are primary so small 3D roundoff does not reorder the corners.
            order = sorted(range(3), key=lambda index: (float(corners[index, 3]), float(corners[index, 4]), *map(float, corners[index, :3])))
            inversions = sum(order[i] > order[j] for i in range(3) for j in range(i + 1, 3))
            triangles.append(corners[order])
            parity.append(inversions % 2)
    if not triangles:
        raise ValueError('The mesh contains no triangles.')
    points = np.concatenate(positions)
    span = float(np.ptp(points, axis=0).max())
    if not np.isfinite(span) or span <= 0:
        raise ValueError('The mesh has no measurable extent.')
    return np.asarray(triangles), np.asarray(parity), span


def require_same_surface(original, painter, material_name=None):
    """Require a bijection of equally wound UV triangles, allowing bounded float32 position roundoff."""
    from scipy.spatial import cKDTree
    left, left_parity, span = oriented_triangles(original, material_name=material_name)
    right, right_parity, _ = oriented_triangles(painter)
    if len(left) != len(right):
        raise ValueError(f'Painter changed the triangle count ({len(left)} versus {len(right)}).')
    position_tolerance = max(span * 1e-6, 1e-9)
    uv_tolerance = 1e-7
    scale = np.array([position_tolerance] * 3 + [uv_tolerance] * 2, dtype=np.float64)
    # Winding is part of the matching key, not inferred from nearest coordinates alone.
    a = np.concatenate([(left / scale).reshape(len(left), -1), left_parity[:, None] * 100.0], axis=1)
    b = np.concatenate([(right / scale).reshape(len(right), -1), right_parity[:, None] * 100.0], axis=1)
    distances, matched = cKDTree(a).query(b, k=1, workers=1, distance_upper_bound=np.sqrt(15) + 1e-6)
    if not np.isfinite(distances).all() or len(np.unique(matched)) != len(left):
        raise ValueError('Painter changed, duplicated, removed, or reversed authored triangles.')
    difference = np.abs(left[matched].astype(np.float64) - right.astype(np.float64))
    if np.any(difference[..., :3] > position_tolerance) or np.any(difference[..., 3:] > uv_tolerance) or np.any(left_parity[matched] != right_parity):
        raise ValueError('Painter changed authored positions, UVs, or triangle winding beyond roundoff tolerance.')
    return len(left)
