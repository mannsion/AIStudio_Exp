"""Conforming edge subdivision around specified local triangles."""
import numpy as np


def subdivide_bad_faces(points, faces, bad_face_ids, allowed):
    if not len(bad_face_ids):
        return points, faces, 0
    count = len(points)
    selected = faces[np.asarray(bad_face_ids, dtype=np.int64)]
    edges = np.concatenate((selected[:, [0, 1]], selected[:, [1, 2]], selected[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    keys = edges[:, 0].astype(np.uint64) * np.uint64(count) + edges[:, 1].astype(np.uint64)
    edge_lists = [np.sort(faces[:, pair], axis=1) for pair in ([0, 1], [1, 2], [2, 0])]
    matching = np.column_stack([np.isin(edge[:, 0].astype(np.uint64) * np.uint64(count) + edge[:, 1].astype(np.uint64), keys) for edge in edge_lists])
    affected = np.flatnonzero(matching.any(axis=1))
    if not np.all(allowed[faces[affected]]):
        raise ValueError('Adaptive subdivision would cross the bounded toe region.')
    midpoints = ((points[edges[:, 0]].astype(np.float64) + points[edges[:, 1]]) * .5).astype(np.float32)
    updated_points = np.concatenate((points, midpoints), axis=0)
    lookup = {(int(a), int(b)): count + index for index, (a, b) in enumerate(edges)}
    updated_faces = faces.copy()
    appended = []
    for face_id in affected:
        a, b, c = map(int, faces[face_id])
        mask = matching[face_id]
        m0 = lookup.get(tuple(sorted((a, b))))
        m1 = lookup.get(tuple(sorted((b, c))))
        m2 = lookup.get(tuple(sorted((c, a))))
        bits = int(mask[0]) | (int(mask[1]) << 1) | (int(mask[2]) << 2)
        if bits == 1: parts = [(a, m0, c), (m0, b, c)]
        elif bits == 2: parts = [(b, m1, a), (m1, c, a)]
        elif bits == 4: parts = [(c, m2, b), (m2, a, b)]
        elif bits == 3: parts = [(b, m1, m0), (a, m0, c), (m0, m1, c)]
        elif bits == 5: parts = [(a, m0, m2), (m0, b, c), (m0, c, m2)]
        elif bits == 6: parts = [(c, m2, m1), (a, b, m2), (b, m1, m2)]
        elif bits == 7: parts = [(a, m0, m2), (m0, b, m1), (m2, m1, c), (m0, m1, m2)]
        else: raise RuntimeError('Unexpected subdivision pattern.')
        updated_faces[face_id] = parts[0]
        appended.extend(parts[1:])
    if appended:
        updated_faces = np.concatenate((updated_faces, np.asarray(appended, dtype=faces.dtype)), axis=0)
    return updated_points, updated_faces, int(len(affected))
