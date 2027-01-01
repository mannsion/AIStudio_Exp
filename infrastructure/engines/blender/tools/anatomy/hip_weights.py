"""Smooth pelvis skin transitions and transfer the change to fitted garments."""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


def repair(body, garments, rig, by_key):
    names = [bone.name for bone in rig.data.bones]
    indices = {name: i for i, name in enumerate(names)}
    columns = [indices[by_key[name]] for name in ('Hips', 'LeftUpLeg', 'RightUpLeg')]

    def read(obj):
        result = np.zeros((len(obj.data.vertices), len(names)))
        for vertex in obj.data.vertices:
            for group in vertex.groups:
                name = obj.vertex_groups[group.group].name
                if name in indices:
                    result[vertex.index, indices[name]] = group.weight
        return result

    def write(obj, weights, selected):
        for index in selected:
            values = weights[index]
            chosen = np.argpartition(values, -4)[-4:]
            retained = np.zeros(len(names))
            retained[chosen] = np.maximum(values[chosen], 0)
            retained /= max(retained.sum(), 1e-12)
            group_indices = [group.group for group in obj.data.vertices[index].groups]
            for group_index in group_indices:
                if obj.vertex_groups[group_index].name in indices:
                    obj.vertex_groups[group_index].remove([int(index)])
            for column in np.flatnonzero(retained > 1e-9):
                group = obj.vertex_groups.get(names[column]) or obj.vertex_groups.new(name=names[column])
                group.add([int(index)], float(retained[column]), 'REPLACE')
            weights[index] = retained

    coordinates = np.array([vertex.co[:] for vertex in body.data.vertices])
    world = np.array([tuple(body.matrix_world @ vertex.co) for vertex in body.data.vertices])
    arm_world = np.asarray(rig.matrix_world, dtype=np.float64)
    up = arm_world[:3, :3] @ np.asarray(rig.data.bones[by_key['Head']].head_local - rig.data.bones[by_key['Hips']].head_local)
    length = np.linalg.norm(up)
    if length <= 1e-12:
        raise ValueError('Cannot repair pelvis weights without a body up direction')
    up /= length
    heights = world @ up
    low, high = heights.min(), heights.max()
    height = high - low
    if height <= 1e-12:
        raise ValueError('Cannot repair a zero-height body')
    weights = read(body)
    original = weights.copy()
    _, weld = np.unique(np.round(coordinates, 6), axis=0, return_inverse=True)
    counts = np.bincount(weld)
    edges = np.array([edge.vertices[:] for edge in body.data.edges])
    a, b = weld[edges[:, 0]], weld[edges[:, 1]]
    valid = a != b
    a, b = a[valid], b[valid]
    degree = np.bincount(np.r_[a, b], minlength=len(counts))
    z = (heights - low) / height
    fade = np.clip(np.minimum((z - .35) / .08, (.61 - z) / .08), 0, 1)
    total = weights[:, columns].sum(axis=1)
    for _ in range(20):
        grouped = np.zeros((len(counts), 3))
        np.add.at(grouped, weld, weights[:, columns])
        grouped /= counts[:, None]
        neighbors = np.zeros_like(grouped)
        np.add.at(neighbors, a, grouped[b])
        np.add.at(neighbors, b, grouped[a])
        proposed = weights[:, columns] * (1 - .5 * fade[:, None])
        proposed += neighbors[weld] / np.maximum(degree[weld, None], 1) * (.5 * fade[:, None])
        proposed *= total[:, None] / np.maximum(proposed.sum(axis=1)[:, None], 1e-12)
        weights[:, columns] = proposed
    affected = np.flatnonzero(np.max(np.abs(weights - original), axis=1) > 1e-9)
    write(body, weights, affected)

    body.data.calc_loop_triangles()
    triangles = [tuple(triangle.vertices) for triangle in body.data.loop_triangles]
    tree = BVHTree.FromPolygons(world.tolist(), triangles, all_triangles=True)
    delta = weights - original
    garment_counts = {}
    for garment in garments:
        values = read(garment)
        changed = []
        for vertex in garment.data.vertices:
            point = garment.matrix_world @ vertex.co
            if not low + .35 * height < np.dot(point, up) < low + .61 * height:
                continue
            hit, _, face, distance = tree.find_nearest(point, height * .01)
            if hit is None:
                continue
            triangle = triangles[face]
            p, q, r = (Vector(world[index]) for index in triangle)
            bary = barycentric_transform(hit, p, q, r, Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
            change = sum(float(share) * delta[index] for index, share in zip(triangle, bary))
            if np.max(np.abs(change)) > 1e-9:
                values[vertex.index] = np.maximum(values[vertex.index] + change, 0)
                changed.append(vertex.index)
        write(garment, values, changed)
        garment_counts[garment.name] = len(changed)
    return {'bodyVertices': len(affected), 'garmentVertices': garment_counts,
            'maxWeightChange': float(np.max(np.abs(weights - original)))}
