"""Smooth authored neck-transition weights without changing the surface."""
import numpy as np


def neck_falloff(obj, arm, by_key):
    vertices = obj.data.vertices
    coordinates = np.array([vertex.co[:] for vertex in vertices], dtype=np.float64)
    transform = np.asarray(obj.matrix_world, dtype=np.float64)
    world = coordinates @ transform[:3, :3].T + transform[:3, 3]
    arm_world = np.asarray(arm.matrix_world, dtype=np.float64)
    head = arm.data.bones[by_key['Head']].head_local
    hips = arm.data.bones[by_key['Hips']].head_local
    up = arm_world[:3, :3] @ np.asarray(head - hips)
    up /= np.linalg.norm(up)
    heights = world @ up
    height = float(heights.max() - heights.min())
    if height <= 1e-12:
        raise RuntimeError('Cannot smooth neck weights on a zero-height body')
    neck = arm_world[:3, :3] @ np.asarray(arm.data.bones[by_key['Neck']].head_local) + arm_world[:3, 3]
    distance = np.linalg.norm(world - neck, axis=1) / height
    t = np.clip((.13 - distance) / .09, 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def smooth_neck_weights(obj, arm, by_key):
    vertices = obj.data.vertices
    names = [bone.name for bone in arm.data.bones]
    indices = {name: index for index, name in enumerate(names)}
    coordinates = np.array([vertex.co[:] for vertex in vertices], dtype=np.float64)
    falloff = neck_falloff(obj, arm, by_key)
    affected = np.flatnonzero(falloff > 0)
    weights = np.zeros((len(vertices), len(names)), dtype=np.float64)
    for vertex in vertices:
        for group in vertex.groups:
            name = obj.vertex_groups[group.group].name
            if name in indices:
                weights[vertex.index, indices[name]] = group.weight
    before = weights.copy()
    _, weld = np.unique(np.round(coordinates, 6), axis=0, return_inverse=True)
    counts = np.bincount(weld)
    edges = np.array([edge.vertices[:] for edge in obj.data.edges], dtype=np.int64)
    a, b = weld[edges[:, 0]], weld[edges[:, 1]]
    keep = a != b
    a, b = a[keep], b[keep]
    degree = np.bincount(np.r_[a, b], minlength=len(counts))
    columns = [indices[by_key[key]] for key in ('Spine2', 'Neck', 'Head')]
    total = weights[:, columns].sum(axis=1)
    for _ in range(12):
        grouped = np.zeros((len(counts), 3))
        np.add.at(grouped, weld, weights[:, columns])
        grouped /= counts[:, None]
        neighbors = np.zeros_like(grouped)
        np.add.at(neighbors, a, grouped[b])
        np.add.at(neighbors, b, grouped[a])
        average = neighbors / np.maximum(degree[:, None], 1)
        proposed = weights[:, columns] * (1 - .45 * falloff[:, None]) + average[weld] * (.45 * falloff[:, None])
        proposed *= total[:, None] / np.maximum(proposed.sum(axis=1)[:, None], 1e-12)
        weights[:, columns] = proposed
    for index in affected:
        # Newly diffused neck-chain influences must not evict authored support
        # when their union would exceed the four-bone export limit.
        authored = np.flatnonzero(before[index] > 1e-9)
        incoming = np.flatnonzero(weights[index] > 1e-9)
        constrained = len(authored) <= 4 and len(incoming) > 4
        if constrained:
            extra = [column for column in incoming if column not in authored]
            extra.sort(key=lambda column: (-weights[index, column], column))
            selected = np.concatenate((authored, extra[:4 - len(authored)])).astype(int)
        else:
            selected = np.argpartition(weights[index], -4)[-4:]
        retained = np.zeros(len(names))
        retained[selected] = np.maximum(weights[index, selected], 0)
        if constrained:
            subtotal = retained[columns].sum()
            if subtotal > 1e-12:
                retained[columns] *= total[index] / subtotal
        retained /= max(retained.sum(), 1e-12)
        group_indices = [group.group for group in vertices[index].groups]
        for group_index in group_indices:
            if obj.vertex_groups[group_index].name in indices:
                obj.vertex_groups[group_index].remove([int(index)])
        for column in np.flatnonzero(retained > 1e-9):
            group = obj.vertex_groups.get(names[column]) or obj.vertex_groups.new(name=names[column])
            group.add([int(index)], float(retained[column]), 'REPLACE')
        weights[index] = retained
    return {'vertices': len(affected), 'maxWeightChange': float(np.max(np.abs(weights - before)))}
