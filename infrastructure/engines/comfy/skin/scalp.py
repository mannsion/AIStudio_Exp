"""Blend a detailed head base into verified lower-neck skin."""
import numpy as np
from scipy import ndimage


def head_base_weight(y, neck_base, head_height):
    """Zero below the selected cutoff and reach one continuously above the neck."""
    t = np.clip((y - (neck_base - .08 * head_height)) / max(.10 * head_height, 1e-8), 0, 1)
    return t * t * (3 - 2 * t)


def directional_offsets(normal, offsets):
    """Interpolate neck sectors smoothly, fading to their mean at the crown."""
    normal = np.asarray(normal)
    weights = np.stack([np.maximum(normal[:, 2], 0), np.maximum(-normal[:, 2], 0),
                        np.maximum(normal[:, 0], 0), np.maximum(-normal[:, 0], 0)], axis=1)
    total = weights.sum(axis=1)
    strength = np.clip(total / .25, 0, 1)
    strength = strength * strength * (3 - 2 * strength)
    weights = weights / np.maximum(total[:, None], 1e-8) * strength[:, None] + (1 - strength[:, None]) * .25
    return weights @ np.asarray(offsets)


def neck_balance_offsets(native, bald, rows, columns, position, normal, center_x, neck_base, head_height, head_width):
    ring = ((position[:, 1] > neck_base - .08 * head_height) &
            (position[:, 1] < neck_base - .025 * head_height) &
            (np.abs(position[:, 0] - center_x) < .30 * head_width))
    sectors = (normal[:, 2] > .3, normal[:, 2] < -.3, normal[:, 0] > .3, normal[:, 0] < -.3)
    offsets, samples, colors = [], [], []
    for sector in sectors:
        selected = ring & sector
        original = native[rows[selected], columns[selected]]
        base = bald[rows[selected], columns[selected]]
        valid = np.isfinite(original).all(axis=1) & np.isfinite(base).all(axis=1) & (original.mean(axis=1) > .08) & (base.mean(axis=1) > .08)
        difference = original[valid] - base[valid]
        if len(difference) < 32:
            raise ValueError('The lower-neck ring has insufficient skin samples in a sector')
        center = np.median(difference, axis=0)
        inliers = np.max(np.abs(difference - center), axis=1) < .12
        if int(inliers.sum()) < 32:
            raise ValueError('The lower-neck ring has insufficient consistent skin samples')
        offsets.append(np.median(difference[inliers], axis=0))
        colors.append(np.median(original[valid][inliers], axis=0))
        samples.append(np.flatnonzero(selected)[valid][inliers])
    offsets = np.asarray(offsets)
    center = np.median(offsets, axis=0)
    if np.max(np.abs(offsets - center)) > .18:
        raise ValueError('The lower-neck ring has inconsistent sector colors')
    field = directional_offsets(normal, offsets)
    residuals, gamut = [], []
    for selected in samples:
        original = native[rows[selected], columns[selected]]
        base = bald[rows[selected], columns[selected]]
        raw = base + field[selected]
        corrected = np.clip(raw, 0, 1)
        residuals.append(np.median(original - corrected, axis=0))
        gamut.append(float(np.any((raw < 0) | (raw > 1), axis=1).mean()))
    if np.max(np.abs(residuals)) > .03 or max(gamut) > .05:
        raise ValueError('The lower-neck color correction cannot match the boundary within gamut')
    return offsets, np.asarray(colors), {'sectorOffsets': offsets.tolist(), 'sectorColors': np.asarray(colors).tolist(), 'sectorResiduals': np.asarray(residuals).tolist(), 'sectorGamutFractions': gamut}


def surface_low_frequency(points, uv, faces, base, head_height, valid=None):
    """Diffuse base color on a seam-welded manifold head, never across UV charts."""
    points = np.asarray(points, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    used = np.unique(faces.reshape(-1))
    scale = max(float(np.ptp(points[used], axis=0).max()) * 1e-6, 1e-9)
    _, physical = np.unique(np.round(points / scale).astype(np.int64), axis=0, return_inverse=True)
    parent = np.arange(len(points))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    groups = {}
    for triangle in faces:
        a, b, c = points[triangle]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        for index in range(3):
            x, y = int(triangle[index]), int(triangle[(index + 1) % 3])
            if physical[x] == physical[y]:
                continue
            if physical[x] > physical[y]:
                x, y = y, x
            groups.setdefault((int(physical[x]), int(physical[y])), []).append((x, y, normal))
    welded_edges = 0
    for entries in groups.values():
        if len(entries) != 2 or np.dot(entries[0][2], entries[1][2]) < .5:
            continue
        first, second = entries
        for left, right in ((first[0], second[0]), (first[1], second[1])):
            a, b = find(left), find(right)
            if a != b:
                parent[b] = a
                welded_edges += 1
    roots = np.asarray([find(int(index)) for index in used])
    _, inverse = np.unique(roots, return_inverse=True)
    vertex_group = np.full(len(points), -1, dtype=np.int64)
    vertex_group[used] = inverse
    count = int(inverse.max()) + 1
    # Sample slightly inside a real triangle so a UV boundary never reads an unrelated gutter.
    sample_uv = uv.copy()
    assigned = np.zeros(len(points), dtype=bool)
    pixel = 1.5 / max(base.shape[:2])
    for triangle in faces:
        center = uv[triangle].mean(axis=0)
        for vertex in triangle:
            if assigned[vertex]:
                continue
            direction = center - uv[vertex]
            distance = np.linalg.norm(direction)
            sample_uv[vertex] += direction * min(.25, pixel / max(distance, 1e-12))
            assigned[vertex] = True
    coords = [(1 - sample_uv[used, 1]) * base.shape[0] - .5, sample_uv[used, 0] * base.shape[1] - .5]
    samples = np.stack([ndimage.map_coordinates(base[..., channel], coords, order=1, mode='nearest') for channel in range(3)], axis=-1)
    accepted = np.ones(len(used), dtype=np.float64) if valid is None else np.asarray(valid, dtype=bool)[used].astype(np.float64)
    totals = np.bincount(inverse, minlength=count)
    fallback = np.zeros((count, 3), dtype=np.float64)
    np.add.at(fallback, inverse, samples)
    fallback /= totals[:, None]
    values = np.zeros((count, 4), dtype=np.float64)
    np.add.at(values[:, :3], inverse, samples * accepted[:, None])
    np.add.at(values[:, 3], inverse, accepted)
    values /= totals[:, None]
    group_points = np.zeros((count, 3), dtype=np.float64)
    np.add.at(group_points, inverse, points[used])
    group_points /= np.bincount(inverse, minlength=count)[:, None]
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(vertex_group[edges], axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    if not len(edges):
        raise ValueError('The head has no usable surface adjacency')
    lengths = np.linalg.norm(group_points[edges[:, 0]] - group_points[edges[:, 1]], axis=1)
    median = float(np.median(lengths[lengths > 1e-12]))
    if not np.isfinite(median) or median <= 0:
        raise ValueError('The head has invalid surface edge lengths')
    steps = min(256, max(1, int(np.ceil((.01 * head_height / median) ** 2))))
    a, b = edges[:, 0], edges[:, 1]
    edge_weight = 1 / np.maximum(lengths, median * .1)
    degree = np.bincount(np.r_[a, b], weights=np.r_[edge_weight, edge_weight], minlength=count)
    for _ in range(steps):
        neighbors = np.stack([np.bincount(np.r_[a, b], weights=np.r_[values[b, channel] * edge_weight, values[a, channel] * edge_weight], minlength=count) for channel in range(4)], axis=-1)
        values = .5 * values + .5 * neighbors / np.maximum(degree[:, None], 1e-12)
    supported = values[:, 3] > 1e-8
    smoothed = fallback.copy()
    smoothed[supported] = values[supported, :3] / values[supported, 3, None]
    result = np.zeros((len(points), 3), dtype=np.float32)
    result[used] = smoothed[inverse]
    return result, {'weldedSeamVertices': welded_edges, 'surfaceVertices': count, 'iterations': steps, 'medianEdge': median, 'targetScaleHeight': .01, 'excludedFeatureVertices': int((accepted == 0).sum()), 'unsupportedSurfaceVertices': int((~supported).sum())}


def head_low_frequency_target(position, normal, neck_base, head_height, neck_colors, forehead):
    """Interpolate verified neck sectors toward registered forehead skin in 3D."""
    neck = directional_offsets(normal, neck_colors)
    t = np.clip((position[:, 1] - neck_base) / max(.55 * head_height, 1e-8), 0, 1)
    t = t * t * (3 - 2 * t)
    # Posterior neck and lower occiput share the measured neck sector, not the
    # forehead. Transition toward the forehead only as the surface rises toward
    # the crown; blend continuously around the sides of the head.
    back = np.clip(-normal[:, 2], 0, 1)
    back = back * back * (3 - 2 * back)
    posterior = np.clip((position[:, 1] - neck_base - .20 * head_height) / max(.35 * head_height, 1e-8), 0, 1)
    posterior = posterior * posterior * (3 - 2 * posterior)
    t = t * (1 - back) + posterior * back
    return neck * (1 - t[:, None]) + np.asarray(forehead)[None, :] * t[:, None]


def _triangle_grid(triangle_uv, size, padding):
        x = triangle_uv[:, 0] * size
        y = (1 - triangle_uv[:, 1]) * size
        c0, c1 = max(int(np.floor(x.min() - padding)), 0), min(int(np.ceil(x.max() + padding)), size)
        r0, r1 = max(int(np.floor(y.min() - padding)), 0), min(int(np.ceil(y.max() + padding)), size)
        determinant = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if c1 <= c0 or r1 <= r0 or abs(determinant) < 1e-12:
            return None
        gx, gy = np.meshgrid(np.arange(c0, c1) + .5, np.arange(r0, r1) + .5)
        a = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / determinant
        b = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / determinant
        bary = np.stack([a, b, 1 - a - b], axis=-1)
        inside = np.all(bary >= 0, axis=-1)
        lengths = np.array([np.hypot(x[1] - x[2], y[1] - y[2]), np.hypot(x[2] - x[0], y[2] - y[0]), np.hypot(x[0] - x[1], y[0] - y[1])])
        altitude = abs(determinant) / np.maximum(lengths, 1e-12)
        near = np.all(bary * altitude >= -padding, axis=-1)
        return r0, r1, c0, c1, bary, inside, near


def rasterize_occupancy(uv, faces, size):
    """Mark skin pixels using the same pixel-center rule as head painting."""
    occupied = np.zeros((size, size), dtype=bool)
    for triangle in np.asarray(faces, dtype=np.int64):
        grid = _triangle_grid(uv[triangle], size, 0)
        if grid is not None:
            r0, r1, c0, c1, _, inside, _ = grid
            occupied[r0:r1, c0:c1] |= inside
    return occupied


def cervical_detail_weight(position, normal, neck_base, head_height):
    """Select posterior cervical skin, with smooth boundaries below the hairline."""
    def smooth(value):
        t = np.clip(value, 0, 1)
        return t * t * (3 - 2 * t)
    height = (position[:, 1] - neck_base) / max(head_height, 1e-8)
    return smooth((height - .05) / .05) * smooth((.27 - height) / .05) * smooth((-normal[:, 2] - .70) / .20)


def apply_surface_correction(albedo, native, base, head_mask, occupied, uv, faces, correction, vertex_weight, padding=4, native_low=None, base_low=None, detail_weight=None):
    """Paint all head interiors first, then pad only unoccupied UV texels."""
    size = albedo.shape[0]
    if albedo.shape != base.shape or albedo.shape != (size, size, 3) or occupied.shape != (size, size):
        raise ValueError('Invalid head correction atlas dimensions')
    visited = np.zeros((size, size), dtype=bool)
    painted = gutters = clipped = 0
    for gutter_pass in (False, True):
      for triangle in np.asarray(faces, dtype=np.int64):
        grid = _triangle_grid(uv[triangle], size, padding if gutter_pass else 0)
        if grid is None:
            continue
        r0, r1, c0, c1, bary, inside, near = grid
        local_occupied = occupied[r0:r1, c0:c1]
        local_visited = visited[r0:r1, c0:c1]
        gutter = near & ~inside & ~local_occupied
        take = (gutter if gutter_pass else inside) & ~local_visited
        if not np.any(take):
            continue
        rr, cc = np.nonzero(take)
        rr, cc = rr + r0, cc + c0
        shares = np.maximum(bary[take], 0)
        shares /= np.maximum(shares.sum(axis=1, keepdims=True), 1e-12)
        delta = shares @ correction[triangle]
        fade = shares @ vertex_weight[triangle]
        is_gutter = gutter[take]
        original = albedo[rr, cc].copy()
        native_color = native[rr, cc].copy()
        base_color = base[rr, cc].copy()
        if np.any(is_gutter):
            coords = shares[is_gutter] @ uv[triangle]
            direction = uv[triangle].mean(axis=0) - coords
            lengths = np.linalg.norm(direction, axis=1)
            coords += direction * np.minimum(.25, (1.5 / size) / np.maximum(lengths, 1e-12))[:, None]
            sample = [(1 - coords[:, 1]) * size - .5, coords[:, 0] * size - .5]
            native_color[is_gutter] = np.stack([ndimage.map_coordinates(native[..., channel], sample, order=1, mode='nearest') for channel in range(3)], axis=-1)
            base_color[is_gutter] = np.stack([ndimage.map_coordinates(base[..., channel], sample, order=1, mode='nearest') for channel in range(3)], axis=-1)
            original[is_gutter] = native_color[is_gutter] * (1 - fade[is_gutter, None]) + base_color[is_gutter] * fade[is_gutter, None]
        fade[~is_gutter] = head_mask[rr[~is_gutter], cc[~is_gutter]]
        values = original + fade[:, None] * delta
        if detail_weight is not None:
            if native_low is None or base_low is None:
                raise ValueError('Cervical detail requires both surface low-frequency fields')
            detail = shares @ detail_weight[triangle]
            residual = native_color - base_color + shares @ (base_low[triangle] - native_low[triangle])
            values += (fade * detail)[:, None] * residual
        clipped += int(np.any((values < 0) | (values > 1), axis=1).sum())
        albedo[rr, cc] = np.clip(values, 0, 1)
        visited[rr, cc] = True
        painted += len(rr)
        gutters += int(is_gutter.sum())
    if not painted or clipped / painted > .05:
        raise ValueError('Head surface correction has invalid coverage or exceeds RGB gamut')
    return {'paintedTexels': painted, 'gutterTexels': gutters, 'gamutFraction': clipped / painted}


def physical_seam_pairs(points, uv, faces, size, *, minimum_y=None, with_positions=False):
    """Pair interior samples on manifold UV-split edges with compatible normals."""
    points, uv = np.asarray(points, dtype=np.float64), np.asarray(uv, dtype=np.float64)
    faces = np.asarray(faces)
    used = np.unique(faces.reshape(-1))
    scale = max(float(np.ptp(points[used], axis=0).max()) * 1e-6, 1e-9)
    _, inverse = np.unique(np.round(points / scale).astype(np.int64), axis=0, return_inverse=True)
    groups = {}
    for triangle in faces:
        a, b, c = points[triangle]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-12:
            continue
        normal /= length
        for index in range(3):
            x, y = int(triangle[index]), int(triangle[(index + 1) % 3])
            if inverse[x] == inverse[y]:
                continue
            if inverse[x] > inverse[y]:
                x, y = y, x
            groups.setdefault((int(inverse[x]), int(inverse[y])), []).append((uv[x], uv[y], normal, points[x], points[y]))
    pairs = []
    for entries in groups.values():
        if len(entries) != 2:
            continue
        first, second = entries
        if np.dot(first[2], second[2]) < .5 or (np.allclose(first[0], second[0], atol=1e-7) and np.allclose(first[1], second[1], atol=1e-7)):
            continue
        for t in (.25, .5, .75):
            position = first[3] * (1 - t) + first[4] * t
            if minimum_y is not None and position[1] < minimum_y:
                continue
            pair = []
            for entry in entries:
                coord = entry[0] * (1 - t) + entry[1] * t
                pair.append(((1 - float(coord[1])) * size - .5, float(coord[0]) * size - .5))
            pairs.append((tuple(pair), position) if with_positions else tuple(pair))
    return pairs


def seam_error(image, pairs, mask=None):
    """Measure bilinear UV seam differences and distinguish missing support."""
    if not pairs:
        return {'samples': 0, 'unsupported': 0, 'p95': 0., 'max': 0.}
    coords = np.asarray(pairs, dtype=np.float64)
    support = np.ones(len(coords), dtype=bool)
    if mask is not None:
        for side in (0, 1):
            support &= ndimage.map_coordinates(mask, [coords[:, side, 0], coords[:, side, 1]], order=1, mode='constant') > .95
    colors = [np.stack([ndimage.map_coordinates(image[..., channel], [coords[:, side, 0], coords[:, side, 1]], order=1, mode='nearest') for channel in range(3)], axis=-1) for side in (0, 1)]
    differences = np.max(np.abs(colors[0] - colors[1]), axis=1)[support]
    return {'samples': int(support.sum()), 'unsupported': int((~support).sum()),
            'p95': float(np.quantile(differences, .95)) if len(differences) else 0., 'max': float(differences.max()) if len(differences) else 0.}


