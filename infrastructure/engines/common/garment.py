"""Reference-derived confidence masks for explicitly requested plain dark garments."""
import numpy as np


def segment_dark_underwear(image):
    """Classify dark garment/skin pixels using only a matted reference view.

    This intentionally does not infer that a person wears a dark garment: callers
    must enable it only for a plain dark bandeau and briefs. Ambiguous pixels are
    unknown, not skin. Returns RGB labels (cloth, known, unused) and diagnostics.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError('Garment segmentation requires an RGBA reference view')
    solid = image[..., 3] > 192
    rows, columns = np.nonzero(solid.any(axis=1))[0], np.nonzero(solid.any(axis=0))[0]
    if not len(rows) or not len(columns):
        raise ValueError('The reference view has no foreground')
    top, bottom = int(rows[0]), int(rows[-1])
    height = max(bottom - top, 1)
    leg_columns = np.nonzero(solid[top + height // 2:bottom + 1].any(axis=0))[0]
    centre = (float(leg_columns[0]) + float(leg_columns[-1])) / 2
    x = np.arange(image.shape[1])[None, :]
    y = np.arange(image.shape[0])[:, None]
    region = solid & (y >= top + .15 * height) & (y <= top + .68 * height) & (np.abs(x - centre) <= .24 * height)
    rgb = image[..., :3].astype(np.float32)
    light = .2126 * rgb[..., 0] + .7152 * rgb[..., 1] + .0722 * rgb[..., 2]
    samples = light[region]
    if len(samples) < 128:
        raise ValueError('The reference garment region is too small')
    # The torso can contain several skin/shadow modes; a global Otsu split can
    # choose between those modes and miss a small dark garment entirely.
    skin_level = float(np.median(samples))
    dark = samples[samples <= skin_level * .55]
    bright = samples[samples >= skin_level * .8]
    if len(dark) < 32 or len(bright) < 32 or np.median(bright) - np.median(dark) < 35:
        raise ValueError('The reference does not separate a dark garment from skin')
    # Mark the ambiguous transition band unknown; no color claim is made there.
    separation = float(np.median(bright) - np.median(dark))
    threshold = float((np.median(bright) + np.median(dark)) / 2)
    margin = max(4., min(12., separation * .08))
    cloth = region & (light <= threshold - margin)
    skin = solid & (light >= threshold + margin)
    known = cloth | skin
    labels = np.zeros(image.shape, dtype=np.uint8)
    labels[..., 0] = cloth.astype(np.uint8) * 255
    labels[..., 1] = known.astype(np.uint8) * 255
    labels[..., 3] = image[..., 3]
    return labels, {'threshold': round(threshold, 2), 'separation': round(separation, 2), 'clothPixels': int(cloth.sum()), 'knownPixels': int(known.sum()), 'foregroundPixels': int(solid.sum())}


def propagate_surface(positions, faces, corners, bary, cloth_votes, skin_votes, unseen, rounds=8):
    """Extend unanimous labels across welded surface edges into unobserved texels only."""
    extent = max(float(np.ptp(positions, axis=0).max()), 1e-9)
    _, groups = np.unique(np.rint((positions - positions.min(axis=0)) / (extent * 1e-6)).astype(np.int64), axis=0, return_inverse=True)
    group_count = int(groups.max()) + 1
    corner_groups = groups[corners]
    cloth_weight = (bary * cloth_votes[:, None]).ravel()
    skin_weight = (bary * skin_votes[:, None]).ravel()
    cloth_sum = np.bincount(corner_groups.ravel(), weights=cloth_weight, minlength=group_count)
    skin_sum = np.bincount(corner_groups.ravel(), weights=skin_weight, minlength=group_count)
    total = cloth_sum + skin_sum
    ratio = cloth_sum / np.maximum(total, 1e-12)
    labels = np.full(group_count, -1, dtype=np.int8)
    labels[(total > .05) & (ratio >= .8)] = 1
    labels[(total > .05) & (ratio <= .2)] = 0
    tri = groups[faces]
    edges = np.unique(np.sort(np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]])), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    for _ in range(rounds):
        c = np.bincount(np.r_[edges[:, 0], edges[:, 1]], weights=np.r_[labels[edges[:, 1]] == 1, labels[edges[:, 0]] == 1], minlength=group_count)
        s = np.bincount(np.r_[edges[:, 0], edges[:, 1]], weights=np.r_[labels[edges[:, 1]] == 0, labels[edges[:, 0]] == 0], minlength=group_count)
        add_cloth = (labels < 0) & (c >= 2) & (s == 0)
        add_skin = (labels < 0) & (s >= 2) & (c == 0)
        if not (add_cloth.any() or add_skin.any()):
            break
        labels[add_cloth], labels[add_skin] = 1, 0
    texel_labels = labels[corner_groups]
    cloth = unseen & (texel_labels == 1).all(axis=1)
    skin = unseen & (texel_labels == 0).all(axis=1)
    return cloth, skin


def estimate_masks(pp, positions, uvs, faces, views, settings, size=1024, reliabilities=None):
    """Project segmented references onto the existing atlas, without mixing disagreement."""
    if reliabilities is None:
        reliabilities = [1.] * len(views)
    if len(reliabilities) != len(views) or not all(np.isfinite(value) and 0 <= value <= 1 for value in reliabilities):
        raise ValueError('One finite reliability between zero and one is required for each view')
    segmented = []
    diagnostics = []
    usable_reliabilities = []
    for view, reliability in zip(views, reliabilities):
        if reliability <= 0:
            diagnostics.append({'view': view.name, 'reliability': float(reliability), 'skipped': 'View alignment is unreliable'})
            continue
        try:
            labels, info = segment_dark_underwear(view.image)
        except ValueError as error:
            diagnostics.append({'view': view.name, 'reliability': float(reliability), 'skipped': str(error)})
            continue
        segmented.append(pp.View(labels, view.cam_to_world, view.fov_x, view.name))
        usable_reliabilities.append(reliability)
        diagnostics.append({'view': view.name, 'reliability': float(reliability), **info})
    if not segmented:
        raise ValueError('No aligned reference view separates the selected dark garments from skin')
    uv_xy = np.stack([uvs[:, 0] * size, uvs[:, 1] * size], axis=1)[faces]
    owner, bary = pp.rasterize(uv_xy, np.zeros((len(faces), 3)), (size, size))
    covered = owner >= 0
    face_ids = owner[covered]
    bary = bary[covered]
    corners = faces[face_ids]
    normals = pp.vertex_normals(positions, faces)
    points = (bary[:, :, None] * positions[corners]).sum(axis=1)
    directions = (bary[:, :, None] * normals[corners]).sum(axis=1)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    outward = pp.outward_sign(positions, faces)
    cloth_votes = np.zeros(len(points), np.float64)
    skin_votes = np.zeros(len(points), np.float64)
    for view, reliability in zip(segmented, usable_reliabilities):
        weight, color = pp.view_weights(points, directions, view, positions, faces, settings, outward)
        weight *= np.clip(color[:, 1] / 255., 0, 1) * reliability
        probability = np.clip(color[:, 0] / 255., 0, 1)
        cloth_votes += weight * probability
        skin_votes += weight * (1 - probability)
    total = cloth_votes + skin_votes
    fraction = cloth_votes / np.maximum(total, 1e-12)
    observed = total > .05
    cloth = observed & (fraction >= .8)
    skin = observed & (fraction <= .2)
    conflict = observed & ~(cloth | skin)
    inferred_cloth, inferred_skin = propagate_surface(positions, faces, corners, bary, cloth_votes, skin_votes, ~observed)
    cloth |= inferred_cloth
    skin |= inferred_skin
    unknown = ~(cloth | skin)
    result = {}
    for name, values in (('cloth', cloth), ('skin', skin), ('unknown', unknown)):
        result[name] = np.zeros((size, size), dtype=bool)
        result[name][covered] = values
    result['covered'] = covered
    result['owner'] = owner
    result['metrics'] = {'views': diagnostics, 'coveredTexels': int(covered.sum()), 'clothTexels': int(cloth.sum()), 'skinTexels': int(skin.sum()),
                         'unknownTexels': int(unknown.sum()), 'conflictingTexels': int(conflict.sum()), 'inferredClothTexels': int(inferred_cloth.sum()), 'inferredSkinTexels': int(inferred_skin.sum()), 'maskSize': size}
    return result


def _island_ids(faces, vertex_count):
    """UV-split vertex connectivity defines distinct atlas islands."""
    parent = np.arange(vertex_count, dtype=np.int64)
    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    for triangle in faces:
        a = root(int(triangle[0]))
        for vertex in triangle[1:]:
            b = root(int(vertex))
            if a != b:
                parent[b] = a
    return np.asarray([root(index) for index in range(vertex_count)], dtype=np.int64)


def clean_material_boundaries(painted, masks, faces):
    """Repair cross-material color contamination near a known boundary.

    Neighbor colors are read only from the same UV island and same material.
    Unknown pixels are never edited. Intended only for the explicitly selected
    plain-dark underwear path, after visibility-aware photo projection.
    """
    from PIL import Image
    from scipy import ndimage

    image = np.asarray(painted)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.shape[0] != image.shape[1]:
        raise ValueError('The painted albedo must be a square RGB or RGBA image')
    size = image.shape[0]
    def resize(values):
        if values.shape == (size, size):
            return values
        return np.asarray(Image.fromarray(values.astype(np.int32)).resize((size, size), Image.Resampling.NEAREST))
    cloth = resize(masks['cloth']).astype(bool)
    skin = resize(masks['skin']).astype(bool)
    unknown = resize(masks['unknown']).astype(bool)
    if np.any(cloth & skin) or np.any(unknown & (cloth | skin)):
        raise ValueError('Garment confidence masks must be disjoint')
    owner = masks['owner']
    components = _island_ids(faces, int(faces.max()) + 1)
    islands = np.full(owner.shape, -1, dtype=np.int32)
    covered = owner >= 0
    islands[covered] = components[faces[owner[covered], 0]].astype(np.int32)
    islands = resize(islands)
    pixels = image[..., :3].astype(np.float32)
    light = .2126 * pixels[..., 0] + .7152 * pixels[..., 1] + .0722 * pixels[..., 2]
    if not cloth.any() or not skin.any():
        return image.copy(), {'changedCloth': 0, 'changedSkin': 0, 'reason': 'Insufficient confident garment or skin samples'}
    cloth_level, skin_level = float(np.median(light[cloth])), float(np.median(light[skin]))
    if skin_level - cloth_level < 20:
        return image.copy(), {'changedCloth': 0, 'changedSkin': 0, 'reason': 'Projected garment and skin colors are not sufficiently separated'}
    threshold = (cloth_level + skin_level) / 2
    corrected = image.copy()
    changed_cloth = changed_skin = 0
    margin = max(2, round(size * .008))
    for island in np.unique(islands[cloth | skin]):
        if island < 0:
            continue
        rows, cols = np.nonzero((islands == island) & (cloth | skin))
        if not len(rows):
            continue
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        same = islands[r0:r1, c0:c1] == island
        c = cloth[r0:r1, c0:c1] & same
        s = skin[r0:r1, c0:c1] & same
        if not c.any() and not s.any():
            continue
        luma = light[r0:r1, c0:c1]
        dest = corrected[r0:r1, c0:c1]
        # Only correct the material seam neighborhood. Sampling uses donors on
        # this UV island, so neighboring islands cannot bleed into each other.
        for material, other, good, wrong, key in (
            (c, s, c & (luma < threshold), c & (luma >= threshold), 'cloth'),
            (s, c, s & (luma > threshold), s & (luma <= threshold), 'skin'),
        ):
            if not good.any() or not wrong.any():
                continue
            # A bright pixel inside confirmed plain-dark cloth is contamination
            # even when it lies beyond the seam neighborhood. Skin is changed
            # only near cloth so legitimate dark skin details remain intact.
            near_boundary = np.ones_like(wrong) if key == 'cloth' else (ndimage.distance_transform_edt(~other) <= margin if other.any() else np.zeros_like(wrong))
            bad = wrong & near_boundary
            if not bad.any():
                continue
            _, nearest = ndimage.distance_transform_edt(~good, return_indices=True)
            dest[bad, :3] = dest[nearest[0][bad], nearest[1][bad], :3]
            if key == 'cloth':
                changed_cloth += int(bad.sum())
            else:
                changed_skin += int(bad.sum())
    return corrected, {'changedCloth': changed_cloth, 'changedSkin': changed_skin, 'clothMedianLuma': round(cloth_level, 2),
                       'skinMedianLuma': round(skin_level, 2), 'boundaryRadiusPx': margin}
