"""Reference projection using the upstream visibility model and mesh-connected confidence feathering."""
from dataclasses import replace
import numpy as np
from scipy.sparse import coo_matrix
from PIL import Image


def surface_graph(positions, faces):
    """One graph over welded geometric vertices, including across UV seams."""
    _, weld = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    corners = weld[faces]
    count = int(weld.max()) + 1
    edges = np.concatenate((corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]))
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count))
    return corners, ((adjacency + adjacency.T) > 0).astype(np.float64).tocsr()


def surface_confidence(corners, adjacency, texel_face, bary, weight, iterations=8):
    """Feather confidence on welded surface edges; never increase a texel's measured visibility."""
    count = adjacency.shape[0]
    total = np.zeros(count, dtype=np.float64)
    mass = np.zeros(count, dtype=np.float64)
    for k in range(3):
        np.add.at(total, corners[texel_face, k], weight * bary[:, k])
        np.add.at(mass, corners[texel_face, k], bary[:, k])
    values = total / np.maximum(mass, 1e-12)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    for _ in range(iterations):
        values = (values + adjacency @ values) / np.maximum(degree + 1, 1)
    feathered = (bary * values[corners[texel_face]]).sum(axis=1)
    return np.minimum(weight, np.clip(feathered, 0, 1))


def surface_palette_offset(corners, adjacency, texel_face, bary, own, photo, strength, skin):
    """Match photo colour locally to the base, without crossing cloth/unknown surface labels."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import cg
    count = adjacency.shape[0]
    sample = skin & (strength >= .7) & (own.mean(axis=1) >= 70) & (photo.mean(axis=1) >= 70)
    result = np.zeros((len(strength), 3), dtype=np.float32)
    if sample.sum() < 500:
        return result
    gap = photo - own
    typical = np.median(gap[sample], axis=0)
    deviation = np.linalg.norm(gap - typical, axis=1)
    limit = max(float(np.median(deviation[sample])) * 4.4478, 1.0)
    sample &= deviation <= limit
    skin_mass = np.zeros(count)
    all_mass = np.zeros(count)
    seen = np.zeros(count)
    total = np.zeros((count, 3))
    for k in range(3):
        vertices = corners[texel_face, k]
        share = bary[:, k]
        np.add.at(all_mass, vertices, share)
        np.add.at(skin_mass, vertices[skin], share[skin])
        np.add.at(seen, vertices[sample], share[sample])
        np.add.at(total, vertices[sample], share[sample, None] * gap[sample])
    skin_vertex = (all_mass > 0) & (skin_mass / np.maximum(all_mass, 1e-12) >= .95)
    selector = diags(skin_vertex.astype(np.float64))
    skin_edges = selector @ adjacency @ selector
    degree = np.asarray(skin_edges.sum(axis=1)).ravel()
    known = skin_vertex & (seen > .5)
    hold = known.astype(np.float64) * .05
    target = total / np.maximum(seen[:, None], 1e-12)
    system = (diags(degree + hold + 1e-5) - skin_edges).tocsr()
    field = np.zeros((count, 3))
    for channel in range(3):
        field[:, channel], info = cg(system, hold * target[:, channel], maxiter=1500, rtol=1e-5)
        if info != 0 or not np.isfinite(field[:, channel]).all():
            return result
    result[skin] = np.clip((bary[skin, :, None] * field[corners[texel_face[skin]]]).sum(axis=1), -20, 20)
    return result


def align_views(pp, positions, uvs, faces, texture, views):
    """Use bounded silhouette transforms; do not warp anatomy to image-feature matches."""
    import cv2
    from image_to_3dlab import view_align
    aligned, reports, reliability = [], [], {}
    for view in views:
        image = view.image
        height, width = image.shape[:2]
        seen, _ = view_align.render_own_paint(positions, uvs, faces, texture, view, ((0, 1, 2), (1, 1, 1)), 1.0)
        max_shift = max(1, round(view_align.MAX_SHIFT_PX * width / view_align.REFERENCE_WIDTH))
        fit = view_align.fit_outline(seen, image[..., 3] > 127, max_shift=max_shift)
        # A low-overlap silhouette is not evidence that local image features should move.
        use_fit = fit.iou_after >= .8 and fit.iou_after > fit.iou_before
        if use_fit:
            cy, cx = np.argwhere(seen).mean(axis=0)
            scale = fit.scale
            inverse = np.array([[scale, 0, cx * (1 - scale) + fit.dx], [0, scale, cy * (1 - scale) + fit.dy]])
            image = cv2.warpAffine(image, inverse, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        overlap = float(fit.iou_after if use_fit else fit.iou_before)
        # A poorly registered view still contributes weakly; it cannot dominate a clean view.
        confidence = float(np.clip((overlap - .55) / .35, 0.0, 1.0))
        aligned.append(pp.View(image, view.cam_to_world, view.fov_x, view.name))
        reports.append({'view': view.name, 'overlap': round(overlap, 4), 'confidence': round(confidence, 4), 'silhouetteAdjusted': bool(use_fit)})
        reliability[view.name] = confidence
    return aligned, reports, reliability


def island_gutter(image, weight, face_of, faces, steps):
    """Extend each UV island only into unambiguous neighboring gutter pixels."""
    from garment import _island_ids
    covered = face_of >= 0
    components = _island_ids(faces, int(faces.max()) + 1)
    labels = np.full(face_of.shape, -1, dtype=np.int32)
    labels[covered] = components[faces[face_of[covered], 0]]
    output = image.copy()
    weights = weight.copy()
    filled = covered & (weights > 0)
    height, width = labels.shape
    for _ in range(steps):
        owner = np.full_like(labels, -1)
        conflict = np.zeros_like(covered)
        source_y = np.full_like(labels, -1)
        source_x = np.full_like(labels, -1)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sy = slice(max(0, -dy), min(height, height - dy))
            sx = slice(max(0, -dx), min(width, width - dx))
            ty = slice(max(0, dy), min(height, height + dy))
            tx = slice(max(0, dx), min(width, width + dx))
            incoming = labels[sy, sx]
            valid = (incoming >= 0) & (labels[ty, tx] < 0)
            target_owner = owner[ty, tx]
            conflict[ty, tx] |= valid & (target_owner >= 0) & (target_owner != incoming)
            target_owner[valid & (target_owner < 0)] = incoming[valid & (target_owner < 0)]
            has_colour = valid & filled[sy, sx] & (source_y[ty, tx] < 0)
            yy, xx = np.nonzero(has_colour)
            source_y[ty, tx][yy, xx] = yy + max(0, -dy)
            source_x[ty, tx][yy, xx] = xx + max(0, -dx)
        grow = (labels < 0) & (owner >= 0) & ~conflict
        labels[grow] = owner[grow]
        use = grow & (source_y >= 0)
        yy, xx = np.nonzero(use)
        sy, sx = source_y[use], source_x[use]
        output[yy, xx, :3] = output[sy, sx, :3]
        weights[yy, xx] = weights[sy, sx]
        filled[use] = True
    return output, weights


def paint(pp, texture, positions, uvs, faces, views, settings, reliabilities, masks=None):
    """Keep unseen base intact, match photos to its local palette, and feather on the surface."""
    original_weights = pp.view_weights
    def weighted(points, normals, view, view_positions, view_faces, current_settings=None, outward=None):
        weight, rgb = original_weights(points, normals, view, view_positions, view_faces, current_settings, outward)
        return weight * reliabilities.get(view.name, 0.0), rgb
    try:
        pp.view_weights = weighted
        raw, weights = pp.paint_texture(texture, positions, uvs, faces, views, 1.0, frame=pp.IDENTITY_FRAME if hasattr(pp, 'IDENTITY_FRAME') else ((0, 1, 2), (1, 1, 1)),
                                        settings=replace(settings, align=False, match_colour=False, local_colour=False))
    finally:
        pp.view_weights = original_weights
    height, width = texture.shape[:2]
    uv_xy = np.stack([uvs[:, 0] * width, uvs[:, 1] * height], axis=1)[faces]
    face_of, bary_all = pp.rasterize(uv_xy, np.zeros((len(faces), 3)), (height, width))
    covered = face_of >= 0
    index = np.flatnonzero(covered.ravel())
    texel_face, bary = face_of[covered], bary_all[covered]
    strength = weights.ravel()[index].astype(np.float64)
    if masks is not None:
        unknown = np.asarray(Image.fromarray(masks['unknown'].astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST), dtype=bool)
        skin_map = np.asarray(Image.fromarray(masks['skin'].astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST), dtype=bool)
        strength[unknown.ravel()[index]] = 0
        skin = skin_map.ravel()[index]
    else:
        skin = np.zeros(len(index), dtype=bool)
    own = texture.reshape(-1, texture.shape[2])[index, :3].astype(np.float64)
    blended = raw.reshape(-1, raw.shape[2])[index, :3].astype(np.float64)
    photo = own + (blended - own) / np.maximum(strength[:, None], 1e-6)
    corners, adjacency = surface_graph(positions, faces)
    offset = surface_palette_offset(corners, adjacency, texel_face, bary, own, photo, strength, skin)
    feathered = surface_confidence(corners, adjacency, texel_face, bary, strength)
    ratio = feathered / np.maximum(strength, 1e-6)
    out = texture.copy()
    flat = out.reshape(-1, out.shape[2])
    flat[index, :3] = np.clip(np.rint(own + (blended - own - strength[:, None] * offset) * ratio[:, None]), 0, 255).astype(np.uint8)
    actual = np.zeros(height * width, dtype=np.float32)
    actual[index] = feathered
    # Ambiguous gutter pixels between islands remain untouched.
    out, actual = island_gutter(out, actual.reshape(height, width), face_of, faces, settings.gutter_px)
    return out, actual, {'surfaceConfidenceMean': round(float(feathered.mean()), 6), 'skinColourOffsetMean': round(float(np.abs(offset[skin]).mean()), 4) if skin.any() else 0.0, 'skinTexels': int(skin.sum()), 'unknownPreservedTexels': int(unknown.sum()) if masks is not None else 0}
