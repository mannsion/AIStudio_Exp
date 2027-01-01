"""Transfer camera-visible palm references onto the authored skin atlas, on CPU."""
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, '/engine')
from palm_mapping import PalmMapping, camera_frame, target_landmarks_in_world


def raster_depth(points, triangles, bounds, resolution=768):
    """Orthographic camera depth for all triangles crossing this hand's window."""
    x0, x1, z0, z1 = bounds
    sx = (resolution - 1) / max(x1 - x0, 1e-12)
    sz = (resolution - 1) / max(z1 - z0, 1e-12)
    screen = np.column_stack(((points[:, 0] - x0) * sx, (points[:, 2] - z0) * sz))
    depth = np.full((resolution, resolution), -np.inf, np.float32)
    corners = screen[triangles]
    crossing = (corners[..., 0].max(1) >= 0) & (corners[..., 0].min(1) < resolution) & (corners[..., 1].max(1) >= 0) & (corners[..., 1].min(1) < resolution)
    for ids, tri in zip(triangles[crossing], corners[crossing]):
        lower = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        upper = np.minimum(np.ceil(tri.max(0)).astype(int) + 1, resolution)
        if np.any(upper <= lower):
            continue
        a, b, c = tri
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        x, y = np.meshgrid(np.arange(lower[0], upper[0]), np.arange(lower[1], upper[1]))
        w0 = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det
        w1 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        nearest = -(w0 * points[ids[0], 1] + w1 * points[ids[1], 1] + w2 * points[ids[2], 1])
        region = depth[lower[1]:upper[1], lower[0]:upper[0]]
        np.maximum(region, np.where(inside, nearest, -np.inf), out=region)
    return depth, sx, sz


def paint_side(atlas, positions, triangles, uvs, weights, anchors, target_points, ref_points, reference, side, trace=None, camera=None):
    """Paint only camera-facing, visible surface samples inside valid landmark cells."""
    if camera is not None:
        center, basis, _ = camera_frame(camera)
        positions = (positions - center) @ basis
        anchors = (anchors - center) @ basis
        target_points = (target_points - center) @ basis
    mapping = PalmMapping(target_points[:, [0, 2]] * np.array([1, -1]), ref_points)
    window = np.vstack((anchors, target_points))
    span = np.ptp(window[:, [0, 2]], axis=0)
    padding = np.maximum(span * .12, 1e-6)
    bounds = (float(window[:, 0].min() - padding[0]), float(window[:, 0].max() + padding[0]),
              float(window[:, 2].min() - padding[1]), float(window[:, 2].max() + padding[1]))
    depth, sx, sz = raster_depth(positions, triangles, bounds)
    # Adjacent sample pixels at silhouettes should not expose the back surface.
    depth = ndimage.maximum_filter(depth, size=3, mode='constant', cval=-np.inf)
    xyz = positions[triangles]
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    length = np.linalg.norm(normals, axis=1)
    facing = np.divide(-normals[:, 1], np.maximum(length, 1e-12))
    # MPFB distributes palm weights across forearm, hand and fingers; even
    # a modest positive hand weight identifies membership. The landmark hull,
    # face orientation and depth test constrain where that membership can paint.
    selected = (weights[triangles, side].max(axis=1) > 1e-6) & (facing > .1)
    size = atlas.shape[0]
    color = np.zeros_like(atlas, dtype=np.float32)
    opacity = np.zeros(atlas.shape[:2], dtype=np.float32)
    rgba = np.asarray(reference.convert('RGBA'), dtype=np.float32) / 255
    height, width = rgba.shape[:2]
    for face in np.nonzero(selected)[0]:
        tri = uvs[face] * np.array([size, -size]) + np.array([0, size])
        lower = np.maximum(np.floor(tri.min(0) - .5).astype(int), 0)
        upper = np.minimum(np.ceil(tri.max(0) + .5).astype(int), size)
        if np.any(upper <= lower):
            continue
        a, b, c = tri
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        px, py = np.meshgrid(np.arange(lower[0], upper[0]) + .5, np.arange(lower[1], upper[1]) + .5)
        b0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
        b1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
        b2 = 1 - b0 - b1
        interior = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
        if not interior.any():
            continue
        rows, cols = np.nonzero(interior)
        bary = np.column_stack((b0[interior], b1[interior], b2[interior]))
        points = bary @ xyz[face]
        hand_weight = bary @ weights[triangles[face], side]
        uv_ref, legal = mapping.project(points[:, [0, 2]] * np.array([1, -1]))
        screen_x = np.rint((points[:, 0] - bounds[0]) * sx).astype(int)
        screen_z = np.rint((points[:, 2] - bounds[2]) * sz).astype(int)
        inside = (screen_x >= 0) & (screen_x < depth.shape[1]) & (screen_z >= 0) & (screen_z < depth.shape[0])
        q = np.nonzero(inside)[0]
        visible = np.zeros(len(points), bool)
        tolerance = max(bounds[1] - bounds[0], bounds[3] - bounds[2]) * .004
        visible[q] = np.isfinite(depth[screen_z[q], screen_x[q]]) & (-points[q, 1] >= depth[screen_z[q], screen_x[q]] - tolerance)
        valid = legal & visible & (hand_weight > 1e-6) & (uv_ref[:, 0] >= 0) & (uv_ref[:, 0] <= 1) & (uv_ref[:, 1] >= 0) & (uv_ref[:, 1] <= 1)
        ids = np.nonzero(valid)[0]
        if not len(ids):
            continue
        xy = uv_ref[ids] * np.array([width - 1, height - 1])
        sampled = np.column_stack([ndimage.map_coordinates(rgba[..., channel], [xy[:, 1], xy[:, 0]], order=1, mode='constant', cval=0) for channel in range(4)])
        keep = sampled[:, 3] > .95
        ids, sampled = ids[keep], sampled[keep]
        if not len(ids):
            continue
        r, c = rows[ids] + lower[1], cols[ids] + lower[0]
        color[r, c] = sampled[:, :3]
        opacity[r, c] = np.clip((facing[face] - .1) / .4, 0, 1) * sampled[:, 3]
    mask = opacity > 0
    if not mask.any():
        return atlas, {'paintedTexels': 0, 'foldedCells': mapping.folded, 'reason': 'No non-reflected visible palm samples'}
    # Match only overall colour; keep source pores/creases rather than blurring them.
    shift = np.clip(np.median(atlas[mask] - color[mask], axis=0), -.08, .08)
    color = np.clip(color + shift, 0, 1)
    feather = np.clip(ndimage.distance_transform_edt(mask) / max(2, size * .002), 0, 1)
    alpha = opacity * feather
    if trace is not None:
        trace.update(alpha=alpha, sampled=color, offset=shift)
    out = atlas * (1 - alpha[..., None]) + color * alpha[..., None]
    return out, {'paintedTexels': int(mask.sum()), 'foldedCells': mapping.folded,
                 'meanOpacity': float(alpha[mask].mean()), 'colourOffset': [float(v) for v in shift]}


def main():
    with open(sys.argv[1]) as handle:
        args = json.load(handle)
    started = time.monotonic()
    data = np.load(args['mesh'])
    with open(args['handmarks']) as handle:
        landmarks = json.load(handle)
    with open(args['cameras']) as handle:
        cameras = json.load(handle)
    with Image.open(args['skin']) as source:
        native = source.convert('RGB')
    size = int(args.get('size') or native.width)
    if native.width != native.height or size < 64 or size > 8192:
        raise ValueError('Skin atlas must be square, with output size from 64 to 8192')
    if size != native.width:
        native = native.resize((size, size), Image.Resampling.LANCZOS)
    atlas = np.asarray(native, dtype=np.float32) / 255
    reports = {}
    for index, name in enumerate(('left', 'right')):
        entry = landmarks.get(name, {})
        path = args.get(name)
        if not entry.get('available') or not path or not os.path.exists(path):
            reports[name] = {'paintedTexels': 0, 'reason': 'Hand reference or landmarks unavailable'}
            continue
        camera = cameras.get('handDetail' + name.capitalize())
        if not camera or 'targetPoints' not in entry or entry.get('targetSize') != [camera.get('width'), camera.get('height')]:
            reports[name] = {'paintedTexels': 0, 'reason': 'Target render, landmarks or matching camera unavailable'}
            continue
        target = target_landmarks_in_world(entry['targetPoints'], camera)
        with Image.open(path) as ref:
            atlas, reports[name] = paint_side(atlas, data['positions'], data['triangles'], data['uv'], data['weights'],
                                               data['anchors'][index], target, entry['points'], ref, index, camera=camera)
    Image.fromarray((np.clip(atlas, 0, 1) * 255 + .5).astype(np.uint8), 'RGB').save(args['output'])
    with open(args['metrics'], 'w') as handle:
        json.dump({'hands': reports, 'size': size, 'seconds': round(time.monotonic() - started, 2)}, handle)


if __name__ == '__main__':
    main()
