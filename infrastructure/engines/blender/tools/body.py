"""Where the body's joints are, measured from the mesh itself. A person stands in T-pose or A-pose, head up (+Z in Blender), facing -Y. Sizes are never assumed
beyond what any figure shares: every landmark comes from slices through the mesh, so a stylized figure's big head or long legs land right."""
import numpy as np


def slices(points, axis, low, high, count):
    """For `count` windows along `axis`: the points in each window."""
    edges = np.linspace(low, high, count + 1)
    index = np.clip(np.searchsorted(edges, points[:, axis]) - 1, 0, count - 1)
    inside = (points[:, axis] >= low) & (points[:, axis] <= high)
    return [points[inside & (index == i)] for i in range(count)], (edges[:-1] + edges[1:]) / 2


def spans(values, gap):
    """The runs of a set of 1-D values separated by more than `gap`."""
    if not len(values):
        return []
    ordered = np.sort(values)
    breaks = np.nonzero(np.diff(ordered) > gap)[0]
    starts = np.concatenate(([ordered[0]], ordered[breaks + 1]))
    ends = np.concatenate((ordered[breaks], [ordered[-1]]))
    return list(zip(starts, ends))


def on_surface(points, faces, count=600000):
    """Points spread over a mesh's surface by area: a low-poly mesh measures like a dense one."""
    corners = points[faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    rng = np.random.default_rng(2)
    picked = rng.choice(len(faces), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    chosen = corners[picked]
    return chosen[:, 0] + (chosen[:, 1] - chosen[:, 0]) * u[:, None] + (chosen[:, 2] - chosen[:, 0]) * v[:, None]


def measure(points, faces=None, *, leg_sampling_height=None):
    """The landmarks of a figure as heights and reaches; points are Nx3 in Blender's frame, feet at the lowest Z. With its triangles, measured over its surface rather than its vertices."""
    if faces is not None:
        points = np.concatenate([points, on_surface(points, faces)])
    low, high = points.min(axis=0), points.max(axis=0)
    size = high - low
    height = size[2]
    leg_height = height if leg_sampling_height is None else float(leg_sampling_height)
    if not np.isfinite(leg_height) or leg_height <= 0:
        raise ValueError('Leg sampling height must be finite and positive')
    center_x = (low[0] + high[0]) / 2
    points = points[np.random.default_rng(1).permutation(len(points))[:600000]]

    # ---- Legs: going down from the middle, the first slice that splits in two is the crotch; the narrowest slice near the floor is the ankle
    layers, heights = slices(points, 2, low[2], low[2] + leg_height * 0.6, 120)
    gap = leg_height * 0.008
    crotch = low[2] + leg_height * 0.45
    for layer, z in zip(layers[::-1], heights[::-1]):
        if len(layer) < 30:
            continue
        near = layer[np.abs(layer[:, 0] - center_x) < size[0] * 0.25]
        if len(spans(near[:, 0], gap)) >= 2:
            crotch = z
            break
    widths = []
    for layer, z in zip(layers, heights):
        near = layer[(layer[:, 0] >= center_x) & (np.abs(layer[:, 0] - center_x) < size[0] * 0.25)]
        widths.append((np.ptp(near[:, 0]) if len(near) > 3 else np.inf, z))
    floor_band = [item for item in widths if item[1] < low[2] + leg_height * 0.16 and item[1] > low[2] + leg_height * 0.03]
    ankle = min(floor_band)[1] if floor_band else low[2] + leg_height * 0.06
    knee = (crotch + ankle) / 2

    # ---- Arms: going out from the middle, where the vertical reach falls to an arm's is the shoulder; the narrowest slice before the fingertips is the wrist
    side_layers, xs = slices(points, 0, center_x, high[0], 120)
    thickness = np.array([np.ptp(layer[:, 2]) if len(layer) > 3 else 0 for layer in side_layers])
    reach_x = high[0] - center_x
    outer = thickness[int(len(xs) * 0.55):int(len(xs) * 0.8)]
    arm = float(np.median(outer[outer > 0])) if len(outer[outer > 0]) else height * 0.1
    shoulder_x = center_x + reach_x * 0.3
    for t, x in zip(thickness, xs):
        if x > center_x + reach_x * 0.1 and t < arm * 1.6:
            shoulder_x = x
            break
    # a flat hand is thin one way and wide the other, so the wrist is the smallest girth (height plus depth), between the forearm's sleeve and the spread of the palm
    girth = np.array([np.ptp(layer[:, 1]) + np.ptp(layer[:, 2]) if len(layer) > 3 else np.inf for layer in side_layers])
    wrist_candidates = [(g, x) for g, x in zip(girth, xs) if center_x + reach_x * 0.72 < x < center_x + reach_x * 0.9 and np.isfinite(g)]
    wrist_x = min(wrist_candidates)[1] if wrist_candidates else center_x + reach_x * 0.82
    elbow_x = (shoulder_x + wrist_x) / 2

    # ---- Neck: coming down from the crown the column widens over the head, narrows at the neck and widens again into the shoulders
    arm_layer = points[(np.abs(points[:, 0] - elbow_x) < reach_x * 0.02)]
    arm_z = float(np.median(arm_layer[:, 2])) if len(arm_layer) else low[2] + height * 0.8
    # Everything above the arms' height is neck and head: the crown tapers too, so the narrowest slice is sought in the lower part of it
    # A standing collar is as wide as the jaw, so only the neck itself counts: the run of the slice around the middle, with what stands apart from it left out
    column = points[np.abs(points[:, 0] - center_x) < reach_x * 0.3]
    bottom = min(arm_z, high[2] - height * 0.06)
    window = bottom + (high[2] - bottom) * 0.6
    layers_up, heights_up = slices(column, 2, bottom, window, 40)
    widths_up = []
    for layer, z in zip(layers_up, heights_up):
        if len(layer) < 4:
            continue
        runs = spans(layer[:, 0], height * 0.004)
        middle = [run for run in runs if run[0] <= center_x <= run[1]]
        run = middle[0] if middle else min(runs, key=lambda item: abs((item[0] + item[1]) / 2 - center_x))
        widths_up.append((float(run[1] - run[0]), z))
    top = float(high[2])
    narrowest = min(widths_up)[1] if widths_up else top - height * 0.13
    thinnest = min(widths_up)[0] if widths_up else 0.0
    # The narrowest slice is usually the jaw, with a collar wide around the neck below it. Going down from there, where the column at last widens into the shoulders is the neck's base...
    base = narrowest
    for width, z in sorted(widths_up, key=lambda item: -item[1]):
        if z < narrowest:
            if width >= thinnest * 1.6:
                break
            base = z
    # ... and the chin is found from the nose, the front-most point of the head: the chin lies as far below the crown as the nose does, over 0.72 (the proportion of a face, stylized ones included)
    face_band = column[column[:, 2] > narrowest - height * 0.01]
    nose = float(face_band[np.argmin(face_band[:, 1]), 2]) if len(face_band) else narrowest
    chin = top - (top - nose) / 0.72
    chin = float(np.clip(chin, base + (narrowest - base) * 0.2, narrowest))
    neck = (base + chin) / 2
    return {
        'center_x': float(center_x), 'floor': float(low[2]), 'top': top, 'height': float(height), 'crotch': float(crotch), 'knee': float(knee), 'ankle': float(ankle),
        'neck': float(neck), 'neck_base': float(base), 'chin': float(chin), 'shoulder_reach': float(shoulder_x - center_x), 'elbow_reach': float(elbow_x - center_x), 'wrist_reach': float(wrist_x - center_x), 'arm_height': arm_z,
        'hip': float(crotch + (neck - crotch) * 0.12),
    }
