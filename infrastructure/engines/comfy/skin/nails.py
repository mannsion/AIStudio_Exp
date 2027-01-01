"""Nails for a finished body's atlas. A texture painted from pictures leaves fingertips and toes as pink blobs, or with a few ragged strokes; here each nail is found on the mesh and painted as a small clean
shape: a soft rounded plate a little lighter and pinker than the skin, on the back of the fingertip, sitting just short of the tip. Fingers are found as the five far ends of the hand (geodesic distance from the
wrist, each end the farthest point within its neighbourhood); toes as the steps of the foot's front outline seen from above (a foot's toes are a row of rounded steps, their tips not far enough apart to be ends).
A hand or a foot where five are not found gets no nails rather than wrong ones."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra


def _graph(points, faces):
    edges = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    weight = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = sparse.coo_matrix((weight, (edges[:, 0], edges[:, 1])), shape=(len(points), len(points))).tocsr()
    return graph.maximum(graph.T)


def fingertips(points, faces, wrist, height, sign, count=5, neighbourhood=0.03):
    """The far ends of one hand, as vertex numbers: the vertices farthest from the wrist along the surface that no vertex within `neighbourhood` of the height beats."""
    zone = np.nonzero(points[:, 0] * sign > wrist - 0.02 * height)[0]
    if len(zone) < 200:
        return []
    number = np.full(len(points), -1, np.int64)
    number[zone] = np.arange(len(zone))
    part = faces[(number[faces] >= 0).all(axis=1)]
    graph = _graph(points[zone], number[part])
    sources = np.nonzero(points[zone, 0] * sign < wrist - 0.012 * height)[0]
    if not len(sources):
        return []
    far = dijkstra(graph, indices=sources, min_only=True)
    far[~np.isfinite(far)] = -1
    live = far > 0
    found = []
    reach = neighbourhood * height
    for k in np.argsort(-far):
        if len(found) == count or far[k] <= 0:
            break
        if not live[k]:
            continue
        near = np.isfinite(dijkstra(graph, indices=int(k), limit=reach))
        if far[near].max() > far[k] + 1e-9:
            # nothing beside it that is not lower can be an end either
            live &= ~(near & (far <= far[k]))
            continue
        found.append(int(k))
        live &= ~near
    return [int(zone[k]) for k in found]


TOE_SHARES = (0.0, 0.40, 0.585, 0.756, 0.90, 1.0)


def toe_stairs(points, ankle, sign, height, bin_width=0.0006):
    """One foot's toes from above: (x range, tip z) for each toe, medial toe first. The foot's front outline is the farthest-forward point of its upper half in each strip across it; a foot's toes are a row
    of rounded steps down that outline, the big toe about 40% of the forefoot's width and the little toe 10%. The outline's forefoot is cut at those shares, each cut moved to the steepest fall of the outline within
    a few strips of it. Returns [] when the foot has no clear front."""
    foot = points[(points[:, 1] < ankle) & (points[:, 0] * sign > 0.02 * height)]
    if len(foot) < 500:
        return []
    foot = foot[foot[:, 1] > foot[:, 1].min() + 0.006 * height]
    x = foot[:, 0] * sign
    width = bin_width * height
    strip = ((x - x.min()) / width).astype(int)
    front = np.full(strip.max() + 1, -np.inf)
    np.maximum.at(front, strip, foot[:, 2])
    filled = np.nonzero(np.isfinite(front))[0]
    if len(filled) < 40:
        return []
    top = front.max()
    first = int(np.nonzero(front > top - 0.03 * height)[0][0])
    last = int(np.nonzero(front > top - 0.045 * height)[0][-1])
    if last - first < 40:
        return []
    cuts = [first]
    for share in TOE_SHARES[1:-1]:
        guess = first + share * (last - first)
        window = np.arange(max(int(guess) - 4, first + 1), min(int(guess) + 5, last - 1))
        falls = [front[i - 2] - front[i + 2] if np.isfinite(front[i - 2]) and np.isfinite(front[i + 2]) else -1 for i in window]
        cuts.append(int(window[int(np.argmax(falls))]) if len(window) else int(guess))
    cuts.append(last + 1)
    toes = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 3:
            return []
        toes.append((x.min() + a * width, x.min() + b * width, float(front[a:b].max())))
    return toes


def _frame_of(points, tip, dorsal, height, back=0.006):
    """A nail's frame at a tip: the finger's axis out to the tip, its back, across, and the finger's width a little behind the tip."""
    near = np.nonzero(np.linalg.norm(points - tip, axis=1) < 0.014 * height)[0]
    if len(near) < 30:
        return None
    here = points[near]
    centre = here.mean(axis=0)
    axis = np.linalg.svd(here - centre, full_matrices=False)[2][0]
    if (tip - centre) @ axis < 0:
        axis = -axis
    back_side = dorsal - (dorsal @ axis) * axis
    if np.linalg.norm(back_side) < 0.3:
        return None
    back_side /= np.linalg.norm(back_side)
    across = np.cross(axis, back_side)
    behind = (here - tip) @ axis
    strip = here[(behind > -back * height) & (behind < 0)]
    if len(strip) < 10:
        return None
    breadth = float(np.ptp((strip - tip) @ across))
    return {'tip': tip, 'axis': axis, 'back': back_side, 'across': across, 'breadth': breadth}


def hand_frames(points, faces, wrist, height, sign, dorsal):
    """The frames of a hand's five nails (none when five fingertips are not found). `dorsal` is the direction the backs of the hands face."""
    tips = fingertips(points, faces, wrist, height, sign)
    if len(tips) != 5:
        return []
    frames = [_frame_of(points, points[tip], np.asarray(dorsal, dtype=np.float64), height) for tip in tips]
    return [f for f in frames if f] if all(frames) else []


def foot_frames(points, ankle, height, sign):
    """The frames of a foot's five toenails."""
    toes = toe_stairs(points, ankle, sign, height)
    frames = []
    for low, high, tip_z in toes:
        strip = points[(points[:, 1] < ankle) & (points[:, 0] * sign >= low) & (points[:, 0] * sign <= high) & (points[:, 2] > tip_z - 0.0015 * height)]
        strip = strip[strip[:, 1] > points[(points[:, 1] < ankle), 1].min() + 0.006 * height]
        if len(strip) < 5:
            return []
        tip = strip[np.argmax(strip[:, 2])]
        frames.append({'tip': tip, 'axis': np.array([0.0, 0.0, 1.0]), 'back': np.array([0.0, 1.0, 0.0]), 'across': np.array([sign, 0.0, 0.0]) * -1.0, 'breadth': (high - low) * 0.95})
    return frames


def nail_weight(position, normal, frame, size=0.72, length=0.9, rim=0.05):
    """How much of a texel is nail: a rounded plate (a squared ellipse) on the back of the fingertip, `size` of the finger's width across and `length` of that along, ending a little short of the tip,
    soft at its edge. Nothing on the far side of the finger, where the surface does not face the back."""
    offset = position - frame['tip']
    along = offset @ frame['axis']
    across = offset @ frame['across']
    width = size * frame['breadth']
    long = length * width
    free_edge = 0.09 * long
    u = (along + free_edge + long / 2) / (long / 2)
    v = across / (width / 2)
    edge = (np.abs(u) ** 3.2 + np.abs(v) ** 3.2) ** (1 / 3.2)
    plate = np.clip((1 - edge) / max(rim * 3, 1e-3), 0, 1)
    plate = plate * plate * (3 - 2 * plate)
    facing = np.clip((normal @ frame['back'] - 0.25) / 0.3, 0, 1)
    return plate * facing


def paint_nails(albedo, rows, columns, position, normal, frames, tone, lift=(4.5, 6.5, -1.5), strength=1.0):
    """Lays the nails on the albedo at the given texels (rows, columns, and the surface point and normal each stands for). `tone` is the skin's Lab colour; a nail is that, lightened and warmed by `lift`."""
    from skin.even import from_lab
    weight = np.zeros(len(rows), dtype=np.float32)
    for frame in frames:
        weight = np.maximum(weight, nail_weight(position, normal, frame).astype(np.float32))
    live = weight > 0.01
    if not live.any():
        return albedo, 0
    r, c, w = rows[live], columns[live], weight[live] * strength
    here = albedo[r, c]
    target = from_lab(np.asarray(tone, dtype=np.float32) + np.asarray(lift, dtype=np.float32))
    # the nail follows the skin's own light: its colour is the skin's, shifted
    shift = target - from_lab(np.asarray(tone, dtype=np.float32))
    albedo[r, c] = np.clip(here + shift * w[:, None], 0, 1)
    return albedo, int(live.sum())
