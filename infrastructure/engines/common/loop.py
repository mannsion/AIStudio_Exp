"""A seamless cycle cut out of a motion on the rig.

A motion model walks, runs or idles for some seconds and never comes back to the frame it started on. A game needs a cycle: a stretch that ends exactly where it begins, in pose and in how the pose is moving.
So the two frames that agree best, over a short window after each (pose and its change together), become the cycle's ends. What still differs between them is spread evenly over the cycle, so nothing jumps where it wraps.
The first and last frames come out identical. A cycle that travels is brought back in place: the straight-line travel of the hips is taken off, the bob and sway stay."""
import numpy as np

FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')


def _weight(key):
    """How much a bone says about where the body is in its cycle: legs and trunk most, arms less, fingers nothing."""
    if any(finger in key for finger in FINGERS):
        return 0.0
    if key == 'Hips' or 'Leg' in key or 'Foot' in key or 'Spine' in key:
        return 1.0
    if 'Toe' in key:
        return 0.3
    if 'Hand' in key:
        return 0.2
    return 0.5


def _qmul(a, b):
    """XYZW quaternions along the last axis."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _toward(rotation, share):
    """The identity turned toward `rotation` by each share (0 to 1): [N, 4]."""
    rotation = rotation / max(np.linalg.norm(rotation), 1e-12)
    if rotation[3] < 0:
        rotation = -rotation
    angle = 2 * np.arccos(np.clip(rotation[3], -1.0, 1.0))
    out = np.zeros((len(share), 4))
    out[:, 3] = 1.0
    if angle < 1e-9:
        return out
    axis = rotation[:3] / max(np.sin(angle / 2), 1e-12)
    half = angle * np.asarray(share) / 2
    out[:, :3] = axis[None] * np.sin(half)[:, None]
    out[:, 3] = np.cos(half)
    return out


def _rotvec(q):
    """Rotation vectors of XYZW quaternions [N, 4] -> [N, 3]."""
    q = q * np.where(q[..., 3:4] < 0, -1.0, 1.0)
    size = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(size, q[..., 3:4])
    return q[..., :3] / np.maximum(size, 1e-12) * angle


def _from_rotvec(v):
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / np.maximum(angle, 1e-12)
    return np.concatenate([axis * np.sin(angle / 2), np.cos(angle / 2)], axis=-1)


def _closing(part, share):
    """What turns the last pose of a cycle onto its first, to multiply on the left: [N, 4]. The pose is spread evenly over the cycle; then the two end speeds, which still differ, are brought to their mean
    by a small bump over a few frames at each end (zero where it starts and ends, so the poses stay as they are), so that nothing changes speed where the cycle wraps."""
    inverse = np.array([-1.0, -1.0, -1.0, 1.0])
    spread = _toward(_qmul(part[0], part[-1] * inverse), share)
    count = len(part) - 1
    width = min(12, count // 4)
    if width < 3:
        return spread
    moved = _qmul(spread, part)
    first = _rotvec(_qmul(moved[1], moved[0] * inverse))
    last = _rotvec(_qmul(moved[-1], moved[-2] * inverse))
    change = (first - last) / 2
    bump = np.zeros((count + 1, 3))
    u = np.arange(width + 1) / width
    # at the end it leaves the last frame moving faster by `change`, at the start slower by it
    bump[count - width:] = (-change * width)[None] * (u ** 2 * (1 - u))[:, None]
    bump[:width + 1] += (-change * width)[None] * (u * (1 - u) ** 2)[:, None]
    return _qmul(_from_rotvec(bump), spread)


def find_cycle(names, quats, heights, fps, seconds, speeds=None):
    """The cycle's first and last frame: the pair, between half of `seconds` and `seconds` apart, whose poses and the poses after them agree best. Among pairs that agree about as well, the longest."""
    frames = len(heights)
    window = max(int(round(0.17 * fps)), 3)
    usable = frames - window
    low = max(int(round(max(0.6, 0.5 * seconds) * fps)), window + 1)
    high = max(int(round(seconds * fps)), low)
    if usable - low < 2:
        raise ValueError(f'The motion runs {frames / fps:.1f} s: too short to cut a {seconds:.1f} s cycle from.')
    cost = np.zeros((frames, frames))
    total = 0.0
    for key, index in names.items():
        weight = _weight(key)
        if not weight or index not in quats:
            continue
        q = np.asarray(quats[index], dtype=np.float64)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        cost += weight * 2 * np.arccos(np.clip(np.abs(q @ q.T), 0.0, 1.0))
        total += weight
    cost /= max(total, 1e-9)
    # a quarter of a metre of hip height counts like a radian of every bone
    cost += np.abs(heights[:, None] - heights[None, :]) / 0.25
    summed = sum(cost[k:usable + k, k:usable + k] for k in range(window)) / window
    first, last = np.triu_indices(usable, k=low)
    # the first quarter second is the model settling in from a stand
    lead = min(int(round(0.25 * fps)), max(usable - low - 1, 0))
    keep = (last - first <= high) & (first >= lead)
    if not keep.any():
        keep = last - first <= high
    first, last = first[keep], last[keep]
    values = summed[first, last]
    if speeds is not None:
        # a body that sets off from a stand, or slows down to stop, is not a gait: the cycle is cut where its speed is steady
        c1, c2 = np.r_[0.0, np.cumsum(speeds)], np.r_[0.0, np.cumsum(speeds ** 2)]
        n = last - first + 1
        mean = (c1[last + 1] - c1[first]) / n
        spread = np.sqrt(np.maximum((c2[last + 1] - c2[first]) / n - mean * mean, 0.0)) / np.maximum(mean, 0.3)
        values = values + np.where(mean > 0.3, 0.3 * spread, 0.0)
    best = float(values.min())
    near = values <= best * 1.2 + 1e-6
    pick = int(np.argmax(np.where(near, last - first, -1)))
    return int(first[pick]), int(last[pick]), float(values[pick])


def take_off_travel(path, home=None, up=1):
    """A cycle's hips path with its straight-line travel taken off, so that it stays where it is: the bob and sway remain. Returns the path and the travel over the cycle. Its last frame is its first."""
    path = np.asarray(path, dtype=np.float64).copy()
    count = len(path) - 1
    drift = path[-1] - path[0]
    path -= drift[None] * (np.arange(count + 1) / count)[:, None]
    if home is not None:
        flat = [axis for axis in range(3) if axis != up]
        path[:, flat] += (np.asarray(home, dtype=np.float64)[flat] - path[:, flat].mean(axis=0))[None]
    path[-1] = path[0]
    return path, drift


def close_loop(names, quats, positions, fps, seconds, in_place=True, home=None, up=1):
    """names: bone name -> track id. quats: track id -> [T, 4] local XYZW rotations. positions: the hips in the world, [T, 3], `up` its vertical axis.
    Returns the cycle's tracks, its hips path and what was done. The last frame equals the first."""
    positions = np.asarray(positions, dtype=np.float64)
    flat = [axis for axis in range(3) if axis != up]
    speed = np.r_[0.0, np.linalg.norm(np.diff(positions[:, flat], axis=0), axis=1)] * fps
    window = max(int(0.5 * fps), 1)
    speed = np.convolve(np.pad(speed, window // 2, mode='edge'), np.ones(window) / window, mode='valid')[:len(positions)]
    start, end, mismatch = find_cycle(names, quats, positions[:, up], fps, seconds, speed)
    count = end - start
    share = np.arange(count + 1) / count
    closed = {}
    for index, track in quats.items():
        part = np.asarray(track[start:end + 1], dtype=np.float64).copy()
        part /= np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1e-12)
        # what turns the last pose onto the first, spread over the cycle
        part = _qmul(_closing(part, share), part)
        part /= np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1e-12)
        part[-1] = part[0]
        sign = np.sign(np.einsum('tj,tj->t', part[1:], part[:-1]))
        part[1:] *= np.cumprod(np.where(sign == 0, 1, sign))[:, None]
        # the wrap must not flip either: the last key is the first, on the last key's side of the sphere
        if float(np.dot(part[-1], part[-2])) < 0:
            part[-1] = -part[-1]
        closed[index] = part
    path = positions[start:end + 1].copy()
    drift = path[-1] - path[0]
    travel = drift.copy()
    travel[up] = 0.0
    if in_place:
        path -= drift[None] * share[:, None]
        if home is not None:
            path[:, flat] += (np.asarray(home, dtype=np.float64)[flat] - path[:, flat].mean(axis=0))[None]
    else:
        path[:, up] -= drift[up] * share
        if home is not None:
            path[:, flat] += (np.asarray(home, dtype=np.float64)[flat] - path[0, flat])[None]
    path[-1, up] = path[0, up]
    if in_place:
        path[-1] = path[0]
    info = {'start': start, 'end': end, 'frames': count + 1, 'seconds': round(count / fps, 3), 'mismatch': round(mismatch, 4), 'inPlace': bool(in_place),
            'speed': round(float(np.linalg.norm(travel)) / (count / fps), 3), 'travel': round(float(np.linalg.norm(travel)), 3), 'drift': [round(float(v), 5) for v in (drift if in_place else np.zeros(3))]}
    return closed, path, info
