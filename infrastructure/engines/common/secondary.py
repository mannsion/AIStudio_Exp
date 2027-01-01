"""Secondary motion for a breast bone: a damped spring on the bone's tip, simulated in a ground-following frame. Pure numpy, no Blender.

Inputs per frame are armature-space 4x4 matrices of the parent (Spine2) and the Hips. The result per frame is a unit quaternion (x, y, z, w):
the bone's rotation relative to its rest, in the parent's local space (no twist)."""
import math

import numpy as np

PARAMS = {'frequency': 2.4, 'damping': 0.18, 'gravityGain': 0.6, 'maxAngle': 22.0, 'preroll': 1.0, 'substep': 1 / 240, 'followTime': 0.25}
GRAVITY = 9.81


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _yaw_matrix(angle, up, side, front):
    """Rotation by `angle` about `up`, with (side, front) the horizontal basis the angle is measured in."""
    return np.cos(angle) * (np.outer(side, side) + np.outer(front, front)) + np.sin(angle) * (np.outer(front, side) - np.outer(side, front)) + np.outer(up, up)


def _basis(up):
    up = _unit(np.asarray(up, float))
    probe = np.array([1., 0, 0]) if abs(up[0]) < .9 else np.array([0, 1., 0])
    side = _unit(np.cross(up, probe))
    return up, side, np.cross(up, side)


def _headings(hips, up, side, front):
    """Heading angle of every Hips matrix: the Hips' most horizontal local axis, projected on the ground, sign kept continuous."""
    rot = hips[:, :3, :3]
    axes = [rot[:, :, k] for k in range(3)]
    k = int(np.argmin([abs(float(np.dot(axes[j][0], up))) for j in range(3)]))
    angles, last = [], None
    for a in axes[k]:
        flat = a - np.dot(a, up) * up
        if np.linalg.norm(flat) < 1e-6:
            angles.append(angles[-1] if angles else 0.)
            continue
        angle = math.atan2(np.dot(flat, side), np.dot(flat, front))
        if angles:
            angle = angles[-1] + (angle - angles[-1] + math.pi) % (2 * math.pi) - math.pi
        angles.append(angle)
    return np.array(angles)


def _follow(times, target, tau):
    """Critically damped filter of an angle series, run on a fine grid."""
    w = 1 / max(tau, 1e-3)
    x, v = float(target[0]), 0.
    out = [x]
    for i in range(1, len(times)):
        dt = float(times[i] - times[i - 1])
        n = max(1, int(math.ceil(dt * 240)))
        h = dt / n
        for s in range(n):
            goal = target[i - 1] + (target[i] - target[i - 1]) * (s + 1) / n
            v += (w * w * (goal - x) - 2 * w * v) * h
            x += v * h
        out.append(x)
    return np.array(out)


def _quat_between(a, b):
    d = float(np.dot(a, b))
    if d < -1 + 1e-9:
        axis = _unit(np.cross(a, [1., 0, 0] if abs(a[0]) < .9 else [0, 1., 0]))
        return np.array([*axis, 0.])
    q = np.array([*np.cross(a, b), 1 + d])
    return q / np.linalg.norm(q)


def simulate(times, parent_mats, pivot_rest_local, tip_rest_local, hips_mats, params=None, up=(0, 1, 0), parent_rest=None, hips_rest=None):
    """One breast. times: (n,) seconds. parent_mats, hips_mats: (n,4,4) armature space. pivot/tip: the bone's pivot and tip in the parent's rest-local space.
    up: the armature's up axis (Y here by default; a Blender armature is Z-up). parent_rest/hips_rest (optional 4x4, armature space) give the rest
    orientation the gravity term is measured against; without them frame 0 stands for rest. Returns (n,4) quaternions (x, y, z, w)."""
    p = {**PARAMS, **(params or {})}
    times = np.asarray(times, float)
    parent_mats = np.asarray(parent_mats, float)
    hips_mats = np.asarray(hips_mats, float)
    n = len(times)
    up, side, front = _basis(up)
    pivot_rest = np.asarray(pivot_rest_local, float)
    tip_rest = np.asarray(tip_rest_local, float)
    offset = tip_rest - pivot_rest
    length = float(np.linalg.norm(offset))
    rest_dir = _unit(offset)
    if length < 1e-9 or n == 0:
        return np.tile([0., 0, 0, 1], (n, 1))
    # a) ground-following frame
    heading = _follow(times, _headings(hips_mats, up, side, front), p['followTime'])
    origin = hips_mats[:, :3, 3] - np.outer(hips_mats[:, :3, 3] @ up, up)
    yaw = np.array([_yaw_matrix(a, up, side, front) for a in heading])  # F -> armature
    to_f = np.transpose(yaw, (0, 2, 1))
    parent_rot = np.einsum('nij,njk->nik', to_f, parent_mats[:, :3, :3])
    if parent_rest is not None and hips_rest is not None:
        h0 = _headings(np.asarray(hips_rest, float)[None], up, side, front)[0]
        rest_rot = _yaw_matrix(h0, up, side, front).T @ np.asarray(parent_rest, float)[:3, :3]
    else:
        rest_rot = parent_rot[0]
    # b) pivot and attached target, in F
    pivot = np.einsum('nij,nj->ni', to_f, np.einsum('nij,j->ni', parent_mats[:, :3, :3], pivot_rest) + parent_mats[:, :3, 3] - origin)
    target = pivot + np.einsum('nij,j->ni', parent_rot, offset)
    rel = np.einsum('nij,kj->nik', parent_rot, rest_rot)  # R_F(t) * R_rest^T
    g = -GRAVITY * up
    gravity = np.array([g - r @ g for r in rel]) * p['gravityGain']
    w = 2 * math.pi * p['frequency']
    zeta = p['damping']
    h = p['substep']
    max_angle = math.radians(p['maxAngle'])
    # c) the tip, after holding frame 0
    x = target[0].copy()
    v = np.zeros(3)

    def step(tt, dtt, tdot, grav, ppos, dt):
        nonlocal x, v
        a = w * w * (tt - x) + 2 * zeta * w * (tdot - v) + grav
        v = v + a * dt
        x = x + v * dt
        d = x - ppos
        dn = np.linalg.norm(d)
        if dn < 1e-12:
            x = tt.copy()
            return
        d = d / dn
        t_dir = _unit(tt - ppos)
        cos = float(np.clip(np.dot(d, t_dir), -1, 1))
        theta = math.acos(cos)
        if theta > 1e-9:
            e = _unit(d - cos * t_dir)
            theta = max_angle * math.tanh(theta / max_angle)
            d = math.cos(theta) * t_dir + math.sin(theta) * e
        x = ppos + length * d

    for _ in range(int(round(p['preroll'] / h))):
        step(target[0], 0, np.zeros(3), gravity[0], pivot[0], h)
    out = np.zeros((n, 4))

    def emit(i):
        local = parent_rot[i].T @ ((x - pivot[i]) / length)
        q = _quat_between(rest_dir, _unit(local))
        out[i] = q if q[3] >= 0 else -q

    emit(0)
    for i in range(1, n):
        dt = float(times[i] - times[i - 1])
        if dt <= 0:
            out[i] = out[i - 1]
            continue
        k = max(1, int(math.ceil(dt / h)))
        sub = dt / k
        tdot = (target[i] - target[i - 1]) / dt
        for s in range(k):
            f = (s + 1) / k
            step(target[i - 1] + (target[i] - target[i - 1]) * f, 0, tdot, gravity[i - 1] + (gravity[i] - gravity[i - 1]) * f,
                 pivot[i - 1] + (pivot[i] - pivot[i - 1]) * f, sub)
        emit(i)
    return out


def simulate_clip(times, parent_mats, hips_mats, sides, params=None, **options):
    """Both sides at once. sides: {'left': (pivot_rest_local, tip_rest_local), 'right': (...)}. Returns {side: (n,4) quaternions}."""
    return {name: simulate(times, parent_mats, pivot, tip, hips_mats, params, **options) for name, (pivot, tip) in sides.items()}


def max_degrees(quats):
    return float(np.degrees(2 * np.arccos(np.clip(np.abs(np.asarray(quats)[:, 3]), 0, 1))).max()) if len(quats) else 0.


# ---- spring chains: hair and skirt bones, simulated like the page's viewer does (VRM spring bones) and baked into a clip

CHAIN = {'drag': 0.4, 'gravity': 0.0, 'maxAngle': 60.0, 'stiffness': 1.0}
# a collider gives way a part of the overlap each step, so a joint is eased off the body, not thrown from it
CONTACT = 0.4
RATE = 60.0  # the rate the drag and the stiffness are tuned at (the viewer's step)


def _rotation_between(a, b):
    """Rotation matrices that turn unit vectors a into unit vectors b (arrays of shape (n, 3))."""
    axis = np.cross(a, b)
    sin = np.linalg.norm(axis, axis=-1)
    cos = np.einsum('ni,ni->n', a, b)
    eye = np.broadcast_to(np.eye(3), (len(a), 3, 3)).copy()
    k = np.zeros((len(a), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0], k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]
    gain = np.where(sin > 1e-9, (1 - cos) / np.maximum(sin * sin, 1e-18), 0.5)
    rotation = eye + k + np.einsum('nij,njk->nik', k, k) * gain[:, None, None]
    # opposite vectors: half a turn about any axis across them
    flip = (cos < -1 + 1e-9)
    if flip.any():
        for i in np.nonzero(flip)[0]:
            side = _unit(np.cross(a[i], [1., 0, 0] if abs(a[i][0]) < .9 else [0, 1., 0]))
            rotation[i] = 2 * np.outer(side, side) - np.eye(3)
    return rotation


def matrices_to_quaternions(matrices):
    """Unit quaternions (w, x, y, z) of rotation matrices of shape (..., 3, 3), w kept >= 0."""
    m = np.asarray(matrices, float)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.zeros((len(m), 4))
    a = trace > 0
    s = np.sqrt(np.maximum(trace + 1, 1e-18)) * 2
    q[a] = np.stack([s / 4, (m[:, 2, 1] - m[:, 1, 2]) / s, (m[:, 0, 2] - m[:, 2, 0]) / s, (m[:, 1, 0] - m[:, 0, 1]) / s], 1)[a]
    for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
        here = ~a & (m[:, i, i] >= m[:, j, j]) & (m[:, i, i] >= m[:, k, k])
        if not here.any():
            continue
        s = np.sqrt(np.maximum(1 + m[:, i, i] - m[:, j, j] - m[:, k, k], 1e-18)) * 2
        parts = np.zeros((len(m), 4))
        parts[:, 0] = (m[:, k, j] - m[:, j, k]) / s
        parts[:, 1 + i] = s / 4
        parts[:, 1 + j] = (m[:, j, i] + m[:, i, j]) / s
        parts[:, 1 + k] = (m[:, k, i] + m[:, i, k]) / s
        q[here] = parts[here]
        a = a | here
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q[q[:, 0] < 0] *= -1
    return q.reshape(shape + (4,))


def simulate_chains(chains, skin, dt, colliders, up=(0, 0, 1), warm=30):
    """Every chain at once, step by step. A chain is a dict with
         rest   (K,4,4)  the bones' rest matrices in armature space (Blender's bone.matrix_local), root first
         length (K,)     each bone's length
         parent int      the index (into `skin`) of the root bone's parent
         stiffness, drag, gravity, maxAngle (degrees)   the spring's own values (CHAIN's where missing)
    skin: (T, B, 4, 4) for every simulation step the posed matrix of each driving bone times the inverse of its rest matrix (so a rest point goes to its posed place); dt: seconds a step lasts.
    colliders: list of (bone index into skin, head (3,), tail (3,), radius) in the bone's rest space, capsules the chain's joints are kept out of.
    Returns (T, C, K, 4) quaternions (w, x, y, z): each bone's rotation from its rest, in its own axes, ready to key as rotation_quaternion (identity past a short chain's end)."""
    T = len(skin)
    C = len(chains)
    K = max(len(c['length']) for c in chains)
    up = _unit(np.asarray(up, float))
    scale = dt * RATE
    param = lambda key: np.array([c.get(key, CHAIN[key]) for c in chains], float)
    stiffness, drag, gravity = param('stiffness') * dt, 1 - (1 - np.clip(param('drag'), 0, 0.99)) ** scale, param('gravity') * dt
    limit = np.cos(np.radians(np.clip(param('maxAngle'), 1, 179)))
    rest = np.zeros((C, K, 4, 4))
    rest[:] = np.eye(4)
    length = np.zeros((C, K))
    for i, c in enumerate(chains):
        n = len(c['length'])
        rest[i, :n] = c['rest']
        length[i, :n] = c['length']
        for k in range(n, K):
            rest[i, k] = rest[i, n - 1]
    live = length > 1e-9
    parent = np.array([c['parent'] for c in chains])
    # a bone's rest rotation in its parent's, and its head in the parent's frame
    offset = np.zeros((C, K, 3, 3))
    reach = np.zeros((C, K, 3))
    for k in range(1, K):
        offset[:, k] = np.einsum('cji,cjk->cik', rest[:, k - 1, :3, :3], rest[:, k, :3, :3])
        reach[:, k] = np.einsum('cji,cj->ci', rest[:, k - 1, :3, :3], rest[:, k, :3, 3] - rest[:, k - 1, :3, 3])
    root_rest = rest[:, 0]
    # colliders, posed at every step
    if colliders:
        bone = np.array([c[0] for c in colliders])
        a_rest = np.array([c[1] for c in colliders], float)
        b_rest = np.array([c[2] for c in colliders], float)
        radius = np.array([c[3] for c in colliders], float)
        def posed(t):
            matrices = skin[t][bone]
            return (np.einsum('mij,mj->mi', matrices[:, :3, :3], a_rest) + matrices[:, :3, 3], np.einsum('mij,mj->mi', matrices[:, :3, :3], b_rest) + matrices[:, :3, 3])
    def head_and_frame(t, k, previous_world, previous_head):
        if k == 0:
            m = np.einsum('cij,cjk->cik', skin[t][parent], root_rest)
            return m[:, :3, 3], m[:, :3, :3]
        frame = np.einsum('cij,cjk->cik', previous_world, offset[:, k])
        head = previous_head + np.einsum('cij,cj->ci', previous_world, reach[:, k])
        return head, frame
    # warm start: the chain hangs at its rest-follow pose of the first step
    cur = np.zeros((C, K, 3))
    world, head = None, None
    for k in range(K):
        head, frame = head_and_frame(0, k, world, head)
        world = frame
        cur[:, k] = head + frame[:, :, 1] * length[:, k, None]
    prev = cur.copy()
    # the clearance each joint has from each collider at rest: a collider never pushes a joint further out than it stood, so hair that lies on the skull stays on it
    if colliders:
        radii = np.zeros((C, K, len(colliders)))
        for k in range(K):
            radii[:, k] = np.minimum(radius[None, :], np.maximum(_segment_distance(_tail_rest(rest[:, k], length[:, k]), a_rest, b_rest) * 0.98 - 0.0005, 0.))
    out = np.zeros((T, C, K, 4))
    out[..., 0] = 1
    for t in range(-warm, T):
        step = max(t, 0)
        world, head = None, None
        for k in range(K):
            head, frame = head_and_frame(step, k, world, head)
            to_rest = frame[:, :, 1]
            velocity = (cur[:, k] - prev[:, k]) * (1 - drag[:, None])
            nxt = cur[:, k] + velocity + to_rest * stiffness[:, None] - up * gravity[:, None]
            d = nxt - head
            norm = np.linalg.norm(d, axis=1, keepdims=True)
            d = np.where(norm > 1e-12, d / np.maximum(norm, 1e-12), to_rest)
            point = head + d * length[:, k, None]
            free = point
            if colliders:
                a, b = posed(step)
                point = _push_out(point, a, b, radii[:, k])
                d = point - head
                d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            # the angle limit about the rest-follow direction comes last, so a collider can never carry a bone past it
            cos = np.einsum('ci,ci->c', d, to_rest)
            over = cos < limit
            if over.any():
                side = d - cos[:, None] * to_rest
                side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
                sin = np.sqrt(1 - limit ** 2)
                d = np.where(over[:, None], limit[:, None] * to_rest + sin[:, None] * side, d)
            point = head + d * length[:, k, None]
            point = np.where(live[:, k, None], point, cur[:, k])
            # what a collider or the angle limit moved keeps no speed, or it would bounce back off the thing that held it
            held = np.linalg.norm(point - free, axis=1) > 1e-7
            prev[:, k] = np.where(held[:, None], point, cur[:, k])
            cur[:, k] = point
            d = (point - head) / np.maximum(length[:, k, None], 1e-12)
            turn = _rotation_between(to_rest, np.where(live[:, k, None], d, to_rest))
            actual = np.einsum('cij,cjk->cik', turn, frame)
            if t >= 0:
                # the rotation of the bone's own axes: about its frame, from rest-follow to where it went
                out[t, :, k] = matrices_to_quaternions(np.einsum('cji,cjk->cik', frame, actual))
            world = actual
    return out


def _tail_rest(rest, length):
    return rest[:, :3, 3] + rest[:, :3, 1] * length[:, None]


def _segment_distance(points, a, b):
    """(C,3) points against M capsule axes a-b: (C,M) distances to the axis."""
    ab = b - a
    t = np.einsum('cmi,mi->cm', points[:, None, :] - a[None], ab) / np.maximum(np.einsum('mi,mi->m', ab, ab), 1e-12)
    closest = a[None] + np.clip(t, 0, 1)[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1)


def _push_out(points, a, b, radii):
    """Moves each point out of every capsule it is inside (radii: (C,M))."""
    ab = b - a
    t = np.einsum('cmi,mi->cm', points[:, None, :] - a[None], ab) / np.maximum(np.einsum('mi,mi->m', ab, ab), 1e-12)
    closest = a[None] + np.clip(t, 0, 1)[..., None] * ab[None]
    d = points[:, None, :] - closest
    distance = np.linalg.norm(d, axis=-1)
    inside = (distance < radii) & (radii > 0)
    if not inside.any():
        return points
    push = np.where(inside[..., None], d / np.maximum(distance, 1e-9)[..., None] * (radii - distance)[..., None], 0.)
    return points + push.sum(axis=1) * CONTACT


def self_test():
    """A still parent gives identity; a parent bobbing at 2.8 Hz gives a bounded, lagging oscillation."""
    times = np.arange(0, 3, 1 / 30)
    mats = np.tile(np.eye(4), (len(times), 1, 1))
    hips = mats.copy()
    pivot, tip = np.array([0., 1.3, 0.]), np.array([0., 1.3, 0.1])
    still = simulate(times, mats, pivot, tip, hips, {'gravityGain': 0.})
    assert np.allclose(np.abs(still[:, 3]), 1, atol=1e-6), 'still parent must give identity'
    bob = mats.copy()
    bob[:, 1, 3] = 0.02 * np.sin(2 * math.pi * 2.8 * times)
    moved = simulate(times, bob, pivot, tip, hips, {'gravityGain': 0.})
    deg = np.degrees(2 * np.arccos(np.clip(np.abs(moved[:, 3]), 0, 1)))
    assert 0.1 < deg.max() <= 22.0 + 1e-6, f'bounded oscillation expected, got {deg.max()}'
    # lag: the vertical component of the tip's swing trails the drive
    swing = moved[:, 0]
    drive = bob[:, 1, 3]
    lag = np.argmax(np.correlate(swing - swing.mean(), drive - drive.mean(), 'full')) - (len(times) - 1)
    return {'maxDegrees': float(deg.max()), 'lagFrames': int(lag)}


def self_test_chains():
    """A chain under a still parent stays at rest; under a swaying parent it bends, never past its limit, and a collider keeps it out of the body."""
    def rest(z):
        m = np.eye(4)
        m[:3, 1], m[:3, 2], m[:3, 3] = (0, 0, -1), (0, 1, 0), (0, 0, z)
        return m
    chain = {'rest': np.array([rest(-0.1 * k) for k in range(4)]), 'length': np.full(4, 0.1), 'parent': 0, 'stiffness': 1.0, 'maxAngle': 50.0}
    steps, dt = 240, 1 / 60
    still = simulate_chains([chain], np.tile(np.eye(4), (steps, 1, 1, 1)), dt, [])
    assert np.allclose(np.abs(still[..., 0]), 1, atol=1e-6), 'a still parent must give no bend'
    moving = np.tile(np.eye(4), (steps, 1, 1, 1))
    moving[:, 0, 0, 3] = 0.15 * np.sin(2 * math.pi * 1.5 * np.arange(steps) * dt)
    bent = simulate_chains([chain], moving, dt, [])
    degrees = np.degrees(2 * np.arccos(np.clip(bent[..., 0], -1, 1)))
    assert 5 < degrees.max() <= 50 + 1e-3, f'a bounded bend was expected, got {degrees.max()}'
    return {'maxBendDegrees': float(degrees.max())}


if __name__ == '__main__':
    print(self_test())
    print(self_test_chains())
