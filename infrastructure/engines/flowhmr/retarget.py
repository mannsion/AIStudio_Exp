"""Retargets a source skeleton's motion onto a skinned Mixamo rig (GLB), locks the feet, and writes the animated GLB and curves.

Plain numpy and scipy, no Blender. The method per bone is the world-rotation transfer the research names for Mixamo
(ComfyUI-GEM-X's retarget: W_t(f) = D_s(f) A W_t_rest), with A the shortest arc that turns the target's rest bone direction onto the
source's. The foot lock is JustRigIt's (lockFeet): contact spans, the span's mean foot position as the goal, a 7-frame smoothstep
ease in and out, and an analytic two-bone IK on thigh and shin with the knee pushed toward the foot's forward direction.
"""
import json
import math
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation as Rot

FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
BODY = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head']
for _s in ('Left', 'Right'):
    BODY += [f'{_s}Shoulder', f'{_s}Arm', f'{_s}ForeArm', f'{_s}Hand']
for _s in ('Left', 'Right'):
    BODY += [f'{_s}UpLeg', f'{_s}Leg', f'{_s}Foot', f'{_s}ToeBase']
BONES = BODY + [f'{s}Hand{f}{i}' for s in ('Left', 'Right') for f in FINGERS for i in (1, 2, 3)]
assert len(BONES) == 52
# The bone each bone points at, for the rest-direction alignment; a bone without one takes its parent's alignment.
CHILD = {'Hips': 'Spine', 'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Neck', 'Neck': 'Head'}
for _s in ('Left', 'Right'):
    CHILD.update({f'{_s}Shoulder': f'{_s}Arm', f'{_s}Arm': f'{_s}ForeArm', f'{_s}ForeArm': f'{_s}Hand', f'{_s}Hand': f'{_s}HandMiddle1',
                  f'{_s}UpLeg': f'{_s}Leg', f'{_s}Leg': f'{_s}Foot', f'{_s}Foot': f'{_s}ToeBase'})
    for _f in FINGERS:
        CHILD.update({f'{_s}Hand{_f}1': f'{_s}Hand{_f}2', f'{_s}Hand{_f}2': f'{_s}Hand{_f}3'})
SMOOTHING = {'off': None, 'light': (4.0, 0.6), 'medium': (2.0, 0.4), 'strong': (1.0, 0.25)}
EASE = 7


# ---------------------------------------------------------------- small maths
def arc(a, b):
    """Rotation matrix turning unit vector a onto unit vector b by the shortest way."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    c = float(np.dot(a, b))
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 0, 1.0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def rot_y(radians):
    c, s = math.cos(radians), math.sin(radians)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def canon_frame(up, left_minus_right):
    """The rotation that puts `up` on +Y and turns the person (by their left-to-right axis) to face +Z."""
    to_up = arc(np.asarray(up, float), np.array([0.0, 1, 0]))
    lr = to_up @ np.asarray(left_minus_right, float)
    lr[1] = 0
    if np.linalg.norm(lr) < 1e-6:
        return to_up
    facing = np.cross(lr / np.linalg.norm(lr), [0, 1, 0])
    return rot_y(-math.atan2(facing[0], facing[2])) @ to_up


def snap_axis(v):
    """Nearest world axis, signed (GEM-X worlds are gravity aligned)."""
    k = int(np.argmax(np.abs(v)))
    return np.eye(3)[k] * np.sign(v[k])


def to_quat(m):
    return Rot.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(*m.shape[:-2], 4)


def to_mat(q):
    return Rot.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def hemisphere(q):
    q = q.copy()
    for t in range(1, len(q)):
        flip = np.einsum('...i,...i', q[t], q[t - 1]) < 0
        q[t][flip] *= -1
    return q


def one_euro(x, fps, min_cutoff, beta, d_cutoff=1.0):
    """One Euro filter along axis 0, forward then backward (no lag)."""
    def run(sig):
        out = np.empty_like(sig)
        out[0] = sig[0]
        dx_prev = np.zeros_like(sig[0])
        te = 1.0 / fps

        def alpha(cut):
            r = 2 * np.pi * cut * te
            return r / (r + 1)
        for t in range(1, len(sig)):
            dx_hat = alpha(d_cutoff) * (sig[t] - out[t - 1]) * fps + (1 - alpha(d_cutoff)) * dx_prev
            a = alpha(min_cutoff + beta * np.abs(dx_hat))
            out[t] = a * sig[t] + (1 - a) * out[t - 1]
            dx_prev = dx_hat
        return out
    return run(run(x)[::-1])[::-1]


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- GLB
def read_glb(path):
    data = open(path, 'rb').read()
    magic, _, _ = struct.unpack_from('<4sII', data, 0)
    if magic != b'glTF':
        raise ValueError('rig.glb is not a binary glTF file')
    offset, doc, blob = 12, None, b''
    while offset < len(data):
        size, kind = struct.unpack_from('<I4s', data, offset)
        body = data[offset + 8:offset + 8 + size]
        offset += 8 + size
        if kind == b'JSON':
            doc = json.loads(body)
        elif kind == b'BIN\0':
            blob = bytes(body)
    return doc, blob


def write_glb(path, doc, blob):
    blob += b'\0' * (-len(blob) % 4)
    doc['buffers'] = [{'byteLength': len(blob)}]
    js = json.dumps(doc, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(blob)))
        file.write(struct.pack('<I4s', len(js), b'JSON') + js)
        file.write(struct.pack('<I4s', len(blob), b'BIN\0') + blob)


def canon_name(name):
    base = re.sub(r'^.*mixamorig[:_.]?', '', name) if 'mixamorig' in name else re.split(r'[:|]', name)[-1]
    return re.sub(r'\.\d+$', '', base)


class Rig:
    """The rest pose of a skinned Mixamo GLB: hierarchy, world rotations and positions, the 52 bones' nodes."""

    def __init__(self, doc):
        nodes = doc['nodes']
        n = len(nodes)
        self.n = n
        self.parent = [-1] * n
        for i, nd in enumerate(nodes):
            for c in nd.get('children', []):
                self.parent[c] = i
        self.local = np.zeros((n, 4, 4))
        for i, nd in enumerate(nodes):
            if 'matrix' in nd:
                self.local[i] = np.array(nd['matrix'], float).reshape(4, 4).T
            else:
                m = np.eye(4)
                m[:3, :3] = Rot.from_quat(nd.get('rotation', [0, 0, 0, 1])).as_matrix() * np.array(nd.get('scale', [1, 1, 1]))[None, :]
                m[:3, 3] = nd.get('translation', [0, 0, 0])
                self.local[i] = m
        roots = [i for i in range(n) if self.parent[i] < 0]
        self.order, stack = [], roots[::-1]
        while stack:
            i = stack.pop()
            self.order.append(i)
            stack += nodes[i].get('children', [])[::-1]
        self.world = np.zeros((n, 4, 4))
        for i in self.order:
            p = self.parent[i]
            self.world[i] = self.local[i] if p < 0 else self.world[p] @ self.local[i]
        scale = np.linalg.norm(self.world[:, :3, :3], axis=1)           # per column
        self.scale = scale.mean(axis=1)
        self.Rw = self.world[:, :3, :3] / np.maximum(scale[:, None, :], 1e-12)
        self.Pw = self.world[:, :3, 3].copy()
        self.bone = {}
        skin = {j for s in doc.get('skins', []) for j in s.get('joints', [])}
        for i in sorted(range(n), key=lambda k: (k not in skin, k)):
            name = canon_name(nodes[i].get('name', ''))
            if name in BONES and name not in self.bone:
                self.bone[name] = i
        self.names = {b: nodes[i].get('name', b) for b, i in self.bone.items()}
        self.children = [nd.get('children', []) for nd in nodes]

    def offset(self, i):
        """Rest offset of node i in its parent's rotation frame (world units)."""
        p = self.parent[i]
        return self.Pw[i] if p < 0 else self.Rw[p].T @ (self.Pw[i] - self.Pw[p])

    def rest_local_rot(self, i):
        p = self.parent[i]
        return self.Rw[i] if p < 0 else self.Rw[p].T @ self.Rw[i]


class Source:
    """What a source model hands over, in the canonical frame (Y up, facing +Z at the start, metres).
    joint: bone name -> source joint index. D: (T, J, 3, 3) rotation of each source joint from its rest, canonical frame.
    rest: (J, 3) rest positions. pelvis: (T, 3) pelvis position per frame. contacts: {'Left': (T,), 'Right': (T,)} bool or None."""

    def __init__(self, joint, D, rest, pelvis, fps, contacts=None):
        self.joint, self.D, self.rest, self.pelvis, self.fps, self.contacts = joint, D, rest, np.asarray(pelvis, float), float(fps), contacts


# ---------------------------------------------------------------- contacts and foot lock
def clean_flags(f, min_len=3, max_gap=2):
    f = f.astype(bool).copy()
    n, i = len(f), 0
    while i < n:
        if not f[i]:
            j = i
            while j < n and not f[j]:
                j += 1
            if 0 < i and j < n and j - i <= max_gap:
                f[i:j] = True
            i = j
        else:
            i += 1
    i = 0
    while i < n:
        if f[i]:
            j = i
            while j < n and f[j]:
                j += 1
            if j - i < min_len:
                f[i:j] = False
            i = j
        else:
            i += 1
    return f


def spans(flags, min_len=3):
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def skate_cm(P, foot, flags):
    both = flags[1:] & flags[:-1]
    return float(np.linalg.norm(np.diff(P[:, foot][:, [0, 2]], axis=0)[both], axis=1).sum() * 100)


# ---------------------------------------------------------------- the solve
def solve(rig, src, smoothing='light', lock=True, say=lambda *_: None):
    """Returns dict: nodes (mapped node ids, in order), bones, q (T, K, 4) local rotations, hips (T, 3) local translation of Hips,
    plus numbers measured on the way."""
    if 'Hips' not in rig.bone:
        raise ValueError('The rig has no Hips bone (mixamorig:Hips).')
    T = len(src.pelvis)
    hips = rig.bone['Hips']
    mapped = [b for b in BONES if b in rig.bone and b in src.joint]
    node_of = rig.bone

    # subtree under Hips, parents first
    sub = [i for i in rig.order if i == hips or any(a == hips for a in _ancestors(rig, i))]
    at = {n: k for k, n in enumerate(sub)}
    S = len(sub)

    def leg_len(side):
        up, leg, foot = (node_of.get(f'{side}{b}') for b in ('UpLeg', 'Leg', 'Foot'))
        return None if None in (up, leg, foot) else np.linalg.norm(rig.Pw[up] - rig.Pw[leg]) + np.linalg.norm(rig.Pw[leg] - rig.Pw[foot])

    def src_leg_len(side):
        j = [src.joint.get(f'{side}{b}') for b in ('UpLeg', 'Leg', 'Foot')]
        return None if None in j else np.linalg.norm(src.rest[j[0]] - src.rest[j[1]]) + np.linalg.norm(src.rest[j[1]] - src.rest[j[2]])
    ratios = [leg_len(s) / src_leg_len(s) for s in ('Left', 'Right') if leg_len(s) and src_leg_len(s)]
    ratio = float(np.mean(ratios)) if ratios else 1.0

    # rest-direction alignment, per mapped bone
    align = {}
    for b in BODY + BONES[len(BODY):]:
        if b not in mapped:
            continue
        child = CHILD.get(b)
        if child in mapped:
            dt = rig.Pw[node_of[child]] - rig.Pw[node_of[b]]
            ds = src.rest[src.joint[child]] - src.rest[src.joint[b]]
            align[b] = arc(dt, ds) if np.linalg.norm(dt) > 1e-9 and np.linalg.norm(ds) > 1e-9 else np.eye(3)
        else:
            p = rig.parent[node_of[b]]
            parent_bone = next((k for k, v in node_of.items() if v == p), None)
            align[b] = align.get(parent_bone, np.eye(3))

    # target world rotation of every mapped bone, every frame
    G = np.zeros((T, S, 3, 3))
    L = np.zeros((T, S, 3, 3))
    say('Transferring the rotations', 1, 6)
    glob = {b: np.einsum('tij,jk->tik', src.D[:, src.joint[b]], align[b] @ rig.Rw[node_of[b]]) for b in mapped}
    mapped_nodes = {node_of[b]: b for b in mapped}
    for k, n in enumerate(sub):
        p = rig.parent[n]
        gp = G[:, at[p]] if p in at else np.broadcast_to(rig.Rw[p] if p >= 0 else np.eye(3), (T, 3, 3))
        if n in mapped_nodes:
            G[:, k] = glob[mapped_nodes[n]]
            L[:, k] = np.swapaxes(gp, -1, -2) @ G[:, k]
        else:
            L[:, k] = rig.rest_local_rot(n)
            G[:, k] = gp @ L[:, k]

    # the pelvis path, in the target's units
    rest_p = src.rest[src.joint['Hips']] if 'Hips' in src.joint else src.pelvis[0]
    hp = np.tile(rig.Pw[hips], (T, 1))
    hp[:, [0, 2]] += ratio * (src.pelvis[:, [0, 2]] - src.pelvis[0, [0, 2]])
    hp[:, 1] += ratio * (src.pelvis[:, 1] - rest_p[1])

    # smoothing of the local rotations and the path
    mapped_k = np.array([at[node_of[b]] for b in mapped])
    if SMOOTHING.get(smoothing) and T >= 4:
        say('Smoothing', 2, 6)
        mc, beta = SMOOTHING[smoothing]
        q = hemisphere(to_quat(L[:, mapped_k]))
        fing = np.array(['Hand' in b and b[-1].isdigit() for b in mapped])
        out = q.copy()
        out[:, ~fing] = one_euro(q[:, ~fing], src.fps, mc, beta)
        if fing.any():
            out[:, fing] = one_euro(q[:, fing], src.fps, mc * 0.7, beta)
        out /= np.linalg.norm(out, axis=-1, keepdims=True)
        L[:, mapped_k] = to_mat(out)
        hp = one_euro(hp, src.fps, mc * 1.5, beta * 2)

    off = {n: rig.offset(n) for n in sub}

    def forward(loc, path):
        g = np.zeros((T, S, 3, 3))
        p = np.zeros((T, S, 3))
        for k, n in enumerate(sub):
            par = rig.parent[n]
            if k == 0:
                gp = np.broadcast_to(rig.Rw[par] if par >= 0 else np.eye(3), (T, 3, 3))
                g[:, 0] = gp @ loc[:, 0]
                p[:, 0] = path
            else:
                pk = at[par]
                g[:, k] = g[:, pk] @ loc[:, k]
                p[:, k] = p[:, pk] + np.einsum('tij,j->ti', g[:, pk], off[n])
        return g, p

    G, P = forward(L, hp)

    # floor: the lowest of feet and toes sits where the rest pose's did
    feet = {s: [node_of[f'{s}{b}'] for b in ('Foot', 'ToeBase') if f'{s}{b}' in node_of] for s in ('Left', 'Right')}
    low_ids = [at[n] for s in feet for n in feet[s]]
    metrics = {'legRatio': round(ratio, 3)}
    if low_ids:
        rest_low = min(rig.Pw[n][1] for s in feet for n in feet[s])
        shift = rest_low - float(np.percentile(P[:, low_ids, 1].min(1), 5))
        hp[:, 1] += shift
        P[:, :, 1] += shift
        metrics['floorShiftCm'] = round(shift * 100, 1)

    # contacts and the lock
    flags, before, after = {}, 0.0, 0.0
    if lock:
        say('Planting the feet', 3, 6)
        height = max(float(np.ptp(rig.Pw[[node_of[b] for b in mapped], 1])), 1e-6)
        for s in ('Left', 'Right'):
            if len(feet[s]) < 1 or f'{s}UpLeg' not in node_of or f'{s}Leg' not in node_of:
                continue
            ids = [at[n] for n in feet[s]]
            h = P[:, ids, 1].min(1)
            xz = P[:, ids][:, :, [0, 2]].mean(1)
            v = np.zeros(T)
            if T > 2:
                v[1:-1] = np.linalg.norm(xz[2:] - xz[:-2], axis=1) * src.fps / 2
                v[0], v[-1] = v[1], v[-2]
            low = h < np.percentile(h, 5) + 0.035 * height
            if src.contacts and s in src.contacts and len(src.contacts[s]) == T:
                f = src.contacts[s] & low & (v < 0.6)
            else:
                f = low & (v < 0.35)
            flags[s] = clean_flags(f)
            foot = at[node_of[f'{s}Foot']]
            before += skate_cm(P, foot, flags[s])
        weights = {}
        goals = {}
        for s, f in flags.items():
            w = np.zeros(T)
            foot = at[node_of[f'{s}Foot']]
            goals[s] = np.zeros((T, 3))
            for a, b in spans(f):
                goal = P[a:b, foot].mean(0)
                goals[s][a:b] = goal
                w[a:b] = 1
                for k in range(1, EASE + 1):
                    val = smoothstep(1 - k / (EASE + 1))
                    for idx in (a - k, b - 1 + k):
                        if 0 <= idx < T and not f[idx]:
                            w[idx] = max(w[idx], val)
                            goals[s][idx] = goal
            weights[s] = w
        for s in weights:
            up, leg, foot = (at[node_of[f'{s}{b}']] for b in ('UpLeg', 'Leg', 'Foot'))
            l1, l2 = np.linalg.norm(rig.Pw[node_of[f'{s}UpLeg']] - rig.Pw[node_of[f'{s}Leg']]), np.linalg.norm(rig.Pw[node_of[f'{s}Leg']] - rig.Pw[node_of[f'{s}Foot']])
            off_foot = off[node_of[f'{s}Foot']]
            toe = node_of.get(f'{s}ToeBase')
            fwd = (rig.Pw[toe] - rig.Pw[node_of[f'{s}Foot']]) if toe is not None else np.array([0, 0, 1.0])
            fwd[1] = 0
            fwd = rig.Rw[node_of[f'{s}Foot']].T @ (fwd / (np.linalg.norm(fwd) + 1e-12))
            pu, pl = at[rig.parent[node_of[f'{s}UpLeg']]], up
            for t in np.nonzero(weights[s] > 0)[0]:
                w = weights[s][t]
                hip, knee, ankle = P[t, up], P[t, leg], P[t, foot]
                want = ankle * (1 - w) + goals[s][t] * w
                vec = want - hip
                d = np.linalg.norm(vec)
                if d < 1e-9:
                    continue
                u = vec / d
                dd = min(max(d, abs(l1 - l2) + 1e-4), 0.985 * (l1 + l2))
                a = (l1 * l1 - l2 * l2 + dd * dd) / (2 * dd)
                hgt = math.sqrt(max(l1 * l1 - a * a, 0.0))
                pole = G[t, foot] @ fwd
                pole = pole - u * np.dot(pole, u)
                if np.linalg.norm(pole) < 1e-6:
                    pole = (knee - hip) - u * np.dot(knee - hip, u)
                pole /= np.linalg.norm(pole) + 1e-12
                k2 = hip + u * a + pole * hgt
                goal_pos = hip + u * dd
                r1 = arc(knee - hip, k2 - hip)
                g_up = r1 @ G[t, up]
                g_leg = r1 @ G[t, leg]
                ankle_tmp = k2 + g_leg @ off_foot
                g_leg = arc(ankle_tmp - k2, goal_pos - k2) @ g_leg
                L[t, up] = G[t, pu].T @ g_up
                L[t, leg] = g_up.T @ g_leg
                L[t, foot] = g_leg.T @ G[t, foot]
        G, P = forward(L, hp)
        for s, f in flags.items():
            after += skate_cm(P, at[node_of[f'{s}Foot']], f)
        metrics.update(footSkateBeforeCm=round(before, 1), footSkateAfterCm=round(after, 1),
                       contactFrames={s: int(f.sum()) for s, f in flags.items()})

    q = hemisphere(to_quat(L[:, mapped_k]))
    par = rig.parent[hips]
    if par >= 0:
        t_local = np.einsum('ji,tj->ti', rig.Rw[par], hp - rig.Pw[par]) / max(rig.scale[par], 1e-12)
    else:
        t_local = hp.copy()
    return {'nodes': [node_of[b] for b in mapped], 'bones': mapped, 'q': q, 'hips': t_local, 'hipsWorld': hp, 'metrics': metrics, 'missing': [b for b in BONES if b not in mapped]}


def _ancestors(rig, i):
    while rig.parent[i] >= 0:
        i = rig.parent[i]
        yield i


# ---------------------------------------------------------------- output
def write_clip(doc, blob, rig, solved, fps, glb_path, curves_path, name='clip', source=''):
    T = len(solved['q'])
    views, accessors = doc.setdefault('bufferViews', []), doc.setdefault('accessors', [])

    def add(array, kind, extra=None):
        nonlocal blob
        blob += b'\0' * (-len(blob) % 4)
        data = np.ascontiguousarray(array, dtype='<f4')
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': data.nbytes})
        blob += data.tobytes()
        acc = {'bufferView': len(views) - 1, 'componentType': 5126, 'count': len(data), 'type': kind}
        if extra:
            acc.update(extra)
        accessors.append(acc)
        return len(accessors) - 1

    times = np.arange(T) / fps
    t_acc = add(times, 'SCALAR', {'min': [float(times[0])], 'max': [float(times[-1])]})
    samplers, channels = [], []
    for k, node in enumerate(solved['nodes']):
        samplers.append({'input': t_acc, 'output': add(solved['q'][:, k], 'VEC4'), 'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': node, 'path': 'rotation'}})
    samplers.append({'input': t_acc, 'output': add(solved['hips'], 'VEC3'), 'interpolation': 'LINEAR'})
    channels.append({'sampler': len(samplers) - 1, 'target': {'node': rig.bone['Hips'], 'path': 'translation'}})
    doc['animations'] = [{'name': name, 'samplers': samplers, 'channels': channels}]
    write_glb(glb_path, doc, blob)
    names = [doc['nodes'][n].get('name', b) for n, b in zip(solved['nodes'], solved['bones'])]
    curves = {'fps': fps, 'frames': T, 'seconds': round((T - 1) / fps, 4), 'source': source, 'up': 'Y', 'forward': '+Z',
              'bones': names, 'rotation': 'local quaternion xyzw per bone, glTF order', 'root': names[solved['bones'].index('Hips')],
              'rootTranslation': 'local translation of the root bone in its parent space',
              'rotations': np.round(solved['q'], 6).tolist(), 'translations': np.round(solved['hips'], 6).tolist()}
    with open(curves_path, 'w') as file:
        json.dump(curves, file, separators=(',', ':'))
