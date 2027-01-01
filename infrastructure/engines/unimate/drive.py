"""Decodes the sampled features into local rotations on the rig's canonical skeleton, locks the feet, and writes curves.json and clip.glb.
Foot lock, in plain numpy: contacts are found the way justrigit does (foot low and slow, short gaps closed, short contacts dropped), the
ankle is planted at its mean place for the whole contact (eased in and out over 5 frames, as jethac's lock does) and the leg is solved by
two-bone IK, the foot keeping its orientation in the world."""
import json
import os
import sys

import numpy as np

from engine_job import say

# bpy first: UniMate's own animate code imports it before anything else.
from data_process.mesh_animation.common import check_canonical_order, drive_and_export, load_character  # noqa: E402
from Animation import Animation, Quaternions  # noqa: E402
from unimate.utils.motion_utils import recover_unimate_anim_from_rot  # noqa: E402


def fk(R, root, parents, offsets):
    T, J = R.shape[:2]
    G = np.zeros_like(R)
    P = np.zeros((T, J, 3))
    for j in range(J):
        p = int(parents[j])
        if p < 0:
            G[:, j], P[:, j] = R[:, j], root
        else:
            G[:, j] = G[:, p] @ R[:, j]
            P[:, j] = P[:, p] + G[:, p] @ offsets[j]
    return G, P


def mat_to_quat(m):
    """(..., 3, 3) rotation matrices to (..., 4) wxyz."""
    m = np.asarray(m, dtype=np.float64)
    q = np.empty(m.shape[:-2] + (4,))
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    for idx in np.ndindex(m.shape[:-2]):
        r = m[idx]
        if tr[idx] > 0:
            s = 2 * np.sqrt(tr[idx] + 1)
            q[idx] = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = 2 * np.sqrt(1 + r[0, 0] - r[1, 1] - r[2, 2])
            q[idx] = [(r[2, 1] - r[1, 2]) / s, s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = 2 * np.sqrt(1 + r[1, 1] - r[0, 0] - r[2, 2])
            q[idx] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s]
        else:
            s = 2 * np.sqrt(1 + r[2, 2] - r[0, 0] - r[1, 1])
            q[idx] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def swing(a, b):
    """The smallest rotation taking direction a to direction b."""
    a, b = a / (np.linalg.norm(a) + 1e-12), b / (np.linalg.norm(b) + 1e-12)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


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


def find_feet(clean, raw):
    """{side: (ankle, toe or None)} by the cleaned labels, else by the raw names."""
    out = {}
    for side in ('left', 'right'):
        ankle = toe = None
        for i, (c, r) in enumerate(zip(clean, raw)):
            c, r = str(c).lower().replace('_', ' '), str(r).lower()
            if c == f'{side} foot' or (ankle is None and side in r and 'foot' in r):
                ankle = i
            if c == f'{side} toe' or (toe is None and side in r and 'toe' in r and 'end' not in r):
                toe = i
        if ankle is not None:
            out[side] = (ankle, toe)
    return out


def contacts_of(P, ankle, toe, height, fps):
    k = height / 1.7
    cand = [j for j in (ankle, toe) if j is not None]
    h = P[:, cand, 1].min(1)
    xz = P[:, cand][:, :, [0, 2]].mean(1)
    v = np.zeros(len(P))
    if len(P) > 2:
        v[1:-1] = np.linalg.norm(xz[2:] - xz[:-2], axis=1) * fps / 2
        v[0], v[-1] = v[1], v[-2]
    return clean_flags((h < np.percentile(h, 5) + 0.06 * k) & (v < 0.35 * k))


def slide(P, ankle, flags):
    both = flags[1:] & flags[:-1]
    return float(np.linalg.norm(np.diff(P[:, ankle][:, [0, 2]], axis=0)[both], axis=1).sum())


def lock_feet(R, root, parents, offsets, clean, raw, height, fps):
    """Returns the new local rotations, and numbers about what was done (canonical units)."""
    G, P = fk(R, root, parents, offsets)
    feet = find_feet(clean, raw)
    info = {'footLock': 'applied', 'contactFrames': 0, 'clamped': 0}
    new = R.copy()
    before = after = 0.0
    flags_all = {}
    for side, (ankle, toe) in feet.items():
        knee = int(parents[ankle])
        hip = int(parents[knee]) if knee >= 0 else -1
        if knee < 0 or hip < 0:
            continue
        flags = contacts_of(P, ankle, toe, height, fps)
        flags_all[side] = (flags, ankle)
        before += slide(P, ankle, flags)
        l1, l2 = np.linalg.norm(offsets[knee]), np.linalg.norm(offsets[ankle])
        i = 0
        while i < len(flags):
            if not flags[i]:
                i += 1
                continue
            j = i
            while j < len(flags) and flags[j]:
                j += 1
            n = j - i
            anchor = P[i:j, ankle][:, [0, 2]].mean(0)
            ramp = max(1, min(5, n // 2))
            for f in range(i, j):
                w = min(1.0, min(f - i + 1, j - f) / (ramp + 1))
                w = w * w * (3 - 2 * w)
                target = P[f, ankle].copy()
                target[[0, 2]] = (1 - w) * target[[0, 2]] + w * anchor
                H, K, A = P[f, hip], P[f, knee], P[f, ankle]
                d = np.linalg.norm(target - H)
                reach = 0.999 * (l1 + l2)
                if d > reach:
                    info['clamped'] += 1
                    d = reach
                u = (target - H) / (np.linalg.norm(target - H) + 1e-12)
                a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
                pole = (K - H) - ((K - H) @ u) * u
                pole = pole / np.linalg.norm(pole) if np.linalg.norm(pole) > 1e-6 else np.array([0, 0, 1.0])
                K2 = H + u * a + pole * np.sqrt(max(l1 * l1 - a * a, 0.0))
                A2 = H + u * d
                s1 = swing(K - H, K2 - H)
                Gup = s1 @ G[f, hip]
                Gknee1 = s1 @ G[f, knee]
                s2 = swing(Gknee1 @ offsets[ankle], A2 - K2)
                Gknee = s2 @ Gknee1
                parent_hip = G[f, int(parents[hip])] if parents[hip] >= 0 else np.eye(3)
                new[f, hip] = parent_hip.T @ Gup
                new[f, knee] = Gup.T @ Gknee
                new[f, ankle] = Gknee.T @ G[f, ankle]
            info['contactFrames'] += n
            i = j
    if not feet:
        info['footLock'] = 'skipped: no feet found'
    _, P2 = fk(new, root, parents, offsets)
    for flags, ankle in flags_all.values():
        after += slide(P2, ankle, flags)
    return new, before, after, info


def main():
    spec = json.load(open(sys.argv[1]))
    out, rigdir, fps = spec['out'], spec['rigdir'], spec['fps']
    cond = np.load(f'{rigdir}/cond.npy', allow_pickle=True).item()
    cond = cond['rig']
    names = [str(n) for n in cond['joint_names']]
    parents = np.asarray(cond['parents'])
    offsets = np.asarray(cond['tpos_offsets'], dtype=np.float64)
    scale = float(cond['scale_factor'])
    say('Decoding the motion', 0, 3)
    data = np.load(spec['features'])[:spec['frames']]
    anim = recover_unimate_anim_from_rot(data, parents, offsets)
    frames = data.shape[0]
    root = np.asarray(anim.positions[:, 0], dtype=np.float64)
    R = anim.rotations.transforms()
    metrics = {'frames': frames, 'fps': fps, 'seconds': round(frames / fps, 3)}

    if spec.get('footLock', True):
        say('Locking the feet', 1, 3)
        tpos = np.asarray(cond['tpos_first_frame'])
        height = float(tpos[:, 1].max() - tpos[:, 1].min())
        new, before, after, info = lock_feet(R, root, parents, offsets, cond['clean_joint_names'], names, height, fps)
        q = mat_to_quat(new)
        old = anim.rotations.qs
        q = np.where((q * old).sum(-1, keepdims=True) < 0, -q, q)
        anim.rotations = Quaternions(q)
        R = new
        metrics.update(footSlide=round(after / scale, 4), footSlideBefore=round(before / scale, 4), **info)
    else:
        _, P = fk(R, root, parents, offsets)
        tpos = np.asarray(cond['tpos_first_frame'])
        height = float(tpos[:, 1].max() - tpos[:, 1].min())
        total = 0.0
        for ankle, toe in find_feet(cond['clean_joint_names'], names).values():
            total += slide(P, ankle, contacts_of(P, ankle, toe, height, fps))
        metrics.update(footSlide=round(total / scale, 4), footLock='off')

    with open(f'{out}/curves.json', 'w') as file:
        json.dump({
            'space': 'canonical: Y up, +Z forward, the rig scaled by scaleFactor (metres = canonical / scaleFactor)',
            'bones': names, 'parents': parents.tolist(), 'fps': fps, 'frames': frames, 'scaleFactor': scale,
            'rotations': np.round(anim.rotations.qs, 6).tolist(), 'rotationOrder': 'wxyz, local, bvh convention of the canonical skeleton',
            'rootTranslation': np.round(root, 6).tolist(), 'restOffsets': np.round(offsets, 6).tolist(),
            'tposGlobalRotations': np.round(np.asarray(cond['tpos_global_rotations']), 6).tolist(), 'prompts': spec['prompts'],
        }, file)

    say('Writing the clip', 2, 3)
    char = load_character(f'{rigdir}/rig.glb')
    check_canonical_order(char, names, f'{rigdir}/cond.npy')
    rest = Animation(rotations=Quaternions.id((1, len(names))), positions=offsets[None], orients=Quaternions.id(len(names)), offsets=offsets, parents=parents)
    drive_and_export(char, anim, rest, names, fps=fps, output_path_no_ext=f'{out}/clip', formats=('glb',), extra_bones_strategy='merge',
                     tpos_global_rot=np.asarray(cond['tpos_global_rotations']))
    if not os.path.exists(f'{out}/clip.glb'):
        raise RuntimeError('Blender wrote no clip.glb')
    with open('/tmp/unimate/metrics.json', 'w') as file:
        json.dump(metrics, file)


main()
