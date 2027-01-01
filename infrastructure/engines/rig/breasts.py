"""Breast bones for a rigged GLB. An adult female chest is found from the mesh itself (how far the front of the chest stands out of its own line from the fold to the upper chest), and each side gets a
bone with a tip, weighted automatically. A flat chest gets nothing. The file is patched in place the way rest_pose.standard_rest does it: translations only, the layout and maps untouched, the new
inverse bind matrices appended as a new buffer view at the end of the BIN chunk."""
import json
import struct

import numpy as np

NAMES = ('LeftBreast', 'LeftBreastTip', 'RightBreast', 'RightBreastTip')
HELPERS = {'aistudio:LeftBreast': 'Spine2', 'aistudio:LeftBreastTip': 'aistudio:LeftBreast', 'aistudio:RightBreast': 'Spine2', 'aistudio:RightBreastTip': 'aistudio:RightBreast'}
ARM_KEYS = ('Arm', 'ForeArm', 'Shoulder', 'Neck', 'Head')


def bone_key(name):
    for prefix in ('mixamorig:', 'mixamorig_', 'mixamorig'):
        if (name or '').startswith(prefix):
            return name[len(prefix):]
    return name or ''


def smoothstep(low, high, x):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _vertex_normals(points, faces):
    corner = points[faces]
    face_normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    total = np.zeros_like(points)
    for k in range(3):
        np.add.at(total, faces[:, k], face_normal)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


def _smooth(w, free, one, two, rounds=3):
    count = np.bincount(one, minlength=len(w)).astype(np.float64)
    for _ in range(rounds):
        around = np.bincount(one, weights=w[two], minlength=len(w))
        mean = np.where(count > 0, around / np.maximum(count, 1), w)
        w = np.where(free, 0.5 * w + 0.5 * mean, 0.0)
    return w


def _column_baseline(x, y, z, usable, low, high, height):
    """The straight line, per column of x, between the front surface at the lower and the upper end of the band."""
    width = 0.012 * height
    edge = 0.01 * height
    left = x.min()
    bins = int((x.max() - left) / width) + 3
    index = np.clip(((x - left) / width).astype(int) + 1, 0, bins - 1)
    ends = []
    for lo, hi in ((low, low + edge), (high - edge, high)):
        top = np.full(bins, -np.inf)
        pick = usable & (y >= lo) & (y <= hi)
        np.maximum.at(top, index[pick], z[pick])
        padded = np.maximum(np.maximum(top, np.r_[-np.inf, top[:-1]]), np.r_[top[1:], -np.inf])
        good = np.isfinite(padded)
        if not good.any():
            return None
        centre = np.arange(bins)
        ends.append(np.interp(centre, centre[good], padded[good])[index])
    along = np.clip((y - low) / (high - low), 0, 1)
    return ends[0] * (1 - along) + ends[1] * along


def add_breasts(path, log=print):
    """Gives a rigged GLB two breast bones with skin weights when the chest stands out. Returns the metrics, or None when nothing was added."""
    with open(path, 'rb') as file:
        data = file.read()
    json_length = struct.unpack('<I', data[12:16])[0]
    doc = json.loads(data[20:20 + json_length])
    bin_length = struct.unpack('<I', data[20 + json_length:24 + json_length])[0]
    blob = bytearray(data[28 + json_length:28 + json_length + bin_length])
    if not doc.get('skins'):
        return None
    types = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    sizes = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

    def accessor(index):
        item = doc['accessors'][index]
        view = doc['bufferViews'][item['bufferView']]
        size = sizes[item['type']]
        kind = np.dtype(types[item['componentType']])
        offset = view.get('byteOffset', 0) + item.get('byteOffset', 0)
        return np.ndarray((item['count'], size), kind, blob, offset, (view.get('byteStride') or size * kind.itemsize, kind.itemsize))

    nodes = doc['nodes']
    skin = doc['skins'][0]
    joints = skin['joints']
    names = {bone_key(nodes[index].get('name')): index for index in joints}
    if any(name in nodes[i].get('name', '') for i in joints for name in ('aistudio:LeftBreast', 'aistudio:RightBreast')):
        return None
    need = ('Spine1', 'Spine2', 'Neck', 'LeftArm', 'RightArm')
    if any(key not in names for key in need) or any(nodes[index].get('rotation') or nodes[index].get('matrix') for index in joints):
        return None
    parent = {child: index for index, node in enumerate(nodes) for child in node.get('children', [])}

    def world(index):
        here = np.array(nodes[index].get('translation', [0, 0, 0]), dtype=np.float64)
        return here + world(parent[index]) if index in parent else here

    place = {key: world(names[key]) for key in need}
    primitives = [primitive for node in nodes if 'skin' in node and 'mesh' in node for primitive in doc['meshes'][node['mesh']]['primitives']]
    if not primitives or any('JOINTS_0' not in p['attributes'] or 'indices' not in p for p in primitives):
        return None
    if any(doc['accessors'][p['attributes']['WEIGHTS_0']]['componentType'] != 5126 for p in primitives):
        log('The breasts: weights are not float, skipped')
        return None

    points, bones, weights, faces, spans = [], [], [], [], []
    base = 0
    for primitive in primitives:
        a = primitive['attributes']
        position = np.asarray(accessor(a['POSITION']), dtype=np.float64)
        points.append(position)
        bones.append(accessor(a['JOINTS_0']))
        weights.append(accessor(a['WEIGHTS_0']))
        faces.append(accessor(primitive['indices']).reshape(-1, 3).astype(np.int64) + base)
        spans.append((base, base + len(position)))
        base += len(position)
    P = np.concatenate(points)
    B = np.concatenate([np.asarray(b, dtype=np.int64) for b in bones])
    W = np.concatenate([np.asarray(w, dtype=np.float64) for w in weights])
    F = np.concatenate(faces)
    N = _vertex_normals(P, F)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    H = float(y.max() - y.min())

    # the bone each vertex mostly follows
    slot_key = np.array([bone_key(nodes[index].get('name')) for index in joints])
    main = slot_key[B[np.arange(len(B)), W.argmax(axis=1)]]
    blocked = np.array([any(k.endswith(s) or s in k for s in ARM_KEYS) or 'Hand' in k for k in main])

    # the band runs from the upper belly, below any fold however full the bust, to the upper chest
    low, high = min(place['Spine1'][1], place['Spine2'][1] - 0.12 * (place['Neck'][1] - place['Spine1'][1]) * 3), (place['Spine2'][1] + place['Neck'][1]) / 2
    middle = place['Spine2'][0]
    in_band = (y >= low) & (y <= high) & ~blocked
    base_z = _column_baseline(x, y, z, in_band & (N[:, 2] > 0), low, high, H)
    if base_z is None:
        return None
    protrusion = np.where(in_band, z - base_z, 0.0)

    sign_left = 1.0 if place['LeftArm'][0] > middle else -1.0
    found = {}
    for side, sign in (('Left', sign_left), ('Right', -sign_left)):
        lateral = (x - middle) * sign
        candidate = in_band & (N[:, 2] > 0.3) & (lateral >= 0.02 * H) & (lateral <= 0.17 * H)
        if not candidate.any():
            return None
        ids = np.nonzero(candidate)[0]
        apex_id = ids[np.argmax(z[ids])]
        p_max = float(protrusion[apex_id])
        if p_max < 0.012 * H:
            log(f'The breasts: {side} protrusion {p_max / H:.4f} H, a flat chest')
            return None
        apex = P[apex_id]
        near = ids[protrusion[ids] > 0.25 * p_max]
        R = float(np.clip(np.quantile(np.linalg.norm(P[near] - apex, axis=1), 0.9), 0.035 * H, 0.075 * H))
        d = np.linalg.norm(P - apex, axis=1)
        w = 0.9 * (1 - smoothstep(0.35 * R, R, d)) * np.clip(protrusion / (0.4 * p_max), 0, 1)
        w *= smoothstep(0.004 * H, 0.02 * H, lateral)
        free = in_band & (y <= place['Neck'][1]) & (lateral > 0)
        w = np.where(free, w, 0.0)
        w = _smooth(w, free, np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]), np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]))
        found[side] = {'apex': apex, 'R': R, 'p_max': p_max, 'w': w}

    count = len(joints)
    base_slot = {'Left': count, 'Right': count + 2}
    merged = 0
    counts = {}
    new_b, new_w = B.copy(), W.copy()
    for side in ('Left', 'Right'):
        info = found[side]
        w = info['w']
        on = np.nonzero(w > 0.005)[0]
        counts[side] = int(len(on))
        if not len(on):
            return None
        height = float((w[on] * y[on]).sum() / w[on].sum())
        pivot = np.array([info['apex'][0], height, info['apex'][2] - 0.9 * info['R']])
        away = info['apex'] - pivot
        tip = info['apex'] + 0.01 * H * away / max(np.linalg.norm(away), 1e-12)
        info.update(pivot=pivot, tip=tip)
        scaled = new_w[on] * (1 - w[on])[:, None]
        stacked_w = np.concatenate([scaled, w[on][:, None]], axis=1)
        stacked_b = np.concatenate([new_b[on], np.full((len(on), 1), base_slot[side])], axis=1)
        top = np.argsort(-stacked_w, axis=1, kind='stable')[:, :4]
        rows = np.arange(len(on))[:, None]
        kept_w, kept_b = stacked_w[rows, top], stacked_b[rows, top]
        kept_w = kept_w / np.maximum(kept_w.sum(axis=1, keepdims=True), 1e-12)
        kept_w = np.where(kept_w < 0.01, 0.0, kept_w)
        kept_w = kept_w / np.maximum(kept_w.sum(axis=1, keepdims=True), 1e-12)
        kept_b = np.where(kept_w > 0, kept_b, 0)
        new_w[on], new_b[on] = kept_w, kept_b
        merged += len(on)
    # a vertex both sides reached would have been merged twice: it is only possible at the midline, where the taper keeps either weight at zero
    for primitive, (start, end), jarr, warr in zip(primitives, spans, bones, weights):
        jarr[:] = new_b[start:end].astype(jarr.dtype)
        warr[:] = new_w[start:end].astype(warr.dtype)
    if doc['accessors'][primitives[0]['attributes']['JOINTS_0']]['componentType'] == 5121 and count + 4 > 255:
        return None

    # the skeleton: four nodes, translation only
    spine = names['Spine2']
    origin = world(spine)
    fresh = {}
    for side in ('Left', 'Right'):
        info = found[side]
        root, tip = len(nodes), len(nodes) + 1
        nodes.append({'name': f'aistudio:{side}Breast', 'translation': [float(v) for v in info['pivot'] - origin], 'children': [tip]})
        nodes.append({'name': f'aistudio:{side}BreastTip', 'translation': [float(v) for v in info['tip'] - info['pivot']]})
        nodes[spine].setdefault('children', []).append(root)
        fresh[f'{side}Breast'], fresh[f'{side}BreastTip'] = (root, info['pivot']), (tip, info['tip'])
    order = [fresh[name] for name in NAMES]
    joints.extend(index for index, _ in order)
    # the inverse bind matrices, appended at the end of the BIN
    item = doc['accessors'][skin['inverseBindMatrices']]
    old = np.array(accessor(skin['inverseBindMatrices']), dtype=np.float32)
    extra = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (4, 1))
    for row, (_, at) in enumerate(order):
        extra[row, 12:15] = -at
    blob.extend(b'\0' * (-len(blob) % 4))
    offset = len(blob)
    stacked = np.concatenate([old, extra]).astype(np.float32)
    blob.extend(stacked.tobytes())
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': offset, 'byteLength': stacked.nbytes})
    item['bufferView'] = len(doc['bufferViews']) - 1
    item.pop('byteOffset', None)
    item['count'] = len(stacked)
    item.pop('min', None)
    item.pop('max', None)
    doc['buffers'][0]['byteLength'] = len(blob)

    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(blob)))
        file.write(struct.pack('<I4s', len(text), b'JSON'))
        file.write(text)
        file.write(struct.pack('<I4s', len(blob), b'BIN\0'))
        file.write(blob)
    metrics = {'height': H}
    for side in ('Left', 'Right'):
        info = found[side]
        metrics[side.lower()] = {'apex': [float(v) for v in info['apex']], 'pivot': [float(v) for v in info['pivot']], 'tip': [float(v) for v in info['tip']],
                                 'radius': info['R'], 'protrusion': info['p_max'], 'vertices': counts[side]}
    log(f'The breasts: {counts["Left"]} and {counts["Right"]} vertices weighted')
    return metrics
