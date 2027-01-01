"""The rest pose motion models expect: palms down, the index finger forward. A person is drawn with their palms to the camera, because only then do the fingers stand apart in a front view and survive into the mesh.
Every motion model and retargeter takes the palms-down T-pose for granted, though, so on that rest an arm hanging at the side shows its palm to the front, and with no twist bones the skin wrings itself at the wrist.
So the forearm is turned here, once, as a real forearm pronates: nothing at the elbow, all of it at the wrist. The file is patched in place, its layout and maps untouched."""
import json
import struct

import numpy as np

FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
# the turn runs along the forearm, from just past the elbow to just before the wrist
START, END = 0.05, 0.95
# less than this is a hand that is already down
SMALLEST = np.radians(12)


def bone_key(name):
    for prefix in ('mixamorig:', 'mixamorig_', 'mixamorig'):
        if (name or '').startswith(prefix):
            return name[len(prefix):]
    return name or ''


def _unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-12)


def _turned(points, axis, angles):
    """Rodrigues, about a line through the origin, each point by its own angle."""
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    return points * cos + np.cross(axis, points) * sin + axis * (points @ axis)[:, None] * (1 - cos)


def _steady_chest(accessor, primitives, names, place, joints):
    """An automatic skin lets the arm and shoulder bones reach onto the chest, so that a chest pinches and a bust folds when the arm comes forward. What lies inward of the arm's root, and below the top of the shoulder, belongs to the ribs: the arm's share of it goes to the chest bone, fading in towards the armpit so the deltoid still follows the arm."""
    chest = names.get('Spine2')
    if chest is None:
        return 0
    slot_of = {index: slot for slot, index in enumerate(joints)}
    target = slot_of[chest]
    middle = place[chest]
    moved = 0
    for side in ('Left', 'Right'):
        arm, shoulder = names[f'{side}Arm'], names[f'{side}Shoulder']
        root = place[arm]
        width = max(abs(root[0] - middle[0]), 1e-6)
        sign = 1.0 if root[0] > middle[0] else -1.0
        for primitive in primitives:
            attributes = primitive['attributes']
            points = accessor(attributes['POSITION'])
            bones = accessor(attributes['JOINTS_0'])
            weights = accessor(attributes['WEIGHTS_0'])
            inward = (points[:, 0] - middle[0]) * sign / width
            below = (root[1] - points[:, 1]) / width
            front_of_arm = np.clip((inward - 0.62) / 0.33, 0, 1)
            # its share of the arm: all of it out past the root, none of it on the ribs below the armpit
            keep_arm = np.where(below > -0.1, front_of_arm * front_of_arm * (3 - 2 * front_of_arm), 1.0)
            keep_shoulder = np.where(below > 0.2, np.clip((inward - 0.35) / 0.45, 0, 1), 1.0)
            for bone, keep in ((slot_of[arm], keep_arm), (slot_of[shoulder], keep_shoulder)):
                on = np.nonzero((bones == bone).any(axis=1) & (keep < 1) & (inward > 0))[0]
                for vertex in on:
                    slots = bones[vertex]
                    amount = 0.0
                    for k in range(4):
                        if slots[k] == bone and weights[vertex, k] > 0:
                            share = float(weights[vertex, k]) * (1 - float(keep[vertex]))
                            weights[vertex, k] -= share
                            amount += share
                    if amount <= 0:
                        continue
                    moved += 1
                    at = np.nonzero(slots == target)[0]
                    if len(at):
                        weights[vertex, at[0]] += amount
                        continue
                    empty = int(np.argmin(weights[vertex]))
                    # the slot given up: what little it held goes along
                    weights[vertex, empty] += amount
                    slots[empty] = target
    return moved


def _despeckle(accessor, primitives, joints, parent):
    """An automatic skin leaves the odd vertex on a bone nothing around it follows, a fingertip's point on the next finger: in a fist it stands out of the hand as a spike. Such a vertex takes the weights of those around it."""
    slot_of = {index: slot for slot, index in enumerate(joints)}
    up = np.array([slot_of.get(parent.get(index), -1) for index in joints])
    mended = 0
    for primitive in primitives:
        attributes = primitive['attributes']
        bones = accessor(attributes['JOINTS_0'])
        weights = accessor(attributes['WEIGHTS_0'])
        faces = accessor(primitive['indices']).reshape(-1, 3).astype(np.int64)
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        one, two = np.concatenate([edges[:, 0], edges[:, 1]]), np.concatenate([edges[:, 1], edges[:, 0]])
        order = np.argsort(one, kind='stable')
        one, two = one[order], two[order]
        for _ in range(3):
            main = bones[np.arange(len(bones)), weights.argmax(axis=1)].astype(np.int64)
            kin = (main[one] == main[two]) | (up[main[one]] == main[two]) | (up[main[two]] == main[one])
            friends = np.zeros(len(bones), dtype=bool)
            np.logical_or.at(friends, one, kin)
            odd = np.setdiff1d(np.unique(one), np.nonzero(friends)[0])
            if not len(odd):
                break
            for vertex in odd:
                around = two[np.searchsorted(one, vertex, 'left'):np.searchsorted(one, vertex, 'right')]
                total = {}
                for neighbour in around:
                    for bone, weight in zip(bones[neighbour], weights[neighbour]):
                        if weight > 0:
                            total[int(bone)] = total.get(int(bone), 0.0) + float(weight)
                kept = sorted(total.items(), key=lambda item: -item[1])[:4]
                whole = sum(weight for _, weight in kept)
                bones[vertex], weights[vertex] = 0, 0.0
                for slot, (bone, weight) in enumerate(kept):
                    bones[vertex, slot], weights[vertex, slot] = bone, weight / whole
            mended += len(odd)
    return mended


def standard_rest(path, log=print):
    """Turns both hands palms down in a rigged GLB. Returns the degrees each forearm turned, or None if the file is not a skinned 52-joint rig with plain rest rotations."""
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
    if any(nodes[index].get('rotation') or nodes[index].get('matrix') for index in joints) or any(f'{side}HandMiddle1' not in names for side in ('Left', 'Right')):
        return None
    parent = {child: index for index, node in enumerate(nodes) for child in node.get('children', [])}

    def world(index):
        here = np.array(nodes[index].get('translation', [0, 0, 0]), dtype=np.float64)
        return here + world(parent[index]) if index in parent else here

    place = {index: world(index) for index in joints}
    binds = accessor(skin['inverseBindMatrices'])
    primitives = [primitive for node in nodes if 'skin' in node and 'mesh' in node for primitive in doc['meshes'][node['mesh']]['primitives']]
    turned = {}
    for side in ('Left', 'Right'):
        at = lambda name: place[names[f'{side}{name}']]
        elbow, wrist = at('ForeArm'), at('Hand')
        length = np.linalg.norm(wrist - elbow)
        axis = _unit(wrist - elbow)
        across = at('HandIndex1') - at('HandPinky1')
        across = across - axis * (across @ axis)
        # the person faces +Z in a GLB
        front = np.array([0.0, 0.0, 1.0]) - axis * axis[2]
        angle = float(np.arctan2(np.cross(across, front) @ axis, across @ front))
        if abs(angle) < SMALLEST:
            turned[side] = 0.0
            continue
        arm = {names[f'{side}{name}'] for name in ('Arm', 'ForeArm', 'Hand')} | {names[key] for key in names if key.startswith(f'{side}Hand') and key != f'{side}Hand'}
        carried = np.array([index in arm for index in joints])
        for primitive in primitives:
            attributes = primitive['attributes']
            points = accessor(attributes['POSITION'])
            bones = accessor(attributes['JOINTS_0'])
            weights = accessor(attributes['WEIGHTS_0'])
            along = (points - elbow) @ axis / length
            ours = (along > 0) & ((weights * carried[bones.astype(np.int64)]).sum(axis=1) > 0.5)
            share = np.clip((along[ours] - START) / (END - START), 0, 1)
            angles = angle * share * share * (3 - 2 * share)
            points[ours] = _turned(np.asarray(points[ours], dtype=np.float64) - elbow, axis, angles) + elbow
            if 'NORMAL' in attributes:
                normals = accessor(attributes['NORMAL'])
                normals[ours] = _turned(np.asarray(normals[ours], dtype=np.float64), axis, angles)
            if 'TANGENT' in attributes:
                tangents = accessor(attributes['TANGENT'])
                tangents[ours, :3] = _turned(np.asarray(tangents[ours, :3], dtype=np.float64), axis, angles)
        # the hand's bones go with it, their frames left as they were: a rest with no rotations stays one
        everything = [key for key in names if key.startswith(f'{side}Hand') and key != f'{side}Hand']
        for key in everything:
            index = names[key]
            place[index] = _turned((place[index] - elbow)[None], axis, np.array([angle]))[0] + elbow
        turned[side] = round(float(np.degrees(angle)), 1)
    chest = _steady_chest(accessor, primitives, names, place, joints)
    log(f'The chest: {chest} weights moved off the arms')
    log(f'Stray weights: {_despeckle(accessor, primitives, joints, parent)} vertices took those around them')
    for primitive in primitives:
        points = accessor(primitive['attributes']['POSITION'])
        item = doc['accessors'][primitive['attributes']['POSITION']]
        item['min'], item['max'] = [float(value) for value in points.min(axis=0)], [float(value) for value in points.max(axis=0)]
    for slot, index in enumerate(joints):
        nodes[index]['translation'] = [float(value) for value in (place[index] - place[parent[index]] if parent.get(index) in place else place[index] - (world(parent[index]) if index in parent else 0))]
        binds[slot, 12:15] = -place[index]
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(blob)))
        file.write(struct.pack('<I4s', len(text), b'JSON'))
        file.write(text)
        file.write(struct.pack('<I4s', len(blob), b'BIN\0'))
        file.write(blob)
    log(f'Palms down: the left forearm turned {turned["Left"]} degrees, the right {turned["Right"]}')
    return turned
