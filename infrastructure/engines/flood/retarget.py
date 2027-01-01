"""SMPL-22 motion onto a Mixamo rig in a GLB: the rig comes back with one animation, plus the same curves as JSON.
Shared by the flood and sprong engines (the two copies are identical).

The source is 22 joints in SMPL order with world rotations G[t, j] measured against the source's own rest pose (rest = identity
rotations, joint positions `src_rest`), and the pelvis position per frame in metres, Y up, facing +Z. For every mapped bone the
target's world rotation is G @ M @ W0: W0 is the bone's rest world rotation in the rig, M the smallest turn that takes the rig's rest
bone direction onto the source's, so a rig in an A-pose and a source in a T-pose still agree on where every bone points."""
import json
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation

# SMPL joint order -> Mixamo bone names (without the mixamorig prefix)
BONES = ('Hips', 'LeftUpLeg', 'RightUpLeg', 'Spine', 'LeftLeg', 'RightLeg', 'Spine1', 'LeftFoot', 'RightFoot', 'Spine2', 'LeftToeBase',
         'RightToeBase', 'Neck', 'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm',
         'LeftHand', 'RightHand')
PARENT = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
# the joint whose direction from this one is the bone's own; the end bones take their parent's turn
CHILD = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21}
FOOT = 0.02  # the toe joint's height above the floor in the source, metres


def read_glb(path):
    data = open(path, 'rb').read()
    magic, _, length = struct.unpack('<4sII', data[:12])
    if magic != b'glTF':
        raise ValueError(f'{path} is not a binary glTF (.glb)')
    offset, doc, blob = 12, None, b''
    while offset < length:
        size, kind = struct.unpack('<II', data[offset:offset + 8])
        body = data[offset + 8:offset + 8 + size]
        offset += 8 + size
        if kind == 0x4E4F534A:
            doc = json.loads(body)
        elif kind == 0x004E4942:
            blob = bytes(body)
    return doc, blob


def write_glb(path, doc, blob):
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    blob += b'\0' * (-len(blob) % 4)
    total = 12 + 8 + len(text) + (8 + len(blob) if blob else 0)
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, total))
        file.write(struct.pack('<II', len(text), 0x4E4F534A) + text)
        if blob:
            file.write(struct.pack('<II', len(blob), 0x004E4942) + blob)


def canon(name):
    return re.sub(r'^mixamorig\d*', '', re.sub(r'[^a-z0-9]', '', (name or '').lower()))


def turn(u, v):
    """The smallest rotation matrix taking unit vector u to unit vector v."""
    c = float(np.dot(u, v))
    w = np.cross(u, v)
    s = float(np.linalg.norm(w))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / (s * s))


class Rig:
    def __init__(self, doc):
        self.nodes = doc['nodes']
        count = len(self.nodes)
        self.parent = [-1] * count
        for index, node in enumerate(self.nodes):
            for child in node.get('children', []):
                self.parent[child] = index
        self.local = []  # 4x4 rest matrices
        self.rotation = []  # rest local rotation matrices
        for node in self.nodes:
            if 'matrix' in node:
                matrix = np.array(node['matrix'], dtype=float).reshape(4, 4).T
                scale = np.linalg.norm(matrix[:3, :3], axis=0)
                rotation = matrix[:3, :3] / np.where(scale > 0, scale, 1)
            else:
                rotation = Rotation.from_quat(node.get('rotation', [0, 0, 0, 1])).as_matrix()
                scale = np.array(node.get('scale', [1, 1, 1]), dtype=float)
                matrix = np.eye(4)
                matrix[:3, :3] = rotation * scale
                matrix[:3, 3] = node.get('translation', [0, 0, 0])
            self.local.append(matrix)
            self.rotation.append(rotation)
        self.world = [None] * count
        self.world_rotation = [None] * count
        for index in range(count):
            self.resolve(index)

    def resolve(self, index):
        if self.world[index] is not None:
            return
        parent = self.parent[index]
        if parent < 0:
            self.world[index] = self.local[index]
            self.world_rotation[index] = self.rotation[index]
            return
        self.resolve(parent)
        self.world[index] = self.world[parent] @ self.local[index]
        self.world_rotation[index] = self.world_rotation[parent] @ self.rotation[index]

    def find(self):
        """The node of each SMPL joint, by Mixamo name (any prefix style); a missing bone raises."""
        names = {}
        for index, node in enumerate(self.nodes):
            names.setdefault(canon(node.get('name')), index)
        found, missing = [], []
        for bone in BONES:
            index = names.get(bone.lower())
            (missing if index is None else found).append(bone if index is None else index)
        if missing:
            raise ValueError('rig.glb has no Mixamo bone named ' + ', '.join(missing))
        return found


def continuous(quats):
    """Flips quaternion signs so each frame is the near side of the one before."""
    flip = np.cumprod(np.where(np.sum(quats[1:] * quats[:-1], axis=-1) < 0, -1.0, 1.0), axis=0)
    out = quats.copy()
    out[1:] *= flip[..., None]
    return out


def retarget_clip(rig_path, src_rest, world, pelvis, fps, out_glb, out_json):
    """world: [T, 22, 3, 3] source world rotations against its rest; pelvis: [T, 3] metres. Writes the GLB and the JSON.
    Returns the number of frames."""
    doc, blob = read_glb(rig_path)
    rig = Rig(doc)
    nodes = rig.find()
    src_rest = np.asarray(src_rest, dtype=float)
    world = np.asarray(world, dtype=float)
    pelvis = np.asarray(pelvis, dtype=float)
    frames = len(world)

    # per bone: the turn that takes the rig's rest bone direction onto the source's
    align = [np.eye(3)] * 22
    for joint in range(22):
        owner = joint
        while owner not in CHILD:
            owner = PARENT[owner]
            if owner < 0:
                break
        if owner < 0:
            continue
        a = rig.world[nodes[owner]][:3, 3]
        b = rig.world[nodes[CHILD[owner]]][:3, 3]
        s = src_rest[CHILD[owner]] - src_rest[owner]
        t = b - a
        if np.linalg.norm(t) > 1e-9 and np.linalg.norm(s) > 1e-9:
            align[joint] = turn(t / np.linalg.norm(t), s / np.linalg.norm(s))
    # a source turn G acts on the rig's bone like this
    target = {}
    for joint in range(22):
        target[nodes[joint]] = np.einsum('tij,jk,kl->til', world[:, joint], align[joint], rig.world_rotation[nodes[joint]])

    # every node in order, parents first: mapped bones take the target world rotation, the rest keep their rest turn
    posed = [None] * len(rig.nodes)
    quats = {}
    eye = np.broadcast_to(np.eye(3), (frames, 3, 3))

    def pose(index):
        if posed[index] is not None:
            return
        parent = rig.parent[index]
        if parent >= 0:
            pose(parent)
        above = posed[parent] if parent >= 0 else eye
        if index in target:
            local = np.einsum('tji,tjk->tik', above, target[index])
            posed[index] = target[index]
            quats[index] = Rotation.from_matrix(local).as_quat()
        else:
            posed[index] = above @ rig.rotation[index]

    for index in range(len(rig.nodes)):
        pose(index)

    # the hips: the source's travel and height, scaled to the rig's legs
    hips = nodes[0]
    toes = np.mean([rig.world[nodes[10]][1, 3], rig.world[nodes[11]][1, 3]])
    rest_hips = rig.world[hips][:3, 3]
    scale = (rest_hips[1] - toes) / max(float(src_rest[0, 1] - np.mean(src_rest[[10, 11], 1])), 1e-6)
    place = np.zeros((frames, 3))
    place[:, 0] = rest_hips[0] + scale * (pelvis[:, 0] - pelvis[0, 0])
    place[:, 2] = rest_hips[2] + scale * (pelvis[:, 2] - pelvis[0, 2])
    place[:, 1] = toes + scale * (pelvis[:, 1] - FOOT)
    parent = rig.parent[hips]
    above = np.linalg.inv(rig.world[parent]) if parent >= 0 else np.eye(4)
    homogeneous = np.concatenate([place, np.ones((frames, 1))], axis=1)
    move = (homogeneous @ above.T)[:, :3]

    # the animation
    blob = bytearray(blob)
    doc.setdefault('bufferViews', [])
    doc.setdefault('accessors', [])
    doc.setdefault('buffers', [{'byteLength': 0}])

    def add(array, kind):
        blob.extend(b'\0' * (-len(blob) % 4))
        data = np.ascontiguousarray(array, dtype='<f4')
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': data.nbytes})
        blob.extend(data.tobytes())
        accessor = {'bufferView': len(doc['bufferViews']) - 1, 'componentType': 5126, 'count': len(data), 'type': kind}
        if kind == 'SCALAR':
            accessor.update(min=[float(data.min())], max=[float(data.max())])
        doc['accessors'].append(accessor)
        return len(doc['accessors']) - 1

    times = add(np.arange(frames) / fps, 'SCALAR')
    samplers, channels = [], []
    ordered = [nodes[joint] for joint in range(22)]
    cleaned = {}
    for index in ordered:
        cleaned[index] = continuous(quats[index]).astype(np.float32)
        samplers.append({'input': times, 'output': add(cleaned[index], 'VEC4'), 'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': index, 'path': 'rotation'}})
    samplers.append({'input': times, 'output': add(move, 'VEC3'), 'interpolation': 'LINEAR'})
    channels.append({'sampler': len(samplers) - 1, 'target': {'node': hips, 'path': 'translation'}})
    doc['animations'] = [{'name': 'motion', 'samplers': samplers, 'channels': channels}]
    doc['buffers'][0]['byteLength'] = len(blob)
    doc['buffers'][0].pop('uri', None)
    write_glb(out_glb, doc, bytes(blob))

    curves = {
        'fps': fps,
        'frames': frames,
        'seconds': frames / fps,
        'bones': [rig.nodes[index].get('name', f'node{index}') for index in ordered],
        'rotations': np.round(np.stack([cleaned[index] for index in ordered], axis=1), 6).tolist(),
        'rotationOrder': 'x y z w, local to the parent',
        'root': {'bone': rig.nodes[hips].get('name', 'Hips'), 'translation': np.round(move, 6).tolist(), 'units': 'rig local'},
        'rootMetres': np.round(pelvis, 5).tolist(),
        'legScale': round(float(scale), 5),
    }
    with open(out_json, 'w') as file:
        json.dump(curves, file, separators=(',', ':'))
    return frames
