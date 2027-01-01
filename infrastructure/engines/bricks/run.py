"""In-between (research step 13): MotionBricks makes the motion between key poses. The first key is where the body is (its last four poses are the
context); each key after it is a target the body moves to, one generation per target, and the last four played poses of each segment become the next
context (docs/inbetweener.md: generate_next_segment and step). The motion is made on the SOMA skeleton and carried onto /job/in/rig.glb by name,
by world-space rotation change from rest, and written as clip.glb (the rig with the animation added) and curves.json.

keys: a list, in order. Each key is one of
  {"clip": "locomotion/bs_1d_linear/Neutral_walk_forward_002__A057", "time": 1.0}    a pose of a bundled sample clip (assets/motions/soma/<clip>.bvh)
  {"rest": true}                                                                        the SOMA reference pose
  {"pose": {"LeftArm": [x, y, z, w], ...}}                                              SOMA joint names -> local rotations on the reference pose
and, on any key:
  "position": [x, z] metres on the ground (Y up); the key before it when left out        "heading": degrees turned about Y, 0 as the pose stands
  "height": root height in metres (poses and rest)
  targets only (the upstream's own names): "num_poses_to_use" 1-4 (default 4 for a clip, else 1), "transition_early_by_frames" 0-20 (default 0),
  "min_tokens"/"max_tokens" 6-16 (default 8-14; equal values fix the length), "ik_pin_mask": ["left_hand", "right_hand", "left_foot", "right_foot"] or "all"."""
import json
import hashlib
import math
import os
import re
import shutil
import struct
import tempfile
import time

import numpy as np

from engine_job import IN, OUT, main, result, say
from soma import MIXAMO, bone_key, forearm_twist_tracks, hand_poses, rest_match

REPO = '/opt/motionbricks'
CLIPS = f'{REPO}/assets/motions/soma'
TRT_CACHE = f"{os.environ.get('ENGINE_CACHE', '/tmp')}/trt-cache"  # the plans last between jobs on this card
TRT_SEED = '/models/people/trt/bricks'  # plans built for this card earlier, when someone has kept them
FPS = 30
PINS = {'left_hand': 1, 'right_hand': 2, 'left_foot': 4, 'right_foot': 8}
IK_BLEND_START = 0.5  # app/runtime/common/character.py: _TARGET_POSE_IK_BLEND_START_FRACTION

# ---- quaternions, XYZW, along the last axis -------------------------------------------------------------------------------------------------------


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qconj(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0], dtype=q.dtype)


def qnorm(q):
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def qmatrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_quat(m):
    m = m / np.maximum(np.linalg.norm(m, axis=0, keepdims=True), 1e-12)  # a uniform scale falls out
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return qnorm(np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]))
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return qnorm(np.array([0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]))
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return qnorm(np.array([(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]))
    s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return qnorm(np.array([(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]))


# ---- the rig: glTF, read and written by hand --------------------------------------------------------------------------------------------------------


def read_glb(path):
    data = open(path, 'rb').read()
    if data[:4] != b'glTF':
        raise ValueError('rig.glb is not a binary glTF file.')
    document, binary, at = None, b'', 12
    while at + 8 <= len(data):
        size, kind = struct.unpack_from('<I4s', data, at)
        chunk = data[at + 8:at + 8 + size]
        if kind == b'JSON':
            document = json.loads(chunk.decode('utf-8'))
        elif kind == b'BIN\x00' and not binary:
            binary = chunk
        at += 8 + size
    if document is None:
        raise ValueError('rig.glb has no JSON chunk.')
    return document, binary


def write_glb(path, document, binary):
    text = json.dumps(document, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    binary += b'\0' * (-len(binary) % 4)
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(binary)))
        file.write(struct.pack('<I4s', len(text), b'JSON') + text)
        file.write(struct.pack('<I4s', len(binary), b'BIN\x00') + binary)


class Rig:
    """The glTF's nodes with their rest pose: local translation, rotation and scale, parents, and the world pose each rests at."""

    def __init__(self, document):
        self.document = document
        nodes = document.get('nodes', [])
        self.names = [node.get('name', f'node{i}') for i, node in enumerate(nodes)]
        self.parent = [-1] * len(nodes)
        for i, node in enumerate(nodes):
            for child in node.get('children', []):
                self.parent[child] = i
        self.t, self.q, self.s = [], [], []
        for node in nodes:
            if 'matrix' in node:
                m = np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
                self.t.append(m[:3, 3].copy())
                self.s.append(np.linalg.norm(m[:3, :3], axis=0))
                self.q.append(matrix_quat(m[:3, :3]))
            else:
                self.t.append(np.array(node.get('translation', [0, 0, 0]), dtype=np.float64))
                self.q.append(qnorm(np.array(node.get('rotation', [0, 0, 0, 1]), dtype=np.float64)))
                self.s.append(np.array(node.get('scale', [1, 1, 1]), dtype=np.float64))
        order = sorted(range(len(nodes)), key=lambda i: self.depth(i))
        self.order = order
        self.world = [None] * len(nodes)  # 4x4
        self.world_q = [None] * len(nodes)
        for i in order:
            local = np.eye(4)
            local[:3, :3] = qmatrix(self.q[i]) * self.s[i]
            local[:3, 3] = self.t[i]
            self.world[i] = local if self.parent[i] < 0 else self.world[self.parent[i]] @ local
            self.world_q[i] = self.q[i] if self.parent[i] < 0 else qmul(self.world_q[self.parent[i]], self.q[i])
        skins = document.get('skins', [])
        self.joints = set(skins[0]['joints']) if skins else set(range(len(nodes)))

    def depth(self, i):
        d = 0
        while self.parent[i] >= 0:
            i, d = self.parent[i], d + 1
        return d

    def match(self, soma_names, allowed):
        """SOMA joint index -> node index, by name: exact, then without case and namespace, then Mixamo's names for the spine and legs. Only the
        joints the model predicts (`allowed`) are matched: the rest of the rig, fingers included, follows its parent bone."""
        def norm(name):
            name = name.split(':')[-1].lower()
            name = re.sub(r'^mixamorig\d*[_:.]?', '', name)
            return re.sub(r'[^a-z0-9]', '', name)

        by_norm = {}
        for i in sorted(self.joints):
            by_norm.setdefault(norm(self.names[i]), i)
        mixamo = any('upleg' in key for key in by_norm)
        alias = {'spine1': 'spine', 'spine2': 'spine1', 'chest': 'spine2', 'neck1': 'neck', 'leftleg': 'leftupleg', 'leftshin': 'leftleg',
                 'rightleg': 'rightupleg', 'rightshin': 'rightleg'} if mixamo else {}
        found = {}
        for j, name in enumerate(soma_names):
            if name not in allowed:
                continue
            key = norm(name)
            node = by_norm.get(alias.get(key, key))
            if node is not None and node not in found.values():
                found[j] = node
        return found


def retarget(rig, soma_names, soma_parent, soma_rest, frames, allowed):
    """frames: [N, J, 7] local SOMA poses. Returns the rig's mapped nodes in hierarchy order, [N, M, 4] local rotations, and the hips' [N, 3] local position."""
    found = rig.match(soma_names, allowed)
    # a Mixamo 52-joint rig is carried the way kimodo/run.py does it: SOMA's fingers start at the metacarpal, so by name alone they would sit one joint off
    bones = {}
    for i in sorted(rig.joints):
        bones.setdefault(bone_key(rig.names[i]), i)
    mixamo = set(MIXAMO) <= set(bones)
    if mixamo:
        found = {soma_names.index(name): bones[key] for key, name in MIXAMO.items() if name in soma_names and name in allowed}
    if 0 not in found:
        raise ValueError('The rig has no hips bone that SOMA names or Mixamo names can reach.')
    count, joints = frames.shape[0], frames.shape[1]
    order = []
    seen = set()

    def visit(j):
        if j in seen:
            return
        if soma_parent[j] >= 0:
            visit(soma_parent[j])
        seen.add(j)
        order.append(j)

    for j in range(joints):
        visit(j)
    rest_q = qnorm(soma_rest[:, 3:7].astype(np.float64))
    pose_q = qnorm(frames[:, :, 3:7].astype(np.float64))
    rest_world, world = {}, {}
    for j in order:
        p = soma_parent[j]
        rest_world[j] = rest_q[j] if p < 0 else qmul(rest_world[p], rest_q[j])
        world[j] = pose_q[:, j] if p < 0 else qmul(world[p], pose_q[:, j])
    delta = {j: qmul(world[j], qconj(rest_world[j])) for j in range(joints)}
    # what turns the rig's rest onto SOMA's, bone by bone (the identity on any other rig): the model's own rest says where each SOMA joint stands
    turn = {}
    if mixamo:
        place = {}
        for j in order:
            p = soma_parent[j]
            at = soma_rest[j, :3].astype(np.float64)
            place[j] = at if p < 0 else place[p] + qmatrix(rest_world[p]) @ at
        match = rest_match(bones, lambda i: rig.world[i], {name: place[j] for j, name in enumerate(soma_names)})
        turn = {bones[key]: matrix_quat(m) for key, m in match.items()}
    anim, local = {}, {}
    rig_to_soma = {n: j for j, n in found.items()}
    for n in rig.order:
        p = rig.parent[n]
        if n in rig_to_soma:
            rest_q_of_n = rig.world_q[n] if n not in turn else qmul(turn[n], rig.world_q[n])
            anim[n] = qmul(delta[rig_to_soma[n]], np.broadcast_to(rest_q_of_n, (count, 4)))
            local[n] = anim[n] if p < 0 else qmul(qconj(anim[p]), anim[n])
        else:
            # a bone the model does not move rides along with its parent, at its rest pose
            anim[n] = np.broadcast_to(rig.q[n], (count, 4)) if p < 0 else qmul(anim[p], np.broadcast_to(rig.q[n], (count, 4)))
    nodes = [n for n in rig.order if n in rig_to_soma]
    rotations = np.stack([qnorm(local[n]) for n in nodes], axis=1)
    # keep each track on one side of the sphere, so linear blending between frames takes the short way
    for m in range(rotations.shape[1]):
        for f in range(1, count):
            if float(np.dot(rotations[f, m], rotations[f - 1, m])) < 0:
                rotations[f, m] = -rotations[f, m]
    hips = found[0]
    hips_rest_world = rig.world[hips][:3, 3]
    # the hips' path by leg length, hips to ankle, as on Kimodo's clips: a rig's hips need not stand at a height measured from its floor
    foot = next((n for n in rig_to_soma if soma_names[rig_to_soma[n]] == 'LeftFoot'), None)
    rig_leg = float(hips_rest_world[1] - rig.world[foot][1, 3]) if foot is not None else 0.0
    soma_leg = float(soma_rest[0, 1] - soma_rest[soma_names.index('LeftFoot'), 1]) if 'LeftFoot' in soma_names else 0.0
    scale = rig_leg / soma_leg if rig_leg > 1e-6 and soma_leg > 1e-6 else 1.0
    world_position = hips_rest_world[None] + scale * (frames[:, 0, :3].astype(np.float64) - soma_rest[0, :3].astype(np.float64)[None])
    p = rig.parent[hips]
    if p >= 0:
        inverse = np.linalg.inv(rig.world[p])
        position = (np.concatenate([world_position, np.ones((count, 1))], axis=1) @ inverse.T)[:, :3]
    else:
        position = world_position
    return nodes, rotations, position, scale, [soma_names[rig_to_soma[n]] for n in nodes]


def apply_hands(rig, nodes, rotations, cues):
    bones = {bone_key(rig.names[index]): index for index in rig.joints}
    tracks = {index: rotations[:, column].copy() for column, index in enumerate(nodes)}
    report = hand_poses(bones, lambda index: rig.world[index], tracks, lambda index: rig.q[index], len(rotations), FPS, cues) if cues is not None else None
    forearm_twist_tracks(bones, tracks, lambda index: rig.q[index], len(rotations))
    nodes = list(nodes) + [index for index in rig.order if index in tracks and index not in nodes]
    return nodes, np.stack([tracks[index] for index in nodes], axis=1), report


def write_clip(rig, binary, nodes, rotations, position, path):
    """clip.glb: the rig as it came with one animation added."""
    document = json.loads(json.dumps(rig.document))
    binary = bytearray(binary) + b'\0' * (-len(binary) % 4)
    document.setdefault('buffers', [{'byteLength': 0}])
    document.setdefault('bufferViews', [])
    document.setdefault('accessors', [])
    count = rotations.shape[0]

    def add(array, kind, with_range=False):
        array = np.ascontiguousarray(array, dtype='<f4')
        offset = len(binary)
        binary.extend(array.tobytes())
        document['bufferViews'].append({'buffer': 0, 'byteOffset': offset, 'byteLength': array.nbytes})
        accessor = {'bufferView': len(document['bufferViews']) - 1, 'componentType': 5126, 'count': int(array.shape[0]), 'type': kind}
        if with_range:
            accessor['min'], accessor['max'] = [float(array.min())], [float(array.max())]
        document['accessors'].append(accessor)
        return len(document['accessors']) - 1

    times = add(np.arange(count) / FPS, 'SCALAR', True)
    samplers, channels = [], []
    for m, node in enumerate(nodes):
        samplers.append({'input': times, 'output': add(rotations[:, m], 'VEC4'), 'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': node, 'path': 'rotation'}})
    samplers.append({'input': times, 'output': add(position, 'VEC3'), 'interpolation': 'LINEAR'})
    channels.append({'sampler': len(samplers) - 1, 'target': {'node': nodes[0], 'path': 'translation'}})
    document.setdefault('animations', []).append({'name': 'inbetween', 'samplers': samplers, 'channels': channels})
    document['buffers'][0]['byteLength'] = len(binary)
    document['buffers'][0].pop('uri', None)
    write_glb(path, document, bytes(binary))


# ---- keys -> poses ------------------------------------------------------------------------------------------------------------------------------------


def yaw_place(window, ground, position, heading):
    """Moves a window of poses [n, J, 7]: the root's ground offset taken off, the turn about Y applied, then put down at `position`."""
    yaw = math.radians(heading)
    c, s = math.cos(yaw), math.sin(yaw)
    out = window.copy()
    p = window[:, 0, :3].astype(np.float64) - np.array([ground[0], 0.0, ground[1]])
    out[:, 0, 0] = c * p[:, 0] + s * p[:, 2] + position[0]
    out[:, 0, 1] = p[:, 1]
    out[:, 0, 2] = -s * p[:, 0] + c * p[:, 2] + position[1]
    turn = np.array([0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)])
    out[:, 0, 3:7] = qmul(np.broadcast_to(turn, (window.shape[0], 4)), window[:, 0, 3:7].astype(np.float64))
    return out.astype(np.float32)


def tool_error(message):
    result({'ok': False, 'error': message})


def inbetween(a):
    keys = a.get('keys')
    if not a.get('play') and (not isinstance(keys, list) or len(keys) < 2):
        return tool_error('keys needs a start and at least one target: [{"clip": "...", "time": 1.0}, {"clip": "...", "time": 6.0, "position": [0, 2]}]. Or play: the name of a bundled clip, to put it on the rig as it is.')
    rig_path = f'{IN}/{a.get("rig", "rig.glb")}'
    if not os.path.exists(rig_path):
        return tool_error('The step needs the rig as rig.glb.')
    try:
        document, binary = read_glb(rig_path)
        rig = Rig(document)
    except Exception as error:
        return tool_error(f'rig.glb cannot be read: {error}')

    import warp as wp
    if a.get('play') and a.get('inspection') is True:
        wp.config.kernel_cache_dir = tempfile.mkdtemp(prefix='aistudio-bricks-warp-')
        wp.init()
        wp.set_device('cpu')
    from motionbricks.io.bvh import load_bvh
    from motionbricks.io.usd import load_skeleton_from_usd
    from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file
    from motionbricks.model.config import MotionBricksInferenceConfig
    from motionbricks.model.soma.contract import SOMA_N1_CONTRACT, SOMA_N1_FP32_ONNX_PATH
    from motionbricks.model.soma.engine import MotionBricksSOMAEngine
    from motionbricks.runtime.target_pose import IKPin, TargetPoseIKCorrector, create_soma_target_pose_ik_rig

    say('Loading the SOMA skeleton')
    wp.init()
    wp.set_device('cpu' if a.get('play') and a.get('inspection') is True else 'cuda:0')
    skeleton = load_skeleton_from_usd(get_asset_file('human', 'soma_base_skel_minimal_no_root.usd'), SOMA_SKELETON_PRIM_PATH)
    names, parents = list(skeleton.joint_names), [skeleton.joint_parent(i) for i in range(skeleton.num_joints)]
    reference = skeleton.reference_local_transforms.numpy().astype(np.float32)
    joints = skeleton.num_joints
    clips = {}

    def clip_of(name):
        if name not in clips:
            path = os.path.realpath(f'{CLIPS}/{name}.bvh')
            if not path.startswith(CLIPS + '/') or not os.path.exists(path):
                raise ValueError(f'No sample clip "{name}". The clips are the files under assets/motions/soma, given without ".bvh".')
            clips[name] = load_bvh(path, skeleton)
        return clips[name]

    def sample(clip, at):
        pose = wp.empty(joints, dtype=wp.transform)
        clip.sample(min(max(at, 0.0), clip.duration), pose)
        wp.synchronize_device()
        return pose.numpy().astype(np.float32)

    def base_pose(key):
        pose = reference.copy()
        if 'height' in key:
            pose[0, 1] = float(key['height'])
        for joint, value in (key.get('pose') or {}).items():
            index = skeleton.joint_index(joint)
            if index < 0:
                raise ValueError(f'The pose names "{joint}", which is not a SOMA joint.')
            pose[index, 3:7] = qnorm(np.array(value, dtype=np.float64))
        return pose

    if a.get('play'):
        # NVIDIA's own mocap, as it is, carried onto the rig: no model runs
        say('Reading the clip')
        clip = clip_of(str(a['play']))
        begin = float(a.get('from', 0.0))
        end = float(a.get('to', min(clip.duration, begin + 6.0) if a.get('inspection') is True else clip.duration))
        if not math.isfinite(begin) or not math.isfinite(end):
            return tool_error('Clip inspection times must be finite.')
        begin = max(begin, 0.0)
        end = min(end, clip.duration)
        if a.get('inspection') is True and end - begin > 6.0:
            return tool_error('Library inspection is limited to six seconds.')
        count = int((end - begin) * FPS)
        if count < 2:
            return tool_error(f'The clip runs {clip.duration:.1f} s: from and to leave nothing of it.')
        frames = np.stack([sample(clip, begin + i / FPS) for i in range(count)])
        frames = yaw_place(frames, frames[0, 0, [0, 2]], [0.0, 0.0], float(a.get('heading', 0.0)))
        say('Carrying the motion onto the rig')
        nodes, rotations, position, scale, _ = retarget(rig, names, parents, reference, frames, set(SOMA_N1_CONTRACT.joint_names))
        nodes, rotations, hand_report = apply_hands(rig, nodes, rotations, a.get('handPoses'))
        write_clip(rig, binary, nodes, rotations, position, f'{OUT}/clip.glb')
        if a.get('inspection') is True:
            source_path = os.path.realpath(f"{CLIPS}/{a['play']}.bvh")
            shutil.copyfile(source_path, f'{OUT}/source.bvh')
            with open(source_path, 'rb') as file:
                source_hash = hashlib.file_digest(file, 'sha256').hexdigest()
            metadata = {'kind': 'motionbricks-bvh', 'clip': str(a['play']), 'sha256': source_hash,
                        'fps': FPS, 'sourceFrames': count, 'startSeconds': begin,
                        'endSeconds': end, 'sampledSeconds': (count - 1) / FPS}
            with open(f'{OUT}/source.json', 'w') as file:
                json.dump(metadata, file)
            return result({'files': {'clip': 'clip.glb', 'source': 'source.bvh', 'sourceMetadata': 'source.json'},
                           'metrics': {**metadata, 'bonesAnimated': len(nodes), 'hipsScale': round(scale, 4)}})
        return result({'files': {'clip': 'clip.glb'}, 'metrics': {'frames': count, 'seconds': round(count / FPS, 2), 'played': str(a['play']), 'bonesAnimated': len(nodes), 'hipsScale': round(scale, 4), **({'handPoses': hand_report} if hand_report is not None else {})}})

    here = [0.0, 0.0]
    placed = []
    for number, key in enumerate(keys):
        if not isinstance(key, dict):
            return tool_error(f'Key {number} must be an object.')
        position = [float(v) for v in key.get('position', here)]
        here = position
        heading = float(key.get('heading', 0.0))
        start = number == 0
        if 'clip' in key:
            clip, at = clip_of(str(key['clip'])), float(key.get('time', 0.0))
            ground = sample(clip, at)[0, [0, 2]]
            times = [at + (i - 3) / FPS for i in range(4)] if start else [at + i / FPS for i in range(4)]
            window = np.stack([sample(clip, t) for t in times])
        elif key.get('rest') or 'pose' in key:
            pose = base_pose(key)
            ground = pose[0, [0, 2]]
            window = np.stack([pose] * 4)
        else:
            return tool_error(f'Key {number} needs a "clip" and "time", or "rest", or a "pose".')
        window = yaw_place(window, ground, position, heading)
        uses = int(key.get('num_poses_to_use', 4 if 'clip' in key else 1))
        low, high = int(key.get('min_tokens', 8)), int(key.get('max_tokens', 14))
        if not (1 <= uses <= 4 and 6 <= low <= high <= 16):
            return tool_error(f'Key {number}: num_poses_to_use is 1 to 4, min_tokens and max_tokens are 6 to 16 with min not above max.')
        pins = key.get('ik_pin_mask', [])
        mask = 15 if pins == 'all' else sum(PINS[p] for p in pins)
        placed.append({'window': window, 'uses': uses, 'tokens': tuple(range(low, high + 1)), 'pins': mask,
                       'early': min(20, max(0, int(key.get('transition_early_by_frames', 0))))})

    if os.path.isdir(TRT_SEED) and not os.path.isdir(TRT_CACHE):
        shutil.copytree(TRT_SEED, TRT_CACHE)
    os.makedirs(TRT_CACHE, exist_ok=True)
    say('Loading the model (the first run builds a TensorRT plan for this card, a few minutes)')
    began = time.time()
    played, contacts, marks, segments, milliseconds = [], [], [], [], []
    with MotionBricksSOMAEngine(SOMA_N1_FP32_ONNX_PATH, cache_dir=TRT_CACHE) as engine, wp.ScopedStream(engine.stream):
        plan_seconds = time.time() - began
        corrector = TargetPoseIKCorrector(skeleton, create_soma_target_pose_ik_rig(skeleton))
        context, target, output = engine.create_input(skeleton), engine.create_input(skeleton), engine.create_output(skeleton)
        recent = placed[0]['window']
        targets = placed[1:]
        for number, entry in enumerate(targets):
            say(f'Moving to key {number + 1} of {len(targets)}', number, len(targets))
            last = number == len(targets) - 1
            target_poses = wp.array(entry['window'], dtype=wp.transform)
            context.update_from_poses(wp.array(recent, dtype=wp.transform), stream=engine.stream)
            target.update_from_poses(target_poses[:entry['uses']], stream=engine.stream)
            engine.generate_animation(context, target, output, config=MotionBricksInferenceConfig(allowed_token_counts=entry['tokens']))
            engine.synchronize()
            count = output.num_frames
            poses = output.poses[:count].numpy().astype(np.float32)
            touch = output.foot_contacts[:count].numpy().astype(np.float32)
            milliseconds.append({k: round(float(v), 2) for k, v in engine.timer.milliseconds.items()})
            end = count - 1 if last else max(3, count - 1 - entry['early'])
            segment, touch = poses[:end + 1].copy(), touch[:end + 1]
            if entry['pins']:
                corrector.capture_pins(target_poses[0], IKPin(entry['pins']))
                for f in range(len(segment)):
                    weight = float(np.clip((f / max(end, 1) - IK_BLEND_START) / (1.0 - IK_BLEND_START), 0.0, 1.0))
                    weight = weight * weight * (3 - 2 * weight)
                    pose = wp.array(segment[f], dtype=wp.transform)
                    corrector.apply(pose, weight)
                    wp.synchronize_device()
                    segment[f] = pose.numpy()
            else:
                corrector.clear_pins()
            first = 0 if number == 0 else 1  # the first frame of a segment is the last one already played
            played.append(segment[first:])
            contacts.append(touch[first:])
            segments.append({'frames': int(count), 'played': int(end + 1)})
            marks.append(sum(len(p) for p in played) - 1)
            recent = segment[end - 3:end + 1].copy()
    frames = np.concatenate(played)
    foot = np.concatenate(contacts)
    seconds = round(time.time() - began, 1)

    say('Carrying the motion onto the rig')
    nodes, rotations, position, scale, soma_of_node = retarget(rig, names, parents, reference, frames, set(SOMA_N1_CONTRACT.joint_names))
    old_count = len(nodes)
    nodes, rotations, hand_report = apply_hands(rig, nodes, rotations, a.get('handPoses'))
    soma_of_node += [None] * (len(nodes) - old_count)
    write_clip(rig, binary, nodes, rotations, position, f'{OUT}/clip.glb')
    curves = {
        'fps': FPS, 'frames': int(len(frames)), 'bones': [rig.names[n] for n in nodes], 'somaBones': soma_of_node, 'root': rig.names[nodes[0]],
        'space': 'rotations are the rig bones\' own local, parent-relative quaternions XYZW; rootTranslation is the root bone\'s local position in the rig\'s units',
        'rotations': [[[round(float(v), 6) for v in rotations[f, m]] for m in range(rotations.shape[1])] for f in range(len(frames))],
        'rootTranslation': [[round(float(v), 6) for v in position[f]] for f in range(len(frames))],
        'footContacts': {'columns': ['leftHeel', 'leftToe', 'rightHeel', 'rightToe'], 'values': [[round(float(v), 3) for v in row] for row in foot]},
        'keyFrames': [0] + marks,
        'ground': [[round(float(frames[f, 0, 0]), 5), round(float(frames[f, 0, 2]), 5)] for f in range(len(frames))],
    }
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves, file, separators=(',', ':'))
    unmapped = sorted(set(rig.names[i] for i in rig.joints) - set(rig.names[n] for n in nodes))
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': int(len(frames)), 'seconds': round(len(frames) / FPS, 2), 'keys': len(keys), 'segments': segments, 'bonesAnimated': len(nodes),
                        'rigBonesLeftAtRest': len(unmapped), 'hipsScale': round(scale, 4), **({'handPoses': hand_report} if hand_report is not None else {}), 'planAndLoadSeconds': round(plan_seconds, 1), 'runSeconds': seconds,
                        'stepMilliseconds': milliseconds, 'seedUsed': 'none: the model has no random input'}})


if __name__ == '__main__':
    main({'inbetween': inbetween})
