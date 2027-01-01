"""Physics polish (research step 13, A/B): ProtoMotions 3 tracks Kimodo's SOMA clip with NVIDIA's pretrained SOMA tracking policy in Newton
(MuJoCo Warp), so feet plant and balance holds; the simulated body is written back over the clip and retargeted onto the Mixamo 52-joint rig.
The pretrained tracker was trained and fine-tuned in IsaacLab and its card makes no claim for Newton, so the clip is first tried as it is;
when the body is lost (it falls, or the mean body error passes `maxError`) and `steps` is above 0, the tracker is trained on this one clip
inside the tool, warm-started from the pretrained weights and capped at `steps` simulation steps, and the clip is played again."""
import json
import math
import os
import re
import shutil
import time

import numpy as np

from engine_job import IN, OUT, log, main, result, run, say
from loop import close_loop
from soma import MIXAMO, SOMA, SOMA_PARENT, bone_key, rest_match, soma_rest

FPS = 30
PROTO = '/opt/proto'
TRACKER = f'{PROTO}/data/pretrained_models/motion_tracker/soma-bones'
WEIGHTS = {'inference_last_lab.ckpt': '/models/people/other/proto/soma-bones-lab.ckpt', 'inference_last.ckpt': '/models/people/other/proto/soma-bones.ckpt'}
PY = '/opt/venv/bin/python'
WORK = '/tmp/proto'

# The 23 bodies of ProtoMotions' soma23 humanoid, in its MJCF order (data/scripts/convert_soma23_to_proto.py).
MJCF = ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand',
        'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightLeg', 'RightShin', 'RightFoot', 'RightToeBase',
        'LeftLeg', 'LeftShin', 'LeftFoot', 'LeftToeBase']
FEET = [MJCF.index(n) for n in ('RightFoot', 'RightToeBase', 'LeftFoot', 'LeftToeBase')]

def parents():
    """Parent index of each of the 77 SOMA joints (kimodo's SOMASkeleton77)."""
    out = [-1 if n == 'Hips' else SOMA.index(SOMA_PARENT[n]) for n in SOMA]
    assert all(p < i for i, p in enumerate(out)) and len(SOMA_PARENT) == 76
    return out


# ------------------------------------------------------------------------------------------------------------------- retarget (as kimodo/run.py)

def rotation_of(matrix):
    """The rotation part of a 4x4, scale taken out."""
    r = matrix[..., :3, :3]
    return r / np.maximum(np.linalg.norm(r, axis=-2, keepdims=True), 1e-12)


def node_matrix(node):
    from scipy.spatial.transform import Rotation
    if node.matrix:
        return np.array(node.matrix, dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    s = np.array(node.scale or [1, 1, 1], dtype=np.float64)
    m[:3, :3] = Rotation.from_quat(node.rotation or [0, 0, 0, 1]).as_matrix() * s
    m[:3, 3] = node.translation or [0, 0, 0]
    return m


def retarget(gltf, soma_global, soma_root, soma_at_rest, loop=None):
    """SOMA world rotations -> local rotations of the rig's Mixamo bones, as kimodo/run.py does it. Both are on the same axes (Y up, +Z front) and SOMA's rest globals are identity, so a bone's world rotation is the SOMA delta, applied after
    the rig has been turned onto SOMA's rest, on the left of the bone's own rest world rotation. soma_at_rest is SOMA's rest, read out of the kimodo clip."""
    from scipy.spatial.transform import Rotation
    nodes = gltf.nodes
    parent = {c: i for i, n in enumerate(nodes) for c in (n.children or [])}
    world = {}

    def rest_world(i):
        if i not in world:
            local = node_matrix(nodes[i])
            world[i] = rest_world(parent[i]) @ local if i in parent else local
        return world[i]

    bones = {}
    for i, node in enumerate(nodes):
        key = bone_key(node.name)
        if key in MIXAMO and key not in bones:
            bones[key] = i
    missing = sorted(set(MIXAMO) - set(bones))
    if missing:
        raise ValueError(f"rig.glb is not the Mixamo 52-joint rig: bones missing: {', '.join(missing[:8])}{'...' if len(missing) > 8 else ''}.")
    frames = soma_global.shape[0]
    match = rest_match(bones, rest_world, soma_at_rest)
    target = {}
    for key, i in bones.items():
        target[i] = soma_global[:, SOMA.index(MIXAMO[key])] @ match[key] @ rotation_of(rest_world(i))
    local = {}
    for key, i in bones.items():
        p = parent.get(i)
        if p is None:
            rp = np.broadcast_to(np.eye(3), (frames, 3, 3))
        elif p in target:
            rp = target[p]
        else:
            rp = np.broadcast_to(rotation_of(rest_world(p)), (frames, 3, 3))
        local[i] = np.einsum('tji,tjk->tik', rp, target[i])
    quats = {i: Rotation.from_matrix(m).as_quat() for i, m in local.items()}
    for q in quats.values():  # one hemisphere per bone, so the keys do not flip
        sign = np.sign(np.einsum('tj,tj->t', q[1:], q[:-1]))
        q[1:] *= np.cumprod(np.where(sign == 0, 1, sign))[:, None]
    # Root: scale the hips' path by leg length (hips to ankle) and place it from the rig's own hips.
    hips = bones['Hips']
    foot = bones['LeftFoot']
    mixamo_leg = rest_world(hips)[1, 3] - rest_world(foot)[1, 3]
    soma_leg = 1.0 - 0.0619
    scale = mixamo_leg / soma_leg
    base = rest_world(hips)[:3, 3]
    positions = base + scale * (soma_root - np.array([0.0, 1.0, 0.0]))
    loop_info = None
    if loop:
        quats, positions, loop_info = close_loop(bones, quats, positions, FPS, float(loop.get('seconds', 4)), loop.get('inPlace', True) is not False, base)
        frames = positions.shape[0]
        log('Cycle: ' + json.dumps(loop_info))
    homogeneous = np.concatenate([positions, np.ones((frames, 1))], axis=1)
    to_local = np.linalg.inv(rest_world(parent[hips])) if hips in parent else np.eye(4)
    translation = (homogeneous @ to_local.T)[:, :3]
    return bones, quats, translation, scale, loop_info


def write_clip(gltf, bones, quats, translation, path):
    """Adds one animation to the rig and writes the GLB."""
    from pygltflib import Accessor, Animation, AnimationChannel, AnimationChannelTarget, AnimationSampler, BufferView
    frames = translation.shape[0]
    blob = bytearray(gltf.binary_blob() or b'')

    def add(array, kind, component, minmax=False):
        while len(blob) % 4:
            blob.append(0)
        data = np.ascontiguousarray(array, dtype=np.float32)
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=data.nbytes))
        blob.extend(data.tobytes())
        accessor = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=5126, count=int(data.shape[0]), type=kind)
        if minmax:
            accessor.min, accessor.max = [float(data.min())], [float(data.max())]
        gltf.accessors.append(accessor)
        return len(gltf.accessors) - 1

    times = add(np.arange(frames) / FPS, 'SCALAR', 5126, True)
    animation = Animation(name='proto', samplers=[], channels=[])
    for key, i in bones.items():
        animation.samplers.append(AnimationSampler(input=times, output=add(quats[i], 'VEC4', 5126), interpolation='LINEAR'))
        animation.channels.append(AnimationChannel(sampler=len(animation.samplers) - 1, target=AnimationChannelTarget(node=i, path='rotation')))
    animation.samplers.append(AnimationSampler(input=times, output=add(translation, 'VEC3', 5126), interpolation='LINEAR'))
    animation.channels.append(AnimationChannel(sampler=len(animation.samplers) - 1, target=AnimationChannelTarget(node=bones['Hips'], path='translation')))
    gltf.animations = [animation]
    while len(blob) % 4:
        blob.append(0)
    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    gltf.save_binary(path)


# ------------------------------------------------------------------------------------------------------------------------------ physics

def prepare(soma, tracker_name):
    """Kimodo's NPZ -> ProtoMotions .motion -> a packaged one-clip motion library, and the tracker's bundle with its weights beside it."""
    shutil.rmtree(WORK, ignore_errors=True)
    for sub in ('npz', 'proto'):
        os.makedirs(f'{WORK}/{sub}')
    shutil.copy2(soma, f'{WORK}/npz/clip.npz')
    # the converter reads the MJCF by a path relative to the checkout
    run([PY, 'data/scripts/convert_soma23_npz_to_proto.py', '--input-dir', f'{WORK}/npz', '--output-dir', f'{WORK}/proto', '--input-fps', str(FPS),
         '--output-fps', str(FPS), '--force-remake', '--ignore-motion-filter'], 'Converting the clip for the simulator', cwd=PROTO)
    if not os.path.exists(f'{WORK}/proto/clip.motion'):
        raise RuntimeError('ProtoMotions did not convert the clip (see the log above).')
    run([PY, f'{PROTO}/protomotions/components/motion_lib.py', '--motion-path', f'{WORK}/proto', '--output-file', f'{WORK}/clip.pt'], 'Packaging the clip', cwd=WORK)
    tracker = f'{WORK}/tracker'
    os.makedirs(tracker)
    for name in os.listdir(TRACKER):
        if not name.endswith('.ckpt'):
            shutil.copy2(f'{TRACKER}/{name}', f'{tracker}/{name}')
    os.symlink(WEIGHTS[tracker_name], f'{tracker}/{tracker_name}')
    return f'{tracker}/{tracker_name}'


def foot_skate(pos, floor):
    """Mean horizontal speed (m/s) of the feet while they are near the ground (z up)."""
    feet = pos[:, FEET]
    speed = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=-1) * FPS
    near = feet[1:, :, 2] < floor + 0.05
    return float(speed[near].mean()) if near.any() else 0.0


def play(checkpoint, tag, reference):
    """One run of the tracker over the clip. Returns the simulated bodies for every frame (the reference where the tracker lost the body)."""
    out = f'{WORK}/{tag}.npz'
    if os.path.exists(out):
        os.remove(out)
    run([PY, '/engine/rollout.py', checkpoint, f'{WORK}/clip.pt', out], 'Tracking the clip in the simulator', cwd=WORK)
    if not os.path.exists(out):
        raise RuntimeError('The simulator tracked no frames (see the log above).')
    data = np.load(out)
    pos, rot = data['pos'], data['rot']
    frames = reference['pos'].shape[0]
    got = min(pos.shape[0], frames - 1)
    # the simulator's world has its environment somewhere on its terrain: the clip's ground is where the clip stands
    if got:
        pos = pos.copy()
        pos[..., :2] += (reference['pos'][1, 0, :2] - pos[0, 0, :2])
    full_pos, full_rot = reference['pos'].copy(), reference['rot'].copy()
    full_pos[1:1 + got], full_rot[1:1 + got] = pos[:got], rot[:got]
    error = np.linalg.norm(pos[:got] - reference['pos'][1:1 + got], axis=-1).mean(axis=1) if got else np.zeros(0)
    return {'pos': full_pos, 'rot': full_rot, 'got': got, 'frames': frames, 'fell': got < frames - 3,
            'error': float(error.mean()) if got else float('inf'), 'worst': float(error.max()) if got else float('inf'), 'vram': float(data['vram'])}


def to_soma(sim, local, root_global_orig):
    """The simulated 23 bodies back into SOMA's 77 joints: undo ProtoMotions' Y-up -> Z-up frame change, keep the other joints' own motion."""
    from scipy.spatial.transform import Rotation as R
    rot1 = R.from_euler('xyz', np.array([-np.pi / 2, 0, 0]))
    rot2 = R.from_euler('xyz', np.array([-np.pi / 2, np.pi, 0]))
    frames = sim['rot'].shape[0]
    mjcf = R.from_quat(sim['rot'].reshape(-1, 4).astype(np.float64))
    soma_rot = (rot2.inv() * mjcf * rot1.inv()).as_matrix().reshape(frames, len(MJCF), 3, 3)
    root = rot2.inv().apply(sim['pos'][:, 0].astype(np.float64))
    up = parents()
    glob = np.zeros((frames, 77, 3, 3))
    simulated = {SOMA.index(n): k for k, n in enumerate(MJCF)}
    for j in range(77):
        if j in simulated:
            glob[:, j] = soma_rot[:, simulated[j]]
        else:
            glob[:, j] = glob[:, up[j]] @ local[:, j]
    return glob, root


def polish(a):
    started = time.time()
    steps = int(a.get('steps', 30000000))
    max_error = float(a.get('maxError', 0.12))
    envs = int(a.get('envs', 2048))
    tracker_name = str(a.get('tracker', 'inference_last_lab.ckpt'))
    if tracker_name not in WEIGHTS:
        return result({'ok': False, 'error': f"tracker must be one of: {', '.join(WEIGHTS)}."})
    soma = f"{IN}/{a.get('soma', 'soma.npz')}"
    rig = f"{IN}/{a.get('rig', 'rig.glb')}"
    if not os.path.exists(soma):
        return result({'ok': False, 'error': 'soma.npz is missing: make a clip with the motion step first (its raw Kimodo output).'})
    if not os.path.exists(rig):
        return result({'ok': False, 'error': 'rig.glb is missing: run the rig step first.'})
    if not os.path.exists(WEIGHTS[tracker_name]):
        return result({'ok': False, 'error': f'The tracker weights {tracker_name} are not installed: fetch them in Weightroom.'})
    cache = os.environ.get('ENGINE_CACHE') or '/tmp'
    os.environ.setdefault('WARP_CACHE_PATH', f'{cache}/warp')
    os.makedirs(os.environ['WARP_CACHE_PATH'], exist_ok=True)
    data = np.load(soma, allow_pickle=True)
    if 'local_rot_mats' not in data or 'posed_joints' not in data or data['local_rot_mats'].shape[1] != 77:
        return result({'ok': False, 'error': 'soma.npz is not a Kimodo SOMA clip: it needs local_rot_mats (T, 77, 3, 3) and posed_joints (T, 77, 3).'})
    local = np.asarray(data['local_rot_mats'], dtype=np.float64)
    if local.shape[0] < 15:
        return result({'ok': False, 'error': 'The clip is shorter than half a second.'})
    from pygltflib import GLTF2
    gltf = GLTF2().load(rig)

    checkpoint = prepare(soma, tracker_name)
    import torch
    motion = torch.load(f'{WORK}/proto/clip.motion', map_location='cpu', weights_only=False)
    reference = {'pos': motion['rigid_body_pos'].numpy().astype(np.float64), 'rot': motion['rigid_body_rot'].numpy().astype(np.float64)}
    floor = float(reference['pos'][:, FEET, 2].min())

    say('Tracking the clip with the pretrained SOMA tracker', 0, 3)
    best = play(checkpoint, 'pretrained', reference)
    source = 'pretrained'
    log(f"pretrained tracker: {best['got']}/{best['frames'] - 1} frames, mean error {best['error']:.3f} m, worst {best['worst']:.3f} m")
    trained = 0
    train_seconds = 0.0
    if (best['fell'] or best['error'] > max_error) and steps > 0:
        say('Training the tracker on this clip', 1, 3)
        begun = time.time()
        experiment = f'{WORK}/tracker/experiment_config.py'
        run([PY, f'{PROTO}/protomotions/train_agent.py', '--robot-name', 'soma23', '--simulator', 'newton', '--experiment-path', experiment,
             '--experiment-name', 'polish', '--motion-file', f'{WORK}/clip.pt', '--num-envs', str(envs), '--batch-size', str(int(a.get('batch', 8192))),
             '--training-max-steps', str(steps), '--checkpoint', checkpoint, '--headless', 'true', '--seed', str(int(a.get('seed', 0)))],
            'Training the tracker on this clip', cwd=WORK)
        train_seconds = time.time() - begun
        last = f'{WORK}/results/polish/last.ckpt'
        if not os.path.exists(last):
            raise RuntimeError('Training ended without a checkpoint (see the log above).')
        say('Tracking the clip with the trained tracker', 2, 3)
        again = play(last, 'trained', reference)
        log(f"trained tracker: {again['got']}/{again['frames'] - 1} frames, mean error {again['error']:.3f} m, worst {again['worst']:.3f} m")
        trained = steps
        if (again['fell'], again['error']) < (best['fell'], best['error']):
            best, source = again, 'trained'
    if best['fell']:
        hint = f' Raise steps (now {steps}) to train the tracker on this clip.' if not trained else f' It was trained for {steps} steps and still fell: raise steps or shorten the clip.'
        return result({'ok': False, 'error': f"The physics tracker lost the body at frame {best['got'] + 1} of {best['frames']}.{hint}"})

    say('Writing the polished clip', 2, 3)
    glob, root = to_soma(best, local, None)
    # the clip's own SOMA globals (its first frame gives SOMA's rest, with the posed joints beside it)
    up = parents()
    check = np.zeros_like(local)
    for j in range(77):
        check[:, j] = local[:, j] if up[j] < 0 else check[:, up[j]] @ local[:, j]
    if 'global_rot_mats' in data:
        log(f"kimodo local/global rotation check: {np.abs(check - data['global_rot_mats']).max():.2e}")
    loop = {'seconds': min(float(a.get('seconds', 4)), 8.0), 'inPlace': a.get('inPlace', True) is not False} if a.get('loop') else None
    bones, quats, translation, scale, loop_info = retarget(gltf, glob, root, soma_rest(check, np.asarray(data['posed_joints'], dtype=np.float64)), loop=loop)
    write_clip(gltf, bones, quats, translation, f'{OUT}/clip.glb')
    names = list(bones)
    frames = int(translation.shape[0])
    curves = {'fps': FPS, 'frames': frames, 'bones': [gltf.nodes[bones[k]].name for k in names], 'rootBone': gltf.nodes[bones['Hips']].name,
              'rotations': np.round(np.stack([quats[bones[k]] for k in names], axis=1), 6).tolist(), 'translation': np.round(translation, 5).tolist(),
              'order': 'quaternion xyzw, local to the parent, per frame then per bone; translation is the hips node local'}
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves, file)
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': frames, 'fps': FPS, 'seconds': round(frames / FPS, 2), **({'loop': loop_info} if loop_info else {}), 'trackingError': round(best['error'], 4), 'worstFrameError': round(best['worst'], 4),
                        'footSkateBefore': round(foot_skate(reference['pos'], floor), 4), 'footSkateAfter': round(foot_skate(best['pos'], floor), 4),
                        'tracker': source, 'trainSteps': trained, 'trainSeconds': round(train_seconds, 1), 'simulator': 'newton',
                        'vramPeakMiB': round(best['vram']), 'totalSeconds': round(time.time() - started, 1), 'rootScale': round(float(scale), 3)}})


if __name__ == '__main__':
    main({'polish': polish})
