"""Motion (research step 13, paths and keyframes): Kimodo v1.2 writes a SOMA clip from words, optional root path waypoints and body
keyframes; the clip is retargeted onto the Mixamo 52-joint rig of rig.glb and written as clip.glb and curves.json.
loop: one seamless cycle cut out of the motion after its feet were planted, in place unless inPlace is false (common/loop.py).
The text encoder is LLM2Vec on the ungated NousResearch Llama-3-8B-Instruct, laid out where Kimodo looks (TEXT_ENCODERS_DIR)."""
import json
import math
import os
import shutil
import time

import numpy as np

from engine_job import IN, OUT, hf_cache, hf_dir, log, main, result, say
from soma import FOREARM_TWIST_HELPERS, MIXAMO, SOMA, bone_key, clear_arms, forearm_twist_tracks, hand_poses, plant_feet, rest_match, soma_rest, level_gaze, HEAD_TIP
from loop import close_loop
from wrist_wave import apply_wrist_wave

FPS = 30
CHUNK = 300  # Kimodo makes at most 10 s (300 frames at 30 fps) per prompt
MODEL = 'Kimodo-SOMA-RP-v1.2'
LLAMA = 'NousResearch/Meta-Llama-3-8B-Instruct'
MNTP = 'McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp'
SUPERVISED = 'McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised'

EFFECTORS = {'LeftHand': 'left-hand', 'RightHand': 'right-hand', 'LeftFoot': 'left-foot', 'RightFoot': 'right-foot'}


def stage_weights():
    """Lays out what Kimodo asks for by name: the motion model, and the LLM2Vec adapters pointed at the local Llama-3 copy."""
    ck = '/tmp/kimodo-ck'
    os.makedirs(ck, exist_ok=True)
    link = f'{ck}/{MODEL}'
    if not os.path.exists(link):
        os.symlink(hf_dir('nvidia/Kimodo-SOMA-RP-v1.2'), link)
    root = '/tmp/kimodo-te'
    for repo in (MNTP, SUPERVISED):
        source = hf_dir(repo)
        target = f"{root}/{repo}"
        os.makedirs(target, exist_ok=True)
        for name in os.listdir(source):
            if name != 'adapter_config.json' and not os.path.exists(f'{target}/{name}'):
                os.symlink(f'{source}/{name}', f'{target}/{name}')
        config = json.load(open(f'{source}/adapter_config.json'))
        config['base_model_name_or_path'] = hf_dir(LLAMA)
        with open(f'{target}/adapter_config.json', 'w') as file:
            json.dump(config, file)
    os.environ.update(CHECKPOINT_DIR=ck, TEXT_ENCODERS_DIR=root, TEXT_ENCODER_MODE='local', LOCAL_CACHE='true')


# ---------------------------------------------------------------------------------------------------------------- constraints

def constraints(a, frames):
    """Kimodo's constraint list from the tool's `path` (root waypoints) and `keyframes` (SOMA local axis-angle poses).
    A keyframe's `joints` maps a SOMA joint name to [rx, ry, rz] (radians, parent-relative, zero = T-pose), plus an optional `root` [x, y, z]
    in metres (Y = hip height, default 1.0). Only LeftHand/RightHand/LeftFoot/RightFoot named: an end-effector constraint; else full body."""
    out = []
    path = sorted(a.get('path') or [], key=lambda p: int(p['frame']))
    if path:
        out.append({'type': 'root2d', 'frame_indices': [min(max(int(p['frame']), 0), frames - 1) for p in path], 'smooth_root_2d': [[float(p['x']), float(p['z'])] for p in path]})
    full = []
    effectors = {}
    for key in sorted(a.get('keyframes') or [], key=lambda k: int(k['frame'])):
        frame = min(max(int(key['frame']), 0), frames - 1)
        joints = dict(key.get('joints') or {})
        root = [float(v) for v in joints.pop('root', [0.0, 1.0, 0.0])]
        rotations = np.zeros((77, 3))
        for name, vector in joints.items():
            if name not in SOMA:
                raise ValueError(f"Keyframe joint '{name}' is not a SOMA joint. Use names such as Hips, Spine1, Chest, Head, LeftArm, LeftForeArm, LeftHand, LeftLeg, LeftShin, LeftFoot.")
            rotations[SOMA.index(name)] = [float(v) for v in vector]
        entry = (frame, rotations.tolist(), root)
        names = [n for n in joints if n in EFFECTORS]
        if joints and len(names) == len(joints):
            for name in names:
                effectors.setdefault(EFFECTORS[name], []).append(entry)
        else:
            full.append(entry)
    for kind, entries in [('fullbody', full)] + sorted(effectors.items()):
        if entries:
            out.append({'type': kind, 'frame_indices': [e[0] for e in entries], 'local_joints_rot': [e[1] for e in entries], 'root_positions': [e[2] for e in entries],
                        'smooth_root_2d': [[e[2][0], e[2][2]] for e in entries]})
    return out


# ------------------------------------------------------------------------------------------------------------------- retarget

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


def trunk_stance(bones, target, rest_world, soma_global, soma_joints):
    """What the retarget does to the trunk's lean. Each Mixamo bone points as its SOMA bone does (rest_match), but the rig's spine segments are the
    rig's lengths, not SOMA's (5/7/8/26 cm against the character's 7/15/13/15), so the hips-to-neck vector leans off SOMA's by a constant. Measured
    per frame (forward positive from vertical, in the way the hips face) on the rig's own bones and on SOMA's joints; the median difference is
    `trunkOffsetDeg`, which grow_motion takes out. Also SOMA's rest: the trunk's lean and the head's rest tip (HEAD_TIP)."""
    chain = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck']
    frames = soma_joints.shape[0]
    place = {'Hips': np.zeros((frames, 3))}
    for before, key in zip(chain, chain[1:]):
        place[key] = place[before] + np.einsum('tij,j->ti', target[bones[before]], rest_world(bones[key])[:3, 3] - rest_world(bones[before])[:3, 3])
    forward = np.einsum('tij,j->ti', target[bones['Hips']], np.array([0.0, 0.0, 1.0]))
    forward[:, 1] = 0.0
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-9)

    def lean(vector):
        return np.degrees(np.arctan2((vector * forward).sum(axis=1), vector[:, 1]))

    rig = lean(place['Neck'])
    source = lean(soma_joints[:, SOMA.index('Neck1')] - soma_joints[:, SOMA.index('Hips')])
    rest = soma_rest(soma_global, soma_joints)
    rest_lean = math.degrees(math.atan2(rest['Neck1'][2] - rest['Hips'][2], rest['Neck1'][1] - rest['Hips'][1]))
    return {'trunkOffsetDeg': round(float(np.median(rig - source)), 2), 'trunkOffsetSpreadDeg': round(float(np.std(rig - source)), 2),
            'rigTrunkLeanDeg': round(float(rig.mean()), 2), 'sourceTrunkLeanDeg': round(float(source.mean()), 2),
            'sourceRestTrunkLeanDeg': round(rest_lean, 2), 'sourceRestHeadTipDeg': round(math.degrees(HEAD_TIP), 2),
            'measure': 'lean from vertical, forward positive, in the hips facing; offset = the rig retarget minus the SOMA skeleton'}


def retarget(gltf, soma_global, soma_root, soma_joints, contacts=None, level_head=False, hand_cues=None, wrist_cue=None, loop=None, relaxed=True):
    """SOMA world rotations -> local rotations of the rig's Mixamo bones. Both are on the same axes (Y up, +Z front) and SOMA's rest globals are identity, so a bone's world rotation is the SOMA delta, applied after
    the rig has been turned onto SOMA's rest, on the left of the bone's own rest world rotation."""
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
    match = rest_match(bones, rest_world, soma_rest(soma_global, soma_joints))
    target = {}
    for key, i in bones.items():
        target[i] = soma_global[:, SOMA.index(MIXAMO[key])] @ match[key] @ rotation_of(rest_world(i))
    stance = trunk_stance(bones, target, rest_world, soma_global, soma_joints)
    log(f"The trunk's lean: {stance['rigTrunkLeanDeg']:+.1f}° on the rig, {stance['sourceTrunkLeanDeg']:+.1f}° in SOMA (offset {stance['trunkOffsetDeg']:+.1f}°, written to curves.json)")
    # Root: scale the hips' path by leg length (hips to ankle) and place it from the rig's own hips.
    hips = bones['Hips']
    foot = bones['LeftFoot']
    mixamo_leg = rest_world(hips)[1, 3] - rest_world(foot)[1, 3]
    soma_leg = 1.0 - 0.0619
    scale = mixamo_leg / soma_leg
    base = rest_world(hips)[:3, 3]
    positions = base + scale * (soma_root - np.array([0.0, 1.0, 0.0]))
    if level_head:
        gaze = level_gaze(bones, target, rest_world)
        log(f'The gaze: up to {gaze:.0f} degrees taken back to level')
    slide = plant_feet(bones, target, positions, rest_world, parent, contacts) if contacts is not None else None
    arms = clear_arms(gltf, bones, target, positions, rest_world, parent)
    log(f"Arms inside the body on {arms['armFrames']} of {frames} frames, by {arms['armDepth']} at most: lifted clear")
    slide = {**(slide or {}), **arms, 'stance': stance}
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
    if hand_cues is not None:
        slide['handPoses'] = hand_poses(bones, rest_world, quats,
                                       lambda i: Rotation.from_matrix(rotation_of(node_matrix(nodes[i]))).as_quat(),
                                       frames, FPS, hand_cues)
    elif relaxed:
        # the model moves the body and leaves the fingers as the rig rests, spread wide for the T-pose: hands nobody holds that way. Unless a clip says what its hands do, they hang relaxed
        try:
            whole = [{'side': side, 'pose': 'relaxed', 'start': 0, 'end': frames / FPS, 'blend': 0} for side in ('left', 'right')]
            slide['handPoses'] = {**hand_poses(bones, rest_world, quats, lambda i: Rotation.from_matrix(rotation_of(node_matrix(nodes[i]))).as_quat(), frames, FPS, whole), 'default': 'relaxed'}
        except ValueError as error:
            log(f'The hands stay as the motion has them: {error}')
    if wrist_cue is not None:
        slide['wristWave'] = apply_wrist_wave(bones, rest_world, quats,
                                              lambda i: Rotation.from_matrix(rotation_of(node_matrix(nodes[i]))).as_quat(),
                                              frames, FPS, wrist_cue)
    bones.update({node.name: i for i, node in enumerate(nodes) if node.name in FOREARM_TWIST_HELPERS})
    forearm_twist_tracks(bones, quats, lambda i: Rotation.from_matrix(rotation_of(node_matrix(nodes[i]))).as_quat(), frames)
    for q in quats.values():  # one hemisphere per bone, so the keys do not flip
        sign = np.sign(np.einsum('tj,tj->t', q[1:], q[:-1]))
        q[1:] *= np.cumprod(np.where(sign == 0, 1, sign))[:, None]
    if loop:
        # after the feet were planted on the travelling motion: one seamless cycle of it, in place unless the travel is asked for
        quats, positions, slide['loop'] = close_loop(bones, quats, positions, FPS, float(loop.get('seconds', 4)), loop.get('inPlace', True) is not False, base)
        frames = positions.shape[0]
        log('Cycle: ' + json.dumps(slide['loop']))
    homogeneous = np.concatenate([positions, np.ones((frames, 1))], axis=1)
    to_local = np.linalg.inv(rest_world(parent[hips])) if hips in parent else np.eye(4)
    translation = (homogeneous @ to_local.T)[:, :3]
    return bones, quats, translation, scale, slide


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
    animation = Animation(name='kimodo', samplers=[], channels=[])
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


# ------------------------------------------------------------------------------------------------------------------------ tool

def without_idle(take, a):
    """A motion model settles in from standing and often stands about at the start and end: what a clip is asked for should start when it starts. A third of a second of stillness stays each side."""
    if a.get('trimIdle', True) is False:
        return take
    joints = np.asarray(take['posed_joints'], dtype=np.float64)
    frames = joints.shape[0]
    speed = np.r_[0.0, np.linalg.norm(np.diff(joints, axis=0), axis=2).max(axis=1)] * FPS
    moving = np.nonzero(speed > float(a.get('idleSpeed', 0.25)))[0]
    if len(moving) < FPS:
        return take
    first, last = max(int(moving[0]) - 10, 0), min(int(moving[-1]) + 10, frames - 1)
    if first == 0 and last == frames - 1:
        return take
    log(f'Idle trimmed: frames {first} to {last} of {frames}')
    return {key: (value[first:last + 1] if hasattr(value, 'shape') and len(value.shape) > 0 and value.shape[0] == frames else value) for key, value in take.items()}


def motion(a):
    hf_cache()
    import torch
    from pygltflib import GLTF2
    prompt = str(a.get('prompt') or '').strip()
    # a timeline: [{"text": "A person ...", "seconds": 3}, ...], one motion after another with Kimodo's own transitions
    timeline = [item for item in (a.get('prompts') or []) if isinstance(item, dict) and str(item.get('text') or '').strip()]
    if not prompt and not timeline:
        return result({'ok': False, 'error': 'prompt is empty: say the motion in words, starting with "A person ...".'})
    seconds = sum(float(item.get('seconds', 3)) for item in timeline) if timeline else float(a.get('seconds', 5))
    if not 0.5 <= seconds <= 60:
        return result({'ok': False, 'error': 'seconds must be between 0.5 and 60 (Kimodo makes 10 s per prompt and chains longer ones).'})
    # a cycle is cut out of a longer motion: the model first settles in from a stand, and the best pair of frames needs room to be found in
    loop = {'seconds': min(seconds, 8.0), 'inPlace': a.get('inPlace', True) is not False} if a.get('loop') else None
    if loop and timeline:
        return result({'ok': False, 'error': 'A cycle is one motion: give loop one prompt, not a prompts timeline.'})
    if loop:
        seconds = min(10.0, max(loop['seconds'] + 3.0, 7.0))
    seed = int(a.get('seed', 42))
    steps = int(a.get('steps', 100))
    rig = f"{IN}/{a.get('rig', 'rig.glb')}"
    if not os.path.exists(rig):
        return result({'ok': False, 'error': 'rig.glb is missing: run the rig step first.'})
    gltf = GLTF2().load(rig)
    total = max(int(round(seconds * FPS)), 15)
    pieces = math.ceil(total / CHUNK)
    counts = [total // pieces + (1 if k < total % pieces else 0) for k in range(pieces)]
    texts = [prompt] * pieces
    if timeline:
        texts, counts = [], []
        for item in timeline:
            frames_here = max(int(round(float(item.get('seconds', 3)) * FPS)), 15)
            parts = math.ceil(frames_here / CHUNK)
            texts += [str(item['text']).strip()] * parts
            counts += [frames_here // parts + (1 if k < frames_here % parts else 0) for k in range(parts)]
    cons = constraints(a, total)
    os.environ['TEXT_ENCODER_DEVICE'] = 'cpu' if a.get('encoder', 'gpu') == 'cpu' else 'cuda'
    stage_weights()
    from kimodo import load_model
    from kimodo.constraints import load_constraints_lst
    from kimodo.tools import seed_everything
    started = time.time()
    say('Loading Kimodo and the text encoder', 0, 100)
    model = load_model(MODEL, device='cuda:0', default_family='Kimodo')
    loaded = time.time()
    constraint_lst = load_constraints_lst(cons, model.skeleton) if cons else []
    seed_everything(seed)

    def progress(iterable):
        items = list(iterable)
        for n, item in enumerate(items):
            say('Generating the motion', n, len(items))
            yield item

    output = model(texts, counts, num_denoising_steps=steps, multi_prompt=True, constraint_lst=constraint_lst, num_samples=1, num_transition_frames=5,
                   post_processing=True, return_numpy=True, progress_bar=progress)
    generated = time.time()
    vram = torch.cuda.max_memory_allocated() / 2**20
    take = {k: (v[0] if hasattr(v, 'shape') and len(v.shape) > 0 and v.shape[0] == 1 else v) for k, v in output.items()}
    if take['global_rot_mats'].shape[1] == 30:
        raise RuntimeError('Kimodo returned 30 joints, not the 77 of the SOMA export.')
    say('Retargeting onto the Mixamo rig', 0, 2)
    if not loop:
        take = without_idle(take, a)
    soma_global = np.asarray(take['global_rot_mats'], dtype=np.float64)
    soma_root = np.asarray(take['root_positions'], dtype=np.float64)
    np.savez_compressed(f'{OUT}/soma.npz', **{k: np.asarray(v) for k, v in take.items() if hasattr(v, 'shape')})
    bones, quats, translation, scale, slide = retarget(gltf, soma_global, soma_root, np.asarray(take['posed_joints'], dtype=np.float64), np.asarray(take['foot_contacts']) if a.get('footLock', True) else None, a.get('levelGaze', bool(loop)), a.get('handPoses'), a.get('wristWave'), loop, a.get('relaxedHands', True) is not False)
    say('Writing the clip', 1, 2)
    frames = int(translation.shape[0])
    write_clip(gltf, bones, quats, translation, f'{OUT}/clip.glb')
    write_curves(gltf, bones, quats, translation, frames, slide.get('stance'))
    log(f'{frames} frames, scale {scale:.3f}')
    if 'wristWave' in slide:
        log('Wrist wave: ' + json.dumps(slide['wristWave']))
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json', 'soma': 'soma.npz'},
            'metrics': {'frames': frames, 'fps': FPS, 'seconds': round(frames / FPS, 2), **({'loop': slide['loop']} if slide.get('loop') else {}), 'vramPeakMiB': round(vram), 'seed': seed, 'steps': steps, 'constraints': len(cons),
                        'loadSeconds': round(loaded - started, 1), 'generateSeconds': round(generated - loaded, 1), 'rootScale': round(float(scale), 3), **({'footSlideBefore': round(slide['before'], 4), 'footSlide': round(slide['after'], 4)} if slide.get('before') is not None else {}), **({'footSlideSpeedBefore': round(slide['speedBefore'], 4), 'footSlideSpeed': round(slide['speedAfter'], 4), 'footContactSteps': slide['contactSteps']} if slide.get('speedBefore') is not None else {}), **({'handPoses': slide['handPoses']} if 'handPoses' in slide else {}), **({'wristWave': slide['wristWave']} if 'wristWave' in slide else {}), 'armFrames': slide['armFrames'], 'armDepth': slide['armDepth']}})


def write_curves(gltf, bones, quats, translation, frames, stance=None):
    names = list(bones)
    curves = {'fps': FPS, 'frames': frames, 'bones': [gltf.nodes[bones[k]].name for k in names],
              'rootBone': gltf.nodes[bones['Hips']].name,
              'rotations': np.round(np.stack([quats[bones[k]] for k in names], axis=1), 6).tolist(),
              'translation': np.round(translation, 5).tolist(),
              'order': 'quaternion xyzw, local to the parent, per frame then per bone; translation is the hips node local',
              **({'stance': stance} if stance else {})}
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves, file)


def reclip(a):
    """A clip made again from its motion, on this rig, with no card: what the retarget does is seen in a minute."""
    from pygltflib import GLTF2
    gltf = GLTF2().load(f"{IN}/{a.get('rig', 'rig.glb')}")
    source = f"{IN}/{a.get('soma', 'soma.npz')}"
    soma = np.load(source, allow_pickle=False)
    loop = {'seconds': min(float(a.get('seconds', 4)), 8.0), 'inPlace': a.get('inPlace', True) is not False} if a.get('loop') else None
    bones, quats, translation, scale, slide = retarget(gltf, np.asarray(soma['global_rot_mats'], dtype=np.float64), np.asarray(soma['root_positions'], dtype=np.float64), np.asarray(soma['posed_joints'], dtype=np.float64), np.asarray(soma['foot_contacts']) if a.get('footLock', True) else None, a.get('levelGaze', bool(loop)), a.get('handPoses'), a.get('wristWave'), loop, a.get('relaxedHands', True) is not False)
    write_clip(gltf, bones, quats, translation, f'{OUT}/clip.glb')
    frames = int(translation.shape[0])
    write_curves(gltf, bones, quats, translation, frames, slide.get('stance'))
    soma.close()
    shutil.copyfile(source, f'{OUT}/soma.npz')
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json', 'soma': 'soma.npz'}, 'metrics': {'frames': frames, 'fps': FPS, 'seconds': round(frames / FPS, 2), 'replayed': True, 'rootScale': round(float(scale), 3), **({'footSlideBefore': round(slide['before'], 4), 'footSlide': round(slide['after'], 4)} if slide.get('before') is not None else {}), **({'footSlideSpeedBefore': round(slide['speedBefore'], 4), 'footSlideSpeed': round(slide['speedAfter'], 4), 'footContactSteps': slide['contactSteps']} if slide.get('speedBefore') is not None else {}), **({'handPoses': slide['handPoses']} if 'handPoses' in slide else {}), **({'wristWave': slide['wristWave']} if 'wristWave' in slide else {}), 'armFrames': slide['armFrames'], 'armDepth': slide['armDepth']}})


if __name__ == '__main__':
    main({'motion': motion, 'reclip': reclip})
