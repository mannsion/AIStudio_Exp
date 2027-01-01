"""Video to motion (research step 13), NVIDIA GEM-X for body and hands: video -> native77 Body Motion (SOMA, fingers included) ->
GEM-X contact/IK -> SOMA forward kinematics -> the rig's 52 Mixamo joints (retarget.py) -> foot lock -> clip.glb and curves.json.
GEM-X is used directly (gem-infer's own code), not through ComfyUI-GEM-X: its downloads are tied to an older release."""
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from engine_job import IN, OUT, args, hf_cache, hf_dir, main, result, say, log

import retarget as rt

GEM_DIR = hf_dir('nvidia/GEM-X')
SOMA_DIR = '/models/people/other/gemx'      # SOMA-X v0.3.3: SOMA_neutral.npz, SOMA_template_rig.usda, SOMA_procedural_transforms.json, correctives_model.pt
DETECTOR = '/opt/gemx-weights/yolox_humanart.onnx'
MAX_SECONDS = 60.0

# SOMA names -> Mixamo. SOMA's finger joint 1 is the metacarpal, so Mixamo's proximal is SOMA's 2; the thumb has no metacarpal.
SOMA = {'Hips': 'Hips', 'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Chest', 'Neck': 'Neck1', 'Head': 'Head'}
for _s in ('Left', 'Right'):
    SOMA.update({f'{_s}Shoulder': f'{_s}Shoulder', f'{_s}Arm': f'{_s}Arm', f'{_s}ForeArm': f'{_s}ForeArm', f'{_s}Hand': f'{_s}Hand',
                 f'{_s}UpLeg': f'{_s}Leg', f'{_s}Leg': f'{_s}Shin', f'{_s}Foot': f'{_s}Foot', f'{_s}ToeBase': f'{_s}ToeBase'})
    for _i in (1, 2, 3):
        SOMA[f'{_s}HandThumb{_i}'] = f'{_s}HandThumb{_i}'
        for _f in ('Index', 'Middle', 'Ring', 'Pinky'):
            SOMA[f'{_s}Hand{_f}{_i}'] = f'{_s}Hand{_f}{_i + 1}'

STAGES = (('Normalizing', 'Preparing the video at 30 fps', 5), ('Estimating camera poses', 'Estimating the camera (ViPE)', 10),
          ('Detecting and tracking', 'Finding the person', 15), ('Extracting native77', 'Finding the body and finger keypoints', 40),
          ('Estimating camera rotation', 'Estimating the camera rotation', 50), ('Extracting frozen body', 'Reading the body pose features', 60),
          ('Predicting native temporal', 'Solving the motion over time', 82))


def duration_of(video):
    import cv2
    cap = cv2.VideoCapture(video)
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1e-6)
    cap.release()
    return seconds


def orthonormal(m):
    u, _, vt = np.linalg.svd(m)
    return u @ vt


def soma_source(res, device):
    """SOMA forward kinematics for every frame (as JustRigIt's gem_to_clip), into the canonical frame."""
    import torch
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    from gem.inference.timing import prediction_fps

    params = res['pred_soma_params_global']
    adapter = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=SOMA_DIR, device=device, lod='xlo', apply_correctives=False,
                                                        enable_procedural_transforms=True, procedural_reference='runtime'))
    p = {k: torch.as_tensor(params[k]).float().to(device) for k in ('global_orient', 'body_pose', 'identity_coeffs', 'scale_params', 'transl')}
    with torch.inference_mode():
        out = adapter(**p, pose2rot=True, apply_correctives=False, return_joints_only=True)
        world = out['transforms']
        if world is None:
            raise RuntimeError('SOMA returned no joint transforms: the SOMA version is not 0.3.3.')
        world = world.reshape(-1, *world.shape[-3:])
        ident = p['identity_coeffs'].mean(1, keepdim=True) if p['identity_coeffs'].ndim == 3 else p['identity_coeffs']
        scale = p['scale_params'].mean(1, keepdim=True) if p['scale_params'].ndim == 3 else p['scale_params']
        rest = adapter(global_orient=torch.zeros_like(p['global_orient'][:, :1]), body_pose=torch.zeros_like(p['body_pose'][:, :1]),
                       identity_coeffs=ident, scale_params=scale, transl=torch.zeros_like(p['transl'][:, :1]),
                       pose2rot=True, apply_correctives=False, return_joints_only=True)['transforms']
        rest = rest.reshape(-1, *rest.shape[-3:])[0]
        names = [str(n) for n in adapter.runtime.public_joint_names]
    world = world.detach().cpu().numpy().astype(np.float64)
    rest = rest.detach().cpu().numpy().astype(np.float64)
    if len(names) != world.shape[1]:
        raise RuntimeError(f'SOMA has {world.shape[1]} joints but {len(names)} names.')
    index = {n: i for i, n in enumerate(names)}
    T = world.shape[0]
    rpos, rrot = rest[:, :3, 3].copy(), orthonormal(rest[:, :3, :3])
    pos, rot = world[..., :3, 3].copy(), orthonormal(world[..., :3, :3])
    scale_m = 0.01 if float(np.ptp(rpos, axis=0).max()) > 10 else 1.0     # centimetres or metres
    pos, rpos = pos * scale_m, rpos * scale_m
    head, feet = index['Head'], [index['LeftFoot'], index['RightFoot']]
    lefts, rights = [index['LeftArm'], index['LeftLeg']], [index['RightArm'], index['RightLeg']]
    n0 = min(T, 10)
    B = rt.canon_frame(rt.snap_axis((pos[:, head] - pos[:, feet].mean(1)).mean(0)), pos[:n0][:, lefts].mean((0, 1)) - pos[:n0][:, rights].mean((0, 1)))
    A = rt.canon_frame(rt.snap_axis(rpos[head] - rpos[feet].mean(0)), rpos[lefts].mean(0) - rpos[rights].mean(0))
    D = np.einsum('ij,tkjl,kml,pm->tkip', B, rot, rrot, A)                  # B · R(f) · Rrestᵀ · Arestᵀ
    joint = {m: index[s] for m, s in SOMA.items() if s in index}
    contacts = None
    logits = res.get('static_conf_logits')
    if logits is not None:
        lg = np.asarray(torch.as_tensor(logits).float().cpu()).reshape(-1, np.asarray(torch.as_tensor(logits)).shape[-1])
        if lg.shape[0] == T:
            on = 1 / (1 + np.exp(-lg)) > 0.5                                  # LeftFoot, LeftToeBase, RightFoot, RightToeBase, LeftHand, RightHand
            contacts = {'Left': on[:, :2].any(1), 'Right': on[:, 2:4].any(1)}
    source = rt.Source(joint, D, (A @ rpos.T).T, (B @ pos[:, index['Hips']].T).T, float(prediction_fps(res)), contacts)
    # Measure SOMA's own trunk lean (hips to neck1, forward positive in hips facing) for trunk_stance offset removal
    hips_i, neck_i = index['Hips'], index['Neck1']
    hips_rot = D[:, hips_i]
    fwd = np.einsum('tij,j->ti', hips_rot, np.array([0.0, 0.0, 1.0]))
    fwd[:, 1] = 0.0
    fwd /= np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-9)
    vec = (B @ (pos[:, neck_i] - pos[:, hips_i]).T).T
    rest_vec = A @ (rpos[neck_i] - rpos[hips_i])
    source.trunk = {
        'lean': np.degrees(np.arctan2((vec * fwd).sum(axis=1), vec[:, 1])),
        'rest': float(np.degrees(np.arctan2(rest_vec[2], rest_vec[1]))),
    }
    return source


def _lean_of(vector, hips):
    forward = np.einsum('tij,j->ti', hips, np.array([0.0, 0.0, 1.0]))
    forward[:, 1] = 0.0
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-9)
    return np.degrees(np.arctan2((vector * forward).sum(axis=1), vector[:, 1]))


def trunk_stance(rig, solved, source):
    """What the retarget does to the trunk's lean: rig hips-to-neck lean against SOMA's per frame. The median
    difference `trunkOffsetDeg` is written to curves.json so grow_motion takes it out cleanly."""
    local = {bone: rt.to_mat(solved['q'][:, k]) for k, bone in enumerate(solved['bones'])}
    chain = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck']
    world, place = {}, {}
    for bone in chain:
        node = rig.bone[bone]
        if bone == 'Hips':
            world[bone] = local[bone] if rig.parent[node] < 0 else np.einsum('ij,tjk->tik', rig.Rw[rig.parent[node]], local[bone])
            place[bone] = np.zeros((len(local[bone]), 3))
        else:
            before = chain[chain.index(bone) - 1]
            world[bone] = world[before] @ local[bone]
            place[bone] = place[before] + np.einsum('tij,j->ti', world[before], rig.offset(node))
    rig_lean = _lean_of(place['Neck'], world['Hips'])
    gap = rig_lean - source.trunk['lean']
    return {
        'trunkOffsetDeg': round(float(np.median(gap)), 2),
        'trunkOffsetSpreadDeg': round(float(np.std(gap)), 2),
        'rigTrunkLeanDeg': round(float(rig_lean.mean()), 2),
        'sourceTrunkLeanDeg': round(float(source.trunk['lean'].mean()), 2),
        'sourceRestTrunkLeanDeg': round(float(source.trunk['rest']), 2),
        'measure': 'lean from vertical, forward positive, in the hips facing; offset = the rig retarget minus the SOMA skeleton',
    }


def mocap(a):
    started = time.time()
    video, rig_path = f"{IN}/{a.get('video', 'video.mp4')}", f"{IN}/{a.get('rig', 'rig.glb')}"
    for path, what in ((video, 'video.mp4 (the clip to follow)'), (rig_path, 'rig.glb (the skinned 52-joint Mixamo rig)')):
        if not os.path.exists(path):
            result({'ok': False, 'error': f'Missing input {what}. Add it and run again.'})
            return
    seed = int(a.get('seed', 0))
    say('Reading the rig', 0, 100)
    doc, blob = rt.read_glb(rig_path)
    rig = rt.Rig(doc)
    if 'Hips' not in rig.bone or len(rig.bone) < 30:
        result({'ok': False, 'error': f'rig.glb has {len(rig.bone)} Mixamo joints and needs the 52 named mixamorig:* (Hips, Spine..., fingers). Rig the person first.'})
        return
    start = float(a.get('start', 0.0))
    total = duration_of(video)
    duration = a.get('duration')
    if start >= total - 0.1:
        result({'ok': False, 'error': f'The start time ({start:.1f} s) is at or after the end of the video ({total:.1f} s).'})
        return
    clipped = False
    if duration is None and total - start > MAX_SECONDS:
        duration, clipped = MAX_SECONDS, True       # GEM-X takes at most 60 s per clip
    if duration is not None:
        duration = round(min(float(duration), MAX_SECONDS, total - start - 0.05), 3)

    hf_cache()
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    from gem.inference.body_video import load_body_video_config, run_body_video
    from gem.inference.postprocess import postprocess_motion_result

    config = load_body_video_config(f'{GEM_DIR}/body_video_native77.yaml')
    config['detector']['checkpoint'] = DETECTOR
    static = bool(a.get('staticCamera', False))
    config.setdefault('camera', {})['mode'] = 'static' if static else a.get('camera', 'background')

    def progress(message):
        for key, label, value in STAGES:
            if message.startswith(key):
                say(label, value, 100)
                return
        log(message)

    res = run_body_video(video, config, device='cuda', start=start, duration=duration, progress=progress)
    if bool(a.get('postprocess', True)):
        say('Planting the feet (GEM-X contact and IK)', 85, 100)
        res = postprocess_motion_result(res, soma_assets=SOMA_DIR, device='cuda')
    say('Building the skeleton animation', 90, 100)
    source = soma_source(res, 'cuda')
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    solved = rt.solve(rig, source, smoothing=a.get('smoothing', 'light'), lock=bool(a.get('footLock', True)),
                      say=lambda stage, v, m: say(stage, 90 + v, 100))
    say('Writing the clip', 98, 100)
    stem = os.path.splitext(os.path.basename(video))[0]
    rt.write_clip(doc, blob, rig, solved, source.fps, f'{OUT}/clip.glb', f'{OUT}/curves.json', name=stem, source='NVIDIA GEM-X native77')
    import json
    stance = trunk_stance(rig, solved, source)
    log(f"The trunk's lean: {stance['rigTrunkLeanDeg']:+.1f}° on the rig, {stance['sourceTrunkLeanDeg']:+.1f}° in SOMA (offset {stance['trunkOffsetDeg']:+.1f}°, written to curves.json)")
    with open(f'{OUT}/curves.json') as file:
        curves = json.load(file)
    curves['stance'] = stance
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves, file)
    frames = len(solved['q'])
    if solved['missing']:
        log('Not driven (not in the rig): ' + ', '.join(solved['missing']))
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': frames, 'fps': source.fps, 'seconds': round(frames / source.fps, 2), 'vramPeakGB': round(peak, 2), 'seed': seed,
                        'camera': config['camera']['mode'], 'clippedTo60s': clipped, 'bonesDriven': len(solved['bones']),
                        'runSeconds': round(time.time() - started, 1), **solved['metrics']}})


if __name__ == '__main__':
    main({'mocap': mocap})
