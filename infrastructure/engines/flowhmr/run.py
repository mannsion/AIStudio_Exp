"""Video to motion (research step 13), FlowHMR for the body: video -> SMPL-H motion (FlowHMR, RGBMocap contact cleanup) -> the rig's
52 Mixamo joints (retarget.py) -> foot lock -> clip.glb (the rig animated) and curves.json."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from engine_job import IN, OUT, args, hf_cache, hf_dir, main, result, say, log

import retarget as rt

FH = '/opt/flowhmr'
ASSETS = '/opt/flowhmr-assets'
WORK = '/tmp/fh'
CKPT_REPO = 'fafsaf1/flowhmr-0.46B'
SAM_REPO = 'jetjodh/sam-3d-body-dinov3'
VGGT_FILE = f"{hf_dir('wincentIsMe/VGGT-Omega')}/vggt_omega_1b_512.pt"
SMPLH_FILE = f"{hf_dir('Tevior/smplh')}/neutral/model.npz"

# SMPL-H joint order: 22 body joints, then 15 per hand in MANO order (index, middle, pinky, ring, thumb).
SMPLH = {'Hips': 0, 'LeftUpLeg': 1, 'RightUpLeg': 2, 'Spine': 3, 'LeftLeg': 4, 'RightLeg': 5, 'Spine1': 6, 'LeftFoot': 7, 'RightFoot': 8,
         'Spine2': 9, 'LeftToeBase': 10, 'RightToeBase': 11, 'Neck': 12, 'LeftShoulder': 13, 'RightShoulder': 14, 'Head': 15, 'LeftArm': 16,
         'RightArm': 17, 'LeftForeArm': 18, 'RightForeArm': 19, 'LeftHand': 20, 'RightHand': 21}
for _side, _base in (('Left', 22), ('Right', 37)):
    for _k, _f in enumerate(('Index', 'Middle', 'Pinky', 'Ring', 'Thumb')):
        for _i in range(3):
            SMPLH[f'{_side}Hand{_f}{_i + 1}'] = _base + 3 * _k + _i

STAGES = {'preprocess': (0, 8), 'detection': (0, 8), 'camera': (8, 22), 'sam_extract': (22, 75), 'feature_extract': (22, 75), 'generation': (75, 94)}


def link(source, target):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.lexists(target):
        os.remove(target)
    os.symlink(source, target)


def build_view(vggt):
    """The upstream code reads ckpts/ and assets/body_models/ beside itself and the image is read-only: lay a writable twin in /tmp
    that links the repository's own files and puts the weights from /models where the code looks."""
    for name in os.listdir(FH):
        if name not in ('ckpts', 'assets', '.venv'):
            link(f'{FH}/{name}', f'{WORK}/{name}')
    for name in os.listdir(f'{FH}/assets'):
        if name != 'body_models':
            link(f'{FH}/assets/{name}', f'{WORK}/assets/{name}')
    link(SMPLH_FILE, f'{WORK}/assets/body_models/smplh/neutral/model.npz')
    link(f'{ASSETS}/smpl_neutral_J_regressor.pt', f'{WORK}/assets/body_models/smpl_neutral_J_regressor.pt')
    link(f'{ASSETS}/yolox_l.pth', f'{WORK}/ckpts/yolox/yolox_l.pth')
    sam = hf_dir(SAM_REPO)
    link(f'{sam}/model.ckpt', f'{WORK}/ckpts/sam-3d-body-dinov3/model.ckpt')
    link(f'{sam}/model_config.yaml', f'{WORK}/ckpts/sam-3d-body-dinov3/model_config.yaml')
    link(f'{sam}/assets/mhr_model.pt', f'{WORK}/ckpts/sam-3d-body-dinov3/assets/mhr_model.pt')
    if vggt:
        link(VGGT_FILE, f'{WORK}/ckpts/vggt-omega/vggt_omega_1b_512.pt')


def smplh_source(npz_path):
    """Forward kinematics of FlowHMR's SMPL-H motion into the canonical frame (Y up, facing +Z at the start)."""
    d = np.load(npz_path)
    poses, trans = d['poses'].astype(np.float64), d['trans'].astype(np.float64)
    betas = d['betas'].reshape(-1)[:16].astype(np.float64)
    model = np.load(SMPLH_FILE, allow_pickle=True)
    regressor = model['J_regressor']
    regressor = regressor.item().toarray() if regressor.dtype == object else regressor
    joints = np.asarray(regressor, np.float64) @ (model['v_template'] + model['shapedirs'][:, :, :16] @ betas)
    parents = model['kintree_table'][0].astype(np.int64)
    parents[0] = -1
    T = len(poses)
    local = Rot.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(T, 52, 3, 3)
    world = np.zeros_like(local)
    for j in range(52):
        world[:, j] = local[:, j] if parents[j] < 0 else world[:, parents[j]] @ local[:, j]
    pelvis = trans + joints[0]
    n0 = min(T, 10)
    left = pelvis[:n0] + np.einsum('tij,j->ti', world[:n0, 0], joints[1] - joints[0])
    right = pelvis[:n0] + np.einsum('tij,j->ti', world[:n0, 0], joints[2] - joints[0])
    up = np.array([0.0, 1, 0])
    B = rt.canon_frame(up, (left - right).mean(0))
    A = rt.canon_frame(up, joints[1] - joints[2])
    D = np.einsum('ij,tkjl,ml->tkim', B, world, A)          # B · world · Arestᵀ
    contacts = None
    if 'foot_contacts' in d.files and len(d['foot_contacts']) == T:
        c = np.clip(d['foot_contacts'], 0, 1)
        contacts = {'Left': c[:, :2].max(1) > 0.5, 'Right': c[:, 2:].max(1) > 0.5}
    source = rt.Source(SMPLH, D, joints @ A.T, pelvis @ B.T, float(d['mocap_framerate']), contacts)
    source.trunk = source_trunk(D, source.rest, parents)
    return source


def lean_of(vector, hips):
    """Lean from vertical (forward positive) of vectors (T, 3), in the way the hips (T, 3, 3) face."""
    forward = np.einsum('tij,j->ti', hips, np.array([0.0, 0.0, 1.0]))
    forward[:, 1] = 0.0
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-9)
    return np.degrees(np.arctan2((vector * forward).sum(axis=1), vector[:, 1]))


def source_trunk(D, rest, parents):
    """SMPL-H's own trunk: pelvis to neck, the joints carried down the chain by their parents' rotations (the same forward kinematics as the model's),
    as a lean per frame, and the rest's."""
    path = [12]
    while parents[path[-1]] >= 0:
        path.append(int(parents[path[-1]]))
    path = path[::-1]
    vector = np.zeros((len(D), 3))
    for up, down in zip(path, path[1:]):
        vector += np.einsum('tij,j->ti', D[:, up], rest[down] - rest[up])
    flat = rest[12] - rest[0]
    return {'lean': lean_of(vector, D[:, 0]), 'rest': float(np.degrees(np.arctan2(flat[2], flat[1])))}


def trunk_stance(rig, solved, source):
    """What the retarget does to the trunk's lean (retarget.py aligns each bone's direction to SMPL-H's, but the rig's spine segments are the rig's
    lengths): the rig's hips-to-neck lean from the solved rotations on the rig's own bone offsets, against SMPL-H's per frame. The median difference
    is `trunkOffsetDeg`, which grow_motion takes out (forward positive; the rig's lean minus the source's)."""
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
    rig_lean = lean_of(place['Neck'], world['Hips'])
    gap = rig_lean - source.trunk['lean']
    return {'trunkOffsetDeg': round(float(np.median(gap)), 2), 'trunkOffsetSpreadDeg': round(float(np.std(gap)), 2), 'rigTrunkLeanDeg': round(float(rig_lean.mean()), 2),
            'sourceTrunkLeanDeg': round(float(source.trunk['lean'].mean()), 2), 'sourceRestTrunkLeanDeg': round(source.trunk['rest'], 2),
            'measure': 'lean from vertical, forward positive, in the hips facing; offset = the rig retarget minus the SMPL-H skeleton'}



def retain_motion(motion, original, video, output, settings):
    """Keep exact inference results and provenance for later retargeting."""
    os.makedirs(output, exist_ok=True)
    shutil.copyfile(motion, os.path.join(output, 'motion.npz'))
    files = {'motion': 'motion.npz'}
    if original and os.path.isfile(original) and os.path.realpath(original) != os.path.realpath(motion):
        shutil.copyfile(original, os.path.join(output, 'motion-original.npz'))
        files['originalMotion'] = 'motion-original.npz'
    with np.load(motion, allow_pickle=False) as data:
        fps = float(np.asarray(data['mocap_framerate']).reshape(-1)[0])
        frames = int(len(data['poses']))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('FlowHMR motion has an invalid frame rate.')
    digest = hashlib.sha256()
    with open(video, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    video_fps = None
    try:
        probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=avg_frame_rate', '-of', 'default=noprint_wrappers=1:nokey=1', video], check=True, capture_output=True, text=True)
        rate = Fraction(probe.stdout.strip())
        if rate > 0:
            video_fps = {'numerator': rate.numerator, 'denominator': rate.denominator}
    except (OSError, subprocess.SubprocessError, ValueError, ZeroDivisionError):
        pass
    metadata = {'model': 'flowhmr_latest', 'sourceVideoSha256': digest.hexdigest(), 'sourceVideoFps': video_fps,
                'motionFps': fps, 'frames': frames, 'motionKind': 'inference' if motion.endswith('_origin.npz') else 'postprocessed',
                'settings': settings}
    with open(os.path.join(output, 'motion.json'), 'w') as target:
        json.dump(metadata, target, indent=2)
    files['motionProvenance'] = 'motion.json'
    return files, metadata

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

    hf_cache()
    vggt = os.path.exists(VGGT_FILE)
    static = bool(a.get('staticCamera', False)) or not vggt
    build_view(vggt and not static)
    sys.path.insert(0, WORK)
    os.chdir(WORK)
    import torch
    torch.cuda.reset_peak_memory_stats()
    from flowhmr.pipeline.v2m_inference import V2MInferenceEngine

    ckpt = f"{hf_dir(CKPT_REPO)}/flowhmr_latest/flowhmr_latest.ckpt"
    say('Loading FlowHMR, YOLOX and SAM 3D Body', 0, 100)
    post = bool(a.get('postprocess', True))
    engine = V2MInferenceEngine.build(ckpt=ckpt, model_cfg_path=os.path.join(os.path.dirname(ckpt), 'config.yml'), device='cuda',
                                      validation_steps=a.get('steps'), postprocess=post)
    labels = {'preprocess': 'Preparing the video at 30 fps', 'detection': 'Finding the person', 'camera': 'Static camera' if static else 'Estimating the camera (VGGT-Omega)',
              'sam_extract': 'Reading the body and hands (SAM 3D Body)', 'feature_extract': 'Reading the body and hands (SAM 3D Body)', 'generation': 'Generating the motion (FlowHMR)'}

    def progress(stage, value, description):
        key = getattr(stage, 'value', str(stage))
        lo, hi = STAGES.get(key, (0, 94))
        say(f"{labels.get(key, key)}{(': ' + description) if description else ''}", int(lo + (hi - lo) * max(0, min(100, value)) / 100), 100)

    out_root = '/tmp/fh-out'
    engine.process_video(video, out_root, seed=seed, cfg_scale=float(a.get('cfg', 1.0)), vggt_frame_interval=int(a.get('vggtInterval', 10)),
                         static_camera=static, sam_chunk_size=int(a.get('samChunk', 16)), progress_callback=progress)
    stem = os.path.splitext(os.path.basename(video))[0]
    folder = f'{out_root}/{stem}'
    npz = f'{folder}/{stem}_seed{seed}.npz' if post and os.path.exists(f'{folder}/{stem}_seed{seed}.npz') else f'{folder}/{stem}_seed{seed}_origin.npz'
    if not os.path.exists(npz):
        raise RuntimeError(f'FlowHMR wrote no motion ({npz}).')
    peak = torch.cuda.max_memory_allocated() / 2 ** 30

    original_npz = f'{folder}/{stem}_seed{seed}_origin.npz'
    motion_files, motion_info = retain_motion(npz, original_npz, video, OUT, {'seed': seed, 'cfg': float(a.get('cfg', 1.0)), 'steps': a.get('steps'), 'postprocess': post, 'staticCamera': static, 'vggtInterval': int(a.get('vggtInterval', 10)), 'samChunk': int(a.get('samChunk', 16)), 'smoothing': a.get('smoothing', 'light'), 'footLock': bool(a.get('footLock', True))})
    say('Retargeting to the rig', 94, 100)
    source = smplh_source(npz)
    solved = rt.solve(rig, source, smoothing=a.get('smoothing', 'light'), lock=bool(a.get('footLock', True)),
                      say=lambda stage, v, m: say(stage, 94 + v, 100))
    say('Writing the clip', 98, 100)
    rt.write_clip(doc, blob, rig, solved, source.fps, f'{OUT}/clip.glb', f'{OUT}/curves.json', name=stem, source='FlowHMR flowhmr_latest')
    stance = trunk_stance(rig, solved, source)
    log(f"The trunk's lean: {stance['rigTrunkLeanDeg']:+.1f}° on the rig, {stance['sourceTrunkLeanDeg']:+.1f}° in SMPL-H (offset {stance['trunkOffsetDeg']:+.1f}°, written to curves.json)")
    with open(f'{OUT}/curves.json') as file:
        curves = json.load(file)
    curves['stance'] = stance
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves, file)
    frames = len(solved['q'])
    if solved['missing']:
        log('Not driven (not in the rig): ' + ', '.join(solved['missing']))
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json', **motion_files},
            'metrics': {'frames': frames, 'fps': source.fps, 'seconds': round(frames / source.fps, 2), 'vramPeakGB': round(peak, 2), 'seed': seed,
                        'sourceVideoFps': motion_info['sourceVideoFps'], 'camera': 'static' if static else 'VGGT-Omega', 'bonesDriven': len(solved['bones']), 'runSeconds': round(time.time() - started, 1),
                        **solved['metrics']}})


if __name__ == '__main__':
    main({'mocap': mocap})
