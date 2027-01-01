"""Video to motion for a custom rig (research step 13): CAST (fankewen/CAST, MIT) reads a video and the rig's skeleton and gives that rig's
local rotations frame by frame. Offline CAST-B on DINOv3 by default; CAST-L and the causal CAST-B are one argument away. A SAM 2.1 mask
follows the person through the clip (CAST's own offline mask step), and a centred crop is the fallback."""
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np

from engine_job import IN, OUT, hf_cache, hf_dir, log, main, result, say
from rigio import RigError, curves, load_rig, mat_to_quat, node_quats, rot6d_columns, write_clip

CAST = '/opt/cast'
DINOV3 = '/opt/dinov3'
DINOV3_WEIGHTS = ('Fanqi-Lin-IR/dinov3_vitl16', 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
SAM2 = ('facebook/sam2.1-hiera-large', 'sam2.1_hiera_large.pt')
MODELS = {
    'cast-b': ('CAST_B_dinov3.pt', 'CAST_B_dinov3.yaml'),
    'cast-l': ('CAST_L_dinov3.pt', 'CAST_L_dinov3.yaml'),
    'cast-b-causal': ('CAST_B_dinov3_causal.pt', 'CAST_B_dinov3_causal.yaml'),
}
COORDINATE_SYSTEM = 'opencv_right_handed_ydown_zforward_meters'
# The rig is Y-up with its front toward +Z; CAST's frame is X right, Y down, Z forward with the person facing the camera.
BASIS = np.diag([1.0, -1.0, -1.0])


def static_for(rig, path):
    """static.npy, what CAST's own FBX converter writes: the rig's rest pose in CAST's frame (utils/convert_fbx_to_cast.py)."""
    import hashlib
    count = rig.count
    world = np.zeros((count, 4, 4))
    for j in range(count):
        u, s, vt = np.linalg.svd(rig.rest_world_rot[j])
        world[j, :3, :3] = u @ vt
        world[j, :3, 3] = rig.positions[j]
        world[j, 3, 3] = 1
    cam = world.copy()
    cam[:, :3, :3] = BASIS @ world[:, :3, :3] @ BASIS.T
    cam[:, :3, 3] = world[:, :3, 3] @ BASIS.T
    cam[:, :3, 3] -= cam[0, :3, 3].copy()
    local = np.stack([cam[j] if rig.parents[j] < 0 else np.linalg.inv(cam[rig.parents[j]]) @ cam[j] for j in range(count)])
    quats = mat_to_quat(local[:, :3, :3]).astype(np.float32)
    diagonal = float(np.linalg.norm(np.ptp(cam[:, :3, 3], axis=0)))
    if diagonal <= 1e-8:
        raise RigError('The skeleton has no extent: all joints sit in one place.')
    digest = hashlib.sha256(json.dumps(rig.names).encode() + rig.parents.astype(np.int32).tobytes() + cam.astype(np.float32).tobytes()).hexdigest()
    static = dict(skeleton_id='rig', joints=count, joint_names=np.asarray(rig.names), parents=rig.parents.astype(np.int32),
                  rest_translations=local[:, :3, 3].astype(np.float32), rest_rotations_quat=quats,
                  metric_scale=np.float32(2 / diagonal), coordinate_system=COORDINATE_SYSTEM, units='meters', skeleton_hash=digest,
                  valid_joint_mask=np.ones(count, bool), source_fbx='rig.glb', fbx_basis_conversion_version=2,
                  source_fbx_sha256=digest, source_coordinate_metadata={'source': 'glTF, Y up, front +Z', 'source_to_opencv_basis': BASIS.tolist(), 'meters_per_source_unit': 1.0})
    np.save(path, static)


def mask_video(video, out_path, device):
    """SAM 2.1 follows the subject through the whole clip; None when it cannot (the crop is centred then)."""
    sys.path.insert(0, CAST)
    from inference.offline_mask import generate_sam2_mask_video
    checkpoint = f'{hf_dir(SAM2[0])}/{SAM2[1]}'
    if not os.path.isfile(checkpoint):
        log(f'SAM 2.1 weights are missing at {checkpoint}; using a centred crop.')
        return None
    try:
        report = generate_sam2_mask_video(input_video=video, output_mask_video=out_path, checkpoint=checkpoint,
                                          model_cfg='configs/sam2.1/sam2.1_hiera_l.yaml', device=device)
        log('Mask area, fraction of frame: ' + json.dumps(report['mask_area_fraction']))
        return out_path
    except Exception as error:
        log(f'SAM 2.1 could not follow a subject ({error}); using a centred crop.')
        return None


def mocap(a):
    import torch
    import yaml
    seed = int(a.get('seed', 42))
    model = a.get('model', 'cast-b')
    if model not in MODELS:
        result({'ok': False, 'error': f"model must be one of {', '.join(MODELS)}, not '{model}'."})
        return
    video = f"{IN}/{a.get('video', 'video.mp4')}"
    rig_path = f"{IN}/{a.get('rig', 'rig.glb')}"
    for path in (video, rig_path):
        if not os.path.isfile(path):
            result({'ok': False, 'error': f'{os.path.basename(path)} is not in the inputs.'})
            return
    hf_cache()
    started = time.time()
    work = '/tmp/work'
    os.makedirs(work, exist_ok=True)
    say('Reading the rig', 0, 100)
    try:
        rig = load_rig(rig_path)
        static_for(rig, f'{work}/static.npy')
    except RigError as error:
        result({'ok': False, 'error': str(error)})
        return
    log(f'Rig: {rig.count} joints, root {rig.names[0]}.')
    sys.path.insert(0, CAST)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = 'cuda:0'
    mask = None
    if str(a.get('mask', 'sam2')) == 'sam2':
        say('Following the person with SAM 2.1', 10, 100)
        mask = mask_video(video, f'{work}/mask.mkv', device)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    checkpoint_name, config_name = MODELS[model]
    checkpoint = f'{hf_dir("CAST-mocap/CAST")}/{checkpoint_name}'
    weights = f'{hf_dir(DINOV3_WEIGHTS[0])}/{DINOV3_WEIGHTS[1]}'
    for path in (checkpoint, weights):
        if not os.path.isfile(path):
            raise RuntimeError(f'Missing model file {path}.')
    config = yaml.safe_load(open(f'{CAST}/configs/experiment/{config_name}'))
    backbone = config['model']['params']['image_backbone_cfg']['params']
    backbone.update(repo=DINOV3, weights=weights, compile_backbone=False, compile_cache_dir=f'{work}/compile')
    config['runtime']['seed'] = seed
    yaml.safe_dump(config, open(f'{work}/config.yaml', 'w'))
    say('Reading the motion from the video', 30, 100)
    from inference.video2motion_unlabeled import run as infer
    infer(Namespace(input_video=video, input_mask_video=mask, center_crop_scale=float(a.get('cropScale', 0.62)), static=f'{work}/static.npy',
                    config=f'{work}/config.yaml', checkpoint=checkpoint, output_dir=f'{work}/out', window_overlap=int(a.get('windowOverlap', 61)),
                    input_stride=1, device=device))
    say('Putting the motion on the rig', 90, 100)
    folder = next((r for r, _, f in os.walk(f'{work}/out') if any(n.endswith('_root_global_rot6d.npy') for n in f)), None)
    if folder is None:
        raise RuntimeError('CAST wrote no motion.')
    stem = os.path.splitext(os.path.basename(video))[0]
    root = np.load(f'{folder}/{stem}_root_global_rot6d.npy')
    nonroot = np.load(f'{folder}/{stem}_nonroot_local_rot6d.npy')
    info = json.load(open(f'{folder}/{stem}_metadata.json'))
    fps = float(info['output_fps'])
    frames = root.shape[0]
    local = rot6d_columns(np.concatenate([root[:, None], nonroot], axis=1).astype(np.float64))
    # the root is a global rotation, the rest are parent-relative: chain them in CAST's frame, then turn the frame back to the rig's
    world = np.zeros_like(local)
    world[:, 0] = local[:, 0]
    for j in range(1, rig.count):
        world[:, j] = world[:, rig.parents[j]] @ local[:, j]
    world = BASIS.T @ world @ BASIS
    quats = node_quats(rig, world)
    write_clip(rig, f'{OUT}/clip.glb', quats, fps)
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves(rig, quats, fps, {'engine': 'cast', 'model': model, 'rootTranslationNote': 'CAST predicts rotations only; the root stays at its rest position'}), file)
    say('Done', 100, 100)
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': int(frames), 'fps': round(fps, 3), 'seconds': round(frames / fps, 3), 'vramPeakMb': round(torch.cuda.max_memory_allocated() / 2 ** 20),
                        'joints': rig.count, 'model': model, 'mask': 'sam2' if mask else 'centre crop', 'runSeconds': round(time.time() - started, 1)}})


if __name__ == '__main__':
    main({'mocap': mocap})
