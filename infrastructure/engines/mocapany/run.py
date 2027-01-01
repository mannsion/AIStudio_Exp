"""Video to motion for a custom rig (research step 13, the second choice): MoCapAnything V2 (phongdaot/MocapAnything, MIT).
The model is told the rig the way its own custom-rig recipe tells it (examples/custom_rig): the rig's rest skeleton as a BVH, a picture of the
character, its joint names embedded with T5, its scale. The recipe gets them from FBX files through Blender; here the GLB is already Y-up with its
front toward +Z, which is the frame that recipe turns its characters into, so they are written straight from it and Blender only draws the picture."""
import json
import os
import pickle
import re
import shutil
import sys
import time

import numpy as np

from engine_job import IN, OUT, hf_cache, hf_dir, log, main, result, run, say
from rigio import RigError, curves, load_rig, node_quats, rot6d_rows, write_clip, write_obj

MOCAP = '/opt/mocapanything'
BLENDER = '/opt/blender/blender'
WEIGHTS = ('kehong/MoCapAnythingV2-weights', 'video2pos2rot_epoch60.pt')
T5 = 'google-t5/t5-base'
RMBG = 'briaai/RMBG-1.4'
SPECIES, SEQUENCE = 'Rig', 'Rig#Rest'
FPS = 30
CHUNK, OVERLAP = 300, 30


def build_zoo(rig, zoo):
    """The files inference reads for a rig, in the layout of preprocess/ (stages 3 to 8): the character, its rest BVH, pose, topology, T5 names, scale."""
    sys.path.insert(0, MOCAP)
    from utils import animation
    from utils import bvh as BVH
    from preprocess.build_species_info import build
    char = f'{zoo}/characters_face_zplus/{SPECIES}'
    os.makedirs(char, exist_ok=True)
    write_obj(rig, char)
    offsets = rig.positions.copy()
    offsets[1:] = rig.positions[1:] - rig.positions[rig.parents[1:]]
    names = []
    for name in rig.names:
        clean = re.sub(r'[\s{}]+', '_', name)
        while clean in names:
            clean += '_'
        names.append(clean)
    count = rig.count
    data = dict(rotations=np.zeros((1, count, 3)), positions=offsets[None].copy(), offsets=offsets, parents=rig.parents, names=names, order='zyx', frametime=1.0 / FPS)
    os.makedirs(f'{zoo}/bvh/{SEQUENCE}', exist_ok=True)
    BVH.save_dict(f'{zoo}/bvh/{SEQUENCE}/y0.bvh', data, fps=FPS)
    shutil.copy(f'{zoo}/bvh/{SEQUENCE}/y0.bvh', f'{char}/{SPECIES}_ffs.bvh')
    anim, _, frametime = BVH.load(f'{zoo}/bvh/{SEQUENCE}/y0.bvh')
    glob = animation.transforms_global(anim)
    before = glob[:, :, :3, 3] / glob[:, :, 3, 3:]
    extent = (rig.vertices.max(axis=0) - rig.vertices.min(axis=0)).max()
    scale = 1.0 / extent
    after = before * scale
    local = animation.transforms_local(anim)[:, :, :3, :3]
    rot6d = local.reshape(local.shape[0], local.shape[1], 9)[:, :, :6].astype(np.float32)
    os.makedirs(f'{zoo}/bvh_pose/{SEQUENCE}', exist_ok=True)
    np.savez_compressed(f'{zoo}/bvh_pose/{SEQUENCE}/y0.npz', position_before=before, position=after, traj_before=before[:, 0], traj=after[:, 0],
                        rot6d=rot6d, frametime=frametime, scale=scale)
    # the model's per-species scale: the farthest a joint stands from the root
    relative = after - after[:, 0:1]
    os.makedirs(f'{zoo}/cache', exist_ok=True)
    with open(f'{zoo}/cache/__mesh2pose1002_species_scale_cache.pkl', 'wb') as file:
        pickle.dump({SPECIES: {'global_scale': float(np.abs(relative).max()), 'bbox_center': np.zeros(3, np.float32)}}, file)
    built = build(zoo, t5_model=hf_dir(T5))
    # one rest frame never moves, so the builder would call every joint static; only the root is (its position relative to itself)
    built[SPECIES]['static_joints'] = [0]
    built[SPECIES]['static_rot_joints'] = []
    np.save(f'{zoo}/species_info_dict.npy', dict(built))
    return {'scale': float(scale), 'globalScale': float(np.abs(relative).max())}


def render_reference(zoo, work):
    """The character's picture (frame 0 of the rest pose, the upstream's own Blender render): EEVEE first, Cycles when the container has no GL."""
    image = f'{zoo}/video_fast_work/jobs/{SEQUENCE}/y0/images/00000.png'
    base = [sys.executable, f'{MOCAP}/preprocess/render_bvh_videos_fast.py', '--zoo-root', zoo, '--character-root', f'{zoo}/characters_face_zplus',
            '--blender', BLENDER, '--scene', f'{MOCAP}/preprocess/blank.blend', '--workers', '1', '--views', 'y0']
    env = {'PYTHONPATH': MOCAP}
    for engine, samples in (('BLENDER_EEVEE_NEXT', '64'), ('CYCLES', '32')):
        shutil.rmtree(f'{zoo}/video_fast_work', ignore_errors=True)
        try:
            run(base + ['--engine', engine, '--eevee-samples', samples], 'Drawing the character', env=env, cwd=work)
        except RuntimeError as error:
            # the video encode after the picture may fail on its own; the picture is what is needed
            if not os.path.isfile(image):
                log(f'{engine} could not draw the character: {error}')
                continue
        if os.path.isfile(image):
            log(f'The character was drawn with {engine}.')
            os.makedirs(f'{zoo}/image/{SEQUENCE}/y0', exist_ok=True)
            shutil.copy(image, f'{zoo}/image/{SEQUENCE}/y0/00000.png')
            return engine
    raise RuntimeError('Blender could not draw the character with EEVEE or Cycles.')


def read_frames(video, first, last, fps_out, folder):
    """Frames first..last-1 of the clip resampled to fps_out, as PNGs in folder (OpenCV, one pass over the source)."""
    import cv2
    capture = cv2.VideoCapture(video)
    source_fps = capture.get(cv2.CAP_PROP_FPS) or fps_out
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = [min(total - 1, int(round(k * source_fps / fps_out))) for k in range(first, last)]
    os.makedirs(folder, exist_ok=True)
    position, frame = -1, None
    for k, source in zip(range(first, last), wanted):
        while position < source:
            ok, got = capture.read()
            if not ok:
                break
            position, frame = position + 1, got
        if frame is None:
            raise RuntimeError('The video has no readable frames.')
        cv2.imwrite(f'{folder}/{k - first:05d}.png', frame)
    capture.release()


def clip_length(video, fps_out):
    import cv2
    capture = cv2.VideoCapture(video)
    source_fps = capture.get(cv2.CAP_PROP_FPS) or fps_out
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if total <= 0:
        raise RuntimeError('The video has no frames.')
    return max(1, int(total / source_fps * fps_out))


def infer(rig, zoo, work, video, seed):
    """The model over the clip in windows of 300 frames (its limit is 301), each overlapping the next by 30 and blended in rotation."""
    import torch
    sys.path.insert(0, MOCAP)
    os.chdir(work)
    import inference.video2pose2rot as V
    from preprocess.briarmbg import BriaRMBG
    from utils.common import extract_and_compare_image_features_with_rmbg, set_seed
    from utils.config_utils import instantiate_from_config, load_yaml_config
    cfg = load_yaml_config(f'{MOCAP}/examples/custom_rig/inference.yaml')
    cfg['runtime']['seed'] = seed
    cfg['weights'].update(video2pose_ckpt_root=hf_dir(WEIGHTS[0]), rmbg_weights_dir=RMBG, ckpt_name=WEIGHTS[1])
    cfg['data'].update(base_dir=zoo, character_dir=f'{zoo}/characters_face_zplus', memory_pkl_path='', bvh_roots=[f'{zoo}/bvh'], image_roots=[f'{work}/frames'],
                       scale_dict_path=f'{zoo}/cache/__mesh2pose1002_species_scale_cache.pkl', wild_flag=True, wild_mode=True)
    cfg['output']['blender_path'] = None
    set_seed(seed)
    device = torch.device('cuda')
    say('Loading the models', 0, 100)
    rmbg = BriaRMBG.from_pretrained(RMBG).to(device).eval()
    pipe = V.DinoPipe(device)
    model = instantiate_from_config(cfg['model']).float().to(device).eval()
    ckpt = torch.load(f"{cfg['weights']['video2pose_ckpt_root']}/{cfg['weights']['ckpt_name']}", map_location=device, weights_only=False)
    state = next((ckpt[k] for k in ('model_state', 'model', 'model_state_dict', 'state_dict') if isinstance(ckpt, dict) and k in ckpt), ckpt)
    model.load_state_dict({(k[7:] if k.startswith('module.') else k): v for k, v in state.items()})
    cfg['data']['retarget']['ref_seq'] = V.derive_wild_ref(f'{SPECIES}#clip', zoo)
    attention = cfg['model']['attention_kwargs']
    total = clip_length(video, FPS)
    starts, s = [], 0
    while True:
        starts.append(s)
        if s + CHUNK >= total:
            break
        s += CHUNK - OVERLAP
    log(f'{total} frames at {FPS} fps in {len(starts)} window(s).')
    count = rig.count
    summed = np.zeros((total, count, 3, 3))
    weight = np.zeros(total)
    for number, first in enumerate(starts):
        last = min(total, first + CHUNK)
        say('Reading the motion', number, len(starts))
        folder = f'{work}/frames/w{number}'
        read_frames(video, first, last, FPS, folder)
        embeds = extract_and_compare_image_features_with_rmbg(image_folder=folder, pipe=pipe, rmbg_net=rmbg)
        shutil.rmtree(folder, ignore_errors=True)
        if len(embeds) != last - first:
            raise RuntimeError(f'Only {len(embeds)} of {last - first} frames could be read for the person (background removal failed on the rest).')
        batch = V.build_inference_batch(cfg=cfg, image_embed_np=embeds)
        with torch.no_grad():
            out = model(batch, attention_kwargs=attention)
        rot = out['pred_rot6d'].squeeze(0)[:, :count].float().cpu().numpy().astype(np.float64)
        w = np.ones(last - first)
        if number > 0:
            w[:OVERLAP] = np.linspace(0, 1, OVERLAP + 2)[1:-1]
        if last < total:
            w[-OVERLAP:] = np.minimum(w[-OVERLAP:], np.linspace(1, 0, OVERLAP + 2)[1:-1])
        summed[first:last] += rot6d_rows(rot) * w[:, None, None, None]
        weight[first:last] += w
    u, _, vt = np.linalg.svd(summed / weight[:, None, None, None])
    local = u @ vt
    flip = np.linalg.det(local) < 0
    if flip.any():
        u[flip, ..., -1] *= -1
        local = u @ vt
    return local, total, float(torch.cuda.max_memory_allocated() / 2 ** 20)


def mocap(a):
    seed = int(a.get('seed', 42))
    video = f"{IN}/{a.get('video', 'video.mp4')}"
    rig_path = f"{IN}/{a.get('rig', 'rig.glb')}"
    for path in (video, rig_path):
        if not os.path.isfile(path):
            result({'ok': False, 'error': f'{os.path.basename(path)} is not in the inputs.'})
            return
    hf_cache()
    started = time.time()
    work = '/tmp/work'
    zoo = f'{work}/zoo'
    os.makedirs(work, exist_ok=True)
    say('Reading the rig', 0, 100)
    try:
        rig = load_rig(rig_path)
    except RigError as error:
        result({'ok': False, 'error': str(error)})
        return
    log(f'Rig: {rig.count} joints, root {rig.names[0]}.')
    say('Describing the rig to the model', 5, 100)
    scales = build_zoo(rig, zoo)
    say('Drawing the character', 15, 100)
    engine = render_reference(zoo, work)
    say('Embedding the character', 30, 100)
    run([sys.executable, f'{MOCAP}/preprocess/preprocess_image_only.py', '--dataset_root', zoo], 'Embedding the character', env={'PYTHONPATH': MOCAP}, cwd=work)
    if not os.path.isfile(f'{zoo}/npz_train_image_only/{SEQUENCE}/y0.npz'):
        raise RuntimeError('The character picture could not be embedded.')
    local, frames, vram = infer(rig, zoo, work, video, int(a.get('seed', 42)))
    say('Putting the motion on the rig', 95, 100)
    # BVH rotations are deltas in the shared world frame (rest = identity, axes = world): chain them, then lay them over each bone's rest orientation
    world = np.zeros_like(local)
    world[:, 0] = local[:, 0]
    for j in range(1, rig.count):
        world[:, j] = world[:, rig.parents[j]] @ local[:, j]
    world = world @ rig.rest_world_rot[None]
    quats = node_quats(rig, world)
    write_clip(rig, f'{OUT}/clip.glb', quats, FPS)
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump(curves(rig, quats, FPS, {'engine': 'mocapany', 'rootTranslationNote': 'MoCapAnything predicts the pose relative to the root; the root stays at its rest position'}), file)
    say('Done', 100, 100)
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': int(frames), 'fps': FPS, 'seconds': round(frames / FPS, 3), 'vramPeakMb': round(vram), 'joints': rig.count,
                        'referenceRender': engine, 'runSeconds': round(time.time() - started, 1), **scales}})


if __name__ == '__main__':
    main({'mocap': mocap})
