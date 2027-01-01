"""Gaussians (research step: 4D, the runner-up): one video to moving Gaussians the way Reshoot 4D's Capture node makes them. The clip is cut to 121 frames at 25 fps, GVHMR reads
the SMPL-X pose, 4DAnyone Turbo draws the views around the person (24, or 48 on three rings), the pack's adapter lays the SMPL-X body under them and FreeTimeGS trains the animated
Gaussians from that body. The scene is kept as the trainer's animated .ftgs.ply, as the fourd engine keeps it. The pack's source-camera solve, setting registration, camera editor
and the reshoot itself are not run."""
import glob
import json
import os
import shutil
import subprocess
import threading
import time

from engine_job import HF_ROOT, IN, OUT, args, log, main, result, run, say

RS = '/opt/rs'
GEN_PY = f'{RS}/repo/.venv/bin/python'
UP_PY = f'{RS}/upstream/.venv/bin/python'
WORK = '/tmp/rs'
MODELS = f'{WORK}/models'
FOLDER = lambda repo: f"{HF_ROOT}/{repo.replace('/', '--')}"

# 4DAnyone's model folder -> where Weightroom keeps it
FOURDANYONE = FOLDER('AntResearch/4DAnyone')
FILES = {
    '4danyone/model.safetensors': f'{FOURDANYONE}/4danyone/model.safetensors',
    '4danyone/Wan2.2_VAE.pth': f'{FOURDANYONE}/4danyone/Wan2.2_VAE.pth',
    '4danyone/prompt_context.safetensors': f'{FOURDANYONE}/4danyone/prompt_context.safetensors',
    '4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors': f'{FOURDANYONE}/4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors',
    '4danyone/smplx_to_goliath70.pt': f'{FOURDANYONE}/4danyone/smplx_to_goliath70.pt',
    'gvhmr/gvhmr_siga24_release.ckpt': f'{FOURDANYONE}/gvhmr/gvhmr_siga24_release.ckpt',
    'gvhmr/epoch=10-step=25000.ckpt': f'{FOURDANYONE}/gvhmr/epoch=10-step=25000.ckpt',
    'gvhmr/vitpose-h-multi-coco.pth': f'{FOURDANYONE}/gvhmr/vitpose-h-multi-coco.pth',
    'gvhmr/yolov8x.pt': f'{FOURDANYONE}/gvhmr/yolov8x.pt',
    'perceptual/imagenet-vgg-verydeep-19-conv.safetensors': f'{FOURDANYONE}/perceptual/imagenet-vgg-verydeep-19-conv.safetensors',
    'body_models/smplx/SMPLX_NEUTRAL.npz': f"{FOLDER('artabatest/smplx_modelv2')}/smplx/SMPLX_NEUTRAL.npz",
    **{f'birefnet/{name}': f"{FOLDER('ZhengPeng7/BiRefNet')}/{name}" for name in ('BiRefNet_config.py', 'birefnet.py', 'config.json', 'model.safetensors')},
}


def model_view():
    missing = [source for source in FILES.values() if not os.path.isfile(source)]
    if missing:
        return 'Missing weights: ' + ', '.join(sorted(m.replace(HF_ROOT + '/', '') for m in missing)) + '. Download them in the Weightroom.'
    for target, source in FILES.items():
        path = f'{MODELS}/{target}'
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.lexists(path):
            os.symlink(source, path)
    return None


def upstream_root():
    """The folder upstream's scripts expect (`models/` and `third_party/GVHMR` beside the code): the code is linked from the image, the models are the view above, and GVHMR is a
    copy, because 4DAnyone lays its checkpoint links inside it."""
    root = f'{WORK}/up'
    os.makedirs(f'{root}/third_party', exist_ok=True)
    for name in os.listdir(f'{RS}/upstream'):
        if name in ('models', 'third_party', '.venv') or os.path.lexists(f'{root}/{name}'):
            continue
        os.symlink(f'{RS}/upstream/{name}', f'{root}/{name}')
    if not os.path.lexists(f'{root}/models'):
        os.symlink(MODELS, f'{root}/models')
    if not os.path.exists(f'{root}/third_party/GVHMR'):
        shutil.copytree(f'{RS}/upstream/third_party/GVHMR', f'{root}/third_party/GVHMR', symlinks=True)
    return root


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate:format=duration', '-of', 'json', path], capture_output=True, text=True)
    value = json.loads(out.stdout or '{}')
    num, den = (value.get('streams') or [{}])[0].get('r_frame_rate', '25/1').split('/')
    return float(value.get('format', {}).get('duration', 0) or 0), float(num) / float(den or 1)


def clip_121(video, start, end, target):
    """The pack's cut: 121 frames spread over the trimmed clip, scaled to 1280 high, re-clocked to 25 fps for 4DAnyone. Too few source frames are motion-interpolated, not repeated.
    (The pack also crops letterbox bars it detects; that step is not run here.)"""
    total, fps = probe(video)
    end = min(end if end > start else start + 121 / 25, total) if total else (end if end > start else start + 121 / 25)
    seconds = end - start
    if seconds < 0.5:
        raise ValueError(f'The trimmed clip is {seconds:.2f} s (the video is {total:.2f} s long): give a start and end at least 0.5 s apart.')
    rate = 121 / seconds
    pick = f'fps={rate:.6f}' if seconds * fps >= 121 else f'minterpolate=fps={rate:.6f}:mi_mode=mci:mc_mode=aobmc:vsbmc=1'
    run(['ffmpeg', '-v', 'error', '-y', '-ss', str(start), '-t', f'{seconds + 2 / rate:.4f}', '-i', video, '-frames:v', '121', '-vf', f'scale=-2:1280:flags=lanczos,{pick},tpad=stop_mode=clone:stop=3,setpts=N/25/TB',
         '-r', '25', '-an', '-c:v', 'libx264', '-crf', '14', '-pix_fmt', 'yuv420p', target], 'Cutting the clip to 121 frames')
    frames = int(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', target], capture_output=True, text=True).stdout.strip() or 0)
    if frames < 121:
        raise ValueError(f'Only {frames} of the 121 frames came out of {video} between {start:.2f} and {end:.2f} s.')
    return seconds


def watch(folder, stop, steps):
    """Progress from the trainer's status file, and one picture of a generated view as soon as it exists."""
    status = f'{folder}/status.json'
    shown = False
    while not stop.wait(2):
        if not shown:
            videos = sorted(glob.glob(f'{WORK}/up_result/**/videos/*.mp4', recursive=True))
            if videos:
                try:
                    import cv2
                    capture = cv2.VideoCapture(videos[0])
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 60)
                    ok, frame = capture.read()
                    capture.release()
                    if ok:
                        cv2.imwrite(f'{OUT}/view.jpg', frame)
                        say(preview=f'{OUT}/view.jpg')
                    shown = True
                except Exception:
                    shown = True
        try:
            value = json.load(open(status))
        except (OSError, ValueError):
            continue
        if value.get('stage') == 'preparing training views' and value.get('total_views'):
            say('Preparing the training views', value.get('prepared_views', 0), value['total_views'])
        elif value.get('stage') == 'training':
            say('Training the Gaussians', value.get('step', 0), steps)
        elif value.get('stage') == 'packaging 4D scene':
            say('Saving the Gaussians', steps, steps)


def gaussians(a):
    video = f"{IN}/{a.get('video', 'video.mp4')}"
    if not os.path.isfile(video):
        return result({'ok': False, 'error': f"The input video {os.path.basename(video)} is missing: give the clip as {a.get('video', 'video.mp4')} (one person, a still or slowly moving camera)."})
    problem = model_view()
    if problem:
        return result({'ok': False, 'error': problem})
    views = int(a.get('views', 24))
    if views not in (24, 48):
        return result({'ok': False, 'error': 'views is 24 (one ring) or 48 (three rings, cleaner from high angles).'})
    steps = int(a.get('steps', 15000))
    seed = int(a.get('seed', 42))
    subject = a.get('subject', 'largest')
    if subject not in ('largest', 'left', 'right'):
        return result({'ok': False, 'error': "subject is 'largest', 'left' or 'right'."})
    if os.path.isdir('/opt/torch_ext') and not os.path.isdir('/tmp/torch_ext'):
        shutil.copytree('/opt/torch_ext', '/tmp/torch_ext')
    os.makedirs(WORK, exist_ok=True)
    started = time.monotonic()
    root = upstream_root()
    source = f'{WORK}/source_121.mp4'
    seconds = clip_121(video, float(a.get('startTime', 0)), float(a.get('endTime', 0)), source)

    env = {'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1', 'SAM3DBX_ROOT': WORK}
    if subject != 'largest':
        env['SAM3DBX_SUBJECT'] = subject  # patches/upstream_subject_pick.patch
    rings = ['--views_per_layer=24'] if views == 24 else ['--views_per_layer=16', '--layer_pitches=[-10,15,35]']
    run([UP_PY, 'inference.py', f'--video_path={source}', f'--output_dir={WORK}/up_result', *rings, f'--model_dir={MODELS}', f'--gvhmr_root={root}/third_party/GVHMR', '--gpu_ids=[0]', f'--seed={seed}'],
        'Generating the views (4DAnyone Turbo)', env=env, cwd=root)
    found = next((os.path.dirname(p) for p in glob.glob(f'{WORK}/up_result/**/cameras.json', recursive=True)), None)
    if found is None:
        raise RuntimeError('4DAnyone finished without a cameras.json.')
    adapt = f'{WORK}/adapt'
    say('Laying the SMPL-X body under the views', 0, 1)
    run([UP_PY, f'{RS}/pack/upstream_adapter.py', f'--upstream_result={found}', f'--dest={adapt}', f'--upstream_root={root}'], env=env, cwd=root)

    ply = f'{OUT}/gaussians.ftgs.ply'
    train = f'{WORK}/train'
    stop = threading.Event()
    threading.Thread(target=watch, args=(train, stop, steps), daemon=True).start()
    try:
        run([GEN_PY, '/engine/train_cli.py', adapt, train, MODELS, str(steps), str(int(a.get('samples', 32768)))], 'Training the Gaussians',
            env={**env, 'RS_PLY_OUT': ply, 'TORCH_EXTENSIONS_DIR': '/tmp/torch_ext'}, cwd=f'{RS}/repo')
    finally:
        stop.set()
    if not os.path.isfile(ply):
        raise RuntimeError('The trainer finished without a Gaussian file; see log.txt.')
    status = json.load(open(f'{train}/status.json'))
    metadata = json.load(open(f'{found}/metadata.json'))
    generation = metadata.get('generation', {})
    files = {'gaussians': 'gaussians.ftgs.ply'}
    normalization = f'{train}/normalization.json'
    if os.path.isfile(normalization):
        shutil.copyfile(normalization, f'{OUT}/normalization.json')
        files['normalization'] = 'normalization.json'
    if os.path.isfile(f'{OUT}/view.jpg'):
        files['preview'] = 'view.jpg'
    count = None
    with open(ply, 'rb') as file:
        for line in file:
            if line.startswith(b'element vertex'):
                count = int(line.split()[2])
            if line.startswith(b'end_header'):
                break
    result({'files': files, 'metrics': {
        'frames': metadata.get('output', {}).get('frames_per_video', 121), 'gaussians': count, 'seconds': round(time.monotonic() - started, 1), 'clipSeconds': round(seconds, 2),
        'generationSeconds': round(generation.get('total_elapsed_seconds', 0), 1), 'trainingSeconds': round(status.get('elapsed_seconds', 0), 1),
        'vramPeakGB': round(generation.get('peak_vram_process_bytes', 0) / 2**30, 2), 'views': views, 'steps': steps, 'seed': seed, 'subject': subject,
    }})


if __name__ == '__main__':
    main({'gaussians': gaussians})
