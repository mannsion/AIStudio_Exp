"""Gaussians (research step: 4D): one video to moving Gaussians with 4DAnyone Turbo and FreeTimeGS, through the OpsiClear fork.
Six camera videos are generated from the clip (SAM 3D Body pose, BiRefNet masks, Wan2.2 TI2V-5B + 4DAnyone + Turbo), then a 4D
Gaussian scene is trained on them. The scene is kept as the trainer's animated .ftgs.ply."""
import json
import os
import shutil
import threading
import time

from engine_job import HF_ROOT, IN, OUT, args, log, main, result, run, say

PY = '/opt/fourd/.venv/bin/python'
CLI = '/engine/fd_cli.py'
MODELS = '/tmp/fd-models'
DATA = '/tmp/fd-data'
FOLDER = lambda repo: f"{HF_ROOT}/{repo.replace('/', '--')}"

# Where the fork looks (model_dir) -> where Weightroom keeps it.
FOURDANYONE = FOLDER('AntResearch/4DAnyone')
FILES = {
    '4danyone/model.safetensors': f'{FOURDANYONE}/4danyone/model.safetensors',
    '4danyone/Wan2.2_VAE.pth': f'{FOURDANYONE}/4danyone/Wan2.2_VAE.pth',
    '4danyone/prompt_context.safetensors': f'{FOURDANYONE}/4danyone/prompt_context.safetensors',
    '4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors': f'{FOURDANYONE}/4danyone/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors',
    **{f'birefnet/{name}': f"{FOLDER('ZhengPeng7/BiRefNet')}/{name}" for name in ('BiRefNet_config.py', 'birefnet.py', 'config.json', 'model.safetensors')},
    **{f'sam3d-body/{name}': f"{FOLDER('nvidia/GEM-X')}/{name}" for name in ('mhr_model.pt', 'sam3d_body.ckpt', 'model_config.yaml', 'onnx/sam3db_backbone.onnx', 'onnx/sam3db_backbone.onnx.data')},
}


def model_view():
    """The fork's model folder, laid out from the read-only model view with links."""
    missing = [source for source in FILES.values() if not os.path.isfile(source)]
    if missing:
        return 'Missing weights: ' + ', '.join(sorted(m.replace(HF_ROOT + '/', '') for m in missing)) + '. Download them in the Weightroom.'
    for target, source in FILES.items():
        path = f'{MODELS}/{target}'
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.lexists(path):
            os.symlink(source, path)
    link = f'{MODELS}/sam3d-body/source'
    if not os.path.lexists(link):
        os.symlink('/opt/sam3d-body', link)
    return None


def ply_count(path):
    with open(path, 'rb') as file:
        for line in file:
            if line.startswith(b'element vertex'):
                return int(line.split()[2])
            if line.startswith(b'end_header'):
                break
    return None


def watch(clip, stop, steps):
    """Progress from the trainer's status file, and one picture of a generated view as soon as it exists."""
    status = f'{clip}/training/status.json'
    video = f'{clip}/videos/dense/00.mp4'
    shown = False
    while not stop.wait(2):
        if not shown and os.path.isfile(video):
            try:
                import cv2
                capture = cv2.VideoCapture(video)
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
        result({'ok': False, 'error': f"The input video {os.path.basename(video)} is missing: give the clip as {a.get('video', 'video.mp4')} (121 frames or more, one person, a still camera)."})
        return
    problem = model_view()
    if problem:
        result({'ok': False, 'error': problem})
        return
    seed = int(a.get('seed', 42))
    turbo = bool(a.get('turbo', True))
    views = int(a.get('views', 6))
    steps = int(a.get('steps', 30000))
    if os.path.isdir('/opt/torch_ext') and not os.path.isdir('/tmp/torch_ext'):
        shutil.copytree('/opt/torch_ext', '/tmp/torch_ext')
    os.makedirs(DATA, exist_ok=True)
    ply = f'{OUT}/gaussians.ftgs.ply'
    command = [PY, CLI, f'--video_path={video}', f'--views_per_layer={views}', f'--data_dir={DATA}', f'--model_dir={MODELS}',
               f'--seed={seed}', f'--turbo={turbo}', '--motion_backend=cuda-ort', '--gpu_ids=[0]', f'--start_time={float(a.get("startTime", 0))}',
               '--train_4dgs=True', f'--training_steps={steps}']
    clip = f'{DATA}/fdanyone/{os.path.splitext(os.path.basename(video))[0]}'
    stop = threading.Event()
    threading.Thread(target=watch, args=(clip, stop, steps), daemon=True).start()
    started = time.monotonic()
    env = {'FD_PLY_OUT': ply, 'TORCH_EXTENSIONS_DIR': '/tmp/torch_ext', 'PYTHONUNBUFFERED': '1'}
    try:
        run(command, 'Generating the camera views (4DAnyone Turbo)', env=env)
    finally:
        stop.set()
    if not os.path.isfile(ply):
        raise RuntimeError('The trainer finished without a Gaussian file; see log.txt.')
    seconds = round(time.monotonic() - started, 1)
    metadata = json.load(open(f'{clip}/metadata.json'))
    generation = metadata.get('generation', {})
    status = json.load(open(f'{clip}/training/status.json'))
    files = {'gaussians': 'gaussians.ftgs.ply'}
    normalization = f'{clip}/training/normalization.json'
    if os.path.isfile(normalization):
        shutil.copyfile(normalization, f'{OUT}/normalization.json')
        files['normalization'] = 'normalization.json'
    if os.path.isfile(f'{OUT}/view.jpg'):
        files['preview'] = 'view.jpg'
    result({'files': files, 'metrics': {
        'frames': metadata.get('output', {}).get('frames_per_video', 121),
        'gaussians': ply_count(ply),
        'seconds': seconds,
        'generationSeconds': round(generation.get('total_elapsed_seconds', 0), 1),
        'trainingSeconds': round(status.get('elapsed_seconds', 0), 1),
        'vramPeakGB': round(generation.get('peak_vram_process_bytes', 0) / 2**30, 2),
        'views': views, 'steps': steps, 'turbo': turbo, 'seed': seed,
    }})


if __name__ == '__main__':
    main({'gaussians': gaussians})
