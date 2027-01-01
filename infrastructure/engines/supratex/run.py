"""Texture (research step 10 A/B, for lettering and logos): SUPRA-Tex on the job's own mesh. The upstream's texturing.py wants a mesh, a camera, the
square condition picture and Qwen's albedo/MRA maps, so this runs its pieces in its order: foreground crop, MoGe-2 field of view, Qwen-Image 2.1
material maps, then completion with --refine (the observed picture written into the atlas, which keeps small print legible).
The upstream rebuilds vertices, faces and UVs on export: the result is a new UV layout over the same shape, brought back into the input's coordinates."""
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import time

from engine_job import IN, OUT, copy, hf_cache, hf_dir, main, result, say

ROOT = '/opt/supratex'
WORK = '/tmp/supratex'
RESOLUTION = 1024


def vram_sampler():
    """Peak memory used on the card, sampled from the driver: Qwen runs in a child process, so torch's own counter cannot see it."""
    state = {'peak': 0, 'stop': False}

    def loop():
        while not state['stop']:
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
                state['peak'] = max(state['peak'], max(int(x) for x in out.split()))
            except Exception:
                pass
            time.sleep(1)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return state


def fit_camera(vertices, fov, box):
    """Puts the mesh in the canonical cube (camera on +Z, Y up, inside [-0.5, 0.5]) and finds the camera distance and the shift that make its
    silhouette fill the condition picture the way the foreground does. `box` is the foreground's (left, right, top, bottom) in 0..1."""
    import numpy as np
    low, high = vertices.min(0), vertices.max(0)
    centre = (low + high) / 2
    scale = 0.98 / float((high - low).max())
    canon = (vertices - centre) * scale
    focal = 0.5 / math.tan(fov / 2)
    want_w, want_h = box[1] - box[0], box[3] - box[2]
    want_cx, want_cy = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    sample = canon[:: max(1, len(canon) // 200000)]
    room = 0.5 - np.abs(canon).max(0)
    shift = np.zeros(3)

    def silhouette(distance):
        points = sample + shift
        depth = distance - points[:, 2]
        u = points[:, 0] / depth * focal + 0.5
        v = -points[:, 1] / depth * focal + 0.5
        return u.min(), u.max(), v.min(), v.max()

    def closest():
        top = float((sample[:, 2] + shift[2]).max())
        errors = []
        for distance in np.linspace(top + 0.05, top + 25, 2500):
            u0, u1, v0, v1 = silhouette(distance)
            errors.append((abs((u1 - u0) - want_w) + abs((v1 - v0) - want_h), float(distance)))
        return min(errors)[1]

    for _ in range(3):
        distance = closest()
        u0, u1, v0, v1 = silhouette(distance)
        depth = distance - float(sample[:, 2].mean())
        shift[0] = np.clip(shift[0] + (want_cx - (u0 + u1) / 2) * depth / focal, -room[0], room[0])
        shift[1] = np.clip(shift[1] - (want_cy - (v0 + v1) / 2) * depth / focal, -room[1], room[1])
    return canon + shift, centre, scale, shift, closest()


def wrap_glb(source, target, centre, scale, shift):
    """Writes the GLB again with one parent node that carries the textured mesh from the cube back to the input's coordinates
    (p_in = q / scale + (centre - shift / scale)); the buffers and textures are copied untouched."""
    data = open(source, 'rb').read()
    magic, version, _ = struct.unpack('<III', data[:12])
    if magic != 0x46546C67:
        raise RuntimeError('SUPRA-Tex wrote a file that is not a GLB')
    length, kind = struct.unpack('<II', data[12:20])
    document = json.loads(data[20:20 + length])
    rest = data[20 + length:]
    scene = document['scenes'][document.get('scene', 0)]
    nodes = document.setdefault('nodes', [])
    nodes.append({'name': 'input_space', 'children': list(scene['nodes']), 'scale': [1 / scale] * 3,
                  'translation': [float(centre[i] - shift[i] / scale) for i in range(3)]})
    scene['nodes'] = [len(nodes) - 1]
    payload = json.dumps(document, separators=(',', ':')).encode()
    payload += b' ' * (-len(payload) % 4)
    body = struct.pack('<II', len(payload), kind) + payload + rest
    open(target, 'wb').write(struct.pack('<III', magic, version, 12 + len(body)) + body)


def texture(a):
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    hf_cache()
    os.environ.setdefault('FLEX_GEMM_AUTOTUNE_CACHE_PATH', '/tmp/flex_gemm/autotune_cache.json')
    os.makedirs('/tmp/flex_gemm', exist_ok=True)
    if not os.path.exists('/tmp/flex_gemm/autotune_cache.json') and os.path.exists('/opt/flex_gemm/autotune_cache.json'):
        copy('/opt/flex_gemm/autotune_cache.json', '/tmp/flex_gemm/autotune_cache.json')
    seed = int(a.get('seed', 42))
    reference = f"{IN}/{a.get('reference', 'reference.png')}"
    mesh_path = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    with Image.open(reference) as image:
        has_alpha = 'A' in image.getbands() and image.getchannel('A').getextrema()[0] < 255
    if not has_alpha:
        return result({'ok': False, 'error': 'reference.png needs a transparent background (RGBA). Cut the hero picture out first; SUPRA-Tex reads only pixels with alpha 254 or more.'})
    peak = vram_sampler()
    started = time.time()
    shutil.rmtree(WORK, ignore_errors=True)
    case = f'{WORK}/case'
    os.makedirs(case)

    say('Preparing the picture', 0, 5)
    from supratex.frontend.preprocess import prepare_image
    rgba, rgb, _ = prepare_image(reference, output_dir=case, use_input_alpha=True)
    alpha = np.asarray(Image.open(rgba).convert('RGBA'))[..., 3]
    ys, xs = np.nonzero(alpha > 204)
    size = alpha.shape[0]
    box = (xs.min() / size, (xs.max() + 1) / size, ys.min() / size, (ys.max() + 1) / size)

    say('Finding the picture\'s field of view', 1, 5)
    from supratex.frontend.camera import estimate
    if a.get('fovDegrees'):
        fov = math.radians(float(a['fovDegrees']))
        camera = {'camera_estimator': 'fixed'}
    else:
        camera = estimate(rgb, f"{hf_dir('Ruicheng/moge-2-vitl-normal')}/model.pt", 'moge.model.v2', 9, 'cuda')
        fov = camera['camera_angle_x']
    torch.cuda.empty_cache()

    say('Placing the mesh in the camera', 2, 5)
    loaded = trimesh.load(mesh_path, force='mesh', process=False)
    canon, centre, scale, shift, distance = fit_camera(np.asarray(loaded.vertices, dtype=np.float64), fov, box)
    torch.save({'verts': torch.from_numpy(canon).float(), 'faces': torch.from_numpy(np.asarray(loaded.faces)).long()}, f'{case}/geometry.pt')
    json.dump({'camera_angle_x': float(fov), 'distance': float(distance), 'mesh_scale': 1.0}, open(f'{case}/camera.json', 'w'))

    from supratex.inference.runtime import configure_inference_runtime
    runtime = configure_inference_runtime(attention='auto', low_vram=None, material_backend='qwen-image')

    say('Predicting the material maps', 3, 5)
    from supratex.frontend.qwen_image import run as qwen
    material = hf_dir('supra3d/supra-tex') + '/material'
    albedo, mra = qwen(f'{ROOT}/deployment/runtime/qwen', hf_dir('Qwen/Qwen-Image-2.1'), material, rgba, f'{WORK}/material', local_files_only=True)
    copy(str(albedo), f'{case}/albedo.png')
    copy(str(mra), f'{case}/mra.png')
    torch.cuda.empty_cache()

    say('Completing the textures', 4, 5)
    from supratex.weights import resolve_completion_artifacts
    config, checkpoint, encoders = resolve_completion_artifacts(hf_dir('supra3d/supra-tex') + '/completion', trellis_root=hf_dir('microsoft/TRELLIS.2-4B'))
    from supratex.inference import run_completion
    refine = bool(a.get('refine', True))
    run_completion(input_dir=case, output=f'{WORK}/textured.glb', model_config=config, checkpoint=checkpoint, trellis_root=encoders, seed=seed,
                   texture_size=int(a.get('textureSize', 4096)), decimation_target=int(a.get('decimationTarget', 500000)), texture_format='png',
                   gutter=bool(a.get('gutter', False)), remove_floaters=bool(a.get('removeFloaters', False)),
                   **({'refine': True, 'work_dir': f'{WORK}/refine'} if refine else {}))

    say('Writing the results', 5, 5)
    wrap_glb(f'{WORK}/textured.glb', f'{OUT}/mesh.glb', centre, scale, shift)
    files = {'mesh': 'mesh.glb'}
    scene = trimesh.load(f'{WORK}/textured.glb', force='scene', process=False)
    faces = 0
    for geometry in scene.geometry.values():
        faces += len(geometry.faces)
        material_ = getattr(geometry.visual, 'material', None)
        for role, attribute in (('albedo', 'baseColorTexture'), ('metallicRoughness', 'metallicRoughnessTexture'), ('normal', 'normalTexture')):
            texture_ = getattr(material_, attribute, None)
            if texture_ is not None and role not in files:
                texture_.save(f'{OUT}/{role}.png')
                files[role] = f'{role}.png'
    peak['stop'] = True
    metrics = {'seconds': round(time.time() - started, 1), 'vramPeakGB': round(peak['peak'] / 1024, 2), 'faces': faces, 'seed': seed, 'refine': refine,
               'fovDegrees': round(math.degrees(fov), 1), 'cameraDistance': round(distance, 3), 'attention': runtime['attention'], 'lowVram': runtime['low_vram']}
    receipt = f'{WORK}/refine/receipt.json'
    if os.path.exists(receipt):
        metrics['refineResult'] = json.load(open(receipt)).get('refine', '')
    result({'files': files, 'metrics': metrics})


if __name__ == '__main__':
    main({'texture': texture})
