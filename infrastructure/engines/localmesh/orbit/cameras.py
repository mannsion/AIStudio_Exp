"""Estimate cameras for a generated orbit; image time is never used as an angle."""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from engine_job import IN, OUT, hf_dir, result, say

REPO = 'Qtn-Cls/LocalMeshEngine'


def candidates(images, count=16):
    """Choose visually diverse, sharp frames before camera inference, without assuming orbit timing."""
    descriptors, sharpness = [], []
    for image in images:
        rgb = np.asarray(image.convert('RGB').resize((96, 96), Image.Resampling.LANCZOS))
        gray = rgb.astype(np.float32).mean(axis=2)
        laplace = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
        sharpness.append(float(laplace.var()))
        descriptors.append((rgb.astype(np.float32) / 255).reshape(-1))
    descriptors = np.stack(descriptors)
    # The anchor is the concept's first frame. Subsequent frames maximize their
    # minimum appearance distance; sharpness breaks near-ties only.
    chosen = [0]
    distances = np.full(len(images), np.inf)
    while len(chosen) < min(count, len(images)):
        distance = np.mean((descriptors - descriptors[chosen[-1]]) ** 2, axis=1)
        distances = np.minimum(distances, distance)
        distances[chosen] = -1
        best = max(distances)
        near = np.flatnonzero(distances >= best * 0.98)
        chosen.append(int(max(near, key=lambda i: sharpness[i])))
    return chosen, sharpness


def sheet(images, chosen):
    width, height, columns = 192, 216, 8
    canvas = Image.new('RGB', (width * columns, height * math.ceil(len(images) / columns)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, image in enumerate(images):
        x, y = (i % columns) * width, (i // columns) * height
        canvas.paste(ImageOps.contain(image.convert('RGB'), (width, width), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 4, y + 194), f'{i:03d}' + ('  candidate' if i in chosen else ''), fill='black')
    canvas.save(f'{OUT}/sheet.jpg', quality=95)


def infer(images):
    import torch
    from localmesh_engine import config
    from localmesh_engine.multivue import cotes

    directory = cotes.dossier(config)
    for path in (directory / 'source' / 'src', directory / 'deps'):
        sys.path.insert(0, str(path))
    from depth_anything_3.utils.io.input_processor import InputProcessor

    inputs, _, _ = InputProcessor()(images, process_res=504, process_res_method='upper_bound_resize', num_workers=1, sequential=True)
    if inputs.ndim == 4:
        inputs = inputs[None]
    if inputs.ndim != 5 or inputs.shape[1] != len(images):
        raise RuntimeError(f'DA3 returned unexpected image tensor {tuple(inputs.shape)}')
    model = cotes._charger(config)
    inputs = inputs.cuda()
    def clone(value):
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, dict):
            return type(value)({key: clone(item) for key, item in value.items()})
        if isinstance(value, list):
            return [clone(item) for item in value]
        if isinstance(value, tuple):
            return tuple(clone(item) for item in value)
        return value
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        features, _ = model.backbone(inputs, cam_token=None, export_feat_layers=[], ref_view_strategy='first')
        h, w = inputs.shape[-2:]
        with torch.autocast('cuda', enabled=False):
            common = model._process_depth_head(features, h, w)
            cpu_state, gpu_state = torch.get_rng_state(), torch.cuda.get_rng_state(inputs.device)
            camera = model._process_camera_estimation(features, h, w, clone(common))
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(gpu_state, inputs.device)
            ray = model._process_ray_pose_estimation(clone(common), h, w)
    def array(output, name):
        value = output.get(name)
        return None if value is None else value.detach().float().cpu().numpy()[0].tolist()
    def tensor(name):
        value = common.get(name)
        return None if value is None else value.detach().float().cpu().numpy()[0]
    return array(camera, 'extrinsics'), array(camera, 'intrinsics'), array(ray, 'extrinsics'), [int(w), int(h)], tensor('depth'), tensor('depth_conf')


def estimate(args):
    paths = sorted(os.path.join(IN, 'frames', name) for name in os.listdir(os.path.join(IN, 'frames')) if name.endswith('.png'))
    if len(paths) < 4:
        raise ValueError('At least four decoded orbit frames are required.')
    images = [Image.open(path).convert('RGB') for path in paths]
    count = int(args.get('candidates', 16))
    if count < 4 or count > len(images):
        raise ValueError(f'Camera candidates must be between 4 and {len(images)}.')
    indices, sharpness = candidates(images, count)
    sheet(images, indices)
    say(preview=f'{OUT}/sheet.jpg')
    say('Estimating orbit cameras', 0, len(indices))
    try:
        extrinsics, intrinsics, ray_extrinsics, processed_size, depth, depth_conf = infer([images[i] for i in indices])
    except Exception as error:
        result({'files': {'sheet': 'sheet.jpg'}, 'metrics': {'cameraCalibration': 'failed', 'cameraError': str(error), 'reconstructionReady': False, 'candidateFrames': indices}})
        return
    if extrinsics is None or intrinsics is None or len(extrinsics) != len(indices) or len(intrinsics) != len(indices):
        raise RuntimeError('DA3 did not return a camera and intrinsics for each selected frame.')
    values = np.asarray(extrinsics, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(np.asarray(intrinsics)).all():
        raise RuntimeError('DA3 returned non-finite camera values.')
    homogeneous = np.tile(np.eye(4), (len(indices), 1, 1))
    homogeneous[:, :3, :] = values[:, :3, :]
    camera_to_world = np.linalg.inv(homogeneous)
    intrinsics_array = np.asarray(intrinsics, dtype=np.float64)
    focal_x = intrinsics_array[:, 0, 0]
    if np.any(focal_x <= 0):
        raise RuntimeError('DA3 returned non-positive focal length.')
    fov = 2 * np.arctan(processed_size[0] / (2 * focal_x))
    principal_offset = np.sqrt(((intrinsics_array[:, 0, 2] / processed_size[0]) - .5) ** 2 + ((intrinsics_array[:, 1, 2] / processed_size[1]) - .5) ** 2)
    # Preserve the estimator's own common coordinate system and transformed
    # image size. No timestamp-based angle or unmeasured confidence is added.
    # Relative rotation is gauge independent. Compare both heads relative to the
    # anchor, and choose distinct predicted viewing directions, not timestamps.
    rotations = values[:, :3, :3]
    relative = np.einsum('nij,jk->nik', rotations, rotations[0].T)
    directions = relative[:, 2, :]
    selected = [0]
    while len(selected) < len(indices):
        dots = np.clip(directions @ directions[selected].T, -1, 1)
        spacing = np.degrees(np.arccos(dots)).min(axis=1)
        spacing[selected] = -1
        next_view = int(np.argmax(spacing))
        if spacing[next_view] < 10:
            break
        selected.append(next_view)
    disagreement = None
    if ray_extrinsics is not None and np.isfinite(np.asarray(ray_extrinsics)).all():
        ray = np.asarray(ray_extrinsics, dtype=np.float64)[:, :3, :3]
        ray_relative = np.einsum('nij,jk->nik', ray, ray[0].T)
        delta = np.einsum('nij,nkj->nik', relative, ray_relative)
        disagreement = np.degrees(np.arccos(np.clip((np.trace(delta, axis1=1, axis2=2) - 1) / 2, -1, 1))).tolist()
    files = {'sheet': 'sheet.jpg', 'cameras': 'cameras.json'}
    if depth is not None and np.isfinite(depth).all() and len(depth) == len(indices):
        arrays = {'frame_indices': np.asarray(indices), 'depth': depth}
        if depth_conf is not None and np.isfinite(depth_conf).all() and len(depth_conf) == len(indices):
            arrays['confidence'] = depth_conf
        np.savez_compressed(f'{OUT}/depth.npz', **arrays)
        files['depth'] = 'depth.npz'
    data = {'method': 'Depth Anything 3 camera head', 'modelRepository': REPO,
            'modelRevision': '72e67cbb4e8442b9257ed5a239f4662c776c3a5d',
            'coordinateSystem': 'DA3 estimated world-to-camera; arbitrary scale',
            'processedSize': processed_size, 'sourceSize': list(images[0].size), 'depthFile': files.get('depth'),
            'selection': 'greedy image appearance diversity, with sharpness tie-break',
            'views': [{'frame': index, 'worldToCamera': extrinsics[n], 'intrinsics': intrinsics[n], 'sharpness': sharpness[index],
                       'cameraToWorld': camera_to_world[n].tolist(), 'horizontalFovRadians': float(fov[n]), 'principalOffsetFraction': float(principal_offset[n]),
                       'selected': n in selected, 'headDisagreementDegrees': disagreement[n] if disagreement is not None else None}
                      for n, index in enumerate(indices)]}
    with open(f'{OUT}/cameras.json', 'w') as file:
        json.dump(data, file, indent=2)
    result({'files': files, 'metrics': {'cameraCalibration': 'estimated', 'cameraCount': len(indices), 'selectedCount': len(selected), 'reconstructionReady': False, 'estimator': 'Depth Anything 3 camera head', 'cameraScale': 'arbitrary', 'confidence': 'not calibrated', 'maxPrincipalOffsetFraction': float(principal_offset.max()), 'maxHeadDisagreementDegrees': max(disagreement) if disagreement is not None else None}})
