"""Shape (research step 3): Pixal3D multi-view at 1536 through Espalier, texture off, or TRELLIS.2 on the front view for the A/B.
Pixal3D on one view, textured (`single`): the turnaround's 3D guess, pixel-aligned to the hero, which every view is then re-rendered from.
Clean (step 6): remove small components and decimate with CuMesh on the card."""
import json
import math
import os
import sys

from engine_job import IN, OUT, hf_cache, main, result, run, say
from view_cameras import FOV, VIEWS, camera_transform, views_with

PY = '/opt/espalier/.venv/bin/python'
ESPALIER = '/opt/espalier/espalier.py'
DINOV3 = 'camenduru/dinov3-vitl16-pretrain-lvd1689m'
def transforms(folder, side_elevation=0):
    """Writes the calibrated full-body cameras for the views supplied to Pixal3D: the side cameras as raised as the turnaround drew them."""
    rig = views_with(side_elevation)
    available = [os.path.exists(os.path.join(folder, name)) for _, name, _, _ in VIEWS]
    if not all(available[:4]):
        raise ValueError('The four cardinal views are required')
    if any(available[4:8]) and not all(available[4:8]):
        raise ValueError('All four diagonal views are required when using additional views')
    if any(available[8:]) and (not all(available[4:8]) or not all(available[8:])):
        raise ValueError('Both elevated views and all four diagonal views are required')
    frames = [{'file_path': name, 'name': f'azim{azimuth:03d}' + (f'_elev{elevation:03d}' if elevation else ''), 'transform_matrix': camera_transform(azimuth, elevation)}
              for (_, name, azimuth, elevation), present in zip(rig, available) if present]
    with open(f'{folder}/transforms.json', 'w') as file:
        json.dump({'camera_angle_x': FOV, 'mesh_scale': 1.0, 'frames': frames}, file, indent=1)



def orbit_transforms(folder, max_disagreement):
    from PIL import Image
    from orbit_cameras import convert
    with open(os.path.join(folder, 'cameras.json')) as source:
        data = json.load(source)
    width, height = data['processedSize']
    original_width, original_height = data['sourceSize']
    for view in data['views']:
        if not view.get('selected') or view.get('headDisagreementDegrees', 0) > max_disagreement:
            continue
        name = f"frame{view['frame']:03d}.png"
        with Image.open(os.path.join(folder, name)) as image:
            if image.mode != 'RGBA' or image.size != (original_width, original_height):
                raise ValueError(f'{name} must be RGBA at the original uncropped orbit resolution.')
            box = image.getchannel('A').point(lambda value: 255 if value >= 128 else 0).getbbox()
        if not box:
            raise ValueError(f'{name} has no foreground.')
        view['bbox'] = [box[0] * width / original_width, box[1] * height / original_height,
                        box[2] * width / original_width, box[3] * height / original_height]
        view['file_path'] = name
    manifest, diagnostics = convert(data['views'], width, height, max_disagreement)
    with open(os.path.join(folder, 'transforms.json'), 'w') as target:
        json.dump(manifest, target, indent=1)
    return diagnostics


def guide_transforms(folder):
    """Use the recorded control-camera targets as an explicit diagnostic hypothesis."""
    import numpy as np
    from PIL import Image
    with open(os.path.join(folder, 'guide-cameras.json')) as source:
        guide = json.load(source)
    with open(os.path.join(folder, 'selected.json')) as source:
        chosen = json.load(source)
    with open(os.path.join(folder, 'source-size.json')) as source:
        source_size = json.load(source)
    if not isinstance(source_size, list) or len(source_size) != 2 or any(type(value) is not int or value < 32 for value in source_size) or source_size[0] != source_size[1]:
        raise ValueError('Target-camera source size must be a square image.')
    if not isinstance(chosen, list) or len(chosen) < 3 or chosen[0] != 0 or len(chosen) != len(set(chosen)) or any(type(index) is not int or index < 0 or index >= 72 for index in chosen):
        raise ValueError('Select distinct orbit frame IDs 0–71, beginning with frame 0.')
    source_frames = {frame['frame']: frame for frame in guide['frames']}
    fov, mesh_scale = float(guide['camera_angle_x']), float(guide['mesh_scale'])
    if not 0 < fov < math.pi or not np.isfinite(mesh_scale) or mesh_scale <= 0:
        raise ValueError('Invalid guide field of view or mesh scale.')
    frames = []
    for index in chosen:
        if index not in source_frames:
            raise ValueError(f'Guide camera {index} is missing.')
        matrix = np.asarray(source_frames[index]['transform_matrix'], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5):
            raise ValueError(f'Guide camera {index} is not a valid camera-to-world transform.')
        name = f'frame{index:03d}.png'
        with Image.open(os.path.join(folder, name)) as image:
            if image.mode != 'RGBA' or image.size != tuple(source_size):
                raise ValueError(f'{name} must retain the recorded original square RGBA framing.')
            if not image.getchannel('A').getbbox():
                raise ValueError(f'{name} has no foreground.')
        frames.append({'file_path': name, 'name': f'frame{index:03d}', 'transform_matrix': matrix.tolist()})
    canonical = np.asarray(camera_transform(0), dtype=float)
    if not np.allclose(np.asarray(frames[0]['transform_matrix']), canonical, atol=1e-5):
        raise ValueError('The first guide camera is not the canonical front camera.')
    manifest = {'camera_angle_x': fov, 'mesh_scale': mesh_scale, 'frames': frames}
    with open(os.path.join(folder, 'transforms.json'), 'w') as target:
        json.dump(manifest, target, indent=1)
    return {'cameraSource': 'conditioning-target-not-measured', 'geometryConsistencyVerified': False, 'frameIds': chosen, 'views': len(chosen), 'cameraAngleX': fov, 'meshScale': mesh_scale, 'sourceSize': source_size}

def _glb_turn(source, target):
    """Half a turn about the up axis as a new root node of the GLB: the buffers, materials, images and UVs stay byte for byte."""
    import struct
    data = open(source, 'rb').read()
    length = struct.unpack_from('<I', data, 8)[0]
    offset, document, rest = 12, None, []
    while offset < length:
        size, kind = struct.unpack_from('<II', data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        if kind == 0x4E4F534A:
            document = json.loads(chunk.decode('utf-8'))
        else:
            rest.append((kind, chunk))
        offset += 8 + size
    scenes = document.get('scenes') or [{'nodes': list(range(len(document.get('nodes', []))))}]
    document['scenes'] = scenes
    index = document.get('scene', 0)
    document['scene'] = index
    nodes = document.setdefault('nodes', [])
    nodes.append({'name': 'front_to_z', 'rotation': [0.0, 1.0, 0.0, 0.0], 'children': list(scenes[index].get('nodes', []))})
    scenes[index]['nodes'] = [len(nodes) - 1]
    body = json.dumps(document, separators=(',', ':')).encode('utf-8')
    body += b' ' * (-len(body) % 4)
    chunks = struct.pack('<II', len(body), 0x4E4F534A) + body
    for kind, chunk in rest:
        chunks += struct.pack('<II', len(chunk), kind) + chunk
    with open(target, 'wb') as file:
        file.write(struct.pack('<III', 0x46546C67, 2, 12 + len(chunks)) + chunks)


def _front_to_z(source, target, turn, keep_texture=False):
    """Every later step takes a person standing with the front on glTF's +Z. Pixal3D's export has the first view's front on -Z: half a turn about the up axis. TRELLIS.2's has it on +Z already."""
    if keep_texture:
        # a textured mesh is never reloaded: that would drop its material
        if turn:
            _glb_turn(source, target)
        else:
            import shutil
            shutil.copyfile(source, target)
        return
    import numpy as np
    import trimesh
    mesh = trimesh.load(source, force='mesh', process=False)
    if turn:
        mesh.apply_transform(np.array([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=float))
    mesh.export(target)


def _raw_transform(rotation, turn):
    """Espalier applies its model rotation before AIStudio's front-facing turn."""
    import numpy as np
    transform = np.asarray(rotation, dtype=np.float64) if rotation is not None else np.eye(4)
    if turn:
        # Match the Pixal raw coordinates to the postprocessed GLB frame;
        # the extra basis change was verified against a generated mesh pair.
        gltf_basis = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])
        return gltf_basis @ np.diag([-1.0, 1.0, -1.0, 1.0]) @ transform
    return transform


def _raw_to_z(source, target, turn):
    """Keep the generated triangles before Espalier's remesh and simplification."""
    import numpy as np
    import torch
    import trimesh
    raw = torch.load(source, map_location='cpu', weights_only=True)
    vertices = raw['vertices'].detach().cpu().numpy()
    faces = raw['faces'].detach().cpu().numpy()
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    rotation = raw.get('rotation')
    mesh.apply_transform(_raw_transform(rotation, turn))
    mesh.export(target)
    return {'vertices': int(len(vertices)), 'faces': int(len(faces)), 'pixalRotation': rotation is not None, 'frontTurn': bool(turn)}


def shape(a):
    hf_cache()
    model = a.get('model', 'pixal3d')
    seed = int(a.get('seed', 42))
    target = f'{OUT}/mesh'
    command = [PY, ESPALIER]
    orbit_info = None
    # one view: Pixal3D's single-view flows read the hero alone, through the rig's own front camera, and paint what they build
    single = model == 'pixal3d' and bool(a.get('single'))
    if single:
        command += [f'{IN}/views/view00_azim000.png', target, '--model', 'pixal3d', '--fov', str(round(math.degrees(FOV), 4))]
    elif model == 'pixal3d':
        if a.get('orbitGuideCameras'):
            orbit_info = guide_transforms(f'{IN}/views')
        elif a.get('orbitCameras'):
            orbit_info = orbit_transforms(f'{IN}/views', float(a.get('orbitMaxDisagreement', 20)))
        else:
            transforms(f'{IN}/views', float(a.get('sideElevation', 0)))
        command += [f'{IN}/views', target, '--model', 'pixal3d']
    else:
        command += [f'{IN}/views/view00_azim000.png', target, '--model', 'trellis2', '--dinov3', DINOV3]
    textured = (single or model != 'pixal3d') and isinstance(a.get('texture'), (int, float)) and not isinstance(a.get('texture'), bool)
    if textured:
        command += ['--texture', str(int(a['texture']))]
    if a.get('pipeline') and (textured or single):
        command += ['--pipeline', str(a['pipeline'])]
    command += ['--seed', str(seed)] + ([] if textured else ['--no-texture']) + ['--no-rembg', '--max-tokens', str(a.get('maxTokens', 100000)), '--faces', str(a.get('faces', 1000000))]
    fine = '1024' if '1024' in str(a.get('pipeline', '')) and (textured or single) else '1536'
    stages = iter(('Building the structure', 'Building the shape at 512', f'Building the shape at {fine}', *(('Painting the surface',) if textured else ()), 'Decoding the surface'))
    now = {'stage': 'Loading ' + ('Pixal3D' if model == 'pixal3d' else 'TRELLIS.2')}
    say(now['stage'], 0, 100)

    def on_line(line):
        # a tqdm bar starting at 0 is the next sampling stage
        if '  0%|' in line or ' 0%|' in line[:12]:
            now['stage'] = next(stages, now['stage'])
            say(now['stage'], 0, 100)

    # how hard each stage is pushed toward the views: Pixal3D's own values unless a job names others. Less on the shape (3 for its 7.5) rounds the limbs a little and leaves fine
    # streaks on the thighs, and the abs it reads out of a faint line in the pictures stay: a soft body comes from soft pictures, not from here
    tuned = {name: str(int(a[key]) if key.endswith('Steps') else a[key]) for key, name in (
        ('shapeGuidance', 'ESPALIER_SHAPE_SLAT_GUIDANCE_STRENGTH'), ('shapeGuidanceRescale', 'ESPALIER_SHAPE_SLAT_GUIDANCE_RESCALE'), ('shapeSteps', 'ESPALIER_SHAPE_SLAT_SAMPLING_STEPS'),
        ('structureGuidance', 'ESPALIER_SS_GUIDANCE_STRENGTH'), ('structureSteps', 'ESPALIER_SS_SAMPLING_STEPS'),
    ) if isinstance(a.get(key), (int, float)) and not isinstance(a.get(key), bool)}
    run(command, now['stage'], env=tuned, on_line=on_line, cwd='/tmp')
    info = {'sampler': {key: float(a[key]) for key in ('shapeGuidance', 'shapeGuidanceRescale', 'shapeSteps', 'structureGuidance', 'structureSteps') if isinstance(a.get(key), (int, float)) and not isinstance(a.get(key), bool)}}
    for name in ('generate', 'export'):
        path = f'{target}/{name}.json'
        if os.path.exists(path):
            info[name] = json.load(open(path))
    _front_to_z(f'{target}/model.glb', f'{OUT}/mesh.glb', model == 'pixal3d', textured)
    files = {'mesh': 'mesh.glb'}
    if a.get('orbitGuideCameras'):
        import shutil
        shutil.copyfile(f'{IN}/views/transforms.json', f'{OUT}/target-cameras.json')
        files['targetCameras'] = 'target-cameras.json'
    if os.path.exists(f'{target}/raw.pt'):
        info['rawMesh'] = _raw_to_z(f'{target}/raw.pt', f'{OUT}/raw.glb', model == 'pixal3d')
        files['rawMesh'] = 'raw.glb'
        os.remove(f'{target}/raw.pt')
    result({'files': files, 'metrics': {'model': model, 'seed': seed, 'single': single, 'geometrySource': 'espalier-remeshed', 'rawGeometryAvailable': 'rawMesh' in files, 'textured': textured, **({'orbitCameras': orbit_info} if orbit_info else {}), **info}})


def clean(a):
    """Keeps the pieces that matter and brings the mesh to the face budget the research names before texturing (0.5 to 1 M)."""
    import numpy as np
    import torch
    import trimesh
    import cumesh
    say('Reading the mesh')
    mesh = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", force='mesh', process=False)
    vertices = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32).cuda()
    faces = torch.tensor(np.asarray(mesh.faces), dtype=torch.int32).cuda()
    m = cumesh.CuMesh()
    m.init(vertices, faces)
    before = int(faces.shape[0])
    say('Cleaning', 1, 3)
    m.remove_duplicate_faces()
    m.repair_non_manifold_edges()
    m.remove_small_connected_components(float(a.get('smallest', 0.002)))
    m.unify_face_orientations()
    target = int(a.get('faces', 1000000))
    say('Decimating', 2, 3)
    if int(m.read()[1].shape[0]) > target:
        m.simplify(target, verbose=False)
    v, f = m.read()
    out = trimesh.Trimesh(v.cpu().numpy(), f.cpu().numpy(), process=False)
    out.export(f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'facesBefore': before}})


if __name__ == '__main__':
    main({'shape': shape, 'clean': clean})
