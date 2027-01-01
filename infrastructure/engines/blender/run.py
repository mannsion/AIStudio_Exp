"""The Blender steps as one-shot jobs. Each tool runs a script inside Blender on a file in /job/in; what cannot be done in Blender's own Python (a picture
sheet, gltfpack) happens here, after it."""
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageDraw

from engine_job import IN, OUT, log, main, result, run, say
from view_cameras import VIEWS

TOOLS = '/engine/tools'


def blender(script, a, stage):
    """Runs a script in Blender with the job's arguments; it says how it is doing the same way any tool does."""
    with open(f'{OUT}/_args.json', 'w') as file:
        json.dump(a, file)
    run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', f'{TOOLS}/{script}', '--', f'{OUT}/_args.json'], stage)
    os.remove(f'{OUT}/_args.json')


def tile(files, columns, target, cell=512, labels=False):
    """Lays pictures out as one sheet."""
    rows = math.ceil(len(files) / columns)
    sheet = Image.new('RGB', (columns * cell, rows * cell), (40, 40, 44))
    for index, path in enumerate(files):
        with Image.open(path) as picture:
            x, y = (index % columns) * cell, (index // columns) * cell
            sheet.paste(picture.convert('RGB').resize((cell, cell), Image.LANCZOS), (x, y))
            if labels:
                label = labels[index] if isinstance(labels, list) else os.path.splitext(os.path.basename(path))[0].rsplit('_', 1)[-1]
                draw = ImageDraw.Draw(sheet)
                label_width = draw.textbbox((0, 0), label)[2] + 12
                draw.rectangle((x, y, x + max(100, label_width), y + 22), fill=(24, 24, 28))
                draw.text((x + 6, y + 4), label, fill=(255, 255, 255))
    sheet.save(target, quality=92)


def uv_picture(path, target, size=1024):
    """The UV layout drawn from what Blender measured: one line per island edge."""
    data = json.load(open(path))
    picture = Image.new('RGB', (size, size), (24, 24, 28))
    draw = ImageDraw.Draw(picture)
    for u0, v0, u1, v1 in data['edges']:
        draw.line((u0 * size, (1 - v0) * size, u1 * size, (1 - v1) * size), fill=(120, 200, 255), width=1)
    picture.save(target, quality=92)


def light_copy(source, target, decimated, maps=4096):
    """The page's copy: as few faces as the eye needs, in meshopt's compressed form, its maps in KTX2 as the card reads them (UASTC where the eye looks closely, ETC1S for the rest)."""
    command = ['gltfpack', '-i', decimated if os.path.exists(decimated) else source, '-o', target, '-cc', '-kn', '-km', '-kv', '-noq',
               '-tu', 'color', '-tu', 'normal', '-tc', 'attrib', '-tl', 'color', str(maps), '-tl', 'normal', str(maps), '-tl', 'attrib', '2048']
    code = subprocess.run(command, capture_output=True, text=True)
    if code.returncode != 0:
        log(code.stdout + code.stderr)
        shutil.copy2(source, target)


def sheet(a):
    """What Bit looks at and what the page shows, for one mesh: six lit views, the head, the wires, the UV layout, the light copy, and what can be counted."""
    os.makedirs(f'{OUT}/_views', exist_ok=True)
    mesh = a.get('mesh', 'mesh.glb')
    blender('sheet.py', {'mesh': f'{IN}/{mesh}', 'out': f'{OUT}/_views', 'wireLimit': a.get('wireLimit', 250000), 'viewerFaces': a.get('viewerFaces', 1500000), 'armPoses': a.get('armPoses', False), 'headAlbedoComparison': a.get('headAlbedoComparison', False), 'samples': a.get('samples', 16), 'frontOnly': a.get('frontOnly', False), 'viewerOnly': a.get('viewerOnly', False)}, 'Rendering the views')
    say('Laying out the sheet', 2, 3)
    views = json.load(open(f'{OUT}/_views/views.json'))
    files = {}
    if a.get('frontOnly'):
        shutil.copy2(views['lit'][0], f'{OUT}/front.jpg')
        result({'files': {'front': 'front.jpg'}, 'metrics': views['metrics']})
        return
    if a.get('viewerOnly'):
        # the page's light copy and one thumbnail, nothing a reviewer would want
        shutil.copy2(views['lit'][0], f'{OUT}/sheet.jpg')
        files['sheet'] = 'sheet.jpg'
        say('Making the light copy', 3, 3)
        copy_source = f'{IN}/{mesh}'
        if mesh.endswith('.obj'):
            blender('quads_to_glb.py', {'obj': copy_source, 'glb': f'{OUT}/_views/decimated.glb'}, 'Making the light copy')
        light_copy(copy_source, f'{OUT}/viewer.glb', f'{OUT}/_views/decimated.glb')
        files['viewer'] = 'viewer.glb'
        metrics = views['metrics']
        shutil.rmtree(f'{OUT}/_views')
        result({'files': files, 'metrics': metrics})
        return
    tile(views['lit'], 3, f'{OUT}/sheet.jpg')
    files['sheet'] = 'sheet.jpg'
    tile(views['head'], 4, f'{OUT}/head.jpg', labels=['front', 'profile', 'back', 'oblique'])
    files['head'] = 'head.jpg'
    if a.get('headAlbedoComparison'):
        if len(views.get('headAlbedo', [])) != 4:
            raise RuntimeError('Head albedo comparison requires four matched views')
        tile(views['head'] + views['headAlbedo'], 4, f'{OUT}/headAlbedoComparison.jpg',
             labels=['PBR front', 'PBR profile', 'PBR back', 'PBR oblique',
                     'albedo front', 'albedo profile', 'albedo back', 'albedo oblique'])
        files['headAlbedoComparison'] = 'headAlbedoComparison.jpg'
    for role, pictures in views.get('anatomy', {}).items():
        if role.startswith('handDetail'):
            semantic = views.get('anatomyCameras', {}).get(role, {}).get('surface') == 'palm'
            labels = ['palm (even)', 'dorsal (even)'] if semantic else [f'{os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[-1]} (even)' for path in pictures]
        else:
            labels = True
        tile(pictures, 2, f'{OUT}/{role}.jpg', labels=labels)
        files[role] = f'{role}.jpg'
        if role.startswith('handDetail'):
            name = role.replace('handDetail', 'handFront')
            shutil.copy2(pictures[0], f'{OUT}/{name}.jpg')
            files[name] = f'{name}.jpg'
    for role, pictures in views.get('armEvidence', {}).items():
        marked = []
        for index, item in enumerate(pictures):
            with Image.open(item['file']) as source:
                picture = source.convert('RGB')
            draw = ImageDraw.Draw(picture)
            points = {key: (round(value[0] * picture.width), round(value[1] * picture.height)) for key, value in item['points'].items()}
            for first, last, color in (('elbow', 'wrist', (255, 70, 70)), ('wrist', 'middle', (70, 240, 100)), ('index', 'pinky', (70, 145, 255))):
                draw.line((points[first], points[last]), fill=color, width=4)
            path = f'{OUT}/_views/{role}-marked-{index}.jpg'
            picture.save(path, quality=92)
            marked.append(path)
        tile(marked, 2, f'{OUT}/{role}.jpg', labels=[f"{item['name']}: red forearm, green finger, blue palm" for item in pictures])
        files[role] = f'{role}.jpg'
    for role, pictures in views.get('armPoseEvidence', {}).items():
        marked = []
        for index, item in enumerate(pictures):
            with Image.open(item['file']) as source:
                picture = source.convert('RGB')
            draw = ImageDraw.Draw(picture)
            def at(points, name):
                return tuple(round(value * scale) for value, scale in zip(points[name], (picture.width, picture.height)))
            for first, last in (('forearmStart', 'forearmEnd'), ('fingerStart', 'fingerEnd'), ('palmStart', 'palmEnd')):
                start, end = at(item['restPoints'], first), at(item['restPoints'], last)
                for part in range(0, 12, 2):
                    a, b = part / 12, min((part + 1) / 12, 1)
                    draw.line((tuple(round(start[k] + (end[k] - start[k]) * a) for k in range(2)),
                               tuple(round(start[k] + (end[k] - start[k]) * b) for k in range(2))), fill=(220, 220, 220), width=3)
            for first, last, color in (('elbow', 'wrist', (255, 70, 70)), ('wrist', 'middle', (70, 240, 100)), ('index', 'pinky', (70, 145, 255))):
                draw.line((at(item['points'], first), at(item['points'], last)), fill=color, width=4)
            path = f'{OUT}/_views/{role}-marked-{index}.jpg'
            picture.save(path, quality=92)
            marked.append(path)
        tile(marked, 3, f'{OUT}/{role}.jpg', labels=[f"{item['name']}; red arm, green finger, blue palm; gray rest dir" for item in pictures])
        files[role] = f'{role}.jpg'
    for role, pictures in views.get('faceDetails', {}).items():
        tile([picture['file'] for picture in pictures], 2 if role == 'faceDentalEven' else 3,
             f'{OUT}/{role}.jpg', cell=768 if role in ('faceDental', 'faceDentalEven') else 512,
             labels=[picture['name'] for picture in pictures])
        files[role] = f'{role}.jpg'
    pictures = views.get('shapeOverview', [])
    if pictures:
        tile([picture['file'] for picture in pictures], 8, f'{OUT}/shapes.jpg', cell=256,
             labels=[picture['name'] for picture in pictures])
        files['shapes'] = 'shapes.jpg'
    if views.get('anatomyCameras'):
        with open(f'{OUT}/hand-cameras.json', 'w') as handle:
            json.dump(views['anatomyCameras'], handle)
        files['handCameras'] = 'hand-cameras.json'
    if views.get('wire'):
        tile(views['wire'], 3, f'{OUT}/wire.jpg')
        files['wire'] = 'wire.jpg'
    if views.get('uv'):
        uv_picture(views['uv'], f'{OUT}/uv.jpg')
        files['uvlayout'] = 'uv.jpg'
    say('Making the light copy', 3, 3)
    copy_source = f'{IN}/{mesh}'
    if mesh.endswith('.obj'):
        # the quads go to the page as what the sheet exported
        blender('quads_to_glb.py', {'obj': copy_source, 'glb': f'{OUT}/_views/decimated.glb'}, 'Making the light copy')
    light_copy(copy_source, f'{OUT}/viewer.glb', f'{OUT}/_views/decimated.glb')
    files['viewer'] = 'viewer.glb'
    metrics = views['metrics']
    shutil.rmtree(f'{OUT}/_views')
    result({'files': files, 'metrics': metrics})


def anatomy(a, refine=False):
    """Fit the authored human topology, rig, weights and UVs to a shape."""
    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    reference = f"{IN}/{a.get('reference', 'reference.png')}"
    portrait = f"{IN}/{a.get('portrait', 'portrait.png')}"
    portrait_box = f"{IN}/{a.get('portraitBox', 'portrait.json')}"
    front = f"{IN}/{a.get('front', 'front.png')}"
    neck = {key: a[key] for key in ('neckShorten', 'neckWidthReduction', 'neckDepthReduction') if key in a} if refine else {}
    blender('anatomy/fit.py', {'mesh': mesh, 'out': OUT, 'refine': refine, 'nativeMaterials': bool(a.get('nativeMaterials', False)) and not refine, **neck, **({'reference': reference} if os.path.exists(reference) else {}), **({'front': front} if refine and os.path.exists(front) else {}), **({'portrait': portrait, 'portraitBox': portrait_box} if os.path.exists(portrait) and os.path.exists(portrait_box) else {})}, 'Fitting the anatomy template')
    metrics = json.load(open(f'{OUT}/fit.json'))
    result({'files': {'mesh': 'mesh.glb', 'quads': 'quads.obj', 'template': 'template.blend'}, 'metrics': metrics})


def anatomy_refine(a):
    anatomy(a, refine=True)


def anatomy_finish(a):
    blender('anatomy/finish.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}",
            'template': f"{IN}/{a.get('template', 'template.blend')}", 'out': OUT}, 'Finishing the refined anatomy')
    with open(f'{OUT}/finish.json') as file:
        metrics = json.load(file)
    result({'files': {'mesh': 'mesh.glb', 'quads': 'quads.obj', 'template': 'template.blend'}, 'metrics': metrics})


def palm_texture(a):
    """Project registered hand references onto visible authored palm texels."""
    template = f"{IN}/{a.get('template', 'template.blend')}"
    skin = f"{IN}/{a.get('skin', 'skin.png')}"
    handmarks = f"{IN}/{a.get('handmarks', 'handmarks.json')}"
    cameras = f"{IN}/{a.get('cameras', 'handCameras.json')}"
    for path in (template, skin, handmarks, cameras):
        if not os.path.isfile(path):
            raise ValueError(f'Palm projection input is missing: {os.path.basename(path)}')
    with tempfile.TemporaryDirectory(prefix='aistudio-palm-') as folder:
        capture = f'{folder}/body.npz'
        blender('anatomy/palm_capture.py', {'template': template, 'out': capture}, 'Reading authored hand geometry')
        config = {'mesh': capture, 'skin': skin, 'handmarks': handmarks, 'cameras': cameras, 'output': f'{OUT}/skin.png',
                  'metrics': f'{folder}/metrics.json', 'size': a.get('size'),
                  **{side: f"{IN}/{a.get(side, f'hand_{side}.png')}" for side in ('left', 'right')}}
        with open(f'{folder}/args.json', 'w') as handle:
            json.dump(config, handle)
        run(['/usr/bin/python3', f'{TOOLS}/anatomy/palm_project.py', f'{folder}/args.json'], 'Projecting registered palms')
        with open(config['metrics']) as handle:
            metrics = json.load(handle)
    result({'files': {'skin': 'skin.png'}, 'metrics': metrics})


def knee_correct(a):
    """Bake a clip-specific knee corrective while retaining the source motion."""
    path = f'{OUT}/clip.glb'
    metrics_path = f'{OUT}/knee.json'
    blender('correctives/knee.py', {'clip': f"{IN}/{a.get('clip', 'clip.glb')}", 'out': path,
                                    'metrics': metrics_path, 'token': a.get('token'),
                                    'sampleStep': a.get('sampleStep', 6)}, 'Baking knee correctives')
    sys.path.insert(0, TOOLS)
    from correctives.glb_defaults import clear_defaults
    clear_defaults(path, '__knee_')
    with open(metrics_path) as handle:
        metrics = json.load(handle)
    os.remove(metrics_path)
    result({'files': {'clip': 'clip.glb'}, 'metrics': metrics})


def shoulder_correct(a):
    """Bake synchronized shoulder correctives for the body and fitted garment."""
    path = f'{OUT}/clip.glb'
    metrics_path = f'{OUT}/shoulder.json'
    blender('correctives/shoulder.py', {'clip': f"{IN}/{a.get('clip', 'clip.glb')}", 'out': path,
                                        'metrics': metrics_path, 'token': a.get('token'),
                                        'sampleStep': a.get('sampleStep', 6)}, 'Baking shoulder correctives')
    sys.path.insert(0, TOOLS)
    from correctives.glb_defaults import clear_defaults
    clear_defaults(path, '__shoulder_')
    with open(metrics_path) as handle:
        metrics = json.load(handle)
    os.remove(metrics_path)
    result({'files': {'clip': 'clip.glb'}, 'metrics': metrics})


def secondary(a):
    """Bake the breast bones' secondary motion into a clip."""
    path = f'{OUT}/clip.glb'
    metrics_path = f'{OUT}/secondary.json'
    blender('secondary_bake.py', {'clip': f"{IN}/{a.get('clip', 'clip.glb')}", 'out': path, 'metrics': metrics_path,
                                  **({'fps': a['fps']} if a.get('fps') else {}),
                                  **({'params': a['params']} if isinstance(a.get('params'), dict) else {})}, 'Baking secondary motion')
    with open(metrics_path) as handle:
        metrics = json.load(handle)
    os.remove(metrics_path)
    result({'files': {'clip': 'clip.glb'}, 'metrics': metrics})


def stance(a):
    """One picture of the person standing relaxed, with her own textures, for a video model's first frame."""
    path = f'{OUT}/stance.png'
    metrics_path = f'{OUT}/stance.json'
    blender('stance_render.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': path, 'metrics': metrics_path,
                                 'azimuth': a.get('azimuth', 30), 'width': a.get('width', 768), 'height': a.get('height', 1024)}, 'Rendering the stance')
    with open(metrics_path) as handle:
        metrics = json.load(handle)
    os.remove(metrics_path)
    result({'files': {'stance': 'stance.png'}, 'metrics': metrics})


def facial_cues(a):
    sys.path.insert(0, '/engine/tools')
    from correctives.facial_cues import compose
    with open(f"{IN}/{a.get('curves', 'face-curves.json')}") as handle:
        cues = json.load(handle)
    metrics = compose(f"{IN}/{a.get('clip', 'clip.glb')}", cues, f'{OUT}/clip.glb')
    result({'files': {'clip': 'clip.glb'}, 'metrics': metrics})


def native_face(a):
    """Bake native MPFB face targets on the accepted skinned body."""
    config = {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}",
              'template': f"{IN}/{a.get('template', 'template.blend')}",
              'sculpt': f"{IN}/{a.get('sculpt', 'sculpt.glb')}",
              'faceLandmarks': a.get('faceLandmarks'), 'out': OUT}
    portrait = f"{IN}/{a.get('portrait', 'portrait.png')}"
    if os.path.isfile(portrait):
        config['portrait'] = portrait
    marks = f"{IN}/{a.get('headMarks', 'head_marks.json')}"
    eye_calibration = {'available': False, 'reason': 'Registered portrait or iris landmarks are unavailable'}
    with tempfile.TemporaryDirectory(prefix='aistudio-eye-atlas-') as folder:
        if os.path.isfile(portrait) and os.path.isfile(marks):
            try:
                sys.path.insert(0, TOOLS)
                from anatomy.face.eye_appearance import prepare_eye_atlas
                target = f'{folder}/eyes.png'
                report = prepare_eye_atlas(portrait, marks, '/opt/mpfb-assets/native-face/eyes/materials/brown_eye.png', target)
                config['eyeAlbedo'] = target
                eye_calibration = {'available': True, **report}
            except (OSError, ValueError, TypeError, KeyError) as error:
                eye_calibration = {'available': False, 'reason': str(error)}
        blender('anatomy/face/bake.py', config, 'Baking native facial targets')
        with open(f'{OUT}/native-face.json') as handle:
            metrics = json.load(handle)
    metrics['eyeCalibration'] = eye_calibration
    os.remove(f'{OUT}/native-face.json')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


def speech_validate(a):
    """Validate a composed line against its exact native facial asset."""
    path = f'{OUT}/speech-validation.json'
    blender('anatomy/face/speech_validation.py', {
        'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}",
        'curves': f"{IN}/{a.get('curves', 'curves.json')}",
        'body': f"{IN}/{a.get('body', 'body.glb')}",
        'result': path,
    }, 'Validating speech geometry')
    with open(path, encoding='utf-8') as handle:
        metrics = json.load(handle)
    result({'files': {'validation': 'speech-validation.json'}, 'metrics': metrics})


def anatomy_rig(a):
    """Restore template skin only when the textured surface matches it exactly."""
    config = {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'template': f"{IN}/{a.get('template', 'template.blend')}", 'weightSource': a.get('weightSource', 'template'), 'out': OUT}
    if config['weightSource'] == 'input':
        config['authoredSource'] = f"{IN}/{a.get('authoredSource', 'authored.glb')}"
    blender('anatomy/restore_rig.py', config, 'Restoring the authored rig')
    metrics = json.load(open(f'{OUT}/rig.json'))
    os.remove(f'{OUT}/rig.json')
    files = {'mesh': 'mesh.glb'}
    if metrics.get('helperGarments'):
        with tempfile.TemporaryDirectory(prefix='aistudio-garment-mask-') as folder:
            blender('anatomy/poses.py', {'mesh': f'{OUT}/mesh.glb', 'out': folder, 'transformsOnly': True}, 'Measuring garment coverage poses')
            blender('anatomy/garment_mask.py', {'mesh': f'{OUT}/mesh.glb', 'poses': f'{folder}/pose-matrices.json',
                    'unmasked': f'{OUT}/unmasked-template.blend', 'out': f'{folder}/masked.glb',
                    'metrics': f'{folder}/mask.json'}, 'Masking covered body interior')
            metrics['garmentMask'] = json.load(open(f'{folder}/mask.json'))
            shutil.copyfile(f'{folder}/masked.glb', f'{OUT}/mesh.glb')
        metrics['requiresUnmaskedSource'] = True
        files['unmaskedTemplate'] = 'unmasked-template.blend'
    if a.get('poses', True):
        with tempfile.TemporaryDirectory(prefix='aistudio-rig-poses-') as folder:
            blender('anatomy/poses.py', {'mesh': f'{OUT}/mesh.glb', 'out': folder, 'size': int(a.get('poseSize', 640)), 'evenInspection': True}, 'Rendering rig poses')
            evidence = json.load(open(f'{folder}/poses.json'))
            for role, columns in (('poses', 5), ('bends', 4)):
                pictures = evidence[role]
                tile([item['file'] for item in pictures], columns, f'{OUT}/{role}.jpg', labels=[item['name'] for item in pictures])
                files[role] = f'{role}.jpg'
            for title, role in (('shoulder overhead', 'hemOverhead'), ('shoulder reach assisted', 'hemReach'), ('shoulder across chest', 'hemAcross')):
                image = next((item['file'] for item in evidence['bends'] if item['name'] == title), None)
                if image:
                    shutil.copyfile(image, f'{OUT}/{role}.png')
                    files[role] = f'{role}.png'
            metrics['poseSize'] = int(a.get('poseSize', 640))
            if evidence.get('evenBends'):
                tile([item['file'] for item in evidence['evenBends']], 3, f'{OUT}/neck-chest-even.jpg', labels=[item['name'] for item in evidence['evenBends']])
                files['neckChestEven'] = 'neck-chest-even.jpg'
                shaded = [item for item in evidence['bends'] if item['name'] in ('shoulder overhead', 'shoulder reach assisted', 'neck turned 70')]
                if len(shaded) != len(evidence['evenBends']):
                    raise RuntimeError('Neck/chest shaded and shadow-free views do not match')
                tile([item['file'] for item in shaded], 3, f'{OUT}/neck-chest-shaded.jpg', labels=[item['name'] for item in shaded])
                files['neckChestShaded'] = 'neck-chest-shaded.jpg'
            metrics['bendEdgeRatios'] = {item['name']: item.get('edgeRatios') for item in evidence['bends']}
            metrics['renderDevice'] = evidence['device']
            metrics['connectedImport'] = evidence.get('connectedImport')
            metrics['renderDevices'] = evidence.get('devices', [])
            metrics['renderSeconds'] = evidence.get('renderSeconds')
    result({'files': files, 'metrics': metrics})


def performance_inspect(a):
    """Inspect an existing replay without creating a motion attempt."""
    with tempfile.TemporaryDirectory(prefix='aistudio-performance-') as folder:
        source_args = ({'source': f"{IN}/{a.get('source', 'source.bvh')}",
                        'sourceMetadata': f"{IN}/{a.get('sourceMetadata', 'source.json')}"}
                       if a.get('sourceType') == 'motionbricks-bvh' else
                       {'soma': f"{IN}/{a.get('soma', 'soma.npz')}"})
        blender('anatomy/performance_inspect.py', {
            'rig': f"{IN}/{a.get('rig', 'rig.glb')}",
            'clip': f"{IN}/{a.get('clip', 'clip.glb')}",
            **source_args,
            'out': folder,
            'samples': max(1, min(int(a.get('samples', 8)), 64)),
            **({'ablationSourceSeconds': a['ablationSourceSeconds']} if 'ablationSourceSeconds' in a else {}),
        }, 'Inspecting retained performance')
        with open(f'{folder}/performance.json', encoding='utf-8') as handle:
            metrics = json.load(handle)
        images = metrics.pop('images')
        roles = ('performanceElbow', 'performanceShoulder', 'performanceBody') + (('performanceNeck',) if 'ablationSourceSeconds' in a else ())
        if any(not images.get(role) for role in roles):
            raise RuntimeError('Retained performance inspection is missing an image role')
        files = {}
        for role in roles:
            name = f'{role}.jpg'
            tile([item['file'] for item in images[role]], 2, f'{OUT}/{name}', cell=768,
                 labels=[item['name'] for item in images[role]])
            files[role] = name
    result({'files': files, 'metrics': metrics})


def rig_inspect(a):
    """Same rig poses with and without cast shadows for retained evidence."""
    with tempfile.TemporaryDirectory(prefix='aistudio-rig-inspection-') as folder:
        blender('anatomy/poses.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': folder, 'size': int(a.get('poseSize', 1024)), 'onlyBends': ['shoulder overhead', 'shoulder reach assisted', 'shoulder across chest', 'neck turned 70'], 'evenInspection': True, 'materialInspection': True}, 'Inspecting neck and chest')
        evidence = json.load(open(f'{folder}/poses.json'))
        shaded, even = evidence.get('bends', []), evidence.get('evenBends', [])
        if len(shaded) != 4 or len(even) != 3:
            raise RuntimeError('Neck/chest inspection did not produce all requested poses')
        for title, role in (('shoulder overhead', 'hemOverhead'), ('shoulder reach assisted', 'hemReach'), ('shoulder across chest', 'hemAcross')):
            image = next(item['file'] for item in shaded if item['name'] == title)
            shutil.copyfile(image, f'{OUT}/{role}.png')
        materials = evidence.get('materialBends', [])
        if len(materials) != 3:
            raise RuntimeError('Material-ID inspection did not produce all requested garment poses')
        tile([item['file'] for item in materials], 3, f'{OUT}/hem-material-id.jpg', labels=[item['name'] for item in materials])
        for title, role in (('shoulder overhead', 'hemIdOverhead'), ('shoulder reach assisted', 'hemIdReach'), ('shoulder across chest', 'hemIdAcross')):
            image = next(item['file'] for item in materials if item['name'] == title)
            shutil.copyfile(image, f'{OUT}/{role}.png')
        comparable = [item for item in shaded if item['name'] != 'shoulder across chest']
        tile([item['file'] for item in comparable], 3, f'{OUT}/neck-chest-shaded.jpg', labels=[item['name'] for item in comparable])
        tile([item['file'] for item in even], 3, f'{OUT}/neck-chest-even.jpg', labels=[item['name'] for item in even])
    result({'files': {'neckChestShaded': 'neck-chest-shaded.jpg', 'neckChestEven': 'neck-chest-even.jpg', 'hemOverhead': 'hemOverhead.png', 'hemReach': 'hemReach.png', 'hemAcross': 'hemAcross.png', 'hemMaterialId': 'hem-material-id.jpg', 'hemIdOverhead': 'hemIdOverhead.png', 'hemIdReach': 'hemIdReach.png', 'hemIdAcross': 'hemIdAcross.png'}, 'metrics': {'shadowComparison': True, 'materialInspection': 'red skin, blue garment', 'poseSize': int(a.get('poseSize', 1024))}})


def rig_compare(a):
    """Compare isolated and coordinated poses on the same skin and cameras."""
    if a.get('shoulderSkinning'):
        titles = ('shoulder across chest', 'shoulder across coordinated')
        size = int(a.get('poseSize', 1024))
        with tempfile.TemporaryDirectory(prefix='aistudio-rig-skinning-') as folder:
            blender('anatomy/poses.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': folder,
                    'size': size, 'samples': int(a.get('samples', 16)), 'onlyBends': list(titles),
                    'pairedComparison': True, 'shoulderSkinningComparison': True}, 'Comparing shoulder skinning')
            evidence = json.load(open(f'{folder}/poses.json'))
            blended = {item['name']: item for item in evidence['bends']}
            lbs = {item['name']: item for item in evidence['skinningBends']}
            if any(title not in blended or title not in lbs for title in titles):
                raise RuntimeError('Shoulder skinning comparison did not produce all matched views')
            pictures = [blended[name]['file'] for name in titles] + [lbs[name]['file'] for name in titles]
            tile(pictures, 2, f'{OUT}/shoulderSkinning.jpg', cell=size,
                 labels=['isolated: live shoulder blend', 'coordinated: live shoulder blend',
                         'isolated: pure LBS', 'coordinated: pure LBS'])
            metrics = {name: {'blend': blended[name]['localSurface'], 'lbs': lbs[name]['localSurface']}
                       for name in titles}
        result({'files': {'shoulderSkinning': 'shoulderSkinning.jpg'},
                'metrics': {'matchedCameras': True, 'poseSize': size, 'localSkinSurface': metrics}})
        return
    titles = ('shoulder across chest', 'shoulder across coordinated', 'neck turned 70', 'neck turn redistributed 70')
    labels = {
        titles[0]: 'isolated: arm aim 0.6 forward, -0.8 outward, 0.1 up',
        titles[1]: 'coordinated: Spine2 -10, clavicle aim 20 forward, same arm aim',
        titles[2]: 'Neck 45 + Head 25 = 70',
        titles[3]: 'Neck 25 + Head 45 = 70',
    }
    size = int(a.get('poseSize', 1024))
    with tempfile.TemporaryDirectory(prefix='aistudio-rig-comparison-') as folder:
        blender('anatomy/poses.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': folder, 'size': size,
                'samples': int(a.get('samples', 16)), 'onlyBends': list(titles), 'pairedComparison': True,
                'evenInspection': True}, 'Comparing coordinated poses')
        evidence = json.load(open(f'{folder}/poses.json'))
        shaded = {item['name']: item for item in evidence.get('bends', [])}
        even = {item['name'].replace(' (no cast shadows)', ''): item for item in evidence.get('evenBends', [])}
        if any(title not in shaded or title not in even for title in titles):
            raise RuntimeError('Paired pose comparison did not produce all matched views')
        for role, pair in (('shoulderComparison', titles[:2]), ('neckComparison', titles[2:])):
            pictures = [shaded[name]['file'] for name in pair] + [even[name]['file'] for name in pair]
            descriptions = [labels[name] + ' (shaded)' for name in pair] + [labels[name] + ' (no cast shadows)' for name in pair]
            tile(pictures, 2, f'{OUT}/{role}.jpg', cell=size, labels=descriptions)
        surfaces = {title: shaded[title].get('localSurface') for title in titles}
        edges = {title: shaded[title].get('edgeRatios') for title in titles}
    result({'files': {'shoulderComparison': 'shoulderComparison.jpg', 'neckComparison': 'neckComparison.jpg'},
            'metrics': {'matchedCameras': True, 'poseSize': size, 'jointMotions': labels,
                        'localSkinSurface': surfaces, 'localEdgeRatios': edges,
                        'volumeMetric': 'sqrt determinant of the selected skin-point covariance; relative proxy, not anatomical volume'}})


def _face_rings(mesh):
    """The eyes' and mouth's outlines on the surface, from face landmarks on a front render; None when no face is found there (a stylized one)."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as error:
        log(f'no face landmarks: {error}')
        return None
    blender('face_render.py', {'mesh': mesh, 'out': OUT}, 'Rendering the face')
    picture = mp.Image.create_from_file(f'{OUT}/face.png')
    detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path='/opt/mediapipe/face_landmarker.task'), num_faces=1))
    found = detector.detect(picture)
    if not found.face_landmarks:
        return None
    points = found.face_landmarks[0]
    outlines = (
        (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185),  # the outer lips
        (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),  # one eye
        (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),  # the other
    )
    with open(f'{OUT}/face_pixels.json', 'w') as file:
        json.dump({'contours': [[[points[i].x, points[i].y] for i in outline] for outline in outlines]}, file)
    blender('face_render.py', {'mesh': mesh, 'out': OUT}, 'Finding the face on the surface')
    return f'{OUT}/face_landmarks.json' if os.path.exists(f'{OUT}/face_landmarks.json') else None


class Warp:
    """A sizing field for a program that has none: the head grows about the neck and each hand about its wrist, smoothly, before QuadWild, and the quads come back through the exact inverse.
    A figure is Z-up here with its arms along X, so each growth depends on one coordinate and inverts by a table."""

    def __init__(self, marks, head, hand, foot=1.0, points=None):
        import numpy as np
        self.np = np
        self.m = marks
        self.head = head
        self.hand = hand
        self.foot = foot
        self.band = marks['height'] * 0.03
        self.pivot = np.array([marks['center_x'], 0.0, marks['neck']])
        # where each ankle stands, and how far a foot can grow before it would cross the centre line and could not be told from the other one
        self.ankles = {}
        if foot > 1.0 and points is not None:
            for sign in (1.0, -1.0):
                side = (points[:, 0] - marks['center_x']) * sign
                near = (side > 0) & (np.abs(points[:, 2] - marks['ankle']) < marks['height'] * 0.01)
                low = (side > 0) & (points[:, 2] < marks['ankle'])
                if near.any() and low.any():
                    x = float(points[near, 0].mean())
                    inner = float(side[low].min())
                    room = abs(x - marks['center_x']) / max(abs(x - marks['center_x']) - inner, 1e-6) * 0.95
                    self.ankles[sign] = (np.array([x, float(points[near, 1].mean()), -marks['ankle']]), min(foot, max(room, 1.0)))

    def _s(self, t, start, scale):
        np = self.np
        u = np.clip((t - start + self.band) / (2 * self.band), 0, 1)
        return 1 + (scale - 1) * u * u * (3 - 2 * u)

    def _grow(self, p, axis, pivot, start, scale, inverse, where=None):
        np = self.np
        t = p[:, axis]
        mask = t > start - self.band
        if where is not None:
            mask &= where
        if not mask.any():
            return p
        out = p.copy()
        if not inverse:
            s = self._s(t[mask], start, scale)
        else:
            # the forward map along this axis is monotonic: read it backwards from a table
            top = max(float(t.max()), start + self.band)
            grid = np.linspace(start - self.band, pivot[axis] + (top - pivot[axis]) + self.band, 20000)
            mapped = pivot[axis] + (grid - pivot[axis]) * self._s(grid, start, scale)
            s = self._s(np.interp(t[mask], mapped, grid), start, scale)
        factor = 1 / s if inverse else s
        out[mask] = pivot + (p[mask] - pivot) * factor[:, None]
        return out

    def _walk(self, p, inverse):
        np = self.np
        c = self.m['center_x']
        wrist = self.m['wrist_reach']
        hand_z = self.m['arm_height']
        steps = [('head',), ('right',), ('left',), ('foot', 1.0), ('foot', -1.0)]
        for step in (steps[::-1] if inverse else steps):
            if step[0] == 'head':
                # the head alone: raised thumbs reach this height too, out past the wrists, and growing them about the neck tears them off
                p = self._grow(p, 2, self.pivot, self.m['neck'], self.head, inverse, np.abs(p[:, 0] - c) < wrist)
            elif step[0] == 'foot':
                # one foot at a time, upside down so that it grows away from the shin; the toes need the room as the fingers do
                if step[1] in self.ankles:
                    pivot, scale = self.ankles[step[1]]
                    q = p.copy()
                    q[:, 2] = -p[:, 2]
                    q = self._grow(q, 2, pivot, -self.m['ankle'], scale, inverse, (p[:, 0] - c) * step[1] > 0)
                    q[:, 2] = -q[:, 2]
                    p = q
            else:
                # one arm at a time, mirrored onto +X, away from the body
                sign = 1.0 if step[0] == 'right' else -1.0
                q = p.copy()
                q[:, 0] = (p[:, 0] - c) * sign
                pivot = np.array([wrist, 0.0, hand_z])
                q = self._grow(q, 0, pivot, wrist, self.hand, inverse)
                q[:, 0] = q[:, 0] * sign + c
                p = q
        return p

    def forward(self, points):
        return self._walk(points, False)

    def back(self, points):
        return self._walk(points, True)


QUAD_SOLVERS = ('flow.txt', 'flow_noalign.txt', 'flow_noalign_lemon.txt')


class QuadWildRun:
    """QuadWild's two programs, as CurioMesh's wrapper runs them, with what they say kept in the log. The first (field, tracing, patches) does not depend on the quad size, the second (quad_from_patches)
    does: so the patches are made once and `solve` may be called again at another scale for the cost of the second only. Their return codes mean nothing (quad_from_patches crashes on exit after
    writing), so the files decide."""

    def __init__(self, tool, points, tris, lines, remesh):
        import tempfile
        from pathlib import Path
        import flowtool
        self.tool = tool
        self.solver = None
        self.folder = tempfile.TemporaryDirectory(prefix='quadwild', dir='/tmp')
        work = self.work = Path(self.folder.name)
        mesh = work / 'in.obj'
        with open(mesh, 'w') as out:
            out.write(''.join(f'v {x!r} {y!r} {z!r}\n' for x, y, z in points.tolist()))
            out.write(''.join(f'f {a0 + 1} {b0 + 1} {c0 + 1}\n' for a0, b0, c0 in tris.tolist()))
        (work / 'in.sharp').write_text(f'{len(lines)}\n' + ''.join(f'{k},{t},{s}\n' for k, t, s in lines))
        prep = flowtool._config(tool / 'config' / 'prep_config' / 'basic_setup_Organic.txt', work / 'prep.txt', do_remesh=int(remesh), sharp_feature_thr=-1, scaleFact=1)
        clock = time.time()
        said = subprocess.run([str(tool / 'quadwild'), str(mesh), '2', str(prep), str(work / 'in.sharp')], cwd=tool, capture_output=True, text=True, errors='replace', timeout=flowtool.TIMEOUT)
        log(said.stdout[-1500:] + said.stderr[-1500:])
        log(f'[quadwild {time.time() - clock:.1f}s] patches made from {len(tris)} triangles')
        self.patches = next(work.glob('*_p0.obj'), None)
        if self.patches is None:
            log(f'quadwild left no patches: {sorted(item.name for item in work.iterdir())}')

    def close(self):
        self.folder.cleanup()

    def solve(self, scale):
        """The quads of the patches at a quad size, or None. The first setup pairs the singularities up, and stops dead on a layout it cannot pair ("valence not handled"): the same patches are then
        solved without the pairing."""
        import flowtool
        if self.patches is None:
            return None
        work, tool = self.work, self.tool
        for name in QUAD_SOLVERS:
            for stale in work.glob('*quadrangulation*'):
                stale.unlink()
            main_config = flowtool._config(tool / 'config' / 'main_config' / name, work / f'main-{name}', scaleFact=scale)
            clock = time.time()
            try:
                said = subprocess.run([str(tool / 'quad_from_patches'), str(self.patches), '1', str(main_config)], cwd=tool, capture_output=True, text=True, errors='replace', timeout=flowtool.TIMEOUT)
                log(said.stdout[-1500:] + said.stderr[-1500:])
            except subprocess.TimeoutExpired:
                log(f'quad_from_patches ran out of time with {name}')
                continue
            log(f'[quad_from_patches {time.time() - clock:.1f}s] scale {scale} with {name}')
            found = next(work.glob('*quadrangulation_smooth.obj'), None)
            read = flowtool._read_quads(found) if found else None
            if read is not None and len(read[1]):
                self.solver = name
                return read
            log(f'quad_from_patches made nothing with {name}')
        return None


def _quadwild(tool, points, tris, lines, scale, remesh):
    """One pass of both programs (the patches and the quads at `scale`); the solver that made them is left in `_quadwild.solver`."""
    run_ = QuadWildRun(tool, points, tris, lines, remesh)
    try:
        found = run_.solve(scale)
        if found is not None:
            _quadwild.solver = run_.solver
        return found
    finally:
        run_.close()




def folded_quads(points, quads, tree, sample_nrm, joined, where):
    """Which quads lie folded on a surface that is itself smooth there: one that faces away from every point of the surface near its middle, or two that double back on each other along the side
    they share. Only where the surface's own points near them all look one way: on a thin ear or at the step of a hem the points disagree among themselves, and a sharp turn of the quads there is
    the shape, not a fold. And only on the body `where` says (a mask over the quads): the skin between two fingers or two toes doubles back by nature. joined: the pairs of quads that share a side."""
    import numpy as np
    corners = points[quads]
    own = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    own /= np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-30)
    near = sample_nrm[tree.query(corners.mean(axis=1), k=8, workers=-1)[1]]
    smooth_there = np.linalg.norm(near.mean(axis=1), axis=1) > 0.85
    away = (near * own[:, None, :]).sum(axis=2).max(axis=1) < 0.3
    back = (own[joined[:, 0]] * own[joined[:, 1]]).sum(axis=1) < -0.87
    doubled = np.zeros(len(quads), bool)
    doubled[joined[back].ravel()] = True
    return smooth_there & (away | doubled) & where


def relax_folds(points, quads, sample_pos, sample_nrm, marks, rounds=40):
    """QuadWild leaves a few places folded: quads lying over each other in a crease no wider than themselves, on a shoulder, where a hem meets a hollow. They show as cracks and catch the light, and the
    fit cannot mend them, for it only moves a vertex along the surface's normal. Around each such place the quads are drawn even (every vertex toward the middle of its neighbours) and laid back
    on the surface, round after round, until none is folded. Returns the points, and how many quads were folded at first and at last; if evening them did not make them fewer, nothing is changed."""
    import numpy as np
    from scipy.spatial import cKDTree
    given = np.array(points, dtype=np.float64)
    points = given.copy()
    tree = cKDTree(sample_pos)
    sides = np.sort(np.vstack([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), axis=1)
    owner = np.tile(np.arange(len(quads)), 4)
    order = np.lexsort((sides[:, 1], sides[:, 0]))
    sides, owner = sides[order], owner[order]
    shared = np.flatnonzero((sides[1:] == sides[:-1]).all(axis=1))
    joined = np.c_[owner[shared], owner[shared + 1]]
    # (between the wrists and above the ankles: hands and feet keep their own tight folds)
    middle = points[quads].mean(axis=1)
    where = (np.abs(middle[:, 0] - marks['center_x']) < marks['wrist_reach']) & (middle[:, 2] > marks['ankle'])
    bad = folded_quads(points, quads, tree, sample_nrm, joined, where)
    first = int(bad.sum())
    if not first:
        return given, 0, 0
    pairs = np.unique(sides, axis=0)
    count = np.bincount(pairs.ravel(), minlength=len(points)).astype(np.float64)[:, None]
    for _ in range(rounds):
        # the folded quads' corners and three rings of quads around them: room for the fold to be let out
        loose = np.zeros(len(points), bool)
        loose[quads[bad].ravel()] = True
        for _ in range(3):
            loose[quads[loose[quads].any(axis=1)].ravel()] = True
        ids = np.flatnonzero(loose)
        for _ in range(4):
            total = np.zeros_like(points)
            np.add.at(total, pairs[:, 0], points[pairs[:, 1]])
            np.add.at(total, pairs[:, 1], points[pairs[:, 0]])
            points[ids] = 0.5 * points[ids] + 0.5 * (total / np.maximum(count, 1.0))[ids]
        # and back onto the surface, along the normal of its nearest point (never sideways: that would draw the fold shut again)
        near = tree.query(points[ids], workers=-1)[1]
        points[ids] -= ((points[ids] - sample_pos[near]) * sample_nrm[near]).sum(axis=1, keepdims=True) * sample_nrm[near]
        bad = folded_quads(points, quads, tree, sample_nrm, joined, where)
        if not bad.any():
            break
    last = int(bad.sum())
    return (points, first, last) if last < first else (given, first, first)


def write_quad_snapshot(path, points, quads):
    """Write a geometry snapshot without modifying the solver arrays."""
    with open(path, 'w') as target:
        target.write(''.join(f'v {x!r} {y!r} {z!r}\n' for x, y, z in points.tolist()))
        target.write(''.join(f'f {a + 1} {b + 1} {c + 1} {d + 1}\n' for a, b, c, d in quads.tolist()))

def soften(a):
    """The sculpt as Retopo fits its quads to it and Texture bakes its normal map from it: the pockets under what she wears closed over, and the body's skin drawn soft. The shape model
    carves abs, cords and streaks into every figure, whatever its picture shows; they are taken off between the chin, the wrists and the ankles, and the forms stay. soften 0 to 1 says
    how much (0 leaves the skin as the sculpt has it); seal false leaves the pockets open. What cannot be done is left undone and the sculpt passed on: this step never stops a run."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    strength = min(max(float(a.get('soften', 1.0)), 0.0), 1.0)
    now = source
    sealed = {}
    if a.get('seal', True):
        try:
            clock = time.time()
            blender('seal_sculpt.py', {'mesh': source, 'out': f'{OUT}/sealed.glb', 'report': f'{OUT}/sealed.json', **{key: a[key] for key in ('sealVoxel', 'sealReach') if key in a}}, 'Closing the pockets')
            with open(f'{OUT}/sealed.json') as file:
                sealed = json.load(file)
            os.remove(f'{OUT}/sealed.json')
            if os.path.exists(f'{OUT}/sealed.glb'):
                now = f'{OUT}/sealed.glb'
            log(f"{sealed.get('sealedFaces', 0)} faces of pockets under what she wears closed with {sealed.get('sealedMouths', 0)} caps, {sealed.get('spikes', 0)} spikes taken off ({sealed.get('spikesLeft', 0)} left) [{time.time() - clock:.1f}s]")
        except Exception as error:
            log(f'The pockets were left open: {error}')
            sealed = {'left': str(error)[:300]}
    done = {'softened': 0.0, 'strength': strength}
    if strength > 0:
        say('Drawing the body soft', 0, 1)
        try:
            sys.path.insert(0, TOOLS)
            import relief
            settings = {key: a[key] for key in ('wave', 'grain', 'reach', 'cell', 'even') if isinstance(a.get(key), (int, float)) and not isinstance(a.get(key), bool)}
            done = relief.soften_glb(now, f'{OUT}/mesh.glb', strength, **settings)
            log(f"The body drawn soft: {done['softened'] * 100:.0f}% of the surface, moved {done['movedMean'] * 100:.3f}% of the height on average and {done['movedMost'] * 100:.2f}% at most")
        except Exception as error:
            log(f'The body was left as the sculpt has it: {error}')
            done = {'softened': 0.0, 'strength': strength, 'left': str(error)[:300]}
    if not done.get('softened'):
        shutil.copyfile(now, f'{OUT}/mesh.glb')
    if os.path.exists(f'{OUT}/sealed.glb'):
        os.remove(f'{OUT}/sealed.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'soft': done, 'sealed': sealed}})


# The quads QuadWild lays at a scale go with that scale to the power -1.95 (two runs of one figure: 53366 quads at 0.416, 93969 at 0.311). With the usual density warp (head and hands x3, feet x2.5) the four
# figures measured so far came to 84, 86, 89 and 94 thousand quads at a scale of 0.311, whatever their size: that is the calibration
QUAD_EXPONENT = 1.95
QUAD_AT_REFERENCE = (88000.0, 0.311)


def retopo_initial_scale(settings, triangles, target):
    """Use an explicit calibrated QuadWild scale when provided; else the one the asked count predicts, so the first pass lands within a tenth of it."""
    value = settings.get('initialScale')
    if value is None:
        quads, scale = QUAD_AT_REFERENCE
        return scale * (quads / max(target, 1)) ** (1 / QUAD_EXPONENT)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('initialScale must be a finite positive number.')
    return float(value)

def retopo(a):
    """Hero quads, 15 to 40k: QuadWild-BiMDF told which lines to follow (the rings around the joints, eyes and mouth, and the long creases), fitted back to the source; or CurioMesh's Animation use."""
    mesh = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    faces = int(a.get('faces', 40000))
    began = time.time()
    def curiomesh(extra_files=None, extra_metrics=None):
        run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python', '/opt/curiomesh/skills/curiomesh-retopo/scripts/curiomesh_run.py', '--', mesh, '--use', 'ANIMATION', '--detail', str(a.get('detail', 1.5)), '--reduce-to', str(faces), '--out', f'{OUT}/quads.obj', '--report', f'{OUT}/report.json', '--addon', '/opt/curiomesh/curiomesh'], 'CurioMesh retopology')
        report = json.load(open(f'{OUT}/report.json'))
        blender('quads_to_glb.py', {'obj': f'{OUT}/quads.obj', 'glb': f'{OUT}/mesh.glb'}, 'Saving')
        result({'files': {'mesh': 'mesh.glb', 'quads': 'quads.obj', **(extra_files or {})}, 'metrics': {'faces': report.get('faces'), 'quadShare': round((report.get('quad_pct') or 0) / 100, 4), 'viewChanged': report.get('view_changed_pct'), 'verdict': report.get('verdict'), 'seconds': report.get('seconds'), **(extra_metrics or {})}})

    if a.get('method', 'quadwild') == 'curiomesh':
        curiomesh()
        return
    # a piece of clothing: one open surface, its openings are meant, and no joints or face to guide it
    piece = bool(a.get('piece'))
    rings = _face_rings(mesh) if a.get('faceRings', True) and not piece else None
    # fitted to the clean surface: the normal map carries the refined detail. Fitting to the refined mesh itself keeps its noise and holes in the quads
    high = f"{IN}/{a.get('high', 'high.glb')}"
    import numpy as np
    from scipy.spatial import cKDTree
    import flowtool
    tool = flowtool.find_tool('/opt/quadwild')
    if tool is None:
        raise RuntimeError('QuadWild-BiMDF is not in the image.')

    def open_loops(quads):
        """The loops of open edges, longest first. Small gaps get closed afterwards; a patch QuadWild could not solve leaves a big one, and a big one is worse than a face count that is off."""
        rows = np.vstack([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
        keys, counts = np.unique(np.sort(rows, axis=1), axis=0, return_counts=True)
        following = {}
        for first, second in keys[counts == 1].tolist():
            following.setdefault(first, []).append(second)
            following.setdefault(second, []).append(first)
        seen, loops = set(), []
        for start in following:
            if start in seen:
                continue
            stack, loop = [start], []
            seen.add(start)
            while stack:
                at = stack.pop()
                loop.append(at)
                for other in following[at]:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            loops.append(loop)
        return sorted(loops, key=len, reverse=True)

    # one shot: a mesh QuadWild cannot lay out, or lays out with a patch left open (it is then closed with a plate of triangles), is prepared again smoother and with gentler sizes.
    # The first layout without a big hole is taken; failing that the one with the smallest; and when QuadWild makes nothing at all another method takes over. The step always ends with quads
    first = {'smooth': int(a.get('smooth', 20)), 'head': float(a.get('headScale', 2.2)), 'hand': float(a.get('handScale', 1.8)), 'foot': float(a.get('footScale', 1.0))}
    plans = [first,
             {'smooth': max(first['smooth'] * 2, 40), 'head': min(first['head'], 2.2), 'hand': min(first['hand'], 1.8), 'foot': min(first['foot'], 1.0)},
             {'smooth': max(first['smooth'] * 4, 80), 'head': min(first['head'], 1.6), 'hand': min(first['hand'], 1.4), 'foot': 1.0}]
    best = None
    best_score = None
    info = None
    for number, plan in enumerate(plans):
        blender('retopo_prepare.py', {'mesh': mesh, 'high': high if a.get('fitHigh') and os.path.exists(high) else None, 'out': OUT, 'faceLandmarks': rings, 'working': a.get('working', 240000), 'smooth': plan['smooth'], 'rings': 'none' if piece else a.get('rings', 'all'), 'piece': piece, 'seal': a.get('seal', not (a.get('fitHigh') and os.path.exists(high)))}, 'Preparing the mesh' if not number else 'Preparing the mesh again, smoother')
        data = np.load(f'{OUT}/prepared.npz')
        info = json.load(open(f'{OUT}/prepared.json'))
        log(f'[retopo {time.time() - began:.1f}s] prepared')
        log(f"Guide lines: {info['guideEdges']} edges; {info.get('sealedFaces', 0)} faces of pockets under what she wears closed with {info.get('sealedMouths', 0)} caps")
        points, tris, guides = data['points'], data['tris'], [tuple(item) for item in data['lines'].tolist()]
        creases = flowtool.creases(points, tris)
        # QuadWild's quads are one size everywhere. The face and hands need them smaller: they go through it enlarged, and come back
        warp = None if piece else Warp(info['marks'], plan['head'], plan['hand'], plan['foot'], points)
        if warp:
            log(f"Sizes: head x{warp.head}, hands x{warp.hand}, feet {[round(item[1], 2) for item in warp.ankles.values()]}")
            points = warp.forward(points)
        lines = list({(k, t, s): None for k, t, s in guides + creases})
        scale = retopo_initial_scale(a, len(tris), faces)
        say('QuadWild-BiMDF', number, len(plans))
        wild = QuadWildRun(tool, points, tris, lines, bool(a.get('remesh', True)))
        try:
            found = wild.solve(round(scale, 3))
            if found is None:
                log(f'Try {number + 1}: scale {scale:.3f} came back empty')
                continue
            _quadwild.solver = wild.solver
            loops = [] if piece else open_loops(found[1])
            hole = len(loops[0]) if loops else 0
            log(f'Try {number + 1}: scale {scale:.3f}, {len(found[1])} quads (reference {len(found[1]) * (scale / QUAD_AT_REFERENCE[1]) ** QUAD_EXPONENT:.0f}), the biggest hole has {hole} edges, solved with {wild.solver}')
            score = (hole if hole > 24 else 0, abs(len(found[1]) - faces))
            if score[0] == 0 and a.get('initialScale') is None and abs(len(found[1]) - faces) > float(a.get('countTolerance', 0.1)) * faces:
                # a clean layout off the asked count: the count goes with one over the square of the scale, so the quads of the same patches again at the scale that count asks for (the patches are kept)
                tuned = scale * (len(found[1]) / max(faces, 1)) ** (1 / QUAD_EXPONENT)
                say('QuadWild-BiMDF at the asked size', number, len(plans))
                again = wild.solve(round(tuned, 3))
                if again is not None:
                    loops_again = [] if piece else open_loops(again[1])
                    hole_again = len(loops_again[0]) if loops_again else 0
                    score_again = (hole_again if hole_again > 24 else 0, abs(len(again[1]) - faces))
                    log(f'Try {number + 1}, sized: scale {tuned:.3f}, {len(again[1])} quads, the biggest hole has {hole_again} edges')
                    if score_again < score:
                        found, score, scale, hole = again, score_again, tuned, hole_again
                        _quadwild.solver = wild.solver
        finally:
            wild.close()
        if best is None or score < best_score:
            # everything the fit after this needs, as this layout was made
            best, best_score = found, score
            kept = {'data': {name: data[name] for name in ('sample_pos', 'sample_nrm', 'sample_area')}, 'info': info, 'warp': warp, 'creases': creases, 'scale': scale, 'plan': plan, 'solver': getattr(_quadwild, 'solver', 'flow.txt'), 'hole': hole}
        if score[0] == 0:
            break
    if best is not None:
        data, info, warp, creases, initial_scale, plan = kept['data'], kept['info'], kept['warp'], kept['creases'], kept['scale'], kept['plan']
        _quadwild.solver = kept['solver']
        # the prepared arrays on disk are the last plan's: the page and the next steps read the marks of the layout that was kept
    if best is None:
        if piece:
            result({'ok': False, 'error': 'QuadWild-BiMDF made nothing from this piece.'})
            return
        log('QuadWild-BiMDF could not lay this mesh out: CurioMesh makes the quads')
        if info:
            with open(f'{OUT}/marks.json', 'w') as file:
                json.dump(info['marks'], file)
        for name in ('prepared.npz', 'prepared.json', 'face.png', 'face.json', 'face_pixels.json', 'face_landmarks.json'):
            if os.path.exists(f'{OUT}/{name}'):
                os.remove(f'{OUT}/{name}')
        curiomesh({'marks': 'marks.json'} if info else None, {'method': 'curiomesh', 'quadwildFailed': True, 'target': faces, **({'marks': info['marks']} if info else {})})
        return
    where, quads = best
    write_quad_snapshot(f'{OUT}/quadwild-raw.obj', where, quads)
    if warp:
        where = warp.back(where)
    write_quad_snapshot(f'{OUT}/quadwild-prefit.obj', where, quads)
    with open(f'{OUT}/quadwild-diagnostics.json', 'w') as diagnostic:
        json.dump({'raw': {'file': 'quadwild-raw.obj', 'frame': 'QuadWild density-warped Blender Z-up'},
                   'preFit': {'file': 'quadwild-prefit.obj', 'frame': 'source Blender Z-up after inverse density warp'},
                   'final': {'file': 'quads.obj', 'frame': 'source Blender Z-up after fitting'}}, diagnostic, indent=2)

    def nearest(targets, queries):
        return cKDTree(targets).query(queries, workers=-1)[1]

    log(f'[retopo {time.time() - began:.1f}s] quads found')
    say('Fitting to the source', 1, 2)
    sample_pos, sample_nrm, sample_area = data['sample_pos'], data['sample_nrm'], data['sample_area']
    for _ in range(flowtool.FIT_ROUNDS):
        where = flowtool.fit_vertices(where, quads, sample_pos, sample_nrm, sample_area, nearest(where, sample_pos))
    for round_index in range(flowtool.NORMAL_ROUNDS):
        where = flowtool.fit_normals(where, quads, sample_pos, sample_nrm, sample_area, nearest)
        if round_index % 3 == 2:
            where = flowtool.fit_vertices(where, quads, sample_pos, sample_nrm, sample_area, nearest(where, sample_pos))
    folds = (0, 0)
    if not piece and a.get('unfold', True):
        say('Letting out the folds', 2, 2)
        where, *folds = relax_folds(where, quads, sample_pos, sample_nrm, info['marks'])
        log(f'{folds[0]} quads lay folded over their neighbours; {folds[1]} still do after they were drawn even')
    if piece:
        # QuadWild leaves an open edge in teeth a quad wide: a hem or a cuff is a line. Each point of the edge moves along it, and the row behind follows
        rows = np.vstack([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
        keys, seen = np.unique(np.sort(rows, axis=1), axis=0, return_counts=True)
        rim = keys[seen == 1]
        if len(rim):
            where = np.array(where, dtype=np.float64)
            on_rim = np.zeros(len(where), bool)
            on_rim[rim.ravel()] = True
            behind = np.zeros(len(where), bool)
            touching = on_rim[keys[:, 0]] | on_rim[keys[:, 1]]
            behind[keys[touching].ravel()] = True
            behind &= ~on_rim
            along_count = np.bincount(rim.ravel(), minlength=len(where)).astype(np.float64)[:, None]
            all_count = np.bincount(keys.ravel(), minlength=len(where)).astype(np.float64)[:, None]
            for _ in range(int(a.get('hemRounds', 40))):
                along = np.zeros_like(where)
                np.add.at(along, rim[:, 0], where[rim[:, 1]])
                np.add.at(along, rim[:, 1], where[rim[:, 0]])
                where[on_rim] = (0.5 * where + 0.5 * along / np.maximum(along_count, 1.0))[on_rim]
                total = np.zeros_like(where)
                np.add.at(total, keys[:, 0], where[keys[:, 1]])
                np.add.at(total, keys[:, 1], where[keys[:, 0]])
                where[behind] = (0.7 * where + 0.3 * total / np.maximum(all_count, 1.0))[behind]
            log(f'{int(on_rim.sum())} points on the piece\'s open edges, drawn straight')
    log(f'[retopo {time.time() - began:.1f}s] fitted and unfolded')
    write_quad_snapshot(f'{OUT}/quads.obj', where, quads)
    blender('quads_to_glb.py', {'obj': f'{OUT}/quads.obj', 'glb': f'{OUT}/mesh.glb', 'fill': not piece, 'source': mesh, 'metrics': f'{OUT}/retopo-metrics.json' if not piece else None}, 'Saving')
    for name in ('prepared.npz', 'prepared.json', 'face.png', 'face.json', 'face_pixels.json', 'face_landmarks.json'):
        if os.path.exists(f'{OUT}/{name}'):
            os.remove(f'{OUT}/{name}')
    with open(f'{OUT}/marks.json', 'w') as file:
        json.dump(info['marks'], file)
    topology = json.load(open(f'{OUT}/retopo-metrics.json')) if not piece else {}
    result({'files': {'mesh': 'mesh.glb', 'quads': 'quads.obj', 'marks': 'marks.json', 'rawQuads': 'quadwild-raw.obj', 'preFitQuads': 'quadwild-prefit.obj', 'quadDiagnostics': 'quadwild-diagnostics.json'}, 'metrics': {**topology, 'faces': len(quads), 'target': faces, 'initialScale': initial_scale, 'guideEdges': info['guideEdges'], 'faceRings': info['faceRings'], 'sealedFaces': info.get('sealedFaces', 0), 'spikes': info.get('spikes', 0), 'spikesLeft': info.get('spikesLeft', 0), 'foldedQuads': folds[0], 'foldedQuadsLeft': folds[1], 'sealedMouths': info.get('sealedMouths', 0), 'creases': len(creases), 'marks': info['marks'], 'solver': getattr(_quadwild, 'solver', 'flow.txt'), 'preparedSmooth': plan['smooth']}})


def uv(a):
    """Hero UVs: seams from the measured body, Minimum Stretch, Pack Islands; the layout is measured and any overlap is said."""
    name = a.get('mesh', 'quads.obj')
    if not os.path.exists(f'{IN}/{name}'):
        name = 'mesh.glb'
    marks = f'{IN}/marks.json' if os.path.exists(f'{IN}/marks.json') else None
    blender('uv.py', {**a, 'mesh': f'{IN}/{name}', 'marks': marks, 'out': OUT, 'method': a.get('method', 'MINIMUM_STRETCH'), 'margin': a.get('margin', 0.004)}, 'Unwrapping')
    metrics = json.load(open(f'{OUT}/uv.json'))
    if metrics.get('quality', {}).get('accepted', True):
        os.remove(f'{OUT}/uv.json')
    result({'files': {'mesh': 'mesh.glb', 'quads': 'quads.obj'}, 'metrics': metrics})


def uv_preserve(a):
    """Measure authored UVs without changing the input asset."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    blender('anatomy/uv_preserve.py', {'mesh': source, 'output': f'{OUT}/uv.json', 'layouts': f'{OUT}/uv-layouts.json'}, 'Validating authored UVs')
    with open(f'{OUT}/uv.json') as file:
        metrics = json.load(file)
    with open(f'{OUT}/uv-layouts.json') as file:
        layouts = json.load(file)
    pictures = []
    for index, layout in enumerate(layouts):
        picture = Image.new('RGB', (512, 512), (24, 24, 28))
        draw = ImageDraw.Draw(picture)
        for triangle in layout['triangles']:
            points = [(round(u * 511), round((1 - v) * 511)) for u, v in triangle]
            draw.line(points + points[:1], fill=(120, 200, 255), width=1)
        path = f'{OUT}/uv-material-{index}.png'
        picture.save(path)
        pictures.append(path)
    if pictures:
        tile(pictures, min(3, len(pictures)), f'{OUT}/uv-materials.jpg', 512, labels=[layout['material'] for layout in layouts])
    shutil.copyfile(source, f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb', **({'uvMaterials': 'uv-materials.jpg'} if pictures else {})}, 'metrics': metrics})


def detail(a):
    """What the refined detail will look like on the retopo mesh: a quick normal bake of the high copy onto it, on a clay skin, as the page's light copy."""
    started = time.time()
    size = int(a.get('size', 2048))
    blender('detail_preview.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'high': f"{IN}/{a.get('high', 'high.glb')}", 'out': OUT, 'size': size, 'samples': a.get('samples', 4), 'margin': a.get('margin', 0.003)}, 'Baking the detail')
    say('Making the light copy', 1, 1)
    light_copy(f'{OUT}/detail.glb', f'{OUT}/viewer.glb', '')
    os.remove(f'{OUT}/detail.glb')
    result({'files': {'viewer': 'viewer.glb', 'detail': 'detail.png'}, 'metrics': {'detailSize': size, 'detailSeconds': round(time.time() - started, 1)}})


def guides(a):
    """A quick 3D guess of the person as depth from Pixal3D's four cameras: what the views are drawn over, so they cannot disagree."""
    size = int(a.get('size', 2048))
    side = float(a.get('sideElevation', 0))
    color = bool(a.get('color', False))
    aligned = bool(a.get('aligned'))
    blender('guide_views.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': OUT, 'size': size, 'sideElevation': side, 'color': color, 'background': str(a.get('background') or '#ffffff'), 'aligned': aligned, 'silhouette': f'{IN}/front_alpha.png' if aligned and os.path.exists(f'{IN}/front_alpha.png') else None}, 'Drawing the guides')
    names = [f'{OUT}/guide_{name}.png' for name, _, _, _ in VIEWS]
    tile(names, 4, f'{OUT}/guides.jpg')
    files = {**{f'guide{name[0].upper()}{name[1:]}': f'guide_{name}.png' for name, _, _, _ in VIEWS}, 'guides': 'guides.jpg'}
    # the coloured guess from each camera: what each view is redrawn from
    if color:
        for name, _, _, _ in VIEWS:
            if os.path.exists(f'{OUT}/color_{name}.png'):
                files[f'color{name[0].upper()}{name[1:]}'] = f'color_{name}.png'
        if os.path.exists(f'{OUT}/colors.jpg'):
            files['colors'] = 'colors.jpg'
    result({'files': files, 'metrics': {'guideSize': size, 'sideElevation': side, 'colored': color}})




def toe_repair(a):
    """Cut toe webs on a retained source, refusing changes outside the toe region."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(source):
        raise ValueError('The source mesh is missing.')
    shutil.copyfile(source, f'{OUT}/original.glb')
    blender('toes/repair.py', {'mesh': source, 'out': OUT}, 'Separating the toe webs')
    with open(f'{OUT}/toe-repair.json') as report:
        data = json.load(report)
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'toeReport': 'toe-repair.json'},
            'metrics': {'toeRepair': data}})




def forefoot_fit(a):
    """Produce a forefoot fit for inspection, never a final mesh."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(source):
        raise ValueError('The source mesh is missing.')
    shutil.copyfile(source, f'{OUT}/original.glb')
    blender('toes/forefoot_fit.py', {'mesh': source, 'out': OUT, 'bridge': bool(a.get('bridge', False)), 'paint': bool(a.get('paint', False)), 'crossingFocus': a.get('crossingFocus'), 'tangentRing': bool(a.get('tangentRing', False)), 'cutFraction': a.get('cutFraction', .55), 'shadeOnly': bool(a.get('shadeOnly', False))}, 'Fitting experimental forefeet')
    with open(f'{OUT}/forefoot-fit.json') as stream:
        report = json.load(stream)
    files = {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'forefootFit': 'forefoot-fit.json'}
    if a.get('bridge') and a.get('paint'):
        sys.path.insert(0, f'{TOOLS}/toes')
        from forefoot_assemble import assemble
        diagnostic = f'{OUT}/unassembled.glb'
        os.replace(f'{OUT}/mesh.glb', diagnostic)
        report['assembly'] = assemble(source, diagnostic, report, f'{OUT}/mesh.glb')
        with open(f'{OUT}/forefoot-fit.json', 'w') as stream:
            json.dump(report, stream, indent=2)
        files['unassembledShape'] = 'unassembled.glb'
    for side in ('Left', 'Right'):
        name = f'foot{side}.jpg'
        tile([f'{OUT}/foot{side}Original.png', f'{OUT}/foot{side}Candidate.png'], 2, f'{OUT}/{name}', cell=768, labels=['Original', 'Experimental fit'])
        files['foot' + side] = name
        if a.get('paint'):
            files['paintFoot' + side] = f'foot{side}Painted.png'
    result({'files': files, 'metrics': {'forefootFit': report}})


def forefoot_roughness(a):
    """Create a reversible material-only forefoot roughness variant."""
    details = f"{IN}/{a.get('report', 'forefoot-fit.json')}"
    if not os.path.exists(details):
        raise ValueError('The forefoot report is missing.')
    with open(details) as stream:
        report = json.load(stream)
    sys.path.insert(0, f'{TOOLS}/toes')
    from forefoot_roughness import finish
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    if not os.path.exists(source):
        from forefoot_assemble import assemble
        original = f"{IN}/{a.get('source', 'source.glb')}"
        candidate = f"{IN}/{a.get('candidate', 'candidate.glb')}"
        if not os.path.exists(original) or not os.path.exists(candidate):
            raise ValueError('The source and fitted candidate are missing.')
        source = f'{OUT}/original.glb'
        assembly = assemble(original, candidate, report, source)
    else:
        shutil.copyfile(source, f'{OUT}/original.glb')
        assembly = None
    metrics = finish(source, report, f'{OUT}/mesh.glb', float(a.get('roughness', .8)))
    if assembly is not None:
        metrics['assembly'] = assembly
    with open(f'{OUT}/forefoot-roughness.json', 'w') as stream:
        json.dump(metrics, stream, indent=2)
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'forefootRoughness': 'forefoot-roughness.json'},
            'metrics': {'forefootRoughness': metrics}})


def forefoot_transition(a):
    """Create a reversible local foot roughness/normal transition."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    details = f"{IN}/{a.get('report', 'forefoot-fit.json')}"
    if not os.path.exists(source) or not os.path.exists(details):
        raise ValueError('The roughness-finished foot mesh or its fit report is missing.')
    shutil.copyfile(source, f'{OUT}/original.glb')
    with open(details) as stream:
        report = json.load(stream)
    sys.path.insert(0, f'{TOOLS}/toes')
    from forefoot_transition import finish
    metrics = finish(source, report, f'{OUT}/mesh.glb', int(a.get('resolution', 2048)))
    with open(f'{OUT}/forefoot-transition.json', 'w') as stream:
        json.dump(metrics, stream, indent=2)
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'forefootTransition': 'forefoot-transition.json'},
            'metrics': {'forefootTransition': metrics}})


def forefoot_fair(a):
    """Fair only the graft-connected foot junction, retaining the source mesh."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    details = f"{IN}/{a.get('report', 'forefoot-fit.json')}"
    if not os.path.exists(source) or not os.path.exists(details):
        raise ValueError('The textured source or forefoot fit report is missing.')
    shutil.copyfile(source, f'{OUT}/original.glb')
    blender('toes/forefoot_fair.py', {'mesh': source, 'report': details, 'out': OUT,
            'maximum': a.get('maximum', .0005), 'width': a.get('width', .012),
            'iterations': a.get('iterations', 4)}, 'Fairing the foot junction')
    with open(f'{OUT}/forefoot-fair.json') as stream:
        report = json.load(stream)
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'forefootFair': 'forefoot-fair.json'},
            'metrics': {'forefootFair': report}})


def surface_inspect(a):
    """Compare the same cameras under PBR, normal-free, albedo and clay shading."""
    with tempfile.TemporaryDirectory(prefix='aistudio-surface-inspect-') as folder:
        blender('surface_inspect.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': folder,
                'size': int(a.get('size', 1024)), 'samples': int(a.get('samples', 8))}, 'Comparing surface shading')
        with open(os.path.join(folder, 'surface-inspection.json')) as source:
            info = json.load(source)
        files = {}
        labels = {'pbr': 'PBR', 'normalOff': 'normal map off', 'albedoOnly': 'albedo only',
                  'metallicZero': 'metallic zero', 'roughnessHigh': 'roughness 0.8',
                  'smoothNormalOff': 'smooth normals, map off', 'smoothClay': 'smooth clay'}
        for role, pictures in info['files'].items():
            name = f'{role}.jpg'
            picture_modes = info.get('fileModes', {}).get(role, info['modes'][:len(pictures)])
            tile(pictures, len(pictures), f'{OUT}/{name}', cell=512, labels=[labels[mode] for mode in picture_modes])
            files[role] = name
            if role in ('surfaceHeadQuarter', 'surfaceChestDetail', 'surfaceFootLeft', 'surfaceFootRight'):
                for mode, picture in zip(picture_modes, pictures):
                    individual_role = role + mode[0].upper() + mode[1:]
                    individual_name = individual_role + '.png'
                    shutil.copyfile(picture, f'{OUT}/{individual_name}')
                    files[individual_role] = individual_name
        for role, picture in info.get('backTrace', {}).items():
            name = role + '.png'
            shutil.copyfile(picture, f'{OUT}/{name}')
            files[role] = name
        info['files'] = files
        with open(f'{OUT}/surface-inspection.json', 'w') as target:
            json.dump(info, target, indent=2)
        files['surfaceInspection'] = 'surface-inspection.json'
    result({'files': files, 'metrics': {'surfaceInspection': {'modes': info['modes'], 'renderDevice': info['renderDevice'],
            'normalInputLinks': info['normalInputLinks'], 'sourceModified': False}}})

def toe_polish(a):
    """Shallow recorded toe webs on the selected textured mesh without repainting."""
    source = f"{IN}/{a.get('mesh', 'mesh.glb')}"
    report = f"{IN}/{a.get('report', 'toe-repair.json')}"
    if not os.path.exists(source) or not os.path.exists(report):
        raise ValueError('The textured mesh or its matching toe report is missing.')
    shutil.copyfile(source, f'{OUT}/original.glb')
    blender('toes/polish.py', {'mesh': source, 'report': report, 'out': OUT, 'depthFraction': a.get('depthFraction', .35)}, 'Softening toe webs')
    with open(f'{OUT}/toe-polish.json') as file:
        data = json.load(file)
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'toePolish': 'toe-polish.json', 'toeReport': 'toe-report-shallow.json'},
            'metrics': {'toePolish': data}})

def toe_check(a):
    """Recheck sampled toe-web openings after Retopo or Texture."""
    blender('toes/check.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'report': f"{IN}/{a.get('report', 'toe-repair.json')}", 'out': OUT}, 'Checking toe webs')
    with open(f'{OUT}/toe-check.json') as report:
        data = json.load(report)
    result({'files': {'toeCheck': 'toe-check.json'}, 'metrics': {'toeCheck': data}})

def orbit_guide(a):
    """Render a proxy-only depth orbit and compare its first silhouette to the concept."""
    import numpy as np
    from PIL import ImageFilter
    size, count = 768, 73
    blender('orbit_guide.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'out': OUT, 'size': size, 'frames': count, 'profileElevationDegrees': a.get('profileElevationDegrees', 0)}, 'Rendering proxy depth orbit')
    front_path = f"{IN}/{a.get('front', 'front.png')}"
    alpha_path = f"{IN}/{a.get('alpha', 'front_alpha.png')}"
    with Image.open(front_path) as image:
        front = image.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    with Image.open(alpha_path) as image:
        reference = image.convert('L').resize((size, size), Image.Resampling.LANCZOS)
    with Image.open(f'{OUT}/depth/000.png') as image:
        guide = image.convert('L')
    ref_mask = np.asarray(reference) >= 128
    guide_mask = np.asarray(guide) >= 16
    if not ref_mask.any() or not guide_mask.any():
        raise ValueError('The concept or proxy has an empty foreground.')
    intersection = int(np.count_nonzero(ref_mask & guide_mask))
    union = int(np.count_nonzero(ref_mask | guide_mask))
    iou = intersection / union
    reference_covered = intersection / int(ref_mask.sum())
    proxy_covered = intersection / int(guide_mask.sum())
    # Outline only: the concept remains visible for face, hands and feet review.
    def outline(mask):
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        return np.asarray(image.filter(ImageFilter.MaxFilter(5))) > np.asarray(image.filter(ImageFilter.MinFilter(5)))
    overlay = np.asarray(front).copy()
    overlay[outline(ref_mask)] = [255, 60, 60]
    overlay[outline(guide_mask)] = [40, 220, 255]
    Image.fromarray(overlay).save(f'{OUT}/guide-overlay.png')
    metrics = {'silhouetteIoU': round(iou, 4), 'conceptCovered': round(reference_covered, 4), 'proxyCovered': round(proxy_covered, 4),
               'guideAlignmentAccepted': iou >= 0.75 and reference_covered >= 0.85 and proxy_covered >= 0.85,
               'alignmentThresholds': {'silhouetteIoU': 0.75, 'conceptCovered': 0.85, 'proxyCovered': 0.85},
               'guideOnly': True, 'guideFrames': count, 'guideSize': size}
    result({'files': {'sheet': 'guide-overlay.png', 'guideCameras': 'guide-cameras.json', **{f'guideFrame{index}': f'depth/{index:03d}.png' for index in range(count)}}, 'metrics': metrics})

def clip(a):
    """A clip: the sheet of frames Bit looks at and the page's light copy."""
    source = f"{IN}/{a.get('clip', 'clip.glb')}"
    os.makedirs(f'{OUT}/_clip', exist_ok=True)
    blender('clip_sheet.py', {'clip': source, 'out': f'{OUT}/_clip', 'frames': a.get('frames', 8),
            **({'take': a['take']} if a.get('take') else {}), **({'head': True} if a.get('head') else {}),
            **({'headFollow': True} if a.get('headFollow') else {}),
            **({'bodyVideo': True, 'floorHeight': a.get('floorHeight'), 'videoFps': a.get('videoFps', 24)} if a.get('bodyVideo') else {}),
            **({'video': True, 'audio': f"{IN}/{a.get('audio', 'line.wav')}", 'videoFps': a.get('videoFps', 24)} if a.get('video') else {})}, 'Rendering the clip')
    info = json.load(open(f'{OUT}/_clip/clip.json'))
    tile(info['files'], 4, f'{OUT}/sheet.jpg', 384)
    files = {'sheet': 'sheet.jpg'}
    if info.get('headFiles'):
        tile(info['headFiles'], 4, f'{OUT}/speechHead.jpg', 512,
             labels=[f"{'head follow ' if info.get('headFollow') else ''}{seconds:.2f}s" for seconds in info['sampleSeconds']])
        files['speechHead'] = 'speechHead.jpg'
    if info.get('video'):
        name = 'motionPreview' if a.get('bodyVideo') else 'speechPreview'
        shutil.copy2(info['video']['file'], f'{OUT}/{name}.mp4')
        files[name] = f'{name}.mp4'
    foot_info = None
    if a.get('footInspect'):
        if a.get('take'):
            raise ValueError('Foot inspection currently requires a single retained motion clip')
        blender('anatomy/foot_inspect.py', {'clip': source, 'out': f'{OUT}/_clip',
                **({'soma': f"{IN}/{a['soma']}"} if a.get('soma') else {})}, 'Inspecting foot contact')
        with open(f'{OUT}/_clip/foot.json', encoding='utf-8') as handle:
            foot_info = json.load(handle)
        tile(foot_info['files'], 2, f'{OUT}/footContact.jpg', 512, labels=foot_info['labels'])
        files['footContact'] = 'footContact.jpg'
    if not a.get('take'):
        # a clip is watched moving, from afar: smaller maps
        light_copy(source, f'{OUT}/viewer.glb', '', 2048)
        files['viewer'] = 'viewer.glb'
    shutil.rmtree(f'{OUT}/_clip')
    result({'files': files, 'metrics': {'firstFrame': info['first'], 'lastFrame': info['last'], 'fps': info['fps'],
            'take': info['take'], 'sampleSeconds': info['sampleSeconds'], 'morphTracks': info['morphTracks'],
            'headFollow': info.get('headFollow', False), 'connectedImport': info.get('connectedImport'),
            **({'footContact': {key: value for key, value in foot_info.items() if key not in ('files', 'labels')}} if foot_info else {}),
            **({'video': {key: value for key, value in info['video'].items() if key != 'file'}} if info.get('video') else {}),
            'renderDevice': info['renderDevice'], 'renderDevices': info['renderDevices'], 'renderSeconds': info['renderSeconds']}})


def wear(a):
    """The painted pieces go on the person. Inputs: person.glb, piece.glb, place.npy, labels.npy and pieces.json from the fit; hair_rig.npz (HairDeck's cards) for the hair as cards. Out: mesh.glb, springs.json."""
    exists = lambda name: f'{IN}/{name}' if os.path.exists(f'{IN}/{name}') else None
    arguments = {'person': f'{IN}/person.glb', 'place': exists('place.npy'), 'labels': exists('labels.npy'), 'pieces': exists('pieces.json'), 'cards': exists('hair_rig.npz'), 'name': a.get('name'), 'out': OUT,
                 **{key: a[key] for key in ('locks', 'hairBones', 'hairStiffness', 'earLine', 'skirtLocks', 'skirtBones', 'skirtStiffness', 'skirtHold', 'smooth', 'coverReach', 'openingMargin', 'coverMargin') if key in a}}
    arguments['piece'] = f'{IN}/piece.glb' if os.path.exists(f'{IN}/piece.glb') else None
    blender('wear.py', arguments, 'Putting it on')
    metrics = json.load(open(f'{OUT}/wear.json'))
    os.remove(f'{OUT}/wear.json')
    result({'files': {'mesh': 'mesh.glb', 'springs': 'springs.json', 'pieces': 'pieces.json'}, 'metrics': metrics})


def dress(a):
    """One outfit for the finished body (tools/dress.py): the body's glb (body.glb), its picture (body.png) and the picture dressed (picture.png), and the mask of each garment in it (masks/<name>.png); args `garments` [{name, kind, layer, parts, style}], `name`, `bodyRef`.
    Out: item.glb (the body's skeleton, each piece a skinned mesh), hide.png, sheet.jpg and the views it is made of, dress.json in the metrics."""
    masks = {os.path.basename(path).removesuffix('.png'): path for path in glob.glob(f'{IN}/masks/*.png')}
    views = [{'label': os.path.basename(folder), 'az': float((a.get('viewAz') or {}).get(os.path.basename(folder), 180)), 'picture': f'{folder}/picture.png',
              'masks': {os.path.basename(path).removesuffix('.png'): path for path in glob.glob(f'{folder}/masks/*.png')}} for folder in sorted(glob.glob(f'{IN}/views/*')) if os.path.exists(f'{folder}/picture.png')]
    blender('dress.py', {'body': f'{IN}/body.glb', 'picture': f'{IN}/picture.png', 'bodyPicture': f'{IN}/body.png', 'masks': masks, 'views': views, 'garments': a.get('garments', []), 'name': a.get('name', 'outfit'), 'bodyRef': a.get('bodyRef', {}),
                         'textureSize': a.get('textureSize', 2048), 'hideMargin': a.get('hideMargin', 4.0), 'out': OUT}, 'Making the outfit')
    metrics = json.load(open(f'{OUT}/dress.json'))
    os.remove(f'{OUT}/dress.json')
    for path in glob.glob(f'{OUT}/_*.png'):
        os.remove(path)
    files = {'item': 'item.glb', 'hide': 'hide.png'}
    if a.get('sheet', True) is not False:
        views = a.get('views') or [{'name': 'front', 'yaw': 0, 'look': 'full'}, {'name': 'side', 'yaw': 90, 'look': 'full'}, {'name': 'back', 'yaw': 180, 'look': 'full'}, {'name': 'three_quarter', 'yaw': 35, 'look': 'full', 'pitch': 10},
                                    {'name': 'upper', 'yaw': -25, 'look': 'chest', 'pitch': 6}, {'name': 'hips', 'yaw': 30, 'look': 'hips', 'pitch': 4}, {'name': 'feet', 'yaw': 40, 'look': 'feet', 'pitch': 12}, {'name': 'legs', 'yaw': 90, 'look': 'legs'}]
        wear_sheet({'views': views, 'size': a.get('size', 640), 'samples': a.get('samples', 24), 'items': [{'file': 'item.glb', 'hide': 'hide.png', 'dir': OUT}], 'folder': 'views'}, body=f'{IN}/body.glb', result_it=False)
        names = [view['name'] for view in views]
        tile([f'{OUT}/views/{name}.jpg' for name in names], 4, f'{OUT}/sheet.jpg', a.get('size', 640))
        files['sheet'] = 'sheet.jpg'
        for name in names:
            files[f'view {name}'] = f'views/{name}.jpg'
    result({'files': files, 'metrics': metrics})


def wear_sheet(a, body=None, result_it=True):
    """The items on the body as the viewer shows them (tools/wear_sheet.py): in body.glb (the finished body) and items/<n>.glb (+ items/<n>.png), args `views` [{name, yaw, pitch, look, pose, clip, frame}], `items` [{file, hide}] (files under /job/in unless `dir` says where), `folder`."""
    items = [{'glb': (f"{i['dir']}/{i['file']}" if i.get('dir') else f"{IN}/{i['file']}"), 'hide': (f"{i['dir']}/{i['hide']}" if i.get('dir') and i.get('hide') else f"{IN}/{i['hide']}" if i.get('hide') else None), **({'only': i['only']} if i.get('only') else {})} for i in a.get('items', [])]
    folder = a.get('folder', 'views')
    views = [{**v, 'clip': v['clip'] if os.path.isabs(v['clip']) else f"{IN}/{v['clip']}"} if v.get('clip') else v for v in a.get('views', [])]
    gpu = bool(glob.glob('/dev/nvidia[0-9]*'))
    blender('wear_sheet.py', {'body': body or f"{IN}/{a.get('body', 'body.glb')}", 'items': items, 'out': f'{OUT}/{folder}', 'size': a.get('size', 640), 'samples': a.get('samples', 24), 'views': views, 'cpu': not gpu or a.get('cpu', False), 'clay': a.get('clay', False)}, 'Rendering the item on the body')
    if result_it:
        # a rig camera's view (`canon`) is a picture to be edited, saved as PNG; the others are for a look
        extension = {view['name']: ('png' if view.get('canon') is not None else 'jpg') for view in a.get('views', [])}
        names = list(extension)
        looks = [name for name in names if extension[name] == 'jpg']
        files = {f'view {name}': f'{folder}/{name}.{extension[name]}' for name in names}
        if looks:
            tile([f'{OUT}/{folder}/{name}.jpg' for name in looks], min(4, max(1, len(looks))), f'{OUT}/sheet.jpg', a.get('size', 640))
            files['sheet'] = 'sheet.jpg'
        result({'files': files, 'metrics': {'views': names}})


def thin(a):
    """Cloth and hair with fewer triangles, all of them in one go: in `pieces/<name>.glb`, out `quads/<name>.glb`; args `faces` {name: budget}. They need no quads: they are not made to bend like a body, and QuadWild takes very long over their folds."""
    os.makedirs(f'{OUT}/quads', exist_ok=True)
    blender('thin.py', {'in': f'{IN}/pieces', 'out': f'{OUT}/quads', 'faces': a.get('faces', {}), 'default': a.get('default', 12000)}, 'Thinning the pieces')
    metrics = json.load(open(f'{OUT}/quads/thin.json'))
    os.remove(f'{OUT}/quads/thin.json')
    result({'files': {name: f'quads/{name}.glb' for name in metrics}, 'metrics': {'faces': metrics}})


def edit(a):
    """A finished character's mesh and paint changed without regenerating it: named ops and a script (tools/edit_character.py), checked against the file, drawn before and after. In mesh.glb; out mesh.glb, compare.jpg, report.json."""
    sys.path.insert(0, TOOLS)
    import edit_character
    files, metrics = edit_character.run(a, IN, OUT, log, lambda payload: blender('edit_render.py', payload, 'Drawing before and after'))
    result({'files': files, 'metrics': metrics})


def hold(a):
    """A finished prop goes on a bone of the person."""
    blender('hold.py', {'person': f'{IN}/person.glb', 'piece': f'{IN}/piece.glb', 'out': OUT, **{key: a[key] for key in ('name', 'socket', 'length', 'grip', 'turn', 'offset', 'height') if key in a}}, 'Putting it on its bone')
    metrics = json.load(open(f'{OUT}/wear.json'))
    os.remove(f'{OUT}/wear.json')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': metrics})


def hair_item(a):
    """A hair solid (from watertight's hairpiece) made a wardrobe item: unwrapped, painted from the views, skinned to the body's skeleton, written as item.glb."""
    sys.path.insert(0, TOOLS)
    import hair_item as made
    metrics = made.build(a, IN, OUT, blender, log, say)
    result({'files': {'item': 'item.glb', 'hide': 'hide.png', 'texture': 'texture.png', 'normal': 'normal.png'}, 'metrics': metrics})


def base(a):
    """The character itself: the parametric base (MPFB) fitted to the design and its pictures, rigged with authored weights, with its face shapes, eyes, teeth, tongue and underwear, as mesh.glb + base.json.
    Inputs: reference.png, portrait.png + portrait.json, sculpt.glb, design.json, args.json (any may be missing). Settings: probe (a script of the job's inputs to run in the same Blender session instead, for development)."""
    if a.get('probe'):
        blender(a['probe'] if a['probe'].startswith('base/') else f"../../job/in/{a['probe']}", {**a, 'out': OUT, 'in': IN, 'args': a}, 'Probing the base')
        return result({'files': {}, 'metrics': {'probe': a['probe']}})
    blender('base/build.py', {'in': IN, 'out': OUT, 'args': a}, 'Building the base')
    summary = json.load(open(f'{OUT}/base.json'))
    result({'files': {'mesh': 'mesh.glb', 'base': 'base.json'}, 'metrics': {**summary.get('summary', {}), 'seconds': summary.get('seconds', {})}})


def export(a):
    """The last step: the dressed character and everything made for it, as one finished package. FBX, GLB, USD and the .blend master; the hair and clothes stay separate objects on the one armature;
    every clip is an action (with the secondary motion of the chest, hair and skirts baked into it), every spoken line a Talk_<name> action of face shapes; bone names for the asked target.
    Inputs: mesh.glb; items/<n>.glb (+ items/<n>.png, the hide mask) for each worn item, listed in args.items [{file, hide, name, kind}]; clips/<name>.glb (+ clips.json: [{name, loop}]); springs.json, pieces.json; lines/<name>.wav and lines/<name>.json (+ lines.json: [{name, text}]); the older hair_rig.npz and lines/<name>.body.json.
    Settings: bones, height, bakeSprings (false leaves the chains to the engine), render (false: no turntable), chest {enabled, params}. Nothing optional is required: a missing part is left out and named in metrics.skipped."""
    import glob
    exists = lambda name: f'{IN}/{name}' if os.path.exists(f'{IN}/{name}') else None
    read = lambda name: json.load(open(f'{IN}/{name}')) if os.path.exists(f'{IN}/{name}') else None
    meta = {item['name']: item for item in read('clips.json') or [] if isinstance(item, dict) and 'name' in item}
    clips = []
    for path in sorted(glob.glob(f'{IN}/clips/*.glb')):
        name = os.path.basename(path).removesuffix('.glb')
        cue = f'{IN}/clips/{name}.face.json'
        clips.append({'file': path, 'name': name, 'loop': bool(meta.get(name, {}).get('loop')), **({'faceChannels': json.load(open(cue))['names']} if os.path.isfile(cue) else {})})
    said = {item['name']: item.get('text') for item in read('lines.json') or [] if isinstance(item, dict) and 'name' in item}
    lines = []
    for path in sorted(glob.glob(f'{IN}/lines/*.json')):
        if path.endswith('.body.json'):
            continue
        name = os.path.basename(path).removesuffix('.json')
        sidecar = f'{IN}/lines/{name}.body.json'
        body = json.load(open(sidecar)).get('clip') if os.path.exists(sidecar) else None
        lines.append({'curves': path, 'name': name, 'text': said.get(name), 'wav': exists(f'lines/{name}.wav'), **({'body': body} if body is not None else {})})
    gpu = bool(glob.glob('/dev/nvidia[0-9]*'))
    wanted = a.get('render', True) is not False
    chest = a.get('chest') if isinstance(a.get('chest'), dict) else {}
    blender('export_person.py', {'mesh': f"{IN}/{a.get('mesh', 'mesh.glb')}", 'clips': clips, 'lines': lines, 'bones': a.get('bones', 'mixamo'), 'height': a.get('height', 1.72),
                                 'hair': exists('hair_rig.npz'), 'springs': exists('springs.json'), 'pieces': exists('pieces.json'), 'bakeSprings': a.get('bakeSprings', True) is not False, 'chest': chest,
                                 'viewer': a.get('viewer', True) is not False, 'items': [{**item, 'file': f"{IN}/{item['file']}", 'hide': f"{IN}/{item['hide']}" if item.get('hide') else None} for item in a.get('items') or [] if isinstance(item, dict) and item.get('file') and os.path.exists(f"{IN}/{item['file']}")],
                                 'render': {'device': 'gpu' if gpu else 'cpu', **({'frames': a['turntableFrames']} if a.get('turntableFrames') else {})} if wanted else None, 'out': OUT}, 'Exporting')
    # the sound and the full curves (tongue and eyes too) go beside the files, for a player that drives them itself
    for path in glob.glob(f'{IN}/lines/*'):
        os.makedirs(f'{OUT}/lines', exist_ok=True)
        shutil.copy2(path, f'{OUT}/lines/{os.path.basename(path)}')
    metrics = json.load(open(f'{OUT}/export.json'))
    os.remove(f'{OUT}/export.json')
    # without the turntable's EEVEE (no card): four Cycles stills, laid out as one sheet
    if os.path.isdir(f'{OUT}/_turntable'):
        views = [f'{OUT}/sheet.jpg'] + sorted(glob.glob(f'{OUT}/_turntable/*.jpg'))
        tile(views, 2, f'{OUT}/turntable.jpg', 512)
        shutil.rmtree(f'{OUT}/_turntable')
    for name in ('turntable.json',):
        if os.path.exists(f'{OUT}/{name}'):
            metrics['turntable'] = json.load(open(f'{OUT}/{name}'))
            os.remove(f'{OUT}/{name}')
    # a chain list the engine had but the export did not bake stays with the files for the engines that simulate it themselves
    if not os.path.exists(f'{OUT}/springs.json') and exists('springs.json'):
        shutil.copy2(f'{IN}/springs.json', f'{OUT}/springs.json')
    if not os.path.exists(f'{OUT}/springs.json') and os.path.exists(f'{OUT}/hair_springs.json'):
        shutil.copy2(f'{OUT}/hair_springs.json', f'{OUT}/springs.json')
    files = {}
    roles = (('glb', 'person.glb'), ('fbx', 'person.fbx'), ('usd', 'person.usdc'), ('usdPackage', 'person-usd-takes.zip'), ('blend', 'master.blend'), ('springs', 'springs.json'), ('colliders', 'colliders.json'), ('breasts', 'breasts.json'),
             ('lines', 'lines.json'), ('clips', 'clips.json'), ('sheet', 'sheet.jpg'), ('viewer', 'viewer.glb'))
    for role, name in roles:
        if os.path.exists(f'{OUT}/{name}'):
            files[role] = name
            metrics[f'{role}Bytes'] = os.path.getsize(f'{OUT}/{name}')
    for name in ('turntable.mp4', 'turntable.jpg'):
        if os.path.exists(f'{OUT}/{name}'):
            files['turntable'] = name
            break
    for path in sorted(glob.glob(f'{OUT}/textures/*')):
        if os.path.isfile(path):
            name = os.path.basename(path)
            files[f'USD texture {name}'] = f'textures/{name}'
    # each line's sound and curves are kept with the attempt too
    for path in sorted(glob.glob(f'{OUT}/lines/*')):
        files[f'line {os.path.basename(path)}'] = f'lines/{os.path.basename(path)}'
    for name in ('turntable.log', 'viewer.log'):
        if os.path.exists(f'{OUT}/{name}') and not os.path.getsize(f'{OUT}/{name}'):
            os.remove(f'{OUT}/{name}')
    # the clean re-import the research asks for
    files['mesh'] = 'person.glb'
    metrics['bones_target'] = a.get('bones', 'mixamo')
    result({'files': files, 'metrics': metrics})


def skin(a):
    """The textures and materials of an assembled base character, in the base's own UVs: an even skin, the face's paint placed through the fitted face, irises from the close-ups, plain glTF PBR (tools/base/skin.py). In mesh.glb, portrait.png, reference.png, eye_*.png, design.json; out mesh.glb, albedo.png, face.jpg, skin.json."""
    sys.path.insert(0, TOOLS)
    sys.path.insert(0, f'{TOOLS}/base')
    import skin as made
    files, metrics = made.run(a, IN, OUT, log, say)
    result({'files': files, 'metrics': metrics})


if __name__ == '__main__':
    main({'sheet': sheet, 'anatomy': anatomy, 'anatomy-refine': anatomy_refine, 'anatomy-finish': anatomy_finish, 'anatomy-rig': anatomy_rig, 'rig-inspect': rig_inspect, 'rig-compare': rig_compare, 'performance-inspect': performance_inspect, 'native-face': native_face, 'speech-validate': speech_validate, 'knee-correct': knee_correct, 'shoulder-correct': shoulder_correct, 'facial-cues': facial_cues, 'secondary': secondary, 'stance': stance, 'palm-texture': palm_texture, 'soften': soften, 'retopo': retopo, 'uv': uv, 'uv-preserve': uv_preserve, 'detail': detail, 'guides': guides, 'orbit-guide': orbit_guide, 'toe-repair': toe_repair, 'forefoot-fit': forefoot_fit, 'forefoot-roughness': forefoot_roughness, 'forefoot-transition': forefoot_transition, 'forefoot-fair': forefoot_fair, 'surface-inspect': surface_inspect, 'toe-polish': toe_polish, 'toe-check': toe_check, 'clip': clip, 'wear': wear, 'dress': dress, 'wear-sheet': wear_sheet, 'thin': thin, 'hold': hold, 'edit': edit, 'hair-item': hair_item, 'export': export, 'base': base, 'skin': skin})
