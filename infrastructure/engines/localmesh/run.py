"""Texture (research step 10 A/B): LocalMesh Engine's photo projection. The views' real pixels are copied onto the texels they see, the cameras
recovered from the pictures themselves (Depth Anything 3 for the side azimuths with four views, a silhouette search with one); where no
picture looks, the mesh's own texture stays, pulled towards the photographed colour. The mesh and its UVs are not touched."""
import logging
import os
import time

from engine_job import IN, OUT, hf_cache, hf_dir, log, main, result, say
from orbit.cameras import estimate as estimate_orbit_cameras
from orbit.correspondences import audit as audit_orbit_correspondences
from orbit.sfm import fit as fit_orbit_sfm

REPO = 'Qtn-Cls/LocalMeshEngine'
ROOT = '/tmp/localmesh'
VIEWS = (('face', 'view00_azim000.png'), ('droite', 'view01_azim090.png'), ('dos', 'view02_azim180.png'), ('gauche', 'view03_azim270.png'))
PADDING = 0.04  # the margin the engine's own matting leaves around the subject (matting._PADDING)


class EngineLog(logging.Handler):
    def emit(self, record):
        log(record.getMessage())


def runtime():
    """The engine looks for `$LOCALMESH_ROOT/models`; its camera weights sit in the model view under the repository's own folder."""
    os.makedirs(ROOT, exist_ok=True)
    link = f'{ROOT}/models'
    if not os.path.lexists(link):
        os.symlink(hf_dir(REPO), link)
    os.environ['LOCALMESH_ROOT'] = ROOT
    handler = EngineLog()
    for name in ('localmesh_engine', 'localmesh_engine.projection'):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)


def open_picture(path, what):
    from PIL import Image
    import numpy as np
    image = Image.open(path)
    if 'A' not in image.getbands() or np.asarray(image.getchannel('A')).min() == 255:
        raise ValueError(f'{what} has no transparent background: the projection needs the picture cut out, with its alpha.')
    return image.convert('RGBA')


def prepare(images):
    """What the engine's matting hands to the projection: each picture cut out on black (premultiplied), squared around its subject at the
    scale the tallest one sets for all, and the alpha in the same frame. {role: RGBA} -> {role: (RGB on black, alpha)}."""
    import numpy as np
    from PIL import Image
    boxes, alphas = {}, {}
    for role, image in images.items():
        if max(image.size) > 2048:
            scale = 2048 / max(image.size)
            image = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
            images[role] = image
        a = np.asarray(image.getchannel('A'), dtype=np.float32) / 255.0
        solid = np.argwhere(a > 0.8)
        if not solid.size:
            raise ValueError(f'The {role} picture has no subject in its alpha.')
        (y0, x0), (y1, x1) = solid.min(axis=0), solid.max(axis=0)
        boxes[role] = (int(x0), int(y0), int(x1), int(y1))
        alphas[role] = a
    # a turn around an object keeps its height: the tallest view's ratio makes the widest one fit
    factor = max([1.0] + [max(x1 - x0, y1 - y0) / max(y1 - y0, 1) for x0, y0, x1, y1 in boxes.values()])
    out = {}
    for role, image in images.items():
        x0, y0, x1, y1 = boxes[role]
        side = int(max(y1 - y0, 1) * factor * (1 + PADDING))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
        a = alphas[role]
        rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
        cut = Image.fromarray(((rgb * a[..., None]) * 255).astype(np.uint8)).crop(box)
        out[role] = (cut, Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).crop(box))
    return out


def load_mesh(path):
    import trimesh
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        parts = loaded.dump(concatenate=False)
        return parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
    return loaded


def textured(mesh, size):
    """The mesh with UVs and a base colour texture: kept as they are; a missing texture becomes a neutral grey, missing UVs are unwrapped."""
    import numpy as np
    import trimesh
    from PIL import Image
    made = []
    uv = getattr(mesh.visual, 'uv', None) if mesh.visual.kind == 'texture' else None
    if uv is None:
        import xatlas
        say('Unwrapping the mesh (it came without UVs)')
        atlas = xatlas.Atlas()
        atlas.add_mesh(np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32))
        pack = xatlas.PackOptions()
        pack.resolution = size
        pack.padding = 4
        pack.bilinear = True
        atlas.generate(xatlas.ChartOptions(), pack)
        mapping, faces, uvs = atlas[0]
        mesh = trimesh.Trimesh(np.asarray(mesh.vertices)[mapping], faces, process=False)
        mesh.visual = trimesh.visual.TextureVisuals(uv=uvs)
        made.append('uv')
    material = getattr(mesh.visual, 'material', None)
    texture = getattr(material, 'baseColorTexture', None) or getattr(material, 'image', None)
    if texture is None:
        grey = Image.new('RGB', (size, size), (128, 128, 128))
        mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=grey))
        made.append('texture')
    return mesh, made


def texture_of(mesh):
    material = mesh.visual.material
    return getattr(material, 'baseColorTexture', None) or getattr(material, 'image', None)


def texture(a):
    hf_cache()
    runtime()
    seed = int(a.get('seed', 42))
    mode = a.get('views', 'auto')  # auto | four | single
    size = int(a.get('size', 4096))  # the texture, when the mesh has none
    blend = a.get('blend', 'soft')  # soft: the drawn texture shows through at grazing angles (the engine's setting); hard
    if blend not in ('soft', 'hard'):
        return result({'ok': False, 'error': "blend is 'soft' or 'hard'."})
    paths = {role: f'{IN}/views/{name}' for role, name in VIEWS}
    four = all(os.path.exists(p) for p in paths.values())
    if mode == 'four' and not four:
        return result({'ok': False, 'error': 'views=four needs views/view00_azim000.png, view01_azim090.png, view02_azim180.png and view03_azim270.png.'})
    use_four = four and mode != 'single'
    try:
        if use_four:
            pictures = {role: open_picture(path, f'views/{os.path.basename(path)}') for role, path in paths.items()}
        else:
            hero = f'{IN}/reference.png'
            source = hero if os.path.exists(hero) else paths['face']
            if not os.path.exists(source):
                return result({'ok': False, 'error': 'No picture to project: give reference.png or views/view00_azim000.png.'})
            pictures = {'face': open_picture(source, os.path.relpath(source, IN))}
    except ValueError as error:
        return result({'ok': False, 'error': str(error)})

    import torch
    started = time.time()
    say('Reading the mesh')
    mesh, made = textured(load_mesh(f"{IN}/{a.get('mesh', 'mesh.glb')}"), size)
    if made:
        log(f"mesh arrived without: {', '.join(made)}; made here")
    say('Preparing the pictures')
    prepared = prepare(pictures)
    cameras = '/models/people/hf/' + REPO.replace('/', '--') + '/multivue/cameras/model.safetensors'
    if use_four and not os.path.exists(cameras):
        log('Depth Anything 3 weights are not in the model view: the side azimuths stay at the nominal quarter turns.')

    from localmesh_engine import projection
    settings = projection.Reglages(melange='doux' if blend == 'soft' else 'franc')
    torch.cuda.reset_peak_memory_stats()
    say('Projecting the photos', 0, 100)

    def step(fraction):
        say('Projecting the photos', int(fraction * 100), 100)

    report = projection.projeter(mesh, preparees=prepared, azimuts=None if os.path.exists(cameras) else {}, reglages=settings, jalon=step)
    say('Writing the mesh')
    # a material that says nothing is fully metal by glTF's defaults, and a metal body renders black
    mesh.visual.material.metallicFactor, mesh.visual.material.roughnessFactor = 0.0, 0.8
    mesh.export(f'{OUT}/mesh.glb')
    files = {'mesh': 'mesh.glb'}
    image = texture_of(mesh)
    if image is not None:
        image.convert('RGB').save(f'{OUT}/albedo.png')
        files['albedo'] = 'albedo.png'
        say(preview=f'{OUT}/albedo.png')
    result({'files': files, 'metrics': {
        'seconds': round(time.time() - started, 1), 'vramPeakGb': round(torch.cuda.max_memory_allocated() / 1e9, 2), 'seed': seed,
        'photos': len(prepared), 'coveragePct': round(report.couverture, 1), 'elevationDeg': round(report.elevation, 1),
        'anglesMeasured': bool(report.azimuts_mesures), 'faceDirectionDeg': round(report.sens_face, 1), 'sidesSwapped': bool(report.cotes_echanges),
        'photoAzimuthDeg': round(report.azimut_photo, 1), 'calibrationSeconds': round(report.duree_calage, 1), 'madeHere': ','.join(made),
        'faces': int(len(mesh.faces)), 'atlas': int(image.size[0]) if image is not None else 0}})


if __name__ == '__main__':
    def orbit(a):
        hf_cache()
        runtime()
        estimate_orbit_cameras(a)
    main({'texture': texture, 'orbit-cameras': orbit, 'orbit-correspondences': audit_orbit_correspondences, 'orbit-sfm': fit_orbit_sfm})
