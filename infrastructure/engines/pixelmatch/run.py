"""Texture (research step 10 A/B): AssetFurnace's Pixel Match. The views' real pixels are laid on the mesh's base colour through the cameras of
the Pixal3D rig the views came from; every texel a view sees, faces and sits away from the silhouette takes the photo's pixel, the rest keeps
the mesh's own paint, colour-matched. Only the base colour image changes. Pure numpy: no GPU is used."""
import itertools
import json
import math
import os
import time

from engine_job import IN, OUT, log, main, result, say

# The four fixed views of Pixal3D's multi-view rig (the same cameras Espalier writes for the shape step).
FOV = math.radians(20)
DISTANCE = 3.1192049980163574
VIEWS = (('view00_azim000.png', 0), ('view01_azim090.png', 90), ('view02_azim180.png', 180), ('view03_azim270.png', 270))
IDENTITY = ((0, 1, 2), (1, 1, 1))
GRID = 256


def camera(azimuth):
    a = math.radians(azimuth)
    s, c = round(math.sin(a), 10), round(math.cos(a), 10)
    return [[c, 0.0, s, DISTANCE * s], [s, 0.0, -c, -DISTANCE * c], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def load_views(pp):
    """The views in /job/in/views as Pixal3D's cameras see them; the hero picture stands in for the front when the views are missing."""
    import numpy as np
    from PIL import Image
    found = [(f'{IN}/views/{name}', azimuth, name) for name, azimuth in VIEWS if os.path.exists(f'{IN}/views/{name}')]
    if not found and os.path.exists(f'{IN}/reference.png'):
        log('No views/: the reference picture is taken as the front view.')
        found.append((f'{IN}/reference.png', 0, 'reference.png'))
    views = []
    for path, azimuth, name in found:
        image = Image.open(path)
        if 'A' not in image.getbands():
            raise ValueError(f'{name} has no alpha: Pixel Match needs the picture cut out.')
        views.append(pp.View(np.asarray(image.convert('RGBA')), np.asarray(camera(azimuth), dtype=np.float64), FOV, name))
    return views


def rotations():
    """The 24 ways a mesh's axes can sit in the cameras' frame, as photo_paint's (permutation, signs)."""
    for perm in itertools.permutations(range(3)):
        parity = 1
        for i in range(3):
            for j in range(i + 1, 3):
                if perm[i] > perm[j]:
                    parity = -parity
        for signs in itertools.product((-1, 1), repeat=3):
            if parity * signs[0] * signs[1] * signs[2] == 1:
                yield perm, signs


def alpha_masks(views):
    """Each view's cut-out at GRID pixels, and its box in the view's own pixels."""
    import numpy as np
    from scipy import ndimage
    masks, boxes = [], []
    for view in views:
        solid = view.image[..., 3] > 128
        ys, xs = np.nonzero(solid)
        if not len(xs):
            raise ValueError(f'{view.name} has an empty alpha.')
        boxes.append((xs.min(), xs.max() + 1, ys.min(), ys.max() + 1))
        height, width = solid.shape
        sy, sx = max(height // GRID, 1), max(width // GRID, 1)
        small = solid[:sy * GRID, :sx * GRID].reshape(GRID, sy, GRID, sx).max(axis=(1, 3))
        masks.append(ndimage.binary_fill_holes(small))
    return masks, boxes


def silhouette_iou(pp, points, views, masks):
    """How well the points' outline overlaps each cut-out, averaged over the views."""
    import numpy as np
    from scipy import ndimage
    total = 0.0
    for view, mask in zip(views, masks):
        x, y, depth = pp.project(points, view)
        height, width = view.image.shape[:2]
        keep = depth > 1e-6
        gx = np.clip((x[keep] / width * GRID).astype(int), 0, GRID - 1)
        gy = np.clip((y[keep] / height * GRID).astype(int), 0, GRID - 1)
        shape = np.zeros((GRID, GRID), dtype=bool)
        shape[gy, gx] = True
        shape = ndimage.binary_fill_holes(ndimage.binary_closing(shape, iterations=2))
        total += np.logical_and(shape, mask).sum() / max(np.logical_or(shape, mask).sum(), 1)
    return total / len(views)


def outlines(pp, points, views):
    """Per view: the points' outline box (robust to strays) in pixels, and the size of a pixel in the scene's units."""
    import numpy as np
    out = []
    for view in views:
        x, y, depth = pp.project(points, view)
        keep = depth > 1e-6
        if keep.sum() < 100:
            out.append(None)
            continue
        x0, x1 = np.percentile(x[keep], [0.2, 99.8])
        y0, y1 = np.percentile(y[keep], [0.2, 99.8])
        out.append((x0, x1, y0, y1, float(np.median(depth[keep])) / view.focal_px))
    return out


def fit(pp, points, views, boxes):
    """Scale and shift `points` (in the cameras' frame) so their outlines meet the cut-outs: the heights set the scale, the boxes' centres the
    shift. Returns the fitted points and the steps taken, [(centre, scale, shift)], for `apply`."""
    import numpy as np
    steps = []
    for _ in range(4):
        found = outlines(pp, points, views)
        ratios = [(b[3] - b[2]) / max(f[3] - f[2], 1e-6) for f, b in zip(found, boxes) if f]
        if not ratios:
            break
        scale = float(np.clip(np.median(ratios), 0.5, 2.0))
        centre = (points.max(axis=0) + points.min(axis=0)) / 2
        points = (points - centre) * scale + centre
        rows, wants = [], []
        for view, f, b in zip(views, outlines(pp, points, views), boxes):
            if f:
                rows += [view.cam_to_world[:3, 0], view.cam_to_world[:3, 1]]
                wants += [((b[0] + b[1]) / 2 - (f[0] + f[1]) / 2) * f[4], -((b[2] + b[3]) / 2 - (f[2] + f[3]) / 2) * f[4]]
        shift = np.linalg.lstsq(np.asarray(rows), np.asarray(wants), rcond=None)[0]
        points = points + shift
        steps.append((centre, scale, shift))
    return points, steps


def apply(points, steps):
    for centre, scale, shift in steps:
        points = (points - centre) * scale + centre + shift
    return points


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
    image = getattr(material, 'baseColorTexture', None) or getattr(material, 'image', None)
    if image is None:
        grey = Image.new('RGB', (size, size), (128, 128, 128))
        mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=grey))
        made.append('texture')
    return mesh, made


def read_model(pp, path, size):
    """(GLB bytes, positions, uvs, faces, texture, what was made). A GLB that is already one mesh, one base colour texture and no node
    transforms is used as it is; anything else is rewritten through trimesh into that shape first."""
    import trimesh
    try:
        positions, uvs, faces, texture = pp.read_glb(path)
        return open(path, 'rb').read(), positions, uvs, faces, texture, []
    except Exception as error:
        log(f"GLB not in Pixel Match's shape ({error}): rewriting it as one mesh with one texture.")
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        parts = loaded.dump(concatenate=False)
        loaded = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
    mesh, made = textured(loaded, size)
    os.makedirs('/tmp/pixelmatch', exist_ok=True)
    rewritten = '/tmp/pixelmatch/model.glb'
    # a material that says nothing is fully metal by glTF's defaults, and a metal body renders black
    mesh.visual.material.metallicFactor, mesh.visual.material.roughnessFactor = 0.0, 0.8
    mesh.export(rewritten)
    positions, uvs, faces, texture = pp.read_glb(rewritten)
    return open(rewritten, 'rb').read(), positions, uvs, faces, texture, made


def texture(a):
    import numpy as np
    from PIL import Image
    from image_to_3dlab import photo_paint as pp
    started = time.time()
    seed = int(a.get('seed', 42))
    size = int(a.get('size', 4096))  # the texture, when the mesh has none
    defaults = pp.Settings()
    settings = pp.Settings(
        facing_low=float(a.get('facingLow', defaults.facing_low)), facing_high=float(a.get('facingHigh', defaults.facing_high)),
        edge_px=int(a.get('edgePx', defaults.edge_px)), cutout_edge=float(a.get('cutoutEdge', defaults.cutout_edge)),
        inner_edge=float(a.get('innerEdge', defaults.inner_edge)), local_colour=bool(a.get('localColour', True)), align=bool(a.get('align', True)))
    say('Reading the mesh')
    views = load_views(pp)
    if not views:
        return result({'ok': False, 'error': 'No picture to paint from: give views/view00_azim000.png (and the other three) or reference.png.'})
    data, positions, uvs, faces, base, made = read_model(pp, f"{IN}/{a.get('mesh', 'mesh.glb')}", size)

    # Pixel Match assumes the mesh sits in Pixal3D's frame, at the size and place it was built: the mesh is checked against the cut-outs first.
    # The rotation is the one whose outline overlaps best (Pixal3D's own wins within 0.02), with a scale and shift fitted on the outlines.
    say('Matching the mesh to the cameras')
    masks, boxes = alpha_masks(views)
    rng = np.random.default_rng(seed)
    sample = positions if len(positions) <= 300000 else positions[rng.choice(len(positions), 300000, replace=False)]
    scored = []
    frames = [((0, 2, 1), (1, -1, 1))] if a.get('knownFrame') == 'gltf' else rotations()
    for frame in frames:
        points = pp.to_view_space(sample, frame, 1.0)
        if a.get('fit', True):
            points, steps = fit(pp, points, views, boxes)
        else:
            steps = []
        scored.append((silhouette_iou(pp, points, views, masks), frame, steps))
    scored.sort(key=lambda item: -item[0])
    best = scored[0]
    own = next((item for item in scored if item[1] == pp.PIXAL3D_FRAME), best)
    overlap, frame, steps = own if own[0] >= best[0] - 0.02 else best
    scale = float(np.prod([s[1] for s in steps])) if steps else 1.0
    log(f'frame {frame}: outline overlap {overlap:.3f} (Pixal3D frame {own[0]:.3f}, best {best[0]:.3f}), scale x{scale:.3f}')
    if overlap < float(a.get('minOverlap', 0.6)):
        return result({'ok': False, 'error': f'The mesh does not line up with the views (outline overlap {overlap:.2f}): Pixel Match only paints a model '
                       'from the pictures it was built from, with its shape in the same place. Use the LocalMesh projection for this mesh.'})

    say('Painting from the pictures')
    fitted = apply(pp.to_view_space(positions, frame, 1.0), steps)
    reports = []
    if a.get('seamAware'):
        from projection.seam_projection import align_views, paint
        aligned, confidence_reports, reliabilities = align_views(pp, fitted, uvs, faces, base, views)
        for report in confidence_reports:
            log(f"align {report['view']}: overlap {report['overlap']:.3f}, confidence {report['confidence']:.3f}, silhouette adjustment {report['silhouetteAdjusted']}")
        garment_masks = None
        if a.get('plainDarkGarments'):
            from garment import estimate_masks
            garment_masks = estimate_masks(pp, fitted, uvs, faces, aligned, settings, size=2048, reliabilities=[reliabilities[view.name] for view in aligned])
        painted, weight, seam_report = paint(pp, base, fitted, uvs, faces, aligned, settings, reliabilities, garment_masks)
        boundary_report = None
        if garment_masks is not None:
            from garment import clean_material_boundaries
            painted, boundary_report = clean_material_boundaries(painted, garment_masks, faces)
    else:
        painted, weight = pp.paint_texture(base, fitted, uvs, faces, views, 1.0, frame=IDENTITY, settings=settings, align_reports=reports)
        for view, report in zip(views, reports):
            log(f'align {view.name}: outline {report.iou_before:.3f} -> {report.iou_after:.3f} (scale {report.scale:.3f}, shift {report.dx:+d},{report.dy:+d} px), '
                f'{report.matches} feature matches')
    say('Writing the mesh')
    with open(f'{OUT}/mesh.glb', 'wb') as file:
        file.write(pp.replace_base_colour(data, pp.encode_png(painted)))
    Image.fromarray(painted[..., :3]).save(f'{OUT}/albedo.png')
    Image.fromarray(np.clip(weight * 255, 0, 255).astype(np.uint8)).save(f'{OUT}/weights.png')
    say(preview=f'{OUT}/albedo.png')
    files = {'mesh': 'mesh.glb', 'albedo': 'albedo.png', 'weights': 'weights.png'}
    if a.get('seamAware') and garment_masks is not None:
        for role, name in (('skinMask', 'skin'), ('clothMask', 'cloth'), ('garmentUnknown', 'unknown')):
            Image.fromarray(garment_masks[name].astype(np.uint8) * 255).save(f'{OUT}/{role}.png')
            files[role] = f'{role}.png'
    result({'files': files, 'metrics': {
        'seconds': round(time.time() - started, 1), 'seed': seed, 'views': len(views), 'outlineOverlap': round(float(overlap), 3),
        'frame': json.dumps(frame), 'fitScale': round(scale, 4), 'photoShareOfAtlasPct': round(100 * float((weight > 0.5).mean()), 1),
        'madeHere': ','.join(made), 'faces': int(len(faces)), 'atlas': int(base.shape[0]),
        'alignOutlineAfter': ','.join(f'{r.iou_after:.3f}' for r in reports), **({'viewConfidence': confidence_reports, 'garmentMasks': garment_masks['metrics'] if garment_masks is not None else None, 'garmentCleanup': boundary_report, 'seamBlend': seam_report} if a.get('seamAware') else {})}})


def apply_pbr(a):
    """Attach maps to the original GLB without rewriting any position, UV, topology or skin data."""
    from PIL import Image
    from image_to_3dlab import photo_paint as pp
    from paint_mesh import require_same_surface
    original = f"{IN}/{a.get('original', 'original.glb')}"
    painter = f"{IN}/{a.get('painter', 'painter.glb')}"
    paths = [f"{IN}/{a.get(name, name + '.png')}" for name in ('albedo', 'normal', 'orm')]
    for path in [original, painter, *paths]:
        if not os.path.isfile(path):
            raise ValueError(f'Required painting input is missing: {os.path.basename(path)}')
    dimensions = []
    for path in paths:
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode not in ('RGB', 'RGBA'):
                raise ValueError('PBR maps must be RGB or RGBA PNG images.')
            dimensions.append(image.size)
    if len(set(dimensions)) != 1 or dimensions[0][0] != dimensions[0][1]:
        raise ValueError('PBR maps must have matching square dimensions.')
    triangles = require_same_surface(original, painter)
    with open(original, 'rb') as source:
        data = source.read()
    doc, binary = pp._split_glb(data)
    if len(doc.get('buffers', [])) != 1:
        raise ValueError('PBR transfer requires a single-buffer GLB.')
    texture_indices = []
    for path in paths:
        with open(path, 'rb') as source:
            payload = source.read()
        binary += b'\0' * (-len(binary) % 4)
        view_index = len(doc.setdefault('bufferViews', []))
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(payload)})
        binary += payload
        image_index = len(doc.setdefault('images', []))
        doc['images'].append({'bufferView': view_index, 'mimeType': 'image/png'})
        texture_index = len(doc.setdefault('textures', []))
        doc['textures'].append({'source': image_index})
        texture_indices.append(texture_index)
    color, normal, orm = texture_indices
    material = {'name': 'Reference PBR', 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'baseColorTexture': {'index': color}, 'metallicFactor': 1, 'roughnessFactor': 1, 'metallicRoughnessTexture': {'index': orm}},
                'normalTexture': {'index': normal}, 'occlusionTexture': {'index': orm}}
    index = len(doc.setdefault('materials', []))
    doc['materials'].append(material)
    primitive_count = 0
    for mesh in doc.get('meshes', []):
        for primitive in mesh.get('primitives', []):
            primitive['material'] = index
            primitive_count += 1
    if not primitive_count:
        raise ValueError('The original GLB has no mesh primitives.')
    doc['buffers'][0]['byteLength'] = len(binary)
    out = pp._join_glb(doc, binary)
    with open(f'{OUT}/mesh.glb', 'wb') as file:
        file.write(out)
    if require_same_surface(original, f'{OUT}/mesh.glb') != triangles:
        raise ValueError('The final material transfer changed the authored surface.')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'trianglesPreserved': triangles, 'primitives': primitive_count, 'textureSize': list(dimensions[0]), 'originalSkinAndGeometry': True}})


def apply_skin(a):
    """Replace only an explicitly named skin material's base image; leave all other GLB data intact."""
    from PIL import Image
    from image_to_3dlab import photo_paint as pp
    original = f"{IN}/{a.get('original', 'original.glb')}"
    albedo = f"{IN}/{a.get('albedo', 'skin.png')}"
    material_name = str(a.get('material', 'AIStudioSkin'))
    if not os.path.isfile(original) or not os.path.isfile(albedo):
        raise ValueError('The original GLB and skin image are required.')
    with Image.open(albedo) as image:
        if image.format != 'PNG' or image.mode not in ('RGB', 'RGBA') or image.width != image.height:
            raise ValueError('The replacement skin image must be a square RGB or RGBA PNG.')
        size = image.size
    with open(original, 'rb') as source:
        data = source.read()
    doc, binary = pp._split_glb(data)
    import copy
    original_doc, original_binary = copy.deepcopy(doc), binary
    if len(doc.get('buffers', [])) != 1:
        raise ValueError('Skin transfer requires a single-buffer GLB.')
    indices = [index for index, item in enumerate(doc.get('materials', [])) if item.get('name') == material_name]
    if len(indices) != 1:
        raise ValueError(f'Expected one skin material named {material_name}; found {len(indices)}.')
    index = indices[0]
    if not any(primitive.get('material') == index for mesh in doc.get('meshes', []) for primitive in mesh.get('primitives', [])):
        raise ValueError('The named skin material is not assigned to any mesh primitive.')
    matches = [doc['materials'][index]]
    def append_texture(path):
        nonlocal binary
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode not in ('RGB', 'RGBA') or image.size != size:
                raise ValueError('All supplied skin maps must be same-size RGB or RGBA PNG images.')
        with open(path, 'rb') as source:
            payload = source.read()
        binary += b'\0' * (-len(binary) % 4)
        view_index = len(doc.setdefault('bufferViews', []))
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(payload)})
        binary += payload
        image_index = len(doc.setdefault('images', []))
        doc['images'].append({'bufferView': view_index, 'mimeType': 'image/png'})
        texture_index = len(doc.setdefault('textures', []))
        doc['textures'].append({'source': image_index})
        return texture_index
    texture_index = append_texture(albedo)
    pbr = matches[0].setdefault('pbrMetallicRoughness', {})
    previous = pbr.get('baseColorTexture', {})
    pbr['baseColorTexture'] = {**previous, 'index': texture_index}
    normal, orm = f"{IN}/{a.get('normal', 'normal.png')}", f"{IN}/{a.get('orm', 'orm.png')}"
    if os.path.exists(normal) != os.path.exists(orm):
        raise ValueError('Normal and ORM must either both be present or both be absent.')
    if os.path.exists(normal):
        normal_index, orm_index = append_texture(normal), append_texture(orm)
        matches[0]['normalTexture'] = {**matches[0].get('normalTexture', {}), 'index': normal_index}
        pbr['metallicRoughnessTexture'] = {**pbr.get('metallicRoughnessTexture', {}), 'index': orm_index}
        # The replacement ORM already contains the source roughness factor;
        # do not multiply that factor a second time.
        pbr['roughnessFactor'] = 1.0
        pbr['metallicFactor'] = 0.0
        # Preserve the authored occlusion texture and its material settings unchanged.
    doc['buffers'][0]['byteLength'] = len(binary)
    for key in ('meshes', 'nodes', 'skins', 'accessors'):
        if doc.get(key) != original_doc.get(key):
            raise ValueError(f'Skin transfer unexpectedly changed {key}.')
    if binary[:len(original_binary)] != original_binary or any(item != original_doc['materials'][i] for i, item in enumerate(doc['materials']) if i != index):
        raise ValueError('Skin transfer unexpectedly changed original buffers or another material.')
    with open(f'{OUT}/mesh.glb', 'wb') as output:
        output.write(pp._join_glb(doc, binary))
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'skinMaterial': material_name, 'skinTextureSize': list(size), 'originalSkinAndGeometry': True, 'otherMaterialsPreserved': True}})


def garment_preview(a):
    """Make an inspectable bandeau-only candidate from the existing painted surface."""
    import numpy as np
    import trimesh
    from PIL import Image
    from scipy.spatial import cKDTree
    from image_to_3dlab import photo_paint as pp
    from garment_band import bandeau_labels, clip_to_native_roi

    source = f'{IN}/mesh.glb'
    scene = trimesh.load(source, process=False)
    parts = [scene] if isinstance(scene, trimesh.Trimesh) else list(scene.geometry.values())
    if len(parts) != 1 or parts[0].visual.uv is None:
        raise ValueError('Garment preview requires one textured surface with UVs.')
    mesh = parts[0]
    points = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uv = np.asarray(mesh.visual.uv, dtype=np.float64)
    size = int(a.get('maskSize', 1024))
    if size not in (1024, 2048):
        raise ValueError('maskSize must be 1024 or 2048.')
    coords = np.stack([uv[:, 0], 1 - uv[:, 1]], axis=1)[faces] * size
    owner, bary = pp.rasterize(coords, np.zeros((len(faces), 3)), (size, size))
    covered = owner >= 0
    surface = np.zeros((size, size, 3), dtype=np.float64)
    surface[covered] = (points[faces[owner[covered]]] * bary[covered, :, None]).sum(axis=1)
    ambiguous = np.zeros((size, size), dtype=bool)
    tolerance = np.ptp(points, axis=0).max() * .002
    for axis in range(3):
        for sign in (-1, 1):
            say('Checking UV ownership', axis * 2 + (sign > 0), 6)
            other, weights = pp.rasterize(coords, sign * points[faces, axis], (size, size))
            valid = covered & (other >= 0) & (other != owner)
            alternate = (points[faces[other[valid]]] * weights[valid, :, None]).sum(axis=1)
            ambiguous[valid] |= np.linalg.norm(alternate - surface[valid], axis=1) > tolerance
    with Image.open(f'{IN}/albedo.png') as image:
        original = np.asarray(image.convert('RGB'))
    if original.shape[0] != original.shape[1]:
        raise ValueError('The albedo must be square.')
    sample = np.asarray(Image.fromarray(original).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float64) / 255
    labels = bandeau_labels(surface, sample, covered, ambiguous, edge_close=a.get('edgeClose') is True)
    replacement = sample.copy()
    skipped = 0
    fringe_pixels = 0
    curves_only = a.get('previewCurves') is True
    changes_only = a.get('previewChanges') is True
    binding = a.get('bindingFinish') is True
    for target, donor in (() if curves_only or changes_only else (('toCloth', 'clothSamples'), ('toSkin', 'skinSamples'))):
        if labels[target].any():
            if labels[donor].sum() < 100:
                raise ValueError(f'Insufficient reliable {donor} donors.')
            tree = cKDTree(surface[labels[donor]])
            distance, nearest = tree.query(surface[labels[target]], workers=1)
            good = distance <= .025 * np.ptp(points, axis=0).max()
            target_pixels = np.flatnonzero(labels[target])
            skipped += int((~good).sum())
            labels[target].flat[target_pixels[~good]] = False
            replacement.reshape(-1, 3)[target_pixels[good]] = sample[labels[donor]][nearest[good]]
    if curves_only:
        replacement[labels['curveMask']] = [1, 0, 0]
    if changes_only:
        replacement[labels['toCloth']] = [1, 0, 0]
    changed = labels['curveMask'] if curves_only else labels['toCloth'] | labels['toSkin']
    if not changed.any() and (curves_only or changes_only):
        raise ValueError('No confident garment differences were found.')
    out_size = original.shape[0]
    changed_full = np.asarray(Image.fromarray((changed * 255).astype(np.uint8)).resize((out_size, out_size), Image.Resampling.NEAREST)) > 0
    # Clip at native atlas resolution. A coarse texel can cover several packed
    # islands; none of its neighboring non-torso surfaces may be repainted.
    height = np.ptp(points[:, 1])
    floor = points[:, 1].min()
    center = np.median(points[:, [0, 2]], axis=0)
    corners = points[faces]
    normalized_y = (corners[..., 1] - floor) / height
    radius = np.hypot(corners[..., 0] - center[0], corners[..., 2] - center[1])
    torso_faces = ((normalized_y > .53) & (normalized_y < .79) & (radius < height * .22)).all(axis=1)
    native_uv = np.stack([uv[:, 0], 1 - uv[:, 1]], axis=1)[faces]
    coarse_pixels = int(changed_full.sum())
    changed_full = clip_to_native_roi(changed_full, native_uv, torso_faces)
    replacement_full = np.asarray(Image.fromarray((np.clip(replacement, 0, 1) * 255).astype(np.uint8)).resize((out_size, out_size), Image.Resampling.BILINEAR)).copy()
    if not curves_only and not changes_only:
        # Coarse raster samples can miss tiny packed charts entirely. Classify
        # original pixels on fully owned, band-interior triangles at native size.
        y = (corners[..., 1] - labels['floor']) / labels['height']
        angle = np.mod(np.arctan2(corners[..., 2] - labels['center'][1], corners[..., 0] - labels['center'][0]), 2 * np.pi)
        angle_index = np.minimum((angle * len(labels['low']) / (2 * np.pi)).astype(np.int32), len(labels['low']) - 1)
        if binding:
            # Include faces crossing the upper boundary; the exact strip is
            # tested at each rasterized pixel below.
            band_faces = torso_faces & (y > labels['low'][angle_index] + .006).any(axis=1) & (y < labels['high'][angle_index] + .00075).any(axis=1)
        else:
            band_faces = torso_faces & ((y > labels['low'][angle_index] + .006) & (y < labels['high'][angle_index] - .006)).all(axis=1)
        rgb = original.astype(np.float32) / 255
        light = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
        warm = (light > .30) & (rgb[..., 0] - rgb[..., 1] > .06) & (rgb[..., 1] - rgb[..., 2] > .025)
        band_coverage = clip_to_native_roi(np.ones(warm.shape, dtype=bool), native_uv, band_faces)
        say('Mapping native garment texels', 0, 1)
        ids = np.flatnonzero(band_faces)
        native_owner, native_bary = pp.rasterize(native_uv[ids] * out_size, np.zeros((len(ids), 3)), (out_size, out_size))
        band_coverage &= native_owner >= 0
        core = warm & band_coverage
        fringe = band_coverage & ~core & (rgb[..., 0] - rgb[..., 1] > .025) & (rgb[..., 1] - rgb[..., 2] > .012)
        def positions(mask):
            return (points[faces[ids[native_owner[mask]]]] * native_bary[mask, :, None]).sum(axis=1)
        if not binding and core.any() and fringe.any():
            core_points, fringe_points = positions(core), positions(fringe)
            center = labels['center']
            core_radial = core_points[:, [0, 2]] - center
            fringe_radial = fringe_points[:, [0, 2]] - center
            core_radius = np.linalg.norm(core_radial, axis=1)
            fringe_radius = np.linalg.norm(fringe_radial, axis=1)
            reference_radius = float(np.median(core_radius))
            def surface_coordinates(radial, radius, y):
                unit = radial / np.maximum(radius[:, None], 1e-12)
                return np.column_stack((unit * reference_radius, y))
            core_coords = surface_coordinates(core_radial, core_radius, core_points[:, 1])
            fringe_coords = surface_coordinates(fringe_radial, fringe_radius, fringe_points[:, 1])
            distance, nearest = cKDTree(core_coords).query(fringe_coords, k=min(8, len(core_coords)), workers=1)
            if distance.ndim == 1:
                distance, nearest = distance[:, None], nearest[:, None]
            close = (distance <= .0015 * labels['height']) & (np.abs(core_radius[nearest] - fringe_radius[:, None]) <= .001 * labels['height'])
            candidate_pixels = np.flatnonzero(fringe)
            fringe.flat[candidate_pixels[~close.any(axis=1)]] = False
        else:
            fringe[:] = False
        fringe_pixels = int(fringe.sum())
        changed_full = core | fringe
        if binding:
            # Identify upper binding and project the original back-view spot
            # through the same orthographic camera with a depth visibility test.
            from scipy.ndimage import binary_dilation
            with Image.open(f'{IN}/back.png') as picture:
                back = np.asarray(picture.convert('RGB'), dtype=np.float32) / 255
            if back.shape != (1024, 1024, 3):
                raise ValueError('The back reference must be the retained 1024-pixel inspection.')
            defect = np.zeros((1024, 1024), dtype=bool)
            crop = back[336:403, 300:329]
            defect[336:403, 300:329] = (crop[..., 0] - crop[..., 1] > .05) & (crop[..., 1] - crop[..., 2] > .02)
            defect = binary_dilation(defect, iterations=2)
            if defect.sum() == 0:
                raise ValueError('The retained back view did not yield the traced defect mask.')
            model_low, model_high = points.min(axis=0), points.max(axis=0)
            model_height = model_high[1] - model_low[1]
            center_x = (model_low[0] + model_high[0]) / 2
            target_y = model_high[1] - .32 * model_height
            scale = .30 * model_height
            screen_x = (.5 - (points[:, 0] - center_x) / scale) * 1024
            screen_y = (.5 - (points[:, 1] - target_y) / scale) * 1024
            screen_xy = np.stack([screen_x, screen_y], axis=1)[faces]
            screen_owner, screen_bary = pp.rasterize(screen_xy, points[faces, 2], (1024, 1024))
            screen_depth = np.full((1024, 1024), np.inf)
            seen = screen_owner >= 0
            screen_depth[seen] = (points[faces[screen_owner[seen]], 2] * screen_bary[seen]).sum(axis=1)
            available = np.flatnonzero(band_coverage)
            body_points = positions(band_coverage)
            yy = (body_points[:, 1] - labels['floor']) / labels['height']
            theta = np.mod(np.arctan2(body_points[:, 2] - labels['center'][1], body_points[:, 0] - labels['center'][0]), 2 * np.pi)
            ai = np.minimum((theta * len(labels['high']) / (2 * np.pi)).astype(np.int32), len(labels['high']) - 1)
            upper_distance = labels['high'][ai] - yy
            hem = (upper_distance >= -.00075) & (upper_distance <= .0045)
            sx = np.floor((.5 - (body_points[:, 0] - center_x) / scale) * 1024).astype(np.int32)
            sy = np.floor((.5 - (body_points[:, 1] - target_y) / scale) * 1024).astype(np.int32)
            in_screen = (sx >= 0) & (sx < 1024) & (sy >= 0) & (sy < 1024)
            x = np.clip(sx, 0, 1023); row = np.clip(sy, 0, 1023)
            back_spot = in_screen & defect[row, x] & (np.abs(body_points[:, 2] - screen_depth[row, x]) < .001 * model_height)
            hem_full = np.zeros_like(band_coverage)
            hem_full.flat[available[hem]] = True
            donor_strip = (upper_distance >= .006) & (upper_distance <= .018)
            donor_pixels = available[donor_strip]
            donor_positions = body_points[donor_strip]
            changed_full[:] = False
            changed_full.flat[available[hem | back_spot]] = True
            binding_stats = {'hemPixels': int(hem.sum()), 'backSpotPixels': int(back_spot.sum()), 'screenMaskPixels': int(defect.sum())}
        del rgb, light, warm
        native_faces = faces[ids[native_owner[changed_full]]]
        native_weights = native_bary[changed_full]
        native_points = (points[native_faces] * native_weights[:, :, None]).sum(axis=1)
        if labels['clothSamples'].sum() < 100:
            raise ValueError('Insufficient neutral charcoal garment donors.')
        normals = np.asarray(mesh.vertex_normals)
        donor_owner = owner[labels['clothSamples']]
        donor_normals = (normals[faces[donor_owner]] * bary[labels['clothSamples'], :, None]).sum(axis=1)
        donor_normals /= np.maximum(np.linalg.norm(donor_normals, axis=1, keepdims=True), 1e-12)
        target_normals = (normals[native_faces] * native_weights[:, :, None]).sum(axis=1)
        target_normals /= np.maximum(np.linalg.norm(target_normals, axis=1, keepdims=True), 1e-12)
        donor_points = surface[labels['clothSamples']]
        distance, nearest = cKDTree(donor_points).query(native_points, k=32, workers=1)
        compatible = (distance <= .025 * np.ptp(points, axis=0).max()) & ((donor_normals[nearest] * target_normals[:, None, :]).sum(axis=2) > .7)
        # Scalar color may cross a sharp fold inside this verified cloth band.
        # The fallback still requires close height/radius and radial view.
        target_radial = native_points[:, [0, 2]] - labels['center']
        target_radius = np.linalg.norm(target_radial, axis=1)
        target_radial /= np.maximum(target_radius[:, None], 1e-12)
        donor_radial = donor_points[nearest][:, :, [0, 2]] - labels['center']
        donor_radius = np.linalg.norm(donor_radial, axis=2)
        donor_radial /= np.maximum(donor_radius[:, :, None], 1e-12)
        radial_match = ((donor_radial * target_radial[:, None, :]).sum(axis=2) > .98) & (np.abs(donor_radius - target_radius[:, None]) < .006 * labels['height']) & (np.abs(donor_points[nearest][:, :, 1] - native_points[:, None, 1]) < .004 * labels['height'])
        compatible |= (~compatible.any(axis=1))[:, None] & radial_match & (distance <= .025 * labels['height'])
        choice = np.argmax(compatible, axis=1)
        good = compatible.any(axis=1)
        nearest = nearest[np.arange(len(nearest)), choice]
        target_pixels = np.flatnonzero(changed_full)
        if binding:
            # Binding donors must come from the actual native cloth immediately
            # below the hem, never from the contaminated target or back mask.
            native_donor_rgb = original.reshape(-1, 3)[donor_pixels]
            donor_rgb_float = native_donor_rgb.astype(np.float32) / 255
            donor_light = donor_rgb_float @ np.array([.2126, .7152, .0722], dtype=np.float32)
            neutral = (donor_light < .20) & (np.ptp(donor_rgb_float, axis=1) < .045) & ~changed_full.flat[donor_pixels]
            donor_pixels, donor_positions = donor_pixels[neutral], donor_positions[neutral]
            if len(donor_pixels) < 100:
                raise ValueError('Insufficient native neutral cloth below the binding.')
            binding_color = np.median(original.reshape(-1, 3)[donor_pixels], axis=0).astype(np.uint8)
            hem_targets = hem_full.flat[target_pixels]
            if hem_targets.any():
                hem_pixels = target_pixels[hem_targets]
                good[hem_targets] = True
                replacement_full.reshape(-1, 3)[hem_pixels] = binding_color
                binding_stats['nativeHemDonors'] = int(len(donor_pixels))
                binding_stats['bindingColor'] = binding_color.tolist()
        changed_full.flat[target_pixels[~good]] = False
        skipped += int((~good).sum())
        generic = good & (~hem_full.flat[target_pixels] if binding else True)
        replacement_full.reshape(-1, 3)[target_pixels[generic]] = np.clip(sample[labels['clothSamples']][nearest[generic]] * 255, 0, 255).astype(np.uint8)
        if binding:
            orm = np.asarray(Image.open(f'{IN}/orm.png').convert('RGB')).copy()
            if orm.shape != original.shape:
                raise ValueError('The retained ORM does not match the albedo size.')
            orm_sample = np.asarray(Image.fromarray(orm).resize((size, size), Image.Resampling.BILINEAR))
            orm.reshape(-1, 3)[target_pixels[generic], 1] = orm_sample[labels['clothSamples']][nearest[generic], 1]
            if hem_targets.any():
                binding_roughness = int(np.median(orm.reshape(-1, 3)[donor_pixels, 1]))
                orm.reshape(-1, 3)[hem_pixels, 1] = binding_roughness
                orm.reshape(-1, 3)[hem_pixels, 2] = 0
                binding_stats['bindingRoughness'] = binding_roughness
            Image.fromarray(orm).save(f'{OUT}/orm.png')
        del native_owner, native_bary, native_points
    final = original.copy()
    final[changed_full] = replacement_full[changed_full]
    Image.fromarray(final).save(f'{OUT}/albedo.png')
    preview = np.zeros((size, size, 3), dtype=np.uint8)
    retained = np.asarray(Image.fromarray((changed_full * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BOX)) > 0
    if curves_only:
        preview[labels['curveMask'] & retained] = [255, 0, 0]
    elif not changes_only:
        preview[retained] = [255, 80, 30]
    else:
        preview[labels['toCloth'] & retained] = [255, 80, 30]
        preview[labels['toSkin'] & retained] = [30, 180, 255]
    preview[ambiguous] = [255, 0, 255]
    Image.fromarray(preview).save(f'{OUT}/garment-mask.png')
    with open(source, 'rb') as file:
        doc, binary = pp._split_glb(file.read())
    primitive = doc['meshes'][0]['primitives'][0]
    material = doc['materials'][primitive['material']]
    with open(f'{OUT}/albedo.png', 'rb') as file:
        payload = file.read()
    binary += b'\0' * (-len(binary) % 4)
    view = len(doc['bufferViews'])
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(payload)})
    binary += payload
    image_index = len(doc['images'])
    doc['images'].append({'bufferView': view, 'mimeType': 'image/png'})
    texture_index = len(doc['textures'])
    doc['textures'].append({'source': image_index})
    old = material['pbrMetallicRoughness']['baseColorTexture']
    material['pbrMetallicRoughness']['baseColorTexture'] = {**old, 'index': texture_index}
    doc['buffers'][0]['byteLength'] = len(binary)
    with open(f'{OUT}/mesh.glb', 'wb') as file:
        file.write(pp._join_glb(doc, binary))
    metrics = {'maskSize': size, 'bindingFinish': binding, **(binding_stats if binding else {}), 'previewCurves': curves_only, 'previewChanges': changes_only, 'edgeClose': a.get('edgeClose') is True, 'ambiguousTexels': labels['ambiguousTexels'], 'knownAngularBins': labels['knownBins'], 'toCloth': int(labels['toCloth'].sum()), 'toSkin': int(labels['toSkin'].sum()), 'fringeCandidatePixels': fringe_pixels, 'skippedDistantTexels': skipped, 'coarseAtlasPixels': coarse_pixels, 'changedAtlasPixels': int(changed_full.sum()), 'nativeNonTorsoProtected': True, 'overlapDistanceTolerance': tolerance, 'candidateRequiresReview': True}
    with open(f'{OUT}/garment-report.json', 'w') as file:
        json.dump(metrics, file)
    result({'files': {'mesh': 'mesh.glb', 'albedo': 'albedo.png', **({'orm': 'orm.png'} if binding else {}), 'garmentMask': 'garment-mask.png', 'garmentReport': 'garment-report.json'}, 'metrics': {'garment': metrics}})


def compose_garment(a):
    """Replace only materials using the source body's albedo on an assembled foot mesh."""
    import hashlib
    from image_to_3dlab import photo_paint as pp
    with open(f'{IN}/source.glb', 'rb') as file:
        source, source_binary = pp._split_glb(file.read())
    with open(f'{IN}/forefoot.glb', 'rb') as file:
        target, binary = pp._split_glb(file.read())
    if binary[:len(source_binary)] != source_binary:
        raise ValueError('The forefoot mesh does not retain the exact source body buffers.')

    def image_bytes(doc, data, material):
        entry = material.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if not entry:
            return None
        texture = doc['textures'][entry['index']]
        image = doc['images'][texture['source']]
        view = doc['bufferViews'][image['bufferView']]
        start = int(view.get('byteOffset', 0))
        return data[start:start + int(view['byteLength'])]

    source_material = source['materials'][source['meshes'][0]['primitives'][0]['material']]
    old = image_bytes(source, source_binary, source_material)
    if os.path.exists(f'{IN}/old-albedo.png'):
        with open(f'{IN}/old-albedo.png', 'rb') as file:
            old = file.read()
    if not old:
        raise ValueError('The source body albedo is unavailable.')
    matches = [material for material in target['materials'] if image_bytes(target, binary, material) == old]
    if not matches:
        raise ValueError('No forefoot body material matches the source albedo.')
    with open(f'{IN}/albedo.png', 'rb') as file:
        payload = file.read()
    binary += b'\0' * (-len(binary) % 4)
    view_index = len(target['bufferViews'])
    target['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(payload)})
    binary += payload
    image_index = len(target['images'])
    target['images'].append({'bufferView': view_index, 'mimeType': 'image/png'})
    texture_index = len(target['textures'])
    target['textures'].append({'source': image_index})
    for material in matches:
        pbr = material['pbrMetallicRoughness']
        pbr['baseColorTexture'] = {**pbr['baseColorTexture'], 'index': texture_index}
    orm_changed = 0
    if os.path.exists(f'{IN}/orm.png'):
        with open(f'{IN}/orm.png', 'rb') as file:
            orm_payload = file.read()
        binary += b'\0' * (-len(binary) % 4)
        orm_view = len(target['bufferViews'])
        target['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(orm_payload)})
        binary += orm_payload
        orm_image = len(target['images'])
        target['images'].append({'bufferView': orm_view, 'mimeType': 'image/png'})
        orm_texture = len(target['textures'])
        target['textures'].append({'source': orm_image})
        for material in matches:
            pbr = material['pbrMetallicRoughness']
            if pbr.get('metallicRoughnessTexture'):
                pbr['metallicRoughnessTexture'] = {**pbr['metallicRoughnessTexture'], 'index': orm_texture}
                orm_changed += 1
    target['buffers'][0]['byteLength'] = len(binary)
    with open(f'{OUT}/mesh.glb', 'wb') as file:
        file.write(pp._join_glb(target, binary))
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'bodyMaterialsUpdated': len(matches), 'bodyRoughnessMaterialsUpdated': orm_changed, 'bodyBufferPrefixVerified': True, 'albedoSha256': hashlib.sha256(payload).hexdigest(), 'footMaterialsRetained': True}})


if __name__ == '__main__':
    main({'texture': texture, 'apply-pbr': apply_pbr, 'apply-skin': apply_skin, 'garment-preview': garment_preview, 'compose-garment': compose_garment})
