"""Refine (research step 4): Hi3D v1.0 at 1024, part by part. Hi3D recentres its result to unit radius and rebuilds the topology,
so each part's transform is recorded first and the refined part is put back into the coarse mesh's coordinates. It keeps no UVs."""
import os
import time

os.environ.setdefault('TRITON_CACHE_DIR', '/tmp/triton')
os.environ.setdefault('TORCH_EXTENSIONS_DIR', '/tmp/torch-ext')

from engine_job import IN, OUT, copy, hf_cache, hf_dir, log, main, result, say, solid_of

MODEL = 'hi3d-official/Hi3Dv1.0'
DINO = 'facebook/dinov2-large'
CLIP = 'openai/clip-vit-large-patch14'
FILES = ['model_index.json', 'scheduler/scheduler_config.json'] + [f'{part}/{name}' for part in ('vae', 'transformer_512', 'transformer_1024') for name in ('config.json', 'model.safetensors')]


def model_folder():
    """Hi3D refuses a model folder holding anything but its own files: a folder of links to exactly those eight."""
    root = '/tmp/hi3d-model'
    for name in FILES:
        target = f'{root}/{name}'
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not os.path.lexists(target):
            source = f'{hf_dir(MODEL)}/{name}'
            # Weightroom keeps a repository's model_index.json as a folder of that name holding the file
            if os.path.isdir(source):
                source = f'{source}/{os.path.basename(name)}'
            os.symlink(source, target)
    return root


def load(offload):
    import torch
    from sparc3d import Sparc3DPipeline
    pipeline = Sparc3DPipeline.from_pretrained(model_folder(), local_files_only=True, dino_model_id=hf_dir(DINO), clip_model_id=hf_dir(CLIP))
    if offload:
        pipeline.enable_sequential_cpu_offload('cuda')
    else:
        pipeline.to('cuda')
    torch.cuda.reset_peak_memory_stats()
    # each pass's token count goes in the log: how densely a figure fills the grid decides how much detail it gets
    voxelize = pipeline._adaptive_voxelize

    def counted(mesh, resolution, budget):
        coords = voxelize(mesh, resolution, budget)
        log(f'Pass at {resolution}: {coords.shape[0]} tokens of a budget of {budget}, {int(coords.max()) + 1} cells across')
        return coords

    pipeline._adaptive_voxelize = counted
    return pipeline


def put_back(mesh, coarse, center, radius):
    """Hi3D's frame is the coarse mesh minus its vertex mean, over its largest radius, and it normalises again on the way out by its own mean and radius. A bounds fit to the coarse mesh gets close, but one
    missing patch or stray piece pulls it (a tenth of a shin's size, a step at the knee), so a trimmed scale-and-shift fit to the coarse surface finishes it. Returns how far it moved the mesh and how close it landed."""
    import numpy as np
    from scipy.spatial import cKDTree
    points = np.asarray(mesh.vertices) * radius + center
    low, high = points.min(axis=0), points.max(axis=0)
    scale = coarse.extents.max() / (high - low).max()
    shift = coarse.bounds.mean(axis=0) - (low + high) / 2 * scale
    target = np.asarray(coarse.sample(400000))
    tree = cKDTree(target)
    chosen = np.random.default_rng(0).choice(len(points), min(len(points), 200000), replace=False)
    sample = points[chosen]
    for _ in range(16):
        distance, nearest = tree.query(sample * scale + shift, workers=-1)
        kept = distance <= np.percentile(distance, 85)
        ours, theirs = sample[kept], target[nearest[kept]]
        our_middle, their_middle = ours.mean(axis=0), theirs.mean(axis=0)
        scale = float(((ours - our_middle) * (theirs - their_middle)).sum() / ((ours - our_middle) ** 2).sum())
        shift = their_middle - our_middle * scale
    mesh.vertices = points * scale + shift
    return abs(scale - 1.0), float(np.linalg.norm(shift) / coarse.extents.max()), float(np.median(distance) / coarse.extents.max())


def torn(mesh, coarse):
    """How much of a refined part faces away from the closed coarse surface under it, by area: the share Hi3D's decoder shredded. A sound part scores about a tenth, its folds and creases."""
    import numpy as np
    from scipy.spatial import cKDTree
    _, nearest = cKDTree(coarse.triangles_center).query(mesh.triangles_center, workers=-1)
    facing = (mesh.face_normals * coarse.face_normals[nearest]).sum(axis=1)
    return float(mesh.area_faces[facing < 0].sum() / max(mesh.area_faces.sum(), 1e-12))


def regions(marks, points):
    """Each part of a standing figure as a test on points (x across, y up in the mesh's frame), with where its neighbours overlap it."""
    import numpy as np
    cx, shoulder, elbow, wrist = marks['center_x'], marks['shoulder_reach'], marks['elbow_reach'], marks['wrist_reach']
    neck, crotch, knee, ankle, height = marks['neck_base'], marks['crotch'], marks['knee'], marks['ankle'], marks['height']
    x, y = points[:, 0] - cx, points[:, 1]
    reach = np.abs(x)
    high = y > crotch

    def part(overlap):
        return {
            'head': (y > neck - overlap) & (reach < shoulder),
            'torso': (y > crotch - overlap) & (y < neck + overlap) & (reach < shoulder + overlap),
            'left upper arm': high & (x > shoulder - overlap) & (x < elbow + overlap),
            'right upper arm': high & (x < -shoulder + overlap) & (x > -elbow - overlap),
            'left forearm': high & (x > elbow - overlap) & (x < wrist + overlap),
            'right forearm': high & (x < -elbow + overlap) & (x > -wrist - overlap),
            'left hand': high & (x > wrist - overlap),
            'right hand': high & (x < -wrist + overlap),
            'left thigh': (y < crotch + overlap) & (y > knee - overlap) & (reach < shoulder + overlap) & (x > -overlap),
            'right thigh': (y < crotch + overlap) & (y > knee - overlap) & (reach < shoulder + overlap) & (x < overlap),
            'left shin': (y < knee + overlap) & (y > ankle - overlap) & (x > -overlap),
            'right shin': (y < knee + overlap) & (y > ankle - overlap) & (x < overlap),
            'left foot': (y < ankle + overlap) & (x > 0),
            'right foot': (y < ankle + overlap) & (x < 0),
        }
    return part, height


def picture_of(hero_pixels, solid, box, figure, size=1024, portrait=None):
    """A part's own picture: the same box of the hero as the part takes of the figure, its background gone. The figure stands facing the camera, so x runs left to right and y runs up.
    `portrait` is (picture, box): a sharper picture of a box of the hero, linear to it. The same square is taken from that, cut out by the hero's own solid, so the framing is the hero's. Returns None for it when the square misses it altogether."""
    import numpy as np
    from PIL import Image
    rows = np.nonzero(solid.any(axis=1))[0]
    columns = np.nonzero(solid.any(axis=0))[0]
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])
    (x0, x1, y0, y1), (fx0, fx1, fy0, fy1) = box, figure
    u0 = left + (x0 - fx0) / (fx1 - fx0) * (right - left)
    u1 = left + (x1 - fx0) / (fx1 - fx0) * (right - left)
    v0 = top + (fy1 - y1) / (fy1 - fy0) * (bottom - top)
    v1 = top + (fy1 - y0) / (fy1 - fy0) * (bottom - top)
    alpha = np.zeros(solid.shape, dtype=np.uint8)
    pad = 0.02 * (bottom - top)
    alpha[max(int(v0 - pad), 0):int(v1 + pad) + 1, max(int(u0 - pad), 0):int(u1 + pad) + 1] = 255
    pixels = hero_pixels.copy()
    pixels[..., 3] = alpha * solid
    side = int(max(u1 - u0, v1 - v0) / 2 + pad * 2)
    cu, cv = int((u0 + u1) / 2), int((v0 + v1) / 2)
    crop = Image.fromarray(pixels).crop((cu - side, cv - side, cu + side, cv + side))
    cut = crop.resize((size, size), Image.LANCZOS)
    if portrait is None:
        return cut
    sharp, (bx0, by0, bx1, by1) = portrait
    # what the portrait covers comes from it; what lies past its edge stays the hero's, in the same frame
    ix0, iy0, ix1, iy1 = max(cu - side, bx0), max(cv - side, by0), min(cu + side, bx1), min(cv + side, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    scale = size / (2 * side)
    where = [int(round((ix0 - cu + side) * scale)), int(round((iy0 - cv + side) * scale)), int(round((ix1 - cu + side) * scale)), int(round((iy1 - cv + side) * scale))]
    wide = sharp.size[0] / (bx1 - bx0)
    high = sharp.size[1] / (by1 - by0)
    window = ((ix0 - bx0) * wide, (iy0 - by0) * high, (ix1 - bx0) * wide, (iy1 - by0) * high)
    picture = cut.convert('RGB')
    picture.paste(sharp.convert('RGB').resize((where[2] - where[0], where[3] - where[1]), Image.LANCZOS, box=window), where[:2])
    picture = picture.convert('RGBA')
    alpha = cut.getchannel('A')
    # a drawing with its own alpha brings its own sharp outline; one without takes the hero's
    if sharp.mode == 'RGBA':
        alpha.paste(sharp.getchannel('A').resize((where[2] - where[0], where[3] - where[1]), Image.LANCZOS, box=window), where[:2])
    picture.putalpha(alpha)
    return picture


# the crops of the parts are kept here to look at, when a run asks for it
a_debug_folder = None
# where the head's crop came from, 'portrait' or 'hero', and which hands read their own drawing
a_head_from = 'hero'
a_hands_from = []
a_feet_from = []
a_part_timings = {}


def one_pass(pipeline, image, mesh, resolution, steps, seed, start):
    """Hi3D from a coarse mesh. Starting at 64 it first invents a 512 mesh and refines that; starting at 128 the coarse mesh itself is the support of the 1024 pass."""
    if start == 64:
        return pipeline(image, mesh, resolution=resolution, num_inference_steps=steps, seed=seed).mesh
    coords = pipeline._adaptive_voxelize(mesh, start, 90000)
    return pipeline.refine_voxels(image, coords, structure_resolution=start, resolution=resolution, num_inference_steps=steps, seed=seed).mesh



def report_part_progress(name, part_index, part_count, attempt, event):
    """Report completed sampler updates; decoding and transfer continue separately."""
    per_part = event.num_passes * event.num_inference_steps
    completed = part_index * per_part + event.pass_index * event.num_inference_steps + event.step
    say(f'Refining the {name}: try {attempt + 1}, pass {event.pass_index + 1}/{event.num_passes}, step {event.step}/{event.num_inference_steps}', completed, part_count * per_part)

def refine_parts(pipeline, coarse, picture, resolution, steps, seed, faces_of_part, start=64, only=None, tries=2, limit=0.25, sharp=None, sharp_parts=None, portrait=None, hands=None, feet=None):
    """Hi3D starts from a 64-cell grid over the whole object. A T-pose fills that grid with a twentieth of the tokens it was tuned for: the face comes from nowhere, and flat cloth breaks into
    contour lines. So every part of the body goes through alone, from its own crop of the coarse mesh and of the hero, filling the grid; the overlaps at the joins are fused by the watertight step.
    `sharp` is a larger picture of the same figure, for `sharp_parts` (none named: for all): in a view at 1024 a foot is a blur some fifty pixels wide with its toes gone, a beard is a smear, and what Hi3D invents
    from a blur is shreds. The hero is twice as sharp, and each part is fitted back to the coarse surface by itself, so the small differences between the hero and the view do not matter."""
    import numpy as np
    import trimesh
    import body
    points = np.asarray(coarse.vertices)
    triangles = np.asarray(coarse.faces)
    marks = body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], triangles)
    log(f"Parts: neck base at {marks['neck_base']:.4f}, crotch {marks['crotch']:.4f}, ankle {marks['ankle']:.4f}, wrists at {marks['wrist_reach']:.4f}, shoulders at {marks['shoulder_reach']:.4f}")
    hero_pixels, solid = solid_of(picture)
    sharp_pixels, sharp_solid = solid_of(sharp) if sharp else (None, None)
    global a_head_from
    a_head_from = 'hero'
    part_of, height = regions(marks, points)
    wide = part_of(height * 0.012)
    figure = (points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max())
    made = []
    scores = {}
    started = time.time()
    names = [(index, name) for index, name in enumerate(wide) if not only or name in only]
    for progress_index, (index, name) in enumerate(names):
        keep = np.nonzero(wide[name][triangles].all(axis=1))[0]
        if len(keep) < 200:
            log(f'{name}: nothing to refine')
            continue
        crop = trimesh.Trimesh(points, triangles[keep], process=False)
        crop.remove_unreferenced_vertices()
        # what a box catches of something else (the toe of a boot under a raised arm's box) stays out: it would shrink the part in the grid
        pieces = crop.split(only_watertight=False)
        largest = max(piece.area for piece in pieces)
        near = [piece for piece in pieces if piece.area > largest * 0.02]
        crop = trimesh.util.concatenate(near) if len(near) > 1 else near[0]
        vertices = np.asarray(crop.vertices, dtype=np.float64)
        center = vertices.mean(axis=0)
        radius = float(np.linalg.norm(vertices - center, axis=1).max())
        box = (vertices[:, 0].min(), vertices[:, 0].max(), vertices[:, 1].min(), vertices[:, 1].max())
        say(f'Refining the {name}', progress_index, len(names))
        use_sharp = sharp_pixels is not None and (sharp_parts is None or name in sharp_parts)
        image = None
        if name == 'head' and portrait is not None:
            # the portrait is linear to the hero's pixels, so it only serves the head when the head reads the hero (not the view)
            if use_sharp and sharp_pixels.shape[1] == portrait[2] and sharp_pixels.shape[0] == portrait[3]:
                image = picture_of(sharp_pixels, sharp_solid, box, figure, portrait=portrait[:2])
            if image is None:
                log('Head: the portrait does not cover the head crop, so it reads the hero')
            else:
                a_head_from = 'portrait'
        # a hand has the same: at 2K a hero's hand is a blur some 250 pixels wide, and fingers are what Hi3D has the least to go on for
        own = (hands or {}).get(name) or (feet or {}).get(name)
        if own is not None and use_sharp and sharp_pixels.shape[1] == own[2] and sharp_pixels.shape[0] == own[3]:
            image = picture_of(sharp_pixels, sharp_solid, box, figure, portrait=own[:2])
            if image is not None:
                (a_feet_from if name.endswith(' foot') else a_hands_from).append(name)
        if image is None:
            image = picture_of(sharp_pixels, sharp_solid, box, figure) if use_sharp else picture_of(hero_pixels, solid, box, figure)
        if name == 'head':
            log(f'Head crop read from the {a_head_from}')
        elif own is not None:
            log(f"{name.capitalize()} crop read from the {'drawing' if name in a_hands_from or name in a_feet_from else 'hero'}")
        if a_debug_folder:
            image.save(f"{a_debug_folder}/{name.replace(' ', '_')}.png")
            crop.export(f"{a_debug_folder}/{name.replace(' ', '_')}_coarse.glb")
        # one pass per part; the torn score is a metric only
        output = None
        timings = {'inferenceSeconds': 0.0, 'fitSeconds': 0.0, 'tornSeconds': 0.0, 'tries': 0}
        for attempt in range(1):
            pipeline.progress_callback = lambda event: report_part_progress(name, progress_index, len(names), attempt, event)
            clock = time.perf_counter()
            trial = one_pass(pipeline, image, crop, resolution, steps, seed + index + attempt * 1000, start)
            timings['inferenceSeconds'] += time.perf_counter() - clock
            clock = time.perf_counter()
            scale_error, shift, gap = put_back(trial, crop, center, radius)
            timings['fitSeconds'] += time.perf_counter() - clock
            clock = time.perf_counter()
            score = torn(trial, crop)
            timings['tornSeconds'] += time.perf_counter() - clock
            timings['tries'] += 1
            log(f'{name} try {attempt + 1}: {len(crop.faces)} coarse faces, {len(trial.faces)} refined, torn {score:.3f}, refit scale {scale_error:.4f}, shift {shift:.4f}, off the surface by {gap:.5f}, {time.time() - started:.0f}s so far')
            if output is None or score < scores[name]:
                output, scores[name] = trial, score
            if score <= limit:
                break
        # a pattern on the cloth can defeat every try: a plain part in the finished figure beats a shredded one, and the texture and its normal map still carry what is on it
        if scores[name] > limit:
            log(f'{name}: still torn at {scores[name]:.3f}, so it keeps its coarse surface')
            output = crop.copy()
        if a_debug_folder:
            output.export(f"{a_debug_folder}/{name.replace(' ', '_')}_refined.glb")
        # trimmed to its own region with half the overlap, so neighbours still meet
        postprocess_started = time.perf_counter()
        refined_points = np.asarray(output.vertices)
        inside = part_of(height * 0.006)
        mask = regions(marks, refined_points)[0](height * 0.006)[name]
        part_mesh = trimesh.Trimesh(refined_points, np.asarray(output.faces)[mask[np.asarray(output.faces)].all(axis=1)], process=False)
        part_mesh.remove_unreferenced_vertices()
        pieces = part_mesh.split(only_watertight=False)
        biggest = max(piece.area for piece in pieces)
        part_mesh = trimesh.util.concatenate([piece for piece in pieces if piece.area > biggest * 0.01])
        budget = faces_of_part(name)
        if len(part_mesh.faces) > budget:
            import pyfqmr
            simplifier = pyfqmr.Simplify()
            simplifier.setMesh(np.asarray(part_mesh.vertices), np.asarray(part_mesh.faces))
            simplifier.simplify_mesh(target_count=budget, preserve_border=True, verbose=False)
            v, f, _ = simplifier.getMesh()
            part_mesh = trimesh.Trimesh(v, f, process=False)
        timings['postprocessSeconds'] = time.perf_counter() - postprocess_started
        a_part_timings[name] = {key: round(value, 3) if isinstance(value, float) else value for key, value in timings.items()}
        log(f"{name} timing: {a_part_timings[name]}")
        made.append(part_mesh)
    if not made:
        raise RuntimeError('No part of the figure could be found to refine.')
    whole = trimesh.util.concatenate(made)
    # which part each face came from: where neighbours read different parts is a join, and the join is smoothed when the detail is carried over
    labels = np.concatenate([np.full(len(part.faces), index) for index, part in enumerate(made)])
    # what no try gave at all comes from the coarse mesh, so nothing is lost: only whole patches, as single triangles standing off the surface would be shards
    if not only:
        from scipy.spatial import cKDTree
        middles = points[triangles].mean(axis=1)
        far = np.nonzero(cKDTree(np.asarray(whole.vertices)).query(middles, workers=-1)[0] > height * 0.006)[0]
        if len(far):
            patch = trimesh.Trimesh(points, triangles[far], process=False)
            groups = trimesh.graph.connected_components(patch.face_adjacency, nodes=np.arange(len(patch.faces)), min_len=64)
            if len(groups):
                patch = trimesh.Trimesh(points, triangles[far[np.concatenate(groups)]], process=False)
                patch.remove_unreferenced_vertices()
                log(f'Filled from the coarse mesh where the refined surface is missing: {len(patch.faces)} faces in {len(groups)} patches')
                whole = trimesh.util.concatenate([whole, patch])
                labels = np.concatenate([labels, np.full(len(patch.faces), -1)])
    return whole, labels, len(made), scores


def plain_cloth(points, normals, coarse, height, hero):
    """Where a bare person's plain underwear is on the surface: what is dark in the hero between the knee and the navel. The hero shows the front; around the sides and at the back it is the same band of the body, a
    little wider, as a waistband rides higher behind."""
    import numpy as np
    from scipy import ndimage
    import body
    shape = np.asarray(coarse.vertices)
    marks = body.measure(np.c_[shape[:, 0], -shape[:, 2], shape[:, 1]], np.asarray(coarse.faces))
    pixels, solid = solid_of(hero)
    rows, columns = np.nonzero(solid.any(axis=1))[0], np.nonzero(solid.any(axis=0))[0]
    top, bottom, left, right = int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])
    fx0, fx1, fy0, fy1 = shape[:, 0].min(), shape[:, 0].max(), shape[:, 1].min(), shape[:, 1].max()
    row_of = lambda y: top + (fy1 - y) / (fy1 - fy0) * (bottom - top)
    dark = (pixels[..., :3].astype(np.float32).mean(axis=2) < 70) & solid
    allowed = np.zeros(dark.shape, bool)
    allowed[int(row_of(marks['crotch'] + 0.26 * height)):int(row_of(marks['knee']))] = True
    parts, count = ndimage.label(dark & allowed)
    if not count:
        return np.zeros(len(points), bool)
    dark = ndimage.binary_closing(parts == 1 + int(np.argmax(ndimage.sum(parts > 0, parts, range(1, count + 1)))), iterations=3)
    u = np.clip((left + (points[:, 0] - fx0) / (fx1 - fx0) * (right - left)).astype(np.int64), 0, dark.shape[1] - 1)
    v = np.clip(row_of(points[:, 1]).astype(np.int64), 0, dark.shape[0] - 1)
    cloth = dark[v, u] & (points[:, 1] > marks['knee'])
    if not cloth.any():
        return cloth
    reach = np.abs(points[:, 0] - marks['center_x'])
    around_it = (normals[:, 2] < 0.35) & (points[:, 1] > points[cloth, 1].min() - 0.012 * height) & (points[:, 1] < points[cloth, 1].max() + 0.03 * height) & (reach < reach[cloth].max() + 0.004 * height)
    return cloth | around_it


# the parts whose detail can be carried alone: none of them lies in the plain cloth between the knee and the navel
LOCAL_PARTS = ('hand', 'foot', 'head', 'forearm', 'shin')


def carried_onto(coarse, refined, labels, height, plain_from=None, max_displacement=None, only=None, subdivide=True, margin=0.06):
    """Carries the detail onto the coarse surface. When only some far-off parts are asked for (hands and feet), only the part of the surface within `margin` of the figure's height of them is worked on: the other
    million-odd points have nothing to carry and cost most of the time. The moves inside the parts come out as they do on the whole surface (the smoothing that spreads them reaches a couple of centimetres)."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    if only and not subdivide and all(any(word in name for word in LOCAL_PARTS) for name in only):
        import body
        points = np.asarray(coarse.vertices, dtype=np.float64)
        faces = np.asarray(coarse.faces)
        marks = body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], faces)
        part_of, _ = regions(marks, points)
        masks = part_of(0)
        unknown = set(only) - set(masks)
        if unknown:
            raise ValueError('Unknown refinement parts: ' + ', '.join(sorted(unknown)))
        allowed = np.logical_or.reduce([masks[name] for name in only])
        near = np.isfinite(cKDTree(points[allowed]).query(points, distance_upper_bound=height * margin, workers=-1)[0])
        number = np.full(len(points), -1, np.int64)
        number[near] = np.arange(int(near.sum()))
        kept = near[faces].all(axis=1)
        piece = trimesh.Trimesh(points[near], number[faces[kept]], process=False)
        log(f'Carrying onto {len(piece.vertices)} of {len(points)} points, those within {margin * 100:.0f}% of the height of {", ".join(only)}')
        carried, took = _carried_onto(piece, refined, labels, height, None, max_displacement, None, False, allowed[near])
        made = points.copy()
        made[near] = np.asarray(carried.vertices)
        return trimesh.Trimesh(made, faces, process=False), took
    return _carried_onto(coarse, refined, labels, height, plain_from, max_displacement, only, subdivide)


def _carried_onto(coarse, refined, labels, height, plain_from=None, max_displacement=None, only=None, subdivide=True, allowed_mask=None):
    """Project a bounded displacement onto the selected Shape's original vertices.

    The proposal may be incomplete or differ in shape; the displacement limit is a
    conservative guard, not a quality guarantee. The original and proposal are
    retained for visual comparison and the result still needs review.
    """
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    # the coarse surface is subdivided first so the detail has vertices to land on (the original vertices stay the first ones)
    if subdivide:
        points, faces = trimesh.remesh.subdivide(np.asarray(coarse.vertices, dtype=np.float64), np.asarray(coarse.faces))
    else:
        points = np.asarray(coarse.vertices, dtype=np.float64).copy()
        faces = np.asarray(coarse.faces).copy()
    start_points = points.copy()
    corners = np.asarray(refined.vertices, dtype=np.float64)[np.asarray(refined.faces)]
    facing = np.asarray(refined.face_normals, dtype=np.float64)
    tree = cKDTree(corners.mean(axis=1))
    edges = np.asarray(trimesh.Trimesh(points, faces, process=False).edges_unique)
    neighbours = np.bincount(edges.ravel(), minlength=len(points)).astype(np.float64)

    def around(values):
        return (np.bincount(edges[:, 0], values[edges[:, 1]], minlength=len(points)) + np.bincount(edges[:, 1], values[edges[:, 0]], minlength=len(points))) / np.maximum(neighbours, 1.0)

    known = np.zeros(len(points), bool)
    matched = np.zeros(len(points), bool)
    # (how far it looks, how far to the side a match may lie, and how many rounds of smoothing keep the move a move of the form), each a share of the figure's height
    for reach_share, across_share, rounds in ((0.016, 0.004, 40), (0.008, 0.002, 12), (0.003, 0.0012, 1)):
        reach, across = height * reach_share, height * across_share
        normals = np.asarray(trimesh.Trimesh(points, faces, process=False).vertex_normals, dtype=np.float64)
        offset = np.zeros(len(points))
        known[:] = False
        source = np.full(len(points), -1, dtype=np.int64)
        for start in range(0, len(points), 100000):
            place = points[start:start + 100000]
            way = normals[start:start + 100000]
            distance, nearest = tree.query(place, k=12, distance_upper_bound=max(reach * 1.5, height * 0.004), workers=-1)
            found = np.isfinite(distance)
            rows, columns = np.nonzero(found)
            if not len(rows):
                continue
            triangles = nearest[rows, columns]
            closest = trimesh.triangles.closest_point(corners[triangles], place[rows])
            apart = closest - place[rows]
            along = (apart * way[rows]).sum(axis=1)
            aside = np.linalg.norm(apart - along[:, None] * way[rows], axis=1)
            # the nearest surface that faces the same way, right over or under this point
            fits = ((facing[triangles] * way[rows]).sum(axis=1) > 0.2) & (np.abs(along) < reach) & (aside < across)
            score = np.full(found.shape, np.inf)
            score[rows[fits], columns[fits]] = np.abs(along[fits]) + aside[fits]
            taken = np.full(found.shape, 0.0)
            taken[rows, columns] = along
            read = np.full(found.shape, -1, dtype=np.int64)
            read[rows, columns] = labels[triangles]
            best = score.argmin(axis=1)
            here = np.arange(len(place))
            good = np.isfinite(score[here, best])
            offset[start:start + 100000][good] = taken[here, best][good]
            source[start:start + 100000][good] = read[here, best][good]
            known[start:start + 100000] = good
        matched |= known
        for _ in range(24):
            offset = np.where(known, offset, around(offset) * 0.9)
        for _ in range(2):
            mean = around(offset)
            spread = around(np.abs(offset - mean))
            spike = np.abs(offset - mean) > 3.0 * spread + height * 0.0004
            offset[spike] = mean[spike]
        for _ in range(rounds):
            offset = 0.5 * offset + 0.5 * around(offset)
        # the joins: a band a couple of centimetres wide around every edge whose two ends read different parts takes its values from its two sides
        apart = (source[edges[:, 0]] != source[edges[:, 1]]) & (source[edges[:, 0]] >= 0) & (source[edges[:, 1]] >= 0)
        band = np.zeros(len(points))
        band[edges[apart].ravel()] = 1.0
        for _ in range(10):
            band = np.maximum(band, (around(band) > 0).astype(np.float64))
        joined = band > 0
        for _ in range(60):
            offset[joined] = around(offset)[joined]
        points = points + normals * offset[:, None]
        displacement = points - start_points
        length = np.linalg.norm(displacement, axis=1)
        if max_displacement is not None:
            points = start_points + displacement * np.minimum(1.0, height * max_displacement / np.maximum(length, 1e-20))[:, None]
    # a move along the normal can turn a triangle over, or pull one edge out to a splinter (between toes, around a fingertip). Those moves are smoothed with their neighbours until the surface holds
    def area_way(where):
        corners_now = where[faces]
        return np.cross(corners_now[:, 1] - corners_now[:, 0], corners_now[:, 2] - corners_now[:, 0])
    way_before = area_way(start_points)
    way_before /= np.maximum(np.linalg.norm(way_before, axis=1, keepdims=True), 1e-20)
    rest = np.linalg.norm(start_points[edges[:, 0]] - start_points[edges[:, 1]], axis=1)
    moved = points - start_points
    # plain cloth has nothing to carry, and Hi3D breaks it into tears: the form stays and the rest settles
    if plain_from:
        settled = plain_cloth(start_points, np.asarray(trimesh.Trimesh(start_points, faces, process=False).vertex_normals), coarse, height, plain_from)
        grown = settled.astype(np.float64)
        for _ in range(10):
            grown = np.maximum(grown, (around(grown) > 0).astype(np.float64))
        inside = grown > 0
        near = inside[edges[:, 0]] | inside[edges[:, 1]]
        ends = edges[near]
        count = np.bincount(ends.ravel(), minlength=len(points)).astype(np.float64)
        for _ in range(500):
            total = np.stack([np.bincount(ends[:, 0], moved[ends[:, 1], k], minlength=len(points)) + np.bincount(ends[:, 1], moved[ends[:, 0], k], minlength=len(points)) for k in range(3)], axis=1)
            moved[inside] = (total / np.maximum(count[:, None], 1.0))[inside]
        log(f'Plain cloth settled on {int(settled.sum())} of {len(points)} points')
    allowed = np.ones(len(points), dtype=bool)
    if allowed_mask is not None:
        allowed = np.asarray(allowed_mask, dtype=bool)
        moved[~allowed] = 0
    elif only:
        import body
        marks = body.measure(np.c_[start_points[:, 0], -start_points[:, 2], start_points[:, 1]], faces)
        part_of, _ = regions(marks, start_points)
        masks = part_of(0)
        unknown = set(only) - set(masks)
        if unknown:
            raise ValueError('Unknown refinement parts: ' + ', '.join(sorted(unknown)))
        allowed = np.logical_or.reduce([masks[name] for name in only])
        moved[~allowed] = 0
    for _ in range(30):
        now = start_points + moved
        turned_over = (way_before * area_way(now)).sum(axis=1) < 0
        splinter = np.linalg.norm(now[edges[:, 0]] - now[edges[:, 1]], axis=1) > np.maximum(4.0 * rest, height * 0.0013)
        if not turned_over.any() and not splinter.any():
            break
        touched = np.zeros(len(points))
        touched[faces[turned_over].ravel()] = 1.0
        touched[edges[splinter].ravel()] = 1.0
        touched = ((touched > 0) | (around(touched) > 0)) & allowed
        smooth = np.stack([around(moved[:, k]) for k in range(3)], axis=1)
        moved[touched] = smooth[touched]
    # Restoring all vertices of a remaining inverted face guarantees that no
    # local mask boundary can leave an inverted triangle in the result.
    for _ in range(len(faces) + 1):
        turned_over = (way_before * area_way(start_points + moved)).sum(axis=1) < 0
        if not turned_over.any():
            break
        affected = np.unique(faces[turned_over])
        if not np.any(moved[affected]):
            raise RuntimeError('Could not restore inverted faces after refinement.')
        moved[affected] = 0
    return trimesh.Trimesh(start_points + moved, faces, process=False), float(matched.mean())



def offload_attempts(settings):
    """Choose initial placement and whether an OOM may trigger one fallback."""
    if settings.get('sequentialOffload') is True:
        return (True,)
    return (False, True) if settings.get('retryOffload', True) is not False else (False,)

def refine(a):
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    hf_cache()
    global a_debug_folder
    if a.get('keepCrops'):
        a_debug_folder = f'{OUT}/crops'
        os.makedirs(a_debug_folder, exist_ok=True)
    if a.get('parts') is False:
        raise ValueError('Whole-figure replacement is disabled; use part refinement on the selected Shape.')
    if a.get('only') is not None and (not isinstance(a['only'], list) or not a['only'] or not all(isinstance(name, str) for name in a['only'])):
        raise ValueError('only must be a nonempty list of named body regions.')
    if a.get('only') and a.get('turn'):
        raise ValueError('Targeted region refinement cannot rotate the source frame.')
    resolution = int(a.get('resolution', 1024))
    steps = int(a.get('steps', 25))
    seed = int(a.get('seed', 0))
    say('Reading the meshes')
    began = time.time()
    coarse = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", force='mesh', process=False)
    # the picture the coarse mesh was made from: Hi3D needs the two to be the same object, and with the hero, a separate drawing of the person, flat cloth and skin break into contour lines
    picture = a.get('image') or ('views/view00_azim000.png' if os.path.exists(f'{IN}/views/view00_azim000.png') else 'reference.png')
    # the conditioner was trained on a cut-out framed to 1 / 1.2 of its square, and reads the object's scale off that margin: the hero's white goes
    pixels, solid = solid_of(f'{IN}/{picture}')
    pixels = pixels.copy()
    pixels[..., 3] = solid * 255
    image = Image.fromarray(pixels)
    original = coarse
    log(f'[hi3d {time.time() - began:.1f}s] read the shape: {len(coarse.faces)} faces')

    def turned(degrees):
        return trimesh.transformations.rotation_matrix(np.radians(degrees), [0, 1, 0], [0, 0, 0])
    vertices = np.asarray(coarse.vertices, dtype=np.float64)
    center = vertices.mean(axis=0)
    radius = float(np.linalg.norm(vertices - center, axis=1).max())
    if a.get('turn'):
        # flat surfaces lined up with the sparse grid alias into contour lines: the figure goes through at an angle, and comes back
        coarse = coarse.copy()
        coarse.apply_transform(turned(float(a['turn'])))
    started = time.time()
    offloaded = False
    placements = offload_attempts(a)
    for offload in placements:
        pipeline = None
        try:
            say('Loading Hi3D' + (' with offload' if offload else ''), 0, 100)
            pipeline = load(offload)
            log(f'[hi3d {time.time() - began:.1f}s] model loaded')
            if a.get('parts', True):
                # the head carries the most detail and gets the most faces; the normal map bakes from all of this
                hero = f'{IN}/reference.png' if os.path.exists(f'{IN}/reference.png') and a.get('sharp', True) else None
                portrait = None
                if a.get('portrait') is not False and os.path.exists(f'{IN}/portrait.png') and os.path.exists(f'{IN}/portrait.json'):
                    import json
                    info = json.load(open(f'{IN}/portrait.json'))
                    if info.get('box') and len(info['box']) == 4 and info.get('hero'):
                        portrait = (Image.open(f'{IN}/portrait.png'), [float(v) for v in info['box']], int(info['hero'][0]), int(info['hero'][1]))
                    else:
                        log('Portrait has no box, so the head reads the hero')
                hands = {}
                if a.get('portrait') is not False and os.path.exists(f'{IN}/hands.json'):
                    import json
                    info = json.load(open(f'{IN}/hands.json'))
                    for side in ('left', 'right'):
                        if info.get(side, {}).get('kept') and os.path.exists(f'{IN}/hand_{side}.png'):
                            hands[f'{side} hand'] = (Image.open(f'{IN}/hand_{side}.png'), [float(v) for v in info[side]['box']], int(info['hero'][0]), int(info['hero'][1]))
                feet = {}
                if a.get('sharpFeet', True) and os.path.exists(f'{IN}/feet.json'):
                    import json
                    info = json.load(open(f'{IN}/feet.json'))
                    for side in ('left', 'right'):
                        item = info.get(side, {})
                        if item.get('kept') and item.get('box') and info.get('hero') and os.path.exists(f'{IN}/foot_{side}.png'):
                            feet[f'{side} foot'] = (Image.open(f'{IN}/foot_{side}.png'), [float(v) for v in item['box']], int(info['hero'][0]), int(info['hero'][1]))
                refined, labels, parts_done, torn_parts = refine_parts(pipeline, coarse, f'{IN}/{picture}', resolution, steps, seed, lambda name: 1000000 if name == 'head' else 300000, int(a.get('start', 64)), a.get('only'), int(a.get('tries', 2)), float(a.get('tornLimit', 0.25)), hero, a.get('sharpParts'), portrait, hands, feet)
                scale_error, shift = 0.0, 0.0
                log(f'[hi3d {time.time() - began:.1f}s] parts refined')
                proposal = refined.copy()
                if a.get('turn'):
                    proposal.apply_transform(turned(-float(a['turn'])))
                if a.get('carry') is False:
                    # the detail is carried onto the closed surface by the `carry` tool afterwards, which can run on the CPU while the card does something else
                    import numpy as np
                    proposal.export(f'{OUT}/proposal.glb')
                    np.save(f'{OUT}/labels.npy', labels)
                    peak = torch.cuda.max_memory_allocated() / 2**30
                    result({'files': {'proposal': 'proposal.glb', 'labels': 'labels.npy'}, 'metrics': {'parts': parts_done, 'vramPeakGiB': round(peak, 2), 'seconds': round(time.time() - started, 1), 'resolution': resolution, 'steps': steps, 'seed': seed, 'image': picture, 'headFrom': a_head_from, 'handsFrom': a_hands_from, 'feetFrom': a_feet_from, 'partTimings': a_part_timings, 'torn': {name: round(value, 3) for name, value in torn_parts.items()}, 'carried': False}})
                    return
                say('Carrying bounded detail onto the selected shape')
                carry_started = time.perf_counter()
                refined, took = carried_onto(coarse, refined, labels, float(np.ptp(np.asarray(coarse.vertices)[:, 1])), hero if a.get('plainCloth') and hero else None, max_displacement=float(a['maxDisplacement']) if isinstance(a.get('maxDisplacement'), (int, float)) and not isinstance(a.get('maxDisplacement'), bool) else None, only=a.get('only'), subdivide=a.get('subdivide') is not False)
                if a.get('fadeJoints', True) and a.get('only'):
                    refined = fade_joints(coarse, refined, float(np.ptp(np.asarray(coarse.vertices)[:, 1])))
                if a.get('fingers', True):
                    refined, fingers = round_fingers(refined, float(np.ptp(np.asarray(coarse.vertices)[:, 1])))
                    log(f'Fingers evened: {fingers}')
                if a.get('smoothJoints', True):
                    refined, joints = smooth_joints(refined, float(np.ptp(np.asarray(coarse.vertices)[:, 1])))
                    log(f'Wrists, ankles, hands and feet relaxed: {joints}')
                if a.get('turn'):
                    refined.apply_transform(turned(-float(a['turn'])))
                carry_seconds = time.perf_counter() - carry_started
                log(f'The proposal matched {took * 100:.0f}% of all mesh vertices')
                log(f'[hi3d {time.time() - began:.1f}s] detail carried ({carry_seconds:.1f}s)')
            else:
                say('Refining at ' + str(resolution), 0, 100)
                refined = one_pass(pipeline, image, coarse, resolution, steps, seed, int(a.get('start', 64)))
                if a.get('turn'):
                    refined.apply_transform(turned(-float(a['turn'])))
                scale_error, shift, _ = put_back(refined, original, center, radius)
                parts_done, torn_parts = 1, {}
            offloaded = offload
            break
        except Exception as error:
            # torch's own and the mesh extraction's CUDA library say it differently
            if offload or len(placements) == 1 or 'out of memory' not in str(error).lower():
                raise
            log('Out of memory: trying again with sequential offload.')
            del pipeline
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    say('Saving')
    refined.export(f'{OUT}/mesh.glb')
    log(f'[hi3d {time.time() - began:.1f}s] mesh saved')
    original.export(f'{OUT}/original.glb')
    proposal.export(f'{OUT}/proposal.glb')
    log(f'[hi3d {time.time() - began:.1f}s] original and proposal saved')
    # (a subdivided surface keeps the original vertices first)
    displacement = np.linalg.norm(np.asarray(refined.vertices)[:len(original.vertices)] - np.asarray(original.vertices), axis=1)
    cap = float(a['maxDisplacement']) if isinstance(a.get('maxDisplacement'), (int, float)) and not isinstance(a.get('maxDisplacement'), bool) else None
    height = float(np.ptp(np.asarray(original.vertices)[:, 1]))
    displacement_metrics = {'max': float(displacement.max()), 'mean': float(displacement.mean()), 'p95': float(np.percentile(displacement, 95)), 'cappedShare': float(np.mean(displacement >= height * cap * 0.999)) if cap else None, 'movedShare': float(np.mean(displacement > height * 1e-8)), 'boundsDelta': (np.asarray(refined.bounds) - np.asarray(original.bounds)).tolist(), 'height': height}
    if a.get('only'):
        import body
        original_points = np.asarray(original.vertices)
        original_faces = np.asarray(original.faces)
        marks = body.measure(np.c_[original_points[:, 0], -original_points[:, 2], original_points[:, 1]], original_faces)
        part_of, _ = regions(marks, original_points)
        masks = part_of(0)
        selected = np.logical_or.reduce([masks[name] for name in a['only']])
        displacement_metrics['selectedVertices'] = int(np.count_nonzero(selected))
        displacement_metrics['selectedMovedVertices'] = int(np.count_nonzero(displacement[selected] > height * 1e-8))
        outside = displacement[~selected]
        displacement_metrics['outsideSelectedMovedVertices'] = int(np.count_nonzero(outside > height * 1e-8))
        displacement_metrics['outsideSelectedMax'] = float(outside.max()) if len(outside) else 0.0
    crops = {name.rsplit('.', 1)[0]: f'crops/{name}' for name in os.listdir(a_debug_folder)} if a_debug_folder else {}
    result({'files': {'mesh': 'mesh.glb', 'originalShape': 'original.glb', 'proposal': 'proposal.glb', **crops}, 'metrics': {'faces': int(len(refined.faces)), 'parts': parts_done, 'coarseFaces': int(len(coarse.faces)), 'vramPeakGiB': round(peak, 2),
            'seconds': round(time.time() - started, 1), 'resolution': resolution, 'steps': steps, 'seed': seed, 'offloaded': offloaded, 'image': picture,
            'refitScale': round(scale_error, 4), 'refitShift': round(shift, 4), 'headFrom': a_head_from, 'handsFrom': a_hands_from, 'feetFrom': a_feet_from, 'partTimings': a_part_timings, **({'carrySeconds': round(carry_seconds, 3), 'wholeMeshMatchedShare': round(took, 6)} if a.get('parts', True) else {}), 'displacement': displacement_metrics, 'maxDisplacementHeightFraction': cap, 'torn': {name: round(value, 3) for name, value in torn_parts.items()}}})


def round_fingers(mesh, height, strength=1.0, wrist=None):
    """Hi3D and the shape before it draw fingers as thin tapering spikes, one thinner than the next, with paddle thumbs and tips that end in a point. Each hand's fingers are brought to one even thickness: how thick
    the surface is at a vertex is how far inside it the ball that touches the surface there can grow along its normal; where that is below the hand's upper-quartile finger radius, the vertex is moved out along the
    normal by the difference (at most 60% of it), the push fading in over the first half of the fingers and smoothed along the surface. Thin ends and flat sides fill out into rounded ones, and the palm, as thick
    already, does not move. Returns the new mesh and a report."""
    import numpy as np
    import trimesh
    from scipy import sparse
    from scipy.spatial import cKDTree
    points = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if wrist is None:
        import body
        wrist = float(body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], faces)['wrist_reach'])
    moved = points.copy()
    report = {}
    for sign, name in ((1, 'left'), (-1, 'right')):
        zone = np.nonzero(points[:, 0] * sign > wrist - 0.02 * height)[0]
        reach = float((points[zone, 0] * sign).max()) if len(zone) else 0.0
        length = reach - wrist
        if len(zone) < 500 or length < 0.05 * height:
            continue
        number = np.full(len(points), -1, np.int64)
        number[zone] = np.arange(len(zone))
        part = trimesh.Trimesh(points[zone], number[faces[(number[faces] >= 0).all(axis=1)]], process=False)
        normals = np.asarray(part.vertex_normals)
        tree = cKDTree(part.vertices)
        radius = np.full(len(zone), 0.02 * height)
        found = np.zeros(len(zone), bool)
        for k in range(1, 51):
            depth = k * 0.0004 * height
            nearest = tree.query(part.vertices - normals * depth, workers=-1)[0]
            stop = (nearest < 0.88 * depth) & ~found
            radius[stop] = depth
            found |= stop
            if found.all():
                break
        along = (points[zone, 0] * sign - wrist) / length
        fade = np.clip((along - 0.28) / 0.2, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        fingers = along > 0.5
        if fingers.sum() < 200:
            continue
        target = float(np.percentile(radius[fingers], 75))
        push = np.clip(target - radius, 0, 0.6 * target) * fade * strength
        edges = np.r_[part.faces[:, [0, 1]], part.faces[:, [1, 2]], part.faces[:, [2, 0]]]
        ring = sparse.coo_matrix((np.ones(len(edges), np.float32), (edges[:, 0], edges[:, 1])), shape=(len(zone), len(zone))).tocsr()
        ring = ((ring + ring.T) > 0).astype(np.float32)
        degree = np.maximum(np.asarray(ring.sum(axis=1)).ravel(), 1)
        for _ in range(12):
            push = 0.5 * push + 0.5 * (ring @ push) / degree
        moved[zone] = points[zone] + normals * push[:, None]
        report[name] = {'fingerRadius': round(target / height, 5), 'thinShare': round(float((radius[fingers] < 0.85 * target).mean()), 3), 'maxPush': round(float(push.max() / height), 5)}
    return trimesh.Trimesh(moved, faces, process=False), report


def fade_joints(coarse, refined, height, wrist=None, ankle=None, ramp=0.03):
    """The refined hands and feet are carried onto the coarse surface only up to the wrist and the ankle, and where the carrying stops the surface steps by the whole of the carried detail (a few tenths of a
    millimetre of a figure a metre high, a ring all the way round: the edge of a glove, a tear at the ankle). The carried displacement of a vertex is multiplied by a weight that is 1 a `ramp` of the height
    away from each joint on the hand or foot side and 0 at the joint, so the detail dies out over the forearm and the shin instead of ending at a line."""
    import numpy as np
    import trimesh
    before = np.asarray(coarse.vertices, dtype=np.float64)
    after = np.asarray(refined.vertices, dtype=np.float64)
    if before.shape != after.shape:
        return refined
    if wrist is None or ankle is None:
        import body
        marks = body.measure(np.c_[before[:, 0], -before[:, 2], before[:, 1]], np.asarray(coarse.faces))
        wrist, ankle = float(marks['wrist_reach']), float(marks['ankle'])
    reach = ramp * height

    def smooth(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)
    weight = np.ones(len(before))
    # the hand side of the wrist (|x| beyond it) keeps all of it; towards the elbow it fades out by the wrist itself
    arms = np.abs(before[:, 0]) > 0.25 * height
    weight = np.where(arms, np.minimum(weight, smooth((np.abs(before[:, 0]) - wrist + 0.005 * height) / reach)), weight)
    legs = ~arms
    weight = np.where(legs, np.minimum(weight, smooth((ankle + 0.005 * height - before[:, 1]) / reach)), weight)
    moved = np.abs(after - before).max(axis=1) > 0
    out = before + (after - before) * weight[:, None]
    return trimesh.Trimesh(np.where(moved[:, None], out, before), np.asarray(refined.faces), process=False)


def smooth_joints(mesh, height, wrist=None, ankle=None, band=0.012, rounds=10, hands=0.8):
    """The refined hands and feet are carried onto the coarse forearms and shins, and where the two meet (the wrist and the ankle) the surface keeps a ladder of fine ridges all round, which a bake of the high-poly
    then paints as a ring like the edge of a glove. A narrow band across each joint is relaxed (Taubin smoothing, which does not shrink it), strongest at the joint and fading out to `band` of the height on either side."""
    import numpy as np
    import trimesh
    from scipy import sparse
    points = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if wrist is None or ankle is None:
        import body
        marks = body.measure(np.c_[points[:, 0], -points[:, 2], points[:, 1]], faces)
        wrist, ankle = float(marks['wrist_reach']), float(marks['ankle'])
    reach = band * height
    # (in the T-pose nothing but the arms is as far out as the wrist)
    weight = np.exp(-((np.abs(points[:, 0]) - wrist) / reach) ** 2) * (np.abs(points[:, 0]) > wrist - 3 * reach)
    legs = np.abs(points[:, 0]) < 0.25 * height
    weight = np.maximum(weight, np.exp(-((points[:, 1] - ankle) / reach) ** 2) * legs)
    if hands:
        # the hands and feet themselves lose the crinkle the refiner draws all over them (palm creases, a sole's grain), which a bake turns into a noisy relief: it is a feature of 4 to 6 vertices
        # in size; the toes, the fingers' roots and the nails are a good deal larger and stay
        outer = np.clip((np.abs(points[:, 0]) - (wrist - 0.5 * reach)) / reach, 0, 1)
        lower = np.clip((ankle - points[:, 1]) / reach, 0, 1) * legs
        weight = np.maximum(weight, hands * np.maximum(outer * outer * (3 - 2 * outer), lower * lower * (3 - 2 * lower)))
    live = np.nonzero(weight > 0.02)[0]
    if len(live) < 100:
        return mesh, {}
    number = np.full(len(points), -1, np.int64)
    number[live] = np.arange(len(live))
    kept = faces[(number[faces] >= 0).all(axis=1)]
    edges = np.r_[kept[:, [0, 1]], kept[:, [1, 2]], kept[:, [2, 0]]]
    ring = sparse.coo_matrix((np.ones(len(edges), np.float32), (number[edges[:, 0]], number[edges[:, 1]])), shape=(len(live), len(live))).tocsr()
    ring = ((ring + ring.T) > 0).astype(np.float64)
    degree = np.maximum(np.asarray(ring.sum(axis=1)).ravel(), 1)
    here = points[live].copy()
    w = weight[live][:, None]
    for _ in range(rounds):
        for factor in (0.5, -0.53):
            here = here + factor * w * ((ring @ here) / degree[:, None] - here)
    moved = points.copy()
    moved[live] = here
    return trimesh.Trimesh(moved, faces, process=False), {'vertices': int(len(live)), 'maxMove': round(float(np.abs(here - points[live]).max() / height), 5)}


def carry(a):
    """The second half of `refine` with {"carry": false}: the refined parts (proposal.glb, in the frame of the mesh Hi3D was given) carried as bounded detail onto the closed surface in mesh.glb. CPU only."""
    import numpy as np
    import trimesh
    started = time.time()
    target = trimesh.load(f"{IN}/{a.get('mesh', 'mesh.glb')}", force='mesh', process=False)
    proposal = trimesh.load(f"{IN}/{a.get('proposal', 'proposal.glb')}", force='mesh', process=False)
    labels = np.load(f"{IN}/{a.get('labels', 'labels.npy')}")
    hero = f'{IN}/reference.png' if os.path.exists(f'{IN}/reference.png') and a.get('sharp', True) else None
    height = float(np.ptp(np.asarray(target.vertices)[:, 1]))
    cap = float(a['maxDisplacement']) if isinstance(a.get('maxDisplacement'), (int, float)) and not isinstance(a.get('maxDisplacement'), bool) else None
    say('Carrying bounded detail onto the closed shape')
    refined, took = carried_onto(target, proposal, labels, height, hero if a.get('plainCloth') and hero else None, max_displacement=cap, only=a.get('only'), subdivide=a.get('subdivide') is not False)
    fingers = {}
    if a.get('fadeJoints', True) and a.get('only'):
        refined = fade_joints(target, refined, height)
    if a.get('fingers', True):
        refined, fingers = round_fingers(refined, height)
        log(f'Fingers evened: {fingers}')
    joints = {}
    if a.get('smoothJoints', True):
        refined, joints = smooth_joints(refined, height)
        log(f'Wrists, ankles, hands and feet relaxed: {joints}')
    refined.export(f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'fingers': fingers, 'joints': joints, 'faces': int(len(refined.faces)), 'carrySeconds': round(time.time() - started, 1), 'wholeMeshMatchedShare': round(took, 6)}})


if __name__ == '__main__':
    main({'refine': refine, 'carry': carry})
