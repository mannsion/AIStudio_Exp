"""Inside Blender: one outfit as a wardrobe item, made for the finished body (wearlib.py and dresslib.py hold the geometry). In: the body's glb, the body's own picture and the picture of it dressed (the same frame), the mask of each garment in the dressed picture.
The body's silhouette is laid over its picture (a similarity, measured), the masks are read through that camera onto the body's surface, each garment is the cut-out patch of the body's own skin moved out by its measured ease and given thickness (solid, closed rim),
painted from the dressed picture, skinned with the body's weights, and written as item.glb (the body's skeleton, the pieces as skinned meshes) with hide.png (the body's UV space where the cloth covers the skin) and metrics.
usage: blender -b --factory-startup -P dress.py -- <args.json>
args: body, picture, bodyPicture, masks {name: path}, garments [{name, kind, find}], out, name, bodyRef {step, attempt}, textureSize"""
import json
import math
import os
import sys
import time

import numpy as np

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
for place in ('/engine', os.path.join(HERE, '..', '..', 'common'), HERE):
    if os.path.isdir(place) and place not in sys.path:
        sys.path.insert(0, place)
import wearlib as wl
import dresslib as dl
from wearbody import load_body, albedo_of, underwear_faces

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
os.makedirs(OUT, exist_ok=True)
SECONDS = {}
_LAST = [time.time()]


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def lap(name):
    now = time.time()
    SECONDS[name] = round(SECONDS.get(name, 0.) + now - _LAST[0], 2)
    print(f'[phase] {name}: {now - _LAST[0]:.1f}s', flush=True)
    _LAST[0] = now


def gray(path, size=None):
    return wl.read_image(path)[..., 0].astype(np.float64)


# ---- the body and the pictures ------------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
say('Reading the body', 0, 8)
body, arm, skin = load_body(args['body'])
P, F = body['points'], body['tris']
mm = wl.mm_of(P)
picture = wl.read_image(args['picture'])[..., :3].astype(np.float64) * 255
SIZE = picture.shape[0]
lap('Reading the body')

# the body's picture is white behind the person: its silhouette is the figure
say('Laying the body over its picture', 1, 8)
base = wl.read_image(args['bodyPicture'])[..., :3].astype(np.float64) * 255
figure = base.min(axis=2) < 238
calibration, overlap = wl.fit_framing(P, F, figure)
px, py, _ = wl.project(P, 0, SIZE, calibration)
body_sil = wl.silhouette(px, py, F, SIZE)
rows_lo = int(np.nonzero(figure.any(axis=1))[0].min())
rows_hi = int(np.nonzero(figure.any(axis=1))[0].max())
trunk_rows = slice(rows_lo + int(0.30 * (rows_hi - rows_lo)), rows_hi)          # below the arms and the head: torso and legs, the cloth's ground
edge = lambda m: m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
mm_per_px = 1720.0 / max(rows_hi - rows_lo, 1)
perimeter = int(edge(figure)[trunk_rows].sum())
mean_gap_mm = float((body_sil ^ figure)[trunk_rows].sum()) / max(perimeter, 1) * mm_per_px * 0.5
print(f'Framing {calibration}, overlap {overlap:.4f}', flush=True)
lap('Framing')

# ---- the other views: the bare body rendered through a known camera and dressed in the same outfit by the picture model, so each is registered to the body by construction
EXTRA = []
for item in args.get('views', []):
    try:
        pic = wl.read_image(item['picture'])[..., :3].astype(np.float64) * 255
        vm = {name: dl.fill_holes(gray(path)) for name, path in item.get('masks', {}).items()}
        EXTRA.append({'label': item['label'], 'az': float(item['az']), 'picture': pic, 'size': pic.shape[0], 'masks': vm})
        print(f"view {item['label']} ({item['az']} degrees): {len(vm)} masks", flush=True)
    except Exception as error:
        print(f"view {item.get('label')} skipped: {error}", flush=True)
lap('Reading the views')

# ---- which part of the body each garment covers
say('Reading what is worn', 2, 8)
garments = args['garments']
def union_mask(g):
    # a garment's picture is its own mask and those of its parts (the collar, the ribbon, the cuffs of a blouse): they are painted on it, not made apart
    names = [g['name']] + [n for n in g.get('parts', [])]
    found = [gray(args['masks'][n]) for n in names if n in args['masks']]
    return np.maximum.reduce(found) if found else None


masks = {}
base_masks = {}
for g in garments:
    m = union_mask(g)
    if m is not None:
        m = dl.fill_holes(m)
        masks[g['name']] = m
        own = gray(args['masks'][g['name']]) if g['name'] in args['masks'] else m
        parts = [gray(args['masks'][n]) for n in g.get('parts', []) if n in args['masks']]
        base_masks[g['name']] = own * (1 - dl.dilate(np.maximum.reduce(parts), 16)) if parts else own
garments = [g for g in garments if g['name'] in masks]
paint_masks = dict(masks)      # what the picture really shows: the paint is taken only from there
# a pair (shoes, socks, gloves) is drawn symmetrically: when the segmenter finds only one of them, the other is its mirror image about the body's middle
_axis = float(wl.project(np.array([[0.0, 0.0, 0.0]]), 0, SIZE, calibration)[0][0])
for g in garments:
    if g.get('kind') in ('shoes', 'tight'):
        m = masks[g['name']]
        cols = np.round(2 * _axis - np.arange(m.shape[1]) - 1).astype(int)
        ok = (cols >= 0) & (cols < m.shape[1])
        mirrored = np.zeros_like(m)
        mirrored[:, ok] = m[:, cols[ok]]
        masks[g['name']] = np.maximum(m, mirrored)
        base_masks[g['name']] = paint_masks[g['name']]
normals = wl.smooth_normals(P, F, 10)
scores, _, _, _ = dl.garment_fields(body, masks, calibration, SIZE, mm, normals)
# a tight garment (a sock, a glove) is a hair's breadth wider than the body in the picture: its outline is read grown a little more, so no notch is left along its side
for _k, _g in enumerate(garments):
    if _g.get('kind') == 'tight':
        scores[:, _k] = dl.garment_fields(body, {_g['name']: masks[_g['name']]}, calibration, SIZE, mm, normals, edge_pixels=8)[0][:, 0]
fields = dl.label_fields(scores, body, mm)
edges = dl.body_edges(body)
lap('Labelling')

# the grey underwear is part of the body's skin: nothing may leave it showing. Where the garments leave a patch of it bare (a tee that ends above jeans that start below), the nearest garment is grown over it
albedo = albedo_of(skin)
underwear = underwear_faces(body, albedo)
uw_vertex = np.zeros(len(P), bool)
uw_vertex[np.unique(F[underwear])] = True
unit_lengths = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)


def geodesic(sources, limit):
    d = np.where(sources, 0.0, np.inf)
    for _ in range(80):
        new = d.copy()
        np.minimum.at(new, edges[:, 0], d[edges[:, 1]] + unit_lengths)
        np.minimum.at(new, edges[:, 1], d[edges[:, 0]] + unit_lengths)
        new = np.where(new > limit, np.inf, new)
        if np.array_equal(new, d):
            break
        d = new
    return d


covered_now = (fields >= 0).any(axis=1)
for k, g in enumerate(garments):
    if g.get('kind') in ('skirt', 'dress'):
        covered_now |= scores[:, k] > 0.5      # what hangs under a skirt is covered by it
bare_underwear = uw_vertex & ~covered_now
grown_by = {}
if bare_underwear.any() and len(garments) > 0:
    near = geodesic(bare_underwear, 9 * mm)
    reach = near < np.inf
    owner = np.full(len(P), -1)
    best = np.full(len(P), np.inf)
    for k in range(len(garments)):
        if garments[k].get('kind') == 'skirt':
            continue
        dist_k = geodesic(fields[:, k] >= 0, 80 * mm)
        pick = reach & (dist_k < best)
        best[pick] = dist_k[pick]
        owner[pick] = k
    for k in range(len(garments)):
        mine = reach & (owner == k)
        if mine.any():
            fields[mine, k] = np.maximum(fields[mine, k], 0.9)
            grown_by[garments[k]['name']] = int(mine.sum())
    print(f'Underwear left bare by the garments: {int(bare_underwear.sum())} points; grown over by {grown_by}', flush=True)

# garments worn over one another (a tee over jeans): the upper one is grown a little over the lower one, so no slit opens between their hems, and it stands clear of it
LAYER = {'tight': 0, 'shoes': 1, 'fitted': 2, 'loose': 3, 'dress': 2, 'skirt': 2}
for g in garments:
    g['layer'] = g.get('layer', LAYER.get(g.get('kind', 'fitted'), 2))
gap_reach = 13 * mm
near_each = [geodesic(fields[:, k] >= 0, gap_reach) < np.inf for k in range(len(garments))]
uncovered = ~(fields >= 0).any(axis=1)
between = uncovered & (np.sum(near_each, axis=0) >= 2)
print(f'between: {int(between.sum())} uncovered points within reach of two garments', flush=True)
if between.any():
    # a sliver of skin between two garments (a tee that stops a few millimetres above jeans): the upper garment is grown over it
    for k in sorted(range(len(garments)), key=lambda i: -garments[i]['layer']):
        take = between & near_each[k] & (fields[:, k] < 0)
        fields[take, k] = 0.9
        between &= ~take
overlap_reach = 11 * mm
for k, upper in enumerate(garments):
    for m, lower in enumerate(garments):
        if upper['layer'] > lower['layer']:
            reach = geodesic(fields[:, k] >= 0, overlap_reach)
            grow = (reach < np.inf) & (fields[:, m] >= 0) & (fields[:, k] < 0)
            print(f"overlap {upper['name']} over {lower['name']}: {int(grow.sum())} points", flush=True)
            if grow.any():
                fields[grow, k] = 0.9

# the grown patches are steps in the fields: round them, so the edge each leaves is one smooth curve
fields = wl.smooth(fields, edges, 4, keep=0.35)
pieces = []
px_all, py_all, depth_all = wl.project(P, 0, SIZE, calibration)
group_index = {name: i for i, name in enumerate(body['groups'])}
foot_columns = [group_index[n] for n in group_index if n.split(':')[-1] in ('LeftFoot', 'RightFoot', 'LeftToeBase', 'RightToeBase')]
foot_weight = body['weights'][:, foot_columns].sum(axis=1).astype(np.float64)
SHOE = {'sneakers': (13.0, 5.0), 'loafers': (9.0, 4.5), 'heels': (10.0, 4.0), 'boots': (11.0, 5.0), 'default': (10.0, 5.0)}
# ---- clearance against the body
def body_tree():
    from mathutils.bvhtree import BVHTree
    pts = [(float(x), float(-z), float(y)) for x, y, z in P]
    return BVHTree.FromPolygons(pts, [tuple(int(i) for i in t) for t in F], all_triangles=True)


tree = body_tree()


def signed_clearance(points):
    """For each point: how far outside the body's skin it is (negative inside), by the nearest skin point and its normal."""
    from mathutils import Vector
    out = np.zeros(len(points))
    for i, (x, y, z) in enumerate(points):
        hit = tree.find_nearest(Vector((float(x), float(-z), float(y))))
        location, normal, _, distance = hit
        if location is None:
            out[i] = 1e9
            continue
        out[i] = distance if (Vector((float(x), float(-z), float(y))) - location).dot(normal) >= 0 else -distance
    return out




def enforce_clearance(v, redges, mm, target=dl.CLEAR, rounds=6):
    """Pushes a solid shell off the skin wherever its inner face is nearer than `target` (or inside the body): the push is the nearest skin point's way out, smoothed over the surface so it moves cloth, not makes spikes."""
    from mathutils import Vector
    half = len(v) // 2
    for _ in range(rounds):
        inner = v[half:]
        push = np.zeros((half, 3))
        worst = 0.0
        for i, (x, y, z) in enumerate(inner):
            p = Vector((float(x), float(-z), float(y)))
            location, normal, _, distance = tree.find_nearest(p)
            if location is None:
                continue
            outside = (p - location).dot(normal) >= 0
            have = distance if outside else -distance
            if have < target * mm * 0.98:
                n = np.array([normal.x, normal.z, -normal.y])
                push[i] = n * (target * mm - have)
                worst = max(worst, target * mm - have)
        if worst <= 0.02 * target * mm:
            break
        push = wl.smooth(push, redges, 2, keep=0.5)
        # smoothing alone would shrink the push below what is needed: keep the larger of the two
        v[:half] += push
        v[half:] += push
    # whatever the smooth push could not lift (a point in a crease between two bumps of the skin) is set straight onto the skin's normal at the asked clearance
    inner = v[half:]
    for i, (x, y, z) in enumerate(inner):
        p = Vector((float(x), float(-z), float(y)))
        location, normal, _, distance = tree.find_nearest(p)
        if location is None:
            continue
        have = distance if (p - location).dot(normal) >= 0 else -distance
        if have < target * mm * 0.9:
            want = np.array([location.x, location.z, -location.y]) + np.array([normal.x, normal.z, -normal.y]) * target * mm
            shift = want - inner[i]
            v[half + i] += shift
            v[i] += shift
    return v



def unwrap_patch(v, f):
    """A fresh UV layout for a patch of cloth (Blender's own smart unwrap, packed): the body's UV is made for skin, and a collar or a cuff would get a handful of texels in it. Returns (faces, 3, 2) in the glTF's v."""
    mesh = bpy.data.meshes.new('patch')
    verts = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
    mesh.from_pydata(verts.tolist(), [], f.tolist())
    mesh.update()
    obj = bpy.data.objects.new('patch', mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003, area_weight=0.7, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(margin=0.003, rotate=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    flat = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers[0].data.foreach_get('uv', flat)
    uv = flat.reshape(-1, 3, 2).astype(np.float64)
    uv[..., 1] = 1.0 - uv[..., 1]
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    return uv


def near_skin_weights(loft):
    """Cloth near the skin moves as the skin does (it cannot go through a thigh that swings forward); cloth far from it (the flare of a skirt) keeps the skirt's own weights of the hips and the thighs."""
    from mathutils import Vector
    half = loft['half']
    inner = None
    ring_points = loft['v'][half:]          # the inner face: the one nearest the skin
    first = loft['n_top']
    w = loft['w_half']
    skin_w = body['weights']
    for i in range(first, half):
        x, y, z = ring_points[i]
        location, normal, index, distance = tree.find_nearest(Vector((float(x), float(-z), float(y))))
        if location is None:
            continue
        tri = F[index]
        a, b, c = P[tri[0]], P[tri[1]], P[tri[2]]
        p = np.array([location.x, location.z, -location.y])
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-20:
            near = skin_w[tri[0]]
        else:
            wb, wc = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
            near = skin_w[tri[0]] * (1 - wb - wc) + skin_w[tri[1]] * wb + skin_w[tri[2]] * wc
        share = 1.0 - float(np.clip((distance / mm - 18.0) / 40.0, 0, 1))      # 1 within 18 mm of the skin, 0 beyond 58 mm
        share = share * share * (3 - 2 * share)
        w[i] = share * near + (1 - share) * w[i]
    loft['w_half'] = wl.smooth(w, wl.edges_of(loft['faces_surface']), 2, keep=0.7)


under_offset = np.zeros(len(P))     # how far the cloth already worn under stands off each body point (outer face), by body point
for k in sorted(range(len(garments)), key=lambda i: garments[i]['layer']):
    g = garments[k]
    say(f"Shaping the {g['name']}", 3, 8)
    kind = g.get('kind', 'fitted')
    kind = kind if kind in dl.KINDS else 'fitted'
    field = fields[:, k]
    shoe_info = None
    if kind == 'shoes':
        # a shoe is made on each foot: the picture says where it stops (the opening), the foot's bones say what it wraps
        # a pump is cut low at the instep, a trainer or a boot comes up to the ankle
        lower = 30 * mm if g.get('style') == 'heels' else 0.0
        field, y_open = dl.shoe_field(body, scores[:, k], field, px_all, py_all, depth_all, SIZE, calibration, mm, foot_weight, normals, lower=lower)
        fields[:, k] = field
        shoe_info = {'opening': y_open}
    if kind == 'skirt':
        # a skirt hangs from its waistband: the loft's first ring is the body's slice there, there is no fitted top
        top_y = float(P[field >= 0, 1].max()) if (field >= 0).any() else None
        if top_y is None:
            print(f"{g['name']}: nothing of it on the body", flush=True)
            continue
        loft = dl.skirt_piece(body, None, None, masks[g['name']], mm, calibration, SIZE, 'skirt', {'hips': group_index['mixamorig:Hips'], 'left': group_index['mixamorig:LeftUpLeg'], 'right': group_index['mixamorig:RightUpLeg']}, y_top=top_y + 12 * mm)
        if loft is None:
            continue
        near_skin_weights(loft)
        redges = wl.edges_of(loft['faces_surface'])
        v = enforce_clearance(loft['v'], redges, mm)
        stub = {'f': np.zeros((0, 3), np.int64), 'cleaned': np.full(len(P), -1.0), 'loft': loft, 'v': np.zeros((0, 3)), 'src': np.zeros(0)}
        pieces.append({'name': g['name'], 'kind': kind, 'region': stub, 'ease': np.zeros(len(loft['v']) // 2), 'v': v, 'tris': loft['tris'], 'uv': loft['uv'], 'w': np.concatenate([loft['w_half'], loft['w_half']]), 'field': field, 'slots': loft['slots'], 'split_y': top_y + 12 * mm, 'score': scores[:, k]})
        print(f"{g['name']}: loft of {loft['rows']} rows round {loft['columns']} points from {top_y / mm:.0f} mm", flush=True)
        continue
    if kind == 'dress':
        # the fitted top ends at the waist; the picture's silhouette makes the rest
        base_field = field
        top_y = float(P[base_field >= 0, 1].max()) if (base_field >= 0).any() else float(P[:, 1].max())
        y_split = min(top_y - 22 * mm, dl.waist_height(body) - 4 * mm)
        y_split = max(y_split, dl.crotch_height(body) + 60 * mm)
        for _try in range(14):
            field = np.minimum(base_field, (P[:, 1] - y_split) / (6 * mm) * 0.5)
            region = dl.carve_region(body, normals, field, {}, mm)
            if region is None:
                break
            ring = [lp for lp in wl.boundary_loops(region['f']) if abs(region['v'][lp, 1].mean() - y_split) < 4 * mm]
            if len(ring) <= 1:
                break
            y_split += 10 * mm       # the legs were already apart there: the top must end where the body is still one
        print(f"{g['name']}: the fitted top ends at {y_split / mm:.0f} mm", flush=True)
        fields[:, k] = field
    region = dl.carve_region(body, normals, field, {}, mm)
    if region is None:
        print(f"{g['name']}: nothing of it on the body", flush=True)
        continue
    redges = wl.edges_of(region['f'])
    region['uv'], fill = dl.repack_uv(region['v'], region['f'], region['uv'], 7 * mm)
    print(f"{g['name']}: {fill * 100:.0f}% of its texture is cloth", flush=True)
    if kind == 'shoes':
        sole, upper = SHOE.get(g.get('style', 'default'), SHOE['default'])
        ease = dl.shoe_ease(region, g['name'], mm, redges, sole, upper)
    else:
        ease = dl.ease_from_picture(region, masks[g['name']], calibration, SIZE, mm, kind, redges)
    # over cloth already on the skin: clear of its outer face
    exact = np.abs(region['src'] - np.round(region['src'])) < 1e-9
    sid = np.where(exact, region['src'], 0)
    under = np.where(exact, under_offset[sid], 0.0)
    if (under > 0).any():
        ease = np.maximum(ease, under + 1.0 * mm - dl.CLEAR * mm)
        ease = wl.smooth(ease, redges, 6, keep=0.5)
    if kind == 'shoes':
        pass
    slots = None
    if kind in ('skirt', 'dress'):
        loft = dl.skirt_piece(body, region, ease, masks[g['name']], mm, calibration, SIZE, kind, {'hips': group_index['mixamorig:Hips'], 'left': group_index['mixamorig:LeftUpLeg'], 'right': group_index['mixamorig:RightUpLeg']})
        if loft is not None:
            near_skin_weights(loft)
        if loft is None:
            kind_shell = 'fitted'
            v, tris, uv = dl.shell(region, ease, 'fitted', mm)
        else:
            v, tris, uv, slots = loft['v'], loft['tris'], loft['uv'], loft['slots']
            region['loft'] = loft
            redges = wl.edges_of(loft['faces_surface'])
    else:
        v, tris, uv = dl.shell(region, ease, kind, mm)
    if kind == 'shoes':
        # a shoe is one rounded form round the foot, not five toes in a sleeve
        half_n = len(v) // 2
        smooth_outer = wl.smooth(v[:half_n], redges, 40, keep=0.35)
        shift = smooth_outer - v[:half_n]
        v[:half_n] += shift
        v[half_n:] += shift
    v = enforce_clearance(v, redges, mm)
    top = (dl.CLEAR * mm + ease + dl.KINDS[kind]['thickness'] * mm)
    under_offset[sid[exact]] = np.maximum(under_offset[sid[exact]], top[exact])
    if 'loft' in region:
        w = np.concatenate([region['loft']['w_half'], region['loft']['w_half']])
        ease = np.concatenate([ease, np.zeros(len(w) // 2 - len(ease))])
    else:
        w = np.concatenate([region['w'], region['w']])
    pieces.append({'name': g['name'], 'parts': g.get('parts', []), 'kind': kind, 'region': region, 'ease': ease, 'v': v, 'tris': tris, 'uv': uv, 'w': w, 'field': field, 'slots': slots, 'score': scores[:, k], **({'split_y': y_split} if kind == 'dress' and 'loft' in region else {}), **(shoe_info or {})})
    print(f"{g['name']}: {len(region['v'])} points, ease median {np.median(ease) / mm:.1f} mm", flush=True)
lap('Shaping')
if not pieces:
    raise SystemExit('The masks found nothing worn on the body.')


say('Checking the cloth against the skin', 4, 8)
metrics_pieces = []
for piece in pieces:
    half = len(piece['v']) // 2
    inner = piece['v'][half:]
    clearance = signed_clearance(inner)
    piece['clearance'] = clearance
    worst = int(np.argmin(clearance))
    print(f"{piece['name']}: worst inner point at y={inner[worst][1] / mm / 1000 * 1.0:.4f} (body frame {tuple(np.round(inner[worst], 3))}), {int((clearance < 0.5 * mm).sum())} points under 0.5 mm", flush=True)
    print(f"{piece['name']}: inner face clears the skin by min {clearance.min() / mm:.2f} mm, median {np.median(clearance) / mm:.2f} mm, {(clearance < 1.0 * mm).mean() * 100:.2f}% under 1 mm", flush=True)
lap('Clearance')
# the cloth's clearance over the skin at the places a body bends or a hem rests: the inner face, by the level of a joint of the skeleton
REGIONS = {}
bone_y = {n.split(':')[-1]: float(body['bone_heads'][i][1]) for i, n in enumerate(body['bones'])}
for label, joint in (('shoulders', 'LeftArm'), ('chest', 'Spine2'), ('waist', 'Spine'), ('hips', 'Hips'), ('crotch', None), ('knees', 'LeftLeg'), ('ankles', 'LeftFoot')):
    level = dl.crotch_height(body) if joint is None else bone_y.get(joint)
    if level is None:
        continue
    found = []
    for piece in pieces:
        half = len(piece['v']) // 2
        near = np.abs(piece['v'][half:, 1] - level) < 20 * mm
        if near.any():
            found.append(piece['clearance'][near])
    if found:
        allc = np.concatenate(found) / mm
        REGIONS[label] = {'minMm': round(float(allc.min()), 2), 'medianMm': round(float(np.median(allc)), 2), 'points': int(len(allc))}



# ---- paint: the dressed picture, taken onto each piece through the same camera -----------------------------------------------------------
TEXTURE = int(args.get('textureSize', 2048))


def extend_colours(image, covered, rounds=36):
    """The picture's colours pushed outward over what the garment does not cover, so the paint near a hem never takes up the white behind it (done on a quarter-size copy: the colour that far out is only filler)."""
    scale = 2
    h, w = covered.shape
    small_c = covered[:h // scale * scale, :w // scale * scale].reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3)) > 0.5
    small = image[:h // scale * scale, :w // scale * scale].reshape(h // scale, scale, w // scale, scale, 3).mean(axis=(1, 3))
    colour = small * small_c[..., None]
    weight = small_c.astype(np.float64)
    for _ in range(max(6, rounds // scale + 4)):
        def box(a):
            out = a.copy()
            out[1:] += a[:-1]; out[:-1] += a[1:]
            tmp = out.copy()
            tmp[:, 1:] += out[:, :-1]; tmp[:, :-1] += out[:, 1:]
            return tmp
        c, wt = box(colour), box(weight)
        fill = (weight < 0.5) & (wt > 0)
        colour = np.where(fill[..., None], c / np.maximum(wt, 1e-9)[..., None], colour)
        weight = np.where(fill, 1.0, weight)
    if small_c.any():
        colour = np.where(weight[..., None] > 0, colour, np.median(small[small_c], axis=0))
    up = np.repeat(np.repeat(colour, scale, axis=0), scale, axis=1)
    out = image.copy()
    far = np.ones((h, w), bool)
    far[:up.shape[0], :up.shape[1]] = True
    big = np.zeros_like(image)
    big[:up.shape[0], :up.shape[1]] = up
    # what the garment covers keeps its own colour; the rest takes the extended one
    return np.where(covered[..., None], image, big)


_PAINT = {}
solid_masks = {}
_VIEW_PAINT = {}
_VIEW_DEPTH = {}
inner_masks = {}


def blur_picture(image, radius=14):
    out = image.copy()
    for _ in range(3):
        c = np.cumsum(np.pad(out, ((radius, radius), (0, 0), (0, 0)), mode='edge'), axis=0)
        out = (c[2 * radius:] - c[:-2 * radius]) / (2 * radius)
        c = np.cumsum(np.pad(out, ((0, 0), (radius, radius), (0, 0)), mode='edge'), axis=1)
        out = (c[:, 2 * radius:] - c[:, :-2 * radius]) / (2 * radius)
    return out


def even_out(image, mask, radius=42):
    """Plain cloth without the picture's baked shadows: each colour is brought to the garment's own middle brightness by the soft, wide shading round it (a pattern, a stripe, a stitch is narrower than that and stays). A white that was shaded to light grey is white again."""
    m = (mask > 0.5).astype(np.float64)
    if m.sum() < 100:
        return image
    luma = image @ np.array([0.299, 0.587, 0.114])
    soft = blur_picture((luma * m)[..., None], radius)[..., 0] / np.maximum(blur_picture(m[..., None], radius)[..., 0], 1e-3)
    middle = float(np.median(luma[m > 0.5]))
    factor = np.clip(middle / np.maximum(soft, 1.0), 0.85, 1.25)
    # only where there is cloth around: beyond the garment the colour is the nearest cloth's, and keeps that
    return np.clip(image * factor[..., None], 0, 255)


_TRUST = {}


def trusted_view(view, name, vmask):
    """A dressed view is used for a garment only if it really shows that garment: the mask is not tiny and the cloth in it is the colour the front shows (a picture model sometimes dresses only the top in a side view, and the segmenter then names skin as the skirt: skin on a skirt is worse than a plain back)."""
    key = (view['label'], name)
    if key in _TRUST:
        return _TRUST[key]
    own = paint_masks.get(name)
    ok = False
    if own is not None and (vmask > 0.5).any() and (own > 0.5).any():
        area = float((vmask > 0.5).sum()) / max(float((own > 0.5).sum()), 1.0) * (picture.shape[0] / view['size']) ** 2
        c_view = np.median(view['picture'][vmask > 0.5], axis=0)
        c_front = np.median(picture[own > 0.5], axis=0)
        ok = area > 0.2 and float(np.abs(c_view - c_front).max()) < 40
        print(f"view {view['label']}, {name}: area {area:.2f} of the front's, colour off by {float(np.abs(c_view - c_front).max()):.0f}: {'used' if ok else 'not used'}", flush=True)
    _TRUST[key] = ok
    return ok


def view_depth(view):
    """The depth of everything (body and every piece's outer face) seen from a view's camera, one picture of it, made once."""
    key = view['label']
    if key in _VIEW_DEPTH:
        return _VIEW_DEPTH[key]
    verts = [P]
    tri_list = [F]
    base = len(P)
    for piece in pieces:
        outer_count = piece['region']['loft']['outer_count'] if 'loft' in piece['region'] else len(piece['region']['f'])
        verts.append(piece['v'])
        tri_list.append(piece['tris'][:outer_count] + base)
        base += len(piece['v'])
    all_v, all_f = np.concatenate(verts), np.concatenate(tri_list)
    size = view['size']
    px_, py_, z_ = wl.project(all_v, view['az'], size)
    order = np.argsort(-z_[all_f].mean(axis=1))
    coords = np.stack([px_[all_f], py_[all_f]], axis=2)
    ids = wl.raster_ids(coords[order], size, order)
    gy, gx = np.mgrid[0:size, 0:size]
    depth = wl.depth_of(ids, gx + 0.5, gy + 0.5, all_v, all_f, view['az'], size, (1.0, 0.0, 0.0))
    _VIEW_DEPTH[key] = depth
    return depth


def bake(piece, mask, which=0):
    """The piece's texture (for the faces of one UV slot): for every texel of its UV triangles, the point of the outer surface there, seen through the camera of the picture. Returns the texture (T, T, 3) uint8."""
    inside_pixels = mask > 0.5
    mean_colour = np.median(picture[inside_pixels], axis=0) if inside_pixels.any() else np.array([200., 200., 200.])
    tris, uv, v = piece['tris'], piece['uv'], piece['v']
    outer_count = piece['region']['loft']['outer_count'] if 'loft' in piece['region'] else len(piece['region']['f'])
    slots = piece['slots'] if piece['slots'] is not None else np.zeros(len(tris), int)
    mine = [fi for fi in range(outer_count) if slots[fi] == which]
    key = id(mask)
    if key not in _PAINT:
        solid_mask = 1.0 - dl.dilate(1.0 - (mask > 0.5).astype(np.float64), 3)   # the outline pixels carry the white behind them: shrink before pushing the colour out
        colours_ = extend_colours(picture, solid_mask > 0.5, 36)
        base_ = base_masks.get(piece['name'], mask)
        colours_ = even_out(colours_, base_)
        if EXTRA and not piece.get('parts') and piece.get('kind') in ('skirt', 'dress'):
            # (so the front and the other cameras agree on plain cloth: no panel edge where one takes over)
            mid_f = np.median(colours_[solid_mask > 0.5], axis=0)
            colours_ = 0.5 * colours_ + 0.5 * mid_f
        solid_base = 1.0 - dl.dilate(1.0 - (base_ > 0.5).astype(np.float64), 3)
        back_ = extend_colours(picture, solid_base > 0.5, 120) if (base_ != mask).any() else colours_
        _PAINT[key] = (colours_, back_, dl.dilate((mask > 0.5).astype(np.float64), 10), blur_picture(colours_, 7))
        solid_masks[key] = solid_mask
        inner_masks[key] = 1.0 - dl.dilate(1.0 - solid_mask, 16)
    colours, back_colours, seen_mask, soft_colours = _PAINT[key]
    # which triangle owns each texel: the outer faces drawn into an id picture
    coords = uv[mine] * TEXTURE
    drawn = wl.raster_ids(coords, TEXTURE, np.array(mine))
    owner = drawn
    # a sliver of a triangle can hold no pixel centre: its own middle texel is given to it, so no triangle is ever left unpainted
    present = np.zeros(len(uv), bool)
    present[np.unique(drawn[drawn >= 0])] = True
    lost = [fi for fi in mine if not present[fi]]
    if lost:
        mid = (uv[lost] * TEXTURE).mean(axis=1)
        mx = np.clip(mid[:, 0].astype(int), 0, TEXTURE - 1)
        my = np.clip(mid[:, 1].astype(int), 0, TEXTURE - 1)
        free = owner[my, mx] < 0
        owner[my[free], mx[free]] = np.array(lost)[free]
    gy, gx = np.nonzero(owner >= 0)
    fid = owner[gy, gx]
    c = uv[fid] * TEXTURE                                   # (n, 3, 2)
    xs, ys = c[..., 0], c[..., 1]
    cx, cy = gx + 0.5, gy + 0.5
    den = (ys[:, 1] - ys[:, 2]) * (xs[:, 0] - xs[:, 2]) + (xs[:, 2] - xs[:, 1]) * (ys[:, 0] - ys[:, 2])
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l0 = ((ys[:, 1] - ys[:, 2]) * (cx - xs[:, 2]) + (xs[:, 2] - xs[:, 1]) * (cy - ys[:, 2])) / den
    l1 = ((ys[:, 2] - ys[:, 0]) * (cx - xs[:, 2]) + (xs[:, 0] - xs[:, 2]) * (cy - ys[:, 2])) / den
    l2 = 1 - l0 - l1
    corner = tris[fid]
    point = l0[:, None] * v[corner[:, 0]] + l1[:, None] * v[corner[:, 1]] + l2[:, None] * v[corner[:, 2]]
    ppx, ppy, _ = wl.project(point, 0, SIZE, calibration)
    normal = np.cross(v[corner[:, 1]] - v[corner[:, 0]], v[corner[:, 2]] - v[corner[:, 0]])
    length = np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
    facing = np.abs(normal[:, 2]) / length
    # where the surface turns edge-on to the camera the picture only has its outline pixels: those texels take the colour a few pixels inside the outline, on the face the picture does show
    edge = np.clip((0.5 - facing) / 0.3, 0, 1)
    # (only the texels at the garment's outline in the picture: inside it a steep surface, a neckline, is seen well enough as it is)
    edge = edge * (wl.sample(inner_masks[key][..., None], ppx, ppy)[:, 0] < 0.5)
    plane = np.maximum(np.hypot(normal[:, 0], normal[:, 1]) / length, 1e-9)
    sign = np.where(normal[:, 2] >= 0, 1.0, 1.0)
    ux, uy = -normal[:, 0] / length / plane, normal[:, 1] / length / plane          # inward, in the picture
    ppx = ppx + 9.0 * edge * ux
    ppy = ppy + 9.0 * edge * uy
    # a texel still outside the garment in the picture goes on inward until it is in (the outline can lie further out than the picture's mask, and what is beyond the mask is not the garment)
    solid = (solid_masks[key] if key in solid_masks else None)
    if solid is not None:
        usable = (np.hypot(normal[:, 0], normal[:, 1]) / length) > 0.3
        for _ in range(6):
            out = (wl.sample(solid[..., None], ppx, ppy)[:, 0] < 0.5) & usable
            if not out.any():
                break
            ppx = np.where(out, ppx + 7.0 * ux, ppx)
            ppy = np.where(out, ppy + 7.0 * uy, ppy)
    colour = wl.sample(colours, ppx, ppy)
    if not piece.get('parts'):
        # seen edge-on the picture has a few pixels for a wide strip of cloth: its fine grain would be dragged out into streaks, so there it is the cloth's soft tone
        grain = np.clip((edge - 0.25) / 0.5, 0, 1)[:, None] * 0.8
        colour = (1 - grain) * colour + grain * wl.sample(soft_colours, ppx, ppy)
    # the back of a garment is not in the picture: its details (a ribbon, a collar, pockets) are on the front only, so the back takes the cloth's own colour
    back = np.clip((0.12 - normal[:, 2] / length) / 0.3, 0, 1)[:, None]
    colour = (1 - back) * colour + back * wl.sample(back_colours, ppx, ppy)
    seen = wl.sample(seen_mask[..., None], ppx, ppy)
    colour = seen * colour + (1 - seen) * mean_colour
    if EXTRA:
        # the cloth seen from the other cameras: each takes the texels it faces, and sees (no body, arm or other cloth in front), weighted by how squarely it faces them
        n_out = normal / length[:, None]
        front_w = np.clip(n_out @ (wl.camera(0)[0] / np.linalg.norm(wl.camera(0)[0])), 0, 1) ** 2
        total = np.zeros(len(point))
        acc = np.zeros((len(point), 3))
        for view in EXTRA:
            vmask = view['masks'].get(piece['name'])
            if vmask is None or not trusted_view(view, piece['name'], vmask):
                continue
            key_v = (view['label'], piece['name'])
            if key_v not in _VIEW_PAINT:
                solid_v = 1.0 - dl.dilate(1.0 - (vmask > 0.5).astype(np.float64), 3)
                cv = extend_colours(view['picture'], solid_v > 0.5, 24)
                if not piece.get('parts'):
                    cv = even_out(cv, solid_v, 90)
                    mid = np.median(cv[solid_v > 0.5], axis=0)
                    cv = 0.35 * cv + 0.65 * mid        # (a view is lit by its own picture's light: the baked shadows go as they do on the front)
                _VIEW_PAINT[key_v] = (cv, solid_v)
            colours_v, solid_v = _VIEW_PAINT[key_v]
            vx, vy, vz = wl.project(point, view['az'], view['size'])
            to_cam = wl.camera(view['az'])[0] - point
            to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-9)
            facing_v = np.clip(((n_out * to_cam).sum(axis=1) - 0.15) / 0.85, 0, 1) ** 2
            depth_buf = view_depth(view)
            ix = np.clip(vx.astype(int), 0, view['size'] - 1)
            iy = np.clip(vy.astype(int), 0, view['size'] - 1)
            visible = depth_buf[iy, ix] > vz - 9.0 * mm      # nothing nearer the camera than the cloth (a slope drops by a few mm in a pixel, so a tight depth match flickers)
            inside = wl.sample(solid_v[..., None], vx, vy)[:, 0] > 0.5
            w_v = facing_v * visible * inside
            acc += w_v[:, None] * wl.sample(colours_v, vx, vy)
            total += w_v
        # (the front keeps a base weight: at the sides both cameras see the cloth edge-on and neither is to be believed over the other)
        share = (total / (total + front_w + 0.35)) * (total > 0.05)
        other = acc / np.maximum(total, 1e-9)[:, None]
    else:
        share = None
    image = np.zeros((TEXTURE, TEXTURE, 3), np.float32)
    weight = np.zeros((TEXTURE, TEXTURE), np.float32)
    image[gy, gx] = colour
    weight[gy, gx] = 1
    if share is not None:
        share_img = np.zeros((TEXTURE, TEXTURE), np.float32)
        other_img = np.zeros((TEXTURE, TEXTURE, 3), np.float32)
        share_img[gy, gx] = share
        other_img[gy, gx] = other * share[:, None]
    # a gutter of a few texels round every island, so filtering never reaches the empty
    for _ in range(7):
        filled = weight > 0
        near = np.zeros((TEXTURE, TEXTURE), bool)
        near[1:] |= filled[:-1]; near[:-1] |= filled[1:]; near[:, 1:] |= filled[:, :-1]; near[:, :-1] |= filled[:, 1:]
        grow = near & ~filled
        ys, xs = np.nonzero(grow)
        total = np.zeros((len(ys), 3), np.float32)
        count = np.zeros(len(ys), np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = np.clip(ys + dy, 0, TEXTURE - 1), np.clip(xs + dx, 0, TEXTURE - 1)
            ok = filled[yy, xx]
            total += image[yy, xx] * ok[:, None]
            count += ok
        image[ys, xs] = total / np.maximum(count, 1)[:, None]
        weight[ys, xs] = 1
    if share is not None:
        # the other cameras' share is smoothed over the texture, so the seam between what two cameras saw is a soft one, not a speckle
        def box(a, r=4):
            pad = np.pad(a, [(r, r), (r, r)] + [(0, 0)] * (a.ndim - 2))
            c = np.cumsum(np.cumsum(pad, axis=0), axis=1)
            c = np.pad(c, [(1, 0), (1, 0)] + [(0, 0)] * (a.ndim - 2))
            n = 2 * r + 1
            return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)
        s = box(share_img)
        o = box(other_img) / np.maximum(s, 1e-4)[..., None]
        s = np.clip(s * 1.6, 0, 1)[..., None]
        image = np.where(weight[..., None] > 0, (1 - s) * image + s * o, image)
    return np.clip(image, 0, 255).astype(np.uint8)


say('Painting', 5, 8)
for piece in pieces:
    count = 2 if piece['slots'] is not None and (piece['slots'] == 1).any() else 1
    piece['textures'] = [bake(piece, paint_masks[piece['name']], s) for s in range(count)]
    for s, texture in enumerate(piece['textures']):
        wl.write_png(f"{OUT}/_{piece['name']}_{s}.png", texture)
lap('Painting')

# ---- skin weights: at most 4 a point, normalised
for piece in pieces:
    w = piece['w']
    idx = np.argsort(-w, axis=1)[:, :4]
    w4 = np.zeros_like(w)
    np.put_along_axis(w4, idx, np.take_along_axis(w, idx, 1), 1)
    piece['w4'] = w4 / np.maximum(w4.sum(axis=1, keepdims=True), 1e-9)

# ---- hide: the body's UV space where the cloth covers the skin, a safe margin inside every hem
HIDE = int(args.get('hideSize', 4096))
inside_depth = np.full(len(P), np.inf)
covered = np.zeros(len(P), bool)
for piece in pieces:
    covered |= piece['region']['cleaned'] >= 0
    if 'split_y' in piece:
        # the body inside a skirt or a dress, from the crotch up to where the cloth starts: always under it, and in a bend the belly or the hip comes out of the cloth's top if it is drawn, so it is not
        crotch = dl.crotch_height(body) + 8 * mm       # (not lower: the thighs are seen from below when a hem lifts, and a hidden body there is a hollow)
        covered |= (P[:, 1] > crotch) & (P[:, 1] < piece['split_y']) & (piece['score'] > 0.5)
rim_vertices = np.zeros(len(P), bool)
covered_for_underwear = covered.copy()
for _k, _g in enumerate(garments):
    if _g.get('kind') in ('skirt', 'dress'):
        covered_for_underwear |= scores[:, _k] > 0.5
STILL_BARE = int((uw_vertex & ~covered_for_underwear).sum())
cover_faces = covered[F].all(axis=1)
partial = covered[F].any(axis=1) & ~cover_faces
rim_vertices[np.unique(F[partial])] = True
rim_vertices &= covered
dist = np.where(rim_vertices | ~covered, 0.0, np.inf)
lengths = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
for _ in range(60):
    new = dist.copy()
    np.minimum.at(new, edges[:, 0], dist[edges[:, 1]] + lengths)
    np.minimum.at(new, edges[:, 1], dist[edges[:, 0]] + lengths)
    if np.array_equal(new, dist):
        break
    dist = new
margin = float(args.get('hideMargin', 4.0)) * mm
hidden_face = (dist[F] > margin).all(axis=1) & body['skin_polygon']        # (the head has its own atlas: the hide mask is made for the body's)
uvc = body['uv']
centre = uvc.mean(axis=1)
col = np.clip((centre[:, 0] * HIDE).astype(int), 0, HIDE - 1)
row = np.clip((centre[:, 1] * HIDE).astype(int), 0, HIDE - 1)
mask_array = (wl.raster_ids(uvc[hidden_face] * HIDE, HIDE) >= 0).astype(np.uint8) * 255
# the viewer reads the mask at each triangle's centroid: make that read give exactly this set
# a texel that holds the centroid of a hidden triangle and of a visible one stays black: a skin triangle may never be lost to a collision (the other, under the cloth, only shows in a rare pose)
mask_array[row[hidden_face], col[hidden_face]] = 255
visible_skin = ~hidden_face & body['skin_polygon']        # (the head's centroids are in another atlas: they say nothing about this mask)
mask_array[row[visible_skin], col[visible_skin]] = 0
wl.write_png(f'{OUT}/hide.png', mask_array)
read_back = mask_array[row, col] > 127
shown_under = hidden_face & ~read_back
print(f'  under the cloth but still drawn: {int(shown_under.sum())}', flush=True)
print(f'Hide: {int(hidden_face.sum())} of {len(F)} body triangles hidden, {int(shown_under.sum())} of them still drawn (shared texel)', flush=True)
HIDE_STATS = {'hiddenTriangles': int(hidden_face.sum()), 'bodyTriangles': int(len(F)), 'stillDrawn': int(shown_under.sum()), 'maskSize': HIDE}
lap('Hide mask')

# ---- the item in Blender: the body's skeleton and the pieces
say('Writing the item', 6, 8)
scene = bpy.context.scene
for o in list(scene.objects):
    if o is not arm:
        bpy.data.objects.remove(o, do_unlink=True)
for piece in pieces:
    name = 'Outfit_' + piece['name']
    mesh = bpy.data.meshes.new(name)
    verts = np.c_[piece['v'][:, 0], -piece['v'][:, 2], piece['v'][:, 1]]
    tris = piece['tris']
    mesh.from_pydata(verts.tolist(), [], tris.tolist())
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.set_sharp_from_angle(angle=math.radians(50))
    layer = mesh.uv_layers.new(name='UVMap')
    flat = piece['uv'].reshape(-1, 2).copy()
    flat[:, 1] = 1.0 - flat[:, 1]
    layer.data.foreach_set('uv', flat.ravel())
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    group_names = body['groups']
    for g in group_names:
        obj.vertex_groups.new(name=g)
    w4 = piece['w4']
    for j in range(w4.shape[1]):
        rows = np.nonzero(w4[:, j] > 1e-4)[0]
        for i in rows:
            obj.vertex_groups[j].add([int(i)], float(w4[i, j]), 'REPLACE')
    for s_index in range(len(piece['textures'])):
        img = bpy.data.images.load(f"{OUT}/_{piece['name']}_{s_index}.png")
        img.pack()
        material = bpy.data.materials.new(f"{piece['name']}" if s_index == 0 else f"{piece['name']}_{s_index}")
        material.use_nodes = True
        tree_nodes = material.node_tree
        bsdf = tree_nodes.nodes['Principled BSDF']
        tex = tree_nodes.nodes.new('ShaderNodeTexImage')
        tex.image = img
        tree_nodes.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        bsdf.inputs['Roughness'].default_value = 0.85
        bsdf.inputs['Metallic'].default_value = 0.0
        material.use_backface_culling = True       # a closed solid: only its outside is drawn
        mesh.materials.append(material)
    if piece['slots'] is not None:
        mesh.polygons.foreach_set('material_index', piece['slots'].astype(np.int32))
    obj.parent = arm
    modifier = obj.modifiers.new('Armature', 'ARMATURE')
    modifier.object = arm
scene['aistudio'] = {'kind': 'outfit', 'name': args.get('name', 'outfit'), 'body': args.get('bodyRef', {}), 'springs': []}
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=f'{OUT}/item.glb', export_format='GLB', use_selection=False, export_skins=True, export_morph=False, export_extras=True, export_apply=False, export_yup=True)
lap('Writing')

json.dump({'framing': {'scale': round(calibration[0], 4), 'dx': calibration[1], 'dy': calibration[2], 'overlap': round(float(overlap), 4), 'torsoAndLegsGapMm': round(mean_gap_mm, 2)}, 'clearanceByRegion': REGIONS, 'seconds': SECONDS, 'hide': HIDE_STATS, 'underwear': {'points': int(uw_vertex.sum()), 'bareBefore': int(bare_underwear.sum()), 'grownOver': grown_by, 'stillBare': STILL_BARE},
           'pieces': [{'name': p['name'], 'kind': p['kind'], 'triangles': int(len(p['tris'])), 'easeMm': [round(float(np.percentile(p['ease'], q)) / mm, 2) for q in (5, 50, 95)],
                       'clearanceMm': [round(float(np.percentile(p['clearance'], q)) / mm, 2) for q in (0, 1, 50)], 'underOneMm': round(float((p['clearance'] < mm).mean()), 4)} for p in pieces]},
          open(f'{OUT}/dress.json', 'w'), indent=1)
