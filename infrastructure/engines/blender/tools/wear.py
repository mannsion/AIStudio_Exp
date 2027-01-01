"""Inside Blender: the pieces a person wears go on them. The painted pieces come as one mesh (`piece`) with where each point goes (`place`), which piece each point is (`labels`) and what each is (`pieces`: name, kind hair / loose / tight / shoes,
swing for what hangs). Each becomes its own mesh named `Hair` or `Outfit_<name>`, so a game can take it off. Weights come from the skin under each point, averaged a little so a fold does not jump between bones, at most 4 a point.
What hangs (hair, a skirt) gets chains of spring bones under the head or the hips: the part near the anchor follows the body, the rest follows its chain. What a piece covers of the body goes (only the faces: the shape keys keep their vertices),
or the skin would come through when the person moves; the scalp under hair stays, so a swinging lock never shows a hole. The pieces show both of their sides: they are open surfaces.
With `cards` (HairDeck's rig, hair_rig.npz) the hair is its cards and its own chains instead, fitted to this head."""
import bpy
import bmesh
import json
import math
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['person'], disable_bone_shape=True)
armature = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
# the skin: the biggest mesh with weights that is not a piece already worn
skin = max((o for o in meshes if len(o.vertex_groups) and not o.get('worn')), key=lambda o: len(o.data.vertices))
world = skin.matrix_world
rest = np.array([list(world @ v.co) for v in skin.data.vertices])
height = float(np.ptp(rest[:, 2]))


def short(name):
    return name.split(':')[-1].replace('mixamorig', '').lstrip('_')


def bone_named(ending):
    return next((bone for bone in armature.data.bones if short(bone.name) == ending), None)


# ---- the skin's triangles and weights, once
triangles = []
for polygon in skin.data.polygons:
    corners = list(polygon.vertices)
    for k in range(1, len(corners) - 1):
        triangles.append((corners[0], corners[k], corners[k + 1]))
triangles = np.array(triangles)
tree = BVHTree.FromPolygons([tuple(p) for p in rest.tolist()], triangles.tolist(), all_triangles=True)
names = [group.name for group in skin.vertex_groups]
weights = np.zeros((len(skin.data.vertices), len(names)), dtype=np.float32)
for vertex in skin.data.vertices:
    for link in vertex.groups:
        if link.group < len(names):
            weights[vertex.index, link.group] = link.weight
print(f'Weights from {len(names)} bones on {len(skin.data.vertices)} points of the skin', flush=True)


def skin_weights(points, edges, smooth):
    """The skin's weights under each point: the nearest point of the skin's surface, averaged along the piece's edges."""
    taken = np.zeros((len(points), len(names)), dtype=np.float32)
    for index, point in enumerate(points.tolist()):
        location, _, face, _ = tree.find_nearest(Vector(point))
        a, b, c = triangles[face]
        pa, pb, pc = rest[a], rest[b], rest[c]
        v0, v1, v2 = pb - pa, pc - pa, np.array(location) - pa
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        under = d00 * d11 - d01 * d01
        if abs(under) < 1e-20:
            taken[index] = weights[a]
            continue
        w1, w2 = (d11 * d20 - d01 * d21) / under, (d00 * d21 - d01 * d20) / under
        taken[index] = weights[a] * (1 - w1 - w2) + weights[b] * w1 + weights[c] * w2
    count = np.bincount(edges.ravel(), minlength=len(points)).astype(np.float32)[:, None]
    for _ in range(smooth):
        total = np.zeros_like(taken)
        np.add.at(total, edges[:, 0], taken[edges[:, 1]])
        np.add.at(total, edges[:, 1], taken[edges[:, 0]])
        taken = 0.5 * taken + 0.5 * total / np.maximum(count, 1)
    return taken


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---- the pieces: one joined mesh in the place the fit gave it
joined = None
labels = np.zeros(0, np.int32)
listed = []
if args.get('piece'):
    known = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=args['piece'])
    fresh = [o for o in bpy.context.scene.objects if o not in known]
    parts = [o for o in fresh if o.type == 'MESH']
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in fresh:
        if o is not joined and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    for material in joined.data.materials:
        material.use_backface_culling = False
    place = np.load(args['place'])
    if len(place) != len(joined.data.vertices):
        raise RuntimeError(f'The fit has {len(place)} points and the pieces {len(joined.data.vertices)}.')
    joined.data.vertices.foreach_set('co', np.c_[place[:, 0], -place[:, 2], place[:, 1]].astype(np.float32).ravel())
    joined.data.update()
    labels = np.load(args['labels']) if args.get('labels') else np.zeros(len(place), np.int32)
    listed = json.load(open(args['pieces']))['pieces'] if args.get('pieces') else [{'name': args.get('name') or 'piece', 'kind': 'loose'}]


head = bone_named('Head')
hips = bone_named('Hips')
head_at = world @ head.head_local
head_points = rest[(rest[:, 2] > head_at.z) & (np.abs(rest[:, 0] - head_at.x) < (rest[:, 2].max() - head_at.z) * 1.5)]
head_top = float(head_points[:, 2].max())
head_centre = np.array([(head_points[:, 0].min() + head_points[:, 0].max()) / 2, (head_points[:, 1].min() + head_points[:, 1].max()) / 2])

pending_bones = []      # (name, head, tail, parent name), made together in edit mode
springs = []
worn = {}


def chain_weights(points, anchor_z, bins, parent, label, stiffness, count, ramp, up_to=None):
    """Chains of spring bones for what hangs from `anchor_z` down: the points are grouped into `bins` locks by their angle around the middle of the piece; each lock's chain follows its own middle down.
    Returns {point: [(bone name, weight)]} for the part that follows its chain, and `hold`, how much of each point stays with the body (1 at the anchor, 0 once `ramp` below it)."""
    around = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    width = 2 * math.pi / bins
    first = np.floor((around + math.pi) / width).astype(int) % bins
    chains = []
    for lock in range(bins):
        inside = (first == lock) & (points[:, 2] < anchor_z - 1e-6)
        if inside.sum() < 12:
            chains.append(None)
            continue
        low = float(np.percentile(points[inside, 2], 1.5))
        if anchor_z - low < height * 0.02:
            chains.append(None)
            continue
        joints = max(2, min(count, int(round((anchor_z - low) / (height * 0.045)))))
        levels = np.linspace(anchor_z, low, joints + 1)
        middle = []
        for k, z in enumerate(levels):
            near = inside & (np.abs(points[:, 2] - z) < (levels[0] - levels[1]) * 0.75)
            middle.append(np.median(points[near, :2], axis=0) if near.sum() > 3 else None)
        # a joint with nothing around it takes the line between its neighbours
        for k in range(len(middle)):
            if middle[k] is None:
                before = next((middle[j] for j in range(k - 1, -1, -1) if middle[j] is not None), None)
                after = next((middle[j] for j in range(k + 1, len(middle)) if middle[j] is not None), None)
                middle[k] = before if after is None else after if before is None else (before + after) / 2
        if middle[0] is None:
            chains.append(None)
            continue
        chains.append({'z': levels, 'xy': np.array(middle)})
    index = {}
    taken = {}
    for lock, chain in enumerate(chains):
        if chain is None:
            continue
        index[lock] = len(springs)
        bones = []
        for k in range(len(chain['z']) - 1):
            bone = f'hair_{len(springs):03d}_{k:02d}'
            bones.append(bone)
            pending_bones.append((bone, Vector((*chain['xy'][k], chain['z'][k])), Vector((*chain['xy'][k + 1], chain['z'][k + 1])), parent if k == 0 else bones[-2]))
        springs.append({'bones': bones, 'stiffness': float(stiffness), 'piece': label, 'parent': parent})
    # each point follows the two nearest locks, by angle, along each one's length
    for slot in range(len(points)):
        if points[slot, 2] >= anchor_z:
            continue
        fraction = (around[slot] + math.pi) / width - 0.5
        low_lock, share = int(math.floor(fraction)), fraction - math.floor(fraction)
        picks = []
        for lock, weight in ((low_lock % bins, 1 - share), ((low_lock + 1) % bins, share)):
            # the lock itself, or the nearest that has a chain
            for step in range(bins):
                for other in ((lock + step) % bins, (lock - step) % bins):
                    if chains[other] is not None:
                        picks.append((other, weight))
                        break
                else:
                    continue
                break
        along = {}
        for lock, weight in picks:
            chain = chains[lock]
            z = chain['z']
            t = (z[0] - points[slot, 2]) / max(z[0] - z[-1], 1e-6) * (len(z) - 1)
            t = min(max(t, 0.0), len(z) - 1.0001)
            k = int(t)
            fraction_k = t - k
            name = springs[index[lock]]['bones']
            for bone, value in ((name[k], 1 - fraction_k), (name[min(k + 1, len(name) - 1)], fraction_k)):
                along[bone] = along.get(bone, 0.0) + weight * value
        taken[slot] = list(along.items())
    return taken


def make_bones():
    """The spring bones, in edit mode, each under the bone it hangs from."""
    if not pending_bones:
        return
    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    inverse = world.inverted()
    edit = armature.data.edit_bones
    for name, start, end, parent in pending_bones:
        bone = edit.new(name)
        bone.head, bone.tail = inverse @ start, inverse @ end
        bone.parent = edit[parent]
        bone.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    armature.select_set(False)


def part(index):
    """One piece as an object of its own: its points, in their order, with the material and UVs they had."""
    bm = bmesh.new()
    bm.from_mesh(joined.data)
    bm.verts.ensure_lookup_table()
    away = [v for v in bm.verts if labels[v.index] != index]
    bmesh.ops.delete(bm, geom=away, context='VERTS')
    mesh = bpy.data.meshes.new(f'piece{index}')
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.clear()
    for material in joined.data.materials:
        mesh.materials.append(material)
    return mesh


# the part of the piece that is the same in each: what the body covers
def covered_by(mesh_points, polygons, reach, margin_openings):
    cover = BVHTree.FromPolygons([tuple(p) for p in mesh_points.tolist()], polygons, all_triangles=False)
    normals = np.array([list((world.to_3x3() @ v.normal).normalized()) for v in skin.data.vertices])
    low, high = mesh_points.min(axis=0) - reach, mesh_points.max(axis=0) + reach
    nearby = np.nonzero(((rest > low) & (rest < high)).all(axis=1))[0]
    covered = np.zeros(len(rest), bool)
    for index in nearby.tolist():
        origin = Vector(rest[index].tolist())
        way = Vector(normals[index].tolist())
        if cover.ray_cast(origin + way * 1e-5, way, reach)[0] is not None or cover.ray_cast(origin - way * 1e-5, -way, reach)[0] is not None:
            covered[index] = True
    return covered


hidden_faces = np.zeros(len(skin.data.polygons), bool)
for index, spec in enumerate(listed):
    mesh = part(index)
    if not len(mesh.vertices):
        print(f"{spec['name']}: no points of it are left", flush=True)
        continue
    kind = spec.get('kind', 'loose')
    label = 'Hair' if kind == 'hair' else f"Outfit_{spec['name']}"
    mesh.name = label
    piece = bpy.data.objects.new(label, mesh)
    bpy.context.scene.collection.objects.link(piece)
    piece['worn'] = True
    piece['kind'] = kind
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    points = np.array([list(v.co) for v in mesh.vertices])
    edges = np.array([e.vertices for e in mesh.edges])
    taken = skin_weights(points, edges, int(args.get('smooth', 8)))
    chains = {}
    if kind == 'hair':
        centre = head_centre
        top = head_top
        ear = head_at.z + float(args.get('earLine', 0.4)) * (top - head_at.z)
        ramp = (top - head_at.z) * 0.15
        chains = chain_weights(points, ear, int(args.get('locks', 14)), head.name, label, float(args.get('hairStiffness', 0.7)), int(args.get('hairBones', 6)), ramp)
        hold = smoothstep(1 - (ear - points[:, 2]) / ramp)
        # the cap (above the ear line) is the head's, whole; below, the weight goes to the lock the point hangs in
        head_column = names.index(head.name) if head.name in names else None
        taken[:] = 0
        if head_column is not None:
            taken[:, head_column] = 1
    elif spec.get('swing'):
        centre = points[:, :2].mean(axis=0)
        anchor = float(np.percentile(points[:, 2], 100)) - (float(np.ptp(points[:, 2])) * float(args.get('skirtHold', 0.15)))
        ramp = float(np.ptp(points[:, 2])) * 0.3
        parent = (bone_named('Spine') or hips).name
        chains = chain_weights(points, anchor, int(args.get('skirtLocks', 16)), hips.name, label, float(args.get('skirtStiffness', 0.6)), int(args.get('skirtBones', 3)), ramp)
        hold = 1 - 0.85 * smoothstep((anchor - points[:, 2]) / ramp)
        hold = np.where(points[:, 2] >= anchor, 1.0, hold)
    else:
        hold = np.ones(len(points))
    # the weights: `hold` of the skin's, the rest along the chains; the four greatest of all, together one
    extra = sorted({bone for slot in chains.values() for bone, _ in slot})
    columns = len(names)
    full = np.zeros((len(points), columns + len(extra)), dtype=np.float32)
    full[:, :columns] = taken * hold[:, None]
    for slot, pairs in chains.items():
        share = float(1 - hold[slot])
        total = sum(weight for _, weight in pairs) or 1.0
        for bone, weight in pairs:
            full[slot, columns + extra.index(bone)] += share * weight / total
    order = np.argsort(-full, axis=1)[:, :4]
    keep = np.take_along_axis(full, order, axis=1)
    keep /= np.maximum(keep.sum(axis=1, keepdims=True), 1e-6)
    groups = {}
    labels_of = names + extra
    for point in range(len(points)):
        for bone, weight in zip(order[point].tolist(), keep[point].tolist()):
            if weight > 1e-4:
                name = labels_of[bone]
                if name not in groups:
                    groups[name] = piece.vertex_groups.new(name=name)
                groups[name].add([point], weight, 'REPLACE')
    piece.parent = armature
    piece.modifiers.new('Armature', 'ARMATURE').object = armature
    # what it covers: a point of the skin whose normal meets the piece soon after leaving the skin, and whose neighbours all do too; hair covers nothing, the scalp under it stays
    gone = 0
    if kind != 'hair':
        polygons = [tuple(p.vertices) for p in mesh.polygons]
        cover = covered_by(points, polygons, height * float(args.get('coverReach', 0.05)), True)
        # by an opening (collar, cuff, hem) the skin stays: there one sees under the cloth, and an empty body shows as black (UV seams split the points, so points in one place count as one)
        _, same = np.unique(np.round(points / (height * 1e-5)).astype(np.int64), axis=0, return_inverse=True)
        same = same.ravel()
        faces_of_edge = {}
        for polygon in mesh.polygons:
            for first, second in polygon.edge_keys:
                corner = tuple(sorted((int(same[first]), int(same[second]))))
                faces_of_edge[corner] = faces_of_edge.get(corner, 0) + 1
        on_rim = {k for edge, seen in faces_of_edge.items() if seen == 1 for k in edge}
        rim = np.nonzero(np.isin(same, list(on_rim)))[0].tolist()
        print(f'{label}: {len(rim)} of its {len(points)} points lie on its openings', flush=True)
        if rim:
            from mathutils.kdtree import KDTree
            near_rim = KDTree(len(rim))
            for slot, k in enumerate(rim):
                near_rim.insert(Vector(points[k].tolist()), slot)
            near_rim.balance()
            keep_near = height * float(args.get('openingMargin', 0.03))
            for point in np.nonzero(cover)[0].tolist():
                if near_rim.find(Vector(rest[point].tolist()))[2] < keep_near:
                    cover[point] = False
        # face, neck and hands are never hidden: everything above the neck's root, and what is out beyond the wrists (a T-pose holds the arms along x)
        cover &= rest[:, 2] < (world @ bone_named('Neck').head_local).z
        for hand in ('LeftHand', 'RightHand'):
            wrist = bone_named(hand)
            if wrist:
                out = (world @ wrist.head_local).x
                cover &= (rest[:, 0] < out) if out > 0 else (rest[:, 0] > out)
        links = np.array([e.vertices for e in skin.data.edges])
        for _ in range(int(args.get('coverMargin', 2))):
            open_ends = np.zeros(len(rest), bool)
            open_ends[links[:, 0]] |= ~cover[links[:, 1]]
            open_ends[links[:, 1]] |= ~cover[links[:, 0]]
            cover &= ~open_ends
        for polygon in skin.data.polygons:
            if cover[list(polygon.vertices)].all():
                hidden_faces[polygon.index] = True
                gone += 1
    worn[label] = {'name': spec['name'], 'kind': kind, 'faces': len(mesh.polygons), 'points': len(points), 'bones': sorted(groups), 'skinFacesGone': gone, 'swing': bool(chains)}
    print(f'{label}: {len(mesh.polygons)} faces, {len(groups)} bones, {gone} faces of the skin under it', flush=True)

def attach_cards(path):
    """HairDeck's cards on this head: its canonical head fitted to this one (their width and crown), the cards skinned to its chains of new bones under the head bone."""
    data = dict(np.load(path))
    width = float(np.ptp(head_points[:, 0]))
    anchor = np.array([(head_points[:, 0].min() + head_points[:, 0].max()) / 2, (head_points[:, 1].min() + head_points[:, 1].max()) / 2, head_top])
    scale = width / float(data['canon_width'])
    put = lambda p: (np.asarray(p) - data['canon_anchor']) * scale + anchor
    mesh = bpy.data.meshes.new('Hair')
    mesh.from_pydata(put(data['V']).tolist(), [], data['F'].tolist())
    mesh.update()
    if 'UV' in data:
        layer = mesh.uv_layers.new(name='UVMap')
        index = np.empty(len(mesh.loops), np.int64)
        mesh.loops.foreach_get('vertex_index', index)
        layer.data.foreach_set('uv', np.asarray(data['UV'], np.float32)[index].reshape(-1))
    mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
    hair = bpy.data.objects.new('Hair', mesh)
    bpy.context.scene.collection.objects.link(hair)
    hair['worn'] = True
    hair['kind'] = 'hair'
    material = bpy.data.materials.new('Hair')
    material.use_nodes = True
    material.use_backface_culling = False
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value = 0.55
    if 'atlas' in data:
        atlas = np.asarray(data['atlas'], np.float32) / 255
        image = bpy.data.images.new('hair_colors', atlas.shape[1], atlas.shape[0], alpha=False)
        image.pixels.foreach_set(np.concatenate([atlas[::-1], np.ones(atlas.shape[:2] + (1,), np.float32)], -1).reshape(-1))
        image.pack()
        texture = material.node_tree.nodes.new('ShaderNodeTexImage')
        texture.image = image
        material.node_tree.links.new(texture.outputs['Color'], shader.inputs['Base Color'])
    mesh.materials.append(material)
    first = len(springs)
    if 'chain_ptr' in data and len(data['chain_ptr']) > 1:
        pointer = data['chain_ptr']
        for c in range(len(pointer) - 1):
            joints = put(data['chain_J'][pointer[c]:pointer[c + 1]])
            bones = []
            for k in range(len(joints) - 1):
                bone = f'hair_{len(springs):03d}_{k:02d}'
                pending_bones.append((bone, Vector(joints[k].tolist()), Vector(joints[k + 1].tolist()), head.name if k == 0 else bones[-1]))
                bones.append(bone)
            springs.append({'bones': bones, 'stiffness': float(data['stiffness'][c]), 'piece': 'Hair', 'parent': head.name})
    hair.parent = armature
    hair.modifiers.new('Armature', 'ARMATURE').object = armature
    head_group = hair.vertex_groups.new(name=head.name)
    groups = {}
    chain_of, segment, weight = data.get('vchain'), data.get('vseg'), data.get('vw')
    second, blend = data.get('vseg2', segment), data.get('valpha')
    for i in range(len(mesh.vertices)):
        if chain_of is None or chain_of[i] < 0 or weight[i] <= 0 or first + chain_of[i] >= len(springs):
            head_group.add([i], 1.0, 'REPLACE')
            continue
        names_of = springs[first + chain_of[i]]['bones']
        two = blend is not None and second[i] != segment[i] and blend[i] < 1
        def put_weight(k, value):
            name = names_of[min(int(k), len(names_of) - 1)]
            if name not in groups:
                groups[name] = hair.vertex_groups.new(name=name)
            groups[name].add([i], float(value), 'ADD')
        put_weight(segment[i], weight[i] * (blend[i] if two else 1.0))
        if two:
            put_weight(second[i], weight[i] * (1 - blend[i]))
        if weight[i] < 1:
            head_group.add([i], float(1 - weight[i]), 'REPLACE')
    worn['Hair'] = {'name': 'hair', 'kind': 'hair', 'source': 'cards', 'faces': len(mesh.polygons), 'points': len(mesh.vertices), 'bones': sorted(groups), 'skinFacesGone': 0, 'swing': bool(groups)}
    print(f'Hair cards: {len(mesh.polygons)} faces, {len(springs) - first} chains, scale {scale:.3f}', flush=True)


if args.get('cards'):
    attach_cards(args['cards'])
make_bones()
if joined is not None:
    bpy.data.objects.remove(joined, do_unlink=True)
# the skin under the pieces goes (only its faces)
if hidden_faces.any():
    bpy.ops.object.select_all(action='DESELECT')
    skin.select_set(True)
    bpy.context.view_layer.objects.active = skin
    for polygon in skin.data.polygons:
        polygon.select = bool(hidden_faces[polygon.index])
    for edge in skin.data.edges:
        edge.select = False
    for vertex in skin.data.vertices:
        vertex.select = False
    for polygon in skin.data.polygons:
        if polygon.select:
            for k in polygon.vertices:
                skin.data.vertices[k].select = True
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.delete(type='ONLY_FACE')
    bpy.ops.object.mode_set(mode='OBJECT')
print(f'Under the pieces: {int(hidden_faces.sum())} of the skin\'s faces go', flush=True)
bpy.ops.export_scene.gltf(filepath=f'{OUT}/mesh.glb', export_format='GLB', export_yup=True, export_animations=False, export_morph=True, export_skins=True, export_all_influences=False, export_extras=True)
json.dump(springs, open(f'{OUT}/springs.json', 'w'))
json.dump(list(worn.values()), open(f'{OUT}/pieces.json', 'w'))
json.dump({'pieces': list(worn.values()), 'springChains': len(springs), 'skinFacesGone': int(hidden_faces.sum())}, open(f'{OUT}/wear.json', 'w'))
