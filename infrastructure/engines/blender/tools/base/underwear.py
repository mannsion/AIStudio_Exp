"""The default underwear, built from the base itself: separate skinned meshes whose hems are clean lines on every body.
Each piece is a region of the body's own skin (a copy of it, subdivided once so the cut has a fine line to follow), cut out with smooth level-set fields measured from the body's own landmarks (its rig, its bust, its waist), draped a millimetre or two off the skin
(smoothed along the skin's normals, never into it, so cloth bridges the cleavage and the hollows), given thickness and a closed rim, and weighted like the skin under it.
The same code makes the same garment on any body: nothing in it knows a vertex number, only where the landmarks are."""
import numpy as np
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GAP = 0.0018
THICK = 0.0014
LOOSE = 0.004
MIN_POSED = 0.0007
MAX_GAP = 0.0075
FIT_ROUNDS = 2
FIT_POSES_TOP = ['arms up', 'arms forward', 'twist']
FIT_POSES_BOTTOM = ['wide stride', 'side lunge', 'twist']
COLOR = (0.17, 0.17, 0.19, 1.0)


def smooth_max(*values, k=0.006):
    """A maximum with rounded corners: the polynomial smooth max, k is the rounding radius in metres."""
    out = values[0]
    for v in values[1:]:
        h = np.clip(0.5 - 0.5 * (v - out) / k, 0, 1)
        out = out * h + v * (1 - h) - k * h * (1 - h)
    return out


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Skin:
    """The body's skin as a copy (not subdivided: the cloth must deform exactly like the skin's own faces do, and between two vertices a face is a flat quad in every pose): positions, faces, normals, weights, and a tree to ask where the surface is."""

    def __init__(self, human, bone_names):
        copy = human.copy()
        copy.data = human.data.copy()
        bpy.context.scene.collection.objects.link(copy)
        copy.parent = None
        for modifier in list(copy.modifiers):
            copy.modifiers.remove(modifier)
        if copy.data.shape_keys:
            for key in list(copy.data.shape_keys.key_blocks):
                copy.shape_key_remove(key)
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = copy.evaluated_get(graph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        n = len(mesh.vertices)
        points = np.empty(n * 3, dtype=np.float32)
        mesh.vertices.foreach_get('co', points)
        self.points = points.reshape(n, 3).astype(np.float64)
        self.faces = [list(p.vertices) for p in mesh.polygons]
        normals = np.empty(n * 3, dtype=np.float32)
        mesh.vertices.foreach_get('normal', normals)
        self.normals = normals.reshape(n, 3).astype(np.float64)
        names = {g.index: g.name for g in copy.vertex_groups}
        slot = {name: i for i, name in enumerate(bone_names)}
        weights = np.zeros((n, len(bone_names)))
        for v in mesh.vertices:
            for g in v.groups:
                name = names.get(g.group)
                if name in slot:
                    weights[v.index, slot[name]] = g.weight
        self.weights = weights
        self.moving_slots = np.array([i for i, name in enumerate(bone_names) if any(part in name for part in ('Arm', 'Shoulder', 'UpLeg', 'Leg'))], dtype=np.int64)
        self.arm_slots = np.array([i for i, name in enumerate(bone_names) if 'Arm' in name and 'Shoulder' not in name], dtype=np.int64)
        evaluated.to_mesh_clear()
        bpy.data.objects.remove(copy, do_unlink=True)
        self.tree = BVHTree.FromPolygons([Vector(p) for p in self.points], self.faces)
        self.height = float(self.points[:, 2].max() - self.points[:, 2].min())


def clip(skin, field, keep=None):
    """The faces of the skin inside the level set field < 0, cut along the zero line. Returns (positions, normals, weights, faces, boundary edges)."""
    values = field(skin.points)
    inside = values < 0
    cache = {}
    verts, normals, weights = [], [], []
    mapping = {}

    def vertex(i):
        if i not in mapping:
            mapping[i] = len(verts)
            verts.append(skin.points[i]), normals.append(skin.normals[i]), weights.append(skin.weights[i])
        return mapping[i]

    def crossing(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            fa, fb = values[a], values[b]
            t = fa / (fa - fb)
            lo, hi = key
            tt = t if a == lo else 1 - t
            cache[key] = len(verts)
            verts.append((1 - tt) * skin.points[lo] + tt * skin.points[hi])
            n = (1 - tt) * skin.normals[lo] + tt * skin.normals[hi]
            normals.append(n / max(np.linalg.norm(n), 1e-12))
            weights.append((1 - tt) * skin.weights[lo] + tt * skin.weights[hi])
        return cache[key]

    faces, boundary = [], []
    candidates = np.flatnonzero(np.array([inside[f].any() for f in skin.faces])) if keep is None else keep
    for fi in candidates:
        face = skin.faces[fi]
        out, flags = [], []
        for k, a in enumerate(face):
            b = face[(k + 1) % len(face)]
            if inside[a]:
                out.append(vertex(a)), flags.append(0)
            if inside[a] != inside[b]:
                out.append(crossing(a, b)), flags.append(1)
        if len(out) < 3:
            continue
        faces.append(out)
        for k in range(len(out)):
            if flags[k] and flags[(k + 1) % len(out)]:
                boundary.append((out[k], out[(k + 1) % len(out)]))
    return np.array(verts), np.array(normals), np.array(weights), faces, boundary


def vertex_normals(points, faces):
    out = np.zeros_like(points)
    for face in faces:
        p = points[face]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if len(face) == 3 else np.cross(p[2] - p[0], p[3 % len(face)] - p[1]) if len(face) == 4 else sum(np.cross(p[i], p[(i + 1) % len(face)]) for i in range(len(face)))
        out[face] += n
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def smooth_boundary(skin, points, normals, weights, boundary, rounds=8):
    """The hem's line made fair: each vertex of the cut moves toward the middle of its two neighbours along the hem and is put back on the skin. Returns new positions, normals and weights."""
    ends = {}
    for a, b in boundary:
        ends.setdefault(a, []).append(b)
        ends.setdefault(b, []).append(a)
    ids = np.array(sorted(ends))
    points, normals, weights = points.copy(), normals.copy(), weights.copy()
    last = {}
    for _ in range(rounds):
        moved = {}
        for i in ids:
            n = ends[i]
            moved[i] = 0.5 * points[i] + 0.5 * np.mean([points[j] for j in n], axis=0)
        for i in ids:
            q, nn, face, _ = skin.tree.find_nearest(Vector(moved[i]))
            points[i] = np.array(q)
            normals[i] = np.array(nn)
            last[i] = face
    # a vertex that slid along the hem takes the weights and normal of where it ended up, not where it began
    for i, face in last.items():
        corners = skin.faces[face]
        distance = np.linalg.norm(skin.points[corners] - points[i], axis=1)
        share = 1 / (distance + 1e-5)
        share /= share.sum()
        weights[i] = share @ skin.weights[corners]
        n = share @ skin.normals[corners]
        normals[i] = n / max(np.linalg.norm(n), 1e-12)
    return points, normals, weights


def drape(skin, points, normals, faces, boundary, gap, bridge=0.0, rounds=0, mask=None):
    """The cloth's inner surface: a gap off the skin (`gap` per vertex), smoothed along the skin's normals where it would otherwise dive into a hollow (the cleavage, under the bust), never closer than the gap;
    then every face's middle and edge middles are checked against the skin and lifted where a chord would cut into a bulge. Returns positions."""
    n = len(points)
    neighbours = [set() for _ in range(n)]
    for face in faces:
        for k, a in enumerate(face):
            neighbours[a].add(face[k - 1])
            neighbours[a].add(face[(k + 1) % len(face)])
    index = [np.array(sorted(s), dtype=np.int64) for s in neighbours]
    cloth = points + normals * gap[:, None]
    for _ in range(rounds):
        mean = np.array([cloth[i].mean(axis=0) if len(i) else cloth[k] for k, i in enumerate(index)])
        along = ((mean - cloth) * normals).sum(axis=1)
        # only outward: a hollow is filled, a bulge is left to the skin
        cloth = cloth + normals * (np.maximum(along, 0) * (1 if mask is None else mask))[:, None] * 0.5 * bridge
        for i in range(n):
            q, nn, _, _ = skin.tree.find_nearest(Vector(cloth[i]))
            if q is None:
                continue
            q, nn = np.array(q), np.array(nn)
            if (cloth[i] - q) @ nn < gap[i]:
                cloth[i] = q + nn * gap[i]
    return cloth


def prepare(skin, field):
    """The piece's region cut out of the skin, its hem made fair, and everything that stays the same while the fit changes."""
    points, normals, weights, faces, boundary = clip(skin, field)
    points, normals, weights = smooth_boundary(skin, points, normals, weights, boundary)
    arm = np.clip(weights[:, skin.arm_slots].sum(axis=1), 0, 1) if len(skin.arm_slots) else np.zeros(len(points))
    # bridging a hollow only where the cloth does not ride on a joint: the trunk's own skin, not the arm's or the leg's
    moving = np.clip(weights[:, skin.moving_slots].sum(axis=1), 0, 1) if len(skin.moving_slots) else np.zeros(len(points))
    return {'points': points, 'normals': normals, 'weights': weights, 'faces': faces, 'boundary': boundary, 'gap': GAP + LOOSE * 4 * arm * (1 - arm), 'mask': np.clip(1 - 3 * moving, 0, 1)}


def layers(skin, state, bridge, rounds):
    """The cloth's inner and outer surfaces for the state's gaps: outer first, then inner, the vertex order the faces were made for."""
    cloth = drape(skin, state['points'], state['normals'], state['faces'], state['boundary'], state['gap'], bridge, rounds, state['mask'])
    outward = vertex_normals(cloth, state['faces'])
    return np.vstack([cloth + outward * THICK, cloth])


def topology(state):
    n = len(state['points'])
    faces = state['faces']
    out_faces = [list(face) for face in faces]
    in_faces = [[i + n for i in reversed(face)] for face in faces]
    rim = [[a, a + n, b + n, b] for a, b in state['boundary']]
    return out_faces + in_faces + rim, len(rim)


def posed_deficits(rig, body, obj, n, poses, wanted):
    """For each inner vertex of a garment: by how much it comes short of `wanted` metres off the skin, worst over the poses (the skin and the cloth both posed by the rig)."""
    from base.posing import POSES, pose
    short = np.zeros(n)
    for name in poses:
        pose(rig, POSES[name])
        graph = bpy.context.evaluated_depsgraph_get()
        skin = body.evaluated_get(graph)
        mesh = skin.to_mesh()
        tree = BVHTree.FromPolygons([skin.matrix_world @ v.co for v in mesh.vertices], [list(p.vertices) for p in mesh.polygons])
        skin.to_mesh_clear()
        cloth = obj.evaluated_get(graph)
        posed = cloth.to_mesh()
        for i in range(n):
            p = cloth.matrix_world @ posed.vertices[n + i].co
            q, nn, _, _ = tree.find_nearest(p)
            if q is not None:
                seen = float((p - q).dot(nn))
                if seen > -0.004:
                    short[i] = max(short[i], wanted - seen)
        cloth.to_mesh_clear()
    pose(rig, {})
    return short


def smooth_field(state, values, rounds=6):
    """Values per vertex, evened out over the garment's own edges (never lowered below themselves)."""
    n = len(values)
    neighbours = [set() for _ in range(n)]
    for face in state['faces']:
        for k, a in enumerate(face):
            neighbours[a].add(face[k - 1])
            neighbours[a].add(face[(k + 1) % len(face)])
    out = values.copy()
    for _ in range(rounds):
        mean = np.array([out[list(nb)].mean() if nb else out[i] for i, nb in enumerate(neighbours)])
        out = np.maximum(values, 0.5 * out + 0.5 * mean)
    return out


def clearance(skin, inner, faces):
    """How far the cloth's inner surface stands off the skin at its vertices and the middle of each face: smallest, and how many places are inside the skin."""
    probes = [inner[f].mean(axis=0) for f in faces] + list(inner)
    gaps, spots = [], []
    for p in probes:
        hit = skin.tree.find_nearest(Vector(p))
        if hit[0] is None:
            continue
        q, n = np.array(hit[0]), np.array(hit[1])
        gaps.append(float((p - q) @ n))
        spots.append(p)
    gaps = np.array(gaps)
    worst = np.argsort(gaps)[:4]
    return {'min': round(float(gaps.min()), 5), 'inside': int((gaps < 0).sum()), 'under0.5mm': int((gaps < 0.0005).sum()), 'probes': len(gaps)}


def make_object(name, points, faces, weights, bone_names, rig, material, rim_faces=0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in points], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    # a flat rim, so the hem reads as an edge
    for polygon in list(mesh.polygons)[len(mesh.polygons) - rim_faces:]:
        polygon.use_smooth = False
    # at most four influences, normalised
    top = np.argsort(-weights, axis=1)[:, :4]
    rows = np.arange(len(weights))[:, None]
    kept = np.zeros_like(weights)
    kept[rows, top] = weights[rows, top]
    kept /= np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)
    groups = {bone: obj.vertex_groups.new(name=bone) for bone in bone_names}
    for i in range(len(kept)):
        for b in np.flatnonzero(kept[i] > 1e-5):
            groups[bone_names[b]].add([i], float(kept[i, b]), 'REPLACE')
    obj.data.materials.append(material)
    obj.parent = rig
    modifier = obj.modifiers.new('Armature', 'ARMATURE')
    modifier.object = rig
    return obj


def landmarks(skin, rig, marks):
    """What the garments are cut by, from the body's own rig and bust: positions in Blender's frame (z up, -y front, +x the character's left)."""
    head = lambda name: np.array(rig.data.bones['mixamorig:' + name].head_local)
    out = {name: head(name) for name in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg', 'LeftShoulder')}
    out['height'] = skin.height
    out['u'] = skin.height / 1.66
    nipples = [np.array(marks[k]) for k in ('bustPointLeft', 'bustPointRight') if k in marks]
    out['nipple'] = np.mean(nipples, axis=0) if nipples else np.array([0, out['Spine2'][1] - 0.1, out['Spine2'][2] - 0.1])
    p, z = skin.points, skin.points[:, 2]
    # the waist: the narrowest slice of the trunk between the hips and the ribs
    slices = np.linspace(out['Hips'][2] + 0.02, out['Spine2'][2] - 0.02, 40)
    widths = []
    for z0 in slices:
        xs = p[(np.abs(z - z0) < 0.006) & (np.abs(p[:, 0]) < 0.2), 0]
        widths.append(xs.max() - xs.min() if len(xs) else 9)
    out['waist'] = float(slices[int(np.argmin(np.convolve(widths, np.ones(3) / 3, mode='same')))])
    # the neck: its half width a hand above the shoulders
    band = (z > out['Neck'][2] + 0.01) & (z < out['Neck'][2] + 0.04) & (np.abs(p[:, 1] - out['Neck'][1]) < 0.09)
    out['neckHalf'] = float(np.abs(p[band, 0]).max())
    # the crotch: the lowest point of the body's middle, below the hips
    middle = (np.abs(p[:, 0]) < 0.004) & (z < out['Hips'][2]) & (z > out['Hips'][2] - 0.35 * out['u'])
    out['crotch'] = float(z[middle].min())
    return out


def female_top(skin, lm):
    """The sports bra: a scooped neckline, wide flat straps over the shoulders, a band under the bust; the armholes cut round the arms."""
    u = lm['u']
    z_nip = lm['nipple'][2]
    hem = z_nip - 0.092 * u
    y_c = lm['Spine1'][1]
    strap_in = lm['neckHalf'] + 0.018 * u
    strap_out = strap_in + 0.036 * u
    z_top = lm['Neck'][2] + 0.01 * u
    pit = lm['LeftArm'][2] - 0.095 * u
    arm = {side: (lm[side + 'Arm'], lm[side + 'ForeArm']) for side in ('Left', 'Right')}

    def capsule(points, a, b):
        ab = b - a
        t = np.clip(((points - a) @ ab) / (ab @ ab), 0, 1.4)
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)

    def field(p):
        ax = np.abs(p[:, 0])
        front = smoothstep((y_c - p[:, 1]) / (0.06 * u) + 0.5)
        rise = smoothstep((ax - 0.02 * u) / (strap_in - 0.02 * u))
        z_front = z_nip + 0.05 * u + 0.085 * u * rise
        z_back = z_nip + 0.01 * u + 0.15 * u * rise
        z_neck = front * z_front + (1 - front) * z_back
        z_up = np.where(ax >= strap_in, z_top, np.minimum(z_neck, z_top))
        f_up = p[:, 2] - z_up
        # the armhole: the strap's outer edge runs down into the armpit
        x_edge = strap_out + (lm['LeftArm'][0] - strap_out + 0.05 * u) * smoothstep((z_top - 0.02 - p[:, 2]) / (z_top - 0.02 - pit))
        f_edge = ax - x_edge
        f_hem = hem - p[:, 2]
        d_arm = np.minimum(capsule(p, *arm['Left']), capsule(p, *arm['Right']))
        f_arm = 0.07 * u - d_arm
        return smooth_max(f_hem, f_up, f_edge, f_arm, k=0.008 * u)
    return field


def bottom(skin, lm, cut='brief'):
    """Briefs or trunks: a low waist, and leg openings that run from the hip down to the crotch (briefs) or round the thigh a hand below it (trunks)."""
    u = lm['u']
    z_top = lm['waist'] - 0.05 * u
    z_crotch = lm['crotch']
    # the leg line in the front and back view: a V in |x| (briefs) or a nearly level line low on the thigh (trunks)
    z0, slope = {'brief': (z_crotch - 0.008 * u, 0.95), 'trunk': (z_crotch - 0.085 * u, 0.12)}[cut]

    def field(p):
        f_top = p[:, 2] - z_top
        f_leg = z0 + slope * np.abs(p[:, 0]) - p[:, 2]
        return smooth_max(f_top, f_leg, k=0.014 * u)
    return field


def build(human, rig, bone_names, sex, inputs, log, marks=None):
    """The underwear of this body: Underwear_Top and Underwear_Bottom for a woman, Underwear_Bottom for a man. Returns ([objects], info).
    Each piece is fitted at rest, then posed through the hard poses with the skin: where the cloth would come inside the skin its gap is raised (smoothly), until it stays outside in every pose."""
    marks = marks or {}
    skin = Skin(human, bone_names)
    lm = landmarks(skin, rig, marks)
    material = bpy.data.materials.new('Underwear')
    material.use_nodes = True
    bsdf = material.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = COLOR
    bsdf.inputs['Roughness'].default_value = 0.82
    pieces, info = [], {'gap': GAP, 'thickness': THICK, 'landmarks': {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in lm.items()}}
    specs = []
    if sex == 'female':
        specs.append(('Underwear_Top', female_top(skin, lm), {'bridge': 1.0, 'rounds': 14}, FIT_POSES_TOP))
        specs.append(('Underwear_Bottom', bottom(skin, lm, 'brief'), {'bridge': 0.6, 'rounds': 8}, FIT_POSES_BOTTOM))
    else:
        specs.append(('Underwear_Bottom', bottom(skin, lm, 'trunk'), {'bridge': 0.6, 'rounds': 8}, FIT_POSES_BOTTOM))
    for name, field, options, poses in specs:
        state = prepare(skin, field)
        n = len(state['points'])
        points = layers(skin, state, **options)
        faces, rim = topology(state)
        weights = np.vstack([state['weights'], state['weights']])
        obj = make_object(name, points, faces, weights, bone_names, rig, material, rim)
        obj.data.name = name
        rounds_done = 0
        for rounds_done in range(FIT_ROUNDS):
            short = posed_deficits(rig, human, obj, n, poses, MIN_POSED)
            if short.max() < 0.0004:
                break
            state['gap'] = np.minimum(smooth_field(state, state['gap'] + np.minimum(short * 1.5, 0.003)), MAX_GAP)
            points = layers(skin, state, **options)
            obj.data.vertices.foreach_set('co', points.astype(np.float32).ravel())
            obj.data.update()
        pieces.append(obj)
        piece_info = {'faces': len(state['faces']), 'boundaryEdges': rim, 'vertices': n, 'poseRounds': rounds_done + 1, 'maxGapMm': round(float(state['gap'].max()) * 1000, 2), 'clearance': clearance(skin, points[n:], state['faces'])}
        info[name] = piece_info
        log(f'{name}: {piece_info["faces"]} faces, {rim} hem edges, fitted in {rounds_done + 1} pose rounds (gap up to {piece_info["maxGapMm"]} mm), clearance {piece_info["clearance"]}')
    return pieces, info
