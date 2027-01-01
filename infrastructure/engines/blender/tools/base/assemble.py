"""The base's assembly, inside Blender: the MPFB human, its defaults, the rig with its authored weights, the face shapes, the eyes, teeth and tongue bound to the head, the helper geometry taken away.
Everything works on the base's own topology: a vertex id means the same place on every body, so shapes, bindings and weights carry over from one character to the next."""
import gzip
import importlib
import json
import os
import re

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from base.viseme_recipes import ALL as VISEME_RECIPES

TARGETS = '/opt/mpfb/mpfb/data/targets'
FACE_ASSETS = '/opt/mpfb-assets/native-face'
RIG = 'mixamo'
ARKIT = sorted(name[:-len('.target.gz')] for name in os.listdir(f'{TARGETS}/faceunits') if name.endswith('.target.gz'))
# targets that would make a body younger than an adult: never loaded, and taken off if something else did
FORBIDDEN = re.compile(r'(child|baby|infant|toddler|head-age-decr|age-decr)', re.I)

FEMALE_WORDS = re.compile(r'\b(woman|women|girl|girls|female|lady|she|her|hers|herself|feminine|actress|waitress|schoolgirl|heroine|princess|queen|mother|sister|daughter)\b', re.I)
MALE_WORDS = re.compile(r'\b(man|men|boy|boys|male|guy|gentleman|he|him|his|himself|masculine|actor|hero|prince|king|father|brother|son)\b', re.I)


def boot():
    """MPFB enabled in this Blender session; returns its services package."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    repos = bpy.context.preferences.extensions.repos
    repo = repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
    repo.enabled = True
    bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
    return importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')


def entity(name):
    """A class from MPFB's entities package."""
    module, _, cls = name.rpartition('.')
    return getattr(importlib.import_module(f'bl_ext.aistudio_mpfb.mpfb.entities.{module}'), cls)


def sex_of(design, args):
    """'female' or 'male' from the words of the design; a woman unless the words clearly say otherwise."""
    if args.get('gender') in ('female', 'male'):
        return args['gender']
    text = ' '.join(str(design.get(key) or '') for key in ('subject', 'summary', 'body'))
    women, men = len(FEMALE_WORDS.findall(text)), len(MALE_WORDS.findall(text))
    return 'male' if men > women else 'female'


# the slim, long-legged, full-busted woman of the proof, and a plain healthy lightly athletic man
FEMALE = {'macros': {'gender': 0.0, 'age': 0.5, 'muscle': 0.40, 'weight': 0.34, 'proportions': 1.0, 'height': 0.62, 'cupsize': 0.95, 'firmness': 0.80, 'race': {'asian': 0.5, 'caucasian': 0.5, 'african': 0.0}}, 'height': 1.66}
MALE = {'macros': {'gender': 1.0, 'age': 0.5, 'muscle': 0.55, 'weight': 0.48, 'proportions': 0.7, 'height': 0.58, 'cupsize': 0.5, 'firmness': 0.5, 'race': {'asian': 0.33, 'caucasian': 0.34, 'african': 0.33}}, 'height': 1.78}


def pair(category, name, weight):
    return [(category, f'l-{name}', weight), (category, f'r-{name}', weight)]


FEMALE_TARGETS = [
    ('head', 'head-round', 0.55), ('head', 'head-scale-horiz-incr', 0.15), ('forehead', 'forehead-scale-vert-incr', 0.35),
    *pair('eyes', 'eye-scale-incr', 1.7), *pair('eyes', 'eye-height2-incr', 0.9), *pair('eyes', 'eye-height1-incr', 0.4), *pair('eyes', 'eye-height3-incr', 0.4), *pair('eyes', 'eye-bag-decr', 1.0), *pair('eyes', 'eye-trans-down', 0.25),
    ('nose', 'nose-scale-horiz-decr', 1.0), ('nose', 'nose-scale-vert-decr', 0.55), ('nose', 'nose-scale-depth-decr', 0.8), ('nose', 'nose-volume-decr', 1.0), ('nose', 'nose-point-up', 0.35), ('nose', 'nose-nostrils-width-decr', 0.8), ('nose', 'nose-width1-decr', 0.7), ('nose', 'nose-width2-decr', 0.7), ('nose', 'nose-width3-decr', 0.7), ('nose', 'nose-hump-decr', 0.6),
    ('mouth', 'mouth-scale-horiz-decr', 0.75), ('mouth', 'mouth-scale-depth-decr', 0.3),
    ('chin', 'chin-width-decr', 0.85), ('chin', 'chin-bones-decr', 0.8), ('chin', 'chin-height-decr', 0.25), ('chin', 'chin-triangle', 0.4), ('chin', 'chin-prominent-decr', 0.3),
    *pair('cheek', 'cheek-bones-decr', 0.5), *pair('cheek', 'cheek-volume-incr', 0.25),
    ('neck', 'neck-scale-horiz-decr', 0.55), ('neck', 'neck-scale-depth-decr', 0.45), ('neck', 'neck-scale-vert-incr', 0.25),
    ('torso', 'measure-waist-circ-decr', 0.8), ('torso', 'measure-shoulder-dist-decr', 0.25), ('torso', 'torso-vshape-decr', 0.2),
    ('legs', 'upperlegs-height-incr', 0.6), ('legs', 'lowerlegs-height-incr', 0.6), ('legs', 'measure-thigh-circ-decr', 0.35), ('legs', 'measure-calf-circ-decr', 0.4), ('legs', 'measure-knee-circ-decr', 0.3),
    ('buttocks', 'buttocks-volume-incr', 0.15), ('stomach', 'stomach-tone-incr', 0.2),
]
MALE_TARGETS = []
# the product is a clean doll: the nipples' relief is taken out of every body
ALWAYS = [('breast', 'breast-point-decr', 2.0)]


def new_human(services, macros):
    """The MPFB basemesh, feet on the ground, with the macro sliders as live shape keys."""
    human = services.HumanService.create_human(macro_detail_dict=json.loads(json.dumps(macros)))
    human.name = 'Body'
    return human


def load_targets(services, human, items):
    """Loads (category, name, weight) targets as live shape keys (weights above 1 raise the slider's range). Returns what was loaded and what was missing."""
    loaded, missing = {}, []
    for category, name, weight in items:
        if weight == 0 or FORBIDDEN.search(name):
            continue
        path = f'{TARGETS}/{category}/{name}.target.gz'
        if not os.path.exists(path):
            missing.append(f'{category}/{name}')
            continue
        key = human.data.shape_keys.key_blocks.get(name) if human.data.shape_keys else None
        if key is None:
            services.TargetService.load_target(human, path, weight=min(weight, 1.0), name=name)
            key = human.data.shape_keys.key_blocks.get(name)
        if key is not None:
            key.slider_max = max(key.slider_max, 3.0)
            key.value = weight
            loaded[name] = weight
    return loaded, missing


def keys_of(human):
    return {key.name: key.value for key in human.data.shape_keys.key_blocks if key.name != 'Basis' and not key.name.startswith('$')} if human.data.shape_keys else {}


def macros_of(human):
    props = entity('objectproperties.HumanObjectProperties')
    out = {name: props.get_value(name, entity_reference=human) for name in ('gender', 'age', 'muscle', 'weight', 'proportions', 'height', 'cupsize', 'firmness')}
    out['race'] = {name: props.get_value(name, entity_reference=human) for name in ('asian', 'caucasian', 'african')}
    return out


def enforce_adult(services, human, log):
    """Age 0.5 (25 years) is the floor; a target that would make the body younger is taken away."""
    props = entity('objectproperties.HumanObjectProperties')
    age = props.get_value('age', entity_reference=human)
    changed = []
    if age is not None and age < 0.5:
        props.set_value('age', 0.5, entity_reference=human)
        services.TargetService.reapply_macro_details(human)
        changed.append(f'age {age:.2f} -> 0.5')
    if human.data.shape_keys:
        for key in list(human.data.shape_keys.key_blocks):
            if FORBIDDEN.search(key.name):
                human.shape_key_remove(key)
                changed.append(f'removed {key.name}')
    if changed:
        log('Adult floor: ' + ', '.join(changed))
    return changed


def coords(obj, key=None):
    """Vertex positions of an object (of a shape key when named) as [n, 3]."""
    n = len(obj.data.vertices)
    out = np.empty(n * 3, dtype=np.float32)
    if key is None:
        obj.data.vertices.foreach_get('co', out)
    else:
        obj.data.shape_keys.key_blocks[key].data.foreach_get('co', out)
    return out.reshape(n, 3).astype(np.float64)


def set_coords(obj, points):
    obj.data.vertices.foreach_set('co', np.asarray(points, dtype=np.float32).ravel())
    obj.data.update()


def group_members(obj, name):
    group = obj.vertex_groups.get(name)
    if group is None:
        return np.zeros(0, dtype=np.int64)
    index = group.index
    return np.array([v.index for v in obj.data.vertices if any(g.group == index and g.weight > 0 for g in v.groups)], dtype=np.int64)


def bake(services, human):
    """The mix of every shape key becomes the mesh itself."""
    if human.data.shape_keys:
        services.TargetService.bake_targets(human)
    human.data.update()


def head_ratio(points, body_ids):
    """Total height over the height of the head (chin to crown), read on the helper-free skin."""
    z = points[body_ids, 2]
    top, bottom = z.max(), z.min()
    head = points[body_ids][z > top - 0.05]
    return float((top - bottom) / max(top - head[:, 2].min(), 1e-6)) if len(head) else 8.0


def body_height(points, body_ids):
    z = points[body_ids, 2]
    return float(z.max() - z.min())


def stand(human, body_ids, height=None):
    """Uniform scale to the height (when given) about the ground point, and the feet put flat on z = 0 centred on the body's middle."""
    points = coords(human)
    z = points[body_ids, 2]
    if height:
        points = points * (height / (z.max() - z.min()))
    z = points[body_ids, 2]
    points[:, 2] -= z.min()
    middle = (points[body_ids, 0].min() + points[body_ids, 0].max()) / 2
    points[:, 0] -= middle
    set_coords(human, points)
    return float(points[body_ids, 2].max())


def add_rig(services, human):
    """The Mixamo rig of MPFB with its authored weights, fitted to the body as it stands now."""
    rig = services.HumanService.add_builtin_rig(human, RIG)
    if rig is None or len(rig.data.bones) != 52:
        raise RuntimeError('MPFB did not give the 52-joint Mixamo rig')
    rig.name = rig.data.name = 'Armature'
    return rig


def add_face_units(services, human, log):
    """The 52 ARKit shapes as shape keys on the baked body, named as ARKit names them. Returns {name: [n, 3] delta over every base vertex}."""
    for name in ARKIT:
        services.TargetService.load_target(human, f'{TARGETS}/faceunits/{name}.target.gz', weight=0.0, name=name)
    basis = coords(human, 'Basis')
    deltas = {name: coords(human, name) - basis for name in ARKIT}
    # ARKit's Left is the character's left, +x here: read which side the eye-blink target moves and name them so
    side = lambda d: float(basis[np.abs(d).max(1) > 1e-6, 0].mean())
    if side(deltas['eyeBlinkLeft']) < 0 < side(deltas['eyeBlinkRight']):
        log('The face targets name the sides the other way round: swapped')
        deltas = swap_sides(deltas)
    return deltas


def swap_sides(deltas):
    out = dict(deltas)
    for name in deltas:
        if name.endswith('Left'):
            out[name[:-4] + 'Right'], out[name] = deltas[name], deltas[name[:-4] + 'Right']
    return out


def compose_visemes(deltas):
    """viseme_* and blink as the weighted sums of the ARKit shapes their recipes name."""
    out = {}
    count = next(iter(deltas.values())).shape[0]
    for name, recipe in VISEME_RECIPES.items():
        total = np.zeros((count, 3))
        for shape, weight in recipe.items():
            if shape in deltas:
                total += weight * deltas[shape]
        out[name] = total
    return out


def write_keys(obj, deltas, names, relative_to=None):
    """Shape keys named `names` on an object: Basis plus each delta over the object's current points. Replaces any keys it had."""
    if obj.data.shape_keys:
        for key in list(obj.data.shape_keys.key_blocks):
            obj.shape_key_remove(key)
    base = coords(obj)
    obj.shape_key_add(name='Basis', from_mix=False)
    for name in names:
        key = obj.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set('co', (base + deltas[name]).astype(np.float32).ravel())
        key.value = 0.0
        key.slider_min, key.slider_max = 0.0, 1.0


class Binding:
    """An MHCLO asset's way of following the base: each of its points is three base vertices with weights, plus an offset scaled by the head's own measures."""

    def __init__(self, path):
        mhclo = entity('clothes.mhclo.Mhclo')()
        mhclo.load(path)
        self.mhclo = mhclo
        count = len(mhclo.verts)
        self.verts = np.array([mhclo.verts[i]['verts'] for i in range(count)], dtype=np.int64)
        self.weights = np.array([mhclo.verts[i]['weights'] for i in range(count)], dtype=np.float64)
        self.offsets = np.array([mhclo.verts[i]['offsets'] for i in range(count)], dtype=np.float64)
        self.scales = (mhclo.x_scale, mhclo.y_scale, mhclo.z_scale)

    def fit(self, points):
        """Where the asset's points are on a base with these positions [n, 3]."""
        (x0, x1, xr), (y0, y1, yr), (z0, z1, zr) = self.scales
        x_size = abs(points[x0, 0] - points[x1, 0]) / xr
        y_size = abs(points[y0, 2] - points[y1, 2]) / yr
        z_size = abs(points[z0, 1] - points[z1, 1]) / zr
        base = sum(self.weights[:, k:k + 1] * points[self.verts[:, k]] for k in range(3))
        return base + self.offsets * np.array([x_size, z_size, y_size])


def place_asset(human, rig, path, name, base_points):
    """Loads an MHCLO asset as an object, fitted to the base, skinned to the head. Returns (object, binding)."""
    binding = Binding(path)
    obj = binding.mhclo.load_mesh(bpy.context)
    obj.name = obj.data.name = name
    obj.location = (0, 0, 0)
    set_coords(obj, binding.fit(base_points))
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    obj.parent = rig
    group = obj.vertex_groups.new(name='mixamorig:Head')
    group.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
    modifier = obj.modifiers.new('Armature', 'ARMATURE')
    modifier.object = rig
    return obj, binding


def flat_material(name, color, roughness=0.5, image=None):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = roughness
    if image and os.path.exists(image):
        texture = tree.nodes.new('ShaderNodeTexImage')
        texture.image = bpy.data.images.load(image)
        tree.links.new(texture.outputs['Color'], bsdf.inputs['Base Color'])
    return material


def set_material(obj, material):
    obj.data.materials.clear()
    obj.data.materials.append(material)


def clean_weights(obj, bone_names, limit=4):
    """At most `limit` influences per vertex, normalised, only the rig's own groups. Returns the number of vertices that had more."""
    mesh = obj.data
    index = {group.index: group.name for group in obj.vertex_groups}
    slot = {name: i for i, name in enumerate(bone_names)}
    weights = np.zeros((len(mesh.vertices), len(bone_names)), dtype=np.float64)
    for vertex in mesh.vertices:
        for membership in vertex.groups:
            name = index.get(membership.group)
            if name in slot and membership.weight > 0:
                weights[vertex.index, slot[name]] += membership.weight
    over = int(((weights > 1e-6).sum(axis=1) > limit).sum())
    keep = np.argsort(-weights, axis=1)[:, :limit]
    trimmed = np.zeros_like(weights)
    rows = np.arange(len(weights))[:, None]
    trimmed[rows, keep] = weights[rows, keep]
    total = trimmed.sum(axis=1, keepdims=True)
    # a vertex nothing holds follows the nearest one that is held
    empty = total[:, 0] < 1e-9
    if empty.any():
        points = coords(obj)
        tree = KDTree(len(points))
        for i, p in enumerate(points):
            if not empty[i]:
                tree.insert(p, i)
        tree.balance()
        for i in np.flatnonzero(empty):
            trimmed[i] = trimmed[tree.find(points[i])[1]]
        total = trimmed.sum(axis=1, keepdims=True)
    trimmed /= np.maximum(total, 1e-12)
    for group in list(obj.vertex_groups):
        obj.vertex_groups.remove(group)
    groups = {name: obj.vertex_groups.new(name=name) for name in bone_names}
    for i in range(len(trimmed)):
        for b in np.flatnonzero(trimmed[i] > 1e-5):
            groups[bone_names[b]].add([i], float(trimmed[i, b]), 'REPLACE')
    return over


def delete_helpers(human, keep_ids):
    """The geometry of everything that is not skin goes for good. Returns the new index of each old vertex (-1 where it went)."""
    keep = np.zeros(len(human.data.vertices), dtype=bool)
    keep[keep_ids] = True
    bm = bmesh.new()
    bm.from_mesh(human.data)
    bm.verts.ensure_lookup_table()
    doomed = [bm.verts[i] for i in np.flatnonzero(~keep)]
    bmesh.ops.delete(bm, geom=doomed, context='VERTS')
    # a vertex that no face holds any more is not skin either
    loose = [v for v in bm.verts if not v.link_faces]
    old = np.array([v.index for v in bm.verts])
    bm.to_mesh(human.data)
    bm.free()
    mapping = np.full(len(keep), -1, dtype=np.int64)
    survivors = np.flatnonzero(keep)
    mapping[survivors] = np.arange(len(survivors))
    for modifier in list(human.modifiers):
        if modifier.type == 'MASK':
            human.modifiers.remove(modifier)
    human.data.update()
    return mapping, len(loose)


def landmarks(human, base_points, groups, binding_eyes=None):
    """Named places on the face and body, read on the full base before the helpers go: [x, y, z] in Blender's frame (z up, -y front)."""
    out = {}
    pts = base_points

    def centre(name):
        ids = groups.get(name)
        return pts[ids].mean(axis=0) if ids is not None and len(ids) else None

    for side, tag in (('Left', 'l'), ('Right', 'r')):
        for part in ('eye', 'upperlid', 'lowerlid', 'clavicle', 'shoulder', 'elbow', 'hand', 'upper-leg', 'knee', 'ankle'):
            c = centre(f'joint-{tag}-{part}')
            if c is not None:
                out[f'joint_{side}_{part}'.replace('-', '_')] = c.tolist()
        lashes_up, lashes_low = groups.get(f'helper-{tag}-eyelashes-1'), groups.get(f'helper-{tag}-eyelashes-2')
        for ids, label in ((lashes_up, 'upperLash'), (lashes_low, 'lowerLash')):
            if ids is not None and len(ids):
                line = pts[ids]
                order = np.argsort(line[:, 0] * (1 if tag == 'l' else -1))
                out[f'{label}{side}'] = line[order].tolist()
        both = np.concatenate([i for i in (lashes_up, lashes_low) if i is not None and len(i)]) if lashes_up is not None else None
        if both is not None:
            line = pts[both]
            out[f'eyeCornerInner{side}'] = line[np.argmin(np.abs(line[:, 0]))].tolist()
            out[f'eyeCornerOuter{side}'] = line[np.argmax(np.abs(line[:, 0]))].tolist()
    for name in ('joint-mouth', 'joint-neck', 'joint-head', 'joint-jaw', 'joint-pelvis', 'joint-spine-1', 'joint-spine-4'):
        c = centre(name)
        if c is not None:
            out[name.replace('-', '_')] = c.tolist()
    lips = groups.get('lips')
    if lips is not None and len(lips):
        l = pts[lips]
        out['mouthCornerLeft'] = l[np.argmax(l[:, 0])].tolist()
        out['mouthCornerRight'] = l[np.argmin(l[:, 0])].tolist()
        middle = l[np.abs(l[:, 0]) < 0.004]
        if len(middle):
            out['lipTop'] = middle[np.argmax(middle[:, 2])].tolist()
            out['lipBottom'] = middle[np.argmin(middle[:, 2])].tolist()
    ears = groups.get('ears')
    if ears is not None and len(ears):
        e = pts[ears]
        out['earLeft'], out['earRight'] = e[np.argmax(e[:, 0])].tolist(), e[np.argmin(e[:, 0])].tolist()
    body = groups['body']
    head = body[pts[body, 2] > pts[body, 2].max() - 0.16]
    if len(head):
        h = pts[head]
        near = h[np.abs(h[:, 0]) < 0.01]
        out['noseTip'] = near[np.argmin(near[:, 1])].tolist()
        front = h[(np.abs(h[:, 0]) < 0.01) & (h[:, 1] < out['noseTip'][1] + 0.05)]
        out['chin'] = front[np.argmin(front[:, 2])].tolist()
        out['crown'] = h[np.argmax(h[:, 2])].tolist()
    for side, tag in (('Left', 'l'), ('Right', 'r')):
        tips = groups.get('nippleTip')
        if tips is not None and len(tips):
            chosen = pts[tips][pts[tips][:, 0] * (1 if tag == 'l' else -1) > 0]
            if len(chosen):
                out[f'bustPoint{side}'] = chosen.mean(axis=0).tolist()
    return out


def eye_materials(obj, eyeball, cornea):
    """The high-poly eye is an eyeball and a glass shell over it, a shell per eye; the shell's faces lie in the round patch of the atlas. Two slots: the eyeball first, the shell second."""
    obj.data.materials.clear()
    obj.data.materials.append(eyeball)
    obj.data.materials.append(cornea)
    uv = obj.data.uv_layers[0].data
    shell = 0
    for polygon in obj.data.polygons:
        centre = np.mean([uv[loop].uv[:] for loop in polygon.loop_indices], axis=0)
        polygon.material_index = 1 if centre[0] > 0.85 and centre[1] < 0.15 else 0
        shell += polygon.material_index
    return shell


def glass_material(name):
    """A clear, glossy shell: nearly transparent."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (1, 1, 1, 1)
    bsdf.inputs['Roughness'].default_value = 0.02
    bsdf.inputs['Alpha'].default_value = 0.08
    try:
        material.surface_render_method = 'BLENDED'
    except Exception:
        pass
    return material
