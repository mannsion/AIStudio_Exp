"""The finish stage's Blender half (3d-implementation.md §S18): the finished character assembled and exported, and its renders.

`export_character` imports the most complete body the build made (a rigged GLB in the canonical frame, metres), wires the
texture maps into its materials (an atlas is the material of the same name; one atlas and no match textures every material),
puts every clip on the body's armature (and its morph-weight tracks on the body's shape keys) as one NLA track named by the clip,
so the glTF exporter writes each clip as its own animation, stores the extras (colliders, …) as JSON on the armature (glTF node
`extras`; the body's own extras, jiggle among them, come through the import), and exports glTF 2.0 (skins, morph targets,
animations). The LODs join the .blend as hidden objects in an `LODs` collection, never the GLB. The GLB is then read back into
an empty scene: its bones, morph targets and animations must match what was exported.

`render_turntable` renders a character GLB in its rest pose, beauty only, from CharacterShots (the camera contract of
character_stage.py, the same code): the matched camera and the turntable's frames. Cycles CPU, seed 0, no denoiser, no host
state beyond the job directory.
"""

import json
import math
import re
import struct
import time

import bmesh
import bpy
import numpy
from mathutils import Matrix, Vector

from .character_stage import (
    HEIGHT_TOLERANCE, _aim_lights, _facts, _lights, _number, _place_camera, _render, _settings, _shaded, _shot, _whole, _world, camera_of,
)
from .texture_stage import (
    NEIGHBOURS, PADDING, SLOPE_CAP, SLOPE_PIXELS, SMOOTHING, VISIBILITY_SHARE, _png, _shift, _view_space, bilinear, blend_seams,
    load_picture, peel, read_glb, seam_samples, smooth, texels, vertex_normals, zbuffer,
)


FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
CLIP_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ATLAS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
EXTRA_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
KEY_BLOCK = re.compile(r'key_blocks\["(.+?)"\]')
MAPS = ("baseColor", "normal", "roughness", "metallic")
MAX_TEXTURES = 64
MAX_CLIPS = 64
MAX_LODS = 8
MAX_SHOTS = 128
GLB_MIME = "model/gltf-binary"
BLEND_MIME = "application/x-blender"


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _glb(value, name):
    if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(".glb"):
        raise ValueError(f"{name} must name an uploaded .glb file")
    return value


def _list(value, name, most):
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > most:
        raise ValueError(f"{name} must be a list of at most {most}")
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{name}[{index}] must be an object")
    return value


def _common(arguments):
    spec = arguments.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    uploads = arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must name the job's upload folder")
    return spec, uploads


def _validate_export(arguments):
    spec, uploads = _common(arguments)
    body = _glb(spec.get("body"), "spec.body")
    textures = []
    for index, item in enumerate(_list(spec.get("textures"), "spec.textures", MAX_TEXTURES)):
        name = f"spec.textures[{index}]"
        file = item.get("file")
        if not isinstance(file, str) or not FILE_NAME.match(file) or not file.lower().endswith(".png"):
            raise ValueError(f"{name}.file must name an uploaded .png file")
        if item.get("map") not in MAPS:
            raise ValueError(f"{name}.map must be one of {', '.join(MAPS)}")
        atlas = item.get("atlas")
        if not isinstance(atlas, str) or not ATLAS_NAME.match(atlas):
            raise ValueError(f"{name}.atlas must be 1-32 letters, digits, '_' or '-', starting with a letter")
        if any(t["map"] == item["map"] and t["atlas"] == atlas for t in textures):
            raise ValueError(f"{name}: the {atlas} atlas has two {item['map']} maps")
        textures.append({"file": file, "map": item["map"], "atlas": atlas})
    clips = []
    for index, item in enumerate(_list(spec.get("clips"), "spec.clips", MAX_CLIPS)):
        clip_id = item.get("id")
        if not isinstance(clip_id, str) or not CLIP_ID.match(clip_id):
            raise ValueError(f"spec.clips[{index}].id must be 1-64 letters, digits, '_' or '-'")
        if any(c["id"] == clip_id for c in clips):
            raise ValueError(f"spec.clips[{index}].id '{clip_id}' is used twice")
        clips.append({"id": clip_id, "file": _glb(item.get("file"), f"spec.clips[{index}].file")})
    lods = []
    for index, item in enumerate(_list(spec.get("lods"), "spec.lods", MAX_LODS)):
        level = _whole(item.get("level"), f"spec.lods[{index}].level", 1, MAX_LODS)
        if any(lod["level"] == level for lod in lods):
            raise ValueError(f"spec.lods[{index}].level {level} is used twice")
        lods.append({"level": level, "file": _glb(item.get("file"), f"spec.lods[{index}].file")})
    extras = spec.get("extras", {})
    if not isinstance(extras, dict) or not all(isinstance(key, str) and EXTRA_KEY.match(key) for key in extras):
        raise ValueError("spec.extras must be an object whose keys are 1-32 letters, digits or '_'")
    try:
        extras = {key: json.dumps(value, allow_nan=False, separators=(",", ":")) for key, value in extras.items()}
    except (TypeError, ValueError):
        raise ValueError("spec.extras must be plain JSON") from None
    eyes = []
    for index, eye in enumerate(_list(spec.get("eyes"), "spec.eyes", 2)):
        side = eye.get("side")
        if side not in ("l", "r"):
            raise ValueError(f"spec.eyes[{index}].side must be 'l' or 'r'")
        centre = eye.get("centre")
        if not isinstance(centre, list) or len(centre) != 3:
            raise ValueError(f"spec.eyes[{index}].centre must be three numbers")
        iris = eye.get("iris") or [0.22, 0.14, 0.09]
        eyes.append({
            "side": side,
            "centre": [_number(c, f"spec.eyes[{index}].centre", -100, 100) for c in centre],
            "radius": _number(eye.get("radius", 0.011), f"spec.eyes[{index}].radius", 0.002, 0.05),
            "iris": [min(max(float(c), 0.0), 1.0) for c in iris[:3]],
        })
    interior = _glb(spec.get("interior"), "spec.interior") if spec.get("interior") is not None else None
    detail = _glb(spec.get("detail"), "spec.detail") if spec.get("detail") is not None else None
    surface = _glb(spec.get("surface"), "spec.surface") if spec.get("surface") is not None else None
    uv = spec.get("uv")
    if uv is not None and (not isinstance(uv, str) or not FILE_NAME.match(uv) or not uv.lower().endswith(".f32")):
        raise ValueError("spec.uv must name an uploaded .f32 file")
    atlas = spec.get("atlas")
    if atlas is not None and (not isinstance(atlas, str) or not FILE_NAME.match(atlas) or not atlas.lower().endswith(".u8")):
        raise ValueError("spec.atlas must name an uploaded .u8 file")
    sheet_views = []
    for index, view in enumerate(_list(spec.get("sheetViews"), "spec.sheetViews", 8)):
        file = view.get("file")
        if not isinstance(file, str) or not FILE_NAME.match(file) or not file.lower().endswith(".png"):
            raise ValueError(f"spec.sheetViews[{index}].file must name an uploaded .png file")
        shot = _shot({**view.get("shot", {}), "id": f"sheet_{index}", "pass": "beauty"}, index)
        sheet_views.append({"file": file, "shot": shot})
    return {
        "uploads": uploads, "body": body, "textures": textures, "clips": clips, "lods": lods, "extras": extras,
        "eyes": eyes, "interior": interior, "detail": detail, "surface": surface, "uv": uv, "atlas": atlas, "sheetViews": sheet_views,
    }


def _validate_turntable(arguments):
    spec, uploads = _common(arguments)
    character = _glb(spec.get("character"), "spec.character")
    height = _number(spec.get("heightM"), "spec.heightM", 0.01, 100)
    shots = spec.get("shots")
    if not isinstance(shots, list) or not 1 <= len(shots) <= MAX_SHOTS:
        raise ValueError(f"spec.shots must be a list of 1 to {MAX_SHOTS} shots")
    clean = [_shot(shot, index) for index, shot in enumerate(shots)]
    for index, shot in enumerate(clean):
        if shot["pass"] != "beauty":
            raise ValueError(f"spec.shots[{index}].pass must be 'beauty'")
    if len({shot["id"] for shot in clean}) != len(clean):
        raise ValueError("spec.shots ids must be unique")
    samples = _whole(spec.get("samples"), "spec.samples", 1, 4096)
    return {"uploads": uploads, "character": character, "height": height, "shots": clean, "samples": samples}


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _import(path):
    """Imports a GLB; answers the objects and actions it added (cameras and lights removed)."""
    objects_before = {obj.name for obj in bpy.data.objects}
    actions_before = {action.name for action in bpy.data.actions}
    bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
    objects = []
    for obj in [obj for obj in bpy.data.objects if obj.name not in objects_before]:
        if obj.type in {"CAMERA", "LIGHT"}:
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            objects.append(obj)
    return objects, [action for action in bpy.data.actions if action.name not in actions_before]


def _animated(objects):
    """Every animation-data block of the objects and their shape keys."""
    for obj in objects:
        yield obj
        keys = obj.data.shape_keys if obj.type == "MESH" else None
        if keys is not None:
            yield keys


def _still(objects):
    """No active action and no NLA track: nothing plays but what this module puts on."""
    for owner in _animated(objects):
        data = owner.animation_data
        if data is None:
            continue
        data.action = None
        for track in list(data.nla_tracks):
            data.nla_tracks.remove(track)


def _counts(objects):
    bones = sum(len(obj.data.bones) for obj in objects if obj.type == "ARMATURE")
    morphs = sum(len(obj.data.shape_keys.key_blocks) - 1 for obj in objects if obj.type == "MESH" and obj.data.shape_keys)
    return bones, morphs


def _push(owner, name, action):
    data = owner.animation_data or owner.animation_data_create()
    track = data.nla_tracks.new()
    track.name = name
    track.strips.new(name, int(action.frame_range[0]), action)


def _curves(action):
    """Every F-curve of a layered action (Blender 5: the channel bags of its strips)."""
    return [curve for layer in action.layers for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves]


def _attach_clip(path, clip_id, armature, meshes):
    """The clip's armature action on the body's armature and its shape-key actions on the body's meshes, one NLA track each, named by the clip."""
    objects, actions = _import(path)
    try:
        bones = [a for a in actions if any(curve.data_path.startswith("pose.bones") for curve in _curves(a))]
        keyed = [a for a in actions if any(curve.data_path.startswith("key_blocks") for curve in _curves(a))]
        if len(bones) > 1:
            raise ValueError(f"clip {clip_id} holds more than one armature animation")
        if not bones and not keyed:
            raise ValueError(f"clip {clip_id} holds no animation")
        if bones:
            action = bones[0]
            action.name = clip_id
            action.use_fake_user = True
            _push(armature, clip_id, action)
        for action in keyed:
            wanted = {match.group(1) for curve in _curves(action) for match in [KEY_BLOCK.search(curve.data_path)] if match}
            target = next((mesh for mesh in meshes if mesh.data.shape_keys and wanted <= set(mesh.data.shape_keys.key_blocks.keys())), None)
            if target is None:
                raise ValueError(f"clip {clip_id} animates shape keys the body does not have: {', '.join(sorted(wanted))}")
            action.name = f"{clip_id}.{target.name}"
            action.use_fake_user = True
            _push(target.data.shape_keys, clip_id, action)
        for action in actions:
            if action not in bones and action not in keyed:
                bpy.data.actions.remove(action)
    finally:
        for obj in objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.orphans_purge(do_recursive=True)


def _material_tree(material):
    material.use_nodes = True
    tree = material.node_tree
    bsdf = next((node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return tree, bsdf


def _wire(material, maps, images):
    tree, bsdf = _material_tree(material)

    def image(texture):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = images[texture["file"]]
        return node

    if "baseColor" in maps:
        tree.links.new(image(maps["baseColor"]).outputs["Color"], bsdf.inputs["Base Color"])
    if "roughness" in maps:
        tree.links.new(image(maps["roughness"]).outputs["Color"], bsdf.inputs["Roughness"])
    if "metallic" in maps:
        tree.links.new(image(maps["metallic"]).outputs["Color"], bsdf.inputs["Metallic"])
    if "normal" in maps:
        normal = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(image(maps["normal"]).outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])


def _apply_textures(context, uploads, meshes, textures):
    """Answers the atlases applied and those that matched no material."""
    if not textures:
        return [], []
    images = {}
    for texture in textures:
        if texture["file"] in images:
            continue
        path = context.resolve_input(f"uploads/{uploads}/{texture['file']}", {".png"})
        loaded = bpy.data.images.load(str(path), check_existing=False)
        loaded.colorspace_settings.name = "sRGB" if texture["map"] == "baseColor" else "Non-Color"
        loaded.pack()
        images[texture["file"]] = loaded
    materials = {}
    for mesh in meshes:
        for slot in mesh.material_slots:
            if slot.material is not None:
                materials.setdefault(slot.material.name, slot.material)
    atlases = sorted({texture["atlas"] for texture in textures})
    if not materials:
        material = bpy.data.materials.new(atlases[0])
        for mesh in meshes:
            mesh.data.materials.append(material)
        materials[material.name] = material
    applied, unmatched = [], []
    for atlas in atlases:
        targets = [material for name, material in materials.items() if name == atlas or name.rsplit(".", 1)[0] == atlas]
        if not targets and len(atlases) == 1:
            targets = list(materials.values())
        if not targets:
            unmatched.append(atlas)
            continue
        maps = {texture["map"]: texture for texture in textures if texture["atlas"] == atlas}
        for material in targets:
            _wire(material, maps, images)
        applied.append(atlas)
    return applied, unmatched


def _srgb_to_linear(rgb):
    return numpy.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _clean_sheet_picture(img):
    """Extracts the subject foreground (eroded by 2 px so no backdrop halo remains) and pull-fills 16 px outward."""
    if img.shape[2] >= 4 and img[..., 3].min() < 0.95:
        fg = img[..., 3] >= 0.5
    else:
        border = numpy.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]], axis=0)
        bg = numpy.median(border, axis=0)
        fg = numpy.linalg.norm(img[..., :3] - bg[None, None, :], axis=2) > 0.06
    for _ in range(2):
        eroded = fg.copy()
        for dy, dx in NEIGHBOURS:
            eroded &= _shift(fg, dy, dx)
        fg = eroded
    colour = numpy.clip(img[..., :3].astype(numpy.float64), 0.0, 1.0).copy()
    valid = fg.copy()
    peel(colour, valid, numpy.ones_like(valid), 16)
    return colour, valid


def _canonical_coords(mesh_obj):
    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    coords = numpy.empty(n_verts * 3, dtype=numpy.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)
    mat = numpy.array(mesh_obj.matrix_world, dtype=numpy.float64)
    world_b = coords @ mat[:3, :3].T + mat[:3, 3]
    can_v = numpy.column_stack([world_b[:, 0], world_b[:, 2], -world_b[:, 1]])
    return coords, mat, can_v


def _transfer_surface_uvs(mesh_obj, surf_path, uv_path, atlas_path):
    """Matches the rigged mesh's rest-pose triangles to `surface.glb` and assigns a combined 4096x2048 UVMap (body left, head right)."""
    from mathutils.kdtree import KDTree

    surf_v, surf_f = read_glb(surf_path)
    m = len(surf_f)
    uv_raw = numpy.fromfile(uv_path, dtype="<f4")
    atlas_raw = numpy.fromfile(atlas_path, dtype=numpy.uint8)
    if uv_raw.size != m * 6 or atlas_raw.size != m:
        return None
    uv_surf = uv_raw.reshape(m, 3, 2).astype(numpy.float64)
    atlas_surf = numpy.clip(atlas_raw.astype(numpy.int64), 0, 1)
    mesh = mesh_obj.data
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    if n_polys == 0 or n_loops != n_polys * 3:
        return None
    _coords, _mat, can_v = _canonical_coords(mesh_obj)
    loop_v = numpy.empty(n_loops, dtype=numpy.int64)
    mesh.loops.foreach_get("vertex_index", loop_v)
    poly_verts = loop_v.reshape(n_polys, 3)

    surf_cent = surf_v[surf_f].mean(axis=1)
    kd = KDTree(m)
    for idx, c in enumerate(surf_cent.tolist()):
        kd.insert(c, idx)
    kd.balance()

    kd_v = KDTree(len(surf_v))
    for idx, v_pt in enumerate(surf_v.tolist()):
        kd_v.insert(v_pt, idx)
    kd_v.balance()
    v_map = numpy.empty(len(can_v), dtype=numpy.int64)
    for idx, v_pt in enumerate(can_v.tolist()):
        _co, s_idx, _dist = kd_v.find(v_pt)
        v_map[idx] = s_idx
    tri_lookup = {}
    for idx, tri in enumerate(surf_f.tolist()):
        key = tuple(sorted(tri))
        tri_lookup.setdefault(key, idx)

    poly_cent = can_v[poly_verts].mean(axis=1)
    matched_tri = numpy.empty(n_polys, dtype=numpy.int64)
    mapped_pv = v_map[poly_verts]
    for p in range(n_polys):
        key = tuple(sorted(mapped_pv[p].tolist()))
        exact = tri_lookup.get(key)
        if exact is not None:
            matched_tri[p] = exact
        else:
            _co, idx, _dist = kd.find(poly_cent[p].tolist())
            matched_tri[p] = idx

    p_corners = can_v[poly_verts]
    s_corners = surf_v[surf_f[matched_tri]]
    poly_uv = numpy.empty((n_polys, 3, 2), dtype=numpy.float64)
    for k in range(3):
        dists = numpy.linalg.norm(s_corners - p_corners[:, k:k + 1, :], axis=2)
        best_j = numpy.argmin(dists, axis=1)
        poly_uv[numpy.arange(n_polys), k, :] = uv_surf[matched_tri, best_j, :]
    poly_atlas = atlas_surf[matched_tri]

    uv_combined = numpy.empty((n_polys, 3, 2), dtype=numpy.float32)
    uv_combined[:, :, 0] = (poly_atlas[:, None] + poly_uv[:, :, 0]) * 0.5
    uv_combined[:, :, 1] = poly_uv[:, :, 1]
    uv_layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer
    uv_layer.active_render = True
    uv_layer.data.foreach_set("uv", uv_combined.reshape(-1))
    return {"poly_verts": poly_verts, "poly_uv": poly_uv, "poly_atlas": poly_atlas}


def _restore_unrigged_face(mesh_obj, detail_path):
    """Unfolds unrigged eye/mouth boolean craters via Tutte harmonic smoothing and lifts them onto the intact face of `detail.glb`."""
    from mathutils.bvhtree import BVHTree

    detail_v, detail_f = read_glb(detail_path)
    y_min, y_max = float(detail_v[:, 1].min()), float(detail_v[:, 1].max())
    h = y_max - y_min
    if h <= 0.1:
        return
    head_tris = detail_f[detail_v[detail_f[:, 0], 1] > y_min + 0.78 * h]
    if len(head_tris) == 0:
        return
    bvh = BVHTree.FromPolygons(detail_v.tolist(), head_tris.tolist())
    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return
    old_coords, mat, can_v = _canonical_coords(mesh_obj)
    in_face = (
        (can_v[:, 1] > y_min + 0.83 * h)
        & (can_v[:, 1] < y_min + 0.955 * h)
        & (numpy.abs(can_v[:, 0]) < 0.042 * h)
        & (can_v[:, 2] > -0.04)
    )
    crater = numpy.zeros(n_verts, dtype=bool)
    down_z = Vector((0.0, 0.0, -1.0))
    for i in numpy.flatnonzero(in_face).tolist():
        pt = can_v[i]
        _loc, _norm, _idx, dist = bvh.find_nearest(Vector((pt[0], pt[1], pt[2])))
        if dist is None or dist <= 0.0014:
            continue
        front_hit, _fn, _fi, _fd = bvh.ray_cast(Vector((pt[0], pt[1], 0.5)), down_z)
        if front_hit is not None and front_hit.z - pt[2] > 0.0014:
            crater[i] = True
    if not numpy.any(crater):
        return

    neighbors = [set() for _ in range(n_verts)]
    for edge in mesh.edges:
        a, b = int(edge.vertices[0]), int(edge.vertices[1])
        neighbors[a].add(b)
        neighbors[b].add(a)
    for i in numpy.flatnonzero(crater).tolist():
        for nb in neighbors[i]:
            if in_face[nb]:
                crater[nb] = True

    moving = numpy.flatnonzero(crater).tolist()
    nbr_lists = [list(neighbors[i]) for i in moving]
    work = can_v.copy()
    for _ in range(45):
        updated = work[moving].copy()
        for idx, nbrs in enumerate(nbr_lists):
            if nbrs:
                updated[idx] = work[nbrs].mean(axis=0)
        work[moving] = updated

    for i in moving:
        pt = work[i]
        front_hit, _fn, _fi, _fd = bvh.ray_cast(Vector((pt[0], pt[1], 0.5)), down_z)
        if front_hit is not None:
            work[i] = (front_hit.x, front_hit.y, front_hit.z)
        else:
            near_hit, _nn, _ni, _nd = bvh.find_nearest(Vector((pt[0], pt[1], pt[2])))
            if near_hit is not None:
                work[i] = (near_hit.x, near_hit.y, near_hit.z)

    for _ in range(3):
        xy_next = work[moving, :2].copy()
        for idx, nbrs in enumerate(nbr_lists):
            if nbrs:
                xy_next[idx] = 0.65 * work[moving[idx], :2] + 0.35 * work[nbrs, :2].mean(axis=0)
        for idx, i in enumerate(moving):
            nx, ny = float(xy_next[idx, 0]), float(xy_next[idx, 1])
            front_hit, _fn, _fi, _fd = bvh.ray_cast(Vector((nx, ny, 0.5)), down_z)
            if front_hit is not None:
                work[i] = (front_hit.x, front_hit.y, front_hit.z)

    world_b_new = numpy.column_stack([work[:, 0], -work[:, 2], work[:, 1]])
    inv_rot = numpy.linalg.inv(mat[:3, :3])
    new_coords = (world_b_new - mat[:3, 3]) @ inv_rot.T
    delta = (new_coords - old_coords).astype(numpy.float32)
    mesh.vertices.foreach_set("co", new_coords.astype(numpy.float32).reshape(-1))
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        for kb in mesh.shape_keys.key_blocks:
            kb_co = numpy.empty(n_verts * 3, dtype=numpy.float32)
            kb.data.foreach_get("co", kb_co)
            kb_co = (kb_co.reshape(-1, 3) + delta).reshape(-1)
            kb.data.foreach_set("co", kb_co)
    mesh.update()


def _bake_sheet_texture(context, job_dir, uploads, mesh_obj, uv_info, sheet_views):
    """Bakes a 4096x2048 combined body+head albedo texture from the turnaround sheet views onto the restored mesh's UVs."""
    size = 2048
    _coords, _mat, vertices = _canonical_coords(mesh_obj)
    faces = uv_info["poly_verts"]
    uv = uv_info["poly_uv"]
    atlas = uv_info["poly_atlas"]
    height = float(vertices[:, 1].max() - vertices[:, 1].min())
    normals = vertex_normals(vertices, faces)
    sizes = numpy.array([size, size], dtype=numpy.int64)

    footprints, layers = [], []
    for index in (0, 1):
        tri_of, bary = texels(uv, numpy.flatnonzero(atlas == index), size)
        inside = numpy.flatnonzero(tri_of >= 0)
        tri = tri_of[inside]
        b = bary[inside]
        point = (b[:, :, None] * vertices[faces[tri]]).sum(axis=1)
        normal = (b[:, :, None] * normals[faces[tri]]).sum(axis=1)
        normal /= numpy.maximum(numpy.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        footprints.append((tri_of >= 0).reshape(size, size))
        layers.append({"inside": inside, "point": point, "normal": normal, "sum": numpy.zeros((len(inside), 3)), "weight": numpy.zeros(len(inside))})

    tolerance = VISIBILITY_SHARE * max(height, 1.0)
    for v_idx, item in enumerate(sheet_views):
        path = context.resolve_input(f"uploads/{uploads}/{item['file']}", {".png"})
        colour_img, valid_mask = _clean_sheet_picture(load_picture(path))
        ph, pw = colour_img.shape[:2]
        record = camera_of(item["shot"])
        rw, rh = record["width"], record["height"]
        depth_map = zbuffer(vertices, faces, record)
        view_weight = 3.0 if v_idx == 0 else 1.0
        for layer in layers:
            if not len(layer["inside"]):
                continue
            u, v, depth = _view_space(layer["point"], record)
            toward = numpy.array(record["eye"], dtype=numpy.float64) - layer["point"]
            toward /= numpy.maximum(numpy.linalg.norm(toward, axis=1, keepdims=True), 1e-12)
            cosine = (layer["normal"] * toward).sum(axis=1)
            ix, iy = numpy.floor(u).astype(numpy.int64), numpy.floor(v).astype(numpy.int64)
            on = (depth > record["nearM"]) & (ix >= 0) & (iy >= 0) & (ix < rw) & (iy < rh) & (cosine > 0.08)
            seen = numpy.zeros(len(u), dtype=bool)
            slope = numpy.sqrt(numpy.maximum(1 - cosine * cosine, 0)) / numpy.maximum(cosine, 1e-6)
            bias = tolerance + SLOPE_PIXELS * depth / record["focalPx"] * numpy.minimum(slope, SLOPE_CAP)
            seen[on] = depth[on] <= depth_map[iy[on], ix[on]] + bias[on]
            x = u * (pw / rw)
            y = v * (ph / rh)
            seen &= (x >= 0) & (y >= 0) & (x < pw) & (y < ph)
            pick = numpy.flatnonzero(seen)
            if not len(pick):
                continue
            px = numpy.clip(numpy.floor(x[pick]).astype(numpy.int64), 0, pw - 1)
            py = numpy.clip(numpy.floor(y[pick]).astype(numpy.int64), 0, ph - 1)
            fg_ok = valid_mask[py, px]
            pick = pick[fg_ok]
            if not len(pick):
                continue
            weight = view_weight * (cosine[pick] ** 4)
            colour = bilinear(colour_img, x[pick], y[pick])
            layer["sum"][pick] += weight[:, None] * colour
            layer["weight"][pick] += weight

    grids, untextured_masks = [], []
    for index in (0, 1):
        layer, footprint = layers[index], footprints[index]
        grid = numpy.zeros((size, size, 3), dtype=numpy.float64)
        known = numpy.zeros((size, size), dtype=bool)
        covered = layer["weight"] > 1e-5
        flat_grid, flat_known = grid.reshape(-1, 3), known.reshape(-1)
        flat_grid[layer["inside"][covered]] = layer["sum"][covered] / layer["weight"][covered][:, None]
        flat_known[layer["inside"][covered]] = True
        painted = known.copy()
        peel(grid, known, footprint, 4 * size)
        inpainted = known & ~painted
        smooth(grid, inpainted, footprint, SMOOTHING)
        untextured = footprint & ~known
        if untextured.any() and known.any():
            fallback = grid[known].mean(axis=0)
            grid[untextured] = fallback
            known[untextured] = True
            untextured[:] = False
        grids.append(grid)
        untextured_masks.append(untextured)

    samples = seam_samples(vertices, faces, uv, atlas, sizes)
    blend_seams(grids, samples, sizes, footprints, 3)
    for index in (0, 1):
        known = footprints[index] & ~untextured_masks[index]
        peel(grids[index], known, numpy.ones_like(known), PADDING)

    combined = numpy.concatenate([grids[0], grids[1]], axis=1)
    albedo_path = context.workspace / job_dir / "albedo-sheet.png"
    with context.atomic_output(f"{job_dir}/albedo-sheet.png", {".png"}) as temporary:
        _png(temporary, numpy.rint(numpy.clip(combined, 0, 1) * 255), 2, 8)
    loaded = bpy.data.images.load(str(albedo_path), check_existing=False)
    loaded.colorspace_settings.name = "sRGB"
    loaded.pack()
    mesh = mesh_obj.data
    if not mesh.materials:
        mesh.materials.append(bpy.data.materials.new("BodyMaterial"))
    for slot in mesh_obj.material_slots:
        if slot.material is None:
            slot.material = bpy.data.materials.new("BodyMaterial")
        tree, bsdf = _material_tree(slot.material)
        tex_node = tree.nodes.new("ShaderNodeTexImage")
        tex_node.image = loaded
        tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.62


def _project_sheet_colors(context, uploads, meshes, sheet_views):
    """Projects the turnaround sheet views onto the body meshes as vertex colors when the texture stage was skipped."""
    if not sheet_views:
        return
    loaded_views = []
    for v_idx, item in enumerate(sheet_views):
        path = context.resolve_input(f"uploads/{uploads}/{item['file']}", {".png"})
        colour_img, valid_mask = _clean_sheet_picture(load_picture(path))
        record = camera_of(item["shot"])
        loaded_views.append((colour_img, valid_mask, record, numpy.array(item["shot"]["eye"], dtype=numpy.float64), 3.0 if v_idx == 0 else 1.0))

    for mesh_obj in meshes:
        mesh = mesh_obj.data
        n_verts = len(mesh.vertices)
        if n_verts == 0:
            continue
        mesh.calc_loop_triangles()
        _coords, _mat, can_v = _canonical_coords(mesh_obj)
        tris = numpy.empty(len(mesh.loop_triangles) * 3, dtype=numpy.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        normals = vertex_normals(can_v, tris)

        rgb_sum = numpy.zeros((n_verts, 3), dtype=numpy.float64)
        w_sum = numpy.zeros(n_verts, dtype=numpy.float64)
        for colour_img, valid_mask, record, eye_pos, view_weight in loaded_views:
            h, w = colour_img.shape[:2]
            rw, rh = record["width"], record["height"]
            zb = zbuffer(can_v, tris, record)
            u, v, depth = _view_space(can_v, record)
            zpx = numpy.clip(numpy.floor(u).astype(numpy.int64), 0, rw - 1)
            zpy = numpy.clip(numpy.floor(v).astype(numpy.int64), 0, rh - 1)
            in_bounds = (u >= 0) & (u < rw) & (v >= 0) & (v < rh)
            vis = in_bounds & (depth <= zb[zpy, zpx] + 0.025)
            px = numpy.clip(numpy.floor(u * (w / rw)).astype(numpy.int64), 0, w - 1)
            py = numpy.clip(numpy.floor(v * (h / rh)).astype(numpy.int64), 0, h - 1)
            to_cam = eye_pos[None, :] - can_v
            to_cam /= numpy.maximum(numpy.linalg.norm(to_cam, axis=1, keepdims=True), 1e-12)
            cos_t = numpy.maximum(0.0, (normals * to_cam).sum(axis=1))
            fg_ok = valid_mask[py, px]
            weight = numpy.where(vis & (cos_t > 0.1) & fg_ok, view_weight * (cos_t ** 4), 0.0)
            lin = _srgb_to_linear(colour_img[py, px])
            rgb_sum += weight[:, None] * lin
            w_sum += weight

        hit = w_sum > 1e-5
        fallback = rgb_sum[hit].sum(axis=0) / max(w_sum[hit].sum(), 1e-5) if numpy.any(hit) else numpy.array([0.45, 0.36, 0.30])
        colors = numpy.empty((n_verts, 4), dtype=numpy.float32)
        colors[:, :3] = numpy.where(hit[:, None], rgb_sum / numpy.maximum(w_sum[:, None], 1e-5), fallback[None, :])
        colors[:, 3] = 1.0

        ca = mesh.color_attributes.get("Col") or mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        mesh.color_attributes.active_color = ca
        mesh.color_attributes.render_color_index = 0
        ca.data.foreach_set("color", colors.reshape(-1))

        if not mesh.materials:
            mesh.materials.append(bpy.data.materials.new("BodyMaterial"))
        for slot in mesh_obj.material_slots:
            if slot.material is None:
                slot.material = bpy.data.materials.new("BodyMaterial")
            tree, bsdf = _material_tree(slot.material)
            vc = next((n for n in tree.nodes if n.type == "VERTEX_COLOR"), None) or tree.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = "Col"
            tree.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.65


def _solid_material(name, rgb, roughness):
    material = bpy.data.materials.new(name)
    tree, bsdf = _material_tree(material)
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return material


def _bind_to_head(obj, armature):
    group = obj.vertex_groups.get("head") or obj.vertex_groups.new(name="head")
    group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    obj.parent = armature
    obj.matrix_parent_inverse = Matrix.Identity(4)


def _attach_apertures(context, uploads, armature, objects, meshes, eyes, interior_file):
    """Places the eyeballs and mouth interior bound to the head bone when the face stage did not run."""
    if "head" not in armature.data.bones:
        return
    forward = Vector((0.0, -1.0, 0.0))
    for eye in eyes:
        mesh = bpy.data.meshes.new(f"eye.{eye['side']}")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=eye["radius"])
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"eye.{eye['side']}", mesh)
        bpy.context.scene.collection.objects.link(obj)
        centre = Vector((eye["centre"][0], -eye["centre"][2], eye["centre"][1]))
        mesh.transform(Matrix.Translation(centre) @ Matrix.Rotation(math.radians(90), 4, "X"))
        for mat in (
            _solid_material(f"sclera.{eye['side']}", (0.88, 0.85, 0.82), 0.25),
            _solid_material(f"iris.{eye['side']}", eye["iris"], 0.35),
            _solid_material(f"pupil.{eye['side']}", (0.015, 0.015, 0.015), 0.15),
        ):
            mesh.materials.append(mat)
        for poly in mesh.polygons:
            cos_p = (poly.center - centre).normalized().dot(forward)
            poly.material_index = 2 if cos_p > math.cos(math.radians(12.0)) else 1 if cos_p > math.cos(math.radians(28.0)) else 0
            poly.use_smooth = True
        _bind_to_head(obj, armature)
        objects.append(obj)
        meshes.append(obj)
    if interior_file is not None:
        path = context.resolve_input(f"uploads/{uploads}/{interior_file}", {".glb"})
        added, _ = _import(path)
        int_meshes = [o for o in added if o.type == "MESH"]
        for o in added:
            if o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        if int_meshes:
            for o in int_meshes:
                world = o.matrix_world.copy()
                o.parent = None
                o.data.transform(world)
                o.matrix_world = Matrix.Identity(4)
                o.modifiers.clear()
                o.vertex_groups.clear()
            if len(int_meshes) > 1:
                bpy.ops.object.select_all(action="DESELECT")
                for o in int_meshes:
                    o.select_set(True)
                bpy.context.view_layer.objects.active = int_meshes[0]
                bpy.ops.object.join()
            interior_obj = int_meshes[0]
            interior_obj.name = "interior"
            interior_obj.data.materials.clear()
            interior_obj.data.materials.append(_solid_material("interior", (0.78, 0.72, 0.68), 0.45))
            _bind_to_head(interior_obj, armature)
            objects.append(interior_obj)
            meshes.append(interior_obj)


def _glb_json(path):
    data = path.read_bytes()
    magic, _version, _length = struct.unpack("<4sII", data[:12])
    size, kind = struct.unpack("<I4s", data[12:20])
    if magic != b"glTF" or kind != b"JSON":
        raise RuntimeError("The export is not a GLB")
    return json.loads(data[20:20 + size])


def _listed(context, job_dir, names):
    return [{"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size} for name, mime in names]


def export_character(context, arguments):
    spec = _validate_export(arguments)
    started = time.perf_counter()
    job_dir = f"jobs/{context.job_id}"

    def upload(name, extensions):
        return context.resolve_input(f"uploads/{spec['uploads']}/{name}", extensions)

    context.progress(0.02, "Loading the body")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects, _actions = _import(upload(spec["body"], {".glb"}))
    armatures = [obj for obj in objects if obj.type == "ARMATURE"]
    meshes = [obj for obj in objects if obj.type == "MESH"]
    if not armatures:
        raise ValueError("spec.body holds no armature: it is not a rigged body")
    if not meshes:
        raise ValueError("spec.body holds no mesh")
    armature = armatures[0]
    _still(objects)
    context.check_cancelled()

    context.progress(0.1, "Textures")
    uv_info = None
    if not spec["textures"] and spec["surface"] and spec["uv"] and spec["atlas"]:
        uv_info = _transfer_surface_uvs(meshes[0], upload(spec["surface"], {".glb"}), upload(spec["uv"], {".f32"}), upload(spec["atlas"], {".u8"}))
    if spec["detail"]:
        _restore_unrigged_face(meshes[0], upload(spec["detail"], {".glb"}))
    applied, unmatched = _apply_textures(context, spec["uploads"], meshes, spec["textures"])
    if not spec["textures"] and spec["sheetViews"]:
        if uv_info is not None:
            _bake_sheet_texture(context, job_dir, spec["uploads"], meshes[0], uv_info, spec["sheetViews"])
            applied = ["body", "head"]
            if len(meshes) > 1:
                _project_sheet_colors(context, spec["uploads"], meshes[1:], spec["sheetViews"])
        else:
            _project_sheet_colors(context, spec["uploads"], meshes, spec["sheetViews"])
    if not spec["detail"] and (spec["eyes"] or spec["interior"]):
        _attach_apertures(context, spec["uploads"], armature, objects, meshes, spec["eyes"], spec["interior"])

    for index, clip in enumerate(spec["clips"]):
        context.progress(0.15 + 0.4 * index / max(1, len(spec["clips"])), f"Clip {clip['id']}")
        _attach_clip(upload(clip["file"], {".glb"}), clip["id"], armature, meshes)
        context.check_cancelled()

    for key, value in spec["extras"].items():
        armature[f"aistudio_{key}"] = value

    tracks = sorted({track.name for owner in _animated(objects) if owner.animation_data for track in owner.animation_data.nla_tracks})
    bones, morphs = _counts(objects)
    expected = {"bones": bones, "morphs": morphs, "animations": len(tracks)}

    context.progress(0.6, "Exporting glTF")
    with context.atomic_output(f"{job_dir}/character.glb", {".glb"}) as temporary:
        bpy.ops.export_scene.gltf(
            filepath=str(temporary), export_format="GLB", use_selection=False, export_skins=True, export_morph=True,
            export_extras=True, export_animations=bool(tracks), export_animation_mode="NLA_TRACKS", export_apply=False,
            export_yup=True, export_image_format="AUTO", export_vertex_color="MATERIAL",
        )
    context.check_cancelled()

    context.progress(0.7, "LODs")
    if spec["lods"]:
        collection = bpy.data.collections.new("LODs")
        bpy.context.scene.collection.children.link(collection)
        collection.hide_render = True
        for lod in spec["lods"]:
            added, _ = _import(upload(lod["file"], {".glb"}))
            for obj in added:
                for owner in list(obj.users_collection):
                    owner.objects.unlink(obj)
                collection.objects.link(obj)
                obj.name = f"LOD{lod['level']}_{obj.name}"
    with context.atomic_output(f"{job_dir}/character.blend", {".blend"}) as temporary:
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), copy=True, check_existing=False)
    context.check_cancelled()

    context.progress(0.85, "Reading the export back")
    glb = context.workspace / job_dir / "character.glb"
    gltf = _glb_json(glb)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    back, _ = _import(glb)
    bones, morphs = _counts(back)
    found = {"bones": bones, "morphs": morphs, "animations": len(gltf.get("animations", []))}
    names = sorted(animation.get("name", "") for animation in gltf.get("animations", []))

    context.progress(1.0, "Character exported")
    return {
        "glb": "character.glb", "blend": "character.blend", "animations": names,
        "textures": {"applied": applied, "unmatched": unmatched}, "lods": len(spec["lods"]),
        "roundTrip": {"expected": expected, "found": found, "ok": found == expected and names == tracks},
        "timings": {"totalMs": int((time.perf_counter() - started) * 1000)},
        "files": _listed(context, job_dir, [("character.glb", GLB_MIME), ("character.blend", BLEND_MIME)]),
    }


def render_turntable(context, arguments):
    spec = _validate_turntable(arguments)
    started = time.perf_counter()
    path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['character']}", {".glb"})
    job_dir = f"jobs/{context.job_id}"

    context.progress(0.02, "Loading the character")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    objects, _ = _import(path)
    meshes = [obj for obj in objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("spec.character holds no mesh")
    # the rest pose: no clip plays, no morph is on
    _still(objects)
    for obj in objects:
        if obj.type == "ARMATURE":
            obj.data.pose_position = "REST"
        elif obj.type == "MESH" and obj.data.shape_keys:
            for block in obj.data.shape_keys.key_blocks[1:]:
                block.value = 0.0
    bpy.context.view_layer.update()
    stats, measured = _facts(meshes)
    if abs(measured - spec["height"]) > HEIGHT_TOLERANCE * spec["height"]:
        raise ValueError(f"The character is {measured:.3f} m tall, not {spec['height']:.3f} m: it is not in the canonical frame at scale")

    _settings(scene)
    background = _world(scene)
    suns = _lights(scene)
    layer = bpy.context.view_layer
    camera = bpy.data.objects.new("TurntableCamera", bpy.data.cameras.new("TurntableCamera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    _shaded(scene, layer, background, suns, spec["samples"], None)

    results, names = [], []
    for index, shot in enumerate(spec["shots"]):
        context.check_cancelled()
        context.progress(0.05 + 0.9 * index / len(spec["shots"]), f"Rendering {shot['id']}")
        record = camera_of(shot)
        _place_camera(scene, camera, shot, record)
        _aim_lights(suns, record["view"])
        name = f"{shot['id']}.png"
        with context.atomic_output(f"{job_dir}/{name}", {".png"}) as temporary:
            _render(scene, temporary)
        names.append(name)
        results.append({"id": shot["id"], "png": name, "camera": record})

    context.progress(1.0, "Character rendered")
    return {
        "shots": results, "stats": stats, "timings": {"totalMs": int((time.perf_counter() - started) * 1000)},
        "files": _listed(context, job_dir, [(name, "image/png") for name in names]),
    }
