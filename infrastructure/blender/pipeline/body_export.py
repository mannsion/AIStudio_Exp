"""export_body: human.blend to human.glb, human.fbx, human.usdc, Alembic, a .blend with SDF grids and a Cycles turntable (anatomy design.md §11).

The blend is the rig stage's (and the hair stage's) file: a skinned body, its armature with constraints, shape keys with drivers,
hair curves and materials whose images are relative paths to `<map>_<tile>.png` UDIM files uploaded beside it. It is opened as it
is; every file image is checked to resolve before anything is written, so a missing map fails the job instead of an export
without textures.

- glTF (GLB): the body's meshes and armature only, images embedded, skins limited to deforming bones (control and muscle bones
  stay out of the skin), shape keys as morph targets, animations from their actions, the armature's rest pose as the bind pose.
- FBX: the same objects, deform bones only, no leaf bones, textures copied into the file, shape keys, animation baked.
- USD (usdc): everything renderable, with armatures, shape keys, hair and curves, materials as USD Preview Surface; textures are
  copied beside the file into `textures/` and those files are listed in the result.
- Alembic (`abc`): one `human.<clip>.abc` per action of the blend (a single static `human.abc` without actions), over the action's frame
  range, with per-point velocities (metres per second): a Geometry Nodes simulation zone on every visible mesh holds the previous
  frame's positions and stores the vector attribute `velocity = (position - previous position) x frame rate`, which Blender's
  exporter writes as the schema's standard `.velocities`; the tool checks the first two frames against the evaluated positions
  before it exports, and that the written file carries `.velocities`. The modifiers are removed afterwards.
- SDF blend (`blend`): `human.sdf.blend`, a copy of the blend in which every mesh carries a Geometry Nodes modifier (Mesh to SDF Grid,
  Store Named Grid `sdf`), so each tissue mesh has its signed distance grid inside Blender (Blender writes no VDB from Python). The
  voxel is 1/250 of the mesh's diagonal, 2-20 mm.
- GLB and FBX cannot hold hair curves, so they leave them out; only the USD carries them.
- Animations: every action of the blend (the rig stage's clips) goes into the GLB and the FBX; the USD carries the first as the armature's
  active animation. `animations` lists the names read back from the written GLB.
- Custom properties ride along: the extra joints' spring settings (`spring_stiffness`, `spring_damping`, `spring_gravity`) are glTF
  node extras (from the bone) and FBX custom properties (from the pose bone).
- ML Deformer (`mlDeformer`): Unreal's training pair. `poses` (JSON: a list of frames, or `{"frames": [...]}`, each frame
  `{deform bone: [x, y, z]}`, local XYZ Euler degrees over the rest pose; a bone a frame leaves out is at rest) is keyed on the armature
  as the action `ml_deformer` at frames 1..F with every pose-bone constraint muted, and the body mesh (the largest visible mesh with an
  Armature modifier) and its armature are written as `ml_deformer.fbx` with only that animation, sampled on every frame. `cache`
  (ml_deformer.npz: the array `positions`, or its only array, F x V x 3 world positions in metres, Y-up, on the body's V vertices) drives
  a copy of the body through a Mesh Cache (PC2) modifier, written as `ml_deformer.abc` over the same frames. Different frame or
  vertex counts fail the job before anything is written; the action, the copy and the cache file are removed afterwards.
- Turntable: a camera orbiting the body once over `frames` (a frame per equal step, no repeat of the first), framed on the
  evaluated bounds, in the studio lights, Cycles on the CPU at `samples`, written as H.264 `turntable.mp4` plus `turntable.png`,
  the first frame.
"""

from contextlib import contextmanager
import json
import math
import os
import re
import struct
import tempfile
import time

import bpy
from bpy_extras import anim_utils
import numpy
from mathutils import Vector

from server.context import JobCancelled

from .body_common import studio, set_node_input


UPLOAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
FORMATS = {"glb": "human.glb", "fbx": "human.fbx", "usdc": "human.usdc", "abc": "human.abc", "blend": "human.sdf.blend"}
MAX_CLIPS = 16
VELOCITY = "velocity"
ABC_VELOCITIES = b".velocities"  # what the exporter writes the `velocity` attribute as
VELOCITY_TOLERANCE = 1e-3  # m/s
MAX_FRAMES = 720
MAX_EDGE = 4096
MAX_SAMPLES = 4096
# The camera: a 50 mm lens on a 24 mm sensor height; the body fills this share of the frame at its widest swing.
LENS_MM = 50.0
SENSOR_HEIGHT_MM = 24.0
FRAME_MARGIN = 1.12
# Rendering: Cycles on the CPU, fixed seed.
TILE_SIZE = 256
ML_DEFORMER = "ml_deformer"
MAX_ML_FRAMES = 20000


def _spec(arguments):
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object")
    uploads, spec = arguments.get("uploads"), arguments.get("spec")
    if not isinstance(uploads, str) or not UPLOAD_NAME.match(uploads):
        raise ValueError("uploads must name an upload folder")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    blend = spec.get("blend")
    if not isinstance(blend, str) or not UPLOAD_NAME.match(blend) or not blend.lower().endswith(".blend"):
        raise ValueError("spec.blend must name a .blend file in the upload folder")
    formats = spec.get("formats")
    if not isinstance(formats, list) or any(item not in FORMATS for item in formats) or len(set(formats)) != len(formats):
        raise ValueError(f"spec.formats must be a list of distinct names from {', '.join(FORMATS)}")
    turntable = spec.get("turntable")
    if turntable is not None:
        if not isinstance(turntable, dict):
            raise ValueError("spec.turntable must be an object or null")
        for key, most in (("frames", MAX_FRAMES), ("width", MAX_EDGE), ("height", MAX_EDGE), ("samples", MAX_SAMPLES)):
            value = turntable.get(key)
            least = 16 if key in ("width", "height") else 1
            if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
                raise ValueError(f"spec.turntable.{key} must be an integer from {least} to {most}")
    ml = spec.get("mlDeformer")
    if ml is not None:
        if not isinstance(ml, dict):
            raise ValueError("spec.mlDeformer must be {poses, cache} or null")
        for key, suffix in (("poses", ".json"), ("cache", ".npz")):
            value = ml.get(key)
            if not isinstance(value, str) or not UPLOAD_NAME.match(value) or not value.lower().endswith(suffix):
                raise ValueError(f"spec.mlDeformer.{key} must name a {suffix} file in the upload folder")
        ml = {"poses": ml["poses"], "cache": ml["cache"]}
    if not formats and turntable is None and ml is None:
        raise ValueError("Nothing to export: ask for a format, a turntable or the ML Deformer data")
    return {"blend": blend, "formats": formats, "turntable": turntable, "mlDeformer": ml, "uploads": uploads}


def _tile_paths(image):
    """Every file an image reads: its path, or one per UDIM tile."""
    raw = image.filepath_raw
    path = bpy.path.abspath(raw, library=image.library)
    if image.source == "TILED" or "<UDIM>" in raw:
        return [path.replace("<UDIM>", str(tile.number)) for tile in image.tiles]
    return [path]


def _check_images():
    """Every file image resolves on disk (generated and packed images are inside the blend)."""
    missing = []
    for image in bpy.data.images:
        if image.source not in ("FILE", "TILED") or image.packed_file or not image.filepath_raw:
            continue
        if not image.users:
            continue
        for path in _tile_paths(image):
            if not os.path.isfile(path):
                missing.append(f"{image.name}: {path}")
    if missing:
        raise ValueError("The blend's images do not resolve beside it: " + "; ".join(missing[:8]))


def _visible(obj):
    return obj.visible_get() and not obj.hide_render


def _select(objects):
    """Select exactly these objects (the exporters' use_selection)."""
    layer = bpy.context.view_layer
    for obj in layer.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    armatures = [obj for obj in objects if obj.type == "ARMATURE"]
    layer.objects.active = armatures[0] if armatures else (objects[0] if objects else None)


def _body_objects():
    """The meshes and armatures that glTF and FBX can hold: no hair curves, no hidden control shapes."""
    return [obj for obj in bpy.context.view_layer.objects if obj.type in ("MESH", "ARMATURE") and obj.visible_get()]


def _export_glb(path):
    objects = _body_objects()
    if not any(obj.type == "MESH" for obj in objects):
        raise ValueError("The blend holds no visible mesh to export")
    _select(objects)
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=True, use_visible=True,
        export_image_format="AUTO", export_materials="EXPORT", export_texcoords=True, export_normals=True,
        export_apply=False,  # modifiers (the armature among them) must stay live: skins and shape keys survive only so
        export_skins=True, export_def_bones=True, export_all_influences=False, export_influence_nb=4,
        export_rest_position_armature=True, export_morph=True, export_morph_normal=True, export_morph_tangent=False,
        export_animations=True, export_animation_mode="ACTIONS", export_force_sampling=True, export_bake_animation=False,
        export_yup=True, export_cameras=False, export_lights=False, export_extras=True, export_leaf_bone=False,
    )


def _export_fbx(path):
    objects = _body_objects()
    if not any(obj.type == "MESH" for obj in objects):
        raise ValueError("The blend holds no visible mesh to export")
    _select(objects)
    bpy.ops.export_scene.fbx(
        filepath=str(path), use_selection=True, use_visible=True, object_types={"ARMATURE", "MESH"},
        use_armature_deform_only=True, add_leaf_bones=False, bake_anim=True, bake_anim_use_all_actions=bool(bpy.data.actions),
        bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False, bake_anim_force_startend_keying=True,
        path_mode="COPY", embed_textures=True, mesh_smooth_type="FACE", use_tspace=False, use_custom_props=True,
        axis_forward="-Z", axis_up="Y", global_scale=1.0, apply_unit_scale=True, apply_scale_options="FBX_SCALE_NONE",
        use_mesh_modifiers=True,
    )


@contextmanager
def _playing(action):
    """`action` plays on the first armature (with its first slot) inside the block; what played before is restored after."""
    armature = next((obj for obj in bpy.context.view_layer.objects if obj.type == "ARMATURE"), None)
    data = armature.animation_data_create() if armature is not None and action is not None else None
    kept = (data.action, data.action_slot) if data is not None else None
    if data is not None:
        data.action = action
        if action.slots:
            data.action_slot = action.slots[0]
    try:
        yield
    finally:
        if data is not None:
            data.action = kept[0]
            if kept[0] is not None and kept[1] is not None:  # a slot is set only with its action
                data.action_slot = kept[1]


def _export_usd(path):
    # everything: the hair curves too (export_hair and export_curves), no selection; the first action plays on the armature meanwhile
    actions = list(bpy.data.actions)
    with _playing(actions[0] if actions else None):
        _usd(path)


def _usd(path):
    bpy.ops.wm.usd_export(
        filepath=str(path), selected_objects_only=False,
        export_animation=True, export_hair=True, export_curves=True, export_meshes=True, export_armatures=True,
        only_deform_bones=True, export_shapekeys=True, export_materials=True, generate_preview_surface=True,
        generate_materialx_network=False, export_textures_mode="NEW", overwrite_textures=True, relative_paths=True,
        export_uvmaps=True, export_normals=True, export_mesh_colors=True, export_cameras=False, export_lights=False,
        export_volumes=False, export_points=False, convert_orientation=True, export_global_up_selection="Y",
        export_global_forward_selection="NEGATIVE_Z", evaluation_mode="RENDER", root_prim_path="/root",
    )


EXPORTERS = {"glb": _export_glb, "fbx": _export_fbx, "usdc": _export_usd}


# ---- Alembic with velocities ----------------------------------------------------------------------------------------------------

def _socket(sockets, name):
    """The enabled socket of that name (a node keeps one per data type, only one enabled)."""
    return next(socket for socket in sockets if socket.name == name and socket.enabled)


def _velocity_group():
    """Geometry Nodes: velocity = (Position - the previous frame's position at the same index) x Frame Rate, stored as a vector
    attribute on the points. The previous frame is the simulation zone's state."""
    group = bpy.data.node_groups.get("AIStudio Velocity")
    if group is not None:
        return group
    group = bpy.data.node_groups.new("AIStudio Velocity", "GeometryNodeTree")
    interface = group.interface
    interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    rate = interface.new_socket("Frame Rate", in_out="INPUT", socket_type="NodeSocketFloat")
    rate.default_value = 24.0
    interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    source, sink = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    zone_in, zone_out = nodes.new("GeometryNodeSimulationInput"), nodes.new("GeometryNodeSimulationOutput")
    zone_in.pair_with_output(zone_out)
    position, index = nodes.new("GeometryNodeInputPosition"), nodes.new("GeometryNodeInputIndex")
    sample = nodes.new("GeometryNodeSampleIndex")
    sample.data_type, sample.domain = "FLOAT_VECTOR", "POINT"
    difference = nodes.new("ShaderNodeVectorMath")
    difference.operation = "SUBTRACT"
    scaled = nodes.new("ShaderNodeVectorMath")
    scaled.operation = "SCALE"
    store = nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type, store.domain = "FLOAT_VECTOR", "POINT"

    links.new(source.outputs["Geometry"], zone_in.inputs["Geometry"])
    links.new(zone_in.outputs["Geometry"], sample.inputs["Geometry"])  # the previous frame's geometry
    links.new(position.outputs[0], _socket(sample.inputs, "Value"))
    links.new(index.outputs[0], _socket(sample.inputs, "Index"))
    links.new(position.outputs[0], difference.inputs[0])
    links.new(_socket(sample.outputs, "Value"), difference.inputs[1])
    links.new(difference.outputs[0], scaled.inputs[0])
    links.new(source.outputs["Frame Rate"], scaled.inputs[3])
    links.new(source.outputs["Geometry"], store.inputs["Geometry"])
    store.inputs["Name"].default_value = VELOCITY
    links.new(scaled.outputs[0], _socket(store.inputs, "Value"))
    links.new(store.outputs["Geometry"], zone_out.inputs["Geometry"])
    links.new(zone_out.outputs["Geometry"], sink.inputs["Geometry"])
    return group


def _meshes():
    return [obj for obj in bpy.context.view_layer.objects if obj.type == "MESH" and obj.visible_get()]


def _positions(obj):
    """The evaluated mesh's vertex positions (V, 3) and its velocity attribute (V, 3) or None."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        count = len(mesh.vertices)
        points = numpy.zeros(count * 3, dtype=numpy.float32)
        mesh.vertices.foreach_get("co", points)
        attribute = mesh.attributes.get(VELOCITY)
        velocity = None
        if attribute is not None:
            vectors = numpy.zeros(count * 3, dtype=numpy.float32)
            attribute.data.foreach_get("vector", vectors)
            velocity = vectors.reshape(-1, 3)
        return points.reshape(-1, 3), velocity
    finally:
        evaluated.to_mesh_clear()


def _check_velocity(obj, scene, start, rate):
    """Frame `start` then the next: the velocity attribute equals the position difference x rate, or the tool fails."""
    scene.frame_set(start)
    before, _ = _positions(obj)
    scene.frame_set(start + 1)
    after, velocity = _positions(obj)
    if velocity is None or len(velocity) != len(after):
        raise RuntimeError(f"{obj.name}: the velocity attribute did not evaluate")
    error = float(numpy.abs(velocity - (after - before) * rate).max()) if len(after) else 0.0
    if error > VELOCITY_TOLERANCE:
        raise RuntimeError(f"{obj.name}: velocity differs from the frame difference by {error:.4f} m/s")


def _contains(path, needle):
    """Whether a file holds the bytes, read in chunks."""
    overlap = len(needle) - 1
    tail = b""
    with open(path, "rb") as stream:
        while chunk := stream.read(1 << 23):
            if needle in tail + chunk:
                return True
            tail = chunk[-overlap:]
    return False


def _clip_name(name):
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:48] or "clip"


def _export_abc(context, scene, job_dir, start_progress, end_progress):
    """One Alembic per action over its frame range (one static file without actions); returns [{file, clip, start, end}]."""
    meshes = _meshes()
    if not meshes:
        raise ValueError("The blend holds no visible mesh to export")
    actions = sorted(bpy.data.actions, key=lambda item: item.name)[:MAX_CLIPS]
    clips = [(item.name, item, int(math.floor(item.frame_range[0])), int(math.ceil(item.frame_range[1]))) for item in actions]
    if not clips:
        clips = [(None, None, scene.frame_start, scene.frame_start)]
    rate = scene.render.fps / scene.render.fps_base
    group = _velocity_group()
    made = []
    for obj in meshes:
        modifier = obj.modifiers.new("Velocity", "NODES")
        modifier.node_group = group
        set_node_input(modifier, "Frame Rate", rate)
    kept = (scene.frame_start, scene.frame_end, scene.frame_current)
    try:
        for number, (clip, action, first, last) in enumerate(clips):
            context.check_cancelled()
            context.progress(start_progress + (end_progress - start_progress) * number / len(clips), f"Alembic {clip or 'static'}")
            name = f"human.{_clip_name(clip)}.abc" if clip else "human.abc"
            with _playing(action):
                scene.frame_start, scene.frame_end = first, last  # the simulation starts at the scene's first frame
                scene.frame_set(first)
                if last > first:
                    _check_velocity(max(meshes, key=lambda obj: len(obj.data.vertices)), scene, first, rate)
                scene.frame_set(first)
                bpy.context.view_layer.update()
                with context.atomic_output(f"{job_dir}/{name}", {".abc"}) as temporary:
                    bpy.ops.wm.alembic_export(
                        filepath=str(temporary), start=first, end=last, selected=False, uvs=True, normals=True, vcolors=True,
                        face_sets=False, flatten=False, curves_as_mesh=False, export_hair=False, export_particles=False,
                        evaluation_mode="RENDER", as_background_job=False,
                    )
                    if not _contains(temporary, ABC_VELOCITIES):
                        raise RuntimeError(f"{name} does not carry the {VELOCITY} attribute as {ABC_VELOCITIES.decode()}")
            made.append({"file": name, "clip": clip, "start": first, "end": last})
    finally:
        for obj in meshes:
            for modifier in [m for m in obj.modifiers if m.type == "NODES" and m.node_group == group]:
                obj.modifiers.remove(modifier)
        bpy.data.node_groups.remove(group)
        scene.frame_start, scene.frame_end = kept[0], kept[1]
        scene.frame_set(kept[2])
    return made


# ---- ML Deformer ---------------------------------------------------------------------------------------------------------------

def _ml_tracks(name, tracks, armature):
    """The anatomy's DOF tracks ({"<joint>.<dof>": [degrees per frame]}, as the clips') as frames of {bone: (x, y, z) degrees},
    through the axis map rig_body keeps on the armature (`aistudio_axes`: each DOF's bone-local axis and sign). Slides are left out."""
    raw = armature.get("aistudio_axes")
    if not raw:
        raise ValueError("ML Deformer: the rig keeps no DOF axis map; rig the body again")
    axes = json.loads(raw)
    rows, unknown = None, []
    for key, values in tracks.items():
        if (not isinstance(values, list)
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)):
            raise ValueError(f"{name}: track {key!r} must list degrees")
        if rows is None:
            if not 1 <= len(values) <= MAX_ML_FRAMES:
                raise ValueError(f"{name} must hold 1 to {MAX_ML_FRAMES} frames")
            rows = [{} for _ in values]
        elif len(values) != len(rows):
            raise ValueError(f"{name}: track {key!r} has {len(values)} frames, the others {len(rows)}")
        joint, _, dof = str(key).rpartition(".")
        entry = axes.get(joint, {}).get(dof)
        if entry is None:
            unknown.append(str(key))
            continue
        if entry["kind"] != "rotation":
            continue
        for row, value in zip(rows, values):
            angles = row.setdefault(joint, [0.0, 0.0, 0.0])
            angles[entry["axis"]] += entry["sign"] * float(value)
    if unknown:
        raise ValueError(f"ML Deformer: the rig has no axis for {', '.join(sorted(unknown)[:8])}")
    if rows is None:
        raise ValueError(f"{name} has no tracks")
    return [{bone: tuple(angles) for bone, angles in row.items()} for row in rows]


def _ml_poses(path, armature):
    """The poses JSON as a list of {bone: (x, y, z) degrees}: frames of each bone's Euler angles, or the anatomy's DOF tracks
    (`aistudio.ml-poses/1`: `{"tracks": {"<joint>.<dof>": [degrees per frame]}}`) turned onto the bones by the rig's axis map."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("tracks"), dict):
        return _ml_tracks(path.name, data["tracks"], armature)
    frames = data.get("frames") if isinstance(data, dict) else data
    if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_ML_FRAMES:
        raise ValueError(f"{path.name} must list 1 to {MAX_ML_FRAMES} frames")
    out = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"{path.name}: frame {index} must be an object of bone -> [x, y, z] degrees")
        row = {}
        for bone, angles in frame.items():
            if (not isinstance(bone, str) or not isinstance(angles, list) or len(angles) != 3
                    or any(isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) for a in angles)):
                raise ValueError(f"{path.name}: frame {index} {bone!r} must be [x, y, z] degrees")
            row[bone] = tuple(float(a) for a in angles)
        out.append(row)
    return out


def _ml_cache(path):
    """The cache npz as (F, V, 3) float32 world positions in Blender's frame (metres, Z-up)."""
    with numpy.load(path, allow_pickle=False) as data:
        names = list(data.files)
        name = "positions" if "positions" in names else (names[0] if len(names) == 1 else None)
        if name is None:
            raise ValueError(f"{path.name} must hold the array positions")
        cache = numpy.asarray(data[name], dtype=numpy.float32)
    if cache.ndim != 3 or cache.shape[2] != 3 or not cache.shape[0] or not numpy.isfinite(cache).all():
        raise ValueError(f"{path.name}: positions must be finite frames x vertices x 3")
    return numpy.ascontiguousarray(numpy.stack([cache[..., 0], -cache[..., 2], cache[..., 1]], axis=-1))


def _ml_body():
    """The body mesh (the largest visible mesh with an Armature modifier) and its armature."""
    skinned = [(obj, m.object) for obj in _meshes() for m in obj.modifiers if m.type == "ARMATURE" and m.object is not None]
    if not skinned:
        raise ValueError("The blend holds no skinned mesh for the ML Deformer data")
    return max(skinned, key=lambda pair: len(pair[0].data.vertices))


def _write_pc2(path, cache):
    """A PC2 point cache: the header, then each frame's points (float32 xyz)."""
    frames, points = cache.shape[0], cache.shape[1]
    with open(path, "wb") as stream:
        stream.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, points, 0.0, 1.0, frames))
        for frame in cache:
            stream.write(frame.astype("<f4").tobytes())


def _export_ml_deformer(context, scene, spec, job_dir, start, end):
    """ml_deformer.fbx (the poses keyed on the rig) and ml_deformer.abc (the cache on a copy of the body); returns the result row."""
    body, armature = _ml_body()
    poses = _ml_poses(context.resolve_input(f"uploads/{spec['uploads']}/{spec['mlDeformer']['poses']}", {".json"}), armature)
    cache = _ml_cache(context.resolve_input(f"uploads/{spec['uploads']}/{spec['mlDeformer']['cache']}", {".npz"}))
    if len(poses) != cache.shape[0]:
        raise ValueError(f"ML Deformer: the poses have {len(poses)} frames, the cache {cache.shape[0]}")
    if cache.shape[1] != len(body.data.vertices):
        raise ValueError(f"ML Deformer: the cache has {cache.shape[1]} vertices, the body {len(body.data.vertices)}")
    deform = {bone.name for bone in armature.data.bones if bone.use_deform}
    unknown = sorted({name for frame in poses for name in frame} - deform)
    if unknown:
        raise ValueError(f"ML Deformer: the poses name bones that are no deform bone of the rig: {', '.join(unknown[:8])}")
    count = len(poses)
    frames = numpy.arange(1, count + 1, dtype=numpy.float32)
    keyed = sorted({name for frame in poses for name in frame})

    context.progress(start, f"ML Deformer: keying {count} poses")
    action = bpy.data.actions.new(ML_DEFORMER)
    slot = action.slots.new(id_type="OBJECT", name=armature.name)
    data = armature.animation_data_create()
    kept = (data.action, data.action_slot)
    muted = [(c, c.mute) for pb in armature.pose.bones for c in pb.constraints]
    modes = {pb.name: (pb.rotation_mode, tuple(pb.rotation_euler)) for pb in armature.pose.bones}
    copy, saved = None, (scene.frame_start, scene.frame_end, scene.frame_current)
    try:
        data.action, data.action_slot = action, slot
        bag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        for name in keyed:
            armature.pose.bones[name].rotation_mode = "XYZ"
            values = numpy.radians(numpy.array([frame.get(name, (0.0, 0.0, 0.0)) for frame in poses], dtype=numpy.float64))
            for axis in range(3):
                curve = bag.fcurves.new(f'pose.bones["{bpy.utils.escape_identifier(name)}"].rotation_euler', index=axis, group_name=name)
                points = curve.keyframe_points
                points.add(count)
                points.foreach_set("co", numpy.ascontiguousarray(numpy.stack([frames, values[:, axis]], axis=1), dtype=numpy.float32).reshape(-1))
                for point in points:
                    point.interpolation = "LINEAR"
                curve.update()
        action.use_frame_range = True
        action.frame_start, action.frame_end = 1.0, float(count)
        for constraint, _ in muted:
            constraint.mute = True
        scene.frame_start, scene.frame_end = 1, count
        context.check_cancelled()

        context.progress(start + (end - start) * 0.3, "ML Deformer: writing ml_deformer.fbx")
        _select([body, armature])
        with context.atomic_output(f"{job_dir}/{ML_DEFORMER}.fbx", {".fbx"}) as temporary:
            bpy.ops.export_scene.fbx(
                filepath=str(temporary), use_selection=True, object_types={"ARMATURE", "MESH"},
                use_armature_deform_only=True, add_leaf_bones=False, bake_anim=True, bake_anim_use_all_actions=False,
                bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False, bake_anim_force_startend_keying=True,
                bake_anim_step=1.0, bake_anim_simplify_factor=0.0, path_mode="COPY", embed_textures=True, mesh_smooth_type="FACE",
                use_tspace=False, use_custom_props=True, axis_forward="-Z", axis_up="Y", global_scale=1.0, apply_unit_scale=True,
                apply_scale_options="FBX_SCALE_NONE", use_mesh_modifiers=True,
            )
        context.check_cancelled()

        context.progress(start + (end - start) * 0.6, "ML Deformer: writing ml_deformer.abc")
        mesh = body.data.copy()
        copy = bpy.data.objects.new(ML_DEFORMER, mesh)
        scene.collection.objects.link(copy)
        if mesh.shape_keys:
            copy.shape_key_clear()
        with tempfile.TemporaryDirectory(prefix="aistudio-ml-") as folder:
            pc2 = os.path.join(folder, f"{ML_DEFORMER}.pc2")
            _write_pc2(pc2, cache)
            modifier = copy.modifiers.new("Cache", "MESH_CACHE")
            modifier.cache_format, modifier.filepath = "PC2", pc2
            modifier.time_mode, modifier.play_mode, modifier.interpolation = "FRAME", "SCENE", "NONE"
            modifier.frame_start, modifier.frame_scale = 1.0, 1.0
            _select([copy])
            scene.frame_set(1)
            with context.atomic_output(f"{job_dir}/{ML_DEFORMER}.abc", {".abc"}) as temporary:
                bpy.ops.wm.alembic_export(
                    filepath=str(temporary), start=1, end=count, selected=True, uvs=True, normals=True, vcolors=False,
                    face_sets=False, flatten=False, curves_as_mesh=False, export_hair=False, export_particles=False,
                    evaluation_mode="RENDER", as_background_job=False,
                )
            copy.modifiers.remove(modifier)
    finally:
        if copy is not None:
            data_block = copy.data
            bpy.data.objects.remove(copy, do_unlink=True)
            bpy.data.meshes.remove(data_block)
        for constraint, state in muted:
            constraint.mute = state
        for name, (mode, euler) in modes.items():
            armature.pose.bones[name].rotation_mode = mode
            armature.pose.bones[name].rotation_euler = euler
        data.action = kept[0]
        if kept[0] is not None and kept[1] is not None:  # a slot is set only with its action
            data.action_slot = kept[1]
        bpy.data.actions.remove(action)
        scene.frame_start, scene.frame_end = saved[0], saved[1]
        scene.frame_set(saved[2])
    return {"fbx": f"{ML_DEFORMER}.fbx", "abc": f"{ML_DEFORMER}.abc", "frames": count}


# ---- the blend with SDF grids ---------------------------------------------------------------------------------------------------

def _sdf_group():
    """Geometry Nodes: the mesh to a signed distance grid (Mesh to SDF Grid), stored on the geometry's volume as the grid `sdf`."""
    group = bpy.data.node_groups.new("AIStudio Tissue SDF", "GeometryNodeTree")
    interface = group.interface
    interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    voxel = interface.new_socket("Voxel Size", in_out="INPUT", socket_type="NodeSocketFloat")
    voxel.default_value = 0.004
    interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    source, sink = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    grid = nodes.new("GeometryNodeMeshToSDFGrid")
    store = nodes.new("GeometryNodeStoreNamedGrid")
    links.new(source.outputs["Geometry"], grid.inputs[0])
    links.new(source.outputs["Voxel Size"], grid.inputs["Voxel Size"])
    links.new(source.outputs["Geometry"], store.inputs[0])
    store.inputs["Name"].default_value = "sdf"
    links.new(grid.outputs[0], next(socket for socket in store.inputs[1:] if socket.enabled and socket.name != "Name"))
    links.new(store.outputs[0], sink.inputs["Geometry"])
    return group


def _export_sdf(context, job_dir):
    """human.sdf.blend: a copy of the blend whose meshes carry the SDF modifier; returns the mesh names."""
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("The blend holds no mesh to build SDF grids for")
    group = _sdf_group()
    added = []
    try:
        for obj in meshes:
            diagonal = math.dist(obj.dimensions, (0.0, 0.0, 0.0))
            modifier = obj.modifiers.new("Tissue SDF", "NODES")
            modifier.node_group = group
            set_node_input(modifier, "Voxel Size", min(max(diagonal / 250.0, 0.002), 0.02))
            added.append((obj, modifier))
        with context.atomic_output(f"{job_dir}/{FORMATS['blend']}", {".blend"}) as temporary:
            bpy.ops.wm.save_as_mainfile(filepath=str(temporary), compress=True, relative_remap=True, copy=True)
    finally:
        for obj, modifier in added:
            obj.modifiers.remove(modifier)
        bpy.data.node_groups.remove(group)
    return [obj.name for obj in meshes]


def _glb_animations(path):
    """The animation names in the written GLB's JSON chunk."""
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return [item.get("name", "") for item in json.loads(data[20:20 + length].decode("utf-8")).get("animations", [])]


def _bounds():
    """World bounds of the renderable meshes as evaluated now: (min, max) vectors."""
    graph = bpy.context.evaluated_depsgraph_get()
    low, high = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    for obj in bpy.context.view_layer.objects:
        if obj.type != "MESH" or not _visible(obj):
            continue
        evaluated = obj.evaluated_get(graph)
        for corner in evaluated.bound_box:
            point = evaluated.matrix_world @ Vector(corner)
            low = Vector(min(a, b) for a, b in zip(low, point))
            high = Vector(max(a, b) for a, b in zip(high, point))
    if low.x == math.inf:
        raise ValueError("The blend holds no renderable mesh for the turntable")
    return low, high


def _even(value):
    return max(16, 2 * round(value / 2))


def _turntable(context, scene, spec, job_dir, start, end):
    """Render turntable.png (frame one) and turntable.mp4; returns the two names."""
    frames = spec["frames"]
    width, height = _even(spec["width"]), _even(spec["height"])
    context.check_cancelled()
    low, high = _bounds()
    center = (low + high) / 2
    size = high - low
    if size.z <= 0:
        raise ValueError("The body has no height")
    studio(scene, float(size.z))

    # framing: the vertical field fits the height, the horizontal field the widest swing of the orbit
    pivot = bpy.data.objects.new("TurntablePivot", None)
    pivot.location = center
    scene.collection.objects.link(pivot)
    swing = max(math.hypot(abs(point_x), abs(point_y)) for point_x in (low.x - center.x, high.x - center.x) for point_y in (low.y - center.y, high.y - center.y))
    data = bpy.data.cameras.new("TurntableCamera")
    data.lens, data.sensor_fit, data.sensor_height = LENS_MM, "VERTICAL", SENSOR_HEIGHT_MM
    data.clip_start, data.clip_end = 0.05, 100.0
    vertical = 2 * math.atan(SENSOR_HEIGHT_MM / 2 / LENS_MM)
    horizontal = 2 * math.atan(math.tan(vertical / 2) * width / height)
    distance = (max(size.z / 2 / math.tan(vertical / 2), swing / math.tan(horizontal / 2)) + swing) * FRAME_MARGIN
    camera = bpy.data.objects.new("TurntableCamera", data)
    camera.parent = pivot
    camera.location = (0.0, -distance, 0.0)  # the pivot's turn carries it round; the track keeps it on the body's middle
    scene.collection.objects.link(camera)
    track = camera.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = pivot, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = camera

    # one turn over `frames`: frame i is i/frames of the way round, so the loop does not stutter on its seam
    scene.frame_start, scene.frame_end = 1, frames
    for index in range(frames):
        pivot.rotation_euler = (0.0, 0.0, 2 * math.pi * index / frames)
        pivot.keyframe_insert("rotation_euler", frame=index + 1)
    animation = pivot.animation_data
    for curve in anim_utils.action_get_channelbag_for_slot(animation.action, animation.action_slot).fcurves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"

    from .body_common import configure_cycles_device
    configure_cycles_device(scene)
    scene.cycles.samples = spec["samples"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.seed = 0
    scene.render.use_persistent_data = True
    scene.render.film_transparent = False
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = width, height, 100

    still = scene.render.image_settings
    still.media_type = "IMAGE"  # Blender 5 lists PNG only for an image
    still.file_format = "PNG"
    still.color_mode = "RGB"
    still.color_depth = "8"
    scene.frame_set(1)
    context.progress(start, "Rendering the turntable's first frame")
    with context.atomic_output(f"{job_dir}/turntable.png", {".png"}) as temporary:
        scene.render.filepath = str(temporary)
        bpy.ops.render.render(write_still=True)

    video = scene.render.image_settings
    video.media_type = "VIDEO"  # Blender 5 lists FFMPEG only for a video
    video.file_format = "FFMPEG"
    video.color_mode = "RGB"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format, ffmpeg.codec = "MPEG4", "H264"
    ffmpeg.constant_rate_factor, ffmpeg.ffmpeg_preset, ffmpeg.gopsize = "HIGH", "GOOD", 12
    ffmpeg.audio_codec = "NONE"
    scene.render.fps = 24

    def written(rendered, *_rest):
        try:
            context.progress(start + (end - start) * rendered.frame_current / frames, f"Turntable frame {rendered.frame_current} of {frames}")
        except JobCancelled:
            pass  # checked again once the render ends

    context.check_cancelled()
    with context.atomic_output(f"{job_dir}/turntable.mp4", {".mp4"}) as temporary:
        scene.render.filepath = str(temporary)
        bpy.app.handlers.render_write.append(written)
        try:
            bpy.ops.render.render(animation=True)
        finally:
            bpy.app.handlers.render_write.remove(written)
    return ["turntable.png", "turntable.mp4"]


def export_body(context, arguments):
    spec = _spec(arguments)
    started = time.perf_counter()
    path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['blend']}", {".blend"})
    job_dir = f"jobs/{context.job_id}"
    folder = context.workspace / job_dir

    context.progress(0.02, "Opening human.blend")
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    _check_images()
    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()

    names, animations, alembic, sdf, ml = [], [], [], [], None
    formats = spec["formats"]
    share = (0.35 if spec["turntable"] else 0.95) * (0.7 if spec["mlDeformer"] else 1.0)
    for index, kind in enumerate(formats):
        context.check_cancelled()
        context.progress(0.05 + share * index / len(formats), f"Exporting {FORMATS[kind]}")
        before = {item.relative_to(folder).as_posix() for item in folder.rglob("*") if item.is_file()} if folder.is_dir() else set()
        if kind == "abc":
            alembic = _export_abc(context, scene, job_dir, 0.05 + share * index / len(formats), 0.05 + share * (index + 1) / len(formats))
            names += [item["file"] for item in alembic]
        elif kind == "blend":
            sdf = _export_sdf(context, job_dir)
            names.append(FORMATS[kind])
        else:
            with context.atomic_output(f"{job_dir}/{FORMATS[kind]}", {f".{kind}"}) as temporary:
                EXPORTERS[kind](temporary)
            names.append(FORMATS[kind])
        if kind == "glb":
            animations = _glb_animations(folder / FORMATS[kind])
        # the USD exporter copies textures beside the file: list them
        for item in sorted(folder.rglob("*")):
            relative = item.relative_to(folder).as_posix()
            if item.is_file() and relative not in before and relative not in names and not item.name.startswith("."):
                names.append(relative)
    if spec["mlDeformer"]:
        context.check_cancelled()
        after = 0.05 + share / 0.7
        ml = _export_ml_deformer(context, scene, spec, job_dir, 0.05 + share, after)
        names += [ml["fbx"], ml["abc"]]
        share = after - 0.05
    if spec["turntable"]:
        context.progress(0.05 + share, "Setting up the turntable")
        names += _turntable(context, scene, spec["turntable"], job_dir, 0.05 + share, 0.97)

    sizes = {name: (folder / name).stat().st_size for name in names}
    empty = [name for name, size in sizes.items() if size == 0]
    if empty:
        raise RuntimeError(f"Empty exports: {', '.join(empty)}")
    result = {"files": names, "sizes": sizes, "animations": animations, "alembic": alembic, "sdf": sdf, "mlDeformer": ml,
              "seconds": round(time.perf_counter() - started, 3)}
    with context.atomic_output(f"{job_dir}/export.json", {".json"}) as temporary:
        temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    context.progress(1.0, "Body exported")
    return result
