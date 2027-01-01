"""`look_body`: Cycles (or, with `engine: 'eevee'`, Eevee) looks of a 3D Humans build (infrastructure/anatomy/docs/design.md §11, contract `BodyLookSpec`).

`skin` shows body.glb with its UDIM maps (eyes from the volume nodes of layers.glb whose name has "eye", when it is given), `clay`
body.glb (else the skin of layers.glb) in one matte grey, `layers` the chosen tissues of layers.glb in their colours. One shot per
named view and per camera, `<shot id>.png`; extra passes are one Cycles sample at the pixel centre of an emission override, read
back from a float EXR: `normal` (the world normal in the anatomy frame, Y-up, (n + 1) / 2 in 8 bits), `depth` (millimetres along
the camera's view axis in 16 bits, background 65535), `curvature` (8 bits, 128 flat, from Cycles' pointiness) and `mask` (8 bits,
the tissue's index, 0 the background; `masks` is the table). The mold rig's passes: `control_depth` (8 bits, the ControlNet depth
encoding: near white, far dark over the body's own depth range with 5 % headroom, background 0) and `lines` (8 bits, white lines
on black: the occluding contour from depth jumps and the silhouette, creases from normal jumps, about 2 px, anti-aliased). A camera
with `orthoScaleMm` is orthographic and its shot carries `ortho`, the exact projection facts. `sheet.png` holds every beauty shot side by side and `look.json` the
result.

`engine: 'eevee'` renders the beauty and the passes with Eevee on the GPU for fast looks: the same views and cameras, the same
emission overrides read back from float EXRs. `curvature` needs Cycles' pointiness, so Eevee skips it; the result lists the skipped
passes in `skippedPasses` and the shots have no file for them. Cycles is the default and runs on the worker's configured device.
"""

import json
import math
import re
import time

import bpy
import numpy

from .body_common import (
    Body, bounds_of, clay_material, eye_materials, import_body, import_layers, layer_material, place_camera,
    place_view, read_exr, render_png, reset, skin_material, studio, udim_maps, write_png, MAP_FILE, VIEWS,
)


TISSUES = ("bone", "ligament", "muscle", "volume", "fat", "skin")
PASSES = ("normal", "depth", "curvature", "mask", "control_depth", "lines")
# the float renders a pass is made from (a shot renders each once)
SOURCES = {"normal": ("normal",), "depth": ("depth",), "curvature": ("curvature",), "mask": ("mask",), "control_depth": ("depth",), "lines": ("depth", "normal")}
CONTROL_HEADROOM = 0.05  # of the body's depth range, each side
LINE_DEPTH_JUMP = 0.02  # of the body's depth range: a neighbour this much nearer or farther is a contour
LINE_CREASE = 0.18  # 1 - cos of the angle between neighbouring normals (about 35 degrees)
SHADINGS = ("skin", "clay", "layers")
ENGINES = ("cycles", "eevee")
EEVEE_SKIPS = ("curvature",)  # passes Eevee cannot make
MAX_SHOTS = 64
MAX_EDGE = 4096
SHEET_COLUMNS = 6
SHEET_MAX_EDGE = 8192
DEPTH_BACKGROUND = 65535
DEPTH_MAX_MM = 65534
# pointiness is 0.5 on a flat surface; this many times its deviation fills the 8-bit range
CURVATURE_GAIN = 5.0
SHOT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or value > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _whole(value, name, low, high):
    number = _number(value, name, low, high)
    if number != int(number):
        raise ValueError(f"{name} must be a whole number")
    return int(number)


def _file(value, name):
    if not isinstance(value, str) or not FILE_NAME.match(value):
        raise ValueError(f"{name} must be a plain file name")
    return value


def _camera(value, index):
    if not isinstance(value, dict):
        raise ValueError(f"cameras[{index}] must be an object")
    camera = {"id": value.get("id")}
    if not isinstance(camera["id"], str) or not SHOT_ID.match(camera["id"]):
        raise ValueError(f"cameras[{index}].id must be a short plain name")
    camera["azimuthDeg"] = _number(value.get("azimuthDeg"), f"cameras[{index}].azimuthDeg", -3600, 3600)
    if value.get("elevationDeg") is not None:
        camera["elevationDeg"] = _number(value["elevationDeg"], f"cameras[{index}].elevationDeg", -90, 90)
    if value.get("distanceMm") is not None:
        camera["distanceMm"] = _number(value["distanceMm"], f"cameras[{index}].distanceMm", 1, 1e6)
    if value.get("fovDeg") is not None:
        camera["fovDeg"] = _number(value["fovDeg"], f"cameras[{index}].fovDeg", 5, 120)
    if value.get("orthoScaleMm") is not None:
        camera["orthoScaleMm"] = _number(value["orthoScaleMm"], f"cameras[{index}].orthoScaleMm", 1, 1e6)
    if value.get("target") is not None:
        target = value["target"]
        if not isinstance(target, list) or len(target) != 3:
            raise ValueError(f"cameras[{index}].target must be [x, y, z] in mm")
        camera["target"] = [_number(item, f"cameras[{index}].target", -1e6, 1e6) for item in target]
    return camera


def _validate(arguments):
    if not isinstance(arguments, dict) or not isinstance(arguments.get("spec"), dict):
        raise ValueError("arguments must be {spec, uploads}")
    spec, uploads = arguments["spec"], arguments.get("uploads")
    if not isinstance(uploads, str) or not FILE_NAME.match(uploads):
        raise ValueError("uploads must be a plain folder name")
    shading = spec.get("shading")
    if shading not in SHADINGS:
        raise ValueError(f"shading must be one of {', '.join(SHADINGS)}")
    clean = {"uploads": uploads, "shading": shading}
    for key in ("body", "layers", "skeleton"):
        if spec.get(key) is not None:
            clean[key] = _file(spec[key], key)
    if shading == "skin" and "body" not in clean:
        raise ValueError("skin shading needs a body file")
    if shading == "clay" and "body" not in clean and "layers" not in clean:
        raise ValueError("clay shading needs a body or a layers file")
    if shading == "layers" and "layers" not in clean:
        raise ValueError("layers shading needs a layers file")
    maps = spec.get("maps")
    if maps is not None:
        if not isinstance(maps, dict) or not isinstance(maps.get("files"), list) or len(maps["files"]) > 256:
            raise ValueError("maps must be {files, displacementScaleMm?}")
        files = [_file(name, "maps.files") for name in maps["files"]]
        for name in files:
            if not MAP_FILE.match(name):
                raise ValueError(f"{name!r} is not a map file (<map>_<tile>.png)")
        clean["maps"] = {"files": files}
        if maps.get("displacementScaleMm") is not None:
            clean["maps"]["displacementScaleMm"] = _number(maps["displacementScaleMm"], "maps.displacementScaleMm", 1e-6, 1000)
    tissues = spec.get("tissues", list(TISSUES))
    if not isinstance(tissues, list) or not tissues or any(item not in TISSUES for item in tissues) or len(set(tissues)) != len(tissues):
        raise ValueError(f"tissues must be a non-empty list from {', '.join(TISSUES)}")
    clean["tissues"] = tissues
    views = spec.get("views", [])
    if not isinstance(views, list) or any(item not in VIEWS for item in views):
        raise ValueError(f"views must be from {', '.join(VIEWS)}")
    cameras = spec.get("cameras", [])
    if not isinstance(cameras, list):
        raise ValueError("cameras must be a list")
    clean["views"] = list(views)
    clean["cameras"] = [_camera(item, index) for index, item in enumerate(cameras)]
    ids = clean["views"] + [camera["id"] for camera in clean["cameras"]]
    if not ids or len(ids) > MAX_SHOTS or len(set(ids)) != len(ids):
        raise ValueError(f"there must be 1 to {MAX_SHOTS} shots with distinct ids")
    clean["width"] = _whole(spec.get("width"), "width", 64, MAX_EDGE)
    clean["height"] = _whole(spec.get("height"), "height", 64, MAX_EDGE)
    clean["samples"] = _whole(spec.get("samples"), "samples", 1, 1024)
    passes = spec.get("passes", [])
    if not isinstance(passes, list) or any(item not in PASSES for item in passes) or len(set(passes)) != len(passes):
        raise ValueError(f"passes must be from {', '.join(PASSES)}")
    clean["passes"] = passes
    engine = spec.get("engine", "cycles")
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
    clean["engine"] = engine
    return clean


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _drop(objects):
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)


def _assign(obj, material, index):
    obj.data.materials.clear()
    obj.data.materials.append(material)
    obj.data.polygons.foreach_set("material_index", [0] * len(obj.data.polygons))
    obj.pass_index = index


def _eye_material(name, materials):
    lowered = name.lower()
    for part in ("cornea", "iris"):
        if part in lowered:
            return materials[part]
    return materials["sclera"]


def _build(spec, folder_of):
    """Imports and dresses what the shading shows; returns (the body for framing, the mask table)."""
    masks = {}
    index = {name: number + 1 for number, name in enumerate(TISSUES)}
    layers = {}
    body = None
    if spec["shading"] != "layers" and "body" in spec:
        body = import_body(folder_of(spec["body"]))
    if "layers" in spec and (spec["shading"] == "layers" or body is None or spec["shading"] == "skin"):
        layers = import_layers(folder_of(spec["layers"]))

    if spec["shading"] == "layers":
        shown = []
        for layer, objects in layers.items():
            if layer in spec["tissues"]:
                for obj in objects:
                    _assign(obj, layer_material(layer), index[layer])
                shown += objects
                masks[layer] = index[layer]
            else:
                _drop(objects)
        if not shown:
            raise ValueError("The layers file has none of the chosen tissues")
        low, high = bounds_of(shown)
        return Body(shown[0], None, {}, float(high[2] - low[2]), (low, high)), masks

    if spec["shading"] == "skin":
        maps = {}
        if "maps" in spec:
            first = folder_of(spec["maps"]["files"][0]) if spec["maps"]["files"] else None
            maps = udim_maps(first.parent, spec["maps"]["files"]) if first else {}
        _assign(body.mesh, skin_material(maps, spec.get("maps", {}).get("displacementScaleMm")), index["skin"])
        masks["skin"] = index["skin"]
        materials = eye_materials()
        for layer, objects in layers.items():
            for obj in objects:
                if layer == "volume" and "eye" in obj.name.lower():
                    _assign(obj, _eye_material(obj.name, materials), index["volume"])
                    masks["volume"] = index["volume"]
                else:
                    _drop([obj])
        return body, masks

    if body is None:
        skin = layers.pop("skin", [])
        for objects in layers.values():
            _drop(objects)
        if not skin:
            raise ValueError("The layers file has no skin")
        for obj in skin:
            _assign(obj, clay_material(), index["skin"])
        low, high = bounds_of(skin)
        return Body(skin[0], None, {}, float(high[2] - low[2]), (low, high)), {"skin": index["skin"]}
    _assign(body.mesh, clay_material(), index["skin"])
    return body, {"skin": index["skin"]}


# ---- the passes -----------------------------------------------------------------------------------------------------------------

def _emission(name, build):
    material = bpy.data.materials.get(name)
    if material is not None:
        return material
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    tree.links.new(build(tree), emission.inputs["Color"])
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _pass_material(kind):
    def normal(tree):
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        encode = tree.nodes.new("ShaderNodeVectorMath")
        encode.operation = "MULTIPLY_ADD"
        encode.inputs[1].default_value = (0.5, 0.5, 0.5)
        encode.inputs[2].default_value = (0.5, 0.5, 0.5)
        tree.links.new(geometry.outputs["Normal"], encode.inputs[0])
        return encode.outputs["Vector"]

    def depth(tree):
        return tree.nodes.new("ShaderNodeCameraData").outputs["View Distance"]

    def curvature(tree):
        return tree.nodes.new("ShaderNodeNewGeometry").outputs["Pointiness"]

    def mask(tree):
        info = tree.nodes.new("ShaderNodeObjectInfo")
        scale = tree.nodes.new("ShaderNodeMath")
        scale.operation = "DIVIDE"
        scale.inputs[1].default_value = 255.0
        tree.links.new(info.outputs["Object Index"], scale.inputs[0])
        return scale.outputs["Value"]

    return _emission(f"BodyPass.{kind}", {"normal": normal, "depth": depth, "curvature": curvature, "mask": mask}[kind])


def _use_eevee(scene):
    for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = name
            return
        except TypeError:
            continue
    raise RuntimeError("This Blender has no Eevee engine")


def _data_settings(scene, engine="cycles"):
    # one sample at each pixel's centre, nothing but the override's emission reaching the film
    scene.render.film_transparent = True
    if engine == "eevee":
        scene.eevee.taa_render_samples = 1
        scene.render.filter_size = 0.0
        settings = scene.render.image_settings
        settings.file_format = "OPEN_EXR"
        settings.color_mode = "RGBA"
        settings.color_depth = "32"
        settings.exr_codec = "ZIP"
        return
    scene.cycles.samples = 1
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01
    settings = scene.render.image_settings
    settings.file_format = "OPEN_EXR"
    settings.color_mode = "RGBA"
    settings.color_depth = "32"
    settings.exr_codec = "ZIP"


def _planar(distance, covered, width, height, fov):
    """Millimetres (float) along the camera's view axis from the distance to each pixel centre's surface, NaN off the body. An
    orthographic camera (fov 0) already reports the distance along its axis."""
    if fov:
        focal = height / 2.0 / math.tan(math.radians(fov) / 2.0)
        rows, columns = numpy.mgrid[0:height, 0:width]
        across = (columns + 0.5 - width / 2) / focal
        down = (rows + 0.5 - height / 2) / focal
        planar = distance.astype(numpy.float64) / numpy.sqrt(1.0 + across * across + down * down)
    else:
        planar = distance.astype(numpy.float64)
    valid = covered & numpy.isfinite(planar) & (planar > 0)
    return numpy.where(valid, planar * 1000.0, numpy.nan)


def _planar_mm(distance, covered, width, height, fov):
    """The planar depth as 16-bit millimetres; background 65535."""
    millimetres = _planar(distance, covered, width, height, fov)
    valid = numpy.isfinite(millimetres)
    return numpy.where(valid, numpy.clip(numpy.rint(numpy.where(valid, millimetres, 0)), 0, DEPTH_MAX_MM), DEPTH_BACKGROUND).astype(numpy.uint16)


def _control_depth(millimetres):
    """The ControlNet depth encoding, 8 bits: near white, far dark, normalised over the body's own range with headroom, background 0."""
    valid = numpy.isfinite(millimetres)
    if not valid.any():
        return numpy.zeros(millimetres.shape, dtype=numpy.uint8)
    near, far = float(millimetres[valid].min()), float(millimetres[valid].max())
    margin = max((far - near) * CONTROL_HEADROOM, 1e-3)
    near, far = near - margin, far + margin
    value = 255.0 * (far - numpy.where(valid, millimetres, far)) / (far - near)
    return numpy.where(valid, numpy.clip(numpy.rint(value), 1, 255), 0).astype(numpy.uint8)


def _lines(millimetres, normals):
    """White lines on black, 8 bits: the silhouette and the depth jumps (occluding contour) and the normal jumps (creases), made
    about 2 px wide (both pixels of an edge) and softened by a 1-2-1 blur so the line is anti-aliased."""
    covered = numpy.isfinite(millimetres)
    if not covered.any():
        return numpy.zeros(covered.shape, dtype=numpy.uint8)
    span = float(millimetres[covered].max() - millimetres[covered].min())
    threshold = max(span * LINE_DEPTH_JUMP, 1.0)
    blender = normals[..., :3].astype(numpy.float64) * 2.0 - 1.0
    blender /= numpy.maximum(numpy.linalg.norm(blender, axis=-1, keepdims=True), 1e-6)
    filled = numpy.where(covered, millimetres, 0.0)
    right_pair, below_pair = covered[:, :-1] & covered[:, 1:], covered[:-1, :] & covered[1:, :]
    edges = numpy.zeros(covered.shape, dtype=bool)
    for pair, (a, b), (da, db), (na, nb) in (
        (right_pair, (numpy.s_[:, :-1], numpy.s_[:, 1:]), (filled[:, :-1], filled[:, 1:]), (blender[:, :-1], blender[:, 1:])),
        (below_pair, (numpy.s_[:-1, :], numpy.s_[1:, :]), (filled[:-1, :], filled[1:, :]), (blender[:-1, :], blender[1:, :])),
    ):
        contour = pair & ((numpy.abs(da - db) > threshold) | ((1.0 - numpy.sum(na * nb, axis=-1)) > LINE_CREASE))
        outline = covered[a] != covered[b]
        edges[a] |= contour | outline
        edges[b] |= contour | outline
    padded = numpy.pad(edges.astype(numpy.float64), 1, mode="edge")
    soft = (padded[:-2, 1:-1] + 2 * padded[1:-1, 1:-1] + padded[2:, 1:-1]) / 4.0
    padded = numpy.pad(soft, 1, mode="edge")
    soft = (padded[1:-1, :-2] + 2 * padded[1:-1, 1:-1] + padded[1:-1, 2:]) / 4.0
    return numpy.clip(numpy.rint(soft * 255.0 * 1.6), 0, 255).astype(numpy.uint8)


def _world_normals(encoded, covered):
    """Blender world normals encoded (n + 1) / 2 -> anatomy-frame normals (x, z, -y) encoded the same way, RGBA bytes."""
    blender = encoded[..., :3].astype(numpy.float64) * 2.0 - 1.0
    normals = numpy.stack([blender[..., 0], blender[..., 2], -blender[..., 1]], axis=-1)
    length = numpy.linalg.norm(normals, axis=-1, keepdims=True)
    normals = numpy.where(length > 1e-6, normals / numpy.maximum(length, 1e-6), 0.0)
    rgba = numpy.zeros(covered.shape + (4,), dtype=numpy.uint8)
    rgba[..., :3] = numpy.rint(numpy.clip((normals + 1.0) / 2.0, 0, 1) * 255).astype(numpy.uint8)
    rgba[..., 3] = numpy.where(covered, 255, 0)
    rgba[~covered] = 0
    return rgba


def _render_beauty(scene, path, spec):
    if spec["engine"] != "eevee":
        render_png(scene, path, spec["width"], spec["height"], spec["samples"])
        return
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = spec["width"], spec["height"], 100
    render.film_transparent = False
    render.filter_size = 1.5
    scene.eevee.taa_render_samples = spec["samples"]
    bpy.context.view_layer.material_override = None
    settings = render.image_settings
    settings.file_format = "PNG"
    settings.color_mode = "RGB"
    settings.color_depth = "8"
    render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _render_source(context, scene, source, shot_id, spec, job_dir):
    """One float render of the emission override `source` as an RGBA array (rows top first)."""
    view_layer = bpy.context.view_layer
    view_layer.material_override = _pass_material(source)
    _data_settings(scene, spec["engine"])
    exr = context.resolve_output(f"{job_dir}/.{shot_id}.{source}.exr", {".exr"})
    try:
        scene.render.filepath = str(exr)
        bpy.ops.render.render(write_still=True)
        context.check_cancelled()
        return read_exr(exr, spec["width"], spec["height"])
    finally:
        exr.unlink(missing_ok=True)
        view_layer.material_override = None


def _write_pass(context, scene, kind, shot_id, camera, spec, job_dir, renders):
    """Writes `<shot id>.<kind>.png`; `renders` holds the shot's float renders so a source is rendered once."""
    width, height = spec["width"], spec["height"]
    for source in SOURCES[kind]:
        if source not in renders:
            renders[source] = _render_source(context, scene, source, shot_id, spec, job_dir)
    pixels = renders[SOURCES[kind][0]]
    covered = pixels[..., 3] >= 0.5
    name = f"{shot_id}.{kind}.png"
    with context.atomic_output(f"{job_dir}/{name}", {".png"}) as temporary:
        if kind == "control_depth":
            write_png(temporary, _control_depth(_planar(pixels[..., 0], covered, width, height, camera["fovDeg"])), 0, 8)
        elif kind == "lines":
            millimetres = _planar(pixels[..., 0], covered, width, height, camera["fovDeg"])
            write_png(temporary, _lines(millimetres, renders["normal"]), 0, 8)
        elif kind == "depth":
            write_png(temporary, _planar_mm(pixels[..., 0], covered, width, height, camera["fovDeg"]), 0, 16)
        elif kind == "normal":
            write_png(temporary, _world_normals(pixels, covered), 6, 8)
        elif kind == "curvature":
            value = 128.0 + (pixels[..., 0].astype(numpy.float64) - 0.5) * CURVATURE_GAIN * 255.0
            write_png(temporary, numpy.where(covered, numpy.clip(numpy.rint(value), 0, 255), 128).astype(numpy.uint8), 0, 8)
        else:
            write_png(temporary, numpy.where(covered, numpy.clip(numpy.rint(pixels[..., 0] * 255.0), 0, 255), 0).astype(numpy.uint8), 0, 8)
    return name


# ---- the sheet ------------------------------------------------------------------------------------------------------------------

def _read_beauty(path, width, height):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        if tuple(image.size) != (width, height):
            raise RuntimeError("A beauty shot came back at the wrong size")
        pixels = numpy.empty(width * height * image.channels, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
        rgb = pixels.reshape(height, width, image.channels)[..., :3]
    finally:
        bpy.data.images.remove(image)
    return numpy.rint(numpy.clip(rgb[::-1], 0, 1) * 255).astype(numpy.uint8)


def _sheet(context, job_dir, ids, width, height):
    """Every beauty shot side by side (at most six to a row, subsampled to keep the sheet under 8192 px wide)."""
    columns = min(len(ids), SHEET_COLUMNS)
    step = max(1, math.ceil(columns * width / SHEET_MAX_EDGE))
    tile_w, tile_h = len(range(0, width, step)), len(range(0, height, step))
    rows = math.ceil(len(ids) / columns)
    sheet = numpy.zeros((rows * tile_h, columns * tile_w, 4), dtype=numpy.uint8)
    sheet[..., 3] = 255
    for position, shot_id in enumerate(ids):
        path = context.resolve_output(f"{job_dir}/{shot_id}.png", {".png"})
        tile = _read_beauty(path, width, height)[::step, ::step]
        row, column = divmod(position, columns)
        sheet[row * tile_h:(row + 1) * tile_h, column * tile_w:(column + 1) * tile_w, :3] = tile
    with context.atomic_output(f"{job_dir}/sheet.png", {".png"}) as temporary:
        write_png(temporary, sheet, 6, 8)
    return "sheet.png"


# ---- the tool -------------------------------------------------------------------------------------------------------------------

def look_body(context, arguments):
    started = time.monotonic()
    spec = _validate(arguments)
    uploads = spec["uploads"]

    def folder_of(name):
        return context.resolve_input(f"uploads/{uploads}/{name}", {".glb", ".png"})

    skeleton = None
    if "skeleton" in spec:
        skeleton = json.loads(context.resolve_input(f"uploads/{uploads}/{spec['skeleton']}", {".json"}).read_text(encoding="utf-8"))
    job_dir = f"jobs/{context.job_id}"

    context.progress(0.02, "Loading the build")
    scene = reset()
    if spec["engine"] == "eevee":
        _use_eevee(scene)
    body, masks = _build(spec, folder_of)
    studio(scene, body.height_m)
    scene.render.resolution_x = spec["width"]
    scene.render.resolution_y = spec["height"]

    shots = [(view, view, None) for view in spec["views"]] + [(camera["id"], None, camera) for camera in spec["cameras"]]
    results = []
    names = []
    for index, (shot_id, view, camera) in enumerate(shots):
        context.check_cancelled()
        context.progress(0.05 + 0.85 * index / len(shots), f"Rendering {shot_id}")
        record = place_view(scene, view, body, skeleton) if view else place_camera(scene, camera, body)
        with context.atomic_output(f"{job_dir}/{shot_id}.png", {".png"}) as temporary:
            _render_beauty(scene, temporary, spec)
        names.append(f"{shot_id}.png")
        passes = {}
        renders = {}
        for kind in spec["passes"]:
            if spec["engine"] == "eevee" and kind in EEVEE_SKIPS:
                continue
            passes[kind] = _write_pass(context, scene, kind, shot_id, record, spec, job_dir, renders)
            names.append(passes[kind])
        ortho = record.pop("ortho", None)
        results.append({"id": shot_id, "png": f"{shot_id}.png", "passes": passes, "camera": record, **({"ortho": ortho} if ortho else {})})

    context.progress(0.92, "Composing the sheet")
    names.append(_sheet(context, job_dir, [shot[0] for shot in shots], spec["width"], spec["height"]))
    skipped = [kind for kind in spec["passes"] if spec["engine"] == "eevee" and kind in EEVEE_SKIPS]
    result = {"shots": results, "sheet": "sheet.png", "masks": masks, "engine": spec["engine"], "skippedPasses": skipped, "seconds": round(time.monotonic() - started, 2)}
    with context.atomic_output(f"{job_dir}/look.json", {".json"}) as temporary:
        temporary.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    names.append("look.json")
    context.progress(1.0, "Looks rendered")
    files = []
    for name in names:
        mime = "application/json" if name.endswith(".json") else "image/png"
        files.append({"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size})
    return {**result, "files": files}
