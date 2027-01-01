"""`bake_body_maps`: the high-resolution skin baked onto the canonical body, per UDIM tile (infrastructure/anatomy/docs/design.md §10-§11).

`spec.body` is body.glb (the canonical mesh, UVs spanning UDIM tiles as u + tile - 1001), `spec.high` a GLB whose node named
`skin`, else its largest mesh, is the high-resolution surface in the same frame: any topology (the engine's detailed surface, up to
`MAX_HIGH_FACES`, about 2M faces), nothing about it is assumed beyond that frame. The dense mesh is only in the ray scene for the bakes
that need it (the canonical surface's own position and normal are baked with it hidden), and a bake no ray of which reached it is refused. Both are baked in the bind pose (the armature's
deformation is dropped) in Cycles, selected to active, rays reaching `spec.cageMm` out of and into the canonical surface.

One image per map and tile, written `<map>_<tile>.png`: normal (8-bit RGB tangent space, +Y up), displacement (16-bit gray, 32768 the
canonical surface, the signed distance along the canonical normal, `displacementScaleMm` per 32767), ao, curvature (128 flat),
cavity (255 flat, darker where the surface is concave) and thickness (8-bit gray). Each tile is baked into its own image with the
body's UVs moved into 0..1 (the other tiles' UVs parked far outside), so no tiled image's pixels have to be read back. The rays of
displacement are three position/normal bakes (the canonical surface's position and normal, the high surface's position, the last
shifted by a constant so a ray that missed reads as zero); the same hit mask marks `missedTexels` for every map, and those texels,
and a margin round every island, are filled from their neighbours so no hole shows.

`spec.base` (the texture stage's procedural maps, the same names) is merged in: normal by reoriented normal mapping (the
procedural detail on the baked normal), displacement summed in millimetres and re-encoded at the larger scale, every other base map
the bake did not make copied through unchanged. Maps only the bake made are written as baked.

CPU Cycles, seed 0, no denoiser, no host state beyond the job directory.
"""

import json
import math
import re
import time

import bpy
import numpy

from .body_common import import_body, import_glb, reset
from .surface_stage import (
    AO_SHARE, FILE_NAME, MAX_SIZE, NORMAL_SAMPLES, THICKNESS_SHARE,
    _common, _curvature_material, _emission_material, _number, _pixels, _png, _set_material, _settings, _thickness_material, _whole, _world,
)


MAPS = ("normal", "displacement", "ao", "curvature", "cavity", "thickness")
MAP_FILE = re.compile(r"^(albedo|normal|roughness|subsurface|displacement|ao|curvature|cavity|thickness)_(\d{4})\.png$")
SIXTEEN_BIT = {"displacement"}
MAX_HIGH_FACES = 8_000_000  # the ray scene's memory: about 2M faces is the working size, this is the refusal
BAKE_MARGIN = 16
FILL_LIMIT = 512
AO_SAMPLES = 32
# Position and normal are baked as emission colours: positions are shifted by this many metres so a texel no ray reached (0) is
# told from one it did (above half of it), normals are packed to 0..1. A body must lie within ~3 m of the origin.
OFFSET = 4.0
EXTENT = 3.0
# How much a concavity darkens the cavity map: curvature 0.5 is flat, `CAVITY_GAIN` times the shortfall is subtracted from white.
CAVITY_GAIN = 4.0
FLAT = {"normal": (0.5, 0.5, 1.0), "ao": 1.0, "curvature": 0.5, "cavity": 1.0, "thickness": 1.0}


# ---- validation -----------------------------------------------------------------------------------------------------------------

def _validate(arguments):
    spec, uploads = _common(arguments)
    body, high = spec.get("body"), spec.get("high")
    for name, value in (("spec.body", body), ("spec.high", high)):
        if not isinstance(value, str) or not FILE_NAME.match(value) or not value.lower().endswith(".glb"):
            raise ValueError(f"{name} must name an uploaded .glb file")
    if body == high:
        raise ValueError("spec.body and spec.high must be different files")
    maps = spec.get("maps")
    if not isinstance(maps, list) or not maps or any(item not in MAPS for item in maps) or len(set(maps)) != len(maps):
        raise ValueError(f"spec.maps must name some of {', '.join(MAPS)}, each once")
    base, base_scale = {}, None
    given = spec.get("base")
    if given is not None:
        files = given.get("files") if isinstance(given, dict) else None
        if not isinstance(files, list) or len(files) > 256:
            raise ValueError("spec.base.files must be a list of map files")
        for name in files:
            match = MAP_FILE.match(name) if isinstance(name, str) else None
            if not match:
                raise ValueError(f"spec.base.files names '<map>_<tile>.png' files, not {name!r}")
            key = (match.group(1), int(match.group(2)))
            if key in base:
                raise ValueError(f"spec.base.files names {name} twice")
            base[key] = name
        if given.get("displacementScaleMm") is not None:
            base_scale = _number(given["displacementScaleMm"], "spec.base.displacementScaleMm", 1e-6, 1e6)
        if any(key[0] == "displacement" for key in base) and base_scale is None:
            raise ValueError("spec.base holds displacement maps: spec.base.displacementScaleMm is needed")
    return {
        "uploads": uploads, "body": body, "high": high, "maps": list(maps), "base": base, "baseScale": base_scale,
        "size": _whole(spec.get("size"), "spec.size", 16, MAX_SIZE),
        "cage": _number(spec.get("cageMm"), "spec.cageMm", 0.01, 1000) / 1000.0,
    }


# ---- the scene ------------------------------------------------------------------------------------------------------------------

def _world_points(obj):
    co = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float32)
    obj.data.vertices.foreach_get("co", co)
    matrix = numpy.array(obj.matrix_world, dtype=numpy.float64)
    return co.reshape(-1, 3).astype(numpy.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def _pick_high(added):
    meshes = [obj for obj in added if obj.type == "MESH"]
    if not meshes:
        raise ValueError("spec.high holds no mesh")
    named = [obj for obj in meshes if obj.name.split(".")[0] == "skin"]
    return max(named or meshes, key=lambda obj: len(obj.data.polygons))


def _bind_pose(low, armature):
    """The canonical mesh as it is bound: no armature modifier, the armature at rest, shape keys off."""
    for modifier in list(low.modifiers):
        if modifier.type == "ARMATURE":
            low.modifiers.remove(modifier)
    if armature is not None and armature.type == "ARMATURE":
        armature.data.pose_position = "REST"
    if low.data.shape_keys:
        for block in low.data.shape_keys.key_blocks:
            block.value = 0.0
    low.data.shade_smooth()


def _uv_tiles(low):
    """The body's UVs (loops, 2) and each loop's UDIM tile (by its polygon's centre)."""
    mesh = low.data
    layer = mesh.uv_layers.active
    if layer is None:
        raise ValueError("spec.body has no UVs")
    uv = numpy.empty(len(mesh.loops) * 2, dtype=numpy.float32)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    starts = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    totals = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    centre = numpy.add.reduceat(uv, starts, axis=0) / totals[:, None]
    column = numpy.floor(centre[:, 0]).astype(numpy.int32)
    row = numpy.floor(centre[:, 1]).astype(numpy.int32)
    if column.min() < 0 or column.max() > 9 or row.min() < 0:
        raise ValueError("The body's UVs lie outside the UDIM range (u in 0..10, v from 0)")
    tile_of_polygon = 1001 + column + 10 * row
    return uv, numpy.repeat(tile_of_polygon, totals)


# ---- the bakes ------------------------------------------------------------------------------------------------------------------

def _offset_position(tree):
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    shift = tree.nodes.new("ShaderNodeVectorMath")
    shift.operation = "ADD"
    shift.inputs[1].default_value = (OFFSET, OFFSET, OFFSET)
    tree.links.new(geometry.outputs["Position"], shift.inputs[0])
    return shift.outputs["Vector"]


def _packed_normal(tree):
    geometry = tree.nodes.new("ShaderNodeNewGeometry")
    pack = tree.nodes.new("ShaderNodeVectorMath")
    pack.operation = "MULTIPLY_ADD"
    pack.inputs[1].default_value = (0.5, 0.5, 0.5)
    pack.inputs[2].default_value = (0.5, 0.5, 0.5)
    tree.links.new(geometry.outputs["Normal"], pack.inputs[0])
    return pack.outputs["Vector"]


def _flat(tree):
    return tree.nodes.new("ShaderNodeRGB").outputs["Color"]


class _Baker:
    """One body, one high skin, one size: bakes a pass of one UDIM tile at a time."""

    def __init__(self, low, high, size, cage, height):
        self.low, self.high, self.size, self.cage = low, high, size, cage
        self.scene = bpy.context.scene
        self.uv, self.loop_tile = _uv_tiles(low)
        self.tiles = sorted(set(int(tile) for tile in self.loop_tile))
        _settings(self.scene)
        _world(self.scene, AO_SHARE * height)
        self.materials = {
            "curvature": _curvature_material(),
            "thickness": _thickness_material(THICKNESS_SHARE * height, AO_SAMPLES),
            "position": _emission_material("BodyHighPosition", _offset_position),
        }

    def use_tile(self, tile):
        """The body's UVs of `tile` moved into 0..1, every other tile's parked far outside it."""
        shifted = self.uv.copy()
        inside = self.loop_tile == tile
        index = tile - 1001
        shifted[inside] -= (index % 10, index // 10)
        shifted[~inside] += 1000.0
        self.low.data.uv_layers.active.data.foreach_set("uv", shifted.reshape(-1))
        self.low.data.update()

    def restore_uv(self):
        self.low.data.uv_layers.active.data.foreach_set("uv", self.uv.reshape(-1))
        self.low.data.update()

    def bake(self, kind, high_material=None, low_build=None, samples=1, margin=0):
        """The pass as float pixels (size, size, 4), the image's top row first. `low_build` bakes the canonical surface's own emission."""
        image = bpy.data.images.new("BodyBake", self.size, self.size, alpha=False, float_buffer=True)
        image.colorspace_settings.name = "Non-Color"
        material = _emission_material("BodyLow", low_build or _flat)
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        for other in material.node_tree.nodes:
            other.select = other == node
        material.node_tree.nodes.active = node
        _set_material(self.low, material)
        if high_material is not None:
            _set_material(self.high, high_material)
        own = low_build is not None
        bpy.ops.object.select_all(action="DESELECT")
        self.low.select_set(True)
        if not own:
            self.high.select_set(True)
        bpy.context.view_layer.objects.active = self.low
        self.scene.cycles.samples = samples
        # the canonical surface's own bakes need no rays at the high surface: leave its (dense) faces out of the scene
        self.high.hide_render = own
        bake = self.scene.render.bake
        bake.target = "IMAGE_TEXTURES"
        extra = {"normal_space": "TANGENT"} if kind == "NORMAL" else {}
        bpy.ops.object.bake(
            type=kind, use_selected_to_active=not own, cage_extrusion=self.cage, max_ray_distance=2.0 * self.cage,
            margin=margin, margin_type="EXTEND", use_clear=True, **extra,
        )
        pixels = numpy.array(_pixels(image))
        bpy.data.images.remove(image)
        bpy.data.materials.remove(material)
        return pixels

    def rays(self):
        """Where the canonical surface is, where a ray found the high one, and how far that is along the canonical normal (mm)."""
        position = self.bake("EMIT", low_build=_offset_position)
        normal = self.bake("EMIT", low_build=_packed_normal)
        reached = self.bake("EMIT", high_material=self.materials["position"])
        covered = position[..., 0] > OFFSET / 2
        hit = covered & (reached[..., 0] > OFFSET / 2)
        axis = normal[..., :3] * 2.0 - 1.0
        distance = ((reached[..., :3] - position[..., :3]) * axis).sum(axis=-1) * 1000.0
        distance = numpy.where(hit, distance, 0.0).astype(numpy.float32)
        return {"valid": hit, "missed": covered & ~hit, "distance": distance}

    def curvature(self):
        return self.bake("EMIT", high_material=self.materials["curvature"])[..., :1]

    def ao(self):
        return self.bake("AO", samples=AO_SAMPLES)[..., :1]

    def thickness(self):
        return self.bake("EMIT", high_material=self.materials["thickness"])[..., :1]

    def normal(self):
        return self.bake("NORMAL", samples=NORMAL_SAMPLES)[..., :3]


def _fill(values, valid, must, fallback):
    """`values` (h, w, c) with the texels outside `valid` filled from their valid neighbours: a margin round every island, and every
    texel of `must` (the ones a ray missed) however far the neighbours are. What nothing reaches is `fallback`."""
    values = numpy.array(values, dtype=numpy.float32)
    valid = numpy.array(valid, dtype=bool)
    must = numpy.asarray(must, dtype=bool)
    height, width, channels = values.shape
    values[~valid] = 0.0
    weight = numpy.zeros((height + 2, width + 2), dtype=numpy.float32)
    padded = numpy.zeros((height + 2, width + 2, channels), dtype=numpy.float32)
    weight[1:-1, 1:-1] = valid
    padded[1:-1, 1:-1] = values
    for step in range(FILL_LIMIT):
        if valid.all():
            break
        if step < BAKE_MARGIN:
            y0, y1, x0, x1 = 0, height, 0, width
            candidate = ~valid
        else:
            remaining = must & ~valid
            if not remaining.any():
                break
            rows, cols = numpy.nonzero(remaining)
            y0, y1 = int(rows.min()), int(rows.max()) + 1
            x0, x1 = int(cols.min()), int(cols.max()) + 1
            candidate = remaining[y0:y1, x0:x1]
        sub_h, sub_w = y1 - y0, x1 - x0
        total = numpy.zeros((sub_h, sub_w), dtype=numpy.float32)
        accumulated = numpy.zeros((sub_h, sub_w, channels), dtype=numpy.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    ry, rx = 1 + y0 + dy, 1 + x0 + dx
                    total += weight[ry:ry + sub_h, rx:rx + sub_w]
                    accumulated += padded[ry:ry + sub_h, rx:rx + sub_w]
        fresh = candidate & (total > 0)
        if not fresh.any():
            break
        filled_vals = accumulated[fresh] / total[fresh][:, None]
        values[y0:y1, x0:x1][fresh] = filled_vals
        valid[y0:y1, x0:x1] |= fresh
        weight[1 + y0:1 + y1, 1 + x0:1 + x1][fresh] = 1.0
        padded[1 + y0:1 + y1, 1 + x0:1 + x1][fresh] = filled_vals
    values[~valid] = numpy.array(fallback, dtype=numpy.float32).reshape(1, -1)
    return values


def _byte(values):
    return numpy.rint(numpy.clip(numpy.nan_to_num(values, nan=0.0), 0.0, 1.0) * 255.0).astype(numpy.uint8)


# ---- the merge ------------------------------------------------------------------------------------------------------------------

def _load_base(context, uploads, name, size):
    path = context.resolve_input(f"uploads/{uploads}/{name}", {".png"})
    image = bpy.data.images.load(str(path))
    try:
        image.colorspace_settings.name = "Non-Color"
        pixels = numpy.array(_pixels(image))
    finally:
        bpy.data.images.remove(image)
    if pixels.shape[0] != size or pixels.shape[1] != size:
        rows = (numpy.arange(size) * (pixels.shape[0] / size)).astype(int)
        columns = (numpy.arange(size) * (pixels.shape[1] / size)).astype(int)
        pixels = pixels[rows][:, columns]
    return pixels


def _reorient(baked, detail):
    """Reoriented normal mapping: the procedural `detail` normal (0..1 encoded) laid on the `baked` one."""
    t = baked * numpy.array([2.0, 2.0, 2.0], dtype=numpy.float32) + numpy.array([-1.0, -1.0, 0.0], dtype=numpy.float32)
    u = detail * numpy.array([-2.0, -2.0, 2.0], dtype=numpy.float32) + numpy.array([1.0, 1.0, -1.0], dtype=numpy.float32)
    dot = (t * u).sum(axis=-1, keepdims=True)
    r = t * dot / numpy.maximum(t[..., 2:3], 1e-4) - u
    r = r / numpy.maximum(numpy.linalg.norm(r, axis=-1, keepdims=True), 1e-8)
    return numpy.clip(r * 0.5 + 0.5, 0.0, 1.0)


def _scale_for(maximum):
    """The displacement scale for a largest |distance|: rounded up to a tenth of a millimetre, never below one."""
    return max(0.1, math.ceil(float(maximum) * 10.0 - 1e-6) / 10.0)


def _encode_displacement(millimetres, scale):
    return numpy.clip(32768 + numpy.rint(millimetres / scale * 32767.0), 0, 65535)


# ---- the tool -------------------------------------------------------------------------------------------------------------------

def bake_body_maps(context, arguments):
    spec = _validate(arguments)
    body_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['body']}", {".glb"})
    high_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['high']}", {".glb"})
    job_dir = f"jobs/{context.job_id}"
    started = time.perf_counter()
    size, wanted, base = spec["size"], spec["maps"], spec["base"]

    context.progress(0.02, "Loading the body and its high skin")
    reset()
    body = import_body(body_path)
    low, armature = body.mesh, body.armature
    before = set(bpy.context.scene.objects)
    import_glb(high_path)
    added = [obj for obj in bpy.context.scene.objects if obj not in before]
    high = _pick_high(added)
    if len(high.data.polygons) > MAX_HIGH_FACES:
        raise ValueError(f"spec.high has {len(high.data.polygons)} faces: more than {MAX_HIGH_FACES} cannot be ray-cast")
    for obj in added:
        if obj.type == "MESH" and obj is not high:
            bpy.data.objects.remove(obj, do_unlink=True)
    for obj in bpy.context.scene.objects:
        if obj is not low and obj is not high:
            obj.hide_render = True
            obj.hide_viewport = True
    low.hide_render = low.hide_viewport = False
    high.hide_render = high.hide_viewport = False
    _bind_pose(low, armature)
    high.data.shade_smooth()
    bpy.context.view_layer.update()
    for name, obj in (("spec.body", low), ("spec.high", high)):
        if numpy.abs(_world_points(obj)).max() > EXTENT:
            raise ValueError(f"{name} lies more than {EXTENT:.0f} m from the origin: it is not in the canonical frame at scale")
    lows, highs = _world_points(low), _world_points(high)
    margin = spec["cage"]
    if (highs.min(axis=0) > lows.max(axis=0) + margin).any() or (highs.max(axis=0) < lows.min(axis=0) - margin).any():
        raise ValueError("spec.high does not overlap spec.body: it is not in the body's frame")
    heights = lows[:, 2]
    height = float(body.height_m) if getattr(body, "height_m", 0) and body.height_m > 0 else float(heights.max() - heights.min())

    baker = _Baker(low, high, size, spec["cage"], height)
    tiles = baker.tiles
    maps = {kind: {} for kind in wanted}
    distances = {}
    missed = 0
    try:
        context.progress(0.06, "Casting the rays")
        rays = {}
        hits = 0
        for tile in tiles:
            baker.use_tile(tile)
            rays[tile] = baker.rays()
            missed += int(rays[tile]["missed"].sum())
            hits += int(rays[tile]["valid"].sum())
            context.check_cancelled()
        if hits == 0:
            raise ValueError("No ray reached spec.high: it is not in the body's frame or spec.cageMm is too small")
        curvature_filled = {}
        for index, kind in enumerate(wanted):
            context.progress(0.12 + 0.7 * index / len(wanted), f"Baking {kind}")
            for tile in tiles:
                baker.use_tile(tile)
                valid, must = rays[tile]["valid"], rays[tile]["missed"]
                if kind == "displacement":
                    filled = _fill(rays[tile]["distance"][..., None], valid, must, (0.0,))
                    distances[tile] = filled[..., 0]
                    continue
                if kind in ("curvature", "cavity"):
                    if tile not in curvature_filled:
                        curvature_filled[tile] = _fill(baker.curvature(), valid, must, FLAT["curvature"])
                    filled = curvature_filled[tile]
                else:
                    pixels = {"normal": baker.normal, "ao": baker.ao, "thickness": baker.thickness}[kind]()
                    filled = _fill(pixels, valid, must, FLAT[kind])
                if kind == "cavity":
                    filled = 1.0 - CAVITY_GAIN * numpy.maximum(0.5 - filled, 0.0)
                maps[kind][tile] = _byte(filled[..., 0] if kind != "normal" else filled)
            context.check_cancelled()
    finally:
        baker.restore_uv()

    context.progress(0.85, "Merging the procedural maps")
    scale = spec["baseScale"] or 0.0
    if "normal" in wanted:
        for tile in tiles:
            if ("normal", tile) in base:
                detail = _load_base(context, spec["uploads"], base[("normal", tile)], size)[..., :3]
                merged = _reorient(maps["normal"][tile].astype(numpy.float32) / 255.0, detail.astype(numpy.float32))
                maps["normal"][tile] = _byte(merged)
    if "displacement" in wanted:
        total = {}
        for tile in tiles:
            total[tile] = distances[tile]
            if ("displacement", tile) in base:
                raw = numpy.rint(_load_base(context, spec["uploads"], base[("displacement", tile)], size)[..., 0] * 65535.0)
                total[tile] = total[tile] + (raw - 32768.0) / 32767.0 * spec["baseScale"]
        for key in base:
            if key[0] == "displacement" and key[1] not in total:
                raw = numpy.rint(_load_base(context, spec["uploads"], base[key], size)[..., 0] * 65535.0)
                total[key[1]] = (raw - 32768.0) / 32767.0 * spec["baseScale"]
        reach = max(float(numpy.abs(values).max()) for values in total.values())
        scale = _scale_for(max(reach, spec["baseScale"] or 0.0, max(float(numpy.abs(distances[tile]).max()) for tile in tiles)))
        for tile, values in total.items():
            maps["displacement"][tile] = _encode_displacement(values, scale).astype(numpy.uint16)

    context.progress(0.92, "Writing the maps")
    written = []

    def write(name, pixels, color_type, bit_depth):
        with context.atomic_output(f"{job_dir}/{name}", {".png"}) as temporary:
            _png(temporary, pixels, color_type, bit_depth)
        written.append(name)

    for kind in wanted:
        for tile in sorted(maps[kind]):
            pixels = maps[kind][tile]
            write(f"{kind}_{tile}.png", pixels, 2 if kind == "normal" else 0, 16 if kind in SIXTEEN_BIT else 8)
    for (kind, tile), name in sorted(base.items(), key=lambda item: (item[0][1], item[0][0])):
        if kind in maps and tile in maps[kind]:
            continue
        data = context.resolve_input(f"uploads/{spec['uploads']}/{name}", {".png"}).read_bytes()
        with context.atomic_output(f"{job_dir}/{name}", {".png"}) as temporary:
            temporary.write_bytes(data)
        written.append(name)

    result = {
        "tiles": sorted(set(tiles) | {key[1] for key in base}), "files": written, "displacementScaleMm": float(scale),
        "missedTexels": missed, "seconds": round(time.perf_counter() - started, 3),
    }
    report = {**result, "schema": "aistudio.bake-body-maps/1", "size": size, "cageMm": spec["cage"] * 1000.0, "maps": wanted, "merged": sorted(base_name for base_name in base.values())}
    with context.atomic_output(f"{job_dir}/report.json", {".json"}) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    context.progress(1.0, "Body maps baked")
    return result
