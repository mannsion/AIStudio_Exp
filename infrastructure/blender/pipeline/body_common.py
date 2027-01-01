"""Shared helpers of the body tools (3D Humans, infrastructure/anatomy/docs/design.md §10 and §11).

A body is `body.glb` (one skinned mesh in metres, Y-up, one primitive per UDIM tile with material `skin.<tile>`, TEXCOORD_0 =
u + tile - 1001, scene extras `aistudioBody`) and `layers.glb` (one node per part, `extras.layer`); Blender's glTF importer turns
them into Z-up objects with the extras as custom properties. Lengths here are metres in Blender's world; the anatomy worker's
frame (millimetres, Y-up, +Z the person's front, +X their left) is what cameras, joints and the look result are given in:
`to_blender` and `from_blender` convert as the importer does, (x, y, z) -> (x, -z, y).

`reset` gives the empty scene every tool starts from (Cycles on the CPU, OpenImageDenoise, AgX). `import_body` and `import_layers`
load the two files, `udim_maps` loads the texture maps as tiled images and `skin_material`, `layer_material`, `clay_material`
and `eye_materials` are the looks. `studio` adds a soft rig that follows the camera; `place_view` (a named view of the anatomy
look, ported from anatomy/plan/look.py: whole-body views fit the body's bounds with a 28 degree lens, close-ups are framed from the
skeleton's joints, else from the bounds by body proportion) and `place_camera` (an azimuth/elevation orbit) point it. `render_png`
draws the beauty; `write_png`, `read_exr` and `bounds_of` serve the data passes.
"""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import struct
import zlib

import bpy
import numpy
from mathutils import Matrix, Vector


LAYERS = ("bone", "ligament", "muscle", "volume", "fat", "skin")
# the look palette of anatomy/plan/look.py (sRGB), roughness and subsurface weight by layer
LAYER_COLORS = {
    "bone": (0.91, 0.87, 0.76), "ligament": (0.78, 0.80, 0.84), "muscle": (0.62, 0.12, 0.11), "volume": (0.82, 0.50, 0.52),
    "fat": (0.95, 0.80, 0.36), "skin": (0.86, 0.67, 0.52),
}
LAYER_ROUGHNESS = {"bone": 0.45, "ligament": 0.40, "muscle": 0.32, "volume": 0.50, "fat": 0.38, "skin": 0.50}
LAYER_SUBSURFACE = {"bone": 0.0, "ligament": 0.0, "muscle": 0.0, "volume": 0.25, "fat": 0.35, "skin": 0.6}
MAP_FILE = re.compile(r"^([a-z]+)_(\d{4})\.png$")
SRGB_MAPS = ("albedo", "subsurface")
VIEWS = (
    "front", "back", "left", "right", "front_left", "front_right", "back_left", "back_right",
    "face", "face_left", "face_right", "torso", "breasts", "hips", "buttocks", "pelvis", "hands", "feet",
)
AZIMUTH = {"front": 0.0, "back": 180.0, "left": 90.0, "right": 270.0, "front_left": 45.0, "front_right": -45.0, "back_left": 135.0, "back_right": 225.0}
FOV = 28.0  # vertical, a 50 mm look
FIT = 1.12  # margin of a whole-body fit
SENSOR_MM = 24.0
CLAY_GRAY = 0.6
# skin as three scattering layers (anatomy docs/design.md §9): (thickness in mm that counts toward the scatter, the share of red,
# green and blue light that still travels through it). Epidermis: melanin takes the blue; dermis: haemoglobin takes green and blue;
# hypodermis: carotene takes the blue. The hypodermis is optically dense, so only its first millimetre counts.
SKIN_LAYERS = {
    "epidermis": (0.15, (1.0, 0.80, 0.50)),
    "dermis": (1.5, (1.0, 0.35, 0.20)),
    "hypodermis": (1.0, (1.0, 0.80, 0.25)),
}
# the skin's roughness at the micro scale: Voronoi cells (furrows between them) and fine noise, peak to peak in mm, added to the baked
# displacement; the cells are about 0.4 mm and the noise 0.1 mm across
SKIN_MICRO_MM = 0.04
SKIN_CELLS_PER_M = 2500.0
SKIN_NOISE_PER_M = 9000.0
SKIN_TONE = (0.80, 0.55, 0.43)
SKIN_ROUGHNESS = 0.45
SKIN_BUMP = "Skin Bump"
RIG_NAME = "StudioRig"


@dataclass
class Body:
    mesh: bpy.types.Object
    armature: bpy.types.Object | None
    extras: dict
    height_m: float
    bounds: tuple[Vector, Vector]


def skin_scattering():
    """The Random Walk Skin radius and scale from the three layers: per channel the sum of thickness x transmitted share, the red
    one the scale (metres) and the Radius input the channels over red (red > green > blue)."""
    reach = [sum(thick * share[channel] for thick, share in SKIN_LAYERS.values()) for channel in range(3)]
    return tuple(r / reach[0] for r in reach), reach[0] / 1000.0


SKIN_RADIUS, SKIN_SCALE = skin_scattering()


# ---- frames ---------------------------------------------------------------------------------------------------------------------

def to_blender(point_mm_yup):
    """An anatomy point (millimetres, Y-up) as Blender world metres (Z-up), as the glTF importer converts."""
    return Vector((point_mm_yup[0], -point_mm_yup[2], point_mm_yup[1])) / 1000.0


def from_blender(vector):
    """A Blender world point (metres, Z-up) as an anatomy point [x, y, z] in millimetres."""
    return [float(vector[0]) * 1000.0, float(vector[2]) * 1000.0, -float(vector[1]) * 1000.0]


def srgb_to_linear(color):
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color[:3])


# ---- scene and import -----------------------------------------------------------------------------------------------------------

def configure_cycles_device(scene):
    """Configure Cycles to use OPTIX/CUDA GPU when available (unless BLENDER_DEVICE=cpu), else CPU."""
    scene.render.engine = "CYCLES"
    wanted = (os.environ.get("BLENDER_DEVICE") or os.environ.get("BLENDER_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES") or "auto").strip()
    if wanted and wanted.lower() not in ("cpu", "void"):
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_found = False
                for dev in prefs.devices:
                    if dev.type in ("OPTIX", "CUDA"):
                        dev.use = True
                        gpu_found = True
                    else:
                        dev.use = False
                if gpu_found:
                    scene.cycles.device = "GPU"
                    return
            except Exception:
                continue
    scene.cycles.device = "CPU"


def reset():
    """An empty factory scene in metres with Cycles on the configured device, OpenImageDenoise and the AgX view transform."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"
    configure_cycles_device(scene)
    scene.cycles.seed = 0
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1
    scene.render.pixel_aspect_y = 1
    scene.render.use_freestyle = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    return scene


def _plain(value):
    # custom properties come back as ID property groups and arrays; JSON wants dicts and lists
    if hasattr(value, "to_dict"):
        return {key: _plain(item) for key, item in value.to_dict().items()}
    if hasattr(value, "to_list"):
        return [_plain(item) for item in value.to_list()]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def import_glb(path):
    """Imports a GLB into the current scene and returns the objects it made. The importer's bone shapes (a unit icosphere it adds
    to draw an armature's bones with) are removed: they are no part of the body and would size its box, its renders and its
    exports."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    made = [obj for obj in bpy.data.objects if obj not in before]
    shapes = {bone.custom_shape for obj in made if obj.type == "ARMATURE" for bone in obj.pose.bones if bone.custom_shape is not None}
    kept = [obj for obj in made if obj not in shapes]
    for shape in shapes:
        bpy.data.objects.remove(shape, do_unlink=True)
    bpy.context.view_layer.update()
    return kept


def bounds_of(objects):
    """The world box (min, max) of the meshes among `objects`, as they are evaluated, in metres."""
    graph = bpy.context.evaluated_depsgraph_get()
    low = Vector((math.inf,) * 3)
    high = Vector((-math.inf,) * 3)
    found = False
    for obj in objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(graph)
        for corner in evaluated.bound_box:
            point = evaluated.matrix_world @ Vector(corner)
            low = Vector((min(low[i], point[i]) for i in range(3)))
            high = Vector((max(high[i], point[i]) for i in range(3)))
            found = True
    if not found:
        raise ValueError("There is no mesh to measure")
    return low, high


def import_body(path):
    """Loads body.glb: its skinned mesh (the largest), its armature, the scene extras and the box in metres."""
    objects = import_glb(path)
    meshes = [obj for obj in objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("The body file has no mesh")
    mesh = max(meshes, key=lambda obj: len(obj.data.vertices))
    armature = next((obj for obj in objects if obj.type == "ARMATURE"), None)
    if armature is not None:
        armature.data.pose_position = "REST"
        bpy.context.view_layer.update()
    scene = bpy.context.scene
    extras = {key: _plain(scene[key]) for key in scene.keys() if not key.startswith("_")}
    bounds = bounds_of(meshes)
    height = bounds[1][2] - bounds[0][2]
    if not height > 0:
        raise ValueError("The body has no height")
    return Body(mesh, armature, extras, float(height), bounds)


def import_layers(path):
    """Loads layers.glb: its mesh objects by `extras.layer` (bone, ligament, muscle, volume, fat, skin)."""
    layers = {}
    for obj in import_glb(path):
        if obj.type != "MESH":
            continue
        layer = obj.get("layer")
        if layer not in LAYERS:
            raise ValueError(f"Node {obj.name!r} has no layer ({', '.join(LAYERS)})")
        layers.setdefault(layer, []).append(obj)
    if not layers:
        raise ValueError("The layers file has no mesh")
    return layers


# ---- maps -----------------------------------------------------------------------------------------------------------------------

def udim_maps(folder, files):
    """One tiled image per map from `<map>_<tile>.png` files of `folder`: albedo and subsurface sRGB, the rest Non-Color."""
    folder = Path(folder)
    first = {}
    for name in files:
        match = MAP_FILE.match(name)
        if not match:
            raise ValueError(f"{name!r} is not a map file (<map>_<tile>.png)")
        if not (folder / name).is_file():
            raise ValueError(f"Map file does not exist: {name}")
        first.setdefault(match.group(1), name)
    maps = {}
    for kind, name in first.items():
        image = bpy.data.images.load(str(folder / name), check_existing=False)
        image.source = "TILED"
        image.filepath = str(folder / f"{kind}_<UDIM>.png")
        image.name = kind
        image.alpha_mode = "CHANNEL_PACKED"
        image.colorspace_settings.name = "sRGB" if kind in SRGB_MAPS else "Non-Color"
        maps[kind] = image
    return maps


# ---- materials ------------------------------------------------------------------------------------------------------------------

def _material(name):
    material = bpy.data.materials.get(name)
    if material is not None:
        return material, False
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    return material, True


def _bsdf(material):
    return material.node_tree.nodes.get("Principled BSDF")


def _texture(tree, image, y):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.interpolation = "Linear"
    node.location = (-700, y)
    return node


def set_node_input(modifier, name, value):
    """A Geometry Nodes modifier's input by its socket name (Blender 5.2 keeps the values at
    `modifier.properties.inputs.<identifier>.value`; the modifier holds no ID properties any more); a socket the group lacks is an
    error."""
    for item in modifier.node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name:
            getattr(modifier.properties.inputs, item.identifier).value = value
            return
    raise RuntimeError(f"{modifier.node_group.name} has no input {name!r}")


def _micro_height(tree, base, scale_mm, span_mm):
    """A height socket: `base` (the baked displacement of `scale_mm`, 0.5 where it is the surface; None for a flat 0.5) plus the
    micro relief, in units whose full 0-1 range spans twice `span_mm` (the larger of the map's scale and the relief's)."""
    coords = tree.nodes.new("ShaderNodeTexCoord")
    cells = tree.nodes.new("ShaderNodeTexVoronoi")
    cells.voronoi_dimensions, cells.feature = "3D", "DISTANCE_TO_EDGE"
    cells.inputs["Scale"].default_value = SKIN_CELLS_PER_M
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "3D"
    noise.inputs["Scale"].default_value = SKIN_NOISE_PER_M
    noise.inputs["Detail"].default_value = 4.0
    tree.links.new(coords.outputs["Object"], cells.inputs["Vector"])
    tree.links.new(coords.outputs["Object"], noise.inputs["Vector"])

    def math_node(operation, clamp=False):
        node = tree.nodes.new("ShaderNodeMath")
        node.operation, node.use_clamp = operation, clamp
        return node

    furrow = math_node("MULTIPLY", True)  # 0 on a cell's edge, 1 toward its middle
    tree.links.new(cells.outputs["Distance"], furrow.inputs[0])
    furrow.inputs[1].default_value = 4.0
    weighted_cells, weighted_noise = math_node("MULTIPLY"), math_node("MULTIPLY")
    tree.links.new(furrow.outputs[0], weighted_cells.inputs[0])
    weighted_cells.inputs[1].default_value = 0.7
    tree.links.new(noise.outputs["Fac"], weighted_noise.inputs[0])
    weighted_noise.inputs[1].default_value = 0.3
    mixed = math_node("ADD")
    tree.links.new(weighted_cells.outputs[0], mixed.inputs[0])
    tree.links.new(weighted_noise.outputs[0], mixed.inputs[1])
    centred = math_node("SUBTRACT")
    tree.links.new(mixed.outputs[0], centred.inputs[0])
    centred.inputs[1].default_value = 0.5
    relief = math_node("MULTIPLY")
    tree.links.new(centred.outputs[0], relief.inputs[0])
    relief.inputs[1].default_value = SKIN_MICRO_MM / (2.0 * span_mm)
    height = math_node("ADD")
    tree.links.new(relief.outputs[0], height.inputs[0])
    if base is None:
        height.inputs[1].default_value = 0.5
    else:
        share = scale_mm / span_mm  # the map's relief in the span's units: 0.5 + (base - 0.5) * share
        rescaled = math_node("MULTIPLY_ADD")
        tree.links.new(base, rescaled.inputs[0])
        rescaled.inputs[1].default_value = share
        rescaled.inputs[2].default_value = 0.5 * (1.0 - share)
        tree.links.new(rescaled.outputs[0], height.inputs[1])
    return height.outputs[0]


def skin_material(maps, displacement_scale_mm=None, subdivided=False):
    """Skin: random-walk subsurface whose per-channel radius and scale come from the epidermis, dermis and hypodermis layers
    (`skin_scattering`), the albedo, roughness and tangent-space normal maps, the subsurface map's brightness as the weight and its
    tint on the radii, and the baked displacement plus a procedural micro relief (Voronoi cells and noise) as bump. `subdivided`
    (the object carries a subdivision modifier) makes it true displacement instead (`use_true_displacement`). Missing maps leave a
    plain skin tone, roughness and weight."""
    material, new = _material("Skin")
    if not new:
        return material
    tree = material.node_tree
    bsdf = _bsdf(material)
    try:
        bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    except TypeError:
        bsdf.subsurface_method = "RANDOM_WALK"
    bsdf.inputs["Base Color"].default_value = (*srgb_to_linear(SKIN_TONE), 1.0)
    bsdf.inputs["Roughness"].default_value = SKIN_ROUGHNESS
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    bsdf.inputs["Subsurface Weight"].default_value = 0.6
    bsdf.inputs["Subsurface Radius"].default_value = SKIN_RADIUS
    bsdf.inputs["Subsurface Scale"].default_value = SKIN_SCALE

    if "albedo" in maps:
        tree.links.new(_texture(tree, maps["albedo"], 300).outputs["Color"], bsdf.inputs["Base Color"])
    if "roughness" in maps:
        tree.links.new(_texture(tree, maps["roughness"], 0).outputs["Color"], bsdf.inputs["Roughness"])
    if "subsurface" in maps:
        texture = _texture(tree, maps["subsurface"], -300)
        gray = tree.nodes.new("ShaderNodeRGBToBW")
        tree.links.new(texture.outputs["Color"], gray.inputs["Color"])
        tree.links.new(gray.outputs["Val"], bsdf.inputs["Subsurface Weight"])
        spread = tree.nodes.new("ShaderNodeCombineXYZ")
        for socket in ("X", "Y", "Z"):
            tree.links.new(gray.outputs["Val"], spread.inputs[socket])
        tint = tree.nodes.new("ShaderNodeVectorMath")
        tint.operation = "DIVIDE"
        tree.links.new(texture.outputs["Color"], tint.inputs[0])
        tree.links.new(spread.outputs["Vector"], tint.inputs[1])
        radius = tree.nodes.new("ShaderNodeVectorMath")
        radius.operation = "MULTIPLY"
        radius.inputs[1].default_value = SKIN_RADIUS
        tree.links.new(tint.outputs["Vector"], radius.inputs[0])
        tree.links.new(radius.outputs["Vector"], bsdf.inputs["Subsurface Radius"])

    normal = None
    if "normal" in maps:
        mapped = tree.nodes.new("ShaderNodeNormalMap")
        mapped.space = "TANGENT"
        tree.links.new(_texture(tree, maps["normal"], -600).outputs["Color"], mapped.inputs["Color"])
        normal = mapped.outputs["Normal"]
    scale_mm = 1.0 if displacement_scale_mm is None else max(float(displacement_scale_mm), 0.0)
    span_mm = max(scale_mm, SKIN_MICRO_MM)  # a flat map (scale 0) still carries the micro relief
    base = None
    if "displacement" in maps:
        # 16-bit maps: 32768 is the surface and the scale is millimetres per 32767, so the full 0..1 range spans twice the scale
        gray_map = tree.nodes.new("ShaderNodeRGBToBW")
        tree.links.new(_texture(tree, maps["displacement"], -900).outputs["Color"], gray_map.inputs["Color"])
        base = gray_map.outputs["Val"]
    bump = tree.nodes.new("ShaderNodeBump")
    bump.name = SKIN_BUMP
    bump.inputs["Distance"].default_value = 2.0 * span_mm / 1000.0
    tree.links.new(_micro_height(tree, base, scale_mm, span_mm), bump.inputs["Height"])
    if normal is not None:
        tree.links.new(normal, bump.inputs["Normal"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    material.displacement_method = "BUMP"
    if subdivided:
        use_true_displacement(material)
    return material


def use_true_displacement(material):
    """Swaps the skin's bump for true displacement (the Displacement node on the output, material method DISPLACEMENT): the object
    must carry a subdivision modifier for it to have faces to move. Returns False when the material has no skin bump (already
    swapped, or not the skin)."""
    tree = material.node_tree
    bump = tree.nodes.get(SKIN_BUMP)
    if bump is None:
        return False
    height = bump.inputs["Height"].links[0].from_socket
    normal = bump.inputs["Normal"].links[0].from_socket if bump.inputs["Normal"].links else None
    bsdf, output = _bsdf(material), tree.nodes.get("Material Output")
    displacement = tree.nodes.new("ShaderNodeDisplacement")
    displacement.inputs["Midlevel"].default_value = 0.5
    displacement.inputs["Scale"].default_value = bump.inputs["Distance"].default_value
    tree.links.new(height, displacement.inputs["Height"])
    tree.links.new(displacement.outputs["Displacement"], output.inputs["Displacement"])
    for link in list(bsdf.inputs["Normal"].links):
        tree.links.remove(link)
    if normal is not None:
        tree.links.new(normal, bsdf.inputs["Normal"])
    tree.nodes.remove(bump)
    material.displacement_method = "DISPLACEMENT"
    return True


def layer_material(layer):
    """A layer in the look palette of anatomy/plan/look.py."""
    if layer not in LAYER_COLORS:
        raise ValueError(f"{layer!r} is not a layer ({', '.join(LAYERS)})")
    material, new = _material(f"Layer.{layer}")
    if new:
        bsdf = _bsdf(material)
        bsdf.inputs["Base Color"].default_value = (*srgb_to_linear(LAYER_COLORS[layer]), 1.0)
        bsdf.inputs["Roughness"].default_value = LAYER_ROUGHNESS[layer]
        bsdf.inputs["Subsurface Weight"].default_value = LAYER_SUBSURFACE[layer]
        bsdf.inputs["Subsurface Radius"].default_value = SKIN_RADIUS
        bsdf.inputs["Subsurface Scale"].default_value = SKIN_SCALE
    return material


def clay_material():
    """One matte light grey."""
    material, new = _material("Clay")
    if new:
        bsdf = _bsdf(material)
        bsdf.inputs["Base Color"].default_value = (CLAY_GRAY, CLAY_GRAY, CLAY_GRAY, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
    return material


def eye_materials(iris_rgb=(0.25, 0.35, 0.45)):
    """The eye: an off-white sclera, an iris of the given sRGB colour and a glass cornea (IOR 1.376) that casts no shadow."""
    sclera, new = _material("Eye.sclera")
    if new:
        bsdf = _bsdf(sclera)
        bsdf.inputs["Base Color"].default_value = (*srgb_to_linear((0.92, 0.90, 0.86)), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.3
    iris, new = _material("Eye.iris")
    if new:
        bsdf = _bsdf(iris)
        bsdf.inputs["Base Color"].default_value = (*srgb_to_linear(iris_rgb), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.3
    cornea, new = _material("Eye.cornea")
    if new:
        tree = cornea.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        glass = tree.nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["IOR"].default_value = 1.376
        glass.inputs["Roughness"].default_value = 0.0
        clear = tree.nodes.new("ShaderNodeBsdfTransparent")
        path = tree.nodes.new("ShaderNodeLightPath")
        mix = tree.nodes.new("ShaderNodeMixShader")
        tree.links.new(path.outputs["Is Shadow Ray"], mix.inputs["Fac"])
        tree.links.new(glass.outputs["BSDF"], mix.inputs[1])
        tree.links.new(clear.outputs["BSDF"], mix.inputs[2])
        tree.links.new(mix.outputs["Shader"], output.inputs["Surface"])
    return {"sclera": sclera, "iris": iris, "cornea": cornea}


# ---- studio and cameras ---------------------------------------------------------------------------------------------------------

# the rig's lights as (name, direction toward the light in the camera's frame (x right, y up, z back), Watts per square metre of
# distance, size as a share of the body's height): a key from above on the camera's right, a cooler fill, a rim from behind
STUDIO_LIGHTS = (
    ("Key", (0.55, 0.65, 0.75), 70.0, (1.0, 0.95, 0.88), 0.8),
    ("Fill", (-0.70, 0.10, 0.70), 18.0, (0.85, 0.92, 1.0), 1.0),
    ("Rim", (-0.40, 0.55, -0.75), 40.0, (1.0, 1.0, 1.0), 0.6),
)
STUDIO_DISTANCE = 3.0  # in body heights


def studio(scene, height_m):
    """A key, a fill and a rim area light on one rig and a soft world, scaled to the body. The rig is an empty at the camera's
    target with the camera's orientation (`place_view` and `place_camera` move it); the world is dim light, black to the camera."""
    world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputWorld")
    lit = tree.nodes.new("ShaderNodeBackground")
    lit.inputs["Color"].default_value = (0.8, 0.85, 1.0, 1.0)
    lit.inputs["Strength"].default_value = 0.3
    dark = tree.nodes.new("ShaderNodeBackground")
    dark.inputs["Color"].default_value = (0.02, 0.02, 0.022, 1.0)
    path = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    tree.links.new(lit.outputs["Background"], mix.inputs[1])
    tree.links.new(dark.outputs["Background"], mix.inputs[2])
    tree.links.new(mix.outputs["Shader"], output.inputs["Surface"])
    scene.world = world

    rig = bpy.data.objects.new(RIG_NAME, None)
    scene.collection.objects.link(rig)
    distance = STUDIO_DISTANCE * height_m
    made = [rig]
    for name, direction, watts, color, size in STUDIO_LIGHTS:
        light = bpy.data.lights.new(name, "AREA")
        light.shape = "SQUARE"
        light.size = size * height_m
        light.color = color
        light.energy = watts * distance * distance / 9.0
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.parent = rig
        toward = Vector(direction).normalized()
        obj.location = toward * distance
        # an area light shines down its own -Z: from the light toward the rig's origin
        obj.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
        made.append(obj)
    return made


def _camera(scene):
    if scene.camera is None:
        scene.camera = bpy.data.objects.new("BodyCamera", bpy.data.cameras.new("BodyCamera"))
        scene.collection.objects.link(scene.camera)
    return scene.camera


def _aim(scene, eye_mm, target_mm, fov, ortho_scale_mm=None):
    """Points the scene's camera (and the studio rig, when there is one) from `eye` at `target`; returns the look's camera record.
    With `ortho_scale_mm` the camera is orthographic and the image's larger side spans that many millimetres (the record's fovDeg is
    0 and its `ortho` holds the projection facts, see `ortho_facts`)."""
    camera = _camera(scene)
    data = camera.data
    if ortho_scale_mm is not None:
        # AUTO fits the larger side of the frame, portrait or landscape; Blender's units are metres (scale_length 1)
        data.type = "ORTHO"
        data.sensor_fit = "AUTO"
        data.ortho_scale = ortho_scale_mm / 1000.0
    else:
        data.type = "PERSP"
        data.sensor_fit = "VERTICAL"
        data.sensor_height = SENSOR_MM
        data.lens = SENSOR_MM / 2.0 / math.tan(math.radians(fov) / 2.0)
    data.shift_x = 0
    data.shift_y = 0
    data.clip_start = 0.01
    data.clip_end = 100.0
    eye, target = to_blender(eye_mm), to_blender(target_mm)
    rotation = (target - eye).to_track_quat("-Z", "Y")
    camera.location = eye
    camera.rotation_euler = rotation.to_euler()
    rig = scene.objects.get(RIG_NAME)
    if rig is not None:
        rig.matrix_world = Matrix.Translation(target) @ rotation.to_matrix().to_4x4()
    bpy.context.view_layer.update()
    record = {"position": [float(v) for v in eye_mm], "target": [float(v) for v in target_mm], "fovDeg": float(fov)}
    if ortho_scale_mm is not None:
        record["fovDeg"] = 0.0
        record["ortho"] = ortho_facts(scene, target_mm)
    return record


def ortho_facts(scene, target_mm):
    """The projection of the scene's orthographic camera, read back from Blender (matrix_world, ortho_scale, resolution), in the
    anatomy frame (mm, Y-up): {center, right, up, forward, mmPerPx, width, height}. A point p lands at pixel
    u = width / 2 + (p - center) . right / mmPerPx, v = height / 2 - (p - center) . up / mmPerPx. `center` is the target the
    camera was aimed at, checked to lie on its axis (Blender keeps the placement in float32, so reading it back would blur it)."""
    camera = scene.camera
    if camera.data.type != "ORTHO":
        raise RuntimeError("The camera is not orthographic")
    matrix = camera.matrix_world.to_3x3()
    right, up, forward = (from_blender(matrix @ Vector(axis)) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, -1)))
    width, height = scene.render.resolution_x, scene.render.resolution_y
    if scene.render.resolution_percentage != 100 or scene.render.pixel_aspect_x != scene.render.pixel_aspect_y:
        raise RuntimeError("An orthographic shot needs a full-size frame of square pixels")
    def direction(vector):  # from_blender scales to millimetres; a unit vector is divided back
        return [component / 1000.0 for component in vector]

    eye = numpy.asarray(from_blender(camera.matrix_world.translation))
    target = numpy.asarray(target_mm, dtype=numpy.float64)
    axis = numpy.asarray(direction(forward))
    off_axis = numpy.linalg.norm((target - eye) - axis * float((target - eye) @ axis))
    if off_axis > 0.05:
        raise RuntimeError(f"The orthographic camera misses its target by {off_axis:.3f} mm")
    return {
        "center": [float(v) for v in target_mm], "right": direction(right), "up": direction(up), "forward": direction(forward),
        "mmPerPx": float(camera.data.ortho_scale) * 1000.0 / max(width, height), "width": width, "height": height,
    }


def _unit(vector):
    vector = numpy.asarray(vector, dtype=numpy.float64)
    return vector / max(float(numpy.linalg.norm(vector)), 1e-12)


def _orbit(azimuth, elevation):
    """The unit direction from the target to the eye: azimuth 0 on +Z (the person's front), 90 on +X (their left)."""
    az, el = math.radians(azimuth), math.radians(max(-85.0, min(85.0, elevation)))
    return numpy.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


def _fit_distance(low, high, target, direction, fov, aspect):
    """The distance from `target` along `direction` at which the box fits the frame with a margin."""
    forward = -_unit(direction)
    right = _unit(numpy.cross(forward, [0.0, 1.0, 0.0]))
    up = numpy.cross(right, forward)
    corners = numpy.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]) - target
    tangent = math.tan(math.radians(fov) / 2)
    need = FIT * numpy.maximum(numpy.abs(corners @ up) / tangent, numpy.abs(corners @ right) / (tangent * aspect)) - corners @ forward
    return float(max(need.max(), 1.0))


def _joints(skeleton):
    """{joint id: centre (mm)} of skeleton.json's joints that have one."""
    found = {}
    for name, joint in ((skeleton or {}).get("joints") or {}).items():
        centre = (joint or {}).get("center")
        if centre is not None and len(centre) == 3:
            found[str(name)] = numpy.asarray(centre, dtype=numpy.float64)
    return found


def _closeup(view, low, high, joints, aspect):
    """(centre, frame height, azimuth, elevation) of a close-up, from the joints when it can, else the body's proportions."""
    height = float(high[1] - low[1])
    cx, cz = float((low[0] + high[0]) / 2), float((low[2] + high[2]) / 2)

    def joint(name, side=None):
        return joints.get(f"{name}_{side}" if side else name)

    hip_l, hip_r, c7, ao = joint("hip", "L"), joint("hip", "R"), joint("c7_t1"), joint("atlanto_occipital")
    sh_l, sh_r, wrist = joint("glenohumeral", "L"), joint("glenohumeral", "R"), joint("wrist", "L")
    ankle_l, ankle_r = joint("ankle", "L"), joint("ankle", "R")
    if hip_l is not None and hip_r is not None:
        hips = (hip_l + hip_r) / 2
        span = float(abs(hip_l[0] - hip_r[0]))
    else:
        hips = numpy.array([cx, low[1] + 0.52 * height, cz])
        span = 0.1 * height
    if view.startswith("face"):
        azimuth = {"face": 0.0, "face_left": 40.0, "face_right": -40.0}[view]
        if ao is not None:
            head = max(float(high[1] - ao[1]), 0.05 * height)
            return numpy.array([ao[0], high[1] - 0.95 * head, ao[2]]), 2.2 * head, azimuth, 0.0
        return numpy.array([cx, high[1] - 0.065 * height, cz]), 0.17 * height, azimuth, 0.0
    if view == "torso":
        if c7 is not None and hip_l is not None and hip_r is not None:
            length = float(c7[1] - hips[1])
            return numpy.array([hips[0], (c7[1] + hips[1]) / 2, hips[2]]), 1.45 * length, 0.0, 0.0
        return numpy.array([cx, low[1] + 0.67 * height, cz]), 0.44 * height, 0.0, 0.0
    if view == "breasts":
        if c7 is not None and hip_l is not None and hip_r is not None:
            width = float(abs(sh_l[0] - sh_r[0])) if sh_l is not None and sh_r is not None else 0.26 * height
            return numpy.array([hips[0], c7[1] - 0.33 * (c7[1] - hips[1]), hips[2]]), width / aspect, 0.0, 5.0
        return numpy.array([cx, low[1] + 0.71 * height, cz]), 0.26 * height / aspect, 0.0, 5.0
    if view in ("hips", "buttocks"):
        return hips, 2.9 * span / aspect, 180.0 if view == "buttocks" else 0.0, 0.0
    if view == "pelvis":
        return hips - numpy.array([0.0, 0.5 * span, 0.0]), 2.0 * span / aspect, 0.0, 0.0
    if view == "hands":
        if wrist is not None:
            direction = _unit(wrist - sh_l) if sh_l is not None else _unit([0.35, -0.94, 0.0])
            return wrist + direction * 90.0, 280.0, 0.0, 0.0
        return numpy.array([cx + 0.8 * (high[0] - cx), low[1] + 0.45 * height, cz]), 0.17 * height, 0.0, 0.0
    if view == "feet":
        if ankle_l is not None and ankle_r is not None:
            middle = (ankle_l + ankle_r) / 2
            width = float(abs(ankle_l[0] - ankle_r[0])) + 260.0
            return numpy.array([middle[0], low[1] + 0.6 * (middle[1] - low[1]), middle[2] + 70.0]), width / aspect, 0.0, 20.0
        return numpy.array([cx, low[1] + 0.035 * height, cz + 0.04 * height]), 0.26 * height / aspect, 0.0, 20.0
    raise ValueError(f"{view!r} is not a view")


def _box_mm(body):
    low, high = from_blender(body.bounds[0]), from_blender(body.bounds[1])
    # the corners of the Blender box land on both sides of the Y axis flip: take each axis's extremes
    return numpy.minimum(low, high), numpy.maximum(low, high)


def _aspect(scene):
    return scene.render.resolution_x / scene.render.resolution_y


def place_view(scene, view, body, skeleton):
    """Points the scene's camera at a named view of the body (the render size must be set: it sets the aspect). Returns
    {'position', 'target', 'fovDeg'} in the anatomy frame (mm, Y-up)."""
    if view not in VIEWS:
        raise ValueError(f"{view!r} is not a view ({', '.join(VIEWS)})")
    low, high = _box_mm(body)
    aspect = _aspect(scene)
    if view in AZIMUTH:
        target = (low + high) / 2
        direction = _orbit(AZIMUTH[view], 0.0)
        eye = target + _fit_distance(low, high, target, direction, FOV, aspect) * direction
        return _aim(scene, eye, target, FOV)
    centre, size, azimuth, elevation = _closeup(view, low, high, _joints(skeleton), aspect)
    eye = centre + size / (2 * math.tan(math.radians(FOV) / 2)) * _orbit(azimuth, elevation)
    return _aim(scene, eye, centre, FOV)


def place_camera(scene, camera, body):
    """Points the scene's camera by a BodyCamera {azimuthDeg, elevationDeg?, distanceMm?, target?, fovDeg?}: it looks at `target`
    (the body's centre by default) from the distance that fits the whole body, unless `distanceMm` says. `orthoScaleMm` makes it
    orthographic (see `_aim`). Same return as `place_view`."""
    fov = float(camera.get("fovDeg") or FOV)
    ortho = camera.get("orthoScaleMm")
    if ortho is not None and not float(ortho) > 0:
        raise ValueError("orthoScaleMm must be positive")
    if not 5.0 <= fov <= 120.0:
        raise ValueError("fovDeg is from 5 to 120")
    low, high = _box_mm(body)
    azimuth, elevation = float(camera["azimuthDeg"]), float(camera.get("elevationDeg") or 0.0)
    target = numpy.asarray(camera["target"], dtype=numpy.float64) if camera.get("target") is not None else (low + high) / 2
    if target.shape != (3,):
        raise ValueError("target is [x, y, z] in mm")
    direction = _orbit(azimuth, elevation)
    distance = camera.get("distanceMm")
    if distance is None and ortho is not None:
        # an orthographic eye only has to clear the body: past its farthest corner
        corners = numpy.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        distance = float(numpy.linalg.norm(corners - target, axis=1).max()) + 100.0
    elif distance is None:
        distance = _fit_distance(low, high, target, direction, fov, _aspect(scene))
    elif float(distance) <= 0:
        raise ValueError("distanceMm must be positive")
    return _aim(scene, target + float(distance) * direction, target, fov, None if ortho is None else float(ortho))


# ---- rendering and image files --------------------------------------------------------------------------------------------------

def render_png(scene, path, width, height, samples):
    """The beauty at `samples` (denoised with OpenImageDenoise) as an 8-bit RGB PNG with the world behind the body."""
    render = scene.render
    render.resolution_x = width
    render.resolution_y = height
    render.resolution_percentage = 100
    render.film_transparent = False
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 8
    scene.cycles.use_denoising = True
    scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    scene.cycles.filter_width = 1.5
    bpy.context.view_layer.material_override = None
    settings = render.image_settings
    settings.file_format = "PNG"
    settings.color_mode = "RGB"
    settings.color_depth = "8"
    render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def read_exr(path, width, height):
    """An RGBA float EXR as an array (height, width, 4), its first row the image's top."""
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        if tuple(image.size) != (width, height) or image.channels != 4:
            raise RuntimeError("The data pass came back at the wrong size")
        pixels = numpy.empty(width * height * 4, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[::-1]


def write_png(path, pixels, color_type, bit_depth):
    """A PNG of the array (rows top first): gray (0) or RGBA (6), 8 or 16 bits, no filter."""
    height, width = pixels.shape[:2]
    data = numpy.ascontiguousarray(pixels.astype(">u2" if bit_depth == 16 else numpy.uint8)).reshape(height, -1)
    raw = b"".join(b"\x00" + row.tobytes() for row in data)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
