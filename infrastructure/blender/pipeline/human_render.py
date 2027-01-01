"""render_human: a body (or a patch of one) with the peak human engine's appearance maps, path traced by Cycles (anatomy docs/peak-human.md
Stage 7; appearance by `anatomy/human/skin_optics.py`, `chromophores.py` and `microgeometry.py`).

The upload folder holds `mesh.npz` (`vertices` (n, 3) and `faces` (f, 3) in the anatomy frame, millimetres, Y up, +Z the person's front;
`uv` (f, 3, 2) per corner in UDIM-offset units, u = tile + u within the tile, and `tile` (f,)) and the maps as `<map>_<tile>.npy` (float32
(h, w) or (h, w, 3), row 0 at v = 0, so the array goes into a Blender image as it is): `albedo` (linear RGB), `radius` (mm, per
channel, the Random Walk radius), `roughness`, `sebum` (the weight of the oil-film lobe), `displacement` (mm, 0 at the surface, negative
into it). `spec.window` = [tile, u0, v0, u1, v1] renders only the faces inside that window, its UVs remapped to 0..1 (a patch at a finer map
density than the tile's); the maps are then the window's, tile 0.

Skin: Principled BSDF, Random Walk (Skin) subsurface (weight 1, Scale 0.001 so the radius map is in millimetres, anisotropy 0.78, IOR
1.4), the albedo as Base Color, the main specular lobe from the roughness map at F0 0.028 (index 1.4), the oil film as the clear coat (index
1.48, roughness 0.22, weight the sebum map), the displacement as bump (millimetres) and no true displacement.

Lighting rigs, `flat`, `portrait` and `grazing`, are placed in the camera's frame and each is calibrated against a white diffuse card at the
target facing the camera: its lights are scaled until the card reads 1.0 (linear) in the camera, so a surface's pixel is its albedo times
what the light does to it, and the three rigs have one exposure. The camera is a pinhole with a long lens (`lensMm`, default 135 on a 36 mm
sensor). The render is `frames` passes of `samplesPerFrame` samples each, with different seeds, averaged in float as they arrive (progress and
the seconds each took are reported after every one); no denoiser, so a pore is a pore. The result is written as `<name>.png` (sRGB, Standard
view transform, clipped) and `<name>.npy` (the float linear RGB mean).
"""

import json
import math
import re
import time

import bpy
import numpy
from mathutils import Matrix, Vector

from .body_common import configure_cycles_device, srgb_to_linear, to_blender

UPLOAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
RIGS = ("flat", "portrait", "grazing")
MAX_EDGE = 4096
MAX_FRAMES = 256
SENSOR_MM = 36.0
SSS_ANISOTROPY = 0.78
SKIN_IOR = 1.4
OIL_IOR = 1.48
OIL_ROUGHNESS = 0.32
MAPS = ("albedo", "radius", "roughness", "sebum", "displacement")
# lights in the camera's frame: (kind, size m, distance m, azimuth deg to the camera's right, elevation deg, share of the key, colour)
RIG_LIGHTS = {
    "flat": (("area", 1.6, 1.2, 0.0, 0.0, 1.0),),
    "portrait": (("area", 0.6, 1.5, 40.0, 35.0, 1.0), ("area", 1.4, 1.8, -58.0, 12.0, 0.2)),
    "grazing": (("area", 0.12, 1.5, 78.0, 0.0, 1.0),),
}


def _integer(value, least, most, label):
    if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
        raise ValueError(f"{label} must be an integer from {least} to {most}")
    return value


def _number(value, least, most, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not least <= float(value) <= most:
        raise ValueError(f"{label} must be a number from {least} to {most}")
    return float(value)


def _spec(arguments):
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be an object")
    uploads, spec = arguments.get("uploads"), arguments.get("spec")
    if not isinstance(uploads, str) or not UPLOAD_NAME.match(uploads):
        raise ValueError("uploads must name an upload folder")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    rig = spec.get("rig", "portrait")
    if rig not in RIGS:
        raise ValueError(f"rig is one of {', '.join(RIGS)}")
    camera = spec.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("camera must be an object {target, distanceMm, azimuthDeg, elevationDeg?, lensMm?}")
    target = camera.get("target")
    if not (isinstance(target, list) and len(target) == 3 and all(isinstance(v, (int, float)) for v in target)):
        raise ValueError("camera.target is [x, y, z] in mm")
    window = spec.get("window")
    if window is not None and not (isinstance(window, list) and len(window) == 5):
        raise ValueError("window is [tile, u0, v0, u1, v1]")
    name = spec.get("name", "human")
    if not isinstance(name, str) or not UPLOAD_NAME.match(name):
        raise ValueError("name must be a file stem")
    return {
        "uploads": uploads, "rig": rig, "window": window, "name": name,
        "mesh": spec.get("mesh", "mesh.npz"),
        "width": _integer(spec.get("width", 1024), 16, MAX_EDGE, "width"), "height": _integer(spec.get("height", 1024), 16, MAX_EDGE, "height"),
        "samplesPerFrame": _integer(spec.get("samplesPerFrame", 64), 1, 4096, "samplesPerFrame"),
        "frames": _integer(spec.get("frames", 8), 1, MAX_FRAMES, "frames"),
        "bounces": _integer(spec.get("bounces", 8), 2, 32, "bounces"),
        "camera": {"target": [float(v) for v in target], "distanceMm": _number(camera.get("distanceMm", 500.0), 50.0, 20000.0, "camera.distanceMm"),
                   "azimuthDeg": _number(camera.get("azimuthDeg", 0.0), -360.0, 360.0, "camera.azimuthDeg"),
                   "elevationDeg": _number(camera.get("elevationDeg", 0.0), -89.0, 89.0, "camera.elevationDeg"),
                   "lensMm": _number(camera.get("lensMm", 135.0), 20.0, 800.0, "camera.lensMm")},
        "seed": _integer(spec.get("seed", 0), 0, 1 << 30, "seed"),
        "eye": [float(v) for v in spec["eye"]] if isinstance(spec.get("eye"), list) and len(spec["eye"]) == 3 else None,
        "irisColor": tuple(float(v) for v in spec.get("irisColor", (0.17, 0.09, 0.04))),
        "hairMelanin": _number(spec.get("hairMelanin", 0.62), 0.0, 1.0, "hairMelanin"),
        "hairRedness": _number(spec.get("hairRedness", 0.45), 0.0, 1.0, "hairRedness"),
    }


# --------------------------------------------------------------------------------------------------------------------- scene

def _image(name, array, colorspace="Non-Color"):
    a = numpy.asarray(array, dtype=numpy.float32)
    h, w = a.shape[:2]
    if a.ndim == 2:
        a = numpy.repeat(a[:, :, None], 3, axis=2)
    rgba = numpy.concatenate([a[:, :, :3], numpy.ones((h, w, 1), numpy.float32)], axis=2)
    image = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True)
    image.colorspace_settings.name = colorspace
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    return image


def _tex(tree, image, y):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.interpolation = "Linear"
    node.extension = "EXTEND"
    node.location = (-800, y)
    return node


def skin_material(name, maps, displacement_span_mm=1.0):
    """The skin of the module docstring from numpy maps of one tile (any may be missing: a plain value is used)."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    bsdf.inputs["Subsurface Weight"].default_value = 1.0
    bsdf.inputs["Subsurface Scale"].default_value = 0.001
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.55, 0.3)
    bsdf.inputs["Subsurface IOR"].default_value = SKIN_IOR
    bsdf.inputs["Subsurface Anisotropy"].default_value = SSS_ANISOTROPY
    bsdf.inputs["IOR"].default_value = SKIN_IOR
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    bsdf.inputs["Roughness"].default_value = 0.5
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = OIL_ROUGHNESS
    bsdf.inputs["Coat IOR"].default_value = OIL_IOR
    bsdf.inputs["Base Color"].default_value = (*srgb_to_linear((0.75, 0.55, 0.45)), 1.0)
    if "albedo" in maps:
        tree.links.new(_tex(tree, _image(f"{name}.albedo", maps["albedo"]), 400).outputs["Color"], bsdf.inputs["Base Color"])
    if "radius" in maps:
        tree.links.new(_tex(tree, _image(f"{name}.radius", maps["radius"]), 100).outputs["Color"], bsdf.inputs["Subsurface Radius"])
    if "roughness" in maps:
        gray = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(_tex(tree, _image(f"{name}.roughness", maps["roughness"]), -200).outputs["Color"], gray.inputs["Color"])
        tree.links.new(gray.outputs["Red"], bsdf.inputs["Roughness"])
    if "sebum" in maps:
        gray = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(_tex(tree, _image(f"{name}.sebum", maps["sebum"]), -500).outputs["Color"], gray.inputs["Color"])
        tree.links.new(gray.outputs["Red"], bsdf.inputs["Coat Weight"])
    if "displacement" in maps:
        gray = tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(_tex(tree, _image(f"{name}.displacement", maps["displacement"]), -800).outputs["Color"], gray.inputs["Color"])
        bump = tree.nodes.new("ShaderNodeBump")
        bump.name = "Skin Bump"
        bump.inputs["Strength"].default_value = 1.0
        bump.inputs["Distance"].default_value = 0.001  # the height is in millimetres
        tree.links.new(gray.outputs["Red"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def build_mesh(mesh, window=None):
    """The body object from a mesh dict (vertices mm, faces, uv per corner, tile per face); with `window` only its faces, their UVs remapped to the window."""
    V = numpy.asarray(mesh["vertices"], dtype=numpy.float64)
    F = numpy.asarray(mesh["faces"], dtype=numpy.int64)
    UV = numpy.asarray(mesh["uv"], dtype=numpy.float64)
    tile = numpy.asarray(mesh.get("tile", numpy.zeros(len(F))), dtype=numpy.int64)
    if window is not None:
        t, u0, v0, u1, v1 = window
        local = UV - numpy.stack([tile.astype(float), numpy.zeros(len(F))], axis=1)[:, None, :]
        inside = (tile == int(t)) & (local[:, :, 0].max(axis=1) >= u0) & (local[:, :, 0].min(axis=1) <= u1) & (local[:, :, 1].max(axis=1) >= v0) & (local[:, :, 1].min(axis=1) <= v1)
        F, UV, tile = F[inside], local[inside], numpy.zeros(int(inside.sum()), dtype=numpy.int64)
        UV = (UV - numpy.array([u0, v0])) / numpy.array([u1 - u0, v1 - v0])
    else:
        UV = UV - numpy.stack([tile.astype(float), numpy.zeros(len(F))], axis=1)[:, None, :]
    if not len(F):
        raise ValueError("No face lies in the window")
    used, inverse = numpy.unique(F, return_inverse=True)
    # a whole skin is millions of faces: written as arrays, never through Python tuples
    corners = inverse.reshape(-1).astype(numpy.int32)
    faces = len(F)
    world = V[used][:, [0, 2, 1]] * numpy.array([0.001, -0.001, 0.001])
    mesh_data = bpy.data.meshes.new("Human")
    mesh_data.vertices.add(len(used))
    mesh_data.loops.add(len(corners))
    mesh_data.polygons.add(faces)
    mesh_data.vertices.foreach_set("co", world.astype(numpy.float32).ravel())
    mesh_data.loops.foreach_set("vertex_index", corners)
    mesh_data.polygons.foreach_set("loop_start", numpy.arange(faces, dtype=numpy.int32) * 3)
    if bpy.app.version < (4, 1, 0):
        mesh_data.polygons.foreach_set("loop_total", numpy.full(faces, 3, dtype=numpy.int32))
    mesh_data.update(calc_edges=True)
    layer = mesh_data.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", UV.reshape(-1, 2).ravel().astype(numpy.float32))
    mesh_data.polygons.foreach_set("material_index", tile.astype(numpy.int32))
    mesh_data.polygons.foreach_set("use_smooth", numpy.ones(faces, dtype=bool))
    mesh_data.update()
    obj = bpy.data.objects.new("Human", mesh_data)
    bpy.context.scene.collection.objects.link(obj)
    return obj, int(tile.max()) + 1


def _camera(scene, spec):
    c = spec["camera"]
    target = to_blender(c["target"] if False else c["target"])
    az, el = math.radians(c["azimuthDeg"]), math.radians(c["elevationDeg"])
    # azimuth 0 looks at the person's front (+Z in the anatomy frame, -Y in Blender): the eye sits in front of the target
    direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    eye = target + direction * (c["distanceMm"] / 1000.0)
    data = bpy.data.cameras.new("Camera")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = SENSOR_MM
    data.lens = c["lensMm"]
    data.clip_start, data.clip_end = 0.01, 50.0
    obj = bpy.data.objects.new("Camera", data)
    scene.collection.objects.link(obj)
    obj.location = eye
    look = (target - eye).normalized()
    obj.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    scene.camera = obj
    return obj, target


# ---------------------------------------------------------------------------------------------------------------- eyes and hair

GLOBE_M = 0.012
CORNEA_M = 0.0078
IRIS_M = 0.0058
PUPIL_M = 0.0021
IRIS_PLANE_M = 0.0103  # the iris lies about 3 mm behind the cornea's apex, under the anterior chamber
SCLERA_SCATTER = 0.6
TEAR_MM = 0.22


def _sphere(name, radius, rings=48, segments=64, cap=None, dish=None):
    """A sphere about the origin, its pole on the object's -Y (the way a person looks, in Blender's frame); `cap` keeps only the part within that angle of the pole."""
    verts, faces = [(0.0, -radius if dish is None else -dish, 0.0)], []
    top = cap if cap is not None else math.pi
    for r in range(1, rings + 1):
        a = top * r / rings
        for k in range(segments):
            t = 2.0 * math.pi * k / segments
            front = -radius * math.cos(a)
            # `dish`: the iris lies on a plane this far ahead of the centre, behind the anterior chamber, not on the ball's bulge
            verts.append((radius * math.sin(a) * math.cos(t), front if dish is None else max(front, -dish), radius * math.sin(a) * math.sin(t)))
    for k in range(segments):
        faces.append((0, 1 + (k + 1) % segments, 1 + k))
    for r in range(rings - 1):
        for k in range(segments):
            a0, a1 = 1 + r * segments + k, 1 + r * segments + (k + 1) % segments
            b0, b1 = a0 + segments, a1 + segments
            faces.append((a0, a1, b1, b0))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", numpy.ones(len(faces), dtype=bool))
    mesh.update()
    return mesh


def _eye_material(iris_rgb):
    """The globe: sclera, and over its front the iris's radial fibres and the pupil, drawn from the object's own coordinates, so they have no map's resolution."""
    material = bpy.data.materials.new("Globe")
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.3
    bsdf.inputs["Specular IOR Level"].default_value = 0.4
    # the sclera's light spreads under its surface, and a tear film lies over it
    bsdf.subsurface_method = "RANDOM_WALK"
    bsdf.inputs["Subsurface Radius"].default_value = (1.8, 0.9, 0.5)
    bsdf.inputs["Subsurface Scale"].default_value = 0.001
    coords = tree.nodes.new("ShaderNodeTexCoord")
    xyz = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(coords.outputs["Object"], xyz.inputs["Vector"])
    # distance from the eye's axis
    rho = tree.nodes.new("ShaderNodeVectorMath")
    rho.operation = "LENGTH"
    join = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(xyz.outputs["X"], join.inputs["X"])
    tree.links.new(xyz.outputs["Z"], join.inputs["Y"])
    tree.links.new(join.outputs["Vector"], rho.inputs[0])
    # around it: the fibres run along the radius
    angle = tree.nodes.new("ShaderNodeMath")
    angle.operation = "ARCTAN2"
    tree.links.new(xyz.outputs["Z"], angle.inputs[0])
    tree.links.new(xyz.outputs["X"], angle.inputs[1])
    radial = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(angle.outputs[0], radial.inputs["X"])
    gain = tree.nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY"
    gain.inputs[1].default_value = 60.0
    tree.links.new(rho.outputs["Value"], gain.inputs[0])
    tree.links.new(gain.outputs[0], radial.inputs["Y"])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 22.0
    noise.inputs["Detail"].default_value = 6.0
    tree.links.new(radial.outputs["Vector"], noise.inputs["Vector"])
    fibres = tree.nodes.new("ShaderNodeMapRange")
    fibres.inputs["From Min"].default_value = 0.3
    fibres.inputs["From Max"].default_value = 0.7
    fibres.inputs["To Min"].default_value = 0.45
    fibres.inputs["To Max"].default_value = 1.35
    tree.links.new(noise.outputs[0], fibres.inputs["Value"])
    iris_colour = tree.nodes.new("ShaderNodeVectorMath")
    iris_colour.operation = "SCALE"
    iris_colour.inputs[0].default_value = iris_rgb
    tree.links.new(fibres.outputs[0], iris_colour.inputs["Scale"])
    # sclera, faintly warm with fine vessels near the corners
    mask_iris = tree.nodes.new("ShaderNodeMapRange")
    mask_iris.inputs["From Min"].default_value = IRIS_M - 0.0005
    mask_iris.inputs["From Max"].default_value = IRIS_M + 0.0003
    mask_iris.inputs["To Min"].default_value = 1.0
    mask_iris.inputs["To Max"].default_value = 0.0
    tree.links.new(rho.outputs["Value"], mask_iris.inputs["Value"])
    mask_pupil = tree.nodes.new("ShaderNodeMapRange")
    mask_pupil.inputs["From Min"].default_value = PUPIL_M - 0.00012
    mask_pupil.inputs["From Max"].default_value = PUPIL_M + 0.00012
    mask_pupil.inputs["To Min"].default_value = 1.0
    mask_pupil.inputs["To Max"].default_value = 0.0
    tree.links.new(rho.outputs["Value"], mask_pupil.inputs["Value"])
    # the limbus darkens the iris's outer edge
    limbus = tree.nodes.new("ShaderNodeMapRange")
    limbus.inputs["From Min"].default_value = IRIS_M - 0.0016
    limbus.inputs["From Max"].default_value = IRIS_M
    limbus.inputs["To Min"].default_value = 1.0
    limbus.inputs["To Max"].default_value = 0.35
    tree.links.new(rho.outputs["Value"], limbus.inputs["Value"])
    shaded = tree.nodes.new("ShaderNodeVectorMath")
    shaded.operation = "SCALE"
    tree.links.new(iris_colour.outputs["Vector"], shaded.inputs[0])
    tree.links.new(limbus.outputs[0], shaded.inputs["Scale"])
    mix_iris = tree.nodes.new("ShaderNodeMix")
    mix_iris.data_type = "RGBA"
    mix_iris.inputs["A"].default_value = SCLERA_RGB
    tree.links.new(mask_iris.outputs[0], mix_iris.inputs["Factor"])
    tree.links.new(shaded.outputs["Vector"], mix_iris.inputs["B"])
    mix_pupil = tree.nodes.new("ShaderNodeMix")
    mix_pupil.data_type = "RGBA"
    mix_pupil.inputs["B"].default_value = (0.006, 0.006, 0.007, 1.0)
    tree.links.new(mask_pupil.outputs[0], mix_pupil.inputs["Factor"])
    tree.links.new(mix_iris.outputs["Result"], mix_pupil.inputs["A"])
    tree.links.new(mix_pupil.outputs["Result"], bsdf.inputs["Base Color"])
    # no scattering in the iris: its fibres stay sharp
    scatter = tree.nodes.new("ShaderNodeMath")
    scatter.operation = "SUBTRACT"
    scatter.use_clamp = True
    scatter.inputs[0].default_value = SCLERA_SCATTER
    tree.links.new(mask_iris.outputs[0], scatter.inputs[1])
    tree.links.new(scatter.outputs[0], bsdf.inputs["Subsurface Weight"])
    # fine vessels running in from the corners, nothing near the iris
    vessel_noise = tree.nodes.new("ShaderNodeTexNoise")
    vessel_noise.inputs["Scale"].default_value = 26.0
    vessel_noise.inputs["Detail"].default_value = 4.0
    vessel_coord = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(angle.outputs[0], vessel_coord.inputs["X"])
    vessel_gain = tree.nodes.new("ShaderNodeMath")
    vessel_gain.operation = "MULTIPLY"
    vessel_gain.inputs[1].default_value = 12.0
    tree.links.new(rho.outputs["Value"], vessel_gain.inputs[0])
    tree.links.new(vessel_gain.outputs[0], vessel_coord.inputs["Y"])
    tree.links.new(vessel_coord.outputs["Vector"], vessel_noise.inputs["Vector"])
    vessel_line = tree.nodes.new("ShaderNodeMapRange")
    vessel_line.inputs["From Min"].default_value = 0.60
    vessel_line.inputs["From Max"].default_value = 0.70
    vessel_line.inputs["To Min"].default_value = 0.0
    vessel_line.inputs["To Max"].default_value = 0.35
    tree.links.new(vessel_noise.outputs[0], vessel_line.inputs["Value"])
    vessel_far = tree.nodes.new("ShaderNodeMapRange")
    vessel_far.inputs["From Min"].default_value = 0.0075
    vessel_far.inputs["From Max"].default_value = 0.0115
    tree.links.new(rho.outputs["Value"], vessel_far.inputs["Value"])
    vessel_share = tree.nodes.new("ShaderNodeMath")
    vessel_share.operation = "MULTIPLY"
    tree.links.new(vessel_line.outputs[0], vessel_share.inputs[0])
    tree.links.new(vessel_far.outputs[0], vessel_share.inputs[1])
    vessels = tree.nodes.new("ShaderNodeMix")
    vessels.data_type = "RGBA"
    vessels.inputs["B"].default_value = (0.55, 0.13, 0.10, 1.0)
    vessels.inputs["A"].default_value = SCLERA_RGB
    tree.links.new(vessel_share.outputs[0], vessels.inputs["Factor"])
    tree.links.new(vessels.outputs["Result"], mix_iris.inputs["A"])
    return material


def _cornea_material(ior=1.376):
    """A thin wet shell: its reflection is the eye's catch light. Light passes it straight, or the glass's shadow would dim the iris (no caustics here)."""
    material = bpy.data.materials.new("Cornea")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    mix = tree.nodes.new("ShaderNodeMixShader")
    path = tree.nodes.new("ShaderNodeLightPath")
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    glass = tree.nodes.new("ShaderNodeBsdfGlass")
    glass.inputs["IOR"].default_value = ior
    glass.inputs["Roughness"].default_value = 0.005
    tree.links.new(path.outputs["Is Shadow Ray"], mix.inputs[0])
    tree.links.new(glass.outputs[0], mix.inputs[1])
    tree.links.new(clear.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    return material


def _wet_surface(rings=96, segments=96):
    """A surface of revolution about the eye's axis (-Y): the larger of the cornea's sphere and the globe's, the corner between them rounded over about half a millimetre."""
    apex = GLOBE_M + 0.00125
    center = apex - CORNEA_M
    verts, faces = [], []
    reach = 0.0115
    def height(rho):
        ball = math.sqrt(max(GLOBE_M * GLOBE_M - rho * rho, 0.0)) + 0.00003
        horn = center + math.sqrt(CORNEA_M * CORNEA_M - rho * rho) if rho < CORNEA_M else ball - 0.01
        k = 0.0005
        h = max(k - abs(ball - horn), 0.0) / k
        return max(ball, horn) + h * h * k * 0.25
    verts.append((0.0, -height(0.0), 0.0))
    for r in range(1, rings + 1):
        rho = reach * r / rings
        y = -height(rho)
        for k in range(segments):
            t = 2.0 * math.pi * k / segments
            verts.append((rho * math.cos(t), y, rho * math.sin(t)))
    for k in range(segments):
        faces.append((0, 1 + (k + 1) % segments, 1 + k))
    for r in range(rings - 1):
        for k in range(segments):
            a0, a1 = 1 + r * segments + k, 1 + r * segments + (k + 1) % segments
            b0, b1 = a0 + segments, a1 + segments
            faces.append((a0, a1, b1, b0))
    mesh = bpy.data.meshes.new("Cornea")
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", numpy.ones(len(faces), dtype=bool))
    mesh.update()
    return mesh


def _tear_film(margin_mm, center_mm, sign, material):
    """The wet line where a lid meets the globe: a thin tube along the margin, on the globe's surface. `margin_mm` (n, 2): x, y of the left eye."""
    cx, cy, cz = center_mm
    radius = GLOBE_M * 1000.0
    p = []
    for x, y in margin_mm:
        rest = radius * radius - (x - cx) ** 2 - (y - cy) ** 2
        if rest > 1.0:
            p.append((x, y, cz + math.sqrt(rest) + 0.02))
    if len(p) < 3:
        return None
    verts, faces = [], []
    sides = 6
    for k, q in enumerate(p):
        for s in range(sides):
            a = 2.0 * math.pi * s / sides
            verts.append(to_blender((sign * q[0] + TEAR_MM * math.cos(a), q[1] + TEAR_MM * math.sin(a), q[2])))
        if k:
            for s in range(sides):
                a0, a1 = (k - 1) * sides + s, (k - 1) * sides + (s + 1) % sides
                faces.append((a0, a1, a1 + sides, a0 + sides))
    mesh = bpy.data.meshes.new("Tear")
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", numpy.ones(len(faces), dtype=bool))
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Tear", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_eyes(center_mm, iris_rgb=(0.17, 0.09, 0.04), upper=None, lower=None):
    """Both eyes from the left eye's centre (anatomy frame, mm), looking straight ahead; the tear film along the lids' margins when they are given."""
    globe_material, cornea_material = _eye_material(iris_rgb), _cornea_material()
    tear = _cornea_material(1.336)
    made = []
    for sign in (1.0, -1.0):
        c = to_blender((sign * center_mm[0], center_mm[1], center_mm[2]))
        globe = _sphere("Globe", GLOBE_M, dish=IRIS_PLANE_M)
        globe.materials.append(globe_material)
        obj = bpy.data.objects.new("Globe", globe)
        obj.location = c
        bpy.context.scene.collection.objects.link(obj)
        # the cornea and the tear film over the sclera are one wet surface: where the cornea's steeper curve meets the ball's is a soft sulcus, so the reflection runs on across the limbus with no rim
        cornea = _wet_surface()
        cornea.materials.append(cornea_material)
        shell = bpy.data.objects.new("Cornea", cornea)
        shell.location = c
        bpy.context.scene.collection.objects.link(shell)
        made += [obj, shell]
        for margin in (upper, lower):
            if margin is not None:
                film = _tear_film(margin, center_mm, sign, tear)
                if film is not None:
                    made.append(film)
    return made


SCLERA_RGB = (0.70, 0.665, 0.62, 1.0)  # a healthy sclera is not white paint: about this bright in linear light, a little warm
HAIR_DARKER = (0.0, 0.45, 0.95, 0.5)  # by strand kind: scalp, brow, lash, pubic


def build_hair(data, melanin=0.62, redness=0.45):
    """Hair curves from `hair.npz`: points (mm, anatomy frame), counts per strand, radius per point (mm)."""
    counts = numpy.asarray(data["counts"], dtype=numpy.int32)
    if not len(counts):
        return None
    curves = bpy.data.hair_curves.new("Hair")
    curves.add_curves(counts.tolist())
    p = numpy.asarray(data["points"], dtype=numpy.float64)
    world = p[:, [0, 2, 1]] * numpy.array([0.001, -0.001, 0.001])
    curves.attributes["position"].data.foreach_set("vector", world.astype(numpy.float32).ravel())
    radius = curves.attributes.get("radius") or curves.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", (numpy.asarray(data["radius"], dtype=numpy.float64) * 0.001).astype(numpy.float32))
    # brows, lashes and pubic hair are darker than the head's hair of the same person
    dark = numpy.array(HAIR_DARKER, dtype=numpy.float32)[numpy.asarray(data["kind"], dtype=numpy.int64)]
    curves.attributes.new("darker", "FLOAT", "CURVE").data.foreach_set("value", dark)
    material = bpy.data.materials.new("Hair")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    shader = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    shader.parametrization = "MELANIN"
    attribute = tree.nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "GEOMETRY"
    attribute.attribute_name = "darker"
    mix = tree.nodes.new("ShaderNodeMapRange")
    mix.clamp = True
    mix.inputs["To Min"].default_value = melanin
    mix.inputs["To Max"].default_value = 1.0
    tree.links.new(attribute.outputs["Fac"], mix.inputs["Value"])
    tree.links.new(mix.outputs["Result"], shader.inputs["Melanin"])
    shader.inputs["Melanin Redness"].default_value = redness
    shader.inputs["Roughness"].default_value = 0.28
    shader.inputs["Radial Roughness"].default_value = 0.35
    shader.inputs["Coat"].default_value = 0.15
    shader.inputs["IOR"].default_value = 1.55
    shader.inputs["Random Color"].default_value = 0.15
    tree.links.new(shader.outputs[0], out.inputs["Surface"])
    curves.materials.append(material)
    obj = bpy.data.objects.new("Hair", curves)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _framed_m(camera, target):
    """How wide the picture is at the target, in metres."""
    distance = (camera.matrix_world.translation - target).length
    return distance * camera.data.sensor_width / camera.data.lens


def _rig(scene, camera, target, rig, scale):
    """The lights of `rig` in the camera's frame (right, up and the way it looks), scaled by `scale`; the rig grows with the picture, so a whole body is lit as evenly as a face."""
    made = []
    reach = max(1.0, _framed_m(camera, target) / 0.6)
    right = camera.matrix_world.to_quaternion() @ Vector((1, 0, 0))
    up = camera.matrix_world.to_quaternion() @ Vector((0, 1, 0))
    back = camera.matrix_world.to_quaternion() @ Vector((0, 0, 1))  # from the target toward the camera
    for index, (kind, size, distance, azimuth, elevation, share) in enumerate(RIG_LIGHTS[rig]):
        az, el = math.radians(azimuth), math.radians(elevation)
        direction = (back * math.cos(az) + right * math.sin(az)) * math.cos(el) + up * math.sin(el)
        data = bpy.data.lights.new(f"{rig}.{index}", "AREA")
        size, distance = size * reach, distance * reach
        data.shape, data.size = "DISK", size  # a round source: what a wet eye shows of it is a round catchlight
        data.energy = 400.0 * share * scale * size * size * 1.2732  # the rig's shares are of a square this wide: a disk has pi/4 of its area
        data.color = (1.0, 1.0, 1.0)
        obj = bpy.data.objects.new(f"{rig}.{index}", data)
        scene.collection.objects.link(obj)
        obj.location = target + direction * distance
        obj.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        made.append(obj)
    return made


def _remove(objects):
    for obj in objects:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data.users == 0:
            bpy.data.lights.remove(data)


def _render_array(scene, width, height, samples, seed, path):
    """One Cycles render as float linear RGB (height, width, 3), top row first."""
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = width, height, 100
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    settings = scene.render.image_settings
    settings.file_format, settings.color_mode, settings.color_depth = "OPEN_EXR", "RGB", "32"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        buffer = numpy.empty(width * height * image.channels, dtype=numpy.float32)
        image.pixels.foreach_get(buffer)
    finally:
        bpy.data.images.remove(image)
    pixels = buffer.reshape(height, width, image.channels if False else -1)
    return pixels[::-1, :, :3].copy()


def _srgb(linear):
    c = numpy.clip(linear, 0.0, 1.0)
    return numpy.where(c <= 0.0031308, 12.92 * c, 1.055 * numpy.power(c, 1 / 2.4) - 0.055)


def _write_png(path, linear):
    image = bpy.data.images.new("out", linear.shape[1], linear.shape[0], alpha=False)
    image.colorspace_settings.name = "sRGB"
    srgb = _srgb(linear)
    rgba = numpy.concatenate([srgb[::-1], numpy.ones(srgb.shape[:2] + (1,))], axis=2).astype(numpy.float32)
    image.pixels.foreach_set(rgba.ravel())
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)


def calibrate_rig(scene, camera, target, rig, folder, size=96, samples=48):
    """Scales the rig so a white diffuse card at the target facing the camera reads 1.0 (mean over its middle); returns (scale, reading before)."""
    card = bpy.data.meshes.new("Card")
    half = 0.75 * _framed_m(camera, target)  # the card fills the picture: a small one reads the black beside it too
    forward = camera.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    right = camera.matrix_world.to_quaternion() @ Vector((1, 0, 0))
    up = camera.matrix_world.to_quaternion() @ Vector((0, 1, 0))
    corners = [target + (-right - up) * half, target + (right - up) * half, target + (right + up) * half, target + (-right + up) * half]
    card.from_pydata([tuple(c) for c in corners], [], [(0, 1, 2, 3)])
    material = bpy.data.materials.new("Card")
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    card.materials.append(material)
    obj = bpy.data.objects.new("Card", card)
    scene.collection.objects.link(obj)
    # everything but the card: hair in front of it would read as a dim rig and the picture would come out overexposed
    hidden = [o for o in scene.objects if o.type in ("MESH", "CURVES") and o != obj]
    for o in hidden:
        o.hide_render = True
    lights = _rig(scene, camera, target, rig, 1.0)
    keep = (scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples)
    pixels = _render_array(scene, size, size, samples, 1, folder / f"_card_{rig}.exr")
    mid = pixels[size // 3:2 * size // 3, size // 3:2 * size // 3]
    reading = float(mid.mean())
    _remove(lights)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(card)
    for o in hidden:
        o.hide_render = False
    scene.render.resolution_x, scene.render.resolution_y, scene.cycles.samples = keep
    return 1.0 / max(reading, 1e-6), reading


def render_human(context, arguments):
    spec = _spec(arguments)
    started = time.perf_counter()
    folder = context.workspace / "uploads" / spec["uploads"]
    mesh_path = context.resolve_input(f"uploads/{spec['uploads']}/{spec['mesh']}", {".npz"})
    mesh = dict(numpy.load(mesh_path))
    job_dir = context.workspace / "jobs" / context.job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    context.progress(0.02, "Building the scene")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.scale_length = "METRIC", 1.0
    configure_cycles_device(scene)
    cycles = scene.cycles
    cycles.use_adaptive_sampling, cycles.use_denoising = False, False
    cycles.max_bounces, cycles.diffuse_bounces, cycles.glossy_bounces = spec["bounces"], spec["bounces"], 4
    cycles.transmission_bounces, cycles.transparent_max_bounces = 8, 8
    cycles.pixel_filter_type, cycles.filter_width = "BLACKMAN_HARRIS", 1.5
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look, scene.view_settings.exposure, scene.view_settings.gamma = "None", 0.0, 1.0
    scene.render.film_transparent = False
    world = bpy.data.worlds.new("Black")
    world.use_nodes = True
    # a soft room around the subject: wet surfaces at a glancing angle reflect it, and black would draw a black line round the iris
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.32, 0.31, 0.30, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.25
    scene.world = world

    obj, tiles = build_mesh(mesh, spec["window"])
    for tile in range(tiles):
        maps = {}
        for kind in MAPS:
            path = folder / f"{kind}_{tile}.npy"
            if path.is_file():
                context.resolve_input(f"uploads/{spec['uploads']}/{path.name}", {".npy"})
                maps[kind] = numpy.load(path)
        obj.data.materials.append(skin_material(f"skin.{tile}", maps))
    hair_file = folder / "hair.npz"
    hair_data = None
    if hair_file.is_file():
        context.resolve_input(f"uploads/{spec['uploads']}/hair.npz", {".npz"})
        hair_data = numpy.load(hair_file)
        build_hair(hair_data, spec["hairMelanin"], spec["hairRedness"])
    if spec["eye"] is not None:
        has_lids = hair_data is not None and "eye_upper" in hair_data
        build_eyes(spec["eye"], spec["irisColor"], hair_data["eye_upper"] if has_lids else None, hair_data["eye_lower"] if has_lids else None)
    camera, target = _camera(scene, spec)
    bpy.context.view_layer.update()
    scale, reading = calibrate_rig(scene, camera, target, spec["rig"], job_dir)
    _rig(scene, camera, target, spec["rig"], scale)

    frames, total = spec["frames"], numpy.zeros((spec["height"], spec["width"], 3), dtype=numpy.float64)
    seconds = []
    for k in range(frames):
        context.check_cancelled()
        t0 = time.perf_counter()
        total += _render_array(scene, spec["width"], spec["height"], spec["samplesPerFrame"], spec["seed"] + k, job_dir / "_frame.exr")
        seconds.append(time.perf_counter() - t0)
        context.progress(0.1 + 0.85 * (k + 1) / frames, f"Frame {k + 1} of {frames}: {spec['samplesPerFrame'] * (k + 1)} samples, {seconds[-1]:.2f} s")
    mean = (total / frames).astype(numpy.float32)
    numpy.save(job_dir / f"{spec['name']}.npy", mean)
    _write_png(job_dir / f"{spec['name']}.png", mean)
    png = job_dir / f"{spec['name']}.png"
    return {
        "files": [{"name": f"jobs/{context.job_id}/{spec['name']}.png", "mime": "image/png", "size": png.stat().st_size}],
        "png": f"jobs/{context.job_id}/{spec['name']}.png", "linear": f"jobs/{context.job_id}/{spec['name']}.npy",
        "rig": spec["rig"], "rigScale": scale, "cardReading": reading, "frames": frames, "samplesPerFrame": spec["samplesPerFrame"],
        "samples": frames * spec["samplesPerFrame"], "secondsPerFrame": seconds, "secondsPerFrameMedian": float(numpy.median(seconds)),
        "device": scene.cycles.device, "width": spec["width"], "height": spec["height"], "seconds": time.perf_counter() - started,
    }


# ------------------------------------------------------------------------------------------------------------ Cycles calibration

def _calibration_plane(half_m=0.1):
    mesh = bpy.data.meshes.new("Plane")
    mesh.from_pydata([(-half_m, -half_m, 0), (half_m, -half_m, 0), (half_m, half_m, 0), (-half_m, half_m, 0)], [], [(0, 1, 2, 3)])
    material = bpy.data.materials.new("Calibration")
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    bsdf.inputs["Subsurface Weight"].default_value = 1.0
    bsdf.inputs["Subsurface Scale"].default_value = 0.001
    bsdf.inputs["Subsurface IOR"].default_value = SKIN_IOR
    bsdf.inputs["Subsurface Anisotropy"].default_value = SSS_ANISOTROPY
    bsdf.inputs["IOR"].default_value = SKIN_IOR
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 1.0
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Plane", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return bsdf


def _ortho_camera(scene, width_mm):
    data = bpy.data.cameras.new("Top")
    data.type, data.ortho_scale = "ORTHO", width_mm / 1000.0
    obj = bpy.data.objects.new("Top", data)
    scene.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 0.2)
    scene.camera = obj


def _fresh_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_device(scene)
    scene.cycles.use_adaptive_sampling, scene.cycles.use_denoising = False, False
    scene.cycles.max_bounces, scene.cycles.diffuse_bounces = 12, 12
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.cycles.pixel_filter_type, scene.cycles.filter_width = "BLACKMAN_HARRIS", 1.5
    return scene


def calibrate_cycles(folder, albedos, triples, *, furnace_samples=256, pencil_px=1200, pencil_mm=12.0, pencil_samples=2048):
    """Cycles' Random Walk (Skin) as measured. `albedos`: Base Colors (grey) rendered flat under a uniform white world with no specular: the
    reading is the albedo Cycles gives. `triples`: ((a_r, a_g, a_b), (r_r, r_g, r_b)) Base Color and Radius (mm) per channel: a pencil of light
    (a 0.12 mm emissive disc 0.05 mm above the surface, in an otherwise black world) on the plane seen from above, the float image's radial
    mean per channel (mm bins) is returned as the profile. Returns {"furnace": [(a, reading)], "profiles": [{"albedo", "radius", "r_mm", "mean"}]}."""
    from pathlib import Path
    folder = Path(folder)
    scene = _fresh_scene()
    bsdf = _calibration_plane()
    _ortho_camera(scene, 40.0)
    world = bpy.data.worlds.new("White")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world
    furnace = []
    for a in albedos:
        bsdf.inputs["Base Color"].default_value = (a, a, a, 1.0)
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 1.0, 1.0)
        pixels = _render_array(scene, 48, 48, furnace_samples, 3, folder / "_furnace.exr")
        furnace.append((float(a), float(pixels[16:32, 16:32].mean())))
    # the pencil
    # a soft room around the subject: wet surfaces at a glancing angle reflect it, and black would draw a black line round the iris
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.32, 0.31, 0.30, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.25
    disc = bpy.data.meshes.new("Disc")
    steps = 24
    ring = [(0.00012 * math.cos(2 * math.pi * i / steps), 0.00012 * math.sin(2 * math.pi * i / steps), 0.00005) for i in range(steps)]
    disc.from_pydata(ring, [], [tuple(reversed(range(steps)))])  # the normal points down: it lights the skin
    emission = bpy.data.materials.new("Pencil")
    emission.use_nodes = True
    nodes = emission.node_tree
    for n in list(nodes.nodes):
        nodes.nodes.remove(n)
    emit = nodes.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 3.0e5
    out = nodes.nodes.new("ShaderNodeOutputMaterial")
    nodes.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    disc.materials.append(emission)
    obj = bpy.data.objects.new("Pencil", disc)
    scene.collection.objects.link(obj)
    _ortho_camera(scene, pencil_mm)
    profiles = []
    centre = pencil_px / 2.0
    yy, xx = numpy.meshgrid(numpy.arange(pencil_px) + 0.5, numpy.arange(pencil_px) + 0.5, indexing="ij")
    radius_mm = numpy.hypot(xx - centre, yy - centre) * pencil_mm / pencil_px
    edges = numpy.geomspace(0.1, pencil_mm / 2.0, 41)
    for albedo, radius in triples:
        bsdf.inputs["Base Color"].default_value = (*albedo, 1.0)
        bsdf.inputs["Subsurface Radius"].default_value = tuple(radius)
        pixels = _render_array(scene, pencil_px, pencil_px, pencil_samples, 5, folder / "_pencil.exr")
        which = numpy.digitize(radius_mm.ravel(), edges) - 1
        valid = (which >= 0) & (which < len(edges) - 1)
        mean = numpy.stack([numpy.bincount(which[valid], weights=pixels[:, :, c].ravel()[valid], minlength=len(edges) - 1)[:len(edges) - 1] /
                            numpy.maximum(numpy.bincount(which[valid], minlength=len(edges) - 1)[:len(edges) - 1], 1) for c in range(3)])
        profiles.append({"albedo": list(albedo), "radius": list(radius), "r_mm": numpy.sqrt(edges[:-1] * edges[1:]).tolist(), "mean": mean.tolist()})
    return {"furnace": furnace, "profiles": profiles, "device": scene.cycles.device}
