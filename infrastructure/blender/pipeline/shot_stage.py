"""Render a staged shot's previz from its camera over every frame: depth and clay videos, both ends' stills, the camera facts.

The app stages the whole shot in metres and sends one spec: the set's pieces, every person as a mannequin of COCO-18 joints per
frame, and the camera's keys. The set is built once and everything that moves is keyed on every frame (no handlers, no
per-frame rebuilds), so each video is one animation render. The depth video maps near-white to far-black like `render_set`'s
plate, so a 1.78 m pilot and an 18 m machine keep their relative size in every frame. No model, no randomness, no host state
beyond the job directory.
"""

from contextlib import contextmanager
import json
import math

import bpy
from mathutils import Matrix, Quaternion, Vector

from server.context import JobCancelled

from .set_stage import _aim, _assign_depth, _blender_point, _material, _number, _restore, _vec


MAX_EDGE = 4096
MAX_FRAMES = 720
MAX_PIECES = 256
MAX_PEOPLE = 12
JOINTS = 18
ENDS = ("first", "last")
# pieces that are one block of their size; the others are built from parts
BLOCKS = frozenset({"box", "lockers", "console", "bench", "seat", "vehicle", "wall", "crate"})
KINDS = BLOCKS | {"door", "cylinder", "rail", "cable", "platform", "stairs", "ladder", "humanoid"}
LINEAR = 1  # BEZT_IPO_LIN: foreach_set writes an enum's raw value

COCO = (
    "nose", "neck", "shoulder R", "elbow R", "wrist R", "shoulder L", "elbow L", "wrist L", "hip R", "knee R", "ankle R",
    "hip L", "knee L", "ankle L", "eye R", "eye L", "ear R", "ear L",
)
# a mannequin's limbs: from, to, radius across and front to back as shares of the person's height, and for the torso the line
# its width lies along, so a flat chest faces where the body does
LIMBS = (
    ("upper arm R", "shoulder R", "elbow R", 0.06, 0.06, None),
    ("forearm R", "elbow R", "wrist R", 0.045, 0.045, None),
    ("upper arm L", "shoulder L", "elbow L", 0.06, 0.06, None),
    ("forearm L", "elbow L", "wrist L", 0.045, 0.045, None),
    ("thigh R", "hip R", "knee R", 0.06, 0.06, None),
    ("shin R", "knee R", "ankle R", 0.045, 0.045, None),
    ("thigh L", "hip L", "knee L", 0.06, 0.06, None),
    ("shin L", "knee L", "ankle L", 0.045, 0.045, None),
    ("torso", "hips", "shoulders", 0.11, 0.07, ("shoulder R", "shoulder L")),
    ("neck", "neck", "head", 0.035, 0.035, None),
)
BALLS = (("head", "head", 0.07), ("hand R", "hand R", 0.03), ("hand L", "hand L", 0.03), ("foot R", "ankle R", 0.035), ("foot L", "ankle L", 0.035))


def _whole(value, name, low, high):
    number = _number(value, name, low, high)
    if number != int(number):
        raise ValueError(f"spec.{name} must be a whole number")
    return int(number)


def _validate(spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    width = int(_number(spec.get("width"), "width", 16, MAX_EDGE))
    height = int(_number(spec.get("height"), "height", 16, MAX_EDGE))
    fps = _number(spec.get("fps"), "fps", 1, 60)
    frames = _whole(spec.get("frames"), "frames", 1, MAX_FRAMES)
    near = _number(spec.get("nearM"), "nearM", 0.01, 1000)
    far = _number(spec.get("farM"), "farM", near + 0.1, 5000)

    camera = spec.get("camera")
    if not isinstance(camera, dict):
        raise ValueError("spec.camera must be an object")
    sensor = _number(camera.get("sensorMm"), "camera.sensorMm", 4, 100)
    keys = camera.get("keys")
    if not isinstance(keys, list) or not 1 <= len(keys) <= frames:
        raise ValueError(f"spec.camera.keys must be a list of 1 to {frames} keys")
    clean_keys = []
    for index, key in enumerate(keys):
        name = f"camera.keys[{index}]"
        if not isinstance(key, dict):
            raise ValueError(f"spec.{name} must be an object")
        frame = _whole(key.get("frame"), f"{name}.frame", 0, frames - 1)
        if clean_keys and frame <= clean_keys[-1]["frame"]:
            raise ValueError(f"spec.{name}.frame must come after the key before it")
        position = _vec(key.get("position"), f"{name}.position", 10000)
        target = _vec(key.get("target"), f"{name}.target", 10000)
        if position == target:
            raise ValueError(f"spec.{name}.target must differ from its position")
        lens = _number(key.get("lensMm"), f"{name}.lensMm", 4, 300)
        clean_keys.append({"frame": frame, "position": list(position), "target": list(target), "lensMm": lens})

    floor = spec.get("floor")
    if not isinstance(floor, dict):
        raise ValueError("spec.floor must be an object")
    floor_width = _number(floor.get("widthM"), "floor.widthM", 1, 10000)
    floor_depth = _number(floor.get("depthM"), "floor.depthM", 1, 10000)

    pieces = spec.get("pieces")
    if not isinstance(pieces, list) or len(pieces) > MAX_PIECES:
        raise ValueError(f"spec.pieces must be a list of at most {MAX_PIECES}")
    clean_pieces = []
    for index, piece in enumerate(pieces):
        name = f"pieces[{index}]"
        if not isinstance(piece, dict):
            raise ValueError(f"spec.{name} must be an object")
        kind = piece.get("kind")
        if kind not in KINDS:
            raise ValueError(f"spec.{name}.kind must be one of {', '.join(sorted(KINDS))}")
        size = _vec(piece.get("size"), f"{name}.size", 1000)
        if min(size) <= 0:
            raise ValueError(f"spec.{name}.size must be positive")
        clean_pieces.append({
            "id": str(piece.get("id", index))[:200],
            "kind": kind,
            "center": _vec(piece.get("center"), f"{name}.center", 10000),
            "size": size,
            "yaw": math.radians(_number(piece.get("yawDeg", 0), f"{name}.yawDeg", -3600, 3600)),
            "solid": bool(piece.get("solid", True)),
        })

    people = spec.get("people")
    if not isinstance(people, list) or len(people) > MAX_PEOPLE:
        raise ValueError(f"spec.people must be a list of at most {MAX_PEOPLE}")
    clean_people = []
    for index, person in enumerate(people):
        name = f"people[{index}]"
        if not isinstance(person, dict):
            raise ValueError(f"spec.{name} must be an object")
        rows = person.get("joints")
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_FRAMES:
            raise ValueError(f"spec.{name}.joints must be a list of 1 to {MAX_FRAMES} rows")
        clean_rows = []
        for row_index, row in enumerate(rows):
            row_name = f"{name}.joints[{row_index}]"
            if not isinstance(row, list) or len(row) != JOINTS * 3:
                raise ValueError(f"spec.{row_name} must be {JOINTS * 3} numbers")
            clean_rows.append([_number(value, row_name, -10000, 10000) for value in row])
        clean_people.append({
            "id": str(person.get("id", index))[:200],
            "height": _number(person.get("heightM"), f"{name}.heightM", 0.3, 30),
            "stride": _whole(person.get("stride"), f"{name}.stride", 1, MAX_FRAMES),
            "rows": clean_rows,
        })

    render = spec.get("render") if isinstance(spec.get("render"), dict) else {}
    stills = render.get("stills", [])
    if not isinstance(stills, list) or any(end not in ENDS for end in stills):
        raise ValueError("spec.render.stills must list first and/or last")
    samples = _number(render.get("samples", 4), "render.samples", 0, 100000)
    return {
        "width": width, "height": height, "fps": fps, "frames": frames, "near": near, "far": far,
        "sensor": sensor, "keys": clean_keys, "floor_width": floor_width, "floor_depth": floor_depth,
        "pieces": clean_pieces, "people": clean_people,
        "depth_video": bool(render.get("depthVideo", True)), "clay_video": bool(render.get("clayVideo", True)),
        "stills": [end for end in ENDS if end in stills], "lineart": bool(render.get("lineartStills", False)),
        "samples": int(round(min(64, max(1, samples)))),
        "crf": _number(render.get("crf", 18), "render.crf", 0, 51),
        "video_scale": _number(render.get("videoScale", 1), "render.videoScale", 0.05, 1),
    }


class _Parts:
    """One mesh gathered part by part in its object's own frame: x across its front, y front to back (the front at -y), z up
    from its base. Faces wind counter-clockwise seen from outside, so the clay shading and the outlines read the right side."""

    def __init__(self):
        self.verts = []
        self.faces = []
        self.smooth = []

    def _add(self, verts, flat=(), smooth=()):
        base = len(self.verts)
        self.verts.extend(verts)
        for faces, flag in ((flat, False), (smooth, True)):
            for face in faces:
                self.faces.append(tuple(base + index for index in face))
                self.smooth.append(flag)

    def quad(self, corners):
        self._add(corners, flat=[(0, 1, 2, 3)])

    def box(self, x0, x1, y0, y1, z0, z1):
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            return
        self._add(
            [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            flat=[(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
        )

    def ramp(self, x0, x1, y0, y1, top):
        """A wedge rising from the floor at its front (y0) to `top` at its back (y1): a flight of stairs as depth sees it."""
        self._add(
            [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (x1, y1, top), (x0, y1, top)],
            flat=[(0, 3, 2, 1), (0, 1, 4, 5), (2, 3, 5, 4), (1, 2, 4), (3, 0, 5)],
        )

    def cylinder(self, z0, z1, rx, ry, segments=24, smooth=False):
        ring = [(math.cos(math.tau * i / segments), math.sin(math.tau * i / segments)) for i in range(segments)]
        sides = [(i, (i + 1) % segments, segments + (i + 1) % segments, segments + i) for i in range(segments)]
        caps = [tuple(reversed(range(segments))), tuple(range(segments, 2 * segments))]
        verts = [(rx * c, ry * s, z) for z in (z0, z1) for c, s in ring]
        self._add(verts, flat=caps if smooth else caps + sides, smooth=sides if smooth else ())

    def sphere(self, radius, segments=16, rings=8):
        verts = [(0, 0, -radius)]
        for r in range(1, rings):
            phi = math.pi * r / rings - math.pi / 2
            verts.extend(
                (radius * math.cos(phi) * math.cos(math.tau * i / segments), radius * math.cos(phi) * math.sin(math.tau * i / segments), radius * math.sin(phi))
                for i in range(segments)
            )
        verts.append((0, 0, radius))
        top = len(verts) - 1

        def at(r, i):
            return 1 + (r - 1) * segments + i % segments

        faces = [(0, at(1, i + 1), at(1, i)) for i in range(segments)]
        faces += [(at(r, i), at(r, i + 1), at(r + 1, i + 1), at(r + 1, i)) for r in range(1, rings - 1) for i in range(segments)]
        faces += [(at(rings - 1, i), at(rings - 1, i + 1), top) for i in range(segments)]
        self._add(verts, smooth=faces)


def _mesh(name, parts):
    mesh = bpy.data.meshes.new(name[:63])
    mesh.from_pydata(parts.verts, [], parts.faces)
    if any(parts.smooth):
        mesh.polygons.foreach_set("use_smooth", parts.smooth)
    mesh.update()
    return mesh


def _object(scene, name, mesh, material):
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name[:63], mesh)
    scene.collection.objects.link(obj)
    return obj


def _side_span(side, inner, outer):
    """An x range from `inner` to `outer` metres off the centre line, on the right (+1) or left (-1)."""
    a, b = side * inner, side * outer
    return min(a, b), max(a, b)


def _humanoid(parts, w, h, d):
    """A standing figure of height h from blocks, in the proportions of the app's `humanoidParts`: legs, pelvis, torso,
    shoulders, hanging arms, neck, head and a backpack behind, so an 18 m machine reads as a standing mech. The torso is w wide
    and the arms hang outside it; torso and backpack share the depth, so the whole figure stays within d."""
    hw = w / 2
    leg_w, leg_d = 0.22 * w, 0.6 * d
    for side in (-1, 1):
        x = side * 0.25 * w
        parts.box(x - leg_w / 2, x + leg_w / 2, -leg_d / 2, leg_d / 2, 0, 0.46 * h)
    parts.box(-0.38 * w, 0.38 * w, -0.4 * d, 0.3 * d, 0.44 * h, 0.52 * h)  # pelvis
    parts.box(-hw, hw, -0.5 * d, 0.3 * d, 0.5 * h, 0.8 * h)  # torso, 0.3 h tall
    parts.box(-0.35 * w, 0.35 * w, 0.3 * d, 0.5 * d, 0.55 * h, 0.78 * h)  # backpack
    arm = 0.14 * w
    for side in (-1, 1):
        parts.box(*_side_span(side, hw - 0.04 * w, hw + arm + 0.02 * w), -0.32 * d, 0.22 * d, 0.72 * h, 0.8 * h)  # shoulder
        parts.box(*_side_span(side, hw, hw + arm), -0.25 * d, 0.15 * d, 0.56 * h, 0.72 * h)  # upper arm
        parts.box(*_side_span(side, hw + 0.01 * w, hw + arm - 0.01 * w), -0.3 * d, 0.1 * d, 0.4 * h, 0.56 * h)  # forearm
    parts.box(-0.12 * w, 0.12 * w, -0.25 * d, 0.1 * d, 0.8 * h, 0.89 * h)  # neck
    parts.box(-0.2 * w, 0.2 * w, -0.35 * d, 0.1 * d, 0.89 * h, h)  # head, 0.11 h


def _piece_parts(kind, w, h, d):
    """A piece's geometry from its kind and size (w across its front, h tall, d front to back), standing on z = 0."""
    parts = _Parts()
    hw, hd = w / 2, d / 2
    if kind == "cylinder":
        parts.cylinder(0, h, min(w, d) / 2, min(w, d) / 2)
    elif kind == "door":
        # a doorway: two posts and a lintel around an opening up to 1 m wide and 2.1 m tall
        opening, top = min(1.0, w * 0.8), min(2.1, h * 0.95)
        parts.box(-hw, -opening / 2, -hd, hd, 0, h)
        parts.box(opening / 2, hw, -hd, hd, 0, h)
        parts.box(-opening / 2, opening / 2, -hd, hd, top, h)
    elif kind == "rail":
        # a bar at 1.1 m on posts at most 1.5 m apart along w
        top, post, post_d = min(1.1, h), min(0.05, w / 4), min(0.05, d)
        bar, bar_d = min(0.06, top), min(0.06, d)
        parts.box(-hw, hw, -bar_d / 2, bar_d / 2, top - bar, top)
        spans = max(1, math.ceil((w - post) / 1.5 - 1e-9))
        for i in range(spans + 1):
            x = -hw + post / 2 + (w - post) * i / spans
            parts.box(x - post / 2, x + post / 2, -post_d / 2, post_d / 2, 0, h)
    elif kind == "cable":
        parts.box(-hw, hw, -hd, hd, 0, 0.1)
    elif kind == "platform":
        # a deck 0.3 m thick with its top at h, on four legs
        deck, leg = min(0.3, h), min(0.3, w / 6, d / 6)
        parts.box(-hw, hw, -hd, hd, h - deck, h)
        for sx in (-1, 1):
            for sy in (-1, 1):
                x, y = sx * (hw - leg / 2), sy * (hd - leg / 2)
                parts.box(x - leg / 2, x + leg / 2, y - leg / 2, y + leg / 2, 0, h - deck)
    elif kind == "stairs":
        parts.ramp(-hw, hw, -hd, hd, h)
    elif kind == "ladder":
        # two rails and a rung every 0.3 m up to h
        rail, depth = min(0.06, w / 4), min(0.06, d)
        for x in (-hw, hw - rail):
            parts.box(x, x + rail, -depth / 2, depth / 2, 0, h)
        for i in range(1, int(h / 0.3 + 1e-6) + 1):
            z = i * 0.3
            parts.box(-hw + rail, hw - rail, -0.02, 0.02, z - 0.02, z + 0.02)
    elif kind == "humanoid":
        _humanoid(parts, w, h, d)
    else:
        parts.box(-hw, hw, -hd, hd, 0, h)
    return parts


def _world(name, color, strength):
    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    world.color = color[:3]
    tree = world.node_tree
    background = tree.nodes.get("Background") or tree.nodes.new("ShaderNodeBackground")
    if not background.outputs["Background"].links:
        output = tree.nodes.get("World Output") or tree.nodes.new("ShaderNodeOutputWorld")
        tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    background.inputs["Color"].default_value = color
    background.inputs["Strength"].default_value = strength
    return world


def _stage(scene, spec):
    """Cycles on the configured device, the floor and the lights of `render_set`, and two worlds: its clay one and black for depth (the sky
    is as far as it gets). Returns (clay world, depth world)."""
    from .body_common import configure_cycles_device
    configure_cycles_device(scene)
    cycles = scene.cycles
    cycles.samples = spec["samples"]
    cycles.use_denoising = False
    cycles.use_adaptive_sampling = False
    cycles.seed = 0
    # clay reads from a bounce or two of light, not twelve: it keeps a frame well under a second on the CPU
    cycles.max_bounces = 3
    cycles.diffuse_bounces = 2
    cycles.glossy_bounces = 1
    cycles.transmission_bounces = 0
    cycles.volume_bounces = 0
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    render = scene.render
    render.use_persistent_data = True  # between frames only what moved is synced again
    render.resolution_percentage = 100
    render.film_transparent = False
    render.dither_intensity = 0  # no noise added over the depth values
    render.use_file_extension = True
    render.fps = max(1, round(spec["fps"]))
    render.fps_base = render.fps / spec["fps"]
    render.line_thickness_mode = "ABSOLUTE"
    render.line_thickness = 1.2
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.frame_start = 1
    scene.frame_end = spec["frames"]
    scene.frame_step = 1

    clay_world = _world("ShotWorld", (0.08, 0.09, 0.11, 1), 0.35)
    depth_world = _world("ShotDepthWorld", (0, 0, 0, 1), 0)
    scene.world = clay_world

    half_x, half_y = max(200.0, spec["floor_width"] * 4) / 2, max(200.0, spec["floor_depth"] * 4) / 2
    floor = _Parts()
    floor.quad([(-half_x, -half_y, 0), (half_x, -half_y, 0), (half_x, half_y, 0), (-half_x, half_y, 0)])
    _object(scene, "Floor", _mesh("Floor", floor), _material("FloorClay", 0.24, 0.9))

    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 3.5
    sun.angle = math.radians(3)
    sun_object = bpy.data.objects.new("Sun", sun)
    scene.collection.objects.link(sun_object)
    sun_object.rotation_euler = (math.radians(55), 0, math.radians(35))

    fill = bpy.data.lights.new("Fill", "AREA")
    fill.energy = 900
    fill.size = max(4.0, min(spec["floor_width"], spec["floor_depth"]) / 3)
    fill_object = bpy.data.objects.new("Fill", fill)
    scene.collection.objects.link(fill_object)
    fill_object.location = (spec["floor_width"] / 3, -spec["floor_depth"] / 3, max(4.0, spec["floor_width"] / 4))
    _aim(fill_object, Vector((0, 0, 0)))
    return clay_world, depth_world


def _pieces(scene, spec):
    solid = _material("SolidClay", 0.38, 0.75)
    prop = _material("PropClay", 0.5, 0.7)
    for piece in spec["pieces"]:
        w, h, d = piece["size"]
        name = piece["id"] or piece["kind"]
        obj = _object(scene, name, _mesh(name, _piece_parts(piece["kind"], w, h, d)), solid if piece["solid"] else prop)
        obj.location = _blender_point(piece["center"])
        # yaw turns the piece about the app's y (Blender's z): its front, local -y, ends up along (sin θ, -cos θ) in Blender's
        # x/y, which is (sin θ, 0, -cos θ) in the app's world, the forward the stage states for a yaw
        obj.rotation_euler = (0, 0, piece["yaw"])


def _curves(owner):
    """An ID's F-curves: its action slot's channel bag (layered actions)."""
    data = owner.animation_data
    action = data.action if data else None
    if action is None:
        return None
    from bpy_extras import anim_utils
    bag = anim_utils.action_get_channelbag_for_slot(action, data.action_slot)
    return bag.fcurves if bag else None


def _bake(owner, path, index, values):
    """Key one channel on every rendered frame (Blender frames 1..n) in a single write: keyframe_insert makes the curve in
    the layered action, then every point is filled at once and held linear."""
    try:
        owner.keyframe_insert(path, index=index, frame=1)
    except TypeError:  # a single-valued property takes no index (Blender 5); its curve's index is 0
        owner.keyframe_insert(path, frame=1)
    curves = _curves(owner)
    curve = curves.find(path, index=index) if curves is not None else None
    if curve is None:
        raise RuntimeError(f"Blender made no curve for {owner.name} {path}[{index}]")
    points = curve.keyframe_points
    if len(values) > 1:
        points.add(len(values) - 1)
    co = [0.0] * (2 * len(values))
    co[0::2] = [float(frame) for frame in range(1, len(values) + 1)]
    co[1::2] = values
    points.foreach_set("co", co)
    points.foreach_set("interpolation", [LINEAR] * len(values))
    curve.update()


def _hold_linear(owner):
    for curve in _curves(owner) or ():
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"
        curve.update()


def _row_at(rows, stride, frame):
    """A mannequin's joints at a frame: row i is frame i * stride, linear between rows, the last row held."""
    position = frame / stride
    index = int(position)
    if index >= len(rows) - 1:
        return rows[-1]
    t = position - index
    if t == 0:
        return rows[index]
    return [a + (b - a) * t for a, b in zip(rows[index], rows[index + 1])]


def _body(row, height):
    """Every point a mannequin is built from, in Blender's frame: the COCO joints plus the torso's ends, the head's centre
    (between the nose and the ears) and the hands a little past the wrists."""
    points = {name: Vector(_blender_point(row[index * 3:index * 3 + 3])) for index, name in enumerate(COCO)}
    points["shoulders"] = (points["shoulder R"] + points["shoulder L"]) / 2
    points["hips"] = (points["hip R"] + points["hip L"]) / 2
    points["head"] = (points["nose"] + points["ear R"] + points["ear L"]) / 3
    for side in ("R", "L"):
        reach = points[f"wrist {side}"] - points[f"elbow {side}"]
        points[f"hand {side}"] = points[f"wrist {side}"] + reach.normalized() * 0.04 * height
    return points


def _orient(direction, across, previous):
    """The turn that lays a limb's local +z along `direction`; with `across`, its local +x toward that line. A limb of no
    length keeps the turn it had."""
    if direction.length < 1e-6:
        return previous.copy() if previous is not None else Quaternion()
    z = direction.normalized()
    if across is not None:
        x = across - z * across.dot(z)
        if x.length > 1e-6:
            x.normalize()
            return Matrix((x, z.cross(x), z)).transposed().to_quaternion()
    return z.to_track_quat("Z", "Y")


def _people(scene, spec):
    """Each mannequin as limb cylinders and joint balls, keyed on every frame: a limb stands at its first joint, turned toward
    the second and stretched to reach it (its mesh is one metre tall), so the clay and the depth follow the pose exactly."""
    material = _material("PersonClay", 0.62, 0.6)
    frames = spec["frames"]
    for index, person in enumerate(spec["people"]):
        height = person["height"]
        label = person["id"] or f"person {index + 1}"
        limbs = []
        for name, start, end, wide, deep, line in LIMBS:
            parts = _Parts()
            parts.cylinder(0, 1, wide * height, deep * height, segments=12, smooth=True)
            obj = _object(scene, f"{label}:{name}", _mesh(f"{label}:{name}", parts), material)
            obj.rotation_mode = "QUATERNION"
            limbs.append((obj, start, end, line))
        balls = []
        for name, point, radius in BALLS:
            parts = _Parts()
            parts.sphere(radius * height)
            balls.append((_object(scene, f"{label}:{name}", _mesh(f"{label}:{name}", parts), material), point))

        limb_tracks = [[[] for _ in range(8)] for _ in limbs]
        ball_tracks = [[[] for _ in range(3)] for _ in balls]
        previous = [None] * len(limbs)
        for frame in range(frames):
            points = _body(_row_at(person["rows"], person["stride"], frame), height)
            for slot, (_obj, start, end, line) in enumerate(limbs):
                a, b = points[start], points[end]
                across = points[line[1]] - points[line[0]] if line else None
                turn = _orient(b - a, across, previous[slot])
                if previous[slot] is not None and turn.dot(previous[slot]) < 0:
                    turn.negate()  # the same turn, kept on the side of the last one
                previous[slot] = turn
                for track, value in zip(limb_tracks[slot], (a.x, a.y, a.z, turn.w, turn.x, turn.y, turn.z, max((b - a).length, 1e-4))):
                    track.append(value)
            for slot, (_obj, point) in enumerate(balls):
                for track, value in zip(ball_tracks[slot], points[point]):
                    track.append(value)

        for (obj, _start, _end, _line), tracks in zip(limbs, limb_tracks):
            for axis in range(3):
                _bake(obj, "location", axis, tracks[axis])
            for axis in range(4):
                _bake(obj, "rotation_quaternion", axis, tracks[3 + axis])
            _bake(obj, "scale", 2, tracks[7])
        for (obj, _point), tracks in zip(balls, ball_tracks):
            for axis in range(3):
                _bake(obj, "location", axis, tracks[axis])


def _camera(scene, spec):
    """The shot camera on its keys: its place, an aim empty and its lens keyed at each key, linear between them, and the camera
    held on the empty by a Track To. The sensor is stated across the frame, as the app's projection reads it."""
    data = bpy.data.cameras.new("ShotCamera")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = spec["sensor"]
    data.clip_start = 0.05
    data.clip_end = 1000
    camera = bpy.data.objects.new("ShotCamera", data)
    target = bpy.data.objects.new("ShotTarget", None)
    scene.collection.objects.link(camera)
    scene.collection.objects.link(target)
    aim = camera.constraints.new("TRACK_TO")
    aim.target = target
    aim.track_axis = "TRACK_NEGATIVE_Z"
    aim.up_axis = "UP_Y"
    for key in spec["keys"]:
        frame = key["frame"] + 1
        camera.location = _blender_point(key["position"])
        target.location = _blender_point(key["target"])
        data.lens = key["lensMm"]
        camera.keyframe_insert("location", frame=frame)
        target.keyframe_insert("location", frame=frame)
        data.keyframe_insert("lens", frame=frame)
    for owner in (camera, target, data):
        _hold_linear(owner)
    scene.camera = camera
    return camera, target


@contextmanager
def _depth(scene, spec, worlds):
    """Every mesh, the people included, on the depth emission of `render_set` over a black sky; no bounces, since nothing is lit."""
    saved = _assign_depth(spec["near"], spec["far"])
    scene.world = worlds[1]
    bounces = scene.cycles.max_bounces
    scene.cycles.max_bounces = 0
    try:
        yield
    finally:
        scene.cycles.max_bounces = bounces
        scene.world = worlds[0]
        _restore(saved)


def _still_format(scene, color_mode):
    settings = scene.render.image_settings
    settings.media_type = "IMAGE"  # Blender 5 lists PNG only for an image
    settings.file_format = "PNG"
    settings.color_mode = color_mode
    settings.color_depth = "8"


def _even(value):
    return max(16, 2 * round(value / 2))


def _video_format(scene, spec):
    """H.264 in an MP4 at the video scale (even sides, as H.264 needs), no audio, a keyframe every 12 frames."""
    settings = scene.render.image_settings
    settings.media_type = "VIDEO"  # Blender 5 lists FFMPEG only for a video
    settings.file_format = "FFMPEG"
    settings.color_mode = "RGB"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format = "MPEG4"
    ffmpeg.codec = "H264"
    ffmpeg.constant_rate_factor = "HIGH" if spec["crf"] <= 18 else "MEDIUM"
    ffmpeg.ffmpeg_preset = "GOOD"
    ffmpeg.gopsize = 12
    ffmpeg.audio_codec = "NONE"
    scene.render.resolution_x = _even(spec["width"] * spec["video_scale"])
    scene.render.resolution_y = _even(spec["height"] * spec["video_scale"])


def _render_video(scene, path, context, label, start, end):
    """One animation render into an MP4. Progress follows the frames as they are written; a cancel lands when the pass ends,
    since a running animation render cannot be stopped from Python."""
    scene.render.filepath = str(path)
    total = scene.frame_end

    def written(rendered, *_rest):
        try:
            context.progress(start + (end - start) * rendered.frame_current / total, f"{label}: frame {rendered.frame_current} of {total}")
        except JobCancelled:
            pass  # checked again once the pass ends

    bpy.app.handlers.render_write.append(written)
    try:
        bpy.ops.render.render(animation=True)
    finally:
        bpy.app.handlers.render_write.remove(written)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Blender did not write {path.name}")


def _render_still(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _outline(scene):
    """Freestyle silhouettes, borders and creases, as `render_set`'s outline pass draws them."""
    settings = scene.view_layers[0].freestyle_settings
    if not settings.linesets:
        settings.linesets.new("Outlines")
    line = settings.linesets[0]
    if line.linestyle is None:
        line.linestyle = bpy.data.linestyles.new("ShotLines")
    line.select_silhouette = True
    line.select_border = True
    line.select_crease = True
    line.linestyle.color = (0.02, 0.02, 0.02)
    line.linestyle.thickness = 1.2


def _stills(scene, spec, context, job_dir, worlds, outputs):
    """Depth, clay and (when asked) the outline pass of the first and last frames, at the full picture size."""
    scene.render.resolution_x = spec["width"]
    scene.render.resolution_y = spec["height"]
    frame_of = {"first": 1, "last": spec["frames"]}
    for index, end in enumerate(spec["stills"]):
        context.progress(0.85 + 0.1 * index / len(spec["stills"]), f"Rendering the {end} frame's stills")
        scene.frame_set(frame_of[end])
        with _depth(scene, spec, worlds):
            _still_format(scene, "BW")
            _render_still(scene, context.resolve_output(f"{job_dir}/{end}-depth.png", {".png"}))
        outputs.append((f"{end}-depth.png", "image/png"))
        _still_format(scene, "RGB")
        _render_still(scene, context.resolve_output(f"{job_dir}/{end}-clay.png", {".png"}))
        outputs.append((f"{end}-clay.png", "image/png"))
        if spec["lineart"]:
            _outline(scene)
            scene.render.use_freestyle = True
            _still_format(scene, "BW")
            try:
                _render_still(scene, context.resolve_output(f"{job_dir}/{end}-lineart.png", {".png"}))
            finally:
                scene.render.use_freestyle = False
            outputs.append((f"{end}-lineart.png", "image/png"))


def _round(values):
    return [round(float(value), 6) for value in values]


def _camera_facts(scene, spec, camera, target):
    """The camera as it was rendered, every frame: place and aim in the app's world (the axis swap is its own inverse), the
    lens, and Blender's own matrix_world (z up), as `render_set` reports it."""
    per_frame = []
    for frame in range(spec["frames"]):
        scene.frame_set(frame + 1)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        seen = camera.evaluated_get(depsgraph)
        aim = target.evaluated_get(depsgraph)
        per_frame.append({
            "frame": frame,
            "position": _round(_blender_point(seen.matrix_world.translation)),
            "target": _round(_blender_point(aim.matrix_world.translation)),
            "lensMm": round(float(seen.data.lens), 6),
            "matrixWorld": [_round(row) for row in seen.matrix_world],
        })
    return {
        "width": spec["width"], "height": spec["height"], "fps": spec["fps"], "frames": spec["frames"],
        "nearM": spec["near"], "farM": spec["far"], "sensorMm": spec["sensor"], "keys": spec["keys"], "perFrame": per_frame,
    }


def render_shot(context, arguments):
    spec = _validate(arguments.get("spec"))
    job_dir = f"jobs/{context.job_id}"
    outputs = []

    context.progress(0.02, "Building the set")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    worlds = _stage(scene, spec)
    _pieces(scene, spec)
    context.progress(0.05, "Posing the people")
    _people(scene, spec)
    camera, target = _camera(scene, spec)

    if spec["depth_video"]:
        context.progress(0.1, "Rendering the depth video")
        depth_path = context.resolve_output(f"{job_dir}/depth.mp4", {".mp4"})
        _video_format(scene, spec)
        with _depth(scene, spec, worlds):
            _render_video(scene, depth_path, context, "Depth video", 0.1, 0.5)
        outputs.append(("depth.mp4", "video/mp4"))

    if spec["clay_video"]:
        context.progress(0.5, "Rendering the clay video")
        clay_path = context.resolve_output(f"{job_dir}/clay.mp4", {".mp4"})
        _video_format(scene, spec)
        _render_video(scene, clay_path, context, "Clay video", 0.5, 0.85)
        outputs.append(("clay.mp4", "video/mp4"))

    if spec["stills"]:
        _stills(scene, spec, context, job_dir, worlds, outputs)

    context.progress(0.97, "Writing the camera facts")
    camera_path = context.resolve_output(f"{job_dir}/camera.json", {".json"})
    camera_path.write_text(json.dumps(_camera_facts(scene, spec, camera, target)), encoding="utf-8")
    outputs.append(("camera.json", "application/json"))

    context.progress(1.0, "Shot rendered")
    files = [{"name": f"{job_dir}/{name}", "mime": mime, "size": (context.workspace / job_dir / name).stat().st_size} for name, mime in outputs]
    return {"files": files, "nearM": spec["near"], "farM": spec["far"], "width": spec["width"], "height": spec["height"], "frames": spec["frames"]}
