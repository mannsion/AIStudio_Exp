"""The marker test for render_character (3d-implementation.md §8); driven by Verify-CharacterStage.ps1.

Builds a unit cube in the canonical frame (x and z in [-0.5, 0.5], y in [0, 1]) with three marked faces (+X red, +Y green,
+Z blue), exports it as a GLB into an upload folder and calls the render_character handler directly through the server's
JobContext. The camera math here is written again from camera.ts's definitions, independently of the stage:

- every shot's camera record matches lookAt / perspective / focal px;
- the projected corners agree with the render within 0.5 px: every pixel centre inside the projected silhouette by 0.5 px is
  covered and every one outside by 0.5 px is not;
- unprojecting a pixel at its decoded depth reproduces the surface point its ray meets within 1 mm, and a face square to the
  camera has one planar depth everywhere;
- the marked faces land where the frame says (an axis swap or mirror fails), in beauty and in the camera-space normals;
- the ray-caster's passes are refused and the template character path is not registered by default (W0-6).
"""

import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import zlib

import bpy
import numpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "marker"
MESH = "marker.glb"
FACES = {"+X": ((0, 0.5), (0.8, 0.05, 0.05)), "+Y": ((1, 1.0), (0.05, 0.8, 0.05)), "+Z": ((2, 0.5), (0.05, 0.05, 0.8))}
CORNERS = numpy.array([(x, y, z) for x in (-0.5, 0.5) for y in (0.0, 1.0) for z in (-0.5, 0.5)], dtype=numpy.float64)


class _FakeJob:
    def __init__(self):
        self.id = "verify-character"
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


# ---- the fixture ----------------------------------------------------------------------------------------------------------------

def build_marker(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # canonical (x, y, z) is Blender (x, -z, y): y in [0, 1] is Blender z in [0, 1]
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5))
    cube = bpy.context.active_object
    gray = bpy.data.materials.new("Unmarked")
    gray.use_nodes = True
    gray.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
    cube.data.materials.append(gray)
    # the marked faces' outward normals in Blender's frame
    blender_normals = {"+X": (1, 0, 0), "+Y": (0, 0, 1), "+Z": (0, -1, 0)}
    for face, (_plane, color) in FACES.items():
        material = bpy.data.materials.new(face)
        material.use_nodes = True
        material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1)
        cube.data.materials.append(material)
        slot = len(cube.data.materials) - 1
        for polygon in cube.data.polygons:
            if all(abs(polygon.normal[i] - blender_normals[face][i]) < 1e-6 for i in range(3)):
                polygon.material_index = slot
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=False)


# ---- the camera, from camera.ts's definitions -----------------------------------------------------------------------------------

def _unit(vector):
    vector = numpy.asarray(vector, dtype=numpy.float64)
    return vector / numpy.linalg.norm(vector)


def expected_camera(shot):
    eye, target, up = (numpy.asarray(shot[key], dtype=numpy.float64) for key in ("eye", "target", "up"))
    forward = _unit(target - eye)
    right = _unit(numpy.cross(forward, up))
    true_up = numpy.cross(right, forward)
    view = numpy.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = right, true_up, -forward
    view[:3, 3] = -view[:3, :3] @ eye
    focal = shot["lensMm"] / shot["sensorMm"] * max(shot["width"], shot["height"])
    near, far, width, height = shot["nearM"], shot["farM"], shot["width"], shot["height"]
    projection = numpy.array([
        [2 * focal / width, 0, 0, 0], [0, 2 * focal / height, 0, 0],
        [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0],
    ])
    return view, projection, focal


def project(view, focal, width, height, points):
    camera = (view[:3, :3] @ numpy.asarray(points, dtype=numpy.float64).T).T + view[:3, 3]
    depth = -camera[:, 2]
    return numpy.stack([width / 2 + focal * camera[:, 0] / depth, height / 2 - focal * camera[:, 1] / depth], axis=1)


def pixel_ray(view, focal, width, height, u, v):
    """The camera-space direction through (u, v) with unit planar depth, and the world direction."""
    direction = numpy.array([(u - width / 2) / focal, -(v - height / 2) / focal, -1.0])
    return direction, view[:3, :3].T @ direction


def unproject(view, focal, width, height, u, v, depth):
    direction, _world = pixel_ray(view, focal, width, height, u, v)
    return view[:3, :3].T @ (direction * depth - view[:3, 3])


def _hull(points):
    points = sorted(map(tuple, points))
    def half(sequence):
        out = []
        for point in sequence:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (point[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (point[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(point)
        return out
    lower, upper = half(points), half(reversed(points))
    return numpy.array(lower[:-1] + upper[:-1])


def inside_distance(polygon, width, height):
    """Signed distance of every pixel centre to a convex polygon's border: positive inside."""
    rows, columns = numpy.mgrid[0:height, 0:width]
    u, v = columns + 0.5, rows + 0.5
    area = sum(polygon[i, 0] * polygon[(i + 1) % len(polygon), 1] - polygon[(i + 1) % len(polygon), 0] * polygon[i, 1] for i in range(len(polygon)))
    sign = 1.0 if area > 0 else -1.0
    distance = numpy.full((height, width), numpy.inf)
    for i in range(len(polygon)):
        a, b = polygon[i], polygon[(i + 1) % len(polygon)]
        edge = b - a
        across = (edge[0] * (v - a[1]) - edge[1] * (u - a[0])) / numpy.hypot(*edge) * sign
        distance = numpy.minimum(distance, across)
    return distance


def face_corners(face):
    (axis, value), _color = FACES[face]
    return CORNERS[numpy.isclose(CORNERS[:, axis], value)]


# ---- reading what the stage wrote -----------------------------------------------------------------------------------------------

def read_png(path):
    """A PNG this stage wrote (filter 0 only): an array of rows top first."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset, header, idat = 8, None, b""
    while offset < len(data):
        length, tag = struct.unpack(">I4s", data[offset:offset + 8])
        body = data[offset + 8:offset + 8 + length]
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        offset += 12 + length
    width, height, depth, color, *_ = header
    channels = {0: 1, 6: 4}[color]
    stride = width * channels * depth // 8
    raw = zlib.decompress(idat)
    rows = []
    for row in range(height):
        start = row * (stride + 1)
        assert raw[start] == 0, "the stage writes unfiltered rows"
        rows.append(raw[start + 1:start + 1 + stride])
    array = numpy.frombuffer(b"".join(rows), dtype=">u2" if depth == 16 else numpy.uint8)
    return array.reshape(height, width, channels) if channels > 1 else array.reshape(height, width)


def read_render(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        width, height = image.size
        pixels = numpy.empty(width * height * image.channels, dtype=numpy.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height, width, image.channels)[::-1]
    finally:
        bpy.data.images.remove(image)


# ---- the test -------------------------------------------------------------------------------------------------------------------

def shot(shot_id, kind, eye, width, height, lens):
    return {"id": shot_id, "width": width, "height": height, "eye": eye, "target": [0, 0.5, 0], "up": [0, 1, 0],
            "lensMm": lens, "sensorMm": 36, "nearM": 0.1, "farM": 20, "pass": kind}


def verify_character_stage(workspace):
    workspace = Path(workspace).resolve()
    build_marker(workspace / "uploads" / UPLOADS / MESH)
    three = [2.2, 1.9, 2.6]
    shots = [shot(f"three-{kind}", kind, three, 320, 240, 35) for kind in ("depth", "mask", "normal", "beauty", "clay")]
    shots += [shot("front-depth", "depth", [0, 0.5, 3], 200, 300, 50), shot("front-mask", "mask", [0, 0.5, 3], 200, 300, 50)]
    spec = {"meshGlb": MESH, "shots": shots, "world": {"frame": "canonical", "heightM": 1.0}, "samples": 16}
    context = JobContext(workspace, _FakeJob(), _FakeStore())

    from pipeline.character_stage import render_character
    for refused in ("triangle", "position"):
        try:
            render_character(context, {"spec": {**spec, "shots": [{**shots[0], "pass": refused}]}, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError(f"the {refused} pass is the ray-caster's and must be refused")

    result = render_character(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    job_dir = workspace / "jobs" / "verify-character"
    by_id = {item["id"]: item for item in result["shots"]}
    assert [item["id"] for item in result["shots"]] == [item["id"] for item in shots]
    assert {Path(item["name"]).name for item in result["files"]} == {f"{item['id']}.png" for item in shots}
    report = {}

    for item in shots:
        record = by_id[item["id"]]
        assert record["pass"] == item["pass"] and record["png"] == f"{item['id']}.png"
        assert record["stats"]["triangles"] == 12, record["stats"]
        view, projection, focal = expected_camera(item)
        camera = record["camera"]
        assert numpy.allclose(numpy.array(camera["view"]).reshape(4, 4), view, atol=1e-12), "view"
        assert numpy.allclose(numpy.array(camera["projection"]).reshape(4, 4), projection, atol=1e-12), "projection"
        assert numpy.allclose(numpy.array(camera["viewProjection"]).reshape(4, 4), projection @ view, atol=1e-12), "viewProjection"
        assert abs(camera["focalPx"] - focal) < 1e-12 and camera["width"] == item["width"] and camera["height"] == item["height"]

    # the projected corners: the mask agrees with the camera math's silhouette to 0.5 px
    for shot_id in ("three-mask", "front-mask"):
        item = next(entry for entry in shots if entry["id"] == shot_id)
        view, _projection, focal = expected_camera(item)
        mask = read_png(job_dir / f"{shot_id}.png") > 127
        distance = inside_distance(_hull(project(view, focal, item["width"], item["height"], CORNERS)), item["width"], item["height"])
        missing = int(numpy.count_nonzero(~mask & (distance >= 0.5)))
        spilled = int(numpy.count_nonzero(mask & (distance <= -0.5)))
        assert missing == 0 and spilled == 0, f"{shot_id}: {missing} pixels missing, {spilled} spilled beyond 0.5 px"
        report[shot_id] = {"covered": int(mask.sum())}

    # depth: unprojecting a pixel at its decoded depth reproduces the point its ray meets on the face, within 1 mm
    item = by_id["three-depth"]
    view, _projection, focal = expected_camera(shots[0])
    depth = read_png(job_dir / "three-depth.png")
    worst = 0.0
    for face in FACES:
        (axis, value), _color = FACES[face]
        polygon = _hull(project(view, focal, 320, 240, face_corners(face)))
        rows, columns = numpy.nonzero(inside_distance(polygon, 320, 240) >= 1.0)
        assert len(rows) > 50, f"{face} is barely visible"
        eye = numpy.array(item["camera"]["eye"], dtype=numpy.float64)
        for row, column in zip(rows, columns):
            u, v = column + 0.5, row + 0.5
            millimetres = int(depth[row, column])
            assert millimetres != 65535, f"{face} pixel ({column}, {row}) is background"
            point = unproject(view, focal, 320, 240, u, v, millimetres / 1000.0)
            _direction, world = pixel_ray(view, focal, 320, 240, u, v)
            hit = eye + (value - eye[axis]) / world[axis] * world
            worst = max(worst, float(numpy.linalg.norm(point - hit)))
    assert worst < 0.001, f"unprojection is {worst * 1000:.3f} mm off"
    report["three-depth"] = {"worst_mm": worst * 1000}

    # planar depth: the front face, square to the front camera at 2.5 m, is 2500 mm in every pixel; the rest is background
    front = read_png(job_dir / "front-depth.png")
    front_mask = read_png(job_dir / "front-mask.png") > 127
    face = front[front_mask]
    assert face.size > 0 and int(face.min()) >= 2499 and int(face.max()) <= 2501, (int(face.min()), int(face.max()))
    assert numpy.all(front[~front_mask] == 65535)

    # the marked faces: beauty's colour and the camera-space normal at each face's centre
    beauty = read_render(job_dir / "three-beauty.png")
    normals = read_png(job_dir / "three-normal.png").astype(numpy.float64)
    clay = read_render(job_dir / "three-clay.png")
    for channel, face in enumerate(("+X", "+Y", "+Z")):
        (axis, _value), _color = FACES[face]
        centre = project(view, focal, 320, 240, face_corners(face).mean(axis=0, keepdims=True))[0]
        column, row = int(centre[0]), int(centre[1])
        color = beauty[row, column, :3]
        assert int(numpy.argmax(color)) == channel and beauty[row, column, 3] > 0.99, f"{face} shows {color.tolist()} in beauty"
        assert clay[row, column, 3] > 0.99
        outward = numpy.zeros(3)
        outward[axis] = 1.0
        expected = view[:3, :3] @ outward
        decoded = normals[row, column, :3] / 255.0 * 2.0 - 1.0
        assert normals[row, column, 3] == 255 and float(numpy.dot(_unit(decoded), expected)) > 0.995, f"{face} normal {decoded.tolist()}"
    assert clay[0, 0, 3] < 0.01 and beauty[0, 0, 3] < 0.01, "the background is clear"

    # W0-6: the template character path is not a default tool
    os.environ.pop("AISTUDIO_BLENDER_TEMPLATE_CHARACTER", None)
    from pipeline.tools import TOOLS
    assert "render_character" in TOOLS
    for name in ("assemble_character", "build_character", "render_processed_character"):
        assert name not in TOOLS, f"{name} is reachable without the debug flag"

    return {"status": "passed", **report}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_character_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
