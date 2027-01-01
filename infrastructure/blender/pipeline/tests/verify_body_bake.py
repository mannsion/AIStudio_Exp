"""The body bake test for body_bake (design.md §10-§11); driven by Verify-BodyBake.ps1.

A UV sphere (radius 0.1 m, UVs split over tiles 1001 and 1002) is the body, the same sphere finer with a few 2-3 mm bumps its high
skin, and small fake procedural maps the base. The handler runs directly through the server's JobContext at 64 px:

- a bad spec is refused; one file per map and tile is written, displacement 16-bit gray, normal 8-bit RGB, the others 8-bit gray;
- the bumps read above 32768 and the scale is about their height; nothing is left a hole;
- merged with the base, the normal differs from the baked one where the base has detail and not where it is flat, displacement is
  summed, and an untouched base map is copied through byte for byte.
"""

import json
import math
from pathlib import Path
import struct
import sys
import threading

import bpy
import numpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "bake"
SIZE = 64
MAPS = ["normal", "displacement", "ao", "curvature"]
TILES = (1001, 1002)
BUMPS = ((0.7, 0.7, 0.3, 3.0), (-0.7, -0.7, 0.3, 2.6), (0.2, -0.6, -0.5, 2.2))


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def sphere(name, segments, rings, bumps, split):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, segments=segments, ring_count=rings)
    obj = bpy.context.active_object
    obj.name = name
    mesh = obj.data
    if bumps:
        co = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        direction = co / numpy.linalg.norm(co, axis=1, keepdims=True)
        lift = numpy.zeros(len(co))
        for x, y, z, peak in bumps:
            centre = numpy.array([x, y, z]) / math.sqrt(x * x + y * y + z * z)
            angle = numpy.arccos(numpy.clip(direction @ centre, -1, 1))
            lift += peak * numpy.exp(-(angle / 0.22) ** 2)
        mesh.vertices.foreach_set("co", (co + direction * lift[:, None] / 1000.0).reshape(-1))
        mesh.update()
    if split:
        layer = mesh.uv_layers.active
        uv = numpy.empty(len(mesh.loops) * 2, dtype=numpy.float32)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        starts = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
        totals = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
        mesh.polygons.foreach_get("loop_start", starts)
        mesh.polygons.foreach_get("loop_total", totals)
        centre = numpy.add.reduceat(uv[:, 0], starts) / totals
        uv[numpy.repeat(centre > 0.5, totals), 0] += 1.0
        layer.data.foreach_set("uv", uv.reshape(-1))
    return obj


def export(obj, path):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_yup=True)
    bpy.data.objects.remove(obj, do_unlink=True)


def header(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is no PNG"
    width, height, depth, color = struct.unpack(">IIBB", data[16:26])
    return width, height, depth, color


def read(path):
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = "Non-Color"
    size = image.size[0]
    pixels = numpy.empty(size * size * 4, dtype=numpy.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(size, size, 4)


def save_png(path, pixels, color, depth):
    from pipeline.surface_stage import _png
    _png(Path(path), pixels, color, depth)


def verify_body_bake(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    export(sphere("body", 32, 16, None, True), uploads / "body.glb")
    export(sphere("skin", 128, 64, BUMPS, False), uploads / "skin.glb")

    flat = numpy.zeros((SIZE, SIZE, 3), dtype=numpy.uint8)
    flat[...] = (128, 128, 255)
    detail = flat.copy()
    detail[...] = (200, 90, 220)
    save_png(uploads / "normal_1001.png", detail, 2, 8)
    save_png(uploads / "normal_1002.png", flat, 2, 8)
    rise = numpy.full((SIZE, SIZE), 32768 + 16384, dtype=numpy.uint16)
    save_png(uploads / "displacement_1001.png", rise, 0, 16)
    save_png(uploads / "displacement_1002.png", numpy.full((SIZE, SIZE), 32768, dtype=numpy.uint16), 0, 16)
    save_png(uploads / "albedo_1001.png", numpy.full((SIZE, SIZE, 3), 180, dtype=numpy.uint8), 2, 8)

    from pipeline.body_bake import bake_body_maps

    spec = {"body": "body.glb", "high": "skin.glb", "size": SIZE, "cageMm": 5, "maps": MAPS}
    for broken in ({**spec, "body": "../body.glb"}, {**spec, "maps": ["albedo"]}, {**spec, "high": "body.glb"}):
        try:
            bake_body_maps(JobContext(workspace, _FakeJob("verify-broken"), _FakeStore()), {"spec": broken, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError("a broken spec must be refused")

    # ---- the bake alone
    plain = bake_body_maps(JobContext(workspace, _FakeJob("verify-plain"), _FakeStore()), {"spec": spec, "uploads": UPLOADS})
    json.dumps(plain, allow_nan=False)
    plain_dir = workspace / "jobs" / "verify-plain"
    assert plain["tiles"] == list(TILES), plain
    assert (plain_dir / "report.json").is_file()
    for tile in TILES:
        for kind in MAPS:
            path = plain_dir / f"{kind}_{tile}.png"
            assert path.is_file(), path
            width, height, depth, color = header(path)
            assert (width, height) == (SIZE, SIZE)
            assert (depth, color) == ((16, 0) if kind == "displacement" else (8, 2) if kind == "normal" else (8, 0)), (kind, depth, color)
    assert plain["missedTexels"] <= 0.01 * SIZE * SIZE * 2, plain
    scale = plain["displacementScaleMm"]
    assert 2.0 <= scale <= 4.0, f"scale {scale}"
    raw = numpy.concatenate([numpy.rint(read(plain_dir / f"displacement_{tile}.png")[..., 0] * 65535).ravel() for tile in TILES])
    peak = (raw.max() - 32768) / 32767 * scale
    assert 2.0 <= peak <= 4.0, f"the bumps read {peak} mm"
    assert (raw > 32768 + 1.5 / scale * 32767).sum() > 0, "no bump texel above 1.5 mm"
    flat_normal = read(plain_dir / "normal_1002.png")[..., :3]
    assert numpy.abs(flat_normal - numpy.array([0.5, 0.5, 1.0])).max() < 1.01, "normals are tangent-space"

    # ---- merged with the procedural maps
    base = {"files": ["normal_1001.png", "normal_1002.png", "displacement_1001.png", "displacement_1002.png", "albedo_1001.png"], "displacementScaleMm": 1.0}
    merged = bake_body_maps(JobContext(workspace, _FakeJob("verify-merged"), _FakeStore()), {"spec": {**spec, "base": base}, "uploads": UPLOADS})
    merged_dir = workspace / "jobs" / "verify-merged"
    assert "albedo_1001.png" in merged["files"], merged
    assert (merged_dir / "albedo_1001.png").read_bytes() == (uploads / "albedo_1001.png").read_bytes(), "albedo is copied through"
    normal_change = {tile: numpy.abs(read(merged_dir / f"normal_{tile}.png")[..., :3] - read(plain_dir / f"normal_{tile}.png")[..., :3]).mean() * 255 for tile in TILES}
    assert normal_change[1001] > 3.0, f"detail must show in the normal: {normal_change}"
    assert normal_change[1002] < 1.5, f"flat detail must leave the normal: {normal_change}"
    assert merged["displacementScaleMm"] >= scale, merged
    plain_mm = (numpy.rint(read(plain_dir / "displacement_1001.png")[..., 0] * 65535) - 32768) / 32767 * scale
    merged_mm = (numpy.rint(read(merged_dir / "displacement_1001.png")[..., 0] * 65535) - 32768) / 32767 * merged["displacementScaleMm"]
    assert abs(float((merged_mm - plain_mm).mean()) - 0.5) < 0.05, "the base rise (0.5 mm) is summed"

    # ---- a high mesh of another topology (triangles, far denser, unrelated vertex order), still reading the bumps
    bpy.ops.wm.read_factory_settings(use_empty=True)
    dense = sphere("skin", 256, 128, BUMPS, False)
    bpy.context.view_layer.objects.active = dense
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode="OBJECT")
    assert len(dense.data.polygons) > 4 * 128 * 64 and all(len(p.vertices) == 3 for p in dense.data.polygons)
    export(dense, uploads / "dense.glb")
    other = bake_body_maps(JobContext(workspace, _FakeJob("verify-dense"), _FakeStore()), {"spec": {**spec, "high": "dense.glb"}, "uploads": UPLOADS})
    other_dir = workspace / "jobs" / "verify-dense"
    assert other["tiles"] == list(TILES), other
    other_raw = numpy.concatenate([numpy.rint(read(other_dir / f"displacement_{tile}.png")[..., 0] * 65535).ravel() for tile in TILES])
    other_peak = (other_raw.max() - 32768) / 32767 * other["displacementScaleMm"]
    assert 2.0 <= other_peak <= 4.0, f"the bumps read {other_peak} mm from the triangle mesh"
    assert other["missedTexels"] <= 0.01 * SIZE * SIZE * 2, other

    # ---- a high mesh away from the body is refused
    bpy.ops.wm.read_factory_settings(use_empty=True)
    far = sphere("skin", 32, 16, None, False)
    far.location = (1.0, 0.0, 0.0)
    export(far, uploads / "far.glb")
    try:
        bake_body_maps(JobContext(workspace, _FakeJob("verify-far"), _FakeStore()), {"spec": {**spec, "high": "far.glb"}, "uploads": UPLOADS})
    except ValueError:
        pass
    else:
        raise AssertionError("a high mesh outside the body's frame must be refused")

    return {"status": "passed", "scaleMm": scale, "peakMm": round(float(peak), 2), "missedTexels": plain["missedTexels"], "normalChange": {str(k): round(float(v), 2) for k, v in normal_change.items()}}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_body_bake(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
