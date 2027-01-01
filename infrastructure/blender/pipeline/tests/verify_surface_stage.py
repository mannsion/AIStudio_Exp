"""The surface stage's Blender tools (3d-implementation.md §S6); driven by Verify-SurfaceStage.ps1.

A 1 m sphere in the canonical frame (centre at y = 0.5) as the high body (a fine icosphere) and as its low surface (a coarse UV
sphere, unwrapped, its upper half the 'head' material and its lower half 'body'), exported as GLBs into an upload folder and
baked through the server's JobContext:

- every map comes back for both atlases at the asked size and depth (normal and position 16-bit RGB, the rest 8-bit gray);
- the tangent-space normal of a sphere baked onto a sphere is flat (+Z) nearly everywhere;
- position decodes to the body's bounds: the head atlas holds the upper half, the body atlas the lower;
- a 1 m sphere is thick everywhere within the thickness reach;
- a bad spec is refused, and the .blend is written;
- QuadriFlow remeshes the icosphere to quads near the target count and exports a GLB.
"""

import json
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


UPLOADS = "surface"
SIZE = 128


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


# ---- the fixture ----------------------------------------------------------------------------------------------------------------

def _export(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True)


def build_fixture(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # canonical y in [0, 1] is Blender z in [0, 1]
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=0.5, location=(0, 0, 0.5))
    high = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    _export(folder / "high.glb")

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.5, location=(0, 0, 0.5))
    low = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")
    for name in ("body", "head"):
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        low.data.materials.append(material)
    for polygon in low.data.polygons:
        polygon.material_index = 1 if (low.matrix_world @ polygon.center).z > 0.5 else 0
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    _export(folder / "low.glb")

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.5, location=(0, 0, 0.5))
    bare = bpy.context.active_object
    bare.data.uv_layers.remove(bare.data.uv_layers[0])
    bpy.ops.object.select_all(action="DESELECT")
    bare.select_set(True)
    _export(folder / "bare.glb")


# ---- reading back ---------------------------------------------------------------------------------------------------------------

def read_png(path):
    """(bit depth, colour type, array rows top first) of an unfiltered PNG as the stage writes them."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, chunks, header = 8, [], None
    while at < len(data):
        length, = struct.unpack(">I", data[at:at + 4])
        tag, body = data[at + 4:at + 8], data[at + 8:at + 8 + length]
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            chunks.append(body)
        at += 12 + length
    width, height, depth, color = header[0], header[1], header[2], header[3]
    channels = {0: 1, 2: 3}[color]
    raw = zlib.decompress(b"".join(chunks))
    stride = 1 + width * channels * depth // 8
    rows = [raw[r * stride + 1:(r + 1) * stride] for r in range(height)]
    assert all(raw[r * stride] == 0 for r in range(height)), "filter 0 only"
    values = numpy.frombuffer(b"".join(rows), dtype=">u2" if depth == 16 else numpy.uint8)
    return depth, color, values.reshape(height, width, channels).astype(numpy.float64) / (65535 if depth == 16 else 255)


# ---- the test -------------------------------------------------------------------------------------------------------------------

def verify_surface_stage(workspace):
    workspace = Path(workspace).resolve()
    build_fixture(workspace / "uploads" / UPLOADS)
    from pipeline.surface_stage import bake_surface, remesh_quadriflow

    maps = ["normal", "ao", "curvature", "position", "thickness"]
    spec = {"high": "high.glb", "low": "low.glb", "heightM": 1.0, "maps": maps, "samples": 8,
            "atlases": [{"name": "body", "size": SIZE}, {"name": "head", "size": SIZE}]}
    context = JobContext(workspace, _FakeJob("verify-bake"), _FakeStore())
    for bad in ({**spec, "low": "high.glb"}, {**spec, "maps": ["albedo"]}, {**spec, "atlases": [{"name": "1x", "size": SIZE}]},
                {**spec, "low": "bare.glb"}, {**spec, "heightM": 2.0}):
        try:
            bake_surface(context, {"spec": bad, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError(f"a bad spec was baked: {bad}")

    result = bake_surface(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    job_dir = workspace / "jobs" / "verify-bake"
    assert {(item["map"], item["atlas"]) for item in result["maps"]} == {(m, a) for m in maps for a in ("body", "head")}
    names = {Path(item["name"]).name for item in result["files"]}
    assert names == {f"{m}.{a}.png" for m in maps for a in ("body", "head")} | {"body.surface.blend"}, names
    assert (job_dir / "body.surface.blend").stat().st_size > 0
    report = {}

    images = {}
    for item in result["maps"]:
        depth, color, pixels = read_png(job_dir / "bakes" / item["file"])
        sixteen = item["map"] in ("normal", "position")
        assert depth == (16 if sixteen else 8) and item["bits"] == depth, item
        assert color == (2 if sixteen else 0) and pixels.shape[:2] == (SIZE, SIZE), item
        images[(item["map"], item["atlas"])] = pixels

    for atlas in ("body", "head"):
        # a covered texel has a position off the clear colour
        position = images[("position", atlas)]
        covered = position.sum(axis=2) > 1e-3
        assert covered.mean() > 0.2, f"{atlas}: only {covered.mean():.2f} of the atlas is baked"
        normal = images[("normal", atlas)][covered]
        flat = float(numpy.median(normal[:, 2]))
        assert flat > 0.9, f"{atlas}: tangent normals are not flat ({flat:.3f})"
        height = float(numpy.median(position[covered][:, 1]))
        assert (height > 0.5) == (atlas == "head"), f"{atlas}: median canonical height {height:.3f}"
        thick = float(numpy.median(images[("thickness", atlas)][covered][:, 0]))
        assert thick > 0.6, f"{atlas}: a 1 m sphere reads thin ({thick:.3f})"
        report[atlas] = {"covered": float(covered.mean()), "normalZ": flat, "height": height, "thickness": thick}

    context = JobContext(workspace, _FakeJob("verify-quadriflow"), _FakeStore())
    quads = remesh_quadriflow(context, {"spec": {"mesh": "high.glb", "targetFaces": 2000}, "uploads": UPLOADS})
    assert 1000 <= quads["faces"] <= 3000, quads
    assert quads["quads"] >= 0.9 * quads["faces"], quads
    glb = workspace / "jobs" / "verify-quadriflow" / quads["file"]
    assert glb.read_bytes()[:4] == b"glTF"
    report["quadriflow"] = {"faces": quads["faces"], "quads": quads["quads"]}

    return {"status": "passed", **report}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_surface_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
