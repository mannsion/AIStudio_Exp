"""The look_body test (infrastructure/anatomy/docs/design.md §11); driven by Verify-BodyLook.ps1.

A synthetic body (an ellipsoid 1.7 m tall on three bones, UVs over the UDIM tiles 1001 and 1002) is exported as body.glb with a
`aistudioBody` scene extra, beside a layers.glb of a bone and a skin node and small maps. look_body runs directly through the
server's JobContext at 96 x 144 px and 4 samples: skin shading at two named views, clay at a custom camera with depth and normal
passes, and layers with the mask pass. Every file exists at its size, the depth is 16-bit with a body and a background in it, the
mask holds both tissues' indices and the result lists every shot.
"""

import json
from pathlib import Path
import struct
import sys
import threading
import zlib

import bmesh
import bpy
import numpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402
from pipeline.body_look import look_body  # noqa: E402


UPLOADS = "look"
WIDTH, HEIGHT, SAMPLES = 96, 144, 4
HEIGHT_M = 1.7


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def ellipsoid(name, radius, height, x=0.0):
    """A skinned-ready mesh standing on z = 0, UVs planar over x (faces right of x = 0 on tile 1002)."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=1.0)
    for vert in bm.verts:
        vert.co = (vert.co.x * radius + x, vert.co.y * radius, vert.co.z * height / 2 + height / 2)
    uv = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        shift = 1.0 if face.calc_center_median().x > x else 0.0
        for loop in face.loops:
            co = loop.vert.co
            loop[uv].uv = (0.5 + (co.x - x) * 1.5 + shift, 0.05 + 0.9 * co.z / height)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def skinned_body():
    body = ellipsoid("body", 0.15, HEIGHT_M)
    arm_data = bpy.data.armatures.new("rig")
    arm = bpy.data.objects.new("rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    parent = None
    for index, name in enumerate(("hips", "chest", "head")):
        bone = arm_data.edit_bones.new(name)
        bone.head = (0, 0, index * 0.55)
        bone.tail = (0, 0, (index + 1) * 0.55)
        if parent:
            bone.parent = parent
        parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    groups = [body.vertex_groups.new(name=name) for name in ("hips", "chest", "head")]
    for vert in body.data.vertices:
        groups[min(2, int(vert.co.z / 0.55))].add([vert.index], 1.0, "REPLACE")
    body.parent = arm
    modifier = body.modifiers.new("Armature", "ARMATURE")
    modifier.object = arm
    return body


def export(path, objects_to_keep):
    for obj in list(bpy.data.objects):
        obj.select_set(False)
    bpy.ops.export_scene.gltf(filepath=str(path), export_extras=True, export_yup=True)


def write_map(path, rgb):
    pixels = numpy.empty((8, 8, 3), dtype=numpy.uint8)
    pixels[:] = rgb
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def png_info(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    width, height, depth, color = struct.unpack(">IIBB", data[16:26])
    return width, height, depth, color


def read_gray(path):
    data = Path(path).read_bytes()
    offset, idat, header = 8, b"", None
    while offset < len(data):
        length, tag = struct.unpack(">I4s", data[offset:offset + 8])
        body = data[offset + 8:offset + 8 + length]
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        offset += 12 + length
    width, height, depth, color, *_ = header
    assert color == 0
    stride = width * depth // 8
    raw = zlib.decompress(idat)
    rows = [raw[r * (stride + 1) + 1:(r + 1) * (stride + 1)] for r in range(height)]
    return numpy.frombuffer(b"".join(rows), dtype=">u2" if depth == 16 else numpy.uint8).reshape(height, width)


def make_fixture(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    skinned_body()
    bpy.context.scene["aistudioBody"] = {"plan": "synthetic", "limits": {"hips": {"x": [-1, 1]}}}
    export(folder / "body.glb", None)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bone = ellipsoid("bone", 0.04, 1.0, x=0.25)
    bone["layer"] = "bone"
    skin = ellipsoid("skin", 0.15, HEIGHT_M)
    skin["layer"] = "skin"
    export(folder / "layers.glb", None)
    files = []
    for kind, rgb in (("albedo", (200, 140, 110)), ("normal", (128, 128, 255)), ("roughness", (110, 110, 110))):
        for tile in (1001, 1002):
            write_map(folder / f"{kind}_{tile}.png", rgb)
            files.append(f"{kind}_{tile}.png")
    return files


def run(workspace, job, spec):
    context = JobContext(workspace, _FakeJob(job), _FakeStore())
    result = look_body(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    return result, Path(workspace) / "jobs" / job


def check_images(folder, names, width=WIDTH, height=HEIGHT):
    for name in names:
        w, h, _depth, _color = png_info(folder / name)
        assert (w, h) == (width, height), f"{name} is {w}x{h}"


def verify_body_look(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    map_files = make_fixture(uploads)
    common = {"width": WIDTH, "height": HEIGHT, "samples": SAMPLES, "views": [], "cameras": [], "passes": []}

    context = JobContext(workspace, _FakeJob("verify-refuse"), _FakeStore())
    for broken in ({**common, "shading": "clay", "body": "body.glb", "width": 10, "views": ["front"]},
                   {**common, "shading": "skin", "views": ["front"]},
                   {**common, "shading": "clay", "body": "body.glb", "views": ["sideways"]},
                   {**common, "shading": "clay", "body": "../escape.glb", "views": ["front"]}):
        try:
            look_body(context, {"spec": broken, "uploads": UPLOADS})
        except ValueError:
            pass
        else:
            raise AssertionError("a broken spec must be refused")

    # skin: two named views, the maps and the layers file (no eyes in it)
    spec = {**common, "shading": "skin", "body": "body.glb", "layers": "layers.glb", "maps": {"files": map_files}, "views": ["front", "face"]}
    result, folder = run(workspace, "verify-skin", spec)
    assert [shot["id"] for shot in result["shots"]] == ["front", "face"], result
    check_images(folder, ["front.png", "face.png"])
    check_images(folder, ["sheet.png"], 2 * WIDTH, HEIGHT)
    assert (folder / "look.json").is_file() and json.loads((folder / "look.json").read_text())["sheet"] == "sheet.png"
    front = result["shots"][0]["camera"]
    assert front["position"][2] > 0 and abs(front["position"][0]) < 1e-3, front["position"]

    # clay: one custom camera with the depth and normal passes
    spec = {**common, "shading": "clay", "body": "body.glb", "cameras": [{"id": "oblique", "azimuthDeg": 35, "elevationDeg": 10}], "passes": ["depth", "normal"]}
    result, folder = run(workspace, "verify-clay", spec)
    assert [shot["id"] for shot in result["shots"]] == ["oblique"] and set(result["shots"][0]["passes"]) == {"depth", "normal"}
    check_images(folder, ["oblique.png", "oblique.depth.png", "oblique.normal.png"])
    assert png_info(folder / "oblique.depth.png")[2:] == (16, 0), "depth is a 16-bit gray PNG"
    depth = read_gray(folder / "oblique.depth.png")
    body = depth < 65535
    assert body.any() and (~body).any(), "the depth has a body and a background"
    assert 2000 < depth[body].min() < 6000, f"nearest surface at {depth[body].min()} mm"

    # layers: the bone and the skin side by side, the mask indexes both
    spec = {**common, "shading": "layers", "layers": "layers.glb", "views": ["front"], "passes": ["mask", "curvature"]}
    result, folder = run(workspace, "verify-layers", spec)
    assert result["masks"] == {"skin": 6, "bone": 1} or result["masks"] == {"bone": 1, "skin": 6}, result["masks"]
    check_images(folder, ["front.png", "front.mask.png", "front.curvature.png"])
    values = set(numpy.unique(read_gray(folder / "front.mask.png")).tolist())
    assert {0, 1, 6} <= values, f"mask indices {values}"

    # eevee: the same clay look, curvature skipped and said so, the other passes made
    refused = {**common, "shading": "clay", "body": "body.glb", "views": ["front"], "engine": "path"}
    try:
        look_body(context, {"spec": refused, "uploads": UPLOADS})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown engine must be refused")
    spec = {**common, "shading": "clay", "body": "body.glb", "engine": "eevee", "cameras": [{"id": "oblique", "azimuthDeg": 35, "elevationDeg": 10}], "passes": ["depth", "normal", "curvature"]}
    result, folder = run(workspace, "verify-eevee", spec)
    assert result["engine"] == "eevee" and result["skippedPasses"] == ["curvature"], result
    assert set(result["shots"][0]["passes"]) == {"depth", "normal"}, result["shots"][0]["passes"]
    check_images(folder, ["oblique.png", "oblique.depth.png", "oblique.normal.png"])
    assert not (folder / "oblique.curvature.png").exists()
    depth = read_gray(folder / "oblique.depth.png")
    body = depth < 65535
    assert body.any() and (~body).any(), "the Eevee depth has a body and a background"
    assert 2000 < depth[body].min() < 6000, f"Eevee nearest surface at {depth[body].min()} mm"
    return {"status": "passed", "files": sorted(path.name for path in folder.iterdir())}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_body_look(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
