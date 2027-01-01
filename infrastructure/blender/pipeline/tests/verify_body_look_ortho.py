"""The look_body orthographic mold-rig test (infrastructure/anatomy/docs/design.md §7.1); driven by Verify-BodyLookOrtho.ps1.

Three 60 mm cubes at known character-frame points are exported as body.glb. look_body renders them clay from orthographic cameras
(`orthoScaleMm`) at azimuths 0, 90 and 225, in a portrait (1536 x 2048) and a square (1024 x 1024) frame, with the mask,
control_depth and lines passes. Each cube's pixel centroid in the mask must match the mold rig's formula (u = width / 2 +
(p - center) . right / mmPerPx, v = height / 2 - (p - center) . up / mmPerPx) within 0.5 px, the shot's `ortho` facts must equal
the formula to 1e-6, the nearer cube must be whiter in control_depth than the farther ones, and the lines must exist at the
silhouette and nowhere far from the body.
"""

import json
from pathlib import Path
import sys

import bmesh
import bpy
import numpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_body_look import _FakeJob, _FakeStore, export, read_gray, png_info, UPLOADS  # noqa: E402
from server.context import JobContext  # noqa: E402
from pipeline.body_look import look_body  # noqa: E402


CENTER = numpy.array([0.0, 1000.0, 0.0])
CUBES = ((300.0, 1500.0, 0.0), (-300.0, 500.0, 0.0), (0.0, 1000.0, 300.0))  # character frame, mm; the last is nearest at azimuth 0
CUBE_MM = 60.0
SCALE_MM = 2400.0
AZIMUTHS = (0.0, 90.0, 225.0)
FRAMES = ((1536, 2048), (1024, 1024))


def make_fixture(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm = bmesh.new()
    for x, y, z in CUBES:  # character frame (x, y, z) is Blender metres (x, -z, y) / 1000
        bmesh.ops.create_cube(bm, size=CUBE_MM / 1000.0, matrix=Matrix.Translation((x / 1000.0, -z / 1000.0, y / 1000.0)))
    mesh = bpy.data.meshes.new("cubes")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("cubes", mesh)
    bpy.context.scene.collection.objects.link(obj)
    export(folder / "body.glb", None)


def rig(azimuth):
    """The mold rig's right, up and forward for an azimuth (docs §7.1)."""
    a = numpy.radians(azimuth)
    forward = -numpy.array([numpy.sin(a), 0.0, numpy.cos(a)])
    right = numpy.cross(forward, [0.0, 1.0, 0.0])
    right /= numpy.linalg.norm(right)
    return right, numpy.cross(right, forward), forward


def pixel(point, right, up, mm_per_px, width, height):
    offset = numpy.asarray(point) - CENTER
    return width / 2 + offset @ right / mm_per_px, height / 2 - offset @ up / mm_per_px


def centroid(mask, near, radius):
    left, top = int(near[0] - radius), int(near[1] - radius)
    window = mask[max(top, 0):int(near[1] + radius), max(left, 0):int(near[0] + radius)]
    rows, columns = numpy.nonzero(window)
    assert rows.size > 20, "a cube left no pixels in its window"
    return columns.mean() + max(left, 0) + 0.5, rows.mean() + max(top, 0) + 0.5


def verify_frame(workspace, width, height):
    mm_per_px = SCALE_MM / max(width, height)
    cameras = [{"id": f"a{int(azimuth)}", "azimuthDeg": azimuth, "elevationDeg": 0, "target": CENTER.tolist(), "distanceMm": 4000.0, "orthoScaleMm": SCALE_MM} for azimuth in AZIMUTHS]
    spec = {"shading": "clay", "body": "body.glb", "views": [], "cameras": cameras, "width": width, "height": height, "samples": 1, "passes": ["mask", "control_depth", "lines"]}
    context = JobContext(workspace, _FakeJob(f"verify-ortho-{width}x{height}"), _FakeStore())
    result = look_body(context, {"spec": spec, "uploads": UPLOADS})
    json.dumps(result, allow_nan=False)
    folder = Path(workspace) / "jobs" / f"verify-ortho-{width}x{height}"
    radius = 70.0 / mm_per_px + 3
    for azimuth, shot in zip(AZIMUTHS, result["shots"]):
        right, up, forward = rig(azimuth)
        facts = shot["ortho"]
        assert shot["camera"]["fovDeg"] == 0.0 and "ortho" not in shot["camera"]
        for key, expected in (("center", CENTER), ("right", right), ("up", up), ("forward", forward)):
            assert numpy.abs(numpy.asarray(facts[key]) - expected).max() < 1e-6, f"{shot['id']} {key} {facts[key]} != {expected}"
        assert abs(facts["mmPerPx"] - mm_per_px) < 1e-6 and (facts["width"], facts["height"]) == (width, height), facts
        mask = read_gray(folder / shot["passes"]["mask"]) > 0
        for cube in CUBES:
            expected = pixel(cube, right, up, mm_per_px, width, height)
            found = centroid(mask, expected, radius)
            assert abs(found[0] - expected[0]) < 0.5 and abs(found[1] - expected[1]) < 0.5, f"{shot['id']} cube {cube}: {found} vs {expected}"

        control = read_gray(folder / shot["passes"]["control_depth"])
        assert png_info(folder / shot["passes"]["control_depth"])[2:] == (8, 0)
        assert (control[~mask] == 0).all() and (control[mask] > 0).all(), "control_depth is black off the body only"
        if azimuth == 0.0:  # the cube at z = 300 is nearest the camera, the other two sit behind it
            near = control[mask & (numpy.abs(numpy.arange(width)[None, :] + 0.5 - pixel(CUBES[2], right, up, mm_per_px, width, height)[0]) < 10)]
            far = control[mask & (numpy.abs(numpy.arange(width)[None, :] + 0.5 - pixel(CUBES[0], right, up, mm_per_px, width, height)[0]) < 10)]
            assert near.size and far.size and near.mean() > far.mean() + 20, f"near {near.mean()} far {far.mean()}"

        lines = read_gray(folder / shot["passes"]["lines"])
        assert png_info(folder / shot["passes"]["lines"])[2:] == (8, 0)
        assert (lines > 128).sum() > 100, "the silhouette has lines"
        edge = mask & ~(numpy.pad(mask, 1)[:-2, 1:-1] & numpy.pad(mask, 1)[2:, 1:-1] & numpy.pad(mask, 1)[1:-1, :-2] & numpy.pad(mask, 1)[1:-1, 2:])
        assert lines[edge].mean() > 100, "the lines sit on the silhouette"
        near_body = numpy.zeros_like(mask)
        padded = numpy.pad(mask, 4)
        for dy in range(9):
            for dx in range(9):
                near_body |= padded[dy:dy + height, dx:dx + width]
        assert (lines[~near_body] == 0).all(), "no lines far from the body"


def verify_body_look_ortho(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True, exist_ok=True)
    make_fixture(uploads)
    for width, height in FRAMES:
        verify_frame(workspace, width, height)
    return {"status": "passed"}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_body_look_ortho(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
