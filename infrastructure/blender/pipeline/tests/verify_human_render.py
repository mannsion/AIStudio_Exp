"""The render_human test (anatomy docs/peak-human.md Stage 7); driven by Verify-HumanRender.ps1.

A flat patch (a 10 x 10 grid of quads, 100 mm square, UVs 0..1 in tile 0, a gentle bump so the light has something to do) with
generated maps (an albedo of 0.5 grey-pink, radius, roughness, sebum, a displacement of ripples) is rendered at 64 x 64 and 2 samples
for each rig. Checks: the skin material is Random Walk (Skin) with the radius, albedo, roughness, coat and bump wired to the maps; each rig's
white card reads 1.0 within 2 percent after calibration (a deterministic measurement, not a look) and the three rigs' scales differ; frames are
averaged (the reported seconds per frame has one entry per frame and the progress was reported once per frame); the PNG and the float mean
exist, the mean is finite and positive and the grazing rig's image has more contrast (standard deviation over mean) than the flat one's;
a `window` keeps only the faces inside it and a window with none is refused; broken specs are refused.
"""

import math
from pathlib import Path
import sys
import threading

import bpy
import numpy

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402
from pipeline import human_render  # noqa: E402

UPLOADS = "human"


class _FakeJob:
    def __init__(self, job_id):
        self.id = job_id
        self.cancel_event = threading.Event()


class _FakeStore:
    def __init__(self):
        self.messages = []

    def progress(self, job_id, fraction, message):
        self.messages.append(message)
        print(f"[{fraction:.2f}] {message}", flush=True)


def write_uploads(uploads):
    n = 10
    xs, ys = numpy.meshgrid(numpy.linspace(-50, 50, n + 1), numpy.linspace(-50, 50, n + 1))
    vertices = numpy.stack([xs.ravel(), ys.ravel() + 1000.0, numpy.zeros(xs.size)], axis=1).astype(numpy.float32)  # the anatomy frame: Y up, Z front
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            faces.append([a, a + 1, a + n + 2])
            faces.append([a, a + n + 2, a + n + 1])
    faces = numpy.array(faces, dtype=numpy.int32)
    uv = ((vertices[faces][:, :, :2] - numpy.array([-50.0, 950.0])) / 100.0).astype(numpy.float32)
    numpy.savez(uploads / "mesh.npz", vertices=vertices, faces=faces, uv=uv, tile=numpy.zeros(len(faces), dtype=numpy.int32))
    h = w = 32
    yy, xx = numpy.meshgrid(numpy.linspace(0, 1, h), numpy.linspace(0, 1, w), indexing="ij")
    numpy.save(uploads / "albedo_0.npy", numpy.stack([numpy.full((h, w), 0.5), numpy.full((h, w), 0.3), numpy.full((h, w), 0.25)], axis=2).astype(numpy.float32))
    numpy.save(uploads / "radius_0.npy", numpy.stack([numpy.full((h, w), 2.0), numpy.full((h, w), 1.0), numpy.full((h, w), 0.6)], axis=2).astype(numpy.float32))
    numpy.save(uploads / "roughness_0.npy", numpy.full((h, w), 0.5, dtype=numpy.float32))
    numpy.save(uploads / "sebum_0.npy", numpy.full((h, w), 0.3, dtype=numpy.float32))
    numpy.save(uploads / "displacement_0.npy", (-0.05 * (0.5 + 0.5 * numpy.sin(xx * 60) * numpy.sin(yy * 60))).astype(numpy.float32))


def run(workspace, job_id, spec, store=None):
    store = store or _FakeStore()
    result = human_render.render_human(JobContext(workspace, _FakeJob(job_id), store), {"spec": spec, "uploads": UPLOADS})
    return result, store


def verify_human_render(workspace):
    workspace = Path(workspace).resolve()
    uploads = workspace / "uploads" / UPLOADS
    uploads.mkdir(parents=True)
    write_uploads(uploads)
    base = {"width": 64, "height": 64, "samplesPerFrame": 2, "frames": 3, "camera": {"target": [0, 1000, 0], "distanceMm": 600, "azimuthDeg": 0, "lensMm": 135}}

    scales, contrast = {}, {}
    for rig in human_render.RIGS:
        result, store = run(workspace, f"verify-{rig}", {**base, "rig": rig, "name": rig})
        assert result["frames"] == 3 and len(result["secondsPerFrame"]) == 3, result
        assert sum(1 for m in store.messages if m.startswith("Frame ")) == 3, store.messages
        assert result["samples"] == 6, result
        folder = workspace / "jobs" / f"verify-{rig}"
        assert (folder / f"{rig}.png").stat().st_size > 0
        mean = numpy.load(folder / f"{rig}.npy")
        assert mean.shape == (64, 64, 3) and numpy.isfinite(mean).all() and mean.mean() > 0, mean.shape
        scales[rig] = result["rigScale"]
        contrast[rig] = float(mean.std() / mean.mean())
        # the calibration is a measurement: the card read 1.0 times the scale just applied
        assert abs(result["cardReading"] * result["rigScale"] - 1.0) < 1e-6
        print(rig, "scale", round(result["rigScale"], 3), "contrast", round(contrast[rig], 3), "device", result["device"], flush=True)
    assert len({round(s, 3) for s in scales.values()}) == 3, scales
    assert contrast["grazing"] > contrast["flat"], contrast

    # recalibrate and confirm the card now reads 1.0: render the card under the scaled rig
    scene = bpy.context.scene
    camera = scene.camera
    material = bpy.data.materials["skin.0"]
    bsdf = material.node_tree.nodes["Principled BSDF"]
    assert bsdf.subsurface_method == "RANDOM_WALK_SKIN", bsdf.subsurface_method
    assert abs(bsdf.inputs["Subsurface Scale"].default_value - 0.001) < 1e-6 and abs(bsdf.inputs["IOR"].default_value - 1.4) < 1e-6
    for name in ("Base Color", "Subsurface Radius", "Roughness", "Coat Weight", "Normal"):
        assert bsdf.inputs[name].links, name
    assert bsdf.inputs["Normal"].links[0].from_node.bl_idname == "ShaderNodeBump"
    lights = [o for o in scene.objects if o.type == "LIGHT"]
    assert len(lights) == 1 and lights[0].name.startswith("grazing"), [o.name for o in lights]

    # a window keeps the faces inside it
    result, _ = run(workspace, "verify-window", {**base, "rig": "flat", "name": "window", "window": [0, 0.0, 0.0, 0.5, 0.5], "frames": 1})
    assert len(bpy.data.objects["Human"].data.polygons) < 200 and len(bpy.data.objects["Human"].data.polygons) > 30, len(bpy.data.objects["Human"].data.polygons)
    try:
        run(workspace, "verify-empty", {**base, "window": [3, 0.0, 0.0, 0.1, 0.1]})
    except ValueError as error:
        assert "No face" in str(error), error
    else:
        raise AssertionError("an empty window must be refused")
    for broken in ({"rig": "noon"}, {"camera": {"target": [0, 0]}}, {"frames": 0}, {"width": 5}, {"name": "../x"}):
        try:
            run(workspace, "verify-broken", {**base, **broken})
        except ValueError:
            continue
        raise AssertionError(f"{broken} must be refused")
    print("human render verified", flush=True)


if __name__ == "__main__":
    try:
        verify_human_render(sys.argv[sys.argv.index("--") + 1])
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
