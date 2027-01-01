"""The face_rig tool on a sphere head (radius 0.1 m, centre 1.6 m up, canonical frame); driven by Verify-FaceStage.ps1.

Two sockets are cut in its front, a closed lid is written for each by sliding the rim over a sphere just outside the eyeball,
and the jaw weight falls from 1 below the mouth to 0 above it. The tool is called through the server's JobContext and:

- the blink covers more of the iris disc than the open eye and its gap is smaller; lids are counted, finite;
- the jaw opens a positive angle and drops the chin more than it moves the cheeks;
- the exported GLB carries the head-rooted face bones, both blink shape keys and the eyeballs;
- each closed eye is rendered; a jaw preview renders each candidate and exports nothing;
- a spec without the jaw bone is refused.
"""

import json
import math
from pathlib import Path
import sys
import threading

import bpy
import bmesh
import numpy
from mathutils import Vector

SERVICE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVICE_ROOT))

from server.context import JobContext  # noqa: E402


UPLOADS = "face"
HEAD_R = 0.1
CENTRE = numpy.array([0.0, 1.6, 0.0])
EYE_R = 0.012
HOLE_R = 0.011
DIRECTIONS = {"l": numpy.array([0.32, 0.2, 0.93]), "r": numpy.array([-0.32, 0.2, 0.93])}


class _FakeJob:
    def __init__(self, name):
        self.id = name
        self.cancel_event = threading.Event()


class _FakeStore:
    def progress(self, job_id, fraction, message):
        print(f"[{fraction:.2f}] {message}", flush=True)


def _unit(v):
    return v / numpy.linalg.norm(v)


def canonical(v):
    return numpy.array([v[0], v[2], -v[1]])


def blender(v):
    return (v[0], -v[2], v[1])


def build_head(folder):
    """The sphere with two holes, exported as a GLB; its canonical vertices and the rim of each hole."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=HEAD_R)
    bmesh.ops.translate(bm, vec=blender(CENTRE), verts=bm.verts)
    holes = {side: blender(CENTRE + _unit(d) * HEAD_R) for side, d in DIRECTIONS.items()}
    doomed = [f for f in bm.faces if any((f.calc_center_median() - Vector(h)).length < HOLE_R for h in holes.values())]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    for face in bm.faces:
        face.smooth = True
    mesh = bpy.data.meshes.new("head")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("head", mesh)
    bpy.context.scene.collection.objects.link(obj)
    folder.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(folder / "body.surface.glb"), export_format="GLB", use_selection=False)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    rim = [canonical(v.co) for v in bm.verts if v.is_boundary]
    points = numpy.array([canonical(v.co) for v in bm.verts])
    bm.free()
    return points, numpy.array(rim)


def eye_centre(side):
    return CENTRE + _unit(DIRECTIONS[side]) * (HEAD_R - EYE_R * 0.5)


def lid_rows(rim):
    meet = math.asin(-0.25)
    rows = []
    for side_index, side in enumerate(("l", "r")):
        c = eye_centre(side)
        near = rim[numpy.linalg.norm(rim - c, axis=1) < 2.5 * EYE_R]
        for p in near:
            d = p - c
            elevation = math.atan2(d[1], d[2])
            upper = elevation > meet
            angle = meet - 0.05 if upper else meet + 0.05
            shell = EYE_R + 0.001 + (0.0005 if upper else 0.0)
            rho = max(math.hypot(d[1], d[2]), math.sqrt(max(0.0, shell * shell - d[0] * d[0])))
            target = [c[0] + d[0], c[1] + rho * math.sin(angle), c[2] + rho * math.cos(angle)]
            rows.append([*p, *target, side_index, 0 if upper else 1, 1.0])
    return numpy.array(rows, dtype="<f4")


def jaw_rows(points):
    weight = numpy.clip((1.56 - points[:, 1]) / 0.04, 0, 1)
    return numpy.column_stack([points, weight]).astype("<f4")


def spec(mode="rig"):
    chin = (CENTRE + _unit(numpy.array([0, -0.8, 0.6])) * HEAD_R).tolist()
    pivot = [0.0, 1.6, -0.01]
    bones = [{"id": "jaw", "parent": "head", "head": pivot, "tail": chin, "bind": "jaw"}]
    eyes = []
    for side in ("l", "r"):
        c = eye_centre(side).tolist()
        eyes.append({"side": side, "centre": c, "radius": EYE_R, "iris": [0.25, 0.16, 0.09]})
        bones.append({"id": f"eye.{side}", "parent": "head", "head": c, "tail": [c[0], c[1], c[2] + 0.024], "bind": "eye", "side": side})
        bones.append({"id": f"lid.upper.{side}", "parent": "head", "head": c, "tail": [c[0], c[1] + 0.012, c[2] + 0.012], "bind": "lid", "side": side, "lid": "upper"})
        bones.append({"id": f"lid.lower.{side}", "parent": "head", "head": c, "tail": [c[0], c[1] - 0.012, c[2] + 0.012], "bind": "lid", "side": side, "lid": "lower"})
    lower_lip = (CENTRE + _unit(numpy.array([0, -0.5, 0.85])) * HEAD_R).tolist()
    bones.append({"id": "lip.lower", "parent": "jaw", "head": lower_lip, "tail": [lower_lip[0], lower_lip[1], lower_lip[2] + 0.01], "bind": "falloff", "falloffM": 0.008})
    cheeks = [(CENTRE + _unit(numpy.array([s * 0.7, 0.0, 0.7])) * HEAD_R).tolist() for s in (1, -1)]
    out = {
        "mode": mode, "surfaceGlb": "body.surface.glb", "interiorGlb": None, "lids": "lids.f32", "jawWeights": "jaw.f32",
        "eyes": eyes, "head": {"head": [0.0, 1.5, 0.0], "tail": [0.0, 1.7, 0.0]}, "bones": bones,
        "jaw": {"pivot": pivot, "axis": [1, 0, 0], "maxDeg": 30, "stepDeg": 3, "probeDeg": 15},
        "chin": chin, "cheeks": cheeks, "cheekRadiusM": 0.015, "mouth": None,
        "render": {"width": 96, "height": 96, "samples": 2, "distanceM": 0.1},
    }
    if mode == "jaw-preview":
        out["candidates"] = [{"id": "rigid", "pivot": pivot, "axis": [1, 0, 0]}, {"id": "condyle", "pivot": [0.0, 1.59, 0.0], "axis": [1, 0, 0]}]
    return out


def verify_face_stage(workspace):
    workspace = Path(workspace).resolve()
    folder = workspace / "uploads" / UPLOADS
    points, rim = build_head(folder)
    lid_rows(rim).tofile(str(folder / "lids.f32"))
    jaw_rows(points).tofile(str(folder / "jaw.f32"))

    from pipeline.face_stage import face_rig
    context = JobContext(workspace, _FakeJob("verify-face"), _FakeStore())
    result = face_rig(context, {"spec": spec(), "uploads": UPLOADS})
    job_dir = workspace / "jobs" / "verify-face"
    for side in ("l", "r"):
        eye = result["blink"][side]
        assert eye["closedCovered"] > eye["openCovered"], eye
        assert eye["gapM"] < eye["openGapM"], eye
        assert eye["intersections"] >= 0
        assert (job_dir / f"blink-{side}.png").stat().st_size > 0
    assert result["jaw"]["openDeg"] > 0, result["jaw"]
    assert result["cheekRatio"] is not None and result["cheekRatio"] < 1, result["cheekRatio"]
    assert result["unmatched"]["jaw"] == 0

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(job_dir / "body.face.glb"), disable_bone_shape=True)
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(armatures) == 1
    names = {bone.name for bone in armatures[0].data.bones}
    for name in ("head", "jaw", "eye.l", "eye.r", "lid.upper.l", "lid.lower.r", "lip.lower"):
        assert name in names, f"{name} missing from {sorted(names)}"
    assert armatures[0].data.bones["jaw"].parent.name == "head"
    keyed = [o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys]
    assert keyed and {"blink.l", "blink.r"} <= set(keyed[0].data.shape_keys.key_blocks.keys())
    assert sum(1 for o in bpy.data.objects if o.type == "MESH") == 3

    preview = face_rig(JobContext(workspace, _FakeJob("verify-face-preview"), _FakeStore()), {"spec": spec("jaw-preview"), "uploads": UPLOADS})
    assert preview["renders"] == ["jaw-rigid.png", "jaw-condyle.png"]
    assert not (workspace / "jobs" / "verify-face-preview" / "body.face.glb").exists()

    broken = spec()
    broken["bones"] = [bone for bone in broken["bones"] if bone["id"] != "jaw" and bone["parent"] != "jaw"]
    try:
        face_rig(JobContext(workspace, _FakeJob("verify-face-broken"), _FakeStore()), {"spec": broken, "uploads": UPLOADS})
    except ValueError as error:
        assert "jaw" in str(error)
    else:
        raise AssertionError("a face without a jaw was accepted")

    return {"status": "passed", "blink": result["blink"], "jaw": result["jaw"], "cheekRatio": result["cheekRatio"]}


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    try:
        print(json.dumps(verify_face_stage(arguments[0]), indent=2))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
