"""The `plan_build` op's stages on a three-bone plan in a temporary folder: the skeleton stage writes every output, the GLB
readable with one closed node per bone named by its instance id, skeleton.json in the canonical frame and stature-closed, a
pose applied by id; the muscles stage resumes the cached skeleton; params are refused in words."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
pytest.importorskip("open3d")
pytest.importorskip("pygltflib")

from anatomy.job import Job  # noqa: E402
from anatomy.ops import plan_build  # noqa: E402
from anatomy.plan import bones, build_cache, export, field as F  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_cache():
    build_cache.clear()
    yield
    build_cache.clear()


@bones.generator("test_build_rod")
def _rod(ctx):
    L = ctx.dim("max_length")
    r = ctx.dim("radius")
    z = torch.zeros((), dtype=ctx.dtype)
    bump = F.Sphere(torch.stack([r, -L / 2, z]), r * 0.6)
    return bones.BoneShape(F.Union([F.Capsule(torch.zeros(3, dtype=ctx.dtype), torch.stack([z, -L, z]), r), bump]),
                           landmarks={"lateral_bump": bump.c})


def write_plan(folder):
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "mini", "sexes": ["F", "M"],
        "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
        "root": {"floor": 10, "top": "pelvis.top", "scalp": 5},
        "closure": {"stature": True}}))
    (folder / "bones").mkdir()
    (folder / "bones" / "a.json").write_text(json.dumps({"records": [
        {"id": "pelvis", "class": "segment", "frame": "root",
         "dims": {"width": {"F": [180, 10], "M": [170, 10], "src": "test", "scale": "A"}},
         "anchors": {"acetabulum": {"pos": ["pelvis.width/2", 0, 0]},
                     "top": {"pos": [0, "700*closure.stature", 0]}}},
        {"id": "femur", "sides": ["L", "R"], "class": "long", "generator": "test_build_rod", "frame": {"joint": "hip"},
         "dims": {"max_length": {"F": [400, 20], "M": [440, 20], "src": "test", "scale": "L"},
                  "radius": {"both": [12, 1], "src": "test"}},
         "anchors": {"knee": {"pos": [0, "-femur.max_length", 0]}}}]}))
    (folder / "bones" / "b.json").write_text(json.dumps({"records": [
        {"id": "tibia", "sides": ["L", "R"], "class": "long", "generator": "test_build_rod", "frame": {"joint": "knee"},
         "dims": {"max_length": {"F": [380, 20], "M": [410, 20], "src": "test", "scale": "L"},
                  "radius": {"both": [10, 1], "src": "test"}},
         "anchors": {"heel": {"pos": [0, "-tibia.max_length", 0], "contact": True}}}]}))
    (folder / "joints.json").write_text(json.dumps({"records": [
        {"id": "hip", "sides": ["L", "R"], "type": "ball", "parent": "pelvis", "child": "femur", "at": "acetabulum",
         "rest": [0, 0, -5],
         "dofs": [{"name": "flexion", "axis": "X", "sign": -1}, {"name": "abduction", "axis": "Z", "sign": 1}]},
        {"id": "knee", "sides": ["L", "R"], "type": "hinge", "parent": "femur", "child": "tibia", "at": "knee",
         "rest_world": [0, 0, 0], "dofs": [{"name": "flexion", "axis": "X", "sign": 1}]}]}))
    (folder / "dials.json").write_text(json.dumps({"records": [
        {"id": "sex", "kind": "choice", "options": ["F", "M"], "default": "F"},
        {"id": "stature", "kind": "number", "min": 1000, "max": 2200, "default": "mean", "mean_of": "stature_mm"},
        {"id": "mass", "kind": "number", "min": 30, "max": 200, "default": "mean", "mean_of": "mass_kg"}]}))
    (folder / "poses.json").write_text(json.dumps({"records": [
        {"id": "step", "joints": {"hip_L": {"flexion": 40}}}]}))
    return folder


def run_op(tmp_path, **params):
    plan = write_plan(tmp_path / "plan") if not (tmp_path / "plan").exists() else tmp_path / "plan"
    out = tmp_path / "job"
    out.mkdir(exist_ok=True)
    job = Job("j", "plan_build", {"plan": str(plan), "voxel": 2.0, "previewSize": [48, 64], **params}, [], out)
    return job, plan_build.run(job)


def test_the_skeleton_stage_writes_every_output(tmp_path):
    job, result = run_op(tmp_path, dials={"stature": 1700})
    names = set(job.outputs)
    assert {"layers.glb", "skeleton.json", "preview.png", "report.json"} <= names
    assert result["stage"] == "skeleton" and result["ligaments"] == 0
    assert result["bones"] == 4 and result["vertices"] > 0 and result["faces"] > 0
    assert result["statureMm"] == pytest.approx(1700.0, abs=1e-3)

    meshes = export.read_glb_meshes(job.folder / "layers.glb")
    assert sorted(m["name"] for m in meshes) == ["femur_L", "femur_R", "tibia_L", "tibia_R"]
    assert all(m["extras"]["layer"] == "bone" for m in meshes)
    femur = next(m for m in meshes if m["name"] == "femur_L")
    assert 0.3 < np.ptp(femur["vertices_m"][:, 1]) < 0.5  # metres, along +Y
    assert femur["vertices_m"][:, 0].mean() > 0  # the left femur on +X

    skel = json.loads((job.folder / "skeleton.json").read_text())
    assert skel["schema"] == "aistudio.body-skeleton/1"
    assert set(skel["bones"]) == {"pelvis", "femur_L", "femur_R", "tibia_L", "tibia_R"}
    assert skel["bones"]["femur_L"]["joint"] == "hip_L" and skel["bones"]["pelvis"]["joint"] is None
    assert np.asarray(skel["bones"]["femur_L"]["frame"]).shape == (4, 4)
    knee = skel["joints"]["knee_R"]
    assert knee["parent"] == "femur_R" and knee["child"] == "tibia_R" and knee["type"] == "hinge"
    assert knee["center"][0] < 0
    assert skel["landmarks"]["tibia_L.heel"][1] == pytest.approx(10.0, abs=1e-6)
    assert "femur_R.lateral_bump" in skel["landmarks"]
    assert skel["statureMm"] == pytest.approx(1700.0, abs=1e-3) and skel["liftMm"] is not None
    assert skel["dials"]["stature"] == 1700

    report = json.loads((job.folder / "report.json").read_text())
    assert set(report["seconds"]) >= {"resolve", "skeleton", "bones", "extract", "write", "total"}
    assert all(b["watertight"] for b in report["bones"].values())
    assert report["counts"]["bones"] == 4
    assert report["stage"] == "skeleton" and report["cache"] == {"skeleton": "miss"}

    from PIL import Image

    with Image.open(job.folder / "preview.png") as im:
        assert im.size == (4 * 48, 64)
    import importlib
    import importlib.util

    measure = importlib.util.find_spec("anatomy.plan.measure") is not None and \
        hasattr(importlib.import_module("anatomy.plan.measure"), "measure_skeleton")
    assert ("measurements.json" in names) == measure


def test_a_pose_by_id_moves_the_knee_forward(tmp_path):
    job, _ = run_op(tmp_path, pose="step")
    posed = json.loads((job.folder / "skeleton.json").read_text())
    assert posed["joints"]["hip_L"]["pose"] == {"flexion": 40.0}
    left, right = posed["joints"]["knee_L"]["center"], posed["joints"]["knee_R"]["center"]
    assert left[2] > right[2] + 100


def test_params_are_refused_in_words(tmp_path):
    with pytest.raises(ValueError, match="There is no layer"):
        run_op(tmp_path, layers=["bones", "hair"])
    with pytest.raises(ValueError, match="stage must be"):
        run_op(tmp_path, stage="flesh")
    with pytest.raises(ValueError, match="skin stage"):
        run_op(tmp_path, stage="muscles", body=True)
    with pytest.raises(ValueError, match="no pose"):
        run_op(tmp_path, pose="split")
    with pytest.raises(ValueError, match="does not have"):
        run_op(tmp_path, pose={"elbow_L": {"flexion": 10}})
    with pytest.raises(ValueError, match="previewSize"):
        run_op(tmp_path, previewSize=[0, 10])
    job, _ = run_op(tmp_path, voxel=5.0)
    report = json.loads((job.folder / "report.json").read_text())
    assert report["voxelMm"] == 2.0 and any("clamped" in w for w in report["warnings"])


def test_the_same_skeleton_is_taken_from_the_cache_and_the_muscles_stage_resumes_it(tmp_path):
    def sub(name):
        (tmp_path / name).mkdir()
        return tmp_path / name

    def cache_of(job):
        return json.loads((job.folder / "report.json").read_text())["cache"]

    first, _ = run_op(sub("a"), dials={"stature": 1700})
    again, _ = run_op(sub("b"), dials={"stature": 1700})
    assert cache_of(again) == {"skeleton": "hit"}
    assert (again.folder / "skeleton.json").read_text() == (first.folder / "skeleton.json").read_text()

    job, result = run_op(sub("c"), dials={"stature": 1700}, stage="muscles")
    assert cache_of(job) == {"skeleton": "hit", "muscles": "miss"}
    assert result["stage"] == "muscles" and result["muscles"] == 0 and result["muscleKg"] == 0.0

    job, _ = run_op(sub("d"), dials={"stature": 1650})
    assert cache_of(job) == {"skeleton": "miss"}
