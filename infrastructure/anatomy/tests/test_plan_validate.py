"""Plan validation and the plan_validate / plan_describe ops on a small plan written to a temporary folder: a good plan passes,
each kind of break gives its message, describe resolves per-sex defaults, and the real human plan validates once it is whole."""

import copy
import json
import time

import pytest

torch = pytest.importorskip("torch")

from anatomy.job import Job  # noqa: E402
from anatomy.ops import plan_describe, plan_validate  # noqa: E402
from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan.validate import validate  # noqa: E402


@bones.generator("test_validate_rod")
def _rod(ctx):
    L = ctx.dim("max_length")
    z = torch.zeros((), dtype=ctx.dtype)
    tip = torch.stack([z, -L, z])
    return bones.BoneShape(F.Capsule(torch.zeros(3, dtype=ctx.dtype), tip, ctx.dim("radius")), landmarks={"tip": tip})


def M(f, m, scale="L"):
    return {"F": [f, f * 0.05], "M": [m, m * 0.05], "src": "test", "scale": scale}


def good():
    files = {
        "plan.json": {
            "schema": "aistudio.bodyplan/1", "id": "mini", "label": "Mini", "sexes": ["F", "M"],
            "size": {"stature_mm": {"F": [1600, 60], "M": [1750, 70]}, "mass_kg": {"F": [60, 10], "M": [80, 12]}},
            "root": {"floor": 10, "top": "pelvis.top", "scalp": 5}, "closure": {"stature": True}, "counts": {"bones": 4}},
        "bones.json": {"records": [
            {"id": "pelvis", "class": "segment", "frame": "root", "dims": {"width": M(180, 170, "B")},
             "anchors": {"acetabulum": {"pos": ["pelvis.width/2", 0, 0]}, "top": {"pos": [0, "700*closure.stature", 0]}}},
            {"id": "femur", "sides": ["L", "R"], "class": "long", "generator": "test_validate_rod", "frame": {"joint": "hip"},
             "dims": {"max_length": M(400, 440), "radius": {"both": [12, 1], "unverified": True, "note": "guess"}},
             "derived": {"half": "femur.max_length/2"},
             "anchors": {"knee": {"pos": [0, "-femur.max_length", 0]}},
             "landmarks": {"tip": {"skin_visible": False, "note": "end"}}},
            {"id": "tibia", "sides": ["L", "R"], "class": "long", "generator": "test_validate_rod", "frame": {"joint": "knee"},
             "dims": {"max_length": M(380, 410), "radius": {"both": [10, 1], "src": "test"}},
             "anchors": {"heel": {"pos": [0, "-tibia.max_length", 0], "contact": True}},
             "landmarks": {"tip": {"skin_visible": True, "note": "end"}}}]},
        "joints.json": {"records": [
            {"id": "hip", "sides": ["L", "R"], "type": "ball", "parent": "pelvis", "child": "femur", "at": "acetabulum",
             "dofs": [{"name": "flexion", "axis": "X", "sign": -1, "norm": {"both": [-20, 120]}, "src": "test"},
                      {"name": "abduction", "axis": "Z", "sign": 1, "unverified": True}]},
            {"id": "knee", "sides": ["L", "R"], "type": "hinge", "parent": "femur", "child": "tibia", "at": "knee",
             "rest_world": [0, 0, 0], "dofs": [{"name": "flexion", "axis": [1, 0, 0], "sign": 1, "unverified": True}]}]},
        "dials.json": {"groups": [{"id": "identity", "label": "Identity"}, {"id": "proportions", "label": "Proportions"}],
                       "records": [
            {"id": "sex", "group": "identity", "kind": "choice", "options": ["F", "M"], "default": "F"},
            {"id": "stature", "group": "identity", "label": "Stature", "kind": "number", "unit": "mm", "min": 1000,
             "max": 2200, "step": 1, "default": "mean", "mean_of": "stature_mm"},
            {"id": "mass", "group": "identity", "kind": "number", "min": 30, "max": 200, "default": "mean", "mean_of": "mass_kg"},
            {"id": "legs", "group": "proportions", "kind": "number", "min": 0.8, "max": 1.2, "default": 1.0,
             "applies": [{"multiply": ["femur.max_length", "tibia.max_length"]}]}]},
        "poses.json": {"records": [{"id": "a_pose", "label": "A-pose"}]},
    }
    return files


def write(tmp_path, files):
    for name, doc in files.items():
        (tmp_path / name).write_text(json.dumps(doc))
    return tmp_path


def run_bad(tmp_path, change):
    files = copy.deepcopy(good())
    change(files)
    return validate(write(tmp_path, files))


def bone(files, bid):
    return next(r for r in files["bones.json"]["records"] if r["id"] == bid)


def joint(files, jid):
    return next(r for r in files["joints.json"]["records"] if r["id"] == jid)


def has(out, *words):
    assert not out["ok"]
    hits = [e for e in out["errors"] if all(w in e for w in words)]
    assert hits, out["errors"]


def test_a_good_plan_validates(tmp_path):
    out = validate(load_plan(write(tmp_path, good())))
    assert out["ok"], out["errors"]
    c = out["counts"]
    assert (c["bones"], c["segments"], c["joints"], c["dofs"], c["muscles"], c["dials"]) == (4, 1, 4, 6, 0, 4)
    assert c["measures"] == 5 and c["unverified"] == 1
    assert [r["field"] for r in out["ledger"]] == ["dims.radius"]


def test_a_measure_without_src_or_unverified(tmp_path):
    out = run_bad(tmp_path, lambda f: bone(f, "tibia")["dims"]["radius"].pop("src"))
    has(out, "bones tibia: dims.radius", "src")


def test_bad_sides(tmp_path):
    out = run_bad(tmp_path, lambda f: bone(f, "femur").__setitem__("sides", ["L", "X"]))
    has(out, "does not load", "femur", "sides")
    out = run_bad(tmp_path, lambda f: bone(f, "femur").__setitem__("sides", ["L"]))
    has(out, "bones femur", "sides must be")


def test_an_unknown_joint_parent(tmp_path):
    out = run_bad(tmp_path, lambda f: joint(f, "knee").__setitem__("parent", "thigh"))
    has(out, "joints knee", "parent bone 'thigh' does not exist")


def test_joint_fields(tmp_path):
    def change(f):
        k = joint(f, "knee")
        k["at"] = "nowhere"
        k["dofs"] = [{"name": "flexion", "axis": "W", "sign": 2, "norm": {"both": [10, 5]}}, {"name": "flexion", "axis": "X"}]
    out = run_bad(tmp_path, change)
    has(out, "joints knee", "at 'nowhere'")
    has(out, "DOF flexion", "axis must be")
    has(out, "DOF flexion", "sign must be")
    has(out, "DOF flexion", "norm.both", "not below")
    has(out, "DOF flexion", "used twice")
    out = run_bad(tmp_path, lambda f: joint(f, "knee").__setitem__("type", "fixed"))
    has(out, "joints knee", "fixed but it has")


def test_a_dial_nothing_reads(tmp_path):
    def change(f):
        f["dials.json"]["records"].append({"id": "zz_unread_dial", "group": "proportions", "kind": "number", "min": 0,
                                           "max": 2, "default": 1})
        f["dials.json"]["records"].append({"id": "zz_no_match_dial", "group": "proportions", "kind": "number", "min": 0,
                                           "max": 2, "default": 1, "applies": [{"multiply": ["nothing.*"]}]})
    out = run_bad(tmp_path, change)
    has(out, "dials zz_unread_dial", "nothing reads")
    has(out, "dials zz_no_match_dial", "nothing reads")
    assert not any("dials legs" in e or "dials stature" in e for e in out["errors"])


def test_a_dial_read_by_an_expression_or_a_module_is_read(tmp_path):
    def change(f):
        f["dials.json"]["records"].append({"id": "zz_expr_dial", "group": "proportions", "kind": "number", "min": 0,
                                           "max": 2, "default": 1})
        bone(f, "femur")["derived"]["scaled"] = "femur.max_length*dial.zz_expr_dial"
        f["dials.json"]["records"].append({"id": "zz_mod_dial", "group": "proportions", "kind": "number", "min": 0,
                                           "max": 2, "default": 1, "read_by": "anatomy.plan.skeleton"})
    out = run_bad(tmp_path, change)
    assert not any("zz_expr_dial" in e for e in out["errors"])
    has(out, "dials zz_mod_dial", "read_by names skeleton.py, which never mention it")


def test_dial_ranges_and_defaults(tmp_path):
    def change(f):
        f["dials.json"]["records"][3].update({"min": 1.3, "max": 1.2})
        f["dials.json"]["records"][2]["min"] = 70  # the female mean mass 60 is below it
    out = run_bad(tmp_path, change)
    has(out, "dials legs", "min 1.3 is not below max 1.2")
    has(out, "dials mass", "default for F is 60", "outside")


def test_a_dial_in_an_undeclared_group(tmp_path):
    out = run_bad(tmp_path, lambda f: f["dials.json"]["records"][3].update({"group": "aesthetics"}))
    has(out, "dials legs", "group 'aesthetics'", "not one of the declared dial groups")


def test_a_landmark_the_generator_does_not_return(tmp_path):
    out = run_bad(tmp_path, lambda f: bone(f, "tibia")["landmarks"].__setitem__("plateau", {"skin_visible": False}))
    has(out, "bones tibia_L", "plateau", "does not return")
    out = run_bad(tmp_path, lambda f: bone(f, "tibia").__setitem__("landmarks", {}))
    has(out, "bones tibia_R", "returns landmarks tip")


def test_a_generator_that_fails_names_its_bone(tmp_path):
    out = run_bad(tmp_path, lambda f: bone(f, "tibia")["dims"].pop("radius"))
    has(out, "bones tibia_L", "generator 'test_validate_rod' failed")
    out = run_bad(tmp_path, lambda f: bone(f, "tibia").__setitem__("generator", "no_such_generator"))
    has(out, "bones tibia", "'no_such_generator' is not registered")


def test_a_cycle_in_derived_values(tmp_path):
    def change(f):
        bone(f, "femur")["derived"] = {"a": "femur.b + 1", "b": "femur.a * 2"}
    out = run_bad(tmp_path, change)
    has(out, "Resolving the F defaults", "cycle", "femur.a", "femur.b")


def test_a_disconnected_bone(tmp_path):
    def change(f):
        f["bones.json"]["records"].append({"id": "orphan", "class": "irregular", "generator": "test_validate_rod",
                                           "frame": {"joint": "orphan_fix"}, "dims": {"max_length": M(10, 10),
                                           "radius": M(2, 2)}, "landmarks": {"tip": {"skin_visible": False}}})
        f["joints.json"]["records"].append({"id": "orphan_fix", "type": "fixed", "parent": "orphan", "child": "orphan",
                                            "at": "origin", "dofs": []})
        f["plan.json"]["counts"]["bones"] = 5
    out = run_bad(tmp_path, change)
    has(out, "skeleton", "not connected to the root", "orphan")


def test_a_wrong_bone_count(tmp_path):
    out = run_bad(tmp_path, lambda f: f["plan.json"]["counts"].__setitem__("bones", 206))
    has(out, "counts.bones is 206", "4 bones")


def test_references_name_declared_landmarks(tmp_path):
    def change(f):
        f["muscles.json"] = {"records": [{"id": "test_muscle", "sides": ["L", "R"], "origin": "femur.knee", "note": "a.b",
                                          "insertion": "tibia.nowhere", "path": [{"landmark": "shin.tip"}, "tibia.tip"]}]}
    out = run_bad(tmp_path, change)
    assert not any("'femur.knee'" in e or "'tibia.tip'" in e for e in out["errors"])
    has(out, "muscles test_muscle", "insertion 'tibia.nowhere'", "no landmark or anchor")
    has(out, "muscles test_muscle", "path 'shin.tip'", "no bone 'shin'")


def test_the_validate_op_writes_its_reports(tmp_path):
    (tmp_path / "plan").mkdir()
    plan = write(tmp_path / "plan", good())
    job = Job("j", "plan_validate", {"plan": str(plan)}, [], tmp_path)
    result = plan_validate.run(job)
    assert result["ok"] and result["errors"] == 0 and result["unverified"] == 1 and result["counts"]["bones"] == 4
    assert set(job.outputs) == {"validation.json", "ledger.json"}
    assert json.loads((tmp_path / "validation.json").read_text())["ok"] is True
    assert json.loads((tmp_path / "ledger.json").read_text())[0]["field"] == "dims.radius"


def test_describe_gives_sex_specific_defaults(tmp_path):
    (tmp_path / "plan").mkdir()
    plan = write(tmp_path / "plan", good())
    f = plan_describe.run(Job("j", "plan_describe", {"plan": str(plan)}, [], tmp_path))
    m = plan_describe.describe(load_plan(plan), "M")
    dial = {d["id"]: d for d in f["dials"]}
    assert dial["stature"]["default"] == 1600 and {d["id"]: d for d in m["dials"]}["stature"]["default"] == 1750
    assert dial["stature"]["unit"] == "mm" and dial["stature"]["min"] == 1000 and dial["sex"]["options"] == ["F", "M"]
    assert f["label"] == "Mini" and f["sexes"] == ["F", "M"] and [g["id"] for g in f["groups"]] == ["identity", "proportions"]
    assert f["poses"] == [{"id": "a_pose", "label": "A-pose"}] and f["counts"]["bones"] == 4
    assert json.loads((tmp_path / "describe.json").read_text()) == f
    with pytest.raises(ValueError):
        plan_describe.describe(load_plan(plan), "X")


def test_the_human_plan_validates():
    plan = load_plan("human")
    have = sum(1 for r in plan.bones.values() if r.get("class") not in ("segment", "measures"))
    if have < 206:
        pytest.skip(f"the human plan has {have} of 206 bones while its regions are written")
    t = time.monotonic()
    out = validate(plan)
    assert time.monotonic() - t < 60
    assert out["ok"], "\n".join(out["errors"][:40])
    assert out["counts"]["bones"] == 206
