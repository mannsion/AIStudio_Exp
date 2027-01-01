"""human_build, human_look and human_measure over fake stages (anatomy.human.stages is replaced by a fake module)."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from anatomy.human import session
from anatomy.human.graph import Output, Stage
from anatomy.job import Job
from anatomy.ops import human_build, human_look, human_measure

CALLS = {}


def tetra():
    V = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 100]], float)
    return V, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def fake_graph():
    def shell(ctx):
        CALLS["shell"] = CALLS.get("shell", 0) + 1
        V, F = tetra()
        ctx.step("fit", 1, 2)
        ctx.log("shell fitted")
        ctx.show("skin", "skin", V * float(ctx.dial("body.scale", 1)), F)
        return Output({"skin.vertices": V * float(ctx.dial("body.scale", 1)), "skin.faces": F}, {"volume": 1.0})

    def check(ctx):
        CALLS["check"] = CALLS.get("check", 0) + 1
        from anatomy.human import gates
        return Output({}, {"mass": float(ctx.dial("fat.mass", 0))}, [gates.max_gate("mass", "Mass", float(ctx.dial("fat.mass", 0)), 10)])

    return [Stage("shell", "Shell", (), ("body.",), shell), Stage("check", "Check", ("shell",), ("fat.",), check)]


@pytest.fixture(autouse=True)
def fake(monkeypatch, tmp_path):
    mod = types.ModuleType("anatomy.human.stages")
    mod.graph = fake_graph
    monkeypatch.setitem(sys.modules, "anatomy.human.stages", mod)
    monkeypatch.setenv("ANATOMY_DATA", str(tmp_path / "data"))
    session.STORE.clear()
    CALLS.clear()
    yield
    session.STORE.clear()


def job(op, params, tmp_path):
    folder = tmp_path / f"job-{op}"
    folder.mkdir(exist_ok=True)
    return Job("j", op, params, [], folder)


def build(tmp_path, dials=None, **kw):
    j = job("human_build", {"humanId": "h1", "dials": dials or {}, "seed": 0, **kw}, tmp_path)
    return j, human_build.run(j)


def test_build_reports_and_writes_report(tmp_path):
    j, r = build(tmp_path)
    assert r["revision"] == 1 and [s["stage"] for s in r["stages"]] == ["shell", "check"] and r["blocked"] == []
    assert r["numbers"]["shell.volume"] == 1.0
    assert json.loads(j.output("report.json").read_text()) == r
    assert list((j.folder / "live").glob("*.part"))


def test_edit_reruns_only_readers_and_reshows_cached_meshes(tmp_path):
    build(tmp_path)
    j, r = build(tmp_path, {"fat.mass": 3})
    assert CALLS == {"shell": 1, "check": 2} and r["revision"] == 2
    assert r["stages"][0]["cached"] and not r["stages"][1]["cached"]
    assert list((j.folder / "live").glob("*.part"))  # the cached shell is shown again


def test_blocked_gate_is_reported(tmp_path):
    _, r = build(tmp_path, {"fat.mass": 50})
    assert [b["id"] for b in r["blocked"]] == ["mass"] and r["blocked"][0]["stage"] == "check"


def test_up_to_and_params(tmp_path):
    _, r = build(tmp_path, upTo="shell")
    assert len(r["stages"]) == 1
    for bad in ({"humanId": ""}, {"humanId": "h", "dials": 3}, {"humanId": "h", "seed": 1.5}):
        with pytest.raises(ValueError):
            human_build.run(job("human_build", bad, tmp_path))
    with pytest.raises(ValueError):
        human_build.run(job("human_build", {"humanId": "../x", "dials": {}}, tmp_path))


def test_missing_stages_module_fails_only_build(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "anatomy.human.stages", None)
    with pytest.raises(ImportError):
        build(tmp_path)


def test_measure_needs_a_build_then_returns_it(tmp_path):
    with pytest.raises(ValueError):
        human_measure.run(job("human_measure", {"humanId": "h1"}, tmp_path))
    build(tmp_path, {"fat.mass": 50})
    r = human_measure.run(job("human_measure", {"humanId": "h1"}, tmp_path))
    assert r["stages"][1]["gates"][0]["passed"] is False and "seconds" not in r["stages"][0] and r["blocked"]


def test_look_uses_last_mesh_and_fixed_camera(monkeypatch, tmp_path):
    from PIL import Image

    seen = []
    looks = types.ModuleType("anatomy.human.looks")
    looks.RIGS = {"portrait": None}

    def sheet(V, F, **kw):
        seen.append((V.copy(), kw))
        return Image.new("L", (8, 8))

    looks.sheet = sheet
    monkeypatch.setitem(sys.modules, "anatomy.human.looks", looks)
    import anatomy.human
    monkeypatch.setattr(anatomy.human, "looks", looks, raising=False)
    params = {"humanId": "h1", "layer": "skin", "center": [0, 50, 0], "spanMm": 300}
    with pytest.raises(ValueError):
        human_look.run(job("human_look", params, tmp_path))
    build(tmp_path, {"body.scale": 2})
    a = human_look.run(job("human_look", params, tmp_path))
    b = human_look.run(job("human_look", params, tmp_path))
    assert a["file"] == "look.png" and a["cameraFacts"] == b["cameraFacts"] and a["cameraFacts"]["distanceM"] == 3.0
    assert seen[0][0].max() == 200 and seen[0][1] == seen[1][1]
    with pytest.raises(ValueError):
        human_look.run(job("human_look", {**params, "layer": "bone"}, tmp_path))
    with pytest.raises(ValueError):
        human_look.run(job("human_look", {**params, "rig": "nope"}, tmp_path))
    assert (tmp_path / "job-human_look" / "look.png").is_file()


def test_store_holds_two_humans():
    for h in ("a", "b", "c"):
        session.store(h, Path("."), fake_graph())
    assert session.STORE.peek("a") is None and session.STORE.peek("c") is not None
