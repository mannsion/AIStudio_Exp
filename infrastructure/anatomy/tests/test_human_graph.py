"""The human engine's stage graph and gates, over fake stages of numpy arrays."""
import numpy as np
import pytest

from anatomy.human import gates
from anatomy.human.gates import Gate, GateError
from anatomy.human.graph import Context, Graph, Output, Stage
from anatomy.job import Cancelled


def make(counter, *, wobble=False):
    def a(ctx: Context):
        counter["a"] = counter.get("a", 0) + 1
        h = float(ctx.dial("body.height", 1700))
        return Output({"p": np.array([[h, 0.0, 0.0]], np.float32)}, {"height": h})

    def b(ctx: Context):
        counter["b"] = counter.get("b", 0) + 1
        fat = float(ctx.dial("fat.belly", 0))
        # a fat dial under the quantum does not move the output
        return Output({"q": ctx.deps["a"].arrays["p"] + (fat * 0.001 if wobble else 0.0)}, {} if wobble else {"fat": fat})

    def c(ctx: Context):
        counter["c"] = counter.get("c", 0) + 1
        return Output({"r": ctx.deps["b"].arrays["q"] * 2}, {})

    return [Stage("a", "A", (), ("body.",), a), Stage("b", "B", ("a",), ("fat.",), b), Stage("c", "C", ("b",), (), c)]


def test_cache_hits_and_dial_only_reruns_readers(tmp_path):
    n = {}
    g = Graph(make(n), tmp_path)
    r = g.run({"body.height": 1700, "fat.belly": 1}, 0)
    assert [r[s].cached for s in "abc"] == [False] * 3 and n == {"a": 1, "b": 1, "c": 1}
    r = g.run({"body.height": 1700, "fat.belly": 1}, 0)
    assert all(x.cached for x in r.values()) and n == {"a": 1, "b": 1, "c": 1}
    r = g.run({"body.height": 1700, "fat.belly": 2}, 0)
    assert [r[s].cached for s in "abc"] == [True, False, False] and n == {"a": 1, "b": 2, "c": 2}
    r = g.run({"body.height": 1700, "fat.belly": 2, "unread.x": 5}, 0)
    assert all(x.cached for x in r.values())


def test_seed_changes_key():
    n = {}
    g = Graph(make(n))
    g.run({}, 0)
    g.run({}, 1)
    assert n["a"] == 2


def test_early_cutoff_when_output_unchanged():
    n = {}
    g = Graph(make(n, wobble=True))
    g.run({"fat.belly": 1}, 0)
    r = g.run({"fat.belly": 2}, 0)  # 0.001 mm: below the 10 micrometre quantum
    assert r["b"].cached is False and r["c"].cached is True and n["c"] == 1


def test_up_to_runs_only_ancestors():
    n = {}
    g = Graph(make(n))
    r = g.run({}, 0, up_to="b")
    assert list(r) == ["a", "b"] and "c" not in n
    with pytest.raises(ValueError):
        g.run({}, 0, up_to="zzz")


def test_disk_reload(tmp_path):
    n = {}
    Graph(make(n), tmp_path).run({"body.height": 1800}, 0)
    n2 = {}
    g2 = Graph(make(n2), tmp_path)
    r = g2.run({"body.height": 1800}, 0)
    assert n2 == {} and all(x.cached for x in r.values())
    assert g2.outputs["a"].arrays["p"][0, 0] == 1800 and r["a"].numbers == {"height": 1800}
    assert (tmp_path / "a" / r["a"].key / "record.json").is_file()


def test_memory_lru_is_bounded():
    n = {}
    g = Graph(make(n), memory_bytes=1)
    g.run({}, 0)
    assert len(g._memory) == 1


def test_cancellation_between_stages():
    n = {}
    g = Graph(make(n))
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 2:
            raise Cancelled()

    with pytest.raises(Cancelled):
        g.run({}, 0, check=check)
    assert n == {"a": 1}


def test_callback_order_and_cached_flag():
    n = {}
    g = Graph(make(n))
    seen = []
    g.run({}, 0, on_stage=lambda *a: seen.append(a[:2] + (a[3],)))
    assert seen == [("a", "running", False), ("a", "done", False), ("b", "running", False), ("b", "done", False),
                    ("c", "running", False), ("c", "done", False)]
    seen.clear()
    g.run({}, 0, on_stage=lambda *a: seen.append(a[:2] + (a[3],)))
    assert seen == [("a", "done", True), ("b", "done", True), ("c", "done", True)]


def test_failed_gate_stops_and_reports():
    def bad(ctx):
        g = gates.bounds_gate("mass", "Mass", 500, hi=300, region="body", fix="Lower mass.", example=80)
        return Output({}, {"mass": 500}, [g])

    ran = []
    stages = [Stage("s0", "S0", (), (), bad), Stage("s1", "S1", ("s0",), (), lambda c: ran.append(1) or Output())]
    r = Graph(stages).run({}, 0)
    assert list(r) == ["s0"] and r["s0"].state == "blocked" and not r["s0"].gates[0].passed and not ran
    j = r["s0"].to_json()["gates"][0]
    assert j["cause"] and j["fix"] == "Lower mass." and j["example"] == 80 and j["region"] == "body"


def test_age_gate_refuses_at_start():
    def s0(ctx):
        gates.require_adult(ctx.dial("brief.age", 0))
        return Output()

    g = Graph([Stage("s0", "Brief", (), ("brief.",), s0)])
    r = g.run({"brief.age": 17}, 0)
    assert r["s0"].state == "blocked" and r["s0"].gates[0].id == "age"
    assert g.run({"brief.age": 18}, 0)["s0"].state == "done"


def test_graph_rejects_bad_declarations():
    s = Stage("a", "A", ("missing",), (), lambda c: Output())
    with pytest.raises(ValueError):
        Graph([s])
    with pytest.raises(ValueError):
        Graph([Stage("a", "A", (), (), lambda c: Output())] * 2)


def test_output_hash_quantizes():
    a = Output({"x": np.array([1.0, 2.0])})
    assert a.hash() == Output({"x": np.array([1.0002, 2.0003])}).hash()
    assert a.hash() != Output({"x": np.array([1.0, 2.05])}).hash()
    assert a.hash() != Output({"y": np.array([1.0, 2.0])}).hash()


def cube():
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    return V, F


def test_mesh_gates():
    _, F = cube()
    assert gates.edge_counts(F) == (0, 0)
    assert gates.watertight_gate("w", "Skin", F).passed
    open_ = F[:-1]
    assert gates.edge_counts(open_)[0] == 3 and not gates.watertight_gate("w", "Skin", open_).passed
    fin = np.vstack([F, [[0, 1, 8]]])  # a third face on the edge 0-1
    assert gates.edge_counts(fin)[1] == 1
    assert gates.components(F) == 1
    two = np.vstack([F, F + 8])
    assert gates.components(two) == 2 and not gates.components_gate("c", "Pieces", two).passed
    assert gates.components_gate("c", "Pieces", two, 2).passed


def test_bound_gates():
    assert gates.min_gate("m", "M", 5, 3).passed and not gates.min_gate("m", "M", 2, 3).passed
    assert gates.max_gate("m", "M", 2, 3).passed and not gates.max_gate("m", "M", 4, 3).passed
    assert not gates.bounds_gate("m", "M", float("nan"), lo=0, hi=1).passed
    assert gates.bounds_gate("m", "M", 1, lo=0, hi=1).passed
    assert gates.age_gate(18).passed and not gates.age_gate(17.9).passed and not gates.age_gate("x").passed
    with pytest.raises(GateError):
        gates.require_adult(12)
    assert isinstance(gates.Diagnostic("d", "D", 1.0).to_json(), dict)
