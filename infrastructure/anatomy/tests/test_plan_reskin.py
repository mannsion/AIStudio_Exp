"""The inside-out skin's composition (anatomy/plan/body.py): `reskin` lays a new fat surface on a finished build (the skin moves,
the bones and muscles are the build's own objects), the envelope leaves the visceral organs out of its tissue, and `grow` hands
the depot amplitudes to the fat field."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("skimage")

from anatomy.plan import body as body_mod, envelope as EV, field as F  # noqa: E402
from anatomy.plan.body import Part, grow, reskin, segment_point  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PlanError, load_plan  # noqa: E402
from test_plan_body import stand_in, standin_muscles  # noqa: E402
from test_plan_envelope import ENVELOPE  # noqa: E402

D = torch.float64


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("reskin")
    stand_in(folder, "own")
    fat = json.loads((folder / "fat" / "test.json").read_text())
    fat["envelope"] = ENVELOPE
    (folder / "fat" / "test.json").write_text(json.dumps(fat))
    plan = load_plan(folder)
    res = resolve(plan, {})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(body_mod, "_muscle_builder", lambda: standin_muscles)
        built = grow(plan, res, {}, "soft", dtype=D)
    return plan, res, built


def test_reskin_moves_the_skin_with_the_fat_and_keeps_the_inner_anatomy(world):
    _, res, built = world
    thin = built.fat_thickness
    thick = F.Fn(lambda p: 2.0 * thin.value(p), 2.0 * thin.max())
    fat = built.envelope.refat(thick)
    again = reskin(built, fat, res, thickness=thick)
    assert again.bones is built.bones and again.muscles is built.muscles and again.volumes is built.volumes
    assert again.envelope is built.envelope and again.layers["inner"] is built.layers["inner"]
    lat = segment_point(built.skel, built.layers["inner"], ["hip", "knee"], 0.5, 90, "L").detach()[None]
    before = float(F.evaluate(built.skin, lat))
    after = float(F.evaluate(again.skin, lat))
    assert after < before - 8.0  # the thigh's fat doubled (18 mm): the muscle surface lies deeper under the skin
    assert float(F.evaluate(again.layers["fat"], lat)) < float(F.evaluate(built.layers["fat"], lat)) - 8.0
    assert again.creases is built.creases and again.skin_thickness is built.skin_thickness  # reused by default


def test_reskin_needs_a_soft_build_over_an_envelope(world):
    _, res, built = world
    with pytest.raises(PlanError):
        reskin(built.__class__(**{**built.__dict__, "done": built.done[:-1]}), built.envelope.node, res)


def test_the_envelope_leaves_the_organs_out_of_its_tissue(world, monkeypatch):
    plan, _, built = world
    seen = {}

    def fake(plan_, skel, tissue, bones, thickness, carrier=None, **kw):
        seen["tissue"] = tissue
        return SimpleNamespace(node=tissue)

    monkeypatch.setattr(EV, "build_envelope", fake)
    sphere = lambda x: F.Sphere(torch.tensor([x, 0.0, 0.0], dtype=D), torch.tensor(10.0, dtype=D))
    tissue = [Part("liver", sphere(0.0), "volume", "trunk", None), Part("wall", sphere(100.0), "volume", "trunk", None)]
    volumes = {"liver": SimpleNamespace(tags={"organ"}), "wall": SimpleNamespace(tags=set())}
    body_mod._enveloped(plan, built.res, built.skel, tissue, volumes, {}, set(), {}, built.fat_thickness, None)
    p = torch.tensor([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=D)
    inside = F.evaluate(seen["tissue"], p) < 0
    assert inside.tolist() == [False, True]


def test_the_depot_amplitudes_reach_the_depot_field(monkeypatch):
    import anatomy.plan.fat as fat

    sent = {}
    monkeypatch.setattr(fat, "depot_field", lambda plan, res, skel, amplitudes=None: sent.setdefault("a", amplitudes) or "field")
    plan = SimpleNamespace(meta={"fat": {"sat": {"depots": {"items": [{}]}}}})
    amps = {"belly": torch.tensor(12.0)}
    assert body_mod._fat_field(plan, None, None, None, amps) is not None
    assert sent["a"] == amps
    with pytest.raises(PlanError):
        body_mod._fat_field(SimpleNamespace(meta={}), None, None, None, amps)


def test_grow_passes_the_depots_to_the_fat_field(world, monkeypatch):
    plan, res, _ = world
    got = {}

    class Stop(Exception):
        pass

    def fake(plan_, res_, skel, inner, depots):
        got["depots"] = depots
        raise Stop

    monkeypatch.setattr(body_mod, "_fat_field", fake)
    amps = {"belly": torch.tensor(5.0)}
    with pytest.raises(Stop):
        grow(plan, res, {}, "soft", parts=("bone", "fat"), dtype=D, depots=amps)
    assert got["depots"] is amps
