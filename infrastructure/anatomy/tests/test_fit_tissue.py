"""`anatomy_fit` part `tissue` (anatomy/plan/fit_tissue.py): the bounded least squares of the bulk and depot dials on synthetic
rows, a capsule muscle's medial depth, and a stand-in body grown at known bulk whose skin is the shell, fitted from the default
bulk at preview quality: the fat comes back within 2 mm of the truth, the outputs are written and the layers streamed."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import field as F  # noqa: E402
from anatomy.plan import fit_tissue as FT  # noqa: E402

D = torch.float64


def model(n=400, truth=(1.3, 0.9), rho=(50.0, 30.0), depots=False):
    """Points over two muscle groups; each group's gap is what its muscle leaves at `truth` bulk, the prior a known fat."""
    g = torch.arange(n) % 2
    r = torch.tensor(rho, dtype=D)[g]
    prior = torch.full((n,), 12.0, dtype=D)
    h_true = torch.tensor(truth, dtype=D)[g]
    gap = prior + r * (torch.sqrt(h_true) - 1.0)  # grown at 1.0, the shell's muscles were bulkier: more room
    kw = {}
    if depots:
        kw = {"depot_now": torch.ones(1, dtype=D), "depot_centre": torch.ones(1, dtype=D), "a_now": torch.tensor([12.0], dtype=D),
              "B": torch.ones(n, 1, dtype=D), "floor": torch.zeros(n, dtype=D), "scale": torch.ones(n, dtype=D),
              "cover": torch.zeros(n, dtype=D)}
        kw["base"] = torch.zeros(n, dtype=D)
        prior = FT._thick(FT.Model(gap, prior, torch.ones(n, dtype=D), r, g, torch.ones(2, dtype=D), torch.ones(2, dtype=D),
                                   torch.zeros(3, dtype=D), torch.ones(3, dtype=D), **kw), kw["a_now"])
    w = torch.full((n,), 1.0 / math.sqrt(n / 2), dtype=D)
    lower = torch.tensor([0.8, 0.8] + ([0.3] if depots else []), dtype=D)
    upper = torch.tensor([1.6, 1.6] + ([3.3] if depots else []), dtype=D)
    return FT.Model(gap, prior, w, r, g, torch.ones(2, dtype=D), torch.ones(2, dtype=D), lower, upper, **kw)


def test_solve_recovers_bulk_from_the_gap():
    x, rep = FT.solve_dials(model())
    assert rep["converged"]
    assert float(x[0]) == pytest.approx(1.3, abs=0.03)
    assert float(x[1]) == pytest.approx(0.9, abs=0.03)
    assert float(FT.residuals(model(), x)[:400].abs().max()) < 1.0  # under a millimetre once the bulk is right


def test_solve_keeps_the_bounds_and_the_depot_prior():
    x, _ = FT.solve_dials(model(truth=(2.2, 1.0)))
    assert float(x[0]) <= 1.6 + 1e-9  # the dial's range holds even when the shell asks for more
    x, _ = FT.solve_dials(model(depots=True))
    # bulk explains its group's own pattern; the depot (felt by every point alike) stays near its start
    assert float(x[0]) > 1.15 and float(x[1]) < 1.0
    assert 0.6 < float(x[2]) < 1.6


def test_muscle_depth_of_a_capsule_is_its_radius():
    node = F.Capsule(torch.tensor([0.0, 0.0, 0.0], dtype=D), torch.tensor([0.0, -300.0, 0.0], dtype=D), 40.0)
    P = torch.tensor([[55.0, -150.0, 0.0], [0.0, -120.0, 70.0]], dtype=D)
    assert FT.muscle_depths(node, P).tolist() == pytest.approx([40.0, 40.0], abs=1.0)


# ------------------------------------------------------------------------------------------------ a stand-in body, end to end

TRUTH = {"hyp_thighs": 1.3, "hyp_calves": 1.2, "hyp_arms": 0.9}


def bulky_muscles(plan, res, skel, wrap, dtype):
    """The stand-in's capsule muscles, each radius × √(its group's bulk dial): the volume follows the dial, the length fixed."""
    from types import SimpleNamespace

    from anatomy.plan import frames
    from anatomy.plan.muscles import HYPERTROPHY_DIALS

    out = {}
    for mid, rec in plan.kind("muscles").items():
        M = skel.bones[f"{rec['bone']}_{rec['side']}"]
        a = frames.apply(M, torch.tensor(rec["from"], dtype=D))
        b = frames.apply(M, torch.tensor(rec["to"], dtype=D))
        h = res.get(HYPERTROPHY_DIALS.get(rec["group"], ""))
        r = float(rec["r"]) * math.sqrt(1.0 if h is None else float(h))
        out[mid] = SimpleNamespace(node=F.Capsule(a, b, r).named(mid, layer="muscle"), layer=1, group=rec["group"], side=rec["side"],
                                   strands=[], raw=None)
    return out


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    pytest.importorskip("open3d")
    pytest.importorskip("pygltflib")
    pytest.importorskip("trimesh")
    from anatomy.job import Job
    from anatomy.live import Feed
    from anatomy.mesh import save_glb
    from anatomy.ops import plan_build as PB
    from anatomy.plan import body as body_mod, build_cache, grid
    from test_plan_body import stand_in
    from test_plan_envelope import ENVELOPE

    root = tmp_path_factory.mktemp("fit_tissue")
    folder = root / "plan"
    folder.mkdir()
    stand_in(folder, "own")
    fat = json.loads((folder / "fat" / "test.json").read_text())
    fat["envelope"] = ENVELOPE
    (folder / "fat" / "test.json").write_text(json.dumps(fat))
    work = root / "job"
    work.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ANATOMY_DATA", str(root / "data"))
        mp.setattr(body_mod, "_muscle_builder", lambda: bulky_muscles)
        mp.setitem(PB.QUALITY, "preview", {**PB.QUALITY["preview"], "envelope_voxel": 5.0})
        build_cache.clear()
        truth_job = Job("truth", "anatomy_fit", {}, [], root / "truth")
        (root / "truth").mkdir()
        truth = FT.grow(truth_job, Feed(truth_job), str(folder), {"sex": "F", **TRUTH}, 0, "preview")
        V, F_ = grid.extract_parts({"skin": truth.build.skin}, 3.0)["skin"]
        save_glb(work / "shell.glb", np.asarray(V) * 0.001, np.asarray(F_))
        Vt = torch.from_numpy(np.asarray(V, np.float64))
        true_gap, _ = FT.gaps(truth, Vt)
        params = {"plan": str(folder), "dials": {"sex": "F"}, "seed": 0, "quality": "preview", "part": "tissue",
                  "shell": "shell.glb", "landmarks": "landmarks.json", "proportions": "population"}
        job = Job("fit", "anatomy_fit", params, ["shell.glb"], work)
        feed = Feed(job)
        result, tf = FT.fitted(job, params, feed)
        build_cache.clear()
    return {"result": result, "fit": tf, "truth": true_gap, "job": job, "feed": feed, "folder": work}


def test_fat_recovered_within_2_mm_of_truth(run):
    tf, truth = run["fit"], run["truth"]
    err = np.abs(tf.fat_mm - truth)
    ok = np.isfinite(err)
    assert float(np.median(err[ok])) < 2.0
    assert float(np.mean(err[ok])) < 2.0
    assert tf.dials["hyp_thighs"] == pytest.approx(TRUTH["hyp_thighs"], abs=0.1)
    assert tf.dials["hyp_calves"] == pytest.approx(TRUTH["hyp_calves"], abs=0.1)
    assert len(tf.rounds) >= 2 and tf.rounds[-1]["residualMm"] < tf.rounds[0]["residualMm"]


def test_outputs_result_and_live_layers(run):
    from anatomy.live import decode
    from anatomy.plan.export import read_glb_meshes

    result, folder = run["result"], run["folder"]
    assert result["part"] == "tissue" and result["muscles"] > 0 and result["muscleKg"] > 0 and result["fatKg"] > 0
    for key in ("dials", "statureMm", "coverMm", "residualMm", "seconds"):
        assert key in result
    layers = {m["extras"].get("layer") for m in read_glb_meshes(folder / "layers.glb")}
    assert {"bone", "muscle", "fat"} <= layers
    muscles = json.loads((folder / "muscles.json").read_text())
    assert muscles["schema"] == "aistudio.body-muscles/1" and muscles["muscles"]
    measured = json.loads((folder / "measurements.json").read_text())
    ids = {r["id"] for r in measured["rows"]}
    assert {"muscle_mass", "fat_mass", "tissue_residual"} <= ids and any(i.startswith("fat_thigh") for i in ids)
    parts = [decode(p.read_bytes())[0]["layer"] for p in sorted((folder / "live").glob("*.part"))]
    assert "muscle" in parts and "fat" in parts
    numbers = {(n["id"], n["on"]) for n in run["feed"].state()["numbers"]}
    assert {("muscleKg", None), ("fatKg", None), ("residualMm", None), ("coverMm", None)} <= numbers
