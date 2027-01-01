import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("pygltflib")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import genital_fit  # noqa: E402
from anatomy.plan import genital_states as gs  # noqa: E402
from anatomy.plan.export import write_glb  # noqa: E402

"""genital_fit: on a sphere-and-tube fixture each state's sizes land inside their measured ranges (erection exactly by the
Veale ratios), the skin over the inflated bodies moves and every vertex away from the genitals stays put; an opening is found
in a pit and not on a smooth surface; a shaft too short for the erect range fails the job."""

R_BODY = 150.0  # mm
FLACCID = 91.6
GIRTH = 93.1


def ball(sub=6):
    s = trimesh.creation.icosphere(subdivisions=sub, radius=R_BODY)
    return np.asarray(s.vertices, np.float64), np.asarray(s.faces, np.int64)


def on_ball(deg):
    t = np.radians(deg)
    return np.array([0.0, -np.cos(t), np.sin(t)]) * R_BODY


def male(length=FLACCID):
    """A ball with a dense tube on its lower front pointing ahead (+Z): base on the ball, tip `length` mm ahead."""
    V, F = ball(5)
    base = np.array([0.0, -60.0, np.sqrt(R_BODY ** 2 - 60.0 ** 2)])
    r = GIRTH / (2 * np.pi)
    phi = np.linspace(0, np.pi / 2, 9)
    xs = np.concatenate([-r * np.cos(phi), np.linspace(0, length - r, 60)[1:], length - r + r * np.sin(phi)[1:]])
    rs = np.concatenate([r * np.sin(phi), np.full(59, r), r * np.cos(phi)[1:]])
    tv, tf = gs._lathe(xs, rs, 96)
    tv = base + tv[:, [1, 2, 0]]  # local x (the tube's axis) to +Z
    tf = gs._oriented(tv, tf)
    lm = {"penis_base": base, "glans_tip": base + [0, 0, length], "anus": on_ball(-20)}
    return np.vstack([V, tv]), np.vstack([F, tf + len(V)]), lm, len(V)


def female():
    V, F = ball(6)
    lm = {"clitoris": on_ball(40), "urethra": on_ball(40 - np.degrees(22.63 / R_BODY)), "introitus": on_ball(21.4),
          "anus": on_ball(-10)}
    return V, F, lm


def test_arousal_sizes_in_range_and_rest_unchanged():
    V, F, lm = female()
    pr = gs.priors("F")
    s = gs.skin(V, F)
    parts, scale = gs.fit_female(s, lm, pr)
    assert 0.95 < scale < 1.05
    delta, inflated, sizes = gs.arousal(s, parts, pr)
    rows = gs.gate("arousal", sizes, pr["gates"])
    assert {r["id"] for r in rows} >= {"clitoral_glans_length", "clitoral_glans_width", "bulb_width_L", "minora_width_R"}
    assert all(r["ok"] for r in rows), rows
    rest = {p.id: p for p in parts}
    assert sizes["clitoral_glans_length"] > 2 * rest["clitoral_glans"].radii[0]
    assert sizes["bulb_width_L"] > 2 * rest["vestibular_bulb_L"].radii[1]
    move = np.linalg.norm(delta, axis=1)
    near = np.linalg.norm(V - lm["clitoris"], axis=1) < 10
    assert move[near].max() > 0.2
    far = np.min(np.stack([np.linalg.norm(V - p, axis=1) for p in lm.values()]), axis=0) > 110
    assert far.sum() > len(V) / 2
    assert np.all(move[far] == 0)


def test_erection_follows_veale_and_rest_unchanged():
    V, F, lm, n_ball = male()
    pr = gs.priors("M")
    s = gs.skin(V, F)
    parts, _, sh = gs.fit_male(s, lm, pr)
    rest = gs.shaft_sizes(sh, s.V)
    assert abs(rest["length"] - FLACCID) < 0.5
    assert abs(rest["circ"] - GIRTH) < 1.0
    delta, _, sizes = gs.erection(s, parts, sh, pr)
    rows = gs.gate("erection", sizes, pr["gates"])
    assert {r["id"] for r in rows} == {"erect_length", "erect_circ", "volume_ratio"}
    assert all(r["ok"] for r in rows), rows
    assert abs(sizes["erect_length"] / rest["length"] - pr["length_ratio"]) < 0.01
    assert abs(sizes["erect_circ"] / rest["circ"] - pr["girth_ratio"]) < 0.02
    move = np.linalg.norm(delta, axis=1)
    far = np.linalg.norm(V - lm["penis_base"], axis=1) > 60
    far[n_ball:] = False
    assert far.sum() > n_ball / 2
    assert np.all(move[far] == 0)


def test_opening_found_in_a_pit_not_on_a_smooth_surface():
    V, F, lm = female()
    s = gs.skin(V, F)
    assert not gs.find_features(s, lm, "F")["introitus"]["found"]
    d = np.linalg.norm(V - lm["introitus"], axis=1)
    pit = V - (V / np.linalg.norm(V, axis=1, keepdims=True)) * (2.5 * np.clip(1 - d / 5.0, 0, 1))[:, None]
    f = gs.find_features(gs.skin(pit, F), lm, "F")["introitus"]
    assert f["found"] and f["depth"] > gs.MIN_PIT
    assert np.linalg.norm(f["point"] - lm["introitus"]) < 4.0


def test_gate_fails_outside_range():
    gates = {"erection": {"erect_length": {"range": [81.4, 181.0]}}}
    assert not gs.gate("erection", {"erect_length": 60.0}, gates)[0]["ok"]
    assert gs.gate("erection", {"erect_length": 130.0}, gates)[0]["ok"]
    assert not gs.gate("erection", {"erect_length": float("nan")}, gates)[0]["ok"]


def _job(tmp_path, V, F, lm, sex, states):
    save_glb(tmp_path / "body.glb", V / 1000, F)
    save_glb(tmp_path / "shell.glb", V / 1000, F)
    bv, bf = gs.part_mesh(gs.Part("pelvis", "ellipsoid", np.zeros(3), np.eye(3), np.array([40.0, 30.0, 20.0]), "bone"))
    write_glb(tmp_path / "layers.glb", [{"name": "pelvis", "vertices_mm": bv, "faces": bf, "layer": "bone"}])
    (tmp_path / "skeleton.json").write_text(json.dumps({"landmarks": {"points": {k: (np.asarray(v) / 1000).tolist()
                                                                                 for k, v in lm.items()}}}))
    params = {"body": "body.glb", "shell": "shell.glb", "layers": "layers.glb", "skeleton": "skeleton.json", "sex": sex,
              "states": states}
    return Job("j", "genital_fit", params, ["body.glb", "shell.glb", "layers.glb", "skeleton.json"], tmp_path)


def test_op_writes_states_and_layers(tmp_path):
    from anatomy.plan.export import read_glb_meshes

    V, F, lm, _ = male()
    job = _job(tmp_path, V, F, lm, "M", ["erection"])
    result = genital_fit.run(job)
    assert result["states"] == ["erection"]
    with np.load(job.output("genitals.npz")) as data:
        assert data["erection"].shape == V.shape
    names = {m["name"] for m in read_glb_meshes(job.output("layers.glb"))}
    assert "pelvis" in names and "genital:corpus_cavernosum_L" in names and "genital:levator_ani" in names


def test_op_fails_closed_outside_the_range(tmp_path):
    V, F, lm, _ = male(length=40.0)
    with pytest.raises(ValueError, match="outside"):
        genital_fit.run(_job(tmp_path, V, F, lm, "M", ["erection"]))
