import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("manifold3d")
pytest.importorskip("open3d")
pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import apertures  # noqa: E402

"""The apertures op on a synthetic head (a sphere facing +z with two shallow eye bulges and a mouth crease): two sockets with
one closed rim each and the eyeball's radius, a mouth rim whose area is in the lip landmarks' band, a watertight body and the
teeth and tongue in their own file."""

HEAD = 0.1
EYES = {"l": np.array([0.035, 0.03, 0.0]), "r": np.array([-0.035, 0.03, 0.0])}
BULGE, BUMP = 0.004, 0.012
EYE_HALF_SPAN = 0.011
MOUTH_Y, MOUTH_HALF_WIDTH, LIP_GAP = -0.04, 0.02, 0.012
CREASE = 0.002


def on_head(x, y):
    """The point of the undisplaced head sphere in front (+z) at x, y."""
    return np.array([x, y, np.sqrt(HEAD ** 2 - x * x - y * y)])


def head():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=HEAD)
    v, f = np.asarray(sphere.vertices, np.float64), np.asarray(sphere.faces, np.int64)
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    p = unit * HEAD
    r = np.full(len(v), HEAD)
    for x, y, _ in EYES.values():
        d = np.linalg.norm(p - on_head(x, y), axis=1)
        r += BULGE * np.clip(1 - (d / BUMP) ** 2, 0, None) ** 2
    front = p[:, 2] > 0
    r -= front * CREASE * np.exp(-((p[:, 1] - MOUTH_Y) / 0.003) ** 2) * np.clip(1 - (p[:, 0] / 0.03) ** 2, 0, None)
    return unit * r[:, None], f


def eye(side):
    x, y, _ = EYES[side]
    return {"side": side, "centre": on_head(x, y).tolist(),
            "corners": [on_head(x - EYE_HALF_SPAN, y).tolist(), on_head(x + EYE_HALF_SPAN, y).tolist()]}


MOUTH = {
    "left": on_head(MOUTH_HALF_WIDTH, MOUTH_Y).tolist(), "right": on_head(-MOUTH_HALF_WIDTH, MOUTH_Y).tolist(),
    "upper": on_head(0, MOUTH_Y + LIP_GAP / 2).tolist(), "lower": on_head(0, MOUTH_Y - LIP_GAP / 2).tolist(),
}


def run_on(tmp_path, params):
    vertices, faces = head()
    save_glb(tmp_path / "body.glb", vertices, faces)
    progress = []
    job = Job("j", "apertures", params, ["body.glb"], tmp_path, report=lambda stage, value, maximum: progress.append(stage))
    return apertures.run(job), job, progress


def test_cuts_two_sockets_and_a_mouth_into_a_watertight_body(tmp_path):
    result, job, progress = run_on(tmp_path, {"eyes": [eye("l"), eye("r")], "mouth": MOUTH})
    assert sorted(job.outputs) == ["body.cut.glb", "interior.glb"] and progress[-1] == "done"
    assert result["watertight"] is True and result["manifold"] is True and result["nonManifoldEdges"] == 0

    v, f = load_mesh(tmp_path / "body.cut.glb")
    assert len(v) == result["vertices"] and len(f) == result["faces"]
    cut = trimesh.Trimesh(v, f, process=True)
    original = trimesh.Trimesh(*head(), process=True)
    assert cut.is_watertight and cut.volume < original.volume

    assert [s["side"] for s in result["sockets"]] == ["l", "r"]
    for socket in result["sockets"]:
        assert socket["closedLoop"] is True and len(socket["rim"]) >= 8
        span = 2 * EYE_HALF_SPAN
        assert abs(socket["eyeballRadius"] - apertures.EYEBALL_SPAN * span) < 0.05 * span
        assert abs(socket["radius"] - socket["eyeballRadius"]) / socket["eyeballRadius"] < 0.05
        # The rim indexes the written mesh: its vertices lie on the eyeball sphere.
        d = np.linalg.norm(v[socket["rim"]] - np.asarray(socket["centre"]), axis=1)
        assert np.all(np.abs(d - socket["eyeballRadius"]) < 0.05 * socket["eyeballRadius"])
        # A recessed cup: the eyeball's centre is inside the head.
        assert np.linalg.norm(socket["centre"]) < HEAD

    mouth = result["mouth"]
    assert mouth["closedLoop"] is True and len(mouth["rim"]) >= 8 and mouth["state"] == "parted"
    assert 0.8 <= mouth["area"] / mouth["predicted"] <= 1.2
    rim = v[mouth["rim"]]
    assert np.all(np.abs(rim[:, 1] - MOUTH_Y) < LIP_GAP) and np.all(np.abs(rim[:, 0]) < 1.2 * MOUTH_HALF_WIDTH)


def test_interior_is_separate_declared_geometry_inside_the_head(tmp_path):
    result, _, _ = run_on(tmp_path, {"eyes": [], "mouth": MOUTH})
    assert result["interior"] == "interior.glb" and result["sockets"] == []
    iv, i_f = load_mesh(tmp_path / "interior.glb")
    v, _ = load_mesh(tmp_path / "body.cut.glb")
    assert len(v) == result["vertices"]
    parts = trimesh.load_scene(str(tmp_path / "interior.glb")).metadata["parts"]
    assert [p["name"] for p in parts] == ["teeth.upper", "teeth.lower", "tongue"]
    assert parts[-1]["faces"][1] == len(i_f)
    upper, lower = (iv[np.unique(i_f[slice(*p["faces"])])][:, 1].mean() for p in parts[:2])
    assert upper > lower
    # Behind the lips, inside the head.
    assert np.all(np.linalg.norm(iv, axis=1) < HEAD - 0.005)
    lips = on_head(0, MOUTH_Y)
    assert np.all(iv[:, 2] < lips[2] - 0.005)


def test_closed_lips_are_cut_as_a_slit(tmp_path):
    closed = dict(MOUTH, upper=on_head(0, MOUTH_Y + 0.0005).tolist(), lower=on_head(0, MOUTH_Y - 0.0005).tolist())
    result, _, _ = run_on(tmp_path, {"mouth": closed})
    assert result["mouth"]["state"] == "closed" and result["mouth"]["closedLoop"] is True
    assert result["watertight"] is True


def test_rejects_a_landmark_off_the_surface(tmp_path):
    far = dict(MOUTH, left=(on_head(MOUTH_HALF_WIDTH, MOUTH_Y) * 1.5).tolist())
    with pytest.raises(ValueError, match="off the body's surface"):
        run_on(tmp_path, {"mouth": far})


def test_rim_loop_and_border():
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    edges = apertures.border(faces, np.array([True, False, False, False]))
    loop, closed = apertures.rim_loop(edges)
    assert closed and sorted(loop) == [0, 1, 2]
    assert apertures.rim_loop(np.array([[0, 1], [1, 2]])) == ([0, 1, 2], False)
    assert apertures.edge_check(faces) == (0, True, True)
    assert apertures.edge_check(faces[:3]) == (0, True, False)


def test_fit_sphere_recovers_centre_and_radius():
    rng = np.random.default_rng(1)
    d = rng.normal(size=(200, 3))
    points = d / np.linalg.norm(d, axis=1, keepdims=True) * 0.3 + [1.0, 2.0, 3.0]
    centre, radius = apertures.fit_sphere(points)
    np.testing.assert_allclose(centre, [1.0, 2.0, 3.0], atol=1e-9)
    assert abs(radius - 0.3) < 1e-9


def test_off_centre_eye_landmark_and_recessed_canthi_still_cut_one_closed_rim(tmp_path):
    # Eye centre shifted laterally toward one canthus and corners recessed behind a taller cornea bulge (0.007 m).
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=HEAD)
    v, f = np.asarray(sphere.vertices, np.float64), np.asarray(sphere.faces, np.int64)
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    p = unit * HEAD
    r = np.full(len(v), HEAD)
    x, y, _ = EYES["l"]
    d = np.linalg.norm(p - on_head(x, y), axis=1)
    r += 0.007 * np.clip(1 - (d / 0.009) ** 2, 0, None) ** 2
    body_v = unit * r[:, None]
    save_glb(tmp_path / "body.glb", body_v, f)
    skewed_eye = {
        "side": "l",
        "centre": on_head(x + 0.004, y).tolist(),
        "corners": [on_head(x - EYE_HALF_SPAN, y).tolist(), on_head(x + EYE_HALF_SPAN, y).tolist()],
    }
    job = Job("j", "apertures", {"eyes": [skewed_eye], "mouth": None}, ["body.glb"], tmp_path)
    result = apertures.run(job)
    assert result["watertight"] is True and result["manifold"] is True and result["nonManifoldEdges"] == 0
    socket = result["sockets"][0]
    assert socket["closedLoop"] is True and len(socket["rim"]) >= 8
    assert abs(socket["radius"] - socket["eyeballRadius"]) / socket["eyeballRadius"] < 0.05
    assert np.linalg.norm(socket["centre"]) < HEAD
