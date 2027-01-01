"""grow_skeleton on a synthetic mold: the carrier with long legs and short forearms (known joints) stands as the mold; the fit
must put the carrier's joints on those joints."""

import json

import numpy as np
import pytest

from anatomy.grow import carrier
from anatomy.grow.cli import run
from anatomy.grow.fitting import skin_mesh
from anatomy.grow.meshio import Part, write_glb


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    fit = carrier.default_fit(1.6, "t")
    fit["phenotype"] = {**fit["phenotype"], "gender": 1.0}
    bones = dict(fit["bones"])
    for side in ("L", "R"):
        for b, k in (("upperleg01", 1.12), ("upperleg02", 1.12), ("lowerleg01", 1.12), ("lowerleg02", 1.12),
                     ("lowerarm01", 0.9), ("lowerarm02", 0.9)):
            name = f"{b}.{side}"
            bones[name] = {**bones[name], "length": k}
    fit["bones"] = bones
    fit = carrier.place(fit)
    truth = carrier.pose(fit)
    V, F = skin_mesh(truth.vertices)
    src = tmp_path_factory.mktemp("in")
    write_glb(src / "mold.glb", [Part("mold", V, F)])
    (src / "mold.json").write_text(json.dumps({"heightM": float(V[:, 1].max())}))
    out = tmp_path_factory.mktemp("out")
    result = run("grow_skeleton", src, out, {"symmetric": True, "sex": "female"}, quiet=True)
    return out, result, truth


def test_joints_land_on_the_molds(fitted):
    out, result, truth = fitted
    fit = json.loads((out / "fit.json").read_text())
    posed = carrier.pose(fit)
    c = carrier.load()
    for bone in ("upperleg01.L", "lowerleg01.L", "foot.R", "upperarm01.L", "lowerarm01.R", "wrist.L", "neck01", "head"):
        i = c.bones.index(bone)
        assert np.linalg.norm(posed.heads[i] - truth.heads[i]) < 0.025, bone
    gates = json.loads((out / "skeleton.metrics.json").read_text())["gates"]
    assert all(g["ok"] for g in gates), gates
    # the long legs are reached by length, not by a squashed body: the shin's chain is longer than the carrier's
    assert fit["bones"]["lowerleg01.L"]["length"] > fit["bones"]["lowerarm01.L"]["length"]


def test_outputs(fitted):
    out, result, truth = fitted
    marks = json.loads((out / "landmarks.json").read_text())
    assert marks["schema"] == "aistudio.grow.landmarks/1"
    assert marks["points"]["knee_L"]["kind"] == "joint" and marks["points"]["chin"]["kind"] == "surface"
    skeleton = json.loads((out / "skeleton.json").read_text())
    assert len(skeleton["bones"]) == 104 and skeleton["bones"][0]["parent"] is None
    for name in ("skeleton.glb", "proxy.glb", "look.png"):
        assert (out / name).stat().st_size > 0


def test_symmetric_fit_gives_both_sides_one_length(fitted):
    out, result, truth = fitted
    fit = json.loads((out / "fit.json").read_text())
    for bone in ("upperleg01", "lowerleg01", "upperarm01", "lowerarm01"):
        assert fit["bones"][f"{bone}.L"]["length"] == pytest.approx(fit["bones"][f"{bone}.R"]["length"], abs=1e-12)
    metrics = {m["id"]: m["value"] for m in json.loads((out / "skeleton.metrics.json").read_text())["metrics"]}
    assert metrics["hair_rule"] == 0.0 and "uneven_knee" in metrics


def test_the_body_shape_fit_keeps_the_pinned_sex_and_comes_closer(fitted):
    out, result, truth = fitted
    fit = json.loads((out / "fit.json").read_text())
    assert fit["phenotype"]["gender"] == 1.0 and result["sex"] == "female"
    metrics = {m["id"]: m["value"] for m in json.loads((out / "skeleton.metrics.json").read_text())["metrics"]}
    assert metrics["gap_after_mean"] <= metrics["gap_before_mean"] + 0.05
    # the knees and elbows sit where anatomy puts them across the limbs, about a centimetre behind where this carrier's own skin
    # has them (its skin is carried there with them), and the shoulders on the upper arms' centre lines: a few tenths of a mm
    # more than the carrier's own joints gave
    assert metrics["gap_after_mean"] < 3.0 and metrics["shape_seconds"] > 0.0


def test_the_joints_sit_where_anatomy_puts_them_and_the_feet_stand(fitted):
    """The checks that would have caught the audited faults pass on a carrier mold: every limb joint near its anatomical place
    in its section, the ankles at a human's share of the foot, both soles on the floor, both sides alike along the limbs."""
    out, result, truth = fitted
    metrics = {m["id"]: m["value"] for m in json.loads((out / "skeleton.metrics.json").read_text())["metrics"]}
    gates = {g["id"]: g for g in json.loads((out / "skeleton.metrics.json").read_text())["gates"]}
    for gid in ("joint_place", "ankle_low", "ankle_high", "soles", "soles_under", "along"):
        assert gates[gid]["ok"], gates[gid]
    for s in ("L", "R"):
        assert metrics[f"place_knee_{s}"] < 0.05 and metrics[f"place_elbow_{s}"] < 0.05
        assert 0.25 < metrics[f"ankle_foot_{s}"] < 0.45
        assert abs(metrics[f"sole_heel_{s}"]) < 1.0 and abs(metrics[f"sole_forefoot_{s}"]) < 1.0
        assert 10.0 < metrics[f"foot_pitch_{s}"] < 30.0
    c = carrier.load()
    i = c.bones.index("foot.L")
    fit = json.loads((out / "fit.json").read_text())
    assert abs(carrier.pose(fit).heads[i][1] - truth.heads[i][1]) < 0.006  # the ankle where the carrier's own is


# ---- a sculpt with a head ring: the face's points read from the head ring's front picture ------------------------------------

LIFT_PX = 25.0  # the head picture's face is drawn this far above the sculpt's, as the generator moves it against the outline


def _head_ring_inputs(fitted, tmp_path_factory, graft: bool = True, picture: bool = True):
    """The fitted run's mold (the carrier as a sculpt) with a head ring made for it: the graft puts the head sculpt's frame (its pictures'
    frame) at the carrier's head, 0.3 of the body's size, and the head picture is the mold's outline through that camera with the carrier's
    own face points (its landmarks) drawn LIFT_PX above where they are."""
    from PIL import Image

    from anatomy.gpu import camera as cam
    from anatomy.grow import paint_views as pv
    from anatomy.grow.paint_views import ViewSpec, character_camera
    from anatomy.grow.meshio import read_mesh

    out, _, _ = fitted
    V, F, _ = read_mesh(out / "mold.glb")
    marks = json.loads((out / "landmarks.json").read_text())["points"]
    top = float(V[:, 1].max())
    centre = np.array([0.0, 0.5 * (marks["chin"]["p"][1] + top), marks["nose_tip"]["p"][2] - 0.08])
    T2 = np.eye(4)
    T2[:3, :3] *= 0.3
    T2[:3, 3] = centre
    row = {"id": "front", "file": "front.png", "azimuthDeg": 0, "elevationDeg": 0, "fovDeg": 20, "distance": 3.1192049980163574,
           "width": 1024, "height": 1024}
    camera = character_camera(ViewSpec("front", "front.png", 0, 0, 20.0, row["distance"], 1024, 1024), T2, 1024, 1024)

    def px(name: str) -> list[float]:
        q = cam.project(camera, np.asarray(marks[name]["p"], np.float64)[None])[0][0]
        return [float(q[0]), float(q[1]) - LIFT_PX]

    person = {"face": {"landmarks": [{"name": "jaw_8", "x": px("chin")[0], "y": px("chin")[1], "score": 0.97},
                                     {"name": "nose_3", "x": px("nose_tip")[0], "y": px("nose_tip")[1], "score": 0.97}],
                       "eyes": {"left": px("eye_R"), "right": px("eye_L")}, "mouth": {"center": px("mouth")}}}
    src = tmp_path_factory.mktemp("headring")
    write_glb(src / "mold.glb", [Part("mold", V, F)])
    facts = json.loads((out / "mold.json").read_text())
    (src / "mold.json").write_text(json.dumps({**facts, "transform": np.eye(4).tolist()}))
    data = {"views": [{"camera": row, "image": {"width": 1024, "height": 1024}, "person": None}],
            "head": {"camera": row, "image": {"width": 1024, "height": 1024}, "person": person, "file": "head_front.png"}}
    (src / "keypoints.json").write_text(json.dumps(data))
    if graft:
        neck = float(marks["chin"]["p"][1]) - 0.03
        (src / "graft.json").write_text(json.dumps({"schema": "aistudio.grow.graft/1", "head": {"matrix": T2.tolist()},
                                                    "neck": {"axis": [0.0, float(marks["chin"]["p"][2]) - 0.05], "y": neck}}))
    if picture:
        mask = pv.silhouette(V, F, camera)
        rgba = np.zeros((1024, 1024, 4), np.uint8)
        rgba[..., :3] = 200
        rgba[..., 3] = np.where(mask, 255, 0)
        Image.fromarray(rgba).save(src / "head_front.png")
    return src, marks


def test_a_head_ring_view_without_its_graft_or_picture_is_refused(fitted, tmp_path_factory):
    src, _ = _head_ring_inputs(fitted, tmp_path_factory, graft=False)
    with pytest.raises(ValueError, match="graft.json"):
        run("grow_skeleton", src, tmp_path_factory.mktemp("out_nograft"), {"symmetric": True, "sex": "female"}, quiet=True)
    src, _ = _head_ring_inputs(fitted, tmp_path_factory, picture=False)
    with pytest.raises(ValueError, match="front picture"):
        run("grow_skeleton", src, tmp_path_factory.mktemp("out_nopicture"), {"symmetric": True, "sex": "female"}, quiet=True)


def test_with_a_head_ring_the_faces_points_come_from_its_picture_set_on_the_sculpts_face(fitted, tmp_path_factory):
    """The whole op on a sculpt with a head ring: the picture's camera is placed by the graft, its outline overlaps the mold's head,
    its face (drawn LIFT_PX px too high) is set on the sculpt's chin and mouth, the points cast from it are the sculpt's own features'
    places, the landmarks the profile measured do not move, and `face` names the head picture for the skin and the paint."""
    src, marks = _head_ring_inputs(fitted, tmp_path_factory)
    out = tmp_path_factory.mktemp("out_headring")
    run("grow_skeleton", src, out, {"symmetric": True, "sex": "female"}, quiet=True)
    sheet = json.loads((out / "skeleton.metrics.json").read_text())
    gates = {g["id"]: g for g in sheet["gates"]}
    metrics = {m["id"]: m["value"] for m in sheet["metrics"]}
    assert all(g["ok"] for g in sheet["gates"]), [g for g in sheet["gates"] if not g["ok"]]
    assert {"head_view_iou", "face_shift", "face_spread"} <= set(gates) and metrics["head_view_iou"] > 0.95
    shift_px = metrics["face_shift"] / 0.322  # about 0.32 mm a pixel (a 0.94 m camera, 20 degrees across 1024 px)
    assert -LIFT_PX - 5.0 < shift_px < -LIFT_PX + 5.0 and metrics["face_spread"] < 3.0
    landmarks = json.loads((out / "landmarks.json").read_text())
    face = landmarks["face"]
    assert face["view"] == "head_front" and face["file"] == "head_front.png" and face["camera"]["width"] == 1024
    assert len(face["points"]) == 2 and set(face["alignment"]) == {"dx", "dy", "scale"}
    assert face["alignment"]["dy"] < -LIFT_PX + 5.0  # the outline's own plus the face's shift
    for name in ("eye_L", "eye_R"):  # the detector's points, set on the sculpt, land on the carrier's own eyes (a few mm: the pixel is 0.3 mm)
        assert np.linalg.norm(np.asarray(landmarks["points"][name]["p"]) - np.asarray(marks[name]["p"])) < 0.005, name
    for name in ("chin", "mouth"):
        assert np.linalg.norm(np.asarray(landmarks["points"][name]["p"]) - np.asarray(marks[name]["p"])) < 0.004, name
