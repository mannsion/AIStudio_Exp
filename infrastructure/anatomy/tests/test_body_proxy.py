import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("anny")
pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh  # noqa: E402
from anatomy.ops import body_proxy  # noqa: E402

"""The body_proxy op (Anny): the stature lands within 2 mm, the arms stand at armDeg and the palms face forward, every landmark is
written for each sex, a slim body weighs less than a heavy one, a fit lands in its band, the files are written and an unknown
phenotype name is refused."""

BASE = {"sex": "female", "phenotype": {"age": 0.67, "muscle": 0.6, "weight": 0.35}, "statureM": 1.68, "armDeg": 40, "ankleGapM": 0.2, "fit": None}


def make(tmp_path, **changes):
    params = {**BASE, **changes}
    job = Job("j", "body_proxy", params, [], tmp_path)
    return job, body_proxy.run(job)


def points(job):
    return json.loads((job.folder / "landmarks.json").read_text())["points"]


def vec(p, a, b):
    return np.asarray(p[b]) - np.asarray(p[a])


@pytest.fixture(scope="module")
def female(tmp_path_factory):
    return make(tmp_path_factory.mktemp("female"))


def test_stature_within_2_mm(female):
    job, result = female
    assert abs(result["measured"]["statureM"] - 1.68) < 0.002
    v, _ = load_mesh(job.folder / "proxy.glb")
    assert abs(v[:, 1].max() - 1.68) < 0.002 and abs(v[:, 1].min()) < 1e-4


def test_arms_at_arm_deg_and_hands_forward(female):
    job, _ = female
    p = points(job)
    for side in ("left", "right"):
        arm = vec(p, f"{side}_shoulder", f"{side}_wrist")
        angle = math.degrees(math.acos(-arm[1] / np.linalg.norm(arm)))
        assert abs(angle - 40) < 3
        assert abs(arm[2]) < 0.05 * np.linalg.norm(arm)  # in the body's plane
        finger = vec(p, f"{side}_hand_0", f"{side}_hand_9")
        finger /= np.linalg.norm(finger)
        assert math.degrees(math.acos(np.clip(finger @ (arm / np.linalg.norm(arm)), -1, 1))) < 12
        thumb_side = vec(p, f"{side}_hand_17", f"{side}_hand_5")  # little finger to index finger: toward the thumb
        palm = np.cross(finger, thumb_side) if side == "left" else np.cross(thumb_side, finger)
        palm /= np.linalg.norm(palm)
        assert palm[2] > 0.9  # the palm faces the front (+z)
        assert thumb_side[0] * (1 if side == "left" else -1) > 0  # the thumb is outward
    assert p["left_ankle"][0] - p["right_ankle"][0] == pytest.approx(0.2, abs=0.002)
    assert p["left_ankle"][0] > 0 > p["right_ankle"][0] and p["nose"][2] > 0  # +x the subject's left, +z the front


COMMON = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "eye_inner_L", "eye_inner_R", "eye_outer_L", "eye_outer_R", "ear_L", "ear_R",
          "mouth_corner_L", "mouth_corner_R", "lip_upper", "lip_lower", "nostril_L", "nostril_R", "nipple_L", "nipple_R", "navel", "pubic_symphysis",
          "anus", "buttock_L", "buttock_R"]
COMMON += [f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "big_toe", "small_toe")]
COMMON += [f"{s}_hand_{i}" for s in ("left", "right") for i in range(21)]


@pytest.mark.parametrize("sex,genital", [("female", ["clitoris", "introitus"]), ("male", ["penis_base", "glans_tip", "scrotum"])])
def test_every_landmark_for_each_sex(tmp_path, sex, genital):
    job, _ = make(tmp_path, sex=sex)
    data = json.loads((job.folder / "landmarks.json").read_text())
    assert data["schema"] == "aistudio.landmarks/1"
    ids = set(data["points"])
    assert set(COMMON + genital) <= ids
    other = {"clitoris", "introitus"} if sex == "male" else {"penis_base", "glans_tip", "scrotum"}
    assert not (other & ids)
    assert all(len(p) == 3 and all(math.isfinite(x) for x in p) for p in data["points"].values())
    p = data["points"]
    assert p["navel"][1] > p["pubic_symphysis"][1] > p["anus"][1] and p["nipple_L"][1] > p["navel"][1]


def test_surface_points_lie_on_the_surface(female):
    job, _ = female
    v, f = load_mesh(job.folder / "proxy.glb")
    mesh = trimesh.Trimesh(v, f, process=False)
    p = points(job)
    ids = ["nose", "left_heel", "navel", "nipple_L", "clitoris", "anus", "buttock_L", "left_hand_8", "lip_upper", "ear_L"]
    from scipy.spatial import cKDTree

    samples, _ = trimesh.sample.sample_surface(mesh, 600000, seed=0)
    distance, _ = cKDTree(samples).query(np.array([p[i] for i in ids]))
    assert distance.max() < 3e-3


def test_slim_is_lighter_than_heavy(tmp_path):
    _, slim = make(tmp_path / "a", phenotype={"age": 0.67, "weight": 0.2})
    _, heavy = make(tmp_path / "b", phenotype={"age": 0.67, "weight": 0.9})
    assert slim["measured"]["massKg"] < heavy["measured"]["massKg"]
    assert slim["measured"]["bmi"] < heavy["measured"]["bmi"]
    assert slim["measured"]["waistM"] < heavy["measured"]["waistM"]
    m = slim["measured"]
    assert m["bmi"] == pytest.approx(m["massKg"] / m["statureM"] ** 2)
    assert m["waistToHip"] == pytest.approx(m["waistM"] / m["hipM"]) and m["shoulderToHip"] == pytest.approx(m["shoulderWidthM"] / m["hipWidthM"])


def test_fit_into_a_bmi_band(tmp_path):
    _, result = make(tmp_path, phenotype={"age": 0.67, "weight": 0.1}, fit={"bands": {"bmi": [20.5, 21.5]}, "free": ["weight"]})
    assert result["inBand"] and 20.5 <= result["measured"]["bmi"] <= 21.5
    assert result["iterations"] > 1
    assert abs(result["measured"]["statureM"] - 1.68) < 0.002
    # a band the free phenotype cannot reach is reported, not claimed
    _, out = make(tmp_path / "x", fit={"bands": {"bmi": [40.0, 41.0]}, "free": ["weight"]})
    assert out["inBand"] is False


def test_files_written(female):
    job, result = female
    assert sorted(job.outputs) == ["body.json", "landmarks.json", "proxy.glb"]
    body = json.loads((job.folder / "body.json").read_text())
    assert body["faces"] == result["faces"] and body["vertices"] == result["vertices"] and body["inBand"] is True and body["iterations"] == 1
    assert set(body["phenotype"]) == set(body_proxy.PHENOTYPES)
    v, f = load_mesh(job.folder / "proxy.glb")
    assert len(v) == result["vertices"] and len(f) == result["faces"]
    mesh = trimesh.Trimesh(v, f, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0  # every piece closed, wound outward


def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="Unknown phenotype 'bogus'"):
        make(tmp_path, phenotype={"bogus": 0.5})
    with pytest.raises(ValueError, match="from 0 to 1"):
        make(tmp_path, phenotype={"weight": 1.5})
    with pytest.raises(ValueError, match="outside what these phenotypes can make"):
        make(tmp_path, statureM=2.5)
    with pytest.raises(ValueError, match="height is solved"):
        make(tmp_path, fit={"bands": {"bmi": [20, 21]}, "free": ["height"]})
    with pytest.raises(ValueError, match="Unknown measure"):
        make(tmp_path, fit={"bands": {"bogus": [1, 2]}, "free": ["weight"]})
