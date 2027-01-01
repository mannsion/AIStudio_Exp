"""The carrier (anatomy/grow/carrier.py): its constant data, its posing and the fit.json it reads."""

import numpy as np
import pytest

from anatomy.grow import carrier


@pytest.fixture(scope="module")
def c():
    return carrier.load()


def test_constant_data(c):
    assert c.name == carrier.NAME
    assert c.faces.shape == (27420, 3)
    assert c.weights.shape == (13718, 104)
    assert np.allclose(c.weights.sum(axis=1), 1.0, atol=1e-5)
    assert len(c.bones) == len(c.parents) == 104
    assert all(p < j for j, p in enumerate(c.parents))
    assert np.array_equal(c.mirror[c.mirror], np.arange(len(c.mirror)))
    for name in ("head", "face", "scalp", "ear_l", "ear_r", "eye_l", "eye_r", "lips", "neck", "torso", "breast_l", "breast_r",
                 "arm_l", "arm_r", "hand_l", "hand_r", "fingers_l", "fingers_r", "leg_l", "leg_r", "foot_l", "foot_r",
                 "toes_l", "toes_r", "eyeball_l", "eyeball_r", "tongue", "skin"):
        assert len(c.regions[name]) > 0, name
    assert c.uvs.shape[1] == 2 and c.face_uvs.shape == c.faces.shape
    for name, ids in carrier.features().items():
        assert len(ids) > 0, name


def test_default_fit_stands_in_the_character_frame(c):
    for pose, arm in (("t", 90.0), ("a", 45.0)):
        fit = carrier.default_fit(1.7, pose)
        posed = carrier.pose(fit)
        v = posed.vertices[c.regions["skin"]]
        assert v[:, 1].min() == pytest.approx(0.0, abs=1e-9)
        assert v[:, 1].max() - v[:, 1].min() == pytest.approx(1.7, abs=1e-6)
        # symmetric: each vertex has its mirror across x = 0
        mirrored = posed.vertices[c.mirror] * np.array([-1.0, 1.0, 1.0])
        assert np.abs(mirrored - posed.vertices).max() < 1e-4
        # the left arm leaves the shoulder at the pose's angle from hanging
        i = c.bones.index
        d = posed.heads[i("lowerarm01.L")] - posed.heads[i("upperarm01.L")]
        angle = np.degrees(np.arccos(-d[1] / np.linalg.norm(d)))
        assert angle == pytest.approx(arm, abs=1.0)
        assert d[0] > 0  # the subject's left is +x
        np.testing.assert_array_equal(carrier.pose(fit).vertices, posed.vertices)  # deterministic


def test_length_scale_moves_the_child_by_the_bone(c):
    fit = carrier.default_fit(1.6, "t")
    base = carrier.pose(fit)
    i = c.bones.index
    bone = "lowerleg01.L"
    fit["bones"] = {**fit["bones"], bone: {**fit["bones"][bone], "length": 1.5}}
    fit["bones"]["lowerleg02.L"] = {**fit["bones"]["lowerleg02.L"], "length": 1.5}
    longer = carrier.pose(fit)
    span0 = np.linalg.norm(base.heads[i("foot.L")] - base.heads[i("lowerleg01.L")])
    span1 = np.linalg.norm(longer.heads[i("foot.L")] - longer.heads[i("lowerleg01.L")])
    assert span1 == pytest.approx(1.5 * span0, rel=1e-6)
    np.testing.assert_allclose(longer.heads[i("upperarm01.L")], base.heads[i("upperarm01.L")])  # nothing else moved


def test_fit_is_checked(c):
    fit = carrier.default_fit(1.6, "t")
    with pytest.raises(ValueError, match="adult"):
        carrier.pose({**fit, "phenotype": {**fit["phenotype"], "age": 0.4}})
    with pytest.raises(ValueError, match="Unknown bones"):
        carrier.pose({**fit, "bones": {"tail": {}}})
    with pytest.raises(ValueError):
        carrier.pose({**fit, "carrier": "other"})
