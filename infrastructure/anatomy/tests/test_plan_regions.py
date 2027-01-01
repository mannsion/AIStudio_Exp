"""Skin regions per vertex (anatomy/plan/regions.py): the vocabulary, and on the stand-in body of test_plan_body (with the
soft-tissue envelope of test_plan_envelope, and without it) points on the front of the thigh, its medial side, the breast and
the back get their regions; labels are deterministic."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from anatomy.plan.body import surface_on_rays  # noqa: E402
from anatomy.plan.regions import INDEX, REGIONS, vertex_regions  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from test_plan_body import build, stand_in  # noqa: E402
from test_plan_envelope import ENVELOPE  # noqa: E402

D = torch.float64


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    own = tmp_path_factory.mktemp("regions_own")
    stand_in(own, "own")
    plain = build(load_plan(own))
    folder = tmp_path_factory.mktemp("regions_env")
    stand_in(folder, "own")
    fat = json.loads((folder / "fat" / "test.json").read_text())
    fat["envelope"] = ENVELOPE
    (folder / "fat" / "test.json").write_text(json.dumps(fat))
    return build(load_plan(folder)), plain


def on_skin(body, rays):
    """Where rays (origin inside the body, direction) leave the skin: points on it whatever the field's far values."""
    o = torch.tensor(np.array([r[0] for r in rays]), dtype=D)
    d = torch.tensor(np.array([r[1] for r in rays]), dtype=D)
    d = d / torch.linalg.norm(d, dim=1, keepdim=True)
    with torch.no_grad():
        return surface_on_rays(body.skin, o, d, 400.0).numpy()


def samples(body):
    """Rays to the front and the medial side of the left thigh, the back at the lowest ribs and the upper-outer left breast."""
    hip, knee = (body.skel.joints[j][:3, 3].detach().numpy() for j in ("hip_L", "knee_L"))
    mid = 0.5 * (hip + knee)
    chest = body.skel.joints["t12_l1"][:3, 3].detach().numpy()
    nipple = body.volumes["breast_L"].meta["nipple"].detach().numpy()
    return {
        "thigh": (mid, [0.0, 0.0, 1.0]),
        "inner_thigh": (mid, [-1.0, 0.0, 0.0]),  # +X is the body's left: medial of the left thigh is -X
        "back": (chest + np.array([0.0, 40.0, 0.0]), [0.0, 0.0, -1.0]),
        "breast": (nipple + np.array([30.0, 35.0, -70.0]), [0.0, 0.0, 1.0]),
    }


def test_the_vocabulary_is_fixed_and_unique():
    assert len(REGIONS) == 38 and len(set(REGIONS)) == 38 and REGIONS[0] == "skin" and REGIONS[-1] == "toe"


@pytest.mark.parametrize("which", [0, 1])
def test_regions_of_known_places(bodies, which):
    body = bodies[which]
    s = samples(body)
    names = list(s)
    V = on_skin(body, [s[n] for n in names])
    labels = vertex_regions(body, V)
    assert labels.dtype == np.int16 and ((labels >= 0) & (labels < len(REGIONS))).all()
    got = {n: REGIONS[l] for n, l in zip(names, labels)}
    assert got == {"thigh": "thigh", "inner_thigh": "inner_thigh", "back": "back", "breast": "breast"}, got


def test_labels_are_deterministic(bodies):
    body = bodies[0]
    s = samples(body)
    V = on_skin(body, list(s.values()))
    assert np.array_equal(vertex_regions(body, V), vertex_regions(body, V))
    assert vertex_regions(body, V[:0]).shape == (0,) and INDEX["skin"] == 0
