"""Hair grows from the skin it is given: the strands start on it, none runs through it, the hair is worn back off the face, and a seed repeats."""
import numpy as np
import pytest

o3d = pytest.importorskip("open3d")

from anatomy.human import hair as H  # noqa: E402


def sphere(radius: float, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=80)
    return np.asarray(mesh.vertices) + center, np.asarray(mesh.triangles)


CENTER = np.array([0.0, 1570.0, -20.0])
V, F = sphere(100.0, CENTER)
EYE_UP = np.stack([np.linspace(16.0, 46.0, 41), 1578.0 + 3.0 * np.sin(np.linspace(0.0, np.pi, 41))], axis=1)
EYE_DOWN = np.stack([np.linspace(16.0, 46.0, 41), 1578.0 - 5.0 * np.sin(np.linspace(0.0, np.pi, 41))], axis=1)
HEAD = H.HeadPoints(CENTER, 1597.0, 76.0, 1585.0, 1473.0, np.array([31.0, 1578.0, 52.0]), EYE_UP, EYE_DOWN, 1670.0)


def grown(seed: int = 3) -> dict[str, np.ndarray]:
    return H.grow(V, F, HEAD, dials={"length_mm": 300.0, "strands": 4000, "brow": 60, "pubic": 0.0}, seed=seed, sex="female", commissure=None)


def strands_of(made: dict[str, np.ndarray]) -> list[np.ndarray]:
    return np.split(made["points"], np.cumsum(made["counts"])[:-1])


def test_a_seed_repeats_and_another_differs():
    a, b, c = grown(3), grown(3), grown(4)
    assert np.array_equal(a["points"], b["points"])
    assert a["points"].shape != c["points"].shape or not np.array_equal(a["points"], c["points"])


def test_every_kind_is_there_and_a_strand_narrows_to_its_tip():
    made = grown()
    assert {H.SCALP, H.BROW, H.LASH} <= set(made["kind"].tolist())
    for strand_radius in np.split(made["radius"], np.cumsum(made["counts"])[:-1])[:200]:
        assert strand_radius[0] > strand_radius[-1] > 0.0


def test_the_scalp_starts_on_the_skin_above_the_hairline():
    skin = H.Skin(V, F)
    roots = np.stack([s[0] for s, k in zip(strands_of(grown()), grown()["kind"]) if k == H.SCALP][:800])
    assert np.abs(skin.depth(roots)).max() < 12.0
    front = roots[roots[:, 2] > HEAD.crown_z + 25.0]
    assert len(front) and (front[:, 1] > HEAD.y_g - 2.0).all()


def test_no_strand_goes_through_the_skin():
    skin = H.Skin(V, F)
    made = grown()
    points = np.concatenate([s for s, k in zip(strands_of(made), made["kind"]) if k == H.SCALP][:500])
    assert skin.depth(points).min() > -1.0


def test_the_hair_is_worn_back_off_the_face():
    made = grown()
    strands = [s for s, k in zip(strands_of(made), made["kind"]) if k == H.SCALP]
    tips = np.stack([s[-1] for s in strands[:800]])
    # the tail hangs behind the head, near the midline, and no end hangs in front of the ears
    assert (tips[:, 2] < HEAD.crown_z).all()
    assert np.abs(tips[:, 0]).max() < 45.0
    assert np.median(tips[:, 1]) < HEAD.y_n - 58.0
