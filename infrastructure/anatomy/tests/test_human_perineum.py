"""The adult female genital zone on one sheet (anatomy/human/perineum.py): the age gate, and on a body, the zone's closure, symmetry, the canal and the folds against
the tables (anatomy/plans/human/derived/pelvis_zone.json). The body here is a synthetic one (a pelvis and two thighs a finger apart, smooth), so the zone's own
geometry runs on the CPU in seconds; the landmarks are the engine's own pelvis' numbers. The real body's run is a demo, not a test."""
import numpy as np
import pytest

from anatomy.human import pelvis_zone as PZ, perineum as PE
from anatomy.human.gates import GateError, components, edge_counts

BRIEF = {"sex": "female", "age": 25.0, "stature_mm": 1680.0, "mass_kg": 60.0, "bodyfat": 28.0}
A = np.array
LM = PZ.Landmarks(sb=A([0, 834.6, 38.2]), st=A([0, 873.8, 38.2]), tub=A([25.1, 870.8, 45.1]), tu=A([61, 807.8, -27.7]), sp=A([55.3, 859, -43.9]), ct=A([0, 869.7, -56.8]),
                  aa=A([15.9, 854.2, 31.3]), ap=A([55.3, 865.9, -34.6]), hip=A([85.9, 882.1, 0]), pubic_front=45.1)


def _synthetic_body() -> tuple[np.ndarray, np.ndarray]:
    """A smooth pelvis (an ellipsoid whose underside is the perineum's roof) over two thighs (capsules) whose inner walls stand 8 mm either side of the midline."""
    from skimage.measure import marching_cubes

    h = 2.0
    ax = [np.arange(lo, hi + h, h) for lo, hi in ((-230.0, 230.0), (330.0, 1010.0), (-150.0, 150.0))]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    pelvis = np.sqrt(((X) / 125.0) ** 2 + ((Y - 884.0) / 118.0) ** 2 + ((Z + 2.0) / 72.0) ** 2) - 1.0
    pelvis *= 70.0
    sdf = pelvis
    for side in (-1.0, 1.0):
        a, b = np.array([side * 70.0, 830.0, -3.0]), np.array([side * 76.0, 400.0, -3.0])
        P = np.stack([X, Y, Z], axis=-1) - a
        ab = b - a
        t = np.clip((P @ ab) / (ab @ ab), 0.0, 1.0)
        thigh = np.linalg.norm(P - t[..., None] * ab, axis=-1) - 62.0
        k = 12.0
        m = np.clip(0.5 + 0.5 * (thigh - sdf) / k, 0.0, 1.0)
        sdf = thigh * (1 - m) + sdf * m - k * m * (1 - m)
    V, F, _, _ = marching_cubes(sdf.astype(np.float32), 0.0, spacing=(h,) * 3)
    return (V + np.array([ax[0][0], ax[1][0], ax[2][0]])).astype(np.float64), F.astype(np.int64)


@pytest.fixture(scope="module")
def body():
    return _synthetic_body()


@pytest.fixture(scope="module")
def grown(body):
    return PE.zone_of(LM, BRIEF, 1, 0.5, body, lambda *a: None)


@pytest.mark.parametrize("age", [17.9, 12, 0, float("nan"), None])
def test_it_refuses_anyone_under_eighteen(age):
    with pytest.raises(GateError):
        PE.zone(None, {"sex": "female", "age": age}, 0)


def test_it_is_the_adult_females_and_needs_the_bodys_skin():
    with pytest.raises(ValueError):
        PE.zone(None, {"sex": "male", "age": 30.0}, 0, body=(np.zeros((3, 3)), np.zeros((1, 3), int)))
    with pytest.raises(ValueError):
        PE.zone(None, {"sex": "female", "age": 30.0}, 0)


def test_the_zone_is_one_piece_and_closed(grown):
    assert components(grown.faces) == 1
    assert edge_counts(grown.faces) == (0, 0)
    assert grown.numbers["measured_boundary_edges"] == 0 and grown.numbers["measured_nonmanifold_edges"] == 0


def test_only_the_box_faces_are_caps(grown):
    cap = ~grown.skin
    assert 0 < cap.sum() < 0.6 * len(grown.faces)
    v = grown.vertices[grown.faces[cap]]
    on_a_face = ((v < grown.lo - 1e-6).all(axis=1) | (v > grown.hi + 1e-6).all(axis=1)).any(axis=1)
    assert on_a_face.all()
    assert grown.vertices.min() >= grown.lo.min() - 1.0 and (grown.vertices.max(axis=0) <= grown.hi + 1.0).all()


def test_the_two_sides_agree_to_the_asymmetry_the_tables_allow(grown):
    from scipy.spatial import cKDTree

    v = grown.vertices[np.unique(grown.faces[grown.skin])]
    inside = (np.abs(v[:, 0]) < 14.0) & (v[:, 1] < 790.0) & (v[:, 1] > 740.0)       # the vulva's window, away from the box's faces
    v = v[inside]
    mirrored = v * np.array([-1.0, 1.0, 1.0])
    d, _ = cKDTree(v).query(mirrored)
    assert len(v) > 5000
    assert np.percentile(d, 99) < 2.5 and d.max() < 6.0       # the minora's own length and width differences (+-6 and +-3 mm), the ruffle and the anal folds
    assert np.median(d) < 0.3


def test_the_canal_exists_and_ends_at_the_fornix(grown):
    n, t = grown.numbers, grown.targets
    assert t["vagina_anterior_length"] - 4.0 < n["measured_vagina_length_mm"] < t["vagina_posterior_length"] + 8.0
    for k in (1, 2, 3, 4):
        w, want = n[f"measured_vagina_width_{k}_mm"], n[f"measured_vagina_width_{k}_designed_mm"]
        assert np.isfinite(w) and abs(w - want) < 0.35 * want + 4.0, k
        per = n[f"measured_vagina_perimeter_{k}_mm"]
        assert 2.0 * w < per < 4.5 * w + 20.0, k       # an H, not a round tube: the perimeter is more than twice the width


def test_the_folds_and_distances_are_inside_the_tables(grown):
    rows, n = PZ.tables()["female"], grown.numbers
    def inside(key: str, measured: float, slack: float = 0.0) -> None:
        r = rows[key]
        assert r["lo"] - slack <= measured <= r["hi"] + slack, (key, measured)
    inside("anus_to_fourchette", n["measured_anus_to_fourchette_mm"], 3.0)
    inside("anus_to_clitoris", n["measured_anus_to_clitoris_mm"], 3.0)
    inside("glans_to_meatus", n["measured_glans_to_meatus_mm"], 3.0)
    inside("anal_canal_length", n["measured_anal_canal_length_mm"], 4.0)
    for tag in ("L", "R"):
        inside("labia_minora_length", n[f"measured_labia_minora_length_{tag}_mm"])
        inside("labia_minora_width", n[f"measured_labia_minora_width_{tag}_mm"])
        # each side's fold is about as long as its own table draw: the run where it stands 3 mm over the floor, between the tapering ends, bounded by the vestibule
        want = grown.targets[f"labia_minora_length_{tag}"]
        assert 0.4 * want < n[f"measured_labia_minora_length_{tag}_mm"] < 2.0 * want, tag
    assert n["measured_majora_crest_height_mm"] > 2.0


def test_the_same_seed_makes_the_same_mesh_and_another_seed_another(body, grown):
    again = PE.zone_of(LM, BRIEF, 1, 0.5, body, lambda *a: None)
    assert np.array_equal(again.faces, grown.faces) and np.array_equal(again.vertices, grown.vertices)
    other = PE.zone_of(LM, BRIEF, 2, 0.5, body, lambda *a: None)
    assert other.numbers["measured_labia_minora_length_L_mm"] != grown.numbers["measured_labia_minora_length_L_mm"]
