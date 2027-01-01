"""Tape girths and the body-composition rows: an ellipsoid's section has the analytic ellipse girth, a two-lobe section's tape
girth is its hull's perimeter and not its contour's, the natural-waist search finds an hourglass' minimum, the hull is exact,
the composition rows add up to the mass dial, Siri and Handsfield, and the pinned targets of the dials."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from anatomy.plan import field as F, girths as G, measure as M  # noqa: E402

D = torch.float64
UP = torch.tensor([0.0, 1.0, 0.0], dtype=D)
ORIGIN = torch.zeros(3, dtype=D)


def ellipse_perimeter(a, b):  # Ramanujan
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def test_an_ellipsoid_body_has_the_analytic_ellipse_girth():
    node = F.Ellipsoid(ORIGIN, torch.tensor([120.0, 300.0, 80.0], dtype=D))
    got = G.tape_girth(node, ORIGIN, UP, 160.0, 0.5)
    assert got == pytest.approx(ellipse_perimeter(120.0, 80.0), rel=0.004)
    again = G.tape_girth(node, ORIGIN, UP, 160.0, 0.5)
    assert again == got


def test_a_two_lobe_section_girth_is_its_hull_not_its_contour():
    r, d = 50.0, 45.0
    node = F.Union([F.Sphere(torch.tensor([-d, 0.0, 0.0], dtype=D), r), F.Sphere(torch.tensor([d, 0.0, 0.0], dtype=D), r)])
    s = G.tape_section(node, ORIGIN, UP, 120.0, voxel=0.5)
    hull = 4 * d + 2 * math.pi * r
    assert s.girth == pytest.approx(hull, rel=0.004)
    assert s.contour_mm > s.girth + 20.0  # the hollows make the contour longer than the tape
    assert s.extent([1.0, 0.0, 0.0]) == pytest.approx(2 * (d + r), abs=1.0)
    assert s.extent([0.0, 0.0, 1.0]) == pytest.approx(2 * r, abs=1.0)


def test_the_hull_of_a_square_with_an_inner_notch_is_the_square():
    pts = np.array([[0, 0], [10, 0], [10, 10], [5, 4], [0, 10], [0, 0]], dtype=float)
    assert G.polygon_perimeter(G.convex_hull(pts)) == pytest.approx(40.0)


def test_the_waist_search_finds_the_minimum_of_a_synthetic_hourglass():
    node = F.Union([F.Ellipsoid(torch.tensor([0.0, 60.0, 0.0], dtype=D), torch.tensor([100.0, 70.0, 70.0], dtype=D)),
                    F.Ellipsoid(torch.tensor([0.0, -60.0, 0.0], dtype=D), torch.tensor([100.0, 70.0, 70.0], dtype=D))])
    found = G.extreme_level(lambda y: G.tape_girth(node, torch.tensor([0.0, y, 0.0], dtype=D), UP, 140.0, 1.0,
                                                   coarse=4.0), -40.0, 40.0, 2.0, largest=False)
    assert found[0] == pytest.approx(0.0, abs=2.0)
    flat = G.extreme_level(lambda y: -abs(y - 6.0) if y != 99 else None, -20.0, 20.0, 2.0)
    assert flat == (6.0, 0.0)


def test_extreme_level_skips_unmeasured_levels_and_is_deterministic():
    f = lambda y: None if y < 0 else 5.0  # noqa: E731
    assert G.extreme_level(f, -10.0, 10.0, 2.0) == (0.0, 5.0)
    assert G.extreme_level(lambda y: None, 0.0, 4.0) is None


def test_the_composition_rows_add_up_to_the_mass():
    tissue = {"layers": {"bone": {"mass_kg": 9.0, "volume_cm3": 7000.0}, "muscle": {"mass_kg": 22.0, "volume_cm3": 20800.0},
                         "volume": {"mass_kg": 7.0, "volume_cm3": 6700.0}, "fat": {"mass_kg": 16.0, "volume_cm3": 17400.0},
                         "skin": {"mass_kg": 3.0, "volume_cm3": 2700.0}},
              "volumes": {"liver": {"mass_kg": 1.5}, "mesentery": {"mass_kg": 2.0}, "breast_L": {"mass_kg": 0.6},
                          "gut": {"mass_kg": 2.9}}}
    groups = {"liver": "organ", "gut": "organ", "mesentery": "visceral_fat", "breast_L": "breast"}
    rows = M.composition_rows(tissue, 65.0, "F", 25.0, groups, breast_fat_kg=0.4)
    by = {r["id"]: r for r in rows}
    parts = [r["value"] for r in rows if r["group"] == "tissue" and r["id"] != "total_mass"]
    assert sum(parts) == pytest.approx(65.0)
    assert by["organ_mass"]["value"] == pytest.approx(4.4)
    assert by["unmodelled_mass"]["value"] == pytest.approx(65.0 - 57.0)
    assert by["bodyfat_percent"]["value"] == pytest.approx(100 * (16.0 + 2.0 + 0.4) / 65.0)
    assert by["body_volume"]["value"] == pytest.approx(54.6)
    assert by["muscle_share"]["norm"]["mean"] == 30.6
    assert by["body_density"]["target"]["value"] == pytest.approx(495 / 475)
    assert M.composition_rows(tissue, 65.0, "F", 25.0, groups, 0.4) == rows


def test_siri_and_handsfield():
    assert M.siri_density(18.0) == pytest.approx(495 / 468)
    assert M.handsfield_leg_cm3(65.0, 1.7) == pytest.approx(47 * 65 * 1.7 + 1285)


def test_dials_pin_the_levels_in_mm_and_girth_rows_carry_norm_target_and_z():
    t = M.targets_from_dials({"bust_cm": 92.0, "hip_cm": None, "waist_cm": 70.0})
    assert t["bust_girth"] == {"value": 920.0, "src": "dial bust_cm", "pinned": True}
    assert set(t) == {"bust_girth", "waist_girth"}
    rows = M.girth_rows({"bust_girth": {"kind": "girth", "mm": 940.0, "height_mm": 1200.0, "at": "nipple height"},
                         "waist_girth": {"kind": "girth", "mm": 700.0, "height_mm": 1000.0, "at": "x"}},
                        {"chestcircumference": (920.0, 20.0)}, t)
    bust, waist = rows
    assert bust["norm"]["mean"] == 920.0 and bust["z"] == pytest.approx(1.0) and bust["target"]["value"] == 920.0
    assert bust["unit"] == "mm" and bust["group"] == "circumference" and bust["id"] == "bust_circumference"
    assert "norm" not in waist and waist["target"]["pinned"] is True
