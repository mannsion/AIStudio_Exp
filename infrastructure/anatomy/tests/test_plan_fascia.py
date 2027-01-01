"""The fascia (anatomy/plan/fascia.py): it contains the tissue, a hollow narrower than the local fat fill closes and a wider one
stays, a split segment keeps its midline, the closing radius follows the local thickness, the grooves are cosine troughs measured
along the surface, and the plan's sliding plane settings are valid."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")

from anatomy.plan import fascia as FA  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402


def seg(closing, split=False):
    return SimpleNamespace(closing=closing, split=split)


def three_blocks():
    n, lo = (60, 40, 40), np.zeros(3)
    inside = np.zeros(n, bool)
    for x0 in (5, 19, 41):  # 10 wide each: gaps of 4 and 12 mm
        inside[x0:x0 + 10, 10:30, 10:30] = True
    return inside, np.zeros(n, np.int16), lo


def test_the_fascia_contains_the_tissue_and_closes_only_the_narrow_gap():
    inside, labels, lo = three_blocks()
    closed = FA.close_segments(inside, labels, [seg(8.0)], lo, 1.0, radii=[3.0])
    assert (closed >= inside).all()  # the tissue is inside everywhere
    assert closed[17, 20, 20] and not closed[35, 20, 20]  # a 4 mm gap shuts under r_c = 3, a 12 mm gap stays
    wide = FA.close_segments(inside, labels, [seg(8.0)], lo, 1.0, radii=[7.0])
    assert wide[35, 20, 20] and (wide >= closed).all()  # a larger r_c bridges the wide one too


def test_without_radii_the_segments_own_closing_applies():
    inside, labels, lo = three_blocks()
    a = FA.close_segments(inside, labels, [seg(3.0)], lo, 1.0)
    b = FA.close_segments(inside, labels, [seg(8.0)], lo, 1.0, radii=[3.0])
    assert (a == b).all()


def test_a_split_segment_keeps_its_midline_groove():
    n, lo = (60, 60, 50), np.array([-30.0, 0.0, 0.0])
    inside = np.zeros(n, bool)
    inside[10:50, 15:25, 15:35] = True
    inside[10:27, 25:45, 15:35] = True
    inside[33:50, 25:45, 15:35] = True
    groove = (slice(28, 32), slice(36, 43), slice(20, 30))
    labels = np.zeros(n, np.int16)
    assert FA.close_segments(inside, labels, [seg(8.0)], lo, 1.0, radii=[8.0])[groove].all()
    assert not FA.close_segments(inside, labels, [seg(8.0, True)], lo, 1.0, radii=[8.0])[groove].any()


def test_the_closing_radius_is_the_sleeve_or_half_the_local_fat_where_that_is_wider():
    inside, labels, lo = three_blocks()
    t = lambda pts, si: np.full(len(pts), 10.0)
    assert FA.local_radii([seg(40.0)], inside, labels, lo, 1.0, t) == [pytest.approx(40.0)]  # the deep fascia's sleeve
    assert FA.local_radii([seg(3.0)], inside, labels, lo, 1.0, t) == [pytest.approx(5.0)]  # thick fat fills wider hollows
    assert FA.local_radii([seg(0.0)], inside, labels, lo, 1.0, t) == [0.0]  # no closing stays none
    thin = lambda pts, si: np.full(len(pts), 4.0)
    assert FA.local_radii([seg(40.0)], inside, labels, lo, 1.0, thin) == [pytest.approx(40.0)]  # thin fat: still a sleeve


def test_a_groove_is_a_cosine_trough_across_its_width():
    g = FA.grooves_of([{"id": "linea_alba", "points": [[0, 0, -50], [0, 0, 0], [0, 0, 50]], "width_mm": 8.0, "depth_mm": 4.0}])
    across = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0], [6, 0, 0], [0, 3, 10]], float)
    got = FA.groove_depth(across, g)
    assert got[0] == pytest.approx(4.0) and got[1] == pytest.approx(2.0) and got[2] == pytest.approx(0.0, abs=1e-9)
    assert got[3] == 0.0 and got[4] == pytest.approx(2.0 * (1 + math.cos(math.pi * 3 / 4)))
    # a point 5 mm out from the fascia reads the same as the one on it: the distance runs along the surface
    up = FA.groove_depth(np.array([[2.0, 0, 0.0]]), g, lift=np.array([0.0]))
    deep = FA.groove_depth(np.array([[0.0, 5.0, 0.0]]), g, lift=np.array([5.0]))
    assert up[0] == pytest.approx(2.0) and deep[0] == pytest.approx(4.0)


def test_grooves_are_checked():
    with pytest.raises(ValueError):
        FA.grooves_of([{"id": "x", "points": [[0, 0, 0]], "width_mm": 0.0, "depth_mm": 1.0}])
    with pytest.raises(ValueError):
        FA.grooves_of([{"id": "x", "points": [0, 0, 0], "width_mm": 3.0, "depth_mm": 1.0}])


def test_the_sliding_plane_is_offset_out_and_carved_by_the_grooves():
    h, lo = 1.0, np.array([-20.0, -20.0, -20.0])
    ax = lo[0] + np.arange(41)
    E = np.broadcast_to(ax[None, None, :], (41, 41, 41)).astype(np.float32).copy()  # z is the distance above the plane
    X = np.nonzero(np.abs(E) < 15)
    g = FA.grooves_of([{"id": "cleft", "points": [[-20, 0, 1], [20, 0, 1]], "width_mm": 6.0, "depth_mm": 3.0}])
    out = FA.sliding_plane(E, X, lo, h, g, offset=1.0)
    at = lambda x, y, z: out[int(x - lo[0]), int(y - lo[1]), int(z - lo[2])]
    assert at(0, 10, 0) == pytest.approx(-1.0)  # away from the groove: offset only
    assert at(0, 0, 0) == pytest.approx(-1.0 + 3.0)  # on the groove: the surface 3 mm lower
    assert at(0, 0, 8) == pytest.approx(8.0 - 1.0 + 3.0)  # the whole column above shifts the same


def test_the_human_plans_sliding_plane_is_valid():
    plan = load_plan("human")
    assert FA.validate_spec(plan) == []
    assert FA.settings(plan) == {"close_share": 0.5, "offset_mm": 1.0}


def test_the_opening_cuts_a_speck_and_keeps_the_body_and_a_sheet_on_it():
    n, lo = (60, 60, 60), np.zeros(3)
    inside = np.zeros(n, bool)
    inside[10:50, 10:50, 10:40] = True  # the body
    inside[10:50, 10:30, 40:43] = True  # a 3 mm sheet lying on it
    inside[39:42, 39:42, 40:48] = True  # a 3 mm splinter standing 8 mm off it
    labels = np.zeros(n, np.int16)
    closed = FA.close_segments(inside, labels, [SimpleNamespace(closing=4.0, split=False, opening=3.0)], lo, 1.0)
    assert not closed[40, 40, 44:48].any()  # the splinter is cut
    assert closed[12:48, 12:48, 12:38].all()  # the body stays
    assert closed[14:46, 12:28, 40:42].all()  # the sheet stays: it lies on the body
    kept = FA.close_segments(inside, labels, [SimpleNamespace(closing=4.0, split=False, opening=0.0)], lo, 1.0)
    assert kept[40, 40, 44:48].all()  # no opening, no cut


def test_the_opening_changes_only_its_own_segment_and_leaves_no_seam_where_two_meet():
    n, lo = (80, 40, 40), np.zeros(3)
    inside = np.zeros(n, bool)
    inside[5:75, 12:28, 12:28] = True  # a 16 mm bar across two segments
    inside[20:23, 19:22, 28:36] = True  # a splinter on segment 0
    inside[60:63, 19:22, 28:36] = True  # and one on segment 1
    labels = np.zeros(n, np.int16)
    labels[40:] = 1
    segs = [SimpleNamespace(closing=0.0, split=False, opening=3.0), SimpleNamespace(closing=0.0, split=False, opening=0.0)]
    out = FA.open_segments(inside, labels, segs, 1.0)
    assert not out[21, 20, 30:36].any() and out[61, 20, 30:36].all()  # cut on the opening segment only
    assert out[34:46, 14:26, 14:26].all()  # the bar is whole across the boundary
