"""The sheet passes through what it is held to, turns as its slope says, stays taut between, and wraps without a seam."""
import numpy as np

from anatomy.human.sheet import Sheet, sample


def test_a_held_curve_is_passed_through_and_the_sheet_is_smooth_between():
    s = Sheet((0.0, 0.0), (60.0, 40.0), 1.0)
    s.curve([(10.0, 20.0, 5.0), (50.0, 20.0, 5.0)], 100.0)
    s.hold([0.0, 60.0, 0.0, 60.0], [0.0, 0.0, 40.0, 40.0], [0.0, 0.0, 0.0, 0.0], 100.0)
    h = s.solve(bend=1.0, tension=0.01)
    assert abs(sample(h, s.lo, s.step, 30.0, 20.0) - 5.0) < 0.1
    assert abs(sample(h, s.lo, s.step, 0.0, 0.0)) < 0.1
    # no kink anywhere: the second difference stays far below the first's change at a crease
    assert np.abs(np.diff(h, n=2, axis=1)).max() < 0.6


def test_a_slope_is_held_across_a_curve():
    s = Sheet((-20.0, -20.0), (20.0, 20.0), 1.0)
    y = np.linspace(-15.0, 15.0, 31)
    s.hold(np.zeros_like(y), y, np.zeros_like(y), 100.0)
    s.slope(np.zeros_like(y), y, np.ones_like(y), np.zeros_like(y), np.full_like(y, 0.5), 100.0)
    h = s.solve(bend=1.0, tension=0.0)
    got = (sample(h, s.lo, s.step, 2.0, 0.0) - sample(h, s.lo, s.step, -2.0, 0.0)) / 4.0
    assert abs(got - 0.5) < 0.05


def test_a_base_is_kept_where_nothing_is_held():
    s = Sheet((0.0, 0.0), (40.0, 40.0), 1.0)
    yy, xx = np.mgrid[0:41, 0:41].astype(float)
    base = 0.02 * (xx - 20.0) ** 2
    h = s.solve(base, bend=1.0, tension=0.0)
    assert np.abs(h - base).max() < 1e-6
    s.hold(20.0, 20.0, 3.0, 100.0)
    h = s.solve(base, bend=1.0, tension=0.05, ground=0.002)
    assert abs(sample(h, s.lo, s.step, 20.0, 20.0) - 3.0) < 0.05
    assert abs(h[20, 0] - base[20, 0]) < 1.0


def test_a_wrapped_chart_has_no_seam():
    s = Sheet((0.0, 0.0), (120.0, 30.0), 1.0, wrap_u=True)
    s.hold(np.array([0.0, 60.0]), np.array([15.0, 15.0]), np.array([2.0, -2.0]), 100.0)
    h = s.solve(bend=1.0, tension=0.1)
    # across the join the sheet changes no faster than it does elsewhere
    across = np.abs(h[:, 0] - h[:, -1]).max()
    assert across <= np.abs(np.diff(h, axis=1)).max() + 1e-6
    assert abs(sample(h, s.lo, s.step, 0.0, 15.0, wrap_u=True) - 2.0) < 0.1
