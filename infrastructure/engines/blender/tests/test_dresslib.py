"""Behavioural checks of the garment logic (dresslib.py) on small synthetic bodies: a cylinder for a torso, a picture mask for a garment. Plain numpy."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import dresslib as dl
import wearlib as wl


def cylinder(rings=40, around=48, radius=0.1, height=0.5):
    """An open tube standing on the y axis, as points and triangles."""
    angle = np.linspace(0, 2 * np.pi, around, endpoint=False)
    ys = np.linspace(-height / 2, height / 2, rings)
    v = np.array([[radius * np.cos(a), y, radius * np.sin(a)] for y in ys for a in angle])
    f = []
    for j in range(rings - 1):
        for i in range(around):
            a, b = j * around + i, j * around + (i + 1) % around
            c, d = (j + 1) * around + i, (j + 1) * around + (i + 1) % around
            f += [(a, c, d), (a, d, b)]
    return v, np.array(f)


class FieldTests(unittest.TestCase):
    def test_a_diffused_field_takes_the_values_of_its_anchors_and_nothing_else(self):
        v, f = cylinder()
        edges = wl.edges_of(f)
        anchors = np.zeros(len(v), bool)
        values = np.zeros(len(v))
        anchors[v[:, 1] < -0.2] = True
        values[anchors] = 2.0
        out = dl.diffuse(values, anchors, edges, 400)
        self.assertTrue(np.allclose(out[anchors], 2.0))
        self.assertTrue((out >= 2.0 - 1e-6).all() and (out <= 2.0 + 1e-6).all())      # one anchor value spreads as that value

    def test_the_gap_to_a_masks_edge_is_found_by_marching_to_it(self):
        mask = np.zeros((64, 64))
        mask[:, 10:40] = 1.0
        gap = dl.edge_gap(mask, np.array([20.0, 38.0, 50.0]), np.array([32.0, 32.0, 32.0]), np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0]))
        self.assertAlmostEqual(float(gap[0]), 19.5, delta=1.0)
        self.assertAlmostEqual(float(gap[1]), 1.5, delta=1.0)
        self.assertEqual(float(gap[2]), 0.0)                                       # outside the mask: no garment there


class SliceTests(unittest.TestCase):
    def test_a_cut_of_a_tube_is_a_ring_in_order_round_it(self):
        v, f = cylinder()
        weights = np.ones((len(v), 2), np.float32)
        pts, wts, ang = dl.body_slice({'points': v, 'tris': f, 'weights': weights}, 0.013)
        self.assertGreater(len(pts), 40)
        self.assertTrue(np.allclose(np.hypot(pts[:, 0], pts[:, 2]), 0.1, atol=2e-3))
        self.assertTrue((np.diff(ang) >= 0).all())

    def test_a_superellipse_has_the_asked_half_axes(self):
        self.assertAlmostEqual(float(dl.superellipse_radius(0.0, 0.3, 0.2)), 0.3, places=6)
        self.assertAlmostEqual(float(dl.superellipse_radius(np.pi / 2, 0.3, 0.2)), 0.2, places=6)


class PictureTests(unittest.TestCase):
    def test_the_extent_of_a_garment_at_a_level_is_read_back_in_the_body_frame(self):
        size = 256
        calibration = (1.0, 0.0, 0.0)
        mask = np.zeros((size, size))
        mask[100:200, 80:176] = 1.0
        depth = wl.DISTANCE
        focal = (size / 2) / np.tan(wl.FOV / 2)
        level = -((150 - size / 2) / focal) * depth                              # the level of picture row 150
        lo, hi = dl.mask_extents(mask, level, depth, size, calibration)
        self.assertAlmostEqual(lo, (80 - size / 2) / focal * depth, places=4)
        self.assertAlmostEqual(hi, (176 - size / 2) / focal * depth, places=4)


class LayerTests(unittest.TestCase):
    def test_every_kind_asks_for_some_clearance_and_a_thickness(self):
        for kind, spec in dl.KINDS.items():
            self.assertGreater(spec['thickness'], 0, kind)
            self.assertGreaterEqual(spec['ease'][1], spec['ease'][0], kind)
        self.assertGreaterEqual(dl.CLEAR, 1.5)


if __name__ == '__main__':
    unittest.main()
