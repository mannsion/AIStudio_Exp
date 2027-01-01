"""Physical connectivity must not erase UV corner provenance."""
import unittest

import numpy as np

import wrap


class HeadConnectivityTests(unittest.TestCase):
    def test_split_shared_edge_welds_without_changing_face_corners(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                           [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        original = faces.copy()
        representative, welded = wrap.weld_connectivity(points, faces, 1e-7)
        self.assertEqual(len(representative), 4)
        np.testing.assert_array_equal(faces, original)
        np.testing.assert_array_equal(points[representative][welded], points[faces])
        self.assertEqual(int(wrap.seam_vertices(4, welded).sum()), 4)
        self.assertEqual(welded[0, 1], welded[1, 0])
        self.assertEqual(welded[0, 2], welded[1, 2])

    def test_rejects_weld_that_collapses_a_face(self):
        points = np.array([[0, 0, 0], [1e-9, 0, 0], [0, 1, 0]], float)
        with self.assertRaisesRegex(ValueError, 'collapse'):
            wrap.weld_connectivity(points, np.array([[0, 1, 2]]), 1e-7)

    def test_uv_chart_joins_normal_splits_but_not_uv_seams(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                           [1, 0, 0], [1, 1, 0], [0, 1, 0],
                           [0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        uv = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [0, 1],
                       [.2, .2], [.3, .2], [.2, .3]])
        faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        chart = wrap.skin_uv_chart(points, faces, uv, np.array([[.8, .8, .01]]), 1e-7)
        np.testing.assert_array_equal(chart, [0, 1])

    def test_repaint_rejects_atlas_wide_or_nonfinite_rims(self):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'span'):
            wrap.repaint_lids(image, None, [(np.array([[0., 0.], [40., 0.]]), np.array([[0., 1.], [40., 1.]]))])
        with self.assertRaisesRegex(ValueError, 'finite'):
            wrap.repaint_lids(image, None, [(np.array([[0., 0.], [np.nan, 0.]]), np.array([[0., 1.], [1., 1.]]))])

    def test_a_blink_closes_this_eyes_own_lids_without_folding_the_skin(self):
        # an eye twice as tall as wide lids would have it, in a sheet of skin: a rim of 24 points, three rings of skin around it, and a far ring that stays
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rings = [np.column_stack((scale * np.cos(angles), scale * 0.7 * np.sin(angles), np.zeros(24))) for scale in (1.0, 1.3, 1.7, 2.2, 3.0)]
        points = np.vstack(rings)
        faces = []
        for ring in range(len(rings) - 1):
            for i in range(24):
                a, b = ring * 24 + i, ring * 24 + (i + 1) % 24
                faces += [[a, b, b + 24], [a, b + 24, a + 24]]
        faces = np.array(faces)
        loop = np.arange(24)
        held = np.zeros(len(points), bool)
        held[4 * 24:] = True
        move = wrap.closing(points, faces, loop, held)
        closed = points + move
        upper, lower = wrap.rim_arcs(points[loop])
        # the lids meet: each point of the upper rim lies on the lower one, a hair under and in front of it
        from scipy.spatial import cKDTree
        line = closed[np.asarray(lower)]
        dense = np.vstack([np.linspace(line[i], line[i + 1], 20) for i in range(len(line) - 1)])
        gap = cKDTree(dense[:, :2]).query(closed[np.asarray(upper)][:, :2])[0]
        self.assertLess(float(gap.max()), 0.02)
        # the lower lid rose a little to meet it, the corners stayed, and what was held did not move
        self.assertGreater(float(move[np.asarray(lower)][len(lower) // 2, 1]), 0.05)
        np.testing.assert_allclose(move[[upper[0], upper[-1]]], 0, atol=1e-9)
        np.testing.assert_allclose(move[held], 0, atol=1e-12)
        # the skin above stretches and nothing folds: every face still looks the way it did
        before = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])[:, 2]
        after = np.cross(closed[faces[:, 1]] - closed[faces[:, 0]], closed[faces[:, 2]] - closed[faces[:, 0]])[:, 2]
        # (but for the faces that end on the closed line itself, which have no area left to keep)
        on_line = np.isin(faces, loop).sum(axis=1) >= 2
        self.assertTrue((np.sign(after[~on_line]) == np.sign(before[~on_line])).all())

    def test_what_is_drawn_on_the_lid_comes_down_with_it_as_one_piece(self):
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rings = [np.column_stack((scale * np.cos(angles), scale * 0.7 * np.sin(angles), np.zeros(24))) for scale in (1.0, 1.3, 1.7, 2.2, 3.0)]
        points = np.vstack(rings)
        faces = []
        for ring in range(len(rings) - 1):
            for i in range(24):
                a, b = ring * 24 + i, ring * 24 + (i + 1) % 24
                faces += [[a, b, b + 24], [a, b + 24, a + 24]]
        faces = np.array(faces)
        loop = np.arange(24)
        held = np.zeros(len(points), bool)
        held[4 * 24:] = True
        # the ring just over the upper lid's middle carries a lash line
        riding = np.array([24 + i for i in range(24) if points[24 + i, 1] > 0.5])
        move = wrap.closing(points, faces, loop, held, riding)
        middle = int(np.argmax(points[loop, 1]))
        on_rim = move[loop[middle]]
        for vertex in riding:
            if abs(points[vertex, 0]) < 0.3:
                # over the middle of the eye it goes as far as the rim under it: the line keeps its distance from the lid's edge
                np.testing.assert_allclose(move[vertex, 1], on_rim[1], atol=0.06)

    def test_lid_depth_uses_outer_skin_without_moving_image_positions(self):
        points = np.array([[x, y, 1 + .1 * x + .2 * y] for y in range(3) for x in range(3)], float)
        faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
                          [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]])
        rim = np.array([[.5, .5, 0.], [1.5, 1.5, 2.]])
        corrected = wrap.outer_lid_depth(rim, points, faces)
        np.testing.assert_array_equal(corrected[:, :2], rim[:, :2])
        self.assertAlmostEqual(corrected[0, 2], 1.15)
        self.assertEqual(corrected[1, 2], 2.)

    def test_unequal_lip_rims_share_curved_seam_and_keep_corners(self):
        upper_x = np.linspace(-1, 1, 41)
        lower_x = np.linspace(1, -1, 35)[1:-1]
        x = np.r_[upper_x, lower_x]
        y = np.r_[.2 * np.sqrt(np.maximum(0, 1 - upper_x ** 2)),
                  -.15 * np.sqrt(np.maximum(0, 1 - lower_x ** 2))]
        points = np.column_stack((x, y, .05 * x ** 2))
        loop = np.arange(len(points))
        faces = np.array([[0, i, i + 1] for i in range(1, len(points) - 1)])
        sealed = wrap.seal_lips(points, faces, loop)
        np.testing.assert_allclose(sealed[[0, 40]], points[[0, 40]], atol=1e-12)
        upper, lower = wrap.rim_arcs(points)
        up = sealed[upper]
        down = sealed[lower]
        for point in up[1:-1]:
            order = np.argsort(down[:, 0])
            self.assertGreaterEqual(point[1] + 1e-7, np.interp(point[0], down[order, 0], down[order, 1]))


if __name__ == '__main__':
    unittest.main()
