import unittest
import numpy as np
from unittest.mock import patch
from image_to_3dlab import photo_paint as pp
from projection.seam_projection import island_gutter, paint, surface_graph, surface_confidence, surface_palette_offset


class SurfaceSeamTests(unittest.TestCase):
    def test_feather_is_bounded_by_measured_visibility_across_uv_seam(self):
        # Vertices 0 and 3 occupy the same physical point on two UV islands.
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [-1, 0, 0], [0, -1, 0]], dtype=float)
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        corners, graph = surface_graph(positions, faces)
        self.assertEqual(corners[0, 0], corners[1, 0])
        owners = np.array([0, 1])
        bary = np.array([[1, 0, 0], [1, 0, 0]], dtype=float)
        measured = np.array([1.0, 0.0])
        result = surface_confidence(corners, graph, owners, bary, measured)
        self.assertGreaterEqual(result[0], 0)
        self.assertLessEqual(result[0], measured[0])
        self.assertEqual(result[1], 0)

    def test_gutter_does_not_cross_or_choose_between_uv_islands(self):
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        owner = np.full((3, 7), -1, dtype=int)
        owner[1, 1] = 0
        owner[1, 5] = 1
        image = np.zeros((3, 7, 3), dtype=np.uint8)
        image[1, 1] = [200, 0, 0]
        image[1, 5] = [0, 0, 200]
        weight = (owner >= 0).astype(float)
        painted, result_weight = island_gutter(image, weight, owner, faces, 3)
        self.assertTrue(np.array_equal(painted[1, 2], [200, 0, 0]))
        self.assertTrue(np.array_equal(painted[1, 4], [0, 0, 200]))
        self.assertTrue(np.array_equal(painted[1, 3], [0, 0, 0]))
        self.assertEqual(result_weight[1, 3], 0)

    def test_palette_correction_never_changes_cloth_or_unknown(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        corners, graph = surface_graph(positions, faces)
        owners = np.array([0] * 600 + [1] * 600)
        bary = np.tile(np.array([[.3, .3, .4]]), (len(owners), 1))
        own = np.full((len(owners), 3), 150.0)
        photo = own + 15
        photo[600:] = 10  # dark cloth must not contribute to the skin fit
        skin = np.array([True] * 600 + [False] * 600)
        offsets = surface_palette_offset(corners, graph, owners, bary, own, photo, np.ones(len(owners)), skin)
        self.assertTrue(np.isfinite(offsets).all())
        self.assertTrue(np.all(offsets[600:] == 0))
        self.assertLessEqual(float(np.abs(offsets).max()), 20)

    def test_unknown_and_unseen_texels_retain_base_colour(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        faces = np.array([[0, 1, 2]])
        uv = np.array([[.1, .1], [.9, .1], [.1, .9]])
        base = np.full((64, 64, 3), 100, dtype=np.uint8)
        image = np.full((64, 64, 4), 255, dtype=np.uint8)
        view = pp.View(image, np.eye(4), .35, 'front')
        unknown = np.zeros((64, 64), dtype=bool)
        unknown[:, :32] = True
        masks = {'unknown': unknown, 'skin': ~unknown}
        def visible(points, normals, view, view_positions, faces, settings=None, outward=None):
            return np.ones(len(points)), np.full((len(points), 3), 180.0)
        with patch.object(pp, 'view_weights', side_effect=visible):
            result, weight, report = paint(pp, base, positions, uv, faces, [view], pp.Settings(gutter_px=0), {'front': 1.0}, masks)
        self.assertGreater(report['unknownPreservedTexels'], 0)
        self.assertTrue(np.all(result[10:20, 10:20] == 100))
        self.assertTrue(np.all(weight[10:20, 10:20] == 0))
        self.assertTrue(np.any(result[10:20, 35:40] != 100))


if __name__ == '__main__':
    unittest.main()
