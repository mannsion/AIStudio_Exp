import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from garment import clean_material_boundaries, estimate_masks, propagate_surface, segment_dark_underwear


def reference():
    image = np.zeros((128, 128, 4), dtype=np.uint8)
    image[4:124, 40:88] = [210, 170, 145, 255]
    image[25:40, 40:88, :3] = [30, 30, 32]
    image[60:75, 40:88, :3] = [34, 33, 35]
    return image


class GarmentTests(unittest.TestCase):
    def test_reference_segmentation_finds_both_dark_regions(self):
        image = reference()
        labels, metrics = segment_dark_underwear(image)
        self.assertEqual(labels[30, 64, 0], 255)
        self.assertEqual(labels[68, 64, 0], 255)
        self.assertEqual(labels[50, 64, 0], 0)
        self.assertEqual(labels[50, 64, 1], 255)
        self.assertGreater(metrics['separation'], 35)
        self.assertEqual(labels[0, 0, 1], 0)

    def test_unseparated_color_is_not_claimed_as_cloth(self):
        image = reference()
        image[25:40, 40:88, :3] = [200, 170, 150]
        image[60:75, 40:88, :3] = [200, 170, 150]
        with self.assertRaises(ValueError):
            segment_dark_underwear(image)

    def test_conflicting_views_remain_unknown(self):
        class PP:
            View = staticmethod(lambda image, cam_to_world, fov_x, name: SimpleNamespace(image=image, cam_to_world=cam_to_world, fov_x=fov_x, name=name))
            @staticmethod
            def rasterize(*_):
                return np.zeros((2, 2), dtype=int), np.full((2, 2, 3), 1 / 3)
            @staticmethod
            def vertex_normals(positions, _faces):
                return np.tile([0., 0., 1.], (len(positions), 1))
            @staticmethod
            def outward_sign(*_):
                return 1
            @staticmethod
            def view_weights(points, _directions, view, *_):
                value = 255 if view.name == 'cloth' else 0
                return np.ones(len(points)), np.tile([value, 255, 0], (len(points), 1))
        views = [PP.View(reference(), np.eye(4), .3, name) for name in ('cloth', 'skin')]
        positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        result = estimate_masks(PP, positions, np.array([[0., 0.], [1., 0.], [0., 1.]]), np.array([[0, 1, 2]]), views, SimpleNamespace(), size=2)
        self.assertTrue(result['unknown'].all())
        self.assertFalse(result['cloth'].any())
        self.assertFalse(result['skin'].any())
        self.assertEqual(result['metrics']['conflictingTexels'], 4)
        weighted = estimate_masks(PP, positions, np.array([[0., 0.], [1., 0.], [0., 1.]]), np.array([[0, 1, 2]]), views, SimpleNamespace(), size=2, reliabilities=[1., .01])
        self.assertTrue(weighted['cloth'].all())
        unusable = reference()
        unusable[25:40, 40:88, :3] = [200, 170, 150]
        unusable[60:75, 40:88, :3] = [200, 170, 150]
        partly = estimate_masks(PP, positions, np.zeros((3, 2)), np.array([[0, 1, 2]]), [views[0], PP.View(unusable, np.eye(4), .3, 'invalid')], SimpleNamespace(), size=2)
        self.assertTrue(partly['cloth'].all())
        self.assertIn('skipped', partly['metrics']['views'][1])
        with self.assertRaises(ValueError):
            estimate_masks(PP, positions, np.zeros((3, 2)), np.array([[0, 1, 2]]), views, SimpleNamespace(), size=2, reliabilities=[1.])

    def test_boundary_repair_uses_same_island_and_leaves_unknown_unchanged(self):
        painted = np.full((8, 8, 3), 180, dtype=np.uint8)
        painted[:4, :4] = [20, 20, 20]
        painted[:4, 4:] = [45, 45, 45]
        cloth = np.zeros((8, 8), dtype=bool)
        cloth[:4] = True
        skin = ~cloth
        unknown = np.zeros((8, 8), dtype=bool)
        unknown[3, 0] = True
        cloth[3, 0] = False
        painted[3, 0] = [240, 5, 5]
        painted[3, 1] = [200, 170, 140]
        painted[3, 6] = [200, 170, 140]
        painted[4, 1] = [20, 20, 20]
        owner = np.zeros((8, 8), dtype=int)
        owner[:, 4:] = 1
        masks = {'cloth': cloth, 'skin': skin, 'unknown': unknown, 'owner': owner}
        result, metrics = clean_material_boundaries(painted, masks, np.array([[0, 1, 2], [3, 4, 5]]))
        np.testing.assert_array_equal(result[3, 1], [20, 20, 20])
        np.testing.assert_array_equal(result[3, 6], [45, 45, 45])
        np.testing.assert_array_equal(result[4, 1], [180, 180, 180])
        np.testing.assert_array_equal(result[3, 0], [240, 5, 5])
        self.assertEqual(metrics['changedCloth'], 2)
        self.assertEqual(metrics['changedSkin'], 1)

    def test_real_projection_reconstructs_separate_uv_classes(self):
        try:
            from image_to_3dlab import photo_paint as pp
        except ImportError:
            self.skipTest('Pixel Match projection dependency is not installed')
        image = np.zeros((128, 128, 4), dtype=np.uint8)
        image[4:124, 4:124] = [210, 170, 145, 255]
        image[25:40, 35:93, :3] = [30, 30, 32]
        image[60:75, 35:93, :3] = [34, 33, 35]
        camera = np.eye(4)
        camera[2, 3] = 3
        view = pp.View(image, camera, np.deg2rad(20), 'synthetic')
        points = np.array([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
        uvs = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        settings = pp.Settings(edge_px=2, cutout_edge=0, inner_edge=0)
        result = estimate_masks(pp, points, uvs, faces, [view], settings, size=64)
        self.assertGreater(result['cloth'].sum(), 0)
        self.assertGreater(result['skin'].sum(), 0)
        self.assertFalse((result['cloth'] & result['skin']).any())
        self.assertFalse((result['unknown'] & (result['cloth'] | result['skin'])).any())

    def test_unseen_label_propagates_across_welded_uv_seam(self):
        positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
        faces = np.array([[0, 1, 2], [3, 5, 4]])
        corners = faces.copy()
        cloth, skin = propagate_surface(positions, faces, corners, np.full((2, 3), 1 / 3), np.array([1., 0.]), np.zeros(2), np.array([False, True]))
        self.assertTrue(cloth[1])
        self.assertFalse(skin.any())


if __name__ == '__main__':
    unittest.main()
