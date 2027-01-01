"""Synthetic palm correspondence, camera rotation and dorsal visibility regressions."""
import sys
import unittest

import numpy as np
from PIL import Image

sys.path[:0] = ['/engine', '/engine/tools/anatomy']
from palm_mapping import PalmMapping, target_landmarks_in_world
from palm_project import paint_side

# 21 points retain wrist, five MCPs and all three joints/tips, in image order.
POINTS = np.array([
    [.3905, .5559], [.4462, .4515], [.5234, .3783], [.5856, .3153], [.6247, .2543],
    [.6679, .4871], [.7755, .4735], [.8418, .4719], [.8992, .4770],
    [.6711, .5553], [.7898, .5673], [.8645, .5798], [.9253, .5939],
    [.6491, .6147], [.7546, .6485], [.8197, .6679], [.8784, .6839],
    [.6091, .6663], [.6758, .7142], [.7206, .7411], [.7673, .7661],
])


class PalmMappingTests(unittest.TestCase):
    def test_target_camera_reconstructs_front_projection(self):
        camera = {'center': [2, 0, 3], 'right': [1, 0, 0], 'up': [0, 0, 1], 'scale': 2}
        world = target_landmarks_in_world(POINTS, camera)
        np.testing.assert_allclose(world[:, 0], 2 + (POINTS[:, 0] - .5) * 2)
        np.testing.assert_allclose(world[:, 2], 3 + (.5 - POINTS[:, 1]) * 2)
        camera['right'] = [0, 0, 1]
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            target_landmarks_in_world(POINTS, camera)

    def test_rotated_camera_reconstructs_the_same_landmarks(self):
        camera = {'center': [2, -1, 3], 'right': [1, 0, 0], 'up': [0, -1, 0], 'scale': 2}
        world = target_landmarks_in_world(POINTS, camera)
        np.testing.assert_allclose(world[:, 0], 2 + (POINTS[:, 0] - .5) * 2)
        np.testing.assert_allclose(world[:, 1], -1 - (.5 - POINTS[:, 1]) * 2)
        np.testing.assert_allclose(world[:, 2], 3)

    def test_21_point_affine_mapping_and_reflection_rejection(self):
        target = POINTS @ np.array([[.8, .3], [-.3, .8]]).T + [.1, .2]
        mapping = PalmMapping(POINTS, target)
        samples = (POINTS[0] + POINTS[5] + POINTS[17])[None] / 3
        result, valid = mapping.project(samples)
        self.assertTrue(valid[0])
        np.testing.assert_allclose(result[0], samples[0] @ np.array([[.8, .3], [-.3, .8]]).T + [.1, .2], atol=1e-8)
        with self.assertRaisesRegex(ValueError, 'reflected'):
            PalmMapping(POINTS, POINTS * [-1, 1])

    def test_folded_cells_and_outside_hull_never_project(self):
        target = POINTS.copy()
        target[[9, 13]] = target[[13, 9]]
        mapping = PalmMapping(POINTS, target)
        self.assertGreater(mapping.folded, 0)
        invalid = np.nonzero(~mapping.valid)[0][0]
        center = POINTS[mapping.triangulation.simplices[invalid]].mean(0)
        _, valid = mapping.project(np.vstack([center, [-2, -2]]))
        self.assertFalse(valid.any())

    def test_front_hand_changes_but_back_uvs_are_unchanged(self):
        vertices = np.array([[0, 0, -1], [1, 0, -1], [1, 0, 0], [0, 0, 0],
                             [0, .1, -1], [1, .1, -1], [1, .1, 0], [0, .1, 0]], dtype=float)
        triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])
        front = np.array([[.05, .1], [.45, .1], [.45, .9], [.05, .9]])
        back = np.array([[.55, .1], [.95, .1], [.95, .9], [.55, .9]])
        uvs = np.array([front[[0, 1, 2]], front[[0, 2, 3]], back[[0, 2, 1]], back[[0, 3, 2]]])
        weights = np.zeros((8, 2), np.float32)
        # MPFB's palm may carry only 20% hand influence; positive membership
        # must not exclude it while the back is still protected by visibility.
        weights[:, 0] = .2
        anchors = np.column_stack((POINTS[:, 0], np.zeros(21), -POINTS[:, 1]))
        atlas = np.full((256, 256, 3), .4, np.float32)
        reference = Image.new('RGBA', (128, 128), (220, 70, 70, 255))
        result, info = paint_side(atlas, vertices, triangles, uvs, weights, anchors, anchors, POINTS, reference, 0)
        self.assertGreater(info['paintedTexels'], 0)
        self.assertGreater(float(np.abs(result[:, :128] - atlas[:, :128]).sum()), 1)
        np.testing.assert_array_equal(result[:, 128:], atlas[:, 128:])

        # Rotate the same palm/dorsum 90 degrees; the registered palm camera
        # must paint exactly the same UV texels and leave dorsal nails intact.
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
        camera = {'center': [0, 0, 0], 'right': [1, 0, 0], 'up': [0, -1, 0], 'scale': 1}
        rotated, rotated_info = paint_side(atlas, vertices @ rotation.T, triangles, uvs, weights,
                                           anchors @ rotation.T, anchors @ rotation.T, POINTS, reference, 0,
                                           camera=camera)
        self.assertEqual(rotated_info['paintedTexels'], info['paintedTexels'])
        np.testing.assert_allclose(rotated, result, atol=1e-6)
        np.testing.assert_array_equal(rotated[:, 128:], atlas[:, 128:])


if __name__ == '__main__':
    unittest.main()
