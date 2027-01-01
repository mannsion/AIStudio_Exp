import unittest

import numpy as np

from appearance.portrait import project_portrait


class PortraitProjectionTests(unittest.TestCase):
    def setUp(self):
        self.atlas = np.full((128, 128, 3), 80, dtype=np.uint8)
        self.portrait = np.zeros((64, 64, 3), dtype=np.uint8)
        self.portrait[:, :, 0] = 200
        self.positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
        self.uv = np.array([[.25, .25], [.33, .25], [.25, .33], [.33, .33]])
        self.faces = np.array([[0, 1, 2], [1, 3, 2]])
        self.landmarks = self.positions[:, :2]
        self.image_landmarks = np.column_stack((self.landmarks[:, 0], 1 - self.landmarks[:, 1]))

    def test_projection_changes_only_graft_region(self):
        out, metrics = project_portrait(self.atlas, self.portrait, self.positions, self.uv, self.faces,
                                        self.landmarks, self.image_landmarks)
        self.assertGreater(metrics['paintedPixels'], 0)
        self.assertGreater(out[37, 37, 0], self.atlas[37, 37, 0])
        self.assertTrue(np.array_equal(out[:25], self.atlas[:25]))
        self.assertTrue(np.array_equal(out[:, 48:], self.atlas[:, 48:]))
        self.assertTrue(np.array_equal(self.atlas, np.full_like(self.atlas, 80)))

    def test_reflected_landmarks_do_not_paint(self):
        reflected = self.image_landmarks.copy()
        reflected[:, 0] = 1 - reflected[:, 0]
        with self.assertRaisesRegex(ValueError, 'non-folded'):
            project_portrait(self.atlas, self.portrait, self.positions, self.uv, self.faces,
                             self.landmarks, reflected)

    def test_back_facing_triangles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'front-facing'):
            project_portrait(self.atlas, self.portrait, self.positions, self.uv, self.faces[:, ::-1],
                             self.landmarks, self.image_landmarks)


if __name__ == '__main__':
    unittest.main()
