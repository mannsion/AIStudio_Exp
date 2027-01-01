import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbit_cameras import CV_TO_PIXAL, convert


def camera(center, target):
    forward = np.asarray(target, float) - center
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    result = np.eye(4)
    result[:3, :3] = np.stack((right, down, forward), axis=1)
    result[:3, 3] = center
    return result


class OrbitCameraTests(unittest.TestCase):
    def views(self):
        target = np.array([0., 0., 2.])
        centers = [np.array([0., 0., 0.]), np.array([2., 0., 2.]), np.array([-2., 0., 2.]), np.array([0., 0., 4.])]
        return [{'frame': i, 'selected': True, 'headDisagreementDegrees': 0, 'file_path': f'{i}.png',
                 'cameraToWorld': camera(center, target).tolist(),
                 'intrinsics': [[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]], 'bbox': [25., 25., 75., 75.]} for i, center in enumerate(centers)]

    def test_basis_and_relative_projection(self):
        views = self.views()
        manifest, info = convert(views, 100, 100)
        np.testing.assert_allclose(info['target'], [0, 0, 2], atol=1e-10)
        self.assertAlmostEqual(info['frontDistance'], 2)
        matrices = [np.asarray(frame['transform_matrix']) for frame in manifest['frames']]
        for index, matrix in enumerate(matrices):
            self.assertAlmostEqual(np.linalg.det(matrix[:3, :3]), 1)
            expected = np.linalg.inv(np.asarray(views[0]['cameraToWorld']) @ CV_TO_PIXAL) @ (np.asarray(views[index]['cameraToWorld']) @ CV_TO_PIXAL)
            np.testing.assert_allclose(np.linalg.inv(matrices[0]) @ matrix, expected, atol=1e-10)
        self.assertFalse(info['geometryConsistencyVerified'])
        source_point = np.array([0.1, 0.15, 2.05, 1.0])
        target = np.asarray(info['target'])
        normalized_point = source_point.copy()
        normalized_point[:3] = (normalized_point[:3] - target) * info['scale']
        for view, matrix in zip(views, matrices):
            cv = np.linalg.inv(np.asarray(view['cameraToWorld'])) @ source_point
            pixal = np.linalg.inv(matrix) @ normalized_point
            source_pixel = [50 + 100 * cv[0] / cv[2], 50 + 100 * cv[1] / cv[2]]
            pixal_pixel = [50 + 100 * pixal[0] / -pixal[2], 50 - 100 * pixal[1] / -pixal[2]]
            np.testing.assert_allclose(pixal_pixel, source_pixel, atol=1e-10)

    def test_rejects_bad_camera_and_excludes_outlier(self):
        views = self.views()
        views[-1]['headDisagreementDegrees'] = 44
        manifest, info = convert(views, 100, 100)
        self.assertEqual(info['frameIds'], [0, 1, 2])
        views[0]['intrinsics'][0][0] = -1
        with self.assertRaises(ValueError):
            convert(views, 100, 100)

    def test_rejects_off_center_intrinsics(self):
        views = self.views()
        views[1]['intrinsics'][0][2] = 55
        with self.assertRaises(ValueError):
            convert(views, 100, 100)

    def test_requires_square_frames(self):
        with self.assertRaises(ValueError):
            convert(self.views(), 100, 80)


if __name__ == '__main__':
    unittest.main()
