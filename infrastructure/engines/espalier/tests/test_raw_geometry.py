import importlib.util
import sys
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

engines = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(engines / 'common'))
spec = importlib.util.spec_from_file_location('espalier_engine', engines / 'espalier' / 'run.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RawGeometryTransformTests(unittest.TestCase):
    def test_pixal_rotation_then_front_turn_matches_working_mesh(self):
        rotation = [[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
        points = np.array([[1., 2., 3., 1.], [-2., 5., -7., 1.]])
        gltf_basis = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])
        expected = (gltf_basis @ np.diag([-1., 1., -1., 1.]) @ np.asarray(rotation) @ points.T).T
        actual = (module._raw_transform(rotation, True) @ points.T).T
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual[0], [1., 2., 3., 1.])

    def test_trellis_with_no_rotation_keeps_coordinates(self):
        np.testing.assert_array_equal(module._raw_transform(None, False), np.eye(4))


class ViewManifestTests(unittest.TestCase):
    def test_ten_cameras_preserve_front_and_point_toward_origin(self):
        from view_cameras import DISTANCE, VIEWS, camera_transform
        self.assertEqual(len(VIEWS), 10)
        self.assertEqual([row[2] for row in VIEWS], [0, 90, 180, 270, 45, 135, 225, 315, 45, 315])
        for _, _, angle, elevation in VIEWS:
            matrix = np.asarray(camera_transform(angle, elevation))
            camera_point = np.linalg.inv(matrix) @ np.array([0., 0., 0., 1.])
            np.testing.assert_allclose(camera_point, [0., 0., -DISTANCE, 1.], atol=1e-8)
            np.testing.assert_allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(camera_transform(0), [[1, 0, 0, 0], [0, 0, -1, -DISTANCE], [0, 1, 0, 0], [0, 0, 0, 1]])

    def test_legacy_four_eight_and_ten_views_have_correct_frames(self):
        from view_cameras import VIEWS
        with tempfile.TemporaryDirectory() as folder:
            for _, name, _, _ in VIEWS[:4]:
                (Path(folder) / name).touch()
            module.transforms(folder)
            self.assertEqual(len(json.loads((Path(folder) / 'transforms.json').read_text())['frames']), 4)
            (Path(folder) / VIEWS[4][1]).touch()
            with self.assertRaises(ValueError):
                module.transforms(folder)
            for _, name, _, _ in VIEWS[5:8]:
                (Path(folder) / name).touch()
            module.transforms(folder)
            frames = json.loads((Path(folder) / 'transforms.json').read_text())['frames']
            self.assertEqual([frame['file_path'] for frame in frames], [row[1] for row in VIEWS[:8]])
            (Path(folder) / VIEWS[8][1]).touch()
            with self.assertRaises(ValueError):
                module.transforms(folder)
            (Path(folder) / VIEWS[9][1]).touch()
            module.transforms(folder)
            frames = json.loads((Path(folder) / 'transforms.json').read_text())['frames']
            self.assertEqual([frame['file_path'] for frame in frames], [row[1] for row in VIEWS])
            self.assertEqual(len({frame['name'] for frame in frames}), 10)


class GuideCameraTests(unittest.TestCase):
    def test_target_cameras_preserve_elevation_and_framing(self):
        from PIL import Image
        from view_cameras import FOV, camera_transform
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            selected = list(range(0, 64, 2))
            guide = {'camera_angle_x': FOV, 'mesh_scale': 1., 'frames': [
                {'frame': i, 'transform_matrix': camera_transform(i * 5, 10 * np.sin(np.radians(i * 5)) ** 2)} for i in range(73)]}
            (root / 'guide-cameras.json').write_text(json.dumps(guide))
            (root / 'selected.json').write_text(json.dumps(selected))
            (root / 'source-size.json').write_text(json.dumps([768, 768]))
            for index in selected:
                Image.new('RGBA', (768, 768), (30, 60, 90, 255)).save(root / f'frame{index:03d}.png')
            metrics = module.guide_transforms(folder)
            result = json.loads((root / 'transforms.json').read_text())
            self.assertEqual(metrics['views'], 32)
            self.assertFalse(metrics['geometryConsistencyVerified'])
            self.assertEqual(metrics['cameraSource'], 'conditioning-target-not-measured')
            self.assertEqual(result['camera_angle_x'], FOV)
            self.assertEqual(result['frames'][9]['transform_matrix'], guide['frames'][18]['transform_matrix'])
            (root / 'source-size.json').write_text(json.dumps([1024, 1024]))
            with self.assertRaises(ValueError):
                module.guide_transforms(folder)
            for index in selected:
                Image.new('RGBA', (1024, 1024), (30, 60, 90, 255)).save(root / f'frame{index:03d}.png')
            self.assertEqual(module.guide_transforms(folder)['sourceSize'], [1024, 1024])
            self.assertEqual(json.loads((root / 'transforms.json').read_text())['camera_angle_x'], FOV)
            (root / 'selected.json').write_text(json.dumps([0, 2, 2]))
            with self.assertRaises(ValueError):
                module.guide_transforms(folder)


if __name__ == '__main__':
    unittest.main()
