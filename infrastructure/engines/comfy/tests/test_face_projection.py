import importlib.util
import sys
import unittest
import tempfile
import types
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

engines = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(engines / 'common'))
spec = importlib.util.spec_from_file_location('comfy_engine', engines / 'comfy' / 'run.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FrontDepthTests(unittest.TestCase):
    def test_rear_surface_is_hidden_and_unrelated_vertices_do_not_change_projection(self):
        points = np.array([
            [0, 0, 1], [1, 0, 1], [0, 1, 1],
            [0, 0, 0], [1, 0, 0], [0, 1, 0],
            [100, 100, 0],
        ], dtype=float)
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        samples = np.array([[.25, .25, 1], [.25, .25, 0], [.9, .9, 0]])
        np.testing.assert_array_equal(module._front_depth(points, triangles, samples, 1, 128), [True, False, False])

    def test_visible_surface_with_small_raster_depth_difference_is_kept(self):
        points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
        samples = np.array([[.25, .25, .998]])
        self.assertTrue(module._front_depth(points, np.array([[0, 1, 2]]), samples, 1, 128)[0])


class ComfyLogTests(unittest.TestCase):
    def test_multiple_sessions_preserve_existing_engine_log(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'log.txt'
            path.write_text('prior engine diagnostic\n')
            def spawn(*_args, stdout, **_kwargs):
                stdout.write('comfy output\n')
                process = unittest.mock.Mock()
                process.poll.return_value = None
                return process
            with patch.object(module, 'OUT', folder), patch.object(module.subprocess, 'Popen', side_effect=spawn), \
                 patch.object(module.urllib.request, 'urlopen'), patch.object(module, 'say'), patch.object(module, 'log'):
                module.Comfy().__enter__()
                module.Comfy().__enter__()
            text = path.read_text()
            self.assertIn('prior engine diagnostic', text)
            self.assertEqual(text.count('Starting ComfyUI session'), 2)
            self.assertEqual(text.count('comfy output'), 2)


class PortraitOvalTests(unittest.TestCase):
    def test_oval_only_excludes_scalp_neck_and_hidden_surface(self):
        oval = np.array([1., .5, 0., 0., 1.])
        front = np.ones(5)
        visible = np.array([1., 1., 1., 1., 0.])
        np.testing.assert_allclose(module._portrait_weight(oval, front, visible, True), [1., .5, 0., 0., 0.])
        np.testing.assert_allclose(module._portrait_weight(oval, front, visible, False), [1., 1., 1., 1., 0.])

    def test_oval_projection_does_not_grow_into_scalp_or_neck(self):
        with tempfile.TemporaryDirectory() as folder:
            portrait = Path(folder) / 'portrait.png'
            Image.new('RGB', (64, 64), (190, 100, 80)).save(portrait)
            vertices = np.array([[-1., 0., 1.], [1., 0., 1.], [-1., 1., 1.], [1., 1., 1.]])
            triangles = np.array([[0, 1, 2], [1, 3, 2]])
            mesh = types.SimpleNamespace(vertices=vertices, faces=triangles, visual=types.SimpleNamespace(uv=np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)))
            fmap = types.SimpleNamespace(region=lambda x, y, feather: (x < 0).astype(float), face_region=lambda x, y, feather: (x < 0).astype(float), to_portrait=lambda x, y: ((x + 1) * 20 + 10, (1 - y) * 20 + 10))
            base = np.full((64, 64, 3), .4, dtype=np.float32)
            solid = np.ones((64, 64), dtype=bool)
            normals = np.tile([0., 0., 1.], (4, 1))
            with patch.object(module, '_welded_normals', return_value=normals), patch.object(module, 'solid_of', return_value=(None, solid)), patch.object(module, '_front_depth', side_effect=lambda points, faces, positions, height: np.ones(len(positions))):
                result, _, _ = module._project_face(mesh, np.array([0, 1]), fmap, str(portrait), base, 64, 64, 1, oval_only=True)
            np.testing.assert_array_equal(result[:, 40:], base[:, 40:])


class ViewMatteTests(unittest.TestCase):
    def test_ten_views_keep_cardinal_names_and_append_other_views(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            input_dir, output_dir = root / 'in', root / 'out'
            input_dir.mkdir()
            output_dir.mkdir()
            labels = ('front', 'left', 'back', 'right', 'frontLeft', 'backLeft', 'backRight', 'frontRight', 'frontLeftHigh', 'frontRightHigh')
            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[5:59, 20:44] = 255
            for label in labels:
                Image.fromarray(mask).save(input_dir / f'guide_{label}.png')
                Image.new('RGB', (64, 64), 'gray').save(input_dir / f'{label}.png')
            Image.fromarray(mask).save(input_dir / 'front_alpha.png')
            ndimage = types.SimpleNamespace(binary_dilation=lambda values, iterations: values, gaussian_filter=lambda values, sigma: values)
            scipy = types.ModuleType('scipy')
            scipy.ndimage = ndimage
            captured = []
            with patch.object(module, 'IN', str(input_dir)), patch.object(module, 'OUT', str(output_dir)), \
                 patch.dict(sys.modules, {'scipy': scipy}), patch.object(module, 'Comfy') as comfy, \
                 patch.object(module, '_fine_alpha', return_value=mask.astype(np.float32) / 255), \
                 patch.object(module, '_small_view', side_effect=lambda picture, alpha, size: picture.convert('RGBA').resize((size, size))), \
                 patch.object(module, 'result', side_effect=captured.append), patch.object(module, 'say'):
                comfy.return_value.__enter__.return_value = object()
                module.view_matte({'diagonals': True, 'size': 64})
            files = captured[0]['files']
            self.assertEqual([role for role in files if role in labels], list(labels))
            for label in labels:
                role = f'reference{label[0].upper()}{label[1:]}'
                self.assertTrue((output_dir / files[role]).exists())
                with Image.open(output_dir / files[role]) as reference:
                    self.assertEqual(reference.size, (2048, 2048))
                    self.assertEqual(reference.mode, 'RGBA')
            self.assertEqual(files['left'], 'views/view01_azim090.png')
            self.assertEqual(files['frontLeft'], 'views/view04_azim045.png')
            self.assertEqual(files['frontRight'], 'views/view07_azim315.png')
            self.assertEqual(files['frontLeftHigh'], 'views/view08_azim045_elev020.png')
            self.assertEqual(files['frontRightHigh'], 'views/view09_azim315_elev020.png')
            self.assertTrue(all((output_dir / files[label]).exists() for label in labels))
            with Image.open(output_dir / files['sheet']) as sheet:
                self.assertEqual(sheet.size, (128, 96))


class PbrDiagnosticsTests(unittest.TestCase):
    def test_normal_and_roughness_measurements_and_invalid_maps(self):
        normal = np.tile(np.array([.5, .5, 1], dtype=np.float32), (4, 4, 1))
        orm = np.tile(np.array([1, .8, 0], dtype=np.float32), (4, 4, 1))
        measured = module._pbr_diagnostics(normal, orm)
        self.assertEqual(measured['normalLengthOutlierShare'], 0)
        self.assertAlmostEqual(measured['roughnessMean'], .8, places=5)
        self.assertEqual(measured['scope'], 'entire atlas including unused UV space')
        normal[0, 0] = np.nan
        with self.assertRaises(ValueError):
            module._pbr_diagnostics(normal, orm)
        with self.assertRaises(ValueError):
            module._pbr_diagnostics(np.zeros((2, 2, 3)), orm)


if __name__ == '__main__':
    unittest.main()
