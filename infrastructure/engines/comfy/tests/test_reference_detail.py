"""CPU-only reference-detail wiring with PBRify outputs replaced by synthetic maps."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


class ReferenceDetailTests(unittest.TestCase):
    def test_mask_resize_models_and_saved_maps(self):
        root = Path(__file__).resolve().parents[2]
        import sys
        sys.path.insert(0, str(root / 'common'))
        spec = importlib.util.spec_from_file_location('comfy_detail_test', root / 'comfy' / 'run.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            input_dir, output_dir = Path(folder) / 'in', Path(folder) / 'out'
            input_dir.mkdir()
            output_dir.mkdir()
            n = 64
            albedo = np.full((n, n, 3), 128, np.uint8)
            normal = np.empty_like(albedo)
            normal[:] = (128, 128, 255)
            orm = np.empty_like(albedo)
            orm[..., 0] = np.arange(n, dtype=np.uint8)[None, :] * 3
            orm[..., 1], orm[..., 2] = 150, 0
            for name, values in (('albedo', albedo), ('normal', normal), ('orm', orm)):
                Image.fromarray(values).save(input_dir / f'{name}.png')
            masks = {'skinMask': np.zeros((8, 8), np.uint8), 'clothMask': np.zeros((8, 8), np.uint8), 'garmentUnknown': np.zeros((8, 8), np.uint8)}
            masks['skinMask'][:, :4] = 255
            masks['clothMask'][:, 4:6] = 255
            masks['garmentUnknown'][:, 6:] = 255
            for name, values in masks.items():
                Image.fromarray(values).save(input_dir / f'{name}.png')
            grid = np.indices((n, n)).sum(axis=0) % 2
            predicted = normal.copy()
            predicted[..., 0] = np.where(grid, 160, 96)
            predicted[..., 1] = np.where(grid, 96, 160)
            predictions = {}
            for prefix in ('detail-normal', 'detail-height', 'detail-roughness'):
                path = input_dir / f'{prefix}.png'
                Image.fromarray(predicted).save(path)
                predictions[prefix] = str(path)
            class FakeComfy:
                def __enter__(self): return self
                def __exit__(self, *args): return False
            calls, result = [], []
            def fake_pbrify(_comfy, image, model, prefix):
                calls.append((image, model, prefix))
                return predictions[prefix]
            with patch.object(module, 'IN', str(input_dir)), patch.object(module, 'OUT', str(output_dir)), \
                 patch.object(module, 'Comfy', FakeComfy), patch.object(module, '_pbrify', side_effect=fake_pbrify), \
                 patch.object(module, 'result', side_effect=result.append):
                module.reference_detail({})
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(item[0] == 'albedo.png' and item[1].startswith('1x-PBRify_') for item in calls))
            self.assertEqual(set(result[0]['files']), {'normal', 'orm', 'height'})
            final_orm = np.asarray(Image.open(output_dir / 'maps/orm.png'))
            final_normal = np.asarray(Image.open(output_dir / 'maps/normal.png'))
            np.testing.assert_array_equal(final_orm[..., 0], orm[..., 0])
            np.testing.assert_array_equal(final_normal[:, 48:], normal[:, 48:])
            self.assertGreater(result[0]['metrics']['detailDiagnostics']['knownNormalXYRms'], .001)
            self.assertAlmostEqual(result[0]['metrics']['detailDiagnostics']['unclassifiedShare'], .25)


if __name__ == '__main__':
    unittest.main()
