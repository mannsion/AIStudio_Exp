"""The final PBR detail pass retains AO and bounded, normalized tangent maps."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common'))
from surface_detail import compose


class SurfaceDetailTests(unittest.TestCase):
    def test_skin_floor_applies_to_effective_roughness(self):
        shape = (32, 32, 3)
        normal = np.broadcast_to(np.array([.5, .5, 1], np.float32), shape).copy()
        orm = np.broadcast_to(np.array([1, .5, 0], np.float32), shape).copy()
        flat = np.full(shape, .5, np.float32)
        skin = np.ones(shape[:2], np.float32)
        _, detailed, _, _ = compose(normal, orm, normal, flat, flat, skin=skin)
        np.testing.assert_allclose(detailed[..., 1], .55)

    def test_preserves_occlusion_and_material_response(self):
        size = 128
        y, x = np.mgrid[:size, :size]
        base = np.zeros((size, size, 3), np.float32)
        base[..., :2], base[..., 2] = .5, 1
        base[:, 3 * size // 4:, 0] = .55
        base[:, 3 * size // 4:, 2] = .5 + .5 * np.sqrt(.99)
        orm = np.zeros_like(base)
        orm[..., 0] = x / (size - 1)
        orm[..., 1] = .6
        orm[..., 2] = .8
        normal = base.copy()
        normal[..., 0] = .5 + .2 * np.sin(x * np.pi / 4)
        normal[..., 1] = .5 + .2 * np.cos(y * np.pi / 4)
        rough = np.repeat((.5 + .2 * np.sin(x * np.pi / 4))[..., None], 3, axis=2).astype(np.float32)
        height = np.repeat((.5 + .2 * np.cos(y * np.pi / 4))[..., None], 3, axis=2).astype(np.float32)
        cloth = np.zeros((size, size), np.float32)
        cloth[:, size // 2:3 * size // 4] = 1
        skin = np.zeros_like(cloth)
        skin[:, :size // 2] = 1
        unknown = 1 - cloth - skin
        result, out, displacement, metrics = compose(base, orm, normal, rough, height, skin=skin, cloth=cloth, unknown=unknown)
        np.testing.assert_array_equal(out[..., 0], orm[..., 0])
        self.assertTrue(np.all(out[..., 2] == 0))
        self.assertGreaterEqual(float(out[:, :size // 2, 1].min()), .55)
        self.assertGreaterEqual(float(out[:, size // 2:3 * size // 4, 1].min()), .75)
        self.assertGreater(metrics['normalXYRms'], .001)
        self.assertGreater(metrics['knownNormalDeltaRms'], .001)
        self.assertLess(float(np.sum((normal[:, :size // 2, 1] - .5) * (result[:, :size // 2, 1] - .5))), 0)
        self.assertGreater(metrics['heightDetailRms'], .001)
        self.assertLess(metrics['normalLengthMaxError'], 1e-5)
        vector = result * 2 - 1
        self.assertLess(float(np.max(np.abs(np.linalg.norm(vector, axis=2) - 1))), 1e-5)
        self.assertGreater(float(np.std(vector[:, :size // 2, 0])), float(np.std(vector[:, size // 2:3 * size // 4, 0])))
        self.assertTrue(np.isfinite(displacement).all())
        self.assertEqual(metrics['clothMask'], 'provided')
        np.testing.assert_array_equal(out[:, 3 * size // 4:, 1], orm[:, 3 * size // 4:, 1])
        np.testing.assert_array_equal(result[:, 3 * size // 4:], base[:, 3 * size // 4:])
        np.testing.assert_allclose(displacement[:, 3 * size // 4:], .5)
        self.assertAlmostEqual(metrics['unclassifiedShare'], .25)


    def test_flat_predictions_stay_flat_and_report_unknown_mask(self):
        shape = (64, 64, 3)
        base = np.broadcast_to(np.array([.5, .5, 1], np.float32), shape).copy()
        orm = np.broadcast_to(np.array([.7, .7, 0], np.float32), shape).copy()
        flat = np.full(shape, .5, np.float32)
        normal, out, height, metrics = compose(base, orm, base, flat, flat)
        np.testing.assert_allclose(normal, base)
        np.testing.assert_allclose(out, orm)
        np.testing.assert_allclose(height, .5)
        self.assertLess(metrics['normalXYRms'], 1e-6)
        self.assertEqual(metrics['clothMask'], 'unavailable')

    def test_mismatched_mask_or_nonfinite_input_is_rejected(self):
        shape = (32, 32, 3)
        base = np.broadcast_to(np.array([.5, .5, 1], np.float32), shape).copy()
        orm = np.ones(shape, np.float32)
        with self.assertRaises(ValueError):
            compose(base, orm, base, orm, orm, cloth=np.zeros((3, 3)))
        base[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            compose(base, orm, orm, orm, orm)


if __name__ == '__main__':
    unittest.main()
