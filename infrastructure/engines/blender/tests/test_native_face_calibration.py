"""Native Face must consume a complete embedded fit calibration."""
import json
import sys
import unittest

import bpy
import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.face.calibration import native_calibration


class NativeFaceCalibrationTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        self.body = bpy.context.object

    def test_absent_metadata_uses_legacy_fallback(self):
        self.assertIsNone(native_calibration(self.body))

    def test_embedded_data_is_authoritative(self):
        points = self.body.data.attributes.new('native_pre_face', 'FLOAT_VECTOR', 'POINT')
        coordinates = np.arange(len(points.data) * 3, dtype=np.float32).reshape(-1, 3)
        points.data.foreach_set('vector', coordinates.ravel())
        self.body['native_alignment_scale'] = .626
        self.body['native_fit_metadata'] = json.dumps({'version': 1, 'macro': {'gender': 0.0},
            'fitHeight': 1.0, 'neckBase': .7, 'faceLandmarks': {'used': True}})
        result = native_calibration(self.body)
        np.testing.assert_array_equal(result['aligned'], coordinates)
        self.assertAlmostEqual(result['scale'], .626)
        self.assertEqual(result['macro'], {'gender': 0.0})

    def test_partial_metadata_is_rejected(self):
        self.body['native_alignment_scale'] = .6
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            native_calibration(self.body)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
