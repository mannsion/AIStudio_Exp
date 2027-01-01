"""CPU Blender tests for transferring a known body displacement to helpers."""
import sys
import unittest

import numpy as np
sys.path.insert(0, '/engine/tools')
from anatomy.helpers import transport_tights


class HelperTransportTests(unittest.TestCase):
    def test_uniform_body_motion_is_preserved_exactly_for_helpers(self):
        before = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.2, .2, .1], [2., 2., 2.]])
        after = before.copy()
        after[:3] += [.1, -.2, .3]
        result = transport_tights(before, after, [0, 1, 2], [3], 1.)
        np.testing.assert_allclose(result[3], before[3] + [.1, -.2, .3], atol=1e-12)
        np.testing.assert_allclose(result[4], before[4])

    def test_zero_field_does_not_move_any_helper(self):
        before = np.array([[0., 0., 0.], [1., 0., 0.], [.3, .1, 0.]])
        result = transport_tights(before, before, [0, 1], [2], 1.)
        np.testing.assert_allclose(result, before)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
