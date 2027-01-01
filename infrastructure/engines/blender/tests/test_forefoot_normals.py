import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'toes'))
from normal_blend import choose_normal

class NormalBlendTest(unittest.TestCase):
    def test_opposite_inner_shell_never_wins(self):
        normal = choose_normal([0,0,1], [0,0,-1], [([0,0,-1], 0), ([.2,0,.98], .01)], 1)
        self.assertGreater(np.dot(normal, [0,0,1]), .9)
        self.assertGreater(normal[0], 0)

    def test_all_opposite_donors_fall_back_to_face(self):
        normal = choose_normal([0,0,1], [0,0,-1], [([0,0,-1], 0)], .8)
        np.testing.assert_allclose(normal, [0,0,1])

if __name__ == '__main__':
    unittest.main()
