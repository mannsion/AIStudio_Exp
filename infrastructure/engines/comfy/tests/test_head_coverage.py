import unittest
import numpy as np
from skin.head_coverage import protected_head_mask


class HeadCoverageTest(unittest.TestCase):
    def test_padding_never_overwrites_an_occupied_neighbor_or_overlap(self):
        uv = np.array([[.1, .1], [.5, .1], [.1, .5], [.48, .1], [.8, .1], [.48, .5]])
        head, mask, other = protected_head_mask(uv, np.array([[0, 1, 2], [3, 4, 5]]), [0], 64)
        self.assertGreater(np.count_nonzero(head), 0)
        self.assertGreater(np.count_nonzero(other), 0)
        self.assertFalse(np.any(mask[other]))
        self.assertTrue(np.any(mask > np.asarray(head) / 255))


if __name__ == '__main__':
    unittest.main()
