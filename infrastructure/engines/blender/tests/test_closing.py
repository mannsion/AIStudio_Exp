"""What lies buried under a surface's own closing: a tunnel under a band is, a groove open to the air is not."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
sys.path.insert(0, '/engine/tools')
import closing


def surface_of(filled, size):
    """The surface of a block of cubes as triangles: every face between a cube that is there and one that is not, wound outward. Each cube is `size` wide."""
    padded = np.pad(filled, 1)
    points, triangles = [], []
    corners = {0: [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], 1: [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], 2: [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]}
    for axis in range(3):
        for sign in (1, -1):
            here = padded & ~np.roll(padded, -sign, axis=axis)
            for cell in np.argwhere(here) - 1:
                quad = np.array(corners[axis], float)
                if sign < 0:
                    quad[:, axis] = 0
                    quad = quad[::-1]
                start = len(points)
                points.extend((cell + quad) * size)
                triangles.extend([(start, start + 1, start + 2), (start, start + 2, start + 3)])
    return np.array(points), np.array(triangles)


def banded_block():
    """A block with a shallow wide groove down its front and a band across the middle that bridges it: under the band the groove is a tunnel. One cube is 0.01 wide; the block is 60 wide, 30 deep
    and 120 tall, the groove 20 wide and 4 deep, the band 2 thick and 30 tall."""
    block = np.zeros((60, 34, 120), bool)
    block[:, 4:, :] = True
    block[20:40, 4:8, :] = False
    block[10:50, 2:4, 45:75] = True
    return block


class ClosingTests(unittest.TestCase):
    def test_a_grid_is_filled_where_the_surface_encloses_it(self):
        block = banded_block()
        points, triangles = surface_of(block, 0.01)
        found = closing.solid(points, triangles, np.zeros(3), block.shape, 0.01)
        np.testing.assert_array_equal(found, block)

    def test_a_tunnel_under_a_band_is_buried_and_an_open_groove_is_not(self):
        block = banded_block()
        points, triangles = surface_of(block, 0.01)
        # a ball 0.06 across cannot get into a tunnel 0.04 high; it lies in the open groove, 0.2 wide, with room to spare
        under = closing.buried(points, triangles, np.array([0.0, 0.0, 0.1]), np.array([0.6, 0.34, 1.1]), 0.005, 0.03)
        floor = np.isclose(points[:, 1], 0.08) & (points[:, 0] > 0.24) & (points[:, 0] < 0.36)
        tunnel, open_air = floor & (points[:, 2] > 0.5) & (points[:, 2] < 0.7), floor & ((points[:, 2] < 0.35) | (points[:, 2] > 0.85))
        self.assertTrue(tunnel.any() and open_air.any())
        self.assertTrue(under[tunnel].all())
        self.assertFalse(under[open_air].any())
        # the band's own face to the air, and the block's back, are where they were
        self.assertFalse(under[np.isclose(points[:, 1], 0.02)].any())
        self.assertFalse(under[np.isclose(points[:, 1], 0.34)].any())

    def test_nothing_is_buried_outside_the_box(self):
        block = banded_block()
        points, triangles = surface_of(block, 0.01)
        under = closing.buried(points, triangles, np.array([0.0, 0.0, 0.9]), np.array([0.6, 0.34, 1.1]), 0.005, 0.03)
        self.assertFalse(under[points[:, 2] < 0.9].any())


if __name__ == '__main__':
    unittest.main()
