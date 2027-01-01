"""Behavioural checks of the worn-item geometry (wearlib.py): a clean cut along a field's zero line, a solid with a closed rim, the raster that paints UV space, the welding of seams. Plain numpy: runs anywhere."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import wearlib as wl


def grid(n=12):
    """A flat n x n grid of points and triangles in the x-y plane."""
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    v = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)]
    f = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            f += [(a, b, d), (a, d, c)]
    return v, np.array(f)


class CutTests(unittest.TestCase):
    def test_the_cut_runs_along_the_zero_line_not_along_triangle_edges(self):
        v, f = grid()
        field = v[:, 0] - 0.5123          # a line that no row of points lies on
        v2, f2, attrs, parent, corner = wl.cut_iso(v, f, field, {'x': v[:, :1]})
        self.assertTrue(len(f2))
        self.assertAlmostEqual(float(v2[:, 0].min()), 0.5123, places=6)           # the new border sits exactly on it
        self.assertTrue(np.allclose(attrs['x'][:, 0], v2[:, 0]))                  # what was carried along agrees with where the point is
        area = wl.face_normals(v2, f2)[:, 2].sum() / 2
        self.assertAlmostEqual(float(area), 1 - 0.5123, places=6)               # nothing lost or invented
        self.assertTrue(np.allclose(corner.sum(axis=2), 1))                       # the barycentric weights of every corner add up

    def test_the_cut_edge_is_one_closed_loop_and_the_rest_is_whole(self):
        v, f = grid()
        field = np.hypot(v[:, 0] - 0.5, v[:, 1] - 0.5) * -1 + 0.31      # a disc
        v2, f2, _, _, _ = wl.cut_iso(v, f, field)
        loops = wl.boundary_loops(f2)
        self.assertEqual(len(loops), 1)
        r = np.hypot(v2[loops[0], 0] - 0.5, v2[loops[0], 1] - 0.5)
        self.assertLess(float(np.ptp(r)), 0.012)                                  # round, to within a thin sliver of a cell


class SolidTests(unittest.TestCase):
    def test_a_solid_has_no_open_edge_and_every_edge_is_shared_by_two_faces(self):
        v, f = grid(8)
        outer = v + np.array([0, 0, 0.01])
        inner = v
        pts, polygons, ref = wl.solid(outer, inner, f)
        tris, uv = wl.triangulate(polygons, ref, np.zeros((len(f), 3, 2)))
        self.assertEqual(len(wl.boundary_edges(tris)), 0)
        edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((counts == 2).all())
        self.assertEqual(len(uv), len(tris))
        volume = np.einsum('ij,ij->i', pts[tris[:, 0]], np.cross(pts[tris[:, 1]], pts[tris[:, 2]])).sum() / 6
        self.assertGreater(abs(volume), 0)                                        # it encloses something


class RasterTests(unittest.TestCase):
    def test_every_pixel_of_two_triangles_forming_a_square_is_covered_once(self):
        coords = np.array([[[0, 0], [16, 0], [16, 16]], [[0, 0], [16, 16], [0, 16]]], dtype=float)
        buf = wl.raster_ids(coords, 16)
        self.assertTrue((buf >= 0).all())
        self.assertEqual(set(np.unique(buf)), {0, 1})
        big = wl.raster_ids(np.array([[[0, 0], [60, 0], [0, 60]]], dtype=float), 64)
        self.assertGreater(int((big >= 0).sum()), 1700)                           # a triangle larger than the small-triangle path is drawn too

    def test_the_pixel_a_triangle_covers_is_where_it_is(self):
        buf = wl.raster_ids(np.array([[[4, 4], [8, 4], [4, 8]]], dtype=float), 16)
        self.assertEqual(int(buf[5, 5]), 0)
        self.assertEqual(int(buf[10, 10]), -1)


class WeldTests(unittest.TestCase):
    def test_points_split_along_a_seam_are_one_point(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=float)
        inverse, first = wl.weld(p)
        self.assertEqual(inverse[0], inverse[2])
        self.assertEqual(len(first), 3)


class FramingTests(unittest.TestCase):
    def test_the_body_is_laid_over_its_picture_by_a_similarity(self):
        # a box figure, seen through the canonical camera, then drawn 3 % larger and shifted: the fit finds that scale and shift
        v = np.array([[x, y, z] for x in (-.3, .3) for y in (-.5, .5) for z in (-.1, .1)], dtype=float)
        f = np.array([[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5]])
        size = 128
        truth = (1.03, 4.0, -3.0)
        px, py, _ = wl.project(v, 0, size, truth)
        picture = wl.silhouette(px, py, f, size)
        best, overlap = wl.fit_framing(v, f, picture)
        self.assertGreater(overlap, 0.9)
        self.assertAlmostEqual(best[0], truth[0], delta=0.02)
        self.assertAlmostEqual(best[1], truth[1], delta=1.5)


if __name__ == '__main__':
    unittest.main()
