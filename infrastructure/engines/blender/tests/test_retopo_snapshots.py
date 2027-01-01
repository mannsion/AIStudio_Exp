"""QuadWild diagnostic exports preserve solver arrays and quad indexing."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import run


class RetopoSnapshotTests(unittest.TestCase):
    def test_snapshot_preserves_arrays_and_quad_indices(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        quads = np.array([[0, 1, 2, 3]], dtype=np.int64)
        original_points, original_quads = points.copy(), quads.copy()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'snapshot.obj'
            run.write_quad_snapshot(output, points, quads)
            lines = output.read_text().splitlines()
        self.assertEqual(lines[-1], 'f 1 2 3 4')
        self.assertEqual(sum(line.startswith('v ') for line in lines), 4)
        np.testing.assert_array_equal(points, original_points)
        np.testing.assert_array_equal(quads, original_quads)


if __name__ == '__main__':
    unittest.main()
