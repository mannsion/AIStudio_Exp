"""Check the transverse intersection predicate used by local toe repair."""
import importlib.util
import os
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('toe_intersections', os.environ.get('TOE_INTERSECTIONS', str(Path(__file__).resolve().parents[1] / 'tools' / 'toes' / 'intersections.py')))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ToeIntersectionTests(unittest.TestCase):
    def test_crossing_and_shared_edge(self):
        first = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
        crossing = [[.3, .3, -1], [.3, .3, 1], [1, 1, 1]]
        touching = [[0, 0, 0], [2, 0, 0], [1, -1, 0]]
        self.assertTrue(module.strict_triangle_cross(first, crossing))
        self.assertFalse(module.strict_triangle_cross(first, touching))


if __name__ == '__main__':
    unittest.main()
