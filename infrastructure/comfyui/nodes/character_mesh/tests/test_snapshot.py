"""Pure placing, reducing and path helpers of the live mesh snapshots (no ComfyUI needed)."""

import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "snapshot.py"
SPEC = importlib.util.spec_from_file_location("aistudio_mesh_snapshot", SOURCE)
snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(snapshot)


def grid(n):
    ys, xs = np.mgrid[0:n, 0:n]
    vertices = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], axis=1).astype(np.float32)
    faces = []
    for y in range(n - 1):
        for x in range(n - 1):
            a = y * n + x
            faces += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return vertices, np.array(faces)


class PlaceTests(unittest.TestCase):
    def test_height_soles_and_centre(self):
        v = np.array([[5, 2, 7], [9, 12, 9], [6, 4, 8]], dtype=np.float32)
        out = snapshot.place(v, 1.63)
        self.assertAlmostEqual(out[:, 1].min(), 0.0, places=6)
        self.assertAlmostEqual(out[:, 1].max(), 1.63, places=6)
        self.assertAlmostEqual(out[:, 0].max() + out[:, 0].min(), 0.0, places=6)
        self.assertAlmostEqual(out[:, 2].max() + out[:, 2].min(), 0.0, places=6)

    def test_flat_mesh_refused(self):
        with self.assertRaises(ValueError):
            snapshot.place(np.array([[0, 1, 0], [1, 1, 0]]), 1.6)


class PathTests(unittest.TestCase):
    def test_valid_names_stay_inside(self):
        with tempfile.TemporaryDirectory() as folder:
            glb, meta = snapshot.snapshot_paths(folder, "run-1_a", "shape")
            self.assertEqual(glb.parent, Path(folder).resolve())
            self.assertEqual(glb.name, "run-1_a.shape.glb")
            self.assertEqual(meta.name, "run-1_a.shape.json")

    def test_escapes_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            for prefix, phase in (("../x", "shape"), ("a/b", "shape"), ("", "shape"), ("run", "../up"), ("run", "Shape"), ("a.b", "shape"), ("run", "")):
                with self.assertRaises(ValueError):
                    snapshot.snapshot_paths(folder, prefix, phase)


class ReduceTests(unittest.TestCase):
    def test_small_mesh_untouched(self):
        v, f = grid(5)
        rv, rf = snapshot.reduce_mesh(v, f, 1000)
        self.assertEqual(len(rf), len(f))

    def test_cluster_fits_budget(self):
        v, f = grid(60)
        rv, rf = snapshot.cluster_reduce(v.astype(np.float64), f, 400)
        self.assertLessEqual(len(rf), 400)
        self.assertGreater(len(rf), 0)
        self.assertLess(rf.max(), len(rv))

    def test_reduce_never_exceeds_budget_much(self):
        v, f = grid(60)
        rv, rf = snapshot.reduce_mesh(v, f, 500)
        self.assertLessEqual(len(rf), 520)


class GlbTests(unittest.TestCase):
    def test_header_and_chunks(self):
        v, f = grid(4)
        data = snapshot.glb_bytes(v, f)
        magic, version, total = struct.unpack("<III", data[:12])
        self.assertEqual((magic, version, total), (0x46546C67, 2, len(data)))
        length, kind = struct.unpack("<II", data[12:20])
        self.assertEqual(kind, 0x4E4F534A)
        document = json.loads(data[20:20 + length])
        self.assertEqual(document["accessors"][0]["count"], len(f) * 3)
        self.assertEqual(len(data) % 4, 0)


if __name__ == "__main__":
    unittest.main()
