"""The base's file helpers and the underwear's cutting fields (run inside Blender like the other tests here)."""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from base import glb
from base.underwear import smooth_max, smoothstep, vertex_normals


def tiny_glb(path):
    document = json.dumps({'asset': {'version': '2.0'}, 'scenes': [{'nodes': []}], 'nodes': []}).encode()
    document += b' ' * (-len(document) % 4)
    body = struct.pack('<I', len(document)) + b'JSON' + document
    with open(path, 'wb') as file:
        file.write(b'glTF' + struct.pack('<II', 2, 12 + len(body)) + body)


class BaseAssembly(unittest.TestCase):
    def test_extras_are_patched_into_the_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/a.glb'
            tiny_glb(path)
            glb.patch_extras(path, {'aistudio': {'base': {'version': 1}}})
            data = open(path, 'rb').read()
            length = struct.unpack('<I', data[12:16])[0]
            self.assertEqual(json.loads(data[20:20 + length])['scenes'][0]['extras']['aistudio']['base']['version'], 1)
            self.assertEqual(struct.unpack('<I', data[8:12])[0], len(data))

    def test_smooth_max_is_a_maximum_with_rounded_corners(self):
        a, b = np.array([0.0, 1.0]), np.array([1.0, 0.0])
        out = smooth_max(a, b, k=0.1)
        self.assertTrue((out >= np.maximum(a, b) - 0.026).all())
        self.assertAlmostEqual(float(smooth_max(np.array([5.0]), np.array([0.0]), k=0.1)[0]), 5.0)

    def test_smoothstep_and_normals(self):
        self.assertEqual(float(smoothstep(np.array([-1.0]))[0]), 0.0)
        self.assertEqual(float(smoothstep(np.array([2.0]))[0]), 1.0)
        n = vertex_normals(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), [[0, 1, 2, 3]])
        self.assertTrue(np.allclose(n, [[0, 0, 1]] * 4))


if __name__ == '__main__':
    unittest.main()
