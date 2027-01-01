"""Tongue corrective targets reproduce local motion through jaw rotation."""
import math
import sys
import unittest

import bpy
import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.face.tongue_safety import jaw_correctives


class TongueJawTests(unittest.TestCase):
    def test_cross_terms_follow_the_jaw(self):
        mesh = bpy.data.meshes.new('tongue')
        basis = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        mesh.from_pydata(basis.tolist(), [], [(0, 1, 2)])
        tongue = bpy.data.objects.new('tongue', mesh)
        bpy.context.scene.collection.objects.link(tongue)
        tongue.shape_key_add(name='Basis')
        jaw = tongue.shape_key_add(name='jawOpen')
        angle = math.radians(24)
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                             [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        jaw.data.foreach_set('co', (basis @ rotation).astype(np.float32).ravel())
        key = tongue.shape_key_add(name='tongueTipDown')
        delta = np.tile([.1, .04, 0], (3, 1))
        key.data.foreach_set('co', (basis + delta).astype(np.float32).ravel())
        names = jaw_correctives(tongue, ['tongueTipDown'])['tongueTipDown']
        for amount in np.linspace(0, 1, 41):
            applied = delta.copy()
            for center, name in zip((.25, .5, .75, 1.), names):
                coefficient = max(0., 1. - abs(amount - center) / .25)
                current = np.asarray([vertex.co[:] for vertex in tongue.data.shape_keys.key_blocks[name].data])
                applied += coefficient * (current - basis)
            a = angle * amount
            expected = delta @ np.array([[math.cos(a), -math.sin(a), 0],
                                         [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            self.assertLess(np.max(np.linalg.norm(applied - expected, axis=1)), .0002)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
