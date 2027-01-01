"""Native face transfer must distinguish coincident UV seams."""
import sys
import unittest
import bpy
from mathutils import Vector

sys.path.insert(0, '/engine/tools')
from anatomy.face.correspondence import match_surface, require_neutral_defaults


class NativeFaceCorrespondenceTests(unittest.TestCase):
    def test_matches_position_and_uv_without_crossing_seams(self):
        source = [Vector((0, 0, 0)), Vector((0, 0, 0)), Vector((1, 0, 0))]
        uvs = [{(.1, .2)}, {(.8, .9)}, {(.3, .4)}]
        matched = match_surface(source, uvs, [Vector((0, 0, 0)), Vector((1, 0, 0))],
                                [{(.8, .9)}, {(.3, .4)}], 1e-5)
        self.assertEqual(matched, [1, 2])

    def test_rejects_unmatched_and_ambiguous_vertices(self):
        source = [Vector((0, 0, 0)), Vector((0, 0, 0))]
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            match_surface(source, [{(.1, .2)}, {(.1, .2)}], [source[0]], [{(.1, .2)}], 1e-5)
        with self.assertRaisesRegex(ValueError, 'No position and UV match'):
            match_surface(source, [{(.1, .2)}, {(.1, .2)}], [source[0]], [{(.4, .2)}], 1e-5)

    def test_nonzero_or_missing_expression_defaults_are_rejected(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.object
        obj.shape_key_add(name='Basis')
        key = obj.shape_key_add(name='jawOpen', from_mix=False)
        key.value = 0
        require_neutral_defaults([obj], ['jawOpen'])
        key.value = 1
        with self.assertRaisesRegex(ValueError, 'neutral default'):
            require_neutral_defaults([obj], ['jawOpen'])
        with self.assertRaisesRegex(ValueError, 'neutral default'):
            require_neutral_defaults([obj], ['missing'])


if __name__ == '__main__':
    unittest.main(argv=[__file__])
