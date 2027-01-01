"""Forearm helpers preserve rest data and follow axial controls only."""
import math
import sys
import unittest

import bpy
from mathutils import Quaternion

sys.path[:0] = ['/engine', '/engine/tools']
from anatomy.twist_rig import add_twist_helpers


class TwistRigTests(unittest.TestCase):
    def test_helpers_preserve_surface_and_follow_forearm_and_hand_twist(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = bpy.data.armatures.new('rig')
        rig = bpy.data.objects.new('rig', data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        by_key = {}
        for side, x in (('Left', 0), ('Right', 2)):
            for part, start, end in (('ForeArm', 0, 1), ('Hand', 1, 1.3)):
                key = side + part
                bone = data.edit_bones.new('mixamorig:' + key)
                bone.head, bone.tail = (x, start, 0), (x, end, 0)
                by_key[key] = bone.name
        bpy.ops.object.mode_set(mode='OBJECT')
        points = [(x, y, z) for y in (0, .25, .5, .75, 1) for x, z in ((-.1, 0), (.1, 0))]
        faces = [(i, i + 1, i + 3, i + 2) for i in range(0, len(points) - 2, 2)]
        mesh = bpy.data.meshes.new('body')
        mesh.from_pydata(points, [], faces)
        obj = bpy.data.objects.new('body', mesh)
        bpy.context.scene.collection.objects.link(obj)
        uv = mesh.uv_layers.new(name='UV')
        for loop in mesh.loops:
            uv.data[loop.index].uv = (loop.vertex_index / len(points), .25)
        obj.vertex_groups.new(name=by_key['LeftForeArm']).add(list(range(len(points))), 1, 'REPLACE')
        before_positions = [tuple(vertex.co) for vertex in mesh.vertices]
        before_uvs = [tuple(item.uv) for item in uv.data]
        result = add_twist_helpers(rig, [obj], by_key)
        self.assertEqual(result['maxDiscardedWeight'], 0)
        self.assertEqual(before_positions, [tuple(vertex.co) for vertex in mesh.vertices])
        self.assertEqual(before_uvs, [tuple(item.uv) for item in uv.data])
        for vertex in mesh.vertices:
            self.assertLessEqual(len(vertex.groups), 4)
            self.assertAlmostEqual(sum(group.weight for group in vertex.groups), 1, places=6)
        forearm, hand = (rig.pose.bones[by_key[key]] for key in ('LeftForeArm', 'LeftHand'))

        def assert_helpers(angles):
            bpy.context.view_layer.update()
            for number, degrees in enumerate(angles):
                actual = rig.pose.bones[f'aistudio:LeftForeArmTwist{number}'].rotation_quaternion
                expected = Quaternion((0, 1, 0), math.radians(degrees))
                self.assertAlmostEqual(abs(actual.dot(expected)), 1, places=5)

        forearm.rotation_quaternion = Quaternion((0, 1, 0), math.pi / 2)
        assert_helpers((-90, -60, -30, 0))
        forearm.rotation_quaternion = -Quaternion((0, 1, 0), math.pi / 2)
        assert_helpers((-90, -60, -30, 0))
        forearm.rotation_quaternion = Quaternion((1, 0, 0, 0))
        hand.rotation_quaternion = Quaternion((0, 1, 0), math.pi / 2)
        assert_helpers((0, 30, 60, 90))
        hand.rotation_quaternion = Quaternion((1, 0, 0), math.pi / 2)
        assert_helpers((0, 0, 0, 0))


if __name__ == '__main__':
    unittest.main(argv=[__file__])
