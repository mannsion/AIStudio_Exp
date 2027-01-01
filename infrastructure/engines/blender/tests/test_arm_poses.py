"""Bilateral arm inspection poses evaluate the authored helper skeleton."""
import math
import os
import sys
import unittest

import bpy
import numpy as np
from mathutils import Quaternion

sys.path[:0] = ['/engine', '/engine/tools']
from anatomy.arm_evidence import landmarks, posed_landmarks
from anatomy.arm_poses import CASES, apply, elbow_area, elbow_reference


class ArmPoseEvidenceTests(unittest.TestCase):
    def test_bilateral_poses_preserve_mesh_and_evaluate_twist(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=os.environ['AISTUDIO_TEST_RIG'], disable_bone_shape=True)
        rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
        body = max((obj for obj in bpy.context.scene.objects if obj.type == 'MESH'), key=lambda obj: len(obj.data.vertices))
        positions = np.array([tuple(vertex.co) for vertex in body.data.vertices])
        uv = np.array([tuple(item.uv) for item in body.data.uv_layers.active.data])
        for side in ('Left', 'Right'):
            reference = elbow_reference(body, side)
            self.assertIsNotNone(reference)
            self.assertGreater(len(reference[0]), 0)
            rest = landmarks(rig, side)
            for case, _ in CASES:
                apply(rig, side, case)
                posed = posed_landmarks(rig, side)
                self.assertTrue(all(np.isfinite(tuple(point)).all() for point in posed.values()))
                metric = elbow_area(body, reference)
                self.assertGreater(metric['faces'], 0)
                self.assertGreater(metric['areaRatioP05'], 0)
                if case == 'elbow':
                    before = (rest['middle'] - rest['elbow']).normalized()
                    after = (posed['middle'] - posed['elbow']).normalized()
                    self.assertLess(before.dot(after), .5)
                if case == 'forearm_positive':
                    actual = rig.pose.bones[f'aistudio:{side}ForeArmTwist0'].matrix_basis.to_quaternion()
                    self.assertAlmostEqual(abs(actual.dot(Quaternion((0, 1, 0), -math.pi / 2))), 1, places=5)
                if case == 'hand_positive':
                    actual = rig.pose.bones[f'aistudio:{side}ForeArmTwist3'].matrix_basis.to_quaternion()
                    self.assertAlmostEqual(abs(actual.dot(Quaternion((0, 1, 0), math.pi / 2))), 1, places=5)
                if case == 'wrist':
                    for number in range(4):
                        actual = rig.pose.bones[f'aistudio:{side}ForeArmTwist{number}'].matrix_basis.to_quaternion()
                        self.assertAlmostEqual(abs(actual.w), 1, places=5)
        np.testing.assert_array_equal(positions, np.array([tuple(vertex.co) for vertex in body.data.vertices]))
        np.testing.assert_array_equal(uv, np.array([tuple(item.uv) for item in body.data.uv_layers.active.data]))


if __name__ == '__main__':
    unittest.main(argv=[__file__])
