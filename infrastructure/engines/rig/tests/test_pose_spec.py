"""Check the inspection poses against an actual Mixamo rest frame."""
import ast
import math
import os
import sys
import unittest
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, '/engine')
from soma import hand_surface_frame


class PoseSpecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ['AISTUDIO_TEST_RIG']
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
        arm = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
        bones = arm.data.bones
        prefix = 'mixamorig:'
        rest = {bone.name: np.asarray(bone.matrix_local, dtype=np.float64) for bone in bones}
        head = {name: value[:3, 3].copy() for name, value in rest.items()}
        parent = {bone.name: bone.parent.name if bone.parent else None for bone in bones}
        children = {name: [] for name in rest}
        for name, ancestor in parent.items():
            if ancestor:
                children[ancestor].append(name)
        order, stack = [], [name for name, ancestor in parent.items() if ancestor is None]
        while stack:
            name = stack.pop(0)
            order.append(name)
            stack = children[name] + stack
        def unit(value):
            value = np.asarray(value, dtype=np.float64)
            return value / max(np.linalg.norm(value), 1e-12)
        up = unit(head[prefix + 'Head'] - head[prefix + 'Hips'])
        left = head[prefix + 'LeftUpLeg'] - head[prefix + 'RightUpLeg']
        left = unit(left - up * np.dot(left, up))
        front = unit(np.cross(left, up))
        context = {'np': np, 'math': math, 'P': prefix, 'head': head, 'rest': rest, 'parent': parent, 'hand_surface_frame': hand_surface_frame,
                   'children': children, 'order': order, 'UP': up, 'LEFT': left, 'FWD': front, 'unit': unit,
                   'OUTWARD': {'Left': left, 'Right': -left},
                   'AIM_AT': {'Arm': 'ForeArm', 'ForeArm': 'Hand', 'UpLeg': 'Leg', 'Leg': 'Foot', 'Foot': 'ToeBase', 'Shoulder': 'Arm'}}
        source = ast.parse(Path('/engine/poses.py').read_text())
        needed = {'turn', 'between', 'part_of', 'direction_of', 'pose_rig', 'blend', 'sides', 'bend', 'hang', 'finger_bones', 'bend_poses', 'paired_bend_poses'}
        exec(compile(ast.Module(body=[node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in needed], type_ignores=[]), '/engine/poses.py', 'exec'), context)
        cls.context, cls.bones = context, bones

    def test_fist_curls_toward_palm(self):
        c = self.context
        spec = next(item[1] for item in c['bend_poses']() if item[0] == 'fist')
        posed, _, _ = c['pose_rig'](spec, False)
        palm, _ = hand_surface_frame('Left', c['head'][c['P'] + 'LeftHand'], c['head'][c['P'] + 'LeftHandIndex1'], c['head'][c['P'] + 'LeftHandPinky1'])
        normal = posed[c['P'] + 'LeftHand'][:3, :3] @ palm
        for finger in ('Index', 'Middle', 'Ring', 'Pinky'):
            name = c['P'] + 'LeftHand' + finger + '1'
            direction = posed[name][:3, :3] @ np.asarray(self.bones[name].tail_local - self.bones[name].head_local)
            self.assertGreater(float(c['unit'](direction) @ normal), .7, finger)

    def test_forearm_twist_and_assisted_reach_are_distinct(self):
        specs = {item[0]: item[1] for item in self.context['bend_poses']()}
        for index in (1, 2, 3):
            self.assertEqual(specs['fist'][f'LeftHandThumb{index}'][2], 70)
        self.assertEqual(specs['forearm twist 90']['LeftForeArm'][0], 'turn')
        self.assertNotIn('LeftHand', specs['forearm twist 90'])
        self.assertIn('shoulder across chest', specs)
        self.assertEqual(specs['shoulder reach assisted']['LeftShoulder'][0], 'aim')

    def test_paired_shoulder_keeps_target_and_neck_keeps_total_turn(self):
        c = self.context
        base = {item[0]: item[1] for item in c['bend_poses']()}
        paired = {item[0]: item[1] for item in c['paired_bend_poses']()}
        isolated = base['shoulder across chest']
        coordinated = paired['shoulder across coordinated']
        np.testing.assert_allclose(isolated['LeftArm'][1], coordinated['LeftArm'][1], atol=1e-12)
        name = c['P'] + 'LeftArm'
        direction = c['direction_of'](name)
        first, _, _ = c['pose_rig'](isolated, False)
        second, _, _ = c['pose_rig'](coordinated, False)
        np.testing.assert_allclose(first[name][:3, :3] @ direction, second[name][:3, :3] @ direction, atol=1e-8)
        self.assertIn('LeftShoulder', coordinated)
        self.assertIn('Spine2', coordinated)
        original, alternate = base['neck turned 70'], paired['neck turn redistributed 70']
        self.assertEqual(original['Neck'][2] + original['Head'][2], 70)
        self.assertEqual(alternate['Neck'][2] + alternate['Head'][2], 70)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
