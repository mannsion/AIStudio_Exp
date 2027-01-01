"""Behavioral checks for localized authored neck-weight repair."""
import sys
import unittest

import bpy
import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.neck_weights import smooth_neck_weights


class NeckWeightsTests(unittest.TestCase):
    def test_smoothing_keeps_existing_four_bone_support(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = bpy.data.armatures.new('rig')
        arm = bpy.data.objects.new('rig', data)
        bpy.context.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        names = ('Hips', 'Spine2', 'Neck', 'Head', 'LeftShoulder', 'LeftArm')
        for name, z in zip(names, (0, .9, 1.5, 1.8, 1.2, 1.2)):
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = (0, 0, z), (0, 0, z + .1)
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh = bpy.data.meshes.new('body')
        mesh.from_pydata([(x, 0, z) for z in (0, 1.42, 1.5, 1.58, 2) for x in (-.05, .05)], [],
                         [(i, i + 1, i + 3, i + 2) for i in range(0, 8, 2)])
        body = bpy.data.objects.new('body', mesh)
        bpy.context.scene.collection.objects.link(body)
        groups = {name: body.vertex_groups.new(name=name) for name in names}
        for vertex in mesh.vertices:
            values = ({'Spine2': .52, 'Neck': .34, 'LeftShoulder': .10, 'LeftArm': .04} if vertex.index in (4, 5)
                      else {'Spine2': .7, 'LeftShoulder': .2, 'LeftArm': .1} if vertex.index in (2, 3)
                      else {'Head': .8, 'Neck': .2})
            for name, value in values.items():
                groups[name].add([vertex.index], value, 'REPLACE')
        smooth_neck_weights(body, arm, {name: name for name in names})
        for index in (4, 5):
            actual = {body.vertex_groups[g.group].name: g.weight for g in mesh.vertices[index].groups if g.weight > 1e-9}
            self.assertEqual(set(actual), {'Spine2', 'Neck', 'LeftShoulder', 'LeftArm'})
            self.assertAlmostEqual(sum(actual.values()), 1., places=6)
            self.assertAlmostEqual(actual['LeftArm'], .04, places=6)
            self.assertAlmostEqual(actual['LeftShoulder'], .10, places=6)
            self.assertAlmostEqual(actual['Spine2'] + actual['Neck'], .86, places=6)
        for index in (2, 3):
            actual = {body.vertex_groups[g.group].name: g.weight for g in mesh.vertices[index].groups if g.weight > 1e-9}
            self.assertTrue({'Spine2', 'LeftShoulder', 'LeftArm'} <= set(actual))
            self.assertLessEqual(len(actual), 4)
            self.assertAlmostEqual(actual['LeftShoulder'], .2, places=6)
            self.assertAlmostEqual(actual['LeftArm'], .1, places=6)
            self.assertAlmostEqual(sum(actual.values()), 1., places=6)

    def test_repairs_transition_without_moving_surface_or_anchors(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = bpy.data.armatures.new('rig')
        arm = bpy.data.objects.new('rig', data)
        bpy.context.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        names = ('Hips', 'Spine2', 'Neck', 'Head', 'LeftShoulder')
        for name, z in zip(names, (0, .9, 1.5, 1.8, 1.2)):
            bone = data.edit_bones.new('mixamorig:' + name)
            bone.head = (0, 0, z)
            bone.tail = (0, 0, z + .1)
        bpy.ops.object.mode_set(mode='OBJECT')
        coordinates = [(x, 0, z) for z in (0, 1.35, 1.45, 1.55, 1.65, 2) for x in (-.05, .05)]
        faces = [(i, i + 1, i + 3, i + 2) for i in range(0, 10, 2)]
        mesh = bpy.data.meshes.new('body')
        mesh.from_pydata(coordinates, [], faces)
        body = bpy.data.objects.new('body', mesh)
        bpy.context.scene.collection.objects.link(body)
        layer = mesh.uv_layers.new(name='UV')
        for loop in mesh.loops:
            layer.data[loop.index].uv = (loop.vertex_index / len(coordinates), .25)
        groups = {name: body.vertex_groups.new(name='mixamorig:' + name) for name in names}
        for vertex in mesh.vertices:
            weight = .8 if vertex.index % 4 < 2 else .2
            groups['Neck'].add([vertex.index], weight, 'REPLACE')
            groups['Head'].add([vertex.index], 1 - weight, 'REPLACE')
        before_positions = [tuple(v.co) for v in mesh.vertices]
        before_uvs = [tuple(uv.uv) for uv in layer.data]
        before = [{g.group: g.weight for g in v.groups} for v in mesh.vertices]
        metrics = smooth_neck_weights(body, arm, {name: 'mixamorig:' + name for name in names})
        after = [{g.group: g.weight for g in v.groups} for v in mesh.vertices]
        self.assertGreater(metrics['maxWeightChange'], 0)
        self.assertEqual(before_positions, [tuple(v.co) for v in mesh.vertices])
        self.assertEqual(before_uvs, [tuple(uv.uv) for uv in layer.data])
        for index in (0, 1, 10, 11):
            self.assertEqual(before[index], after[index])
        for weights in after:
            self.assertLessEqual(len(weights), 4)
            self.assertAlmostEqual(sum(weights.values()), 1, places=6)
        self.assertFalse(np.allclose(list(before[4].values()), list(after[4].values())))


if __name__ == '__main__':
    unittest.main(argv=[__file__])
