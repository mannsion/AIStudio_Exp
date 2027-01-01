"""Behavioral checks for pelvis repair and fitted garment propagation."""
import sys
import unittest

import bpy

sys.path.insert(0, '/engine/tools')
from anatomy.hip_weights import repair


class HipWeightsTests(unittest.TestCase):
    def test_weight_repair_preserves_surface_and_transfers_to_briefs(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = bpy.data.armatures.new('rig')
        rig = bpy.data.objects.new('rig', data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        names = ('Hips', 'Head', 'LeftUpLeg', 'RightUpLeg')
        for name, z in zip(names, (1, 1.8, 1, 1)):
            bone = data.edit_bones.new('mixamorig:' + name)
            bone.head = (0, 0, z)
            bone.tail = (0, 0, z + .1)
        bpy.ops.object.mode_set(mode='OBJECT')

        def mesh(name, heights, offset):
            vertices = [(x, offset, z) for z in heights for x in (-.1, .1)]
            faces = [(i, i + 1, i + 3, i + 2) for i in range(0, len(vertices) - 2, 2)]
            surface = bpy.data.meshes.new(name)
            surface.from_pydata(vertices, [], faces)
            obj = bpy.data.objects.new(name, surface)
            bpy.context.scene.collection.objects.link(obj)
            uv = surface.uv_layers.new(name='UV')
            for loop in surface.loops:
                uv.data[loop.index].uv = (loop.vertex_index / len(vertices), .5)
            groups = {name: obj.vertex_groups.new(name='mixamorig:' + name) for name in names}
            for vertex in surface.vertices:
                weight = .8 if int(round(vertex.co.z * 10)) % 4 else .2
                groups['Hips'].add([vertex.index], weight, 'REPLACE')
                groups['LeftUpLeg'].add([vertex.index], 1 - weight, 'REPLACE')
            return obj

        body = mesh('body', (0, .7, .8, .9, 1., 1.1, 1.2, 1.3, 2), 0)
        briefs = mesh('briefs', (.8, .9, 1., 1.1, 1.2), .001)

        def snapshot(obj):
            return ([tuple(v.co) for v in obj.data.vertices],
                    [tuple(loop.uv) for loop in obj.data.uv_layers.active.data],
                    [{obj.vertex_groups[g.group].name: g.weight for g in v.groups} for v in obj.data.vertices])

        before_body, before_briefs = snapshot(body), snapshot(briefs)
        report = repair(body, [briefs], rig, {name: 'mixamorig:' + name for name in names})
        after_body, after_briefs = snapshot(body), snapshot(briefs)
        self.assertGreater(report['bodyVertices'], 0)
        self.assertGreater(report['garmentVertices']['briefs'], 0)
        for before, after in ((before_body, after_body), (before_briefs, after_briefs)):
            self.assertEqual(before[:2], after[:2])
            for weights in after[2]:
                self.assertLessEqual(len(weights), 4)
                self.assertAlmostEqual(sum(weights.values()), 1, places=6)
        self.assertEqual(before_body[2][0], after_body[2][0])
        self.assertEqual(before_body[2][-1], after_body[2][-1])
        self.assertNotEqual(before_briefs[2], after_briefs[2])


if __name__ == '__main__':
    unittest.main(argv=[__file__])
