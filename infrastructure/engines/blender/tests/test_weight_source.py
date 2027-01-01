"""Protected anatomical weights and learned-weight blending."""
import sys
import unittest
import json
import os
import subprocess
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion
from mathutils.kdtree import KDTree

sys.path[:0] = ['/engine', '/engine/tools/anatomy']
from soma import MIXAMO
from garment_weights import transfer
from neck_weights import neck_falloff
from soma import bone_key
from weight_source import protected_weights, validate


class WeightProtectionTests(unittest.TestCase):
    def test_repaired_neck_uses_original_connected_topology(self):
        fixture = os.environ.get('AISTUDIO_TEST_NECK_FIXTURE')
        if not fixture:
            self.skipTest('A synthetic authored/weighted fixture is required')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, source, extra in (('native', f'{fixture}/mesh.glb', {}),
                                        ('learned', os.environ['AISTUDIO_TEST_NECK_WEIGHTED'], {'weightSource': 'input', 'authoredSource': f'{fixture}/mesh.glb'})):
                output = root / name
                output.mkdir()
                args = root / f'{name}.json'
                args.write_text(json.dumps({'mesh': source, 'template': f'{fixture}/template.blend', 'out': str(output), **extra}))
                subprocess.run(['blender', '-b', '-t', '2', '--python-exit-code', '1', '-P', '/engine/tools/anatomy/restore_rig.py', '--', str(args)], check=True)

            def read(path):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True, merge_vertices=True)
                rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
                body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and any(material and material.name == 'AIStudioSkin' for material in obj.data.materials))
                names = {group.index: group.name for group in body.vertex_groups}
                by_key = {bone_key(bone.name): bone.name for bone in rig.data.bones}
                falloff = neck_falloff(body, rig, by_key)
                for name in ('Neck', 'Head'):
                    bone = rig.pose.bones[by_key[name]]
                    bone.rotation_mode = 'QUATERNION'
                    bone.rotation_quaternion = Quaternion((0, 0, 1), np.deg2rad(35))
                bpy.context.view_layer.update()
                evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
                mesh = evaluated.to_mesh()
                values = {}
                for vertex in body.data.vertices:
                    if falloff[vertex.index] < .999999:
                        continue
                    key = tuple(round(float(value), 5) for value in body.matrix_world @ vertex.co)
                    weights = {names[group.group]: float(group.weight) for group in vertex.groups if group.weight > 1e-8}
                    position = np.asarray(body.matrix_world @ mesh.vertices[vertex.index].co)
                    values.setdefault(key, []).append((weights, position))
                evaluated.to_mesh_clear()
                return values

            native = read(root / 'native/mesh.glb')
            learned = read(root / 'learned/mesh.glb')
            self.assertGreater(len(native), 100)
            points = list(learned)
            tree = KDTree(len(points))
            for index, point in enumerate(points):
                tree.insert(point, index)
            tree.balance()
            for key, vertices in native.items():
                for weights, position in vertices:
                    def delta(item):
                        return sum(abs(weights.get(name, 0.) - item[0].get(name, 0.)) for name in set(weights) | set(item[0]))
                    candidates = [item for _, index, _ in tree.find_range(key, 2e-5) for item in learned[points[index]]]
                    self.assertTrue(candidates, f'No corresponding protected neck vertex for {key}')
                    match = min(candidates, key=delta)
                    self.assertLess(delta(match), 1e-5)
                    self.assertLess(float(np.linalg.norm(position - match[1])), 1e-5)

    def test_garment_transfer_uses_body_field_and_rejects_distant_vertices(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        data = bpy.data.meshes.new('body')
        data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [], [(0, 1, 2)])
        body = bpy.data.objects.new('body', data)
        bpy.context.scene.collection.objects.link(body)
        for index, name in enumerate(('Hips', 'Spine1', 'Spine2')):
            body.vertex_groups.new(name='mixamorig:' + name).add([index], 1., 'REPLACE')
        data = bpy.data.meshes.new('garment')
        data.from_pydata([(.2, .002, .2)], [], [])
        garment = bpy.data.objects.new('garment', data)
        bpy.context.scene.collection.objects.link(garment)
        garment.vertex_groups.new(name='mixamorig:Head').add([0], 1., 'REPLACE')
        bones = {'mixamorig:Hips', 'mixamorig:Spine1', 'mixamorig:Spine2'}
        metrics = transfer(body, [garment], bones)
        self.assertEqual(metrics['garment']['vertices'], 1)
        self.assertAlmostEqual(garment.vertex_groups['mixamorig:Hips'].weight(0), .6, places=5)
        self.assertAlmostEqual(garment.vertex_groups['mixamorig:Spine1'].weight(0), .2, places=5)
        self.assertAlmostEqual(garment.vertex_groups['mixamorig:Spine2'].weight(0), .2, places=5)
        self.assertIsNone(garment.vertex_groups.get('mixamorig:Head'))
        garment.data.vertices[0].co.y = .1
        with self.assertRaisesRegex(ValueError, 'too far'):
            transfer(body, [garment], bones)

    def test_incoming_skeleton_and_influences_fail_closed(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rigs = []
        for name in ('authored', 'incoming'):
            data = bpy.data.armatures.new(name)
            rig = bpy.data.objects.new(name, data)
            bpy.context.scene.collection.objects.link(rig)
            bpy.context.view_layer.objects.active = rig
            rig.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            for index, key in enumerate(MIXAMO):
                bone = data.edit_bones.new('mixamorig:' + key)
                bone.head = (0, 0, index * .02)
                bone.tail = (0, 0, index * .02 + .01)
            bpy.ops.object.mode_set(mode='OBJECT')
            rig.select_set(False)
            rigs.append(rig)
        authored, incoming = rigs
        mesh = bpy.data.meshes.new('surface')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new('surface', mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.vertex_groups.new(name='mixamorig:Hips').add([0, 1, 2], 1., 'REPLACE')
        obj.modifiers.new('skin', 'ARMATURE').object = incoming
        by_key = {name: 'mixamorig:' + name for name in MIXAMO}
        self.assertEqual(validate(authored, by_key, [incoming, obj], [obj], 1e-5)[1], 3)
        incoming.location.x = .1
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, 'rest transform'):
            validate(authored, by_key, [incoming, obj], [obj], 1e-5)
        incoming.location.x = 0
        bpy.context.view_layer.update()
        obj.vertex_groups['mixamorig:Hips'].add([0], .5, 'REPLACE')
        with self.assertRaisesRegex(ValueError, 'unnormalized'):
            validate(authored, by_key, [incoming, obj], [obj], 1e-5)
        for name in ('Spine', 'Spine1', 'Spine2', 'Neck'):
            obj.vertex_groups.new(name='mixamorig:' + name).add([0], .125, 'REPLACE')
        with self.assertRaisesRegex(ValueError, 'invalid learned influences'):
            validate(authored, by_key, [incoming, obj], [obj], 1e-5)

    def test_fine_anatomy_and_garments_remain_authored(self):
        for name in ('Head', 'Neck', 'LeftHandIndex2', 'RightHand', 'LeftFoot', 'RightToeBase'):
            authored = (('mixamorig:' + name, .8), ('mixamorig:Spine2', .2))
            weights, mode, discarded, adjustment = protected_weights(authored, (('mixamorig:LeftArm', 1.),))
            self.assertEqual(weights, authored)
            self.assertEqual((mode, discarded), ('authored', 0.))
            self.assertEqual(adjustment, 0.)
        authored = (('mixamorig:Spine2', 1.),)
        self.assertEqual(protected_weights(authored, (('mixamorig:LeftArm', 1.),), garment=True)[0], authored)

    def test_transition_is_smooth_normalized_and_bounded(self):
        authored = (('mixamorig:LeftHand', .3), ('mixamorig:LeftForeArm', .7))
        learned = (('mixamorig:LeftArm', .4), ('mixamorig:LeftForeArm', .6))
        weights, mode, discarded, adjustment = protected_weights(authored, learned)
        self.assertEqual(mode, 'transition')
        self.assertAlmostEqual(sum(weight for _, weight in weights), 1.)
        self.assertEqual(discarded, 0.)
        self.assertEqual(adjustment, 0.)
        self.assertAlmostEqual(dict(weights)['mixamorig:LeftHand'], .15)
        weights, mode, discarded, adjustment = protected_weights((('mixamorig:LeftHand', .15), ('mixamorig:Neck', .05), ('mixamorig:Head', .05), ('mixamorig:Spine', .75)),
                                                     (('mixamorig:LeftArm', .25), ('mixamorig:LeftForeArm', .25), ('mixamorig:RightArm', .25), ('mixamorig:RightForeArm', .25)))
        self.assertEqual(mode, 'constrained')
        self.assertLessEqual(discarded, .01)
        self.assertGreater(adjustment, 0.)
        self.assertLessEqual(len(weights), 4)
        self.assertAlmostEqual(sum(weight for _, weight in weights), 1.)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
