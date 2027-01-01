"""CPU Blender integration for correspondence-based template rig restoration."""
import json
import os
import subprocess
import tempfile
import sys
import unittest
from pathlib import Path

import bpy

sys.path.insert(0, '/engine/tools/anatomy')
from subdivide import prepare_hero_mesh


def mixamo():
    names = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head']
    for side in ('Left', 'Right'):
        names += [side + part for part in ('Shoulder', 'Arm', 'ForeArm', 'Hand', 'UpLeg', 'Leg', 'Foot', 'ToeBase')]
        names += [f'{side}Hand{finger}{i}' for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky') for i in (1, 2, 3)]
    return names


class TemplateRigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig_data = bpy.data.armatures.new('rig')
        rig = bpy.data.objects.new('rig', rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for index, name in enumerate(mixamo()):
            bone = rig_data.edit_bones.new('mixamorig:' + name)
            bone.head = (0, 0, index * .01)
            bone.tail = (0, 0, index * .01 + .01)
        bones = rig_data.edit_bones
        parents = {'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1', 'Neck': 'Spine2', 'Head': 'Neck'}
        for side in ('Left', 'Right'):
            for child, parent in (('Shoulder', 'Spine2'), ('Arm', side + 'Shoulder'), ('ForeArm', side + 'Arm'),
                                  ('Hand', side + 'ForeArm'), ('UpLeg', 'Hips'), ('Leg', side + 'UpLeg'),
                                  ('Foot', side + 'Leg'), ('ToeBase', side + 'Foot')):
                parents[side + child] = parent
            for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                for number in (1, 2, 3):
                    parents[f'{side}Hand{finger}{number}'] = side + 'Hand' if number == 1 else f'{side}Hand{finger}{number - 1}'
        for child, parent in parents.items():
            bones['mixamorig:' + child].parent = bones['mixamorig:' + parent]
        bpy.ops.object.mode_set(mode='OBJECT')
        body = cls.mesh('body', [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], rig)
        body['skin_asset_license'] = 'CC0'
        body['skin_asset_source'] = 'https://example.test/skin'
        body.vertex_groups['mixamorig:Hips'].add([0], .4, 'REPLACE')
        for name, weight in zip(('Spine', 'Spine1', 'Spine2', 'Neck', 'Head'), (.25, .15, .1, .07, .03)):
            body.vertex_groups.new(name='mixamorig:' + name).add([0], weight, 'REPLACE')
        clothing = cls.mesh('clothing', [(2, 0, 0), (3, 0, 0), (3, 0, 1), (2, 0, 1)], rig)
        clothing['asset_license'] = 'CC BY 3.0'
        clothing['asset_author'] = 'example author'
        bpy.ops.wm.save_as_mainfile(filepath=str(cls.root / 'template.blend'))
        for index, changed in enumerate((False, True)):
            obj = bpy.data.objects['body']
            if changed:
                obj.data.uv_layers.active.data[0].uv.x += .1
            for part in (obj, bpy.data.objects['clothing']):
                for modifier in list(part.modifiers):
                    part.modifiers.remove(modifier)
                part.parent = None
            bpy.data.objects.remove(rig, do_unlink=True)
            bpy.ops.export_scene.gltf(filepath=str(cls.root / f'texture{index}.glb'), export_format='GLB')
            if not changed:
                bpy.ops.wm.open_mainfile(filepath=str(cls.root / 'template.blend'))
                rig = bpy.data.objects['rig']

    @staticmethod
    def mesh(name, points, rig):
        data = bpy.data.meshes.new(name)
        data.from_pydata(points, [], [(0, 1, 2, 3)])
        data.update()
        uv = data.uv_layers.new(name='UVMap')
        for loop in data.loops:
            vertex = data.vertices[loop.vertex_index].co
            uv.data[loop.index].uv = (vertex.x, vertex.z)
        material = bpy.data.materials.new(name + '_material')
        material.use_nodes = True
        material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = ((.8, .2, .1, 1) if name in ('body', 'reordered') else (.1, .2, .8, 1))
        data.materials.append(material)
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        obj.vertex_groups.new(name='mixamorig:Hips').add([0, 1, 2, 3], 1, 'REPLACE')
        obj.modifiers.new('skin', 'ARMATURE').object = rig
        obj.parent = rig
        return obj

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def restore(self, texture, template='template.blend'):
        output = self.root / f'out{len(list(self.root.glob("out*")))}'
        output.mkdir()
        config = output / 'args.json'
        config.write_text(json.dumps({'template': str(self.root / template), 'mesh': str(self.root / texture), 'out': str(output)}))
        run = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P',
                              '/engine/tools/anatomy/restore_rig.py', '--', str(config)], env={**os.environ, 'OMP_NUM_THREADS': '1'})
        return run.returncode, output

    def test_matching_surface_preserves_52_joints_and_weights(self):
        code, output = self.restore('texture0.glb')
        self.assertEqual(code, 0)
        metrics = json.loads((output / 'rig.json').read_text())
        self.assertEqual(metrics['joints'], 52)
        self.assertAlmostEqual(metrics['maxDiscardedWeight'], .1, places=5)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(output / 'mesh.glb'), disable_bone_shape=True)
        rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
        self.assertEqual(len(rig.data.bones), 60)
        for side in ('Left', 'Right'):
            for number in range(4):
                helper = rig.data.bones[f'aistudio:{side}ForeArmTwist{number}']
                self.assertEqual(helper.parent.name, f'mixamorig:{side}ForeArm')
        parts = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        self.assertEqual(len(parts), 2)
        body = next(obj for obj in parts if 'body' in obj.name.lower())
        clothing = next(obj for obj in parts if 'clothing' in obj.name.lower())
        self.assertEqual(body.get('skin_asset_license'), 'CC0')
        self.assertEqual(clothing.get('asset_license'), 'CC BY 3.0')
        self.assertEqual(clothing.get('asset_author'), 'example author')
        for obj in parts:
            self.assertTrue(obj.data.uv_layers.active)
            self.assertTrue(obj.data.materials)
            for vertex in obj.data.vertices:
                weights = [item.weight for item in vertex.groups if item.weight > 1e-6]
                self.assertLessEqual(len(weights), 4)
                self.assertAlmostEqual(sum(weights), 1.0, places=5)

    def test_reordered_surface_preserves_correspondence(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig_data = bpy.data.armatures.new('temp')
        rig = bpy.data.objects.new('temp', rig_data)
        bpy.context.scene.collection.objects.link(rig)
        obj = self.mesh('reordered', [(1, 0, 1), (0, 0, 1), (0, 0, 0), (1, 0, 0)], rig)
        clothing = self.mesh('clothing', [(2, 0, 0), (3, 0, 0), (3, 0, 1), (2, 0, 1)], rig)
        for part in (obj, clothing):
            part.modifiers.clear()
            part.parent = None
        bpy.data.objects.remove(rig, do_unlink=True)
        bpy.ops.export_scene.gltf(filepath=str(self.root / 'reordered.glb'), export_format='GLB')
        code, output = self.restore('reordered.glb')
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((output / 'rig.json').read_text())['triangles'], 4)

    def test_subdivided_surface_restores_uv_and_weights(self):
        bpy.ops.wm.open_mainfile(filepath=str(self.root / 'template.blend'))
        rig = bpy.data.objects['rig']
        body = bpy.data.objects['body']
        body.vertex_groups.new(name='visible').add(list(range(len(body.data.vertices))), 1.0, 'REPLACE')
        mask = body.modifiers.new('Hide helpers', 'MASK')
        mask.vertex_group = 'visible'
        for name in ('body', 'clothing'):
            prepare_hero_mesh(bpy.data.objects[name], rig)
        self.assertEqual([modifier.type for modifier in body.modifiers], ['MASK', 'SUBSURF', 'ARMATURE'])
        bpy.ops.wm.save_as_mainfile(filepath=str(self.root / 'subdiv.blend'))
        bpy.ops.export_scene.gltf(filepath=str(self.root / 'subdiv.glb'), export_format='GLB', export_apply=True, export_animations=False)
        code, output = self.restore('subdiv.glb', 'subdiv.blend')
        self.assertEqual(code, 0)
        metrics = json.loads((output / 'rig.json').read_text())
        self.assertGreater(metrics['vertices'], 8)
        self.assertGreater(metrics['triangles'], 4)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(output / 'mesh.glb'), disable_bone_shape=True)
        parts = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        self.assertEqual(len(parts), 2)
        for obj in parts:
            self.assertIsNotNone(obj.data.uv_layers.active)
            for vertex in obj.data.vertices:
                self.assertAlmostEqual(sum(group.weight for group in vertex.groups), 1.0, places=5)

    def test_missing_joint_is_rejected(self):
        bpy.ops.wm.open_mainfile(filepath=str(self.root / 'template.blend'))
        rig = bpy.data.objects['rig']
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        rig.data.edit_bones.remove(rig.data.edit_bones['mixamorig:LeftHandPinky3'])
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.wm.save_as_mainfile(filepath=str(self.root / 'missing.blend'))
        code, _ = self.restore('texture0.glb', 'missing.blend')
        self.assertNotEqual(code, 0)

    def test_changed_uv_is_rejected(self):
        code, _ = self.restore('texture1.glb')
        self.assertNotEqual(code, 0)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
