"""Round-trip a clip's body corrective together with skeletal and facial data."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import bpy
from io_scene_fbx import parse_fbx
from pxr import Usd, UsdSkel

sys.path.insert(0, '/engine/tools')
sys.path.insert(0, '/engine')
from export.correctives import map_surface


def curves(action):
    return [curve for layer in action.layers for strip in layer.strips
            for bag in strip.channelbags for curve in bag.fcurves]


class CorrectiveExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        mesh = bpy.data.meshes.new('Body')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [], [(0, 1, 2)])
        uv = mesh.uv_layers.new(name='UVMap')
        for loop, coordinate in zip(uv.data, ((0, 0), (1, 0), (0, 1))):
            loop.uv = coordinate
        body = bpy.data.objects.new('Body', mesh)
        bpy.context.scene.collection.objects.link(body)
        rig_data = bpy.data.armatures.new('Rig')
        rig = bpy.data.objects.new('Rig', rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bone = rig_data.edit_bones.new('mixamorig:Hips')
        bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        body.parent = rig
        body.modifiers.new('Armature', 'ARMATURE').object = rig
        body.vertex_groups.new(name='mixamorig:Hips').add([0, 1, 2], 1., 'REPLACE')
        body.shape_key_add(name='Basis')
        face = body.shape_key_add(name='jawOpen')
        face.value = 0.
        face.data[2].co.z += .1
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'master.glb'), export_format='GLB')
        for item in uv.data:
            item.uv.x *= .75
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'wrong-uv.glb'), export_format='GLB')
        for loop, coordinate in zip(uv.data, ((0, 0), (1, 0), (0, 1))):
            loop.uv = coordinate
        basis = body.data.shape_keys.key_blocks['Basis']
        basis.data[1].co.x = 1.1
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'wrong-position.glb'), export_format='GLB')
        basis.data[1].co.x = 1.0
        pose = rig.pose.bones['mixamorig:Hips']
        pose.rotation_mode = 'QUATERNION'
        for frame, value in ((1, (1, 0, 0, 0)), (9, (.9659258, 0, .258819, 0))):
            pose.rotation_quaternion = value
            pose.keyframe_insert(data_path='rotation_quaternion', frame=frame)
        bpy.context.scene.frame_set(1)
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'plain.glb'), export_format='GLB', export_animations=True)
        rig.animation_data_clear()
        pose.rotation_quaternion = (1, 0, 0, 0)
        key = body.shape_key_add(name='__knee_fixture_0000')
        key.value = 0.
        key.data[1].co.y += .15
        for frame, value in ((1, 0.), (5, 1.), (9, 0.)):
            key.value = value
            key.keyframe_insert(data_path='value', frame=frame)
        keys = body.data.shape_keys
        key_action = keys.animation_data.action
        keys.animation_data.action = None
        keys.animation_data.nla_tracks.new().name = 'crouch'
        keys.animation_data.nla_tracks[-1].strips.new('crouch', 1, key_action)
        for frame, value in ((1, (1, 0, 0, 0)), (9, (.9238795, 0, 0, .3826834))):
            pose.rotation_quaternion = value
            pose.keyframe_insert(data_path='rotation_quaternion', frame=frame)
        rig_action = rig.animation_data.action
        rig.animation_data.action = None
        rig.animation_data.nla_tracks.new().name = 'crouch'
        rig.animation_data.nla_tracks[-1].strips.new('crouch', 1, rig_action)
        bpy.context.scene.frame_set(1)
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'clip.glb'), export_format='GLB',
                                  export_animations=True, export_animation_mode='NLA_TRACKS')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def export(self, master):
        output = self.path / f'output-{master}'
        output.mkdir()
        args = output / 'args.json'
        args.write_text(json.dumps({'mesh': str(self.path / (master + '.glb')), 'out': str(output), 'height': 1.,
                                    'clips': [{'name': 'crouch', 'file': str(self.path / 'clip.glb')},
                                              {'name': 'walk', 'file': str(self.path / 'plain.glb')}]}))
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1',
                                 '-P', '/engine/tools/export_person.py', '--', str(args)],
                                env={**os.environ, 'OMP_NUM_THREADS': '1'})
        return result.returncode, output

    def test_corrective_and_skeleton_share_the_exported_take(self):
        code, output = self.export('master')
        self.assertEqual(code, 0)
        raw = (output / 'person.glb').read_bytes()
        length = struct.unpack_from('<I', raw, 12)[0]
        gltf = json.loads(raw[20:20 + length])
        defaults = [(name, mesh.get('weights', [])[index]) for mesh in gltf.get('meshes', [])
                    for index, name in enumerate(mesh.get('extras', {}).get('targetNames', []))
                    if name.startswith('__knee_')]
        self.assertTrue(defaults)
        self.assertTrue(all(value == 0 for _, value in defaults))
        takes = [item for item in gltf.get('animations', []) if item.get('name') == 'crouch']
        self.assertEqual(len(takes), 1)
        paths = {channel['target']['path'] for channel in takes[0]['channels']}
        self.assertTrue({'weights', 'rotation'}.issubset(paths))
        other = [item for item in gltf.get('animations', []) if item.get('name') == 'walk']
        self.assertEqual(len(other), 1)
        self.assertIn('rotation', {channel['target']['path'] for channel in other[0]['channels']})
        self.assertNotIn('weights', {channel['target']['path'] for channel in other[0]['channels']})
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(output / 'person-usd-takes.zip') as package:
                self.assertIsNone(package.testzip())
                manifest = json.loads(package.read('manifest.json'))
                package.extractall(folder)
            self.assertEqual([item['name'] for item in manifest['takes']], ['crouch', 'walk'])
            maxima, rotations = {}, {}
            for item in manifest['takes']:
                stage = Usd.Stage.Open(str(Path(folder) / item['file']))
                animation = next(UsdSkel.Animation(prim) for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation))
                names = list(animation.GetBlendShapesAttr().Get() or [])
                index = names.index('__knee_fixture_0000')
                attr = animation.GetBlendShapeWeightsAttr()
                maxima[item['name']] = max(float(attr.Get(time)[index]) for time in attr.GetTimeSamples())
                rotations[item['name']] = animation.GetRotationsAttr().Get(item['endFrame'])
            self.assertGreater(maxima['crouch'], .9)
            self.assertAlmostEqual(maxima['walk'], 0., places=6)
            self.assertNotEqual(rotations['crouch'], rotations['walk'], 'USD takes must retain their own skeletal motion')
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        bpy.ops.import_scene.gltf(filepath=str(output / 'person.glb'), disable_bone_shape=True)
        body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.data.shape_keys)
        self.assertIn('jawOpen', body.data.shape_keys.key_blocks)
        self.assertIn('__knee_fixture_0000', body.data.shape_keys.key_blocks)
        found = [curve for action in bpy.data.actions for curve in curves(action) if '__knee_fixture_0000' in curve.data_path]
        self.assertTrue(found)
        self.assertAlmostEqual(found[0].evaluate(1), 0., places=4)
        self.assertAlmostEqual(found[0].evaluate(5), 1., places=4)
        self.assertAlmostEqual(found[0].evaluate(9), 0., places=4)
        bone = [curve for action in bpy.data.actions for curve in curves(action)
                if 'rotation_quaternion' in curve.data_path]
        self.assertTrue(any(abs(curve.evaluate(9) - curve.evaluate(1)) > .05 for curve in bone))
        bpy.ops.wm.open_mainfile(filepath=str(output / 'master.blend'))
        rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
        strip = next(track for track in rig.animation_data.nla_tracks if track.name == 'crouch').strips[0]
        self.assertIsNotNone(strip.action_slot)
        self.assertGreater(strip.frame_end - strip.frame_start, 1)
        body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.data.shape_keys)
        self.assertTrue(any(track.name == 'crouch' for track in body.data.shape_keys.animation_data.nla_tracks))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        bpy.ops.import_scene.fbx(filepath=str(output / 'person.fbx'))
        fbx = [curve for action in bpy.data.actions if 'crouch' in action.name.lower()
               for curve in curves(action) if '__knee_fixture_0000' in curve.data_path]
        self.assertTrue(fbx, 'FBX reimport lost the corrective animation')
        self.assertGreater(max(point.co.y for point in fbx[0].keyframe_points), .9)
        self.assertLess(min(point.co.y for point in fbx[0].keyframe_points), .1)

    def test_different_uv_surface_is_rejected(self):
        code, _ = self.export('wrong-uv')
        self.assertNotEqual(code, 0)

    def test_facial_cues_preserve_bones_and_existing_knee_animation(self):
        work = self.path / 'facial-cues'
        work.mkdir()
        cue = work / 'cues.json'
        cue.write_text(json.dumps({'fps': 60, 'names': ['jawOpen'], 'frames': [[0.], [.5], [1.], [.5], [0.]]}))
        code = f"import sys,json; sys.path.insert(0, '/engine/tools'); from correctives.facial_cues import compose; compose({str(self.path / 'clip.glb')!r}, json.load(open({str(cue)!r})), {str(work / 'clip.glb')!r})"
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', code], env={**os.environ, 'OMP_NUM_THREADS': '1'}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        def inspect(path):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.render.fps = 60
            bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
            found = [curve for action in bpy.data.actions for curve in curves(action)]
            bone = [curve for curve in found if 'rotation_quaternion' in curve.data_path]
            knee = [curve for curve in found if '__knee_fixture_0000' in curve.data_path]
            face = [curve for curve in found if 'jawOpen' in curve.data_path]
            return ([tuple(round(curve.evaluate(frame), 5) for frame in (1, 5, 9)) for curve in bone],
                    [tuple(round(curve.evaluate(frame), 5) for frame in (1, 5, 9)) for curve in knee],
                    [max(point.co.y for point in curve.keyframe_points) for curve in face])
        before, after = inspect(self.path / 'clip.glb'), inspect(work / 'clip.glb')
        self.assertEqual(before[:2], after[:2], 'body or knee animation changed')
        self.assertTrue(after[2] and max(after[2]) > .9, 'facial cues were lost')
        out = work / 'export'
        out.mkdir()
        args = work / 'export.json'
        args.write_text(json.dumps({'mesh': str(self.path / 'master.glb'), 'out': str(out), 'height': 1., 'clips': [{'name': 'crouch', 'file': str(work / 'clip.glb'), 'faceChannels': ['jawOpen']}]}))
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', '/engine/tools/export_person.py', '--', str(args)], env={**os.environ, 'OMP_NUM_THREADS': '1'}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        exported = inspect(out / 'person.glb')
        self.assertEqual(before[:2], exported[:2], 'export changed body or knee animation')
        self.assertTrue(exported[2] and max(exported[2]) > .9, 'export lost facial cues')
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        bpy.ops.import_scene.fbx(filepath=str(out / 'person.fbx'))
        fbx = [curve for action in bpy.data.actions for curve in curves(action)]
        for key in ('jawOpen', '__knee_fixture_0000'):
            self.assertTrue(any(key in curve.data_path and max(point.co.y for point in curve.keyframe_points) > .9 for curve in fbx), f'FBX lost {key}')
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(out / 'person-usd-takes.zip') as package:
                manifest = json.loads(package.read('manifest.json'))
                package.extractall(folder)
            stage = Usd.Stage.Open(str(Path(folder) / manifest['takes'][0]['file']))
            animation = next(UsdSkel.Animation(prim) for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation))
            names = list(animation.GetBlendShapesAttr().Get() or [])
            attr = animation.GetBlendShapeWeightsAttr()
            for key in ('jawOpen', '__knee_fixture_0000'):
                index = names.index(key)
                self.assertGreater(max(float(attr.Get(time)[index]) for time in attr.GetTimeSamples()), .9, f'USD lost {key}')

    def test_different_neutral_position_is_rejected(self):
        code, _ = self.export('wrong-position')
        self.assertNotEqual(code, 0)

    def test_speech_composes_corrective_and_body_across_formats(self):
        output = self.path / 'output-guarded-composition'
        output.mkdir()
        curves_path = output / 'curves.json'
        curves_path.write_text(json.dumps({'fps': 60, 'names': ['jawOpen'],
                                           'frames': [[index / 16] for index in range(17)]}))
        args = output / 'args.json'
        args.write_text(json.dumps({'mesh': str(self.path / 'master.glb'), 'out': str(output), 'height': 1.,
                                    'clips': [{'name': 'crouch', 'file': str(self.path / 'clip.glb')},
                                              {'name': 'walk', 'file': str(self.path / 'plain.glb')}],
                                    'lines': [{'name': 'speech', 'body': 'crouch', 'curves': str(curves_path)}]}))
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1',
                                 '-P', '/engine/tools/export_person.py', '--', str(args)],
                                env={**os.environ, 'OMP_NUM_THREADS': '1'}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        raw = (output / 'person.glb').read_bytes()
        length = struct.unpack_from('<I', raw, 12)[0]
        gltf = json.loads(raw[20:20 + length])
        for mesh in gltf.get('meshes', []):
            self.assertTrue(all(abs(value) < 1e-7 for value in mesh.get('weights', [])))
        root, _ = parse_fbx.parse(str(output / 'person.fbx'))
        objects = next(item for item in root.elems if item.id == b'Objects')
        for item in objects.elems:
            if item.id == b'Deformer' and len(item.props) >= 3 and item.props[2] == b'BlendShapeChannel':
                default = next(child for child in item.elems if child.id == b'DeformPercent')
                self.assertAlmostEqual(float(default.props[0]), 0., places=6)
        for kind in ('blend', 'glb', 'fbx'):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.render.fps = 60
            if kind == 'blend':
                bpy.ops.wm.open_mainfile(filepath=str(output / 'master.blend'))
            elif kind == 'glb':
                bpy.ops.import_scene.gltf(filepath=str(output / 'person.glb'), disable_bone_shape=True)
            else:
                bpy.ops.import_scene.fbx(filepath=str(output / 'person.fbx'))
            actions = [action for action in bpy.data.actions if 'speech' in action.name.lower()]
            found = [curve for action in actions for curve in curves(action)]
            for key in ('jawOpen', '__knee_fixture_0000'):
                matches = [curve for curve in found if key in curve.data_path]
                self.assertTrue(matches, f'{kind} speech lost {key}')
                self.assertGreater(max(point.co.y for curve in matches for point in curve.keyframe_points), .9)
            if kind == 'fbx':
                walk = [curve for action in bpy.data.actions if 'walk' in action.name.lower()
                        for curve in curves(action) if any(key in curve.data_path for key in ('jawOpen', '__knee_fixture_0000'))]
                self.assertTrue(walk, 'FBX walk has no shape curves to inspect')
                self.assertTrue(all(abs(point.co.y) < 1e-6 for curve in walk for point in curve.keyframe_points),
                                'FBX walk inherited speech or corrective weights')
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(output / 'person-usd-takes.zip') as package:
                manifest = json.loads(package.read('manifest.json'))
                package.extractall(folder)
            take = next(item for item in manifest['takes'] if item['name'] == 'speech')
            stage = Usd.Stage.Open(str(Path(folder) / take['file']))
            animation = next(UsdSkel.Animation(prim) for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation))
            names = list(animation.GetBlendShapesAttr().Get() or [])
            for key in ('jawOpen', '__knee_fixture_0000'):
                index = names.index(key)
                values = animation.GetBlendShapeWeightsAttr()
                self.assertGreater(max(float(values.Get(time)[index]) for time in values.GetTimeSamples()), .9)
            walk = next(item for item in manifest['takes'] if item['name'] == 'walk')
            stage = Usd.Stage.Open(str(Path(folder) / walk['file']))
            animation = next(UsdSkel.Animation(prim) for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation))
            names = list(animation.GetBlendShapesAttr().Get() or [])
            values = animation.GetBlendShapeWeightsAttr()
            for key in ('jawOpen', '__knee_fixture_0000'):
                index = names.index(key)
                self.assertTrue(all(abs(float(values.Get(time)[index])) < 1e-6 for time in values.GetTimeSamples()))

    def test_swapped_uv_seam_corners_are_rejected(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new('Seam')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [], [(0, 1, 2), (0, 2, 3)])
        uv = mesh.uv_layers.new(name='UVMap')
        values = ((.1, .1), (.4, .1), (.4, .4), (.7, .7), (.4, .4), (.1, .4))
        for loop, value in zip(uv.data, values):
            loop.uv = value
        source = bpy.data.objects.new('Source', mesh)
        target = bpy.data.objects.new('Target', mesh.copy())
        target_uv = target.data.uv_layers.active.data
        target_uv[0].uv, target_uv[3].uv = values[3], values[0]
        with self.assertRaisesRegex(ValueError, 'UV corners'):
            map_surface(source, target)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CorrectiveExportTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
