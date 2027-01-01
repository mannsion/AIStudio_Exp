"""CPU-only Blender integration tests for speech shape-key export."""
import json
import os
import subprocess
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import bpy
from io_scene_fbx import parse_fbx
from pxr import Usd, UsdSkel


class SpeechExportTests(unittest.TestCase):
    def assert_fbx_neutral_defaults(self, output):
        root, _ = parse_fbx.parse(str(output / 'person.fbx'))
        objects = next(item for item in root.elems if item.id == b'Objects')
        channels = [item for item in objects.elems if item.id == b'Deformer' and len(item.props) >= 3
                    and item.props[2] == b'BlendShapeChannel']
        self.assertTrue(channels, 'FBX has no blendshape channels')
        for channel in channels:
            default = next(item for item in channel.elems if item.id == b'DeformPercent')
            self.assertAlmostEqual(float(default.props[0]), 0., places=6, msg=str(channel.props[1]))

    def assert_fbx_shape_curve(self, output, take, name, expected):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        bpy.ops.import_scene.fbx(filepath=str(output / 'person.fbx'))
        curves = [curve for action in bpy.data.actions if action.name.endswith('|' + take)
                  for layer in action.layers for strip in layer.strips for bag in strip.channelbags
                  for curve in bag.fcurves if f'key_blocks["{name}"]' in curve.data_path]
        self.assertTrue(curves, f'FBX take {take} has no {name} curve')
        for curve in curves:
            first = curve.keyframe_points[0].co.x
            last = curve.keyframe_points[-1].co.x
            for position, value in expected:
                self.assertAlmostEqual(curve.evaluate(first + (last - first) * position), value, places=4)

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)
        for filename, shape in [('jaw.glb', 'Jaw_Open'), ('other.glb', 'smile'), ('gaze.glb', 'Jaw_Open')]:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            mesh = bpy.data.meshes.new('Face')
            mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [], [(0, 1, 2)])
            uv = mesh.uv_layers.new(name='UVMap')
            for item, value in zip(uv.data, ((0, 0), (1, 0), (0, 1))):
                item.uv = value
            obj = bpy.data.objects.new('Face', mesh)
            bpy.context.scene.collection.objects.link(obj)
            arm_data = bpy.data.armatures.new('Rig')
            arm = bpy.data.objects.new('Rig', arm_data)
            bpy.context.scene.collection.objects.link(arm)
            bpy.context.view_layer.objects.active = arm
            arm.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            bone = arm_data.edit_bones.new('mixamorig:Hips')
            bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
            bpy.ops.object.mode_set(mode='OBJECT')
            obj.parent = arm
            obj.modifiers.new('Armature', 'ARMATURE').object = arm
            obj.vertex_groups.new(name='mixamorig:Hips').add([0, 1, 2], 1.0, 'REPLACE')
            obj.shape_key_add(name='Basis')
            key = obj.shape_key_add(name=shape)
            key.value = 0.0
            key.data[2].co.z += .2
            if filename == 'gaze.glb':
                for index, name in enumerate(('__eyeArc_eyeLookDownRight_025', '__eyeCross_eyeLookInLeft_eyeLookDownLeft_025_025')):
                    gaze = obj.shape_key_add(name=name)
                    gaze.data[1].co.y += .05 * (index + 1)
            clothing_mesh = bpy.data.meshes.new('Clothing')
            clothing_mesh.from_pydata([(0, -.05, 0), (1, -.05, 0), (0, -.05, 1)], [], [(0, 1, 2)])
            clothing = bpy.data.objects.new('Clothing', clothing_mesh)
            bpy.context.scene.collection.objects.link(clothing)
            clothing['asset_license'] = 'CC0'
            clothing['asset_author'] = 'sample author'
            clothing.parent = arm
            clothing.modifiers.new('Armature', 'ARMATURE').object = arm
            clothing.vertex_groups.new(name='mixamorig:Hips').add([0, 1, 2], 1.0, 'REPLACE')
            bpy.ops.export_scene.gltf(filepath=str(cls.path / filename), export_format='GLB', export_extras=True)
            if filename in ('jaw.glb', 'gaze.glb'):
                bpy.context.scene.render.fps = 30
                if filename == 'gaze.glb':
                    for name in ('__eyeArc_eyeLookDownRight_025', '__eyeCross_eyeLookInLeft_eyeLookDownLeft_025_025'):
                        shape_key = obj.data.shape_keys.key_blocks[name]
                        for frame, value in ((1, .25), (31, .75)):
                            shape_key.value = value
                            shape_key.keyframe_insert('value', frame=frame)
                pose = arm.pose.bones['mixamorig:Hips']
                pose.rotation_mode = 'QUATERNION'
                pose.rotation_quaternion = (1, 0, 0, 0)
                pose.keyframe_insert(data_path='rotation_quaternion', frame=1)
                pose.rotation_quaternion = (.70710678, 0, 0, .70710678)
                pose.keyframe_insert(data_path='rotation_quaternion', frame=31)
                clip = 'gaze-body.glb' if filename == 'gaze.glb' else 'body.glb'
                bpy.ops.export_scene.gltf(filepath=str(cls.path / clip), export_format='GLB', export_animations=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def export(self, mesh, names, frames, body=None, clip_channels=None, clip_file='body.glb'):
        output = self.path / f'out{len(list(self.path.glob("out*")))}'
        output.mkdir()
        curves = output / 'curves.json'
        curves.write_text(json.dumps({'fps': 60, 'names': names, 'frames': frames}))
        args = output / 'args.json'
        args.write_text(json.dumps({'mesh': str(self.path / mesh), 'out': str(output),
                                    'lines': [{'name': 'speech', 'curves': str(curves), **({'body': body} if body is not None else {})}],
                                    'clips': [{'name': 'body', 'file': str(self.path / clip_file),
                                               **({'faceChannels': clip_channels} if clip_channels else {})}]}))
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1',
                                 '-P', '/engine/tools/export_person.py', '--', str(args)],
                                env={**os.environ, 'OMP_NUM_THREADS': '1'})
        return result.returncode, output

    def test_case_and_punctuation_match_reaches_export(self):
        code, output = self.export('jaw.glb', ['jawOpen'], [[.35], [.8]])
        self.assertEqual(code, 0)
        metrics = json.loads((output / 'export.json').read_text())
        self.assertEqual(metrics['lineCoverage']['speech'], {'matched': 1, 'total': 1, 'missing': []})
        self.assertTrue((output / 'person.glb').is_file())
        raw = (output / 'person.glb').read_bytes()
        length = struct.unpack_from('<I', raw, 12)[0]
        gltf = json.loads(raw[20:20 + length])
        face_defaults = [mesh['weights'][index] for mesh in gltf.get('meshes', [])
                         for index, name in enumerate(mesh.get('extras', {}).get('targetNames', [])) if name == 'Jaw_Open']
        self.assertEqual(face_defaults, [0.0], 'Speech must not leak its first frame into neutral defaults')
        bpy.ops.wm.open_mainfile(filepath=str(output / 'master.blend'))
        action = bpy.data.actions.get('speech')
        self.assertIsNotNone(action)
        curves = [curve for layer in action.layers for strip in layer.strips
                  for bag in strip.channelbags for curve in bag.fcurves]
        self.assertEqual(len(curves), 1)
        self.assertIn('Jaw_Open', curves[0].data_path)
        self.assertAlmostEqual(curves[0].keyframe_points[1].co.y, .8, places=5)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(output / 'person.glb'))
        imported = [curve for action in bpy.data.actions for layer in action.layers
                    for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves
                    if 'Jaw_Open' in curve.data_path]
        self.assertTrue(imported, 'Exported GLB has no jaw morph animation')
        self.assertAlmostEqual(imported[0].keyframe_points[0].co.y, .35, places=5)
        self.assertAlmostEqual(imported[0].keyframe_points[-1].co.y, .8, places=5)
        body = [curve for action in bpy.data.actions for layer in action.layers
                for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves
                if 'rotation_quaternion' in curve.data_path]
        self.assertTrue(body, 'Exported GLB has no body animation')
        duration = (body[0].keyframe_points[-1].co.x - body[0].keyframe_points[0].co.x) / bpy.context.scene.render.fps
        self.assertAlmostEqual(duration, 1.0, places=2)
        self.assert_fbx_shape_curve(output, 'speech', 'Jaw_Open', [(0., .35), (1., .8)])
        self.assert_fbx_neutral_defaults(output)

    def test_derived_gaze_keeps_distinct_clip_and_speech_values(self):
        names = ['jawOpen', '__eyeArc_eyeLookDownRight_025', '__eyeCross_eyeLookInLeft_eyeLookDownLeft_025_025']
        frames = [[0., 0., 0.], [.2, .7, .4], [.4, .9, .8]]
        code, output = self.export('gaze.glb', names, frames, body='body', clip_channels=names[1:], clip_file='gaze-body.glb')
        self.assertEqual(code, 0)
        for name, middle, end in ((names[1], .7, .9), (names[2], .4, .8)):
            self.assert_fbx_shape_curve(output, 'speech', name, [(0., 0.), (.5, middle), (1., end)])
            self.assert_fbx_shape_curve(output, 'body', name, [(0., .25), (.5, .5), (1., .75)])
        self.assert_fbx_neutral_defaults(output)

    def test_speech_combines_looped_body_and_face(self):
        frames = [[.8 * i / 150] for i in range(151)]
        code, output = self.export('jaw.glb', ['jawOpen'], frames, body='body')
        self.assertEqual(code, 0)
        binary = (output / 'person.glb').read_bytes()
        json_length = struct.unpack_from('<I', binary, 12)[0]
        gltf = json.loads(binary[20:20 + json_length])
        takes = [item for item in gltf.get('animations', []) if item.get('name') == 'speech']
        self.assertEqual(len(takes), 1, 'Speech must export as one combined take')
        for sampler in takes[0]['samplers']:
            accessor = gltf['accessors'][sampler['input']]
            view = gltf['bufferViews'][accessor['bufferView']]
            offset = 20 + json_length + 8 + view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
            self.assertAlmostEqual(struct.unpack_from('<f', binary, offset)[0], 0., places=6,
                                   msg='Speech animation must start with its audio at time zero')
        clothing_node = next(node for node in gltf['nodes'] if 'Clothing' in node.get('name', ''))
        self.assertEqual(clothing_node['extras']['asset_license'], 'CC0')
        self.assertEqual(clothing_node['extras']['asset_author'], 'sample author')
        paths = {channel['target']['path'] for channel in takes[0]['channels']}
        self.assertIn('weights', paths)
        self.assertIn('rotation', paths)
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(output / 'person-usd-takes.zip') as package:
                manifest = json.loads(package.read('manifest.json'))
                package.extractall(folder)
            item = next(item for item in manifest['takes'] if item['name'] == 'speech')
            self.assertEqual(item['startFrame'], 0)
            stage = Usd.Stage.Open(str(Path(folder) / item['file']))
            animation = next(UsdSkel.Animation(prim) for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation))
            names = list(animation.GetBlendShapesAttr().Get() or [])
            index = names.index('Jaw_Open')
            self.assertAlmostEqual(animation.GetBlendShapeWeightsAttr().Get(0)[index], 0., places=5)
            self.assertAlmostEqual(animation.GetBlendShapeWeightsAttr().Get(150)[index], .8, places=4)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(output / 'person.glb'), disable_bone_shape=True)
        meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
        self.assertEqual(len(meshes), 2, 'Skinned body and clothing must both survive export')
        self.assertTrue(all(any(mod.type == 'ARMATURE' for mod in obj.modifiers) for obj in meshes))
        actions = list(bpy.data.actions)
        speech = [action for action in actions if 'speech' in action.name.lower()]
        curves = [curve for action in speech for layer in action.layers for strip in layer.strips
                  for bag in strip.channelbags for curve in bag.fcurves]
        face = [curve for curve in curves if 'Jaw_Open' in curve.data_path]
        body = [curve for curve in curves if 'rotation_quaternion' in curve.data_path]
        self.assertTrue(face, 'Exported speech has no facial animation')
        self.assertTrue(body, 'Exported speech has no body animation')
        fps = bpy.context.scene.render.fps
        self.assertAlmostEqual((face[0].keyframe_points[-1].co.x - face[0].keyframe_points[0].co.x) / fps, 2.5, places=2)
        self.assertAlmostEqual((body[0].keyframe_points[-1].co.x - body[0].keyframe_points[0].co.x) / fps, 2.5, places=2)
        first = body[0].keyframe_points[0].co.x
        self.assertTrue(any(abs(curve.evaluate(first + .5 * fps) - curve.evaluate(first)) > .05 for curve in body))
        for curve in body:
            self.assertAlmostEqual(curve.evaluate(first + .5 * fps), curve.evaluate(first + 1.5 * fps), places=2)
        self.assertTrue(any('body' in action.name.lower() for action in actions), 'Original body clip was lost')
        self.assert_fbx_shape_curve(output, 'speech', 'Jaw_Open', [(0., 0.), (.5, .4), (1., .8)])
        self.assert_fbx_shape_curve(output, 'body', 'Jaw_Open', [(0., 0.), (.5, 0.), (1., 0.)])
        self.assert_fbx_neutral_defaults(output)

    def test_missing_associated_body_fails(self):
        code, _ = self.export('jaw.glb', ['jawOpen'], [[0], [1]], body='missing')
        self.assertNotEqual(code, 0)

    def test_empty_curves_fail(self):
        code, _ = self.export('jaw.glb', [], [])
        self.assertNotEqual(code, 0)

    def test_no_matching_targets_fail(self):
        code, _ = self.export('other.glb', ['jawOpen'], [[0], [1]])
        self.assertNotEqual(code, 0)

    def test_missing_jaw_fails_even_when_other_channel_matches(self):
        code, _ = self.export('other.glb', ['jawOpen', 'smile'], [[0, 0], [1, 1]])
        self.assertNotEqual(code, 0)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SpeechExportTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
