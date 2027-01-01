"""Exercise named clip inspection with both body and facial animation."""
import json
import os
import subprocess
import struct
import tempfile
import unittest
import wave
from pathlib import Path

import bpy
import numpy as np


class ClipSheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.render.fps = 60
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, location=(0, 0, 1))
        body = bpy.context.object
        body.name = 'Body'
        body.shape_key_add(name='Basis')
        jaw = body.shape_key_add(name='jawOpen')
        jaw.value = 0.
        for point in jaw.data:
            if point.co.z > .3:
                point.co.x += .2
        rig_data = bpy.data.armatures.new('Rig')
        rig = bpy.data.objects.new('Rig', rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bone = rig_data.edit_bones.new('mixamorig:Hips')
        bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
        head = rig_data.edit_bones.new('mixamorig:Head')
        head.head, head.tail, head.parent = (0, 0, 1), (0, 0, 2), bone
        bpy.ops.object.mode_set(mode='OBJECT')
        body.parent = rig
        body.modifiers.new('Armature', 'ARMATURE').object = rig
        body.vertex_groups.new(name='mixamorig:Hips').add(list(range(len(body.data.vertices))), 1., 'REPLACE')
        body.vertex_groups.new(name='mixamorig:Head').add(list(range(len(body.data.vertices))), 1., 'REPLACE')
        for name, peak in (('greeting', 1.), ('other', .25)):
            keys = body.data.shape_keys
            for frame, value in ((1, 0.), (5, peak), (9, 0.)):
                jaw.value = value
                jaw.keyframe_insert(data_path='value', frame=frame)
            action = keys.animation_data.action
            keys.animation_data.action = None
            # Preserve tracks created for earlier takes while making the next.
            track = keys.animation_data.nla_tracks.new()
            track.name = name
            track.strips.new(name, 1, action)
            pose = rig.pose.bones['mixamorig:Hips']
            pose.rotation_mode = 'QUATERNION'
            for frame, value in ((1, (1, 0, 0, 0)), (9, (.98, 0, 0, .2 * peak))):
                pose.rotation_quaternion = value
                pose.keyframe_insert(data_path='rotation_quaternion', frame=frame)
                head_pose = rig.pose.bones['mixamorig:Head']
                head_pose.rotation_mode = 'QUATERNION'
                # The bone's local Y axis is its vertical (yaw) axis.
                head_pose.rotation_quaternion = (value[0], 0, value[3], 0)
                head_pose.keyframe_insert(data_path='rotation_quaternion', frame=frame)
            action = rig.animation_data.action
            rig.animation_data.action = None
            track = rig.animation_data.nla_tracks.new()
            track.name = name
            track.strips.new(name, 1, action)
        bpy.context.scene.frame_set(1)
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'clip.glb'), export_format='GLB', export_animations=True,
                                  export_animation_mode='NLA_TRACKS')
        for data in (rig.animation_data, body.data.shape_keys.animation_data):
            for track in list(data.nla_tracks):
                if track.name != 'greeting':
                    data.nla_tracks.remove(track)
        bpy.ops.export_scene.gltf(filepath=str(cls.path / 'single.glb'), export_format='GLB', export_animations=True,
                                  export_animation_mode='NLA_TRACKS')
        with wave.open(str(cls.path / 'line.wav'), 'wb') as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24000)
            audio.writeframes(struct.pack('<3200h', *([1000] * 3200)))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def render(self, take, follow=False, video=False):
        out = self.path / ('out-' + take + ('-follow' if follow else '') + ('-video' if video else ''))
        out.mkdir()
        args = out / 'args.json'
        args.write_text(json.dumps({'clip': str(self.path / 'clip.glb'), 'out': str(out), 'take': take, 'head': True,
                                    'headFollow': follow, 'video': video, 'audio': str(self.path / 'line.wav'), 'frames': 3}))
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1',
                                 '-P', '/engine/tools/clip_sheet.py', '--', str(args)], env={**os.environ, 'OMP_NUM_THREADS': '1'})
        return result.returncode, out

    def test_named_take_renders_animated_head_and_body(self):
        code, out = self.render('greeting')
        self.assertEqual(code, 0)
        info = json.loads((out / 'clip.json').read_text())
        self.assertEqual(info['take'], 'greeting')
        self.assertGreater(info['morphTracks'], 0)
        self.assertEqual(len(info['files']), 6)
        self.assertEqual(len(info['headFiles']), 3)
        self.assertGreater(info['sampleSeconds'][-1], 0)
        images = [bpy.data.images.load(path, check_existing=False) for path in info['headFiles'][:2]]
        pixels = [np.asarray(image.pixels[:]) for image in images]
        self.assertGreater(np.mean(np.abs(pixels[0] - pixels[1])), .001)

    def test_unknown_take_is_rejected(self):
        code, _ = self.render('missing')
        self.assertNotEqual(code, 0)

    def test_single_clip_head_and_body_share_animated_samples(self):
        out = self.path / 'out-single'
        out.mkdir()
        args = out / 'args.json'
        args.write_text(json.dumps({'clip': str(self.path / 'single.glb'), 'out': str(out), 'head': True, 'headFollow': True, 'frames': 3}))
        result = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', '/engine/tools/clip_sheet.py', '--', str(args)], env={**os.environ, 'OMP_NUM_THREADS': '1'})
        self.assertEqual(result.returncode, 0)
        info = json.loads((out / 'clip.json').read_text())
        self.assertEqual((len(info['files']), len(info['headFiles']), len(info['sampleSeconds'])), (6, 3, 3))
        images = [bpy.data.images.load(path, check_existing=False) for path in info['headFiles'][:2]]
        self.assertGreater(np.mean(np.abs(np.asarray(images[0].pixels[:]) - np.asarray(images[1].pixels[:]))), .001)

    def test_other_take_is_selectable(self):
        code, out = self.render('other')
        self.assertEqual(code, 0)
        info = json.loads((out / 'clip.json').read_text())
        self.assertEqual(info['take'], 'other')
        self.assertGreater(info['morphTracks'], 0)
        self.assertEqual(len(info['headFiles']), 3)

    def test_head_follow_video_has_audio_and_tracks_the_head(self):
        baseline_code, baseline = self.render('greeting', follow=True)
        self.assertEqual(baseline_code, 0)
        code, out = self.render('greeting', follow=True, video=True)
        self.assertEqual(code, 0)
        info = json.loads((out / 'clip.json').read_text())
        self.assertTrue(info['headFollow'])
        self.assertGreater(np.linalg.norm(np.asarray(info['headDirections'][0]) - np.asarray(info['headDirections'][-1])), .05)
        self.assertEqual(info['video']['audioCodec'], 'AAC')
        self.assertEqual(info['video']['lightingMode'], 'soft-studio')
        self.assertEqual(info['video']['sunAngleDegrees'], 25)
        baseline_info = json.loads((baseline / 'clip.json').read_text())
        for category in ('headFiles', 'files'):
            pictures = [bpy.data.images.load(path, check_existing=False) for path in (info[category][0], baseline_info[category][0])]
            self.assertTrue(np.array_equal(np.asarray(pictures[0].pixels[:]), np.asarray(pictures[1].pixels[:])),
                            'Video-only lighting must not alter the diagnostic sheets')
        self.assertLess(abs(info['video']['frames'] / info['video']['fps'] - info['video']['audioDuration']), 1 / info['video']['fps'])
        video = Path(info['video']['file']).read_bytes()
        self.assertIn(b'vide', video)
        self.assertIn(b'soun', video)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ClipSheetTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
