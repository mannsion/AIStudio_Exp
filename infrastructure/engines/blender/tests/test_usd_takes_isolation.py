"""USD takes must remain isolated after glTF's NLA export sampling."""
import json
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import bpy
from pxr import Usd, UsdSkel

sys.path[:0] = ['/engine', '/engine/tools']
from export import usd_takes
from shoulder_recipe import NEUTRAL_TRACK, ensure_neutral_track


class UsdTakeIsolationTests(unittest.TestCase):
    def test_gltf_sampling_does_not_leak_another_take(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.fps = 30
        mesh = bpy.data.meshes.new('body')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [], [(0, 1, 2)])
        body = bpy.data.objects.new('body', mesh)
        scene.collection.objects.link(body)
        uv = mesh.uv_layers.new()
        for index, value in enumerate(((0, 0), (1, 0), (0, 1))):
            uv.data[index].uv = value
        data = bpy.data.armatures.new('rig')
        rig = bpy.data.objects.new('rig', data)
        scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bone = data.edit_bones.new('mixamorig:Hips')
        bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        body.parent = rig
        body.modifiers.new('skin', 'ARMATURE').object = rig
        body.vertex_groups.new(name='mixamorig:Hips').add([0, 1, 2], 1., 'REPLACE')
        body.shape_key_add(name='Basis')
        keys = body.data.shape_keys
        names = ('__shoulder_first_0000', '__shoulder_second_0000')
        for index, name in enumerate(names):
            block = body.shape_key_add(name=name)
            block.data[1].co.y += .1 + index * .05
            for frame, value in ((1, .2), (5, .8), (9, .6)):
                block.value = value
                block.keyframe_insert('value', frame=frame)
            action = keys.animation_data.action
            keys.animation_data.action = None
            track = keys.animation_data.nla_tracks.new()
            track.name = ('first', 'second')[index]
            strip = track.strips.new(track.name, 1, action)
            strip.extrapolation = 'NOTHING'
            block.value = 0
        ensure_neutral_track(keys, names)
        defaults = {body: {name: 0. for name in names}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene.frame_set(0)
            # The GLB path removes the live shoulder recipe and its neutral
            # track after saving master.blend, before sampling NLA tracks.
            keys.animation_data.nla_tracks.remove(keys.animation_data.nla_tracks[NEUTRAL_TRACK])
            bpy.ops.export_scene.gltf(filepath=str(root / 'preview.glb'), export_format='GLB',
                                      export_animations=True, export_animation_mode='NLA_TRACKS',
                                      export_nla_strips=True, export_current_frame=True, export_morph=True)
            # Model glTF sampling leaving both actions' peak values in Blender's
            # evaluated animation state before the USD take switch.
            scene.frame_set(5)
            self.assertGreater(keys.key_blocks[names[0]].value, .5)
            self.assertGreater(keys.key_blocks[names[1]].value, .5)
            package = root / 'takes.zip'
            class EvaluatedScene:
                def __getattr__(self, name):
                    return getattr(scene, name)

                def __setattr__(self, name, value):
                    setattr(scene, name, value)

                def frame_set(self, frame, **kwargs):
                    scene.frame_set(frame, **kwargs)
                    # Reproduce the observed stale values reappearing as the
                    # selected take's start frame is evaluated after glTF.
                    active = [track.name for track in keys.animation_data.nla_tracks
                              if not track.mute and track.name in ('first', 'second')]
                    if len(active) == 1:
                        foreign = names[1] if active[0] == 'first' else names[0]
                        keys.key_blocks[foreign].value = .8

            proxy = types.SimpleNamespace(context=types.SimpleNamespace(scene=EvaluatedScene(), view_layer=bpy.context.view_layer),
                                          ops=bpy.ops)
            with patch.object(usd_takes, 'bpy', proxy):
                usd_takes.export_usd_takes(rig, [body], ['first', 'second'], str(package), defaults,
                                           {'first': [names[0]], 'second': [names[1]]})
            with zipfile.ZipFile(package) as archive:
                manifest = json.loads(archive.read('manifest.json'))
                archive.extractall(root)
            for take in manifest['takes']:
                stage = Usd.Stage.Open(str(root / take['file']))
                animations = [UsdSkel.Animation(prim) for prim in stage.Traverse() if prim.IsA(UsdSkel.Animation)]
                self.assertTrue(animations)
                for animation in animations:
                    shapes = list(animation.GetBlendShapesAttr().Get() or [])
                    weights = animation.GetBlendShapeWeightsAttr()
                    foreign = names[1] if take['name'] == 'first' else names[0]
                    own = names[0] if take['name'] == 'first' else names[1]
                    self.assertIn(own, shapes)
                    self.assertGreater(max(float(weights.Get(time)[shapes.index(own)]) for time in weights.GetTimeSamples()), .5)
                    for time in weights.GetTimeSamples():
                        if foreign in shapes:
                            self.assertAlmostEqual(float(weights.Get(time)[shapes.index(foreign)]), 0., places=6)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
