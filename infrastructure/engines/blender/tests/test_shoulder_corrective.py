"""Round-trip a synthetic synchronized skin/garment shoulder corrective."""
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
import numpy as np

sys.path.insert(0, '/engine/tools')
sys.path.insert(0, '/engine')
from correctives.glb_defaults import clear_defaults
from shoulder_recipe import MODIFIER_NAME, NEUTRAL_TRACK, install_live


class ShoulderCorrectiveTests(unittest.TestCase):
    def test_sampled_motion_and_two_meshes_survive_export(self):
        source = os.environ['AISTUDIO_TEST_SHOULDER_CLIP']
        rig = os.environ['AISTUDIO_TEST_RIG']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip, metrics = root / 'clip.glb', root / 'shoulder.json'
            config = root / 'correct.json'
            config.write_text(json.dumps({'clip': source, 'out': str(clip), 'metrics': str(metrics),
                                          'token': 'fixture', 'sampleStep': 6}))
            subprocess.run(['blender', '-b', '--python-exit-code', '1', '-P', '/engine/tools/correctives/shoulder.py',
                            '--', str(config)], check=True)
            clear_defaults(str(clip), '__shoulder_')
            report = json.loads(metrics.read_text())
            self.assertEqual(len(report['meshes']), 2)
            self.assertGreater(report['maxMovementHeight'], .001)
            self.assertLess(report['interpolationErrorMaxHeight'], .005)
            raw = clip.read_bytes()
            length = struct.unpack_from('<I', raw, 12)[0]
            document = json.loads(raw[20:20 + length])
            corrected = [mesh for mesh in document['meshes'] if any(name.startswith('__shoulder_')
                         for name in (mesh.get('extras') or {}).get('targetNames', []))]
            self.assertEqual(len(corrected), 2)
            self.assertTrue(all(not any(mesh.get('weights', [])) for mesh in corrected))

            output = root / 'export'
            output.mkdir()
            config.write_text(json.dumps({'mesh': rig, 'out': str(output),
                                          'clips': [{'name': 'shoulder', 'file': str(clip)}]}))
            subprocess.run(['blender', '-b', '--python-exit-code', '1', '-P', '/engine/tools/export_person.py',
                            '--', str(config)], check=True)
            self.assert_saved_master_lifecycle(output / 'master.blend', root)
            exported = (output / 'person.glb').read_bytes()
            exported_length = struct.unpack_from('<I', exported, 12)[0]
            exported_doc = json.loads(exported[20:20 + exported_length])
            self.assertFalse(any(animation.get('name') == NEUTRAL_TRACK
                                 for animation in exported_doc.get('animations', [])))
            for mesh in exported_doc['meshes']:
                names = (mesh.get('extras') or {}).get('targetNames', [])
                weights = mesh.get('weights', [0] * len(names))
                self.assertTrue(all(abs(weights[index]) < 1e-7 for index, name in enumerate(names)
                                    if name.startswith('__shoulder_')))
            # Static final-export inspection must work with both original and
            # renamed skeletons, without requiring an authoring NLA baseline.
            for renamed in (False, True):
                source = output / 'person.glb'
                if renamed:
                    for node in exported_doc.get('nodes', []):
                        if node.get('name', '').startswith('mixamorig:'):
                            node['name'] = 'renamed_' + node['name'][10:]
                    chunk = json.dumps(exported_doc, separators=(',', ':')).encode()
                    chunk += b' ' * (-len(chunk) % 4)
                    tail = exported[20 + exported_length:]
                    source = root / 'renamed.glb'
                    source.write_bytes(struct.pack('<4sII', b'glTF', 2, 20 + len(chunk) + len(tail)) +
                                       struct.pack('<I4s', len(chunk), b'JSON') + chunk + tail)
                sheet = root / ('sheet-renamed' if renamed else 'sheet-mixamo')
                sheet.mkdir()
                config.write_text(json.dumps({'mesh': str(source), 'out': str(sheet), 'samples': 1, 'wireLimit': 0}))
                subprocess.run(['blender', '-b', '-t', '2', '--python-exit-code', '1', '-P', '/engine/tools/sheet.py',
                                '--', str(config)], check=True)
            with zipfile.ZipFile(output / 'person-usd-takes.zip') as archive:
                archive.extract('take-000.usdc', output)
            for kind, name in (('glb', 'person.glb'), ('fbx', 'person.fbx'), ('usd', 'take-000.usdc')):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.context.scene.render.fps = 60
                path = str(output / name)
                if kind == 'glb':
                    bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True)
                elif kind == 'fbx':
                    bpy.ops.import_scene.fbx(filepath=path)
                else:
                    bpy.ops.wm.usd_import(filepath=path)
                parts = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.data.shape_keys and
                         any(key.name.startswith('__shoulder_') for key in obj.data.shape_keys.key_blocks)]
                self.assertEqual(len(parts), 2, kind)
                for frame in (0, 60, 120):
                    bpy.context.scene.frame_set(frame)
                    bpy.context.view_layer.update()
                    for part in parts:
                        keys = part.data.shape_keys.key_blocks
                        basis = np.asarray([vertex.co[:] for vertex in keys['Basis'].data])
                        delta = np.zeros_like(basis)
                        for key in keys:
                            if key.name.startswith('__shoulder_') and abs(key.value) > 1e-7:
                                delta += (np.asarray([vertex.co[:] for vertex in key.data]) - basis) * key.value
                        maximum = float(np.linalg.norm(delta, axis=1).max())
                        if frame == 60:
                            self.assertGreater(maximum, 1e-5, (kind, part.name))
                        else:
                            self.assertLess(maximum, .0002, (kind, part.name, frame))

    def assert_saved_master_lifecycle(self, path, root):
        def load(source):
            bpy.ops.wm.open_mainfile(filepath=str(source))
            rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
            parts = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.modifiers.get(MODIFIER_NAME)]
            self.assertEqual(len(parts), 2, 'saved master lacks both live shoulder modifiers')
            for obj in parts:
                data = obj.data.shape_keys.animation_data
                tracks = list(data.nla_tracks)
                baseline = next(track for track in tracks if track.name == NEUTRAL_TRACK)
                self.assertFalse(baseline.mute)
                self.assertEqual(baseline.strips[0].extrapolation, 'HOLD')
                self.assertTrue(all(tracks.index(baseline) < index for index, track in enumerate(tracks)
                                    if track != baseline and track.strips))
                self.assertFalse(any(driver.data_path.endswith('.mute') for driver in data.drivers),
                                 'shape-key mute drivers can create dependency cycles')
            return rig, parts

        def sample(parts):
            bpy.context.scene.frame_set(59)
            bpy.context.scene.frame_set(60)
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            result = {}
            for obj in parts:
                evaluated = obj.evaluated_get(graph)
                mesh = evaluated.to_mesh()
                try:
                    result[obj.name] = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
                finally:
                    evaluated.to_mesh_clear()
            return result

        def close(actual, expected, message):
            self.assertEqual(actual.keys(), expected.keys())
            for name in actual:
                self.assertLess(float(np.max(np.abs(actual[name] - expected[name]))), 1e-6, (message, name))

        # During the baked take, the marker disables live deformation. Verify
        # actual evaluated geometry, not merely marker or modifier flags.
        _, parts = load(path)
        active = sample(parts)
        for obj in parts:
            modifier = obj.modifiers[MODIFIER_NAME]
            modifier.driver_remove('show_viewport')
            modifier.show_viewport = False
        close(active, sample(parts), 'baked take was applied twice')

        # Muted owners can leave stale key values in Blender. The evaluated
        # result must equal explicit live-only authoring despite those values.
        _, parts = load(path)
        sample(parts)
        for obj in parts:
            for track in obj.data.shape_keys.animation_data.nla_tracks:
                track.mute = track.name != NEUTRAL_TRACK
        muted = sample(parts)
        for obj in parts:
            modifier = obj.modifiers[MODIFIER_NAME]
            modifier.driver_remove('show_viewport')
            modifier.show_viewport = True
            for key in obj.data.shape_keys.key_blocks:
                if key.name.startswith('__shoulder_'):
                    try:
                        key.driver_remove('mute')
                    except (TypeError, RuntimeError):
                        pass
                    key.mute = True
        close(muted, sample(parts), 'muted take did not restore live-only geometry')

        # A second speech owner exists but is outside its frame range. It must
        # not keep baked correctives or suppress live authoring at frame 60.
        rig, parts = load(path)
        for obj in parts:
            obj.modifiers.remove(obj.modifiers[MODIFIER_NAME])
        for obj in parts:
            data = obj.data.shape_keys.animation_data
            source = next(track.strips[0] for track in data.nla_tracks if track.name != NEUTRAL_TRACK and track.strips)
            track = data.nla_tracks.new()
            track.name = 'speech-outside'
            strip = track.strips.new('speech-outside', 180, source.action)
            strip.action_slot = source.action_slot
            strip.extrapolation = 'NOTHING'
        install_live(rig, parts)
        owners = root / 'master-owners.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(owners))
        _, parts = load(owners)
        for obj in parts:
            for track in obj.data.shape_keys.animation_data.nla_tracks:
                track.mute = track.name not in (NEUTRAL_TRACK, 'speech-outside')
        outside = sample(parts)
        for obj in parts:
            modifier = obj.modifiers[MODIFIER_NAME]
            modifier.driver_remove('show_viewport')
            modifier.show_viewport = True
            for key in obj.data.shape_keys.key_blocks:
                if key.name.startswith('__shoulder_'):
                    try:
                        key.driver_remove('mute')
                    except (TypeError, RuntimeError):
                        pass
                    key.mute = True
        close(outside, sample(parts), 'out-of-range speech owner suppressed live authoring')


if __name__ == '__main__':
    unittest.main(argv=[__file__])
