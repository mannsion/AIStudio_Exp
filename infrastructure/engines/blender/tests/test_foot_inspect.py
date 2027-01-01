"""End-to-end synthetic sole/contact inspection with an inferred floor."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np


class FootInspectionTests(unittest.TestCase):
    def test_animated_sole_and_contact_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            scene.render.fps = 30
            scene.frame_start, scene.frame_end = 1, 5
            data = bpy.data.armatures.new('rig')
            rig = bpy.data.objects.new('rig', data)
            scene.collection.objects.link(rig)
            bpy.context.view_layer.objects.active = rig
            rig.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            hips = data.edit_bones.new('mixamorig:Hips')
            hips.head, hips.tail = (0, 0, .5), (0, 0, .7)
            for side, x in (('Left', .1), ('Right', -.1)):
                foot = data.edit_bones.new('mixamorig:' + side + 'Foot')
                foot.head, foot.tail, foot.parent = (x, 0, .05), (x, -.06, .04), hips
                toe = data.edit_bones.new('mixamorig:' + side + 'ToeBase')
                toe.head, toe.tail, toe.parent = (x, -.06, .04), (x, -.12, .04), foot
            bpy.ops.object.mode_set(mode='OBJECT')
            vertices, faces = [], []
            for x in (.1, -.1):
                start = len(vertices)
                vertices.extend((x + .01 * i, -.03 * j, 0) for j in range(5) for i in range(5))
                for j in range(4):
                    for i in range(4):
                        a = start + j * 5 + i
                        faces.append((a, a + 1, a + 6, a + 5))
            vertices.extend([(-.1, 0, 1), (0, 0, 1), (.1, 0, 1)])
            faces.append((50, 51, 52))
            mesh = bpy.data.meshes.new('body')
            mesh.from_pydata(vertices, [], faces)
            body = bpy.data.objects.new('body', mesh)
            scene.collection.objects.link(body)
            body.parent = rig
            body.modifiers.new('skin', 'ARMATURE').object = rig
            body.vertex_groups.new(name='mixamorig:LeftFoot').add(list(range(25)), 1, 'REPLACE')
            body.vertex_groups.new(name='mixamorig:RightFoot').add(list(range(25, 50)), 1, 'REPLACE')
            body.vertex_groups.new(name='mixamorig:Hips').add([50, 51, 52], 1, 'REPLACE')
            pose = rig.pose.bones['mixamorig:Hips']
            for frame, x in ((1, 0), (5, .1)):
                pose.location.x = x
                pose.keyframe_insert('location', frame=frame)
            clip = root / 'clip.glb'
            bpy.ops.export_scene.gltf(filepath=str(clip), export_format='GLB', export_animations=True)
            flags = np.zeros((5, 6), dtype=np.float32)
            flags[1:4, 0] = 1
            np.savez(root / 'soma.npz', foot_contacts=flags)
            config = {'clip': str(clip), 'soma': str(root / 'soma.npz'), 'out': folder,
                      'maxSamples': 2, 'samples': 1, 'resolution': 128}
            (root / 'args.json').write_text(json.dumps(config), encoding='utf-8')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            subprocess.run(['blender', '-b', '-t', '2', '--python-exit-code', '1', '-P',
                            '/engine/tools/anatomy/foot_inspect.py', '--', str(root / 'args.json')], check=True, env=env)
            result = json.loads((root / 'foot.json').read_text(encoding='utf-8'))
            self.assertEqual(result['clipSha256'], hashlib.sha256(clip.read_bytes()).hexdigest())
            self.assertEqual(result['floor']['kind'], 'inferred')
            self.assertEqual(result['contactSummary']['leftHeel']['contactFrames'], 3)
            self.assertEqual(result['contactSummary']['leftHeel']['consecutivePairs'], 2)
            self.assertGreater(result['contactSummary']['leftHeel']['horizontalStepMax'], 0)
            self.assertEqual(len(result['files']), 4)
            self.assertTrue(all(Path(path).is_file() for path in result['files']))


if __name__ == '__main__':
    unittest.main(argv=[__file__])
