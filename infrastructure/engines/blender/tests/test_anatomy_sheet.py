"""CPU Blender smoke test for anatomy close-up cameras."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np


class AnatomySheetTests(unittest.TestCase):
    def test_closeups_render_for_synthetic_person(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            for name, location, scale in (
                ('body', (0, 0, 1.3), (.35, .18, .55)), ('head', (0, 0, 2.1), (.16, .13, .2)),
                ('legL', (.18, 0, .65), (.1, .1, .55)), ('legR', (-.18, 0, .65), (.1, .1, .55)),
                ('footL', (.18, -.13, .08), (.12, .25, .08)), ('footR', (-.18, -.13, .08), (.12, .25, .08)),
                ('armL', (.72, 0, 1.75), (.45, .08, .08)), ('armR', (-.72, 0, 1.75), (.45, .08, .08)),
                ('handL', (1.2, 0, 1.75), (.12, .1, .12)), ('handR', (-1.2, 0, 1.75), (.12, .1, .12)),
            ):
                bpy.ops.mesh.primitive_cube_add(size=2, location=location)
                bpy.context.object.name = name
                bpy.context.object.scale = scale
                if name in ('footL', 'footR'):
                    material = bpy.data.materials.new(name + '-solid')
                    material.use_nodes = True
                    material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (1, .03, .03, 1) if name == 'footL' else (.03, .03, 1, 1)
                    bpy.context.object.data.materials.append(material)
            bpy.ops.export_scene.gltf(filepath=str(root / 'person.glb'), export_format='GLB')
            (root / 'args.json').write_text(json.dumps({'mesh': str(root / 'person.glb'), 'out': str(root),
                                                        'samples': 1, 'wireLimit': 0}))
            done = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P',
                                   '/engine/tools/sheet.py', '--', str(root / 'args.json')], env={**os.environ, 'OMP_NUM_THREADS': '1'})
            self.assertEqual(done.returncode, 0)
            report = json.loads((root / 'views.json').read_text())
            self.assertEqual(len(report['head']), 4)
            self.assertTrue(any(Path(path).name == 'head_back.jpg' for path in report['head']))
            self.assertIs(report['metrics']['handInspectionCastShadows'], False)
            self.assertEqual(report['metrics']['renderDevice'], 'CPU')
            self.assertEqual(report['metrics']['renderDevices'], [])
            self.assertGreater(report['metrics']['renderSeconds'], 0)
            for side in ('Left', 'Right'):
                camera = report['anatomyCameras'][f'handDetail{side}']
                self.assertEqual((camera['width'], camera['height']), (512, 512))
                self.assertGreater(camera['scale'], 0)
                self.assertAlmostEqual(camera['right'][0], 1.0, places=5)
                self.assertAlmostEqual(camera['up'][2], 1.0, places=5)
            for name, count in (('footLeft', 4), ('footRight', 4), ('handDetailLeft', 2), ('handDetailRight', 2)):
                self.assertTrue(report['metrics']['anatomyViews'][name]['available'])
                self.assertEqual(len(report['anatomy'][name]), count)
                for picture in report['anatomy'][name]:
                    self.assertTrue(Path(picture).is_file())
            for name, color in (('footLeft', 0), ('footRight', 2)):
                image = bpy.data.images.load(report['anatomy'][name][0], check_existing=False)
                pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(-1, 4)
                self.assertGreater(int((pixels[:, color] > np.maximum(pixels[:, 1], pixels[:, 2 - color]) * 1.3 + .05).sum()), 50)
                bpy.data.images.remove(image)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
