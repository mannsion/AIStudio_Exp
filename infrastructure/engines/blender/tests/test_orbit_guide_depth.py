"""Check that rendered depth PNGs contain linear data, not display-encoded colors."""
import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image


class OrbitGuideDepthTests(unittest.TestCase):
    def test_midpoint_depth_is_linear(self):
        script = Path(os.environ.get('ORBIT_GUIDE_SCRIPT', Path(__file__).resolve().parents[1] / 'tools' / 'orbit_guide.py'))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            mesh = directory / 'plane.glb'
            create = ("import bpy,math; bpy.ops.object.select_all(action='SELECT'); "
                      "bpy.ops.object.delete(use_global=False); "
                      "bpy.ops.mesh.primitive_plane_add(size=1,rotation=(math.pi/2,0,0)); "
                      f"bpy.ops.export_scene.gltf(filepath={str(mesh)!r},export_format='GLB')")
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', create], check=True, stdout=subprocess.DEVNULL)
            job = directory / 'job.json'
            job.write_text(json.dumps({'mesh': str(mesh), 'out': folder, 'size': 128, 'frames': 5, 'profileElevationDegrees': 10}))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(script), '--', str(job)], check=True, stdout=subprocess.DEVNULL)
            cameras = json.loads((directory / 'guide-cameras.json').read_text())
            with Image.open(directory / 'depth' / '000.png') as image:
                value = image.getpixel((64, 64))
            # The plane is at the midpoint of the fixed near/far interval; its
            # emission maps that midpoint to 0.6, or 153 in linear 8-bit data.
            self.assertLessEqual(abs(value - round(0.6 * 255)), 1)
            self.assertIn('linear', cameras['depthTransfer'])
            self.assertEqual((directory / 'depth' / '000.png').read_bytes(), (directory / 'depth' / '004.png').read_bytes())
            self.assertAlmostEqual(cameras['frames'][0]['elevationDegrees'], 0)
            self.assertAlmostEqual(cameras['frames'][1]['elevationDegrees'], 10)
            self.assertAlmostEqual(cameras['frames'][2]['elevationDegrees'], 0)
            self.assertAlmostEqual(cameras['frames'][3]['elevationDegrees'], 10)


if __name__ == '__main__':
    unittest.main()
