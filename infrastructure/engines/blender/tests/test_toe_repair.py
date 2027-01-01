"""Synthetic regression for bounded toe-web cutting and external geometry."""
import json
import os
import subprocess
import struct
import tempfile
import unittest
from pathlib import Path


class ToeRepairTests(unittest.TestCase):
    def test_local_web_cut_preserves_other_geometry(self):
        script = Path(os.environ.get('TOE_REPAIR_SCRIPT', Path(__file__).resolve().parents[1] / 'tools' / 'toes' / 'repair.py'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            mesh = path / 'synthetic.glb'
            create = '''
import bpy, math
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0,0,.59))
body=bpy.context.object
body.dimensions=(.2,.12,.82)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
for side in (-1,1):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(side*.13,-.02,.02))
    foot=bpy.context.object
    foot.dimensions=(.055,.12,.04)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.subdivide(number_cuts=80)
    bpy.ops.object.mode_set(mode='OBJECT')
    for vertex in foot.data.vertices:
        if vertex.co.z > .019:
            position=(vertex.co.x+.0275)/.055
            values=(.30,.49,.67,.84) if side>0 else (.70,.51,.33,.16)
            vertex.co.z -= sum(.0025*math.exp(-((position-v)/.035)**2) for v in values)
bpy.ops.object.select_all(action='SELECT')
bpy.context.view_layer.objects.active=body
bpy.ops.object.join()
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
while body.data.uv_layers: body.data.uv_layers.remove(body.data.uv_layers[0])
bpy.ops.export_scene.gltf(filepath=PATH,export_format='GLB',export_normals=False)
'''.replace('PATH', repr(str(mesh)))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', create], check=True, stdout=subprocess.DEVNULL)
            job = path / 'job.json'
            job.write_text(json.dumps({'mesh': str(mesh), 'out': folder}))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(script), '--', str(job)], check=True, stdout=subprocess.DEVNULL)
            result = json.loads((path / 'toe-repair.json').read_text())
            self.assertTrue(result['outsideUnchanged'])
            self.assertEqual(result['outsideBefore'], result['outsideAfter'])
            self.assertEqual(len(result['webProbesAfter']), 24)
            self.assertTrue(all(item['open'] for item in result['webProbesAfter']))
            self.assertTrue(all(item['topZ'] is not None and item['soleZ'] is not None for item in result['toeSurfacesBefore']))
            for before, after in zip(result['toeSurfacesBefore'], result['toeSurfacesAfter']):
                self.assertAlmostEqual(before['topZ'], after['topZ'], places=5)
                self.assertAlmostEqual(before['soleZ'], after['soleZ'], places=5)
            self.assertTrue((path / 'mesh.glb').is_file())
            def glb_parts(file):
                data = file.read_bytes()
                length = struct.unpack_from('<I', data, 12)[0]
                document = json.loads(data[20:20 + length])
                binary_length = struct.unpack_from('<I', data, 20 + length)[0]
                return document, bytearray(data[28 + length:28 + length + binary_length])
            source_json, source_bin = glb_parts(mesh)
            result_json, result_bin = glb_parts(path / 'mesh.glb')
            # Subdivision appends replacement position/index buffers. The
            # entire original binary payload and non-geometry document data
            # remain unchanged; the source itself remains a separate artifact.
            self.assertEqual(result_bin[:len(source_bin)], source_bin)
            self.assertEqual(source_json['nodes'], result_json['nodes'])
            self.assertEqual(source_json['meshes'], result_json['meshes'])
            self.assertGreater(result['glbIntegrity']['addedVertices'], 0)
            self.assertTrue(result['glbIntegrity']['sourceBinaryPrefixPreserved'])
            checker = Path(os.environ.get('TOE_CHECK_SCRIPT', Path(__file__).resolve().parents[1] / 'tools' / 'toes' / 'check.py'))
            check_job = path / 'check-job.json'
            check_job.write_text(json.dumps({'mesh': str(path / 'mesh.glb'), 'report': str(path / 'toe-repair.json'), 'out': folder}))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(checker), '--', str(check_job)], check=True, stdout=subprocess.DEVNULL)
            checked = json.loads((path / 'toe-check.json').read_text())
            self.assertTrue(checked['frameCompatible'])
            self.assertEqual(checked['totalProbes'], 24)
            self.assertTrue(checked['allWebProbesOpen'])
            # Coarser triangles may disagree with the centroid cofactor while
            # still satisfying the physical checks; do not reject on that alone.
            coarse_dir = path / 'coarse'
            coarse_dir.mkdir()
            coarse_mesh = coarse_dir / 'source.glb'
            coarse = create.replace('number_cuts=80', 'number_cuts=28').replace(str(mesh), str(coarse_mesh))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', coarse], check=True, stdout=subprocess.DEVNULL)
            coarse_job = coarse_dir / 'job.json'
            coarse_job.write_text(json.dumps({'mesh': str(coarse_mesh), 'out': str(coarse_dir)}))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(script), '--', str(coarse_job)], check=True, stdout=subprocess.DEVNULL)
            coarse_report = json.loads((coarse_dir / 'toe-repair.json').read_text())
            self.assertEqual(coarse_report['collapsedFaces'], 0)
            self.assertEqual(coarse_report['newTransverseIntersections'], 0)
            self.assertTrue(all(item['open'] for item in coarse_report['webProbesAfter']))



if __name__ == '__main__':
    unittest.main()
