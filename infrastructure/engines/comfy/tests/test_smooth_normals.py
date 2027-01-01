"""Verify UV-seam normals and bake policy without running GPU inference."""
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import trimesh

import run


def attributes(path):
    with open(path, 'rb') as stream:
        stream.seek(12)
        length, _ = struct.unpack('<II', stream.read(8))
        return json.loads(stream.read(length))['meshes'][0]['primitives'][0]['attributes']


def fixture():
    vertices = np.array([[0,0,0],[1,0,0],[0,1,0],[1,0,0],[1,1,.3],[0,1,0]], dtype=float)
    faces = np.array([[0,1,2],[3,4,5]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0,0],[1,0],[0,1],[.1,0],[1,1],[.1,1]], dtype=float))
    return mesh


class SmoothNormalsTests(unittest.TestCase):
    def test_uv_seams_export_explicit_matching_normals_and_unchanged_surface(self):
        with tempfile.TemporaryDirectory() as folder:
            mesh=fixture(); positions=np.asarray(mesh.vertices).copy(); faces=np.asarray(mesh.faces).copy(); uv=np.asarray(mesh.visual.uv).copy()
            target=os.path.join(folder,'mesh.glb'); run._export_welded_normals(mesh,target)
            self.assertIn('NORMAL',attributes(target))
            restored=next(iter(trimesh.load(target,process=False).geometry.values()))
            np.testing.assert_allclose(restored.vertices,positions,atol=1e-7)
            np.testing.assert_array_equal(restored.faces,faces)
            np.testing.assert_allclose(restored.visual.uv,uv,atol=1e-7)
            np.testing.assert_allclose(restored.vertex_normals[1],restored.vertex_normals[3],atol=1e-6)
            np.testing.assert_allclose(restored.vertex_normals[2],restored.vertex_normals[5],atol=1e-6)

    def test_ultratex_receives_welded_normals_without_scene_flattening_loss(self):
        import importlib.util
        path = os.environ.get('AISTUDIO_NODES', '/opt/comfyui/custom_nodes/AIStudioNodes/__init__.py')
        spec = importlib.util.spec_from_file_location('tested_aistudio_nodes', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'uv.glb')
            run._export_welded_normals(fixture(), path)
            loaded = trimesh.load(path, process=False)
            flattened = loaded.to_geometry()
            self.assertFalse(np.allclose(flattened.vertex_normals[1], flattened.vertex_normals[3]))
            mesh, = module.AIStudioLoadSmoothMesh().load(path)
            expected = fixture()
            np.testing.assert_allclose(mesh.vertices, expected.vertices, atol=1e-7)
            np.testing.assert_array_equal(mesh.faces, expected.faces)
            np.testing.assert_allclose(mesh.visual.uv, expected.visual.uv, atol=1e-7)
            np.testing.assert_allclose(mesh.vertex_normals[1], mesh.vertex_normals[3], atol=1e-6)
            sys.path.insert(0, '/opt/comfyui/custom_nodes/ComfyUI-UltraTex')
            from ultratex_core.prep import prepare_mesh
            _, normals, _, _, _, _ = prepare_mesh(mesh, 'keep_existing', 256)
            np.testing.assert_allclose(normals[1], normals[3], atol=1e-6)
            graph = run._ultratex_graph({'weldedNormals': True})
            self.assertEqual(graph['prep']['inputs']['trimesh'], ['smooth_mesh', 0])

    def test_bake_defaults_smooth_and_authored_mode_keeps_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); node=root/'custom_nodes'/'BakeForger'; node.mkdir(parents=True)
            record=root/'record.npz'
            node.joinpath('__init__.py').write_text('''
import json, struct, numpy as np, trimesh
class LODTailorBakeForger:
 @classmethod
 def INPUT_TYPES(cls): return {'required': {}}
 def bake(self,high,low,*args,**kwargs):
  with open(high,'rb') as f:
   f.seek(12); n,_=struct.unpack('<II',f.read(8)); d=json.loads(f.read(n))
  loaded=trimesh.load(high,process=False)
  mesh=next(iter(loaded.geometry.values())) if isinstance(loaded,trimesh.Scene) else loaded
  np.savez(RECORD, vertices=np.asarray(mesh.vertices),faces=np.asarray(mesh.faces), normals=np.asarray(mesh.vertex_normals), explicit='NORMAL' in d['meshes'][0]['primitives'][0]['attributes'],path=high)
  return (None,None,None,None,None,None,None,json.dumps({'normal_png':'ok.png'}))
'''.replace('RECORD',repr(str(record))))
            high=root/'high.glb'; mesh=fixture(); mesh.export(high,include_normals=False)
            self.assertNotIn('NORMAL',attributes(high))
            previous_comfy,previous_out=run.COMFY,run.OUT
            previous_module=sys.modules.get('folder_paths')
            sys.modules['folder_paths']=types.SimpleNamespace(set_output_directory=lambda value:None)
            run.COMFY,run.OUT=str(root),str(root)
            try:
                self.assertEqual(run._bake_normal(str(high),'low.glb',256,.001),'ok.png')
                smooth=dict(np.load(record));self.assertTrue(bool(smooth['explicit']))
                np.testing.assert_allclose(smooth['vertices'],mesh.vertices,atol=1e-7)
                np.testing.assert_array_equal(smooth['faces'],mesh.faces)
                np.testing.assert_allclose(smooth['normals'][1],smooth['normals'][3],atol=1e-6)
                self.assertEqual(run._bake_normal(str(high),'low.glb',256,.001,high_normals='authored'),'ok.png')
                authored=dict(np.load(record));self.assertFalse(bool(authored['explicit']))
                self.assertEqual(str(authored['path']),str(high))
            finally:
                run.COMFY,run.OUT=previous_comfy,previous_out
                if previous_module is None:sys.modules.pop('folder_paths',None)
                else:sys.modules['folder_paths']=previous_module

if __name__=='__main__':unittest.main()
