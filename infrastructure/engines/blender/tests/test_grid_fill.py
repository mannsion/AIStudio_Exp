"""Synthetic curved-surface fill experiment; runs inside CPU Blender."""
import ast
import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def cylinder():
    sides, levels = 32, 12
    vertices = [(math.cos(2 * math.pi * i / sides), math.sin(2 * math.pi * i / sides), j / 4)
                for j in range(levels + 1) for i in range(sides)]
    faces = []
    for j in range(levels):
        for i in range(sides):
            n = (i + 1) % sides
            faces.append((j * sides + i, j * sides + n, (j + 1) * sides + n, (j + 1) * sides + i))
    return vertices, faces


def assess(bm):
    depths, normals, areas = [], [], []
    bm.normal_update()
    for face in bm.faces:
        p = face.calc_center_median()
        angle = math.atan2(p.y, p.x) % (2 * math.pi)
        if 2 * math.pi * 2 / 32 < angle < 2 * math.pi * 8 / 32 and 1 < p.z < 2:
            depths.append(1 - math.hypot(p.x, p.y))
            normals.append(face.normal.dot(Vector((p.x, p.y, 0)).normalized()))
            areas.append(face.calc_area())
    return max(depths), min(normals), min(areas), len(depths)


class GridFillTests(unittest.TestCase):
    def test_curved_patch(self):
        vertices, faces = cylinder()
        source = BVHTree.FromPolygons([Vector(p) for p in vertices], faces)
        obj_data = bpy.data.meshes.new('surface')
        obj_data.from_pydata(vertices, [], [face for index, face in enumerate(faces)
                                           if not (2 <= index % 32 < 8 and 4 <= index // 32 < 8)])
        bm = bmesh.new()
        bm.from_mesh(obj_data)
        boundary = [edge for edge in bm.edges if edge.is_boundary and 0.9 <= edge.verts[0].co.z <= 2.1 and 0.9 <= edge.verts[1].co.z <= 2.1]
        self.assertEqual(len(boundary), 20)
        before = set(bm.verts)
        rails = [edge for edge in boundary if abs(edge.verts[0].co.z - edge.verts[1].co.z) < 1e-6]
        self.assertEqual(len(rails), 12)
        result = bmesh.ops.grid_fill(bm, edges=rails, mat_nr=0, use_smooth=False, use_interp_simple=False)
        self.assertTrue(result['faces'])
        added = set(bm.verts) - before
        for vertex in added:
            point, normal, _, _ = source.find_nearest(vertex.co)
            self.assertIsNotNone(point)
            vertex.co = point
        inset, normal, area, count = assess(bm)
        print(f'GRID_EVIDENCE faces={count} added={len(added)} max_radial_inset={inset:.6f} min_radial_normal={normal:.6f} min_area={area:.8f}', flush=True)
        self.assertLess(inset, .02)
        self.assertGreater(normal, .98)
        self.assertGreater(area, 1e-8)
        self.assertFalse(any(edge.is_boundary for edge in boundary))
        bm.free()


    def test_round_loop_falls_back_without_mutation(self):
        source = ast.parse(Path('/engine/tools/quads_to_glb.py').read_text())
        fill = next(node for node in source.body if isinstance(node, ast.If))
        function = next(node for node in fill.body if isinstance(node, ast.FunctionDef) and node.name == 'structured_fill')
        context = {'bmesh': bmesh, 'BVHTree': BVHTree}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<structured_fill>', 'exec'), context)
        bm = bmesh.new()
        vertices = [bm.verts.new((math.cos(2 * math.pi * i / 12), math.sin(2 * math.pi * i / 12), 0)) for i in range(12)]
        edges = [bm.edges.new((vertices[i], vertices[(i + 1) % 12])) for i in range(12)]
        self.assertFalse(context['structured_fill'](bm, edges, object(), None, 1))
        self.assertEqual((len(bm.verts), len(bm.edges), len(bm.faces)), (12, 12, 0))
        bm.free()

    def test_world_scale_does_not_change_projection_bound(self):
        source = ast.parse(Path('/engine/tools/quads_to_glb.py').read_text())
        fill = next(node for node in source.body if isinstance(node, ast.If))
        function = next(node for node in fill.body if isinstance(node, ast.FunctionDef) and node.name == 'structured_fill')
        context = {'bmesh': bmesh, 'BVHTree': BVHTree}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<structured_fill>', 'exec'), context)
        vertices, faces = cylinder()
        data = bpy.data.meshes.new('scaled')
        data.from_pydata(vertices, [], [face for i, face in enumerate(faces) if not (2 <= i % 32 < 8 and 4 <= i // 32 < 8)])
        bm = bmesh.new()
        bm.from_mesh(data)
        edges = [edge for edge in bm.edges if edge.is_boundary and 0.9 <= edge.verts[0].co.z <= 2.1 and 0.9 <= edge.verts[1].co.z <= 2.1]
        matrix = Matrix.Scale(100, 4)
        tree = BVHTree.FromPolygons([matrix @ Vector(p) for p in vertices], faces)
        self.assertTrue(context['structured_fill'](bm, edges, tree, matrix, .2))
        inset, normal, area, _ = assess(bm)
        self.assertLess(inset, .02)
        self.assertGreater(normal, .98)
        self.assertGreater(area, 1e-8)
        bm.free()

    def test_actual_closer(self):
        vertices, faces = cylinder()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            def make(name, polygons):
                data = bpy.data.meshes.new(name)
                data.from_pydata(vertices, [], polygons)
                data.update()
                obj = bpy.data.objects.new(name, data)
                bpy.context.scene.collection.objects.link(obj)
                return obj
            caps = [tuple(reversed(range(32))), tuple(12 * 32 + i for i in range(32))]
            obj = make('source', faces + caps)
            bpy.ops.export_scene.gltf(filepath=str(root / 'source.glb'), export_format='GLB')
            bpy.data.objects.remove(obj, do_unlink=True)
            make('hole', [face for i, face in enumerate(faces) if not (2 <= i % 32 < 8 and 4 <= i // 32 < 8)] + caps)
            bpy.ops.wm.obj_export(filepath=str(root / 'hole.obj'), export_materials=False, forward_axis='Y', up_axis='Z')
            (root / 'args.json').write_text(json.dumps({'obj': str(root / 'hole.obj'), 'glb': str(root / 'result.glb'),
                'source': str(root / 'source.glb'), 'metrics': str(root / 'metrics.json'), 'fill': True}))
            done = subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P',
                                   '/engine/tools/quads_to_glb.py', '--', str(root / 'args.json')], env={**os.environ, 'OMP_NUM_THREADS': '1'})
            self.assertEqual(done.returncode, 0)
            metrics = json.loads((root / 'metrics.json').read_text())
            self.assertEqual(metrics['boundaryEdges'], 0)
            self.assertEqual(metrics['structuredFills'], 1)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(root / 'result.glb'))
            obj = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            matrix = obj.matrix_world
            for vert in bm.verts:
                vert.co = matrix @ vert.co
            inset, normal, area, count = assess(bm)
            print(f'CLOSER_EVIDENCE faces={count} max_radial_inset={inset:.6f} min_radial_normal={normal:.6f} min_area={area:.8f}', flush=True)
            self.assertLess(inset, .02)
            self.assertGreater(normal, .98)
            self.assertGreater(area, 1e-8)
            bm.free()


if __name__ == '__main__':
    unittest.main(argv=[__file__])
