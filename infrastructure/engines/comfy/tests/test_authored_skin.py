"""CPU-only authored-skin provenance and material-scope checks."""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image

spec = importlib.util.spec_from_file_location('comfy_authored_test', '/engine/run.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


class AuthoredSkinTests(unittest.TestCase):
    def test_saved_skin_base_reuse_requires_exact_uv_not_identical_positions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
            material = trimesh.visual.material.PBRMaterial(name='AIStudioSkin', baseColorTexture=Image.new('RGB', (4, 4), 'white'))
            source = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False)
            source.visual = trimesh.visual.TextureVisuals(uv=uv.copy(), material=material)
            source.export(str(root / 'mesh.glb'))
            source.vertices[1, 0] = 1.1
            source.export(str(root / 'base.glb'))
            captured = []
            with patch.object(engine, 'IN', str(root)), patch.object(engine, 'result', side_effect=captured.append):
                engine.skin_uv_match({})
                self.assertTrue(captured[-1]['metrics']['matched'])
                self.assertEqual(captured[-1]['metrics']['skinTriangles'], 1)
                self.assertNotEqual(captured[-1]['metrics']['sourceMeshSha256'], captured[-1]['metrics']['baseMeshSha256'])
                source.visual.uv[0, 0] = .1
                source.export(str(root / 'base.glb'))
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    engine.skin_uv_match({})

    def test_verified_uv_reuses_bald_scalp_and_portrait_is_oval_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / 'in', root / 'out'
            source.mkdir()
            output.mkdir()
            points = np.array([[-1, 0, 1], [1, 0, 1], [-1, 1, 1], [1, 1, 1]], dtype=float)
            mesh = trimesh.Trimesh(vertices=points, faces=[[0, 1, 2], [1, 3, 2]], process=False)
            mat = trimesh.visual.material.PBRMaterial(name='AIStudioSkin', baseColorTexture=Image.new('RGB', (64, 64), (130, 100, 80)), roughnessFactor=.4, metallicFactor=.7)
            mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), material=mat)
            mesh.export(str(source / 'mesh.glb'))
            mesh.export(str(source / 'base.glb'))
            Image.new('RGB', (64, 64), (160, 120, 95)).save(source / 'base.png')
            Image.new('RGB', (64, 64), (160, 120, 95)).save(source / 'portrait.png')
            (source / 'portrait.json').write_text('{}')
            (source / 'head_marks.json').write_text('{}')
            fmap = types.SimpleNamespace(centre=np.array([0, .3]), residual_pixels=0., region=lambda x, y, feather: (x < 0).astype(float), face_region=lambda x, y, feather: (x < 0).astype(float), to_portrait=lambda x, y: (np.zeros_like(x), np.zeros_like(y)))
            body = types.SimpleNamespace(measure=lambda points, faces: {'neck_base': -1, 'center_x': 0, 'shoulder_reach': 2})
            calls, captured = [], []
            def face(_mesh, _faces, _map, _portrait, albedo, *_args, **kwargs):
                calls.append((kwargs, albedo[16, 16].copy()))
                return albedo, albedo, np.ones((2, 2), dtype=np.float32)
            with patch.dict(sys.modules, {'body': body}), patch.object(engine, 'IN', str(source)), patch.object(engine, 'OUT', str(output)), patch.object(engine, '_face_map', return_value=fmap), patch.object(engine, '_registered_forehead_colour', return_value=(np.array([160, 120, 95]) / 255, 256)), patch.object(engine, '_project_face', side_effect=face), patch.object(engine, 'result', side_effect=captured.append), patch('skin.face_balance.feature_exclusion', side_effect=lambda xy, _landmarks: np.zeros(len(xy), dtype=bool)), patch('skin.scalp.neck_balance_offsets', return_value=(np.zeros((4, 3)), np.tile(np.array([160, 120, 95]) / 255, (4, 1)), {})):
                engine.authored_skin({'size': 64})
                self.assertTrue(calls[0][0]['oval_only'])
                np.testing.assert_allclose(calls[0][1], np.array([160, 120, 95]) / 255, atol=1e-6)
                self.assertTrue((output / 'maps/skin.png').exists())
                self.assertTrue((output / 'maps/skin-mask.png').exists())
                self.assertTrue(captured[0]['metrics']['faceOvalOnly'])
                self.assertEqual(captured[0]['metrics']['normalInput'], 'flat fallback')
                self.assertEqual(Image.open(output / 'maps/native-orm.png').getpixel((0, 0)), (255, 102, 0))
                self.assertAlmostEqual(captured[0]['metrics']['ormFactors']['roughnessFactor'], .4)
                self.assertEqual(captured[0]['metrics']['ormFactors']['metallicPolicy'], 'nonmetallic skin')
                self.assertEqual(captured[0]['metrics']['scalpSource'], 'uv-verified saved bald base')
                base_bytes = (source / 'base.glb').read_bytes()
                bald_bytes = (source / 'base.png').read_bytes()
                (source / 'base.glb').unlink()
                (source / 'base.png').unlink()
                engine.authored_skin({'size': 64})
                self.assertEqual(captured[-1]['metrics']['scalpSource'], 'native face skin colour estimate')
                self.assertIn('uniform estimate', captured[-1]['metrics']['scalpDetail'])
                mesh.visual.material.metallicRoughnessTexture = Image.new('RGB', (64, 64), (90, 200, 150))
                mesh.export(str(source / 'mesh.glb'))
                engine.authored_skin({'size': 64})
                self.assertEqual(Image.open(output / 'maps/native-orm.png').getpixel((0, 0)), (90, 80, 0))
                self.assertEqual(captured[-1]['metrics']['ormInput'], 'authored')
                (source / 'base.glb').write_bytes(base_bytes)
                with self.assertRaisesRegex(ValueError, 'supplied together'):
                    engine.authored_skin({'size': 64})
                (source / 'base.png').write_bytes(bald_bytes)
                mesh.visual.uv[0, 0] += .2
                mesh.export(str(source / 'base.glb'))
                with self.assertRaisesRegex(ValueError, 'scalp UV topology'):
                    engine.authored_skin({'size': 64})


class ScalpTransitionTests(unittest.TestCase):
    def test_cervical_detail_replaces_base_residual_without_changing_target(self):
        from skin.scalp import apply_surface_correction, cervical_detail_weight, rasterize_occupancy
        uv = np.array([[.1, .1], [.9, .1], [.1, .9]])
        faces = np.array([[0, 1, 2]])
        occupied = rasterize_occupancy(uv, faces, 16)
        base = np.full((16, 16, 3), .5, dtype=np.float32)
        native = np.full_like(base, .4)
        base[8, 4] += .1
        native[8, 4] += .02
        image = base.copy()
        low_base = np.full((3, 3), .5)
        low_native = np.full((3, 3), .4)
        apply_surface_correction(image, native, base, occupied.astype(np.float32), occupied, uv, faces, np.full((3, 3), .2), np.ones(3), padding=0, native_low=low_native, base_low=low_base, detail_weight=np.ones(3))
        np.testing.assert_allclose(image[8, 4], .72, atol=1e-6)
        points = np.array([[0, .134, 0], [0, .3, 0], [0, .134, 0]])
        normals = np.array([[0, 0, -1], [0, 0, -1], [0, 0, 1]])
        np.testing.assert_allclose(cervical_detail_weight(points, normals, 0., 1.), [1, 0, 0])

    def test_posterior_lower_head_uses_neck_anchor_smoothly(self):
        from skin.scalp import head_low_frequency_target
        heights = np.array([0., .1, .2, .35, .55, .7])
        points = np.column_stack([np.zeros(len(heights)), heights, np.zeros(len(heights))])
        back = np.tile([0., 0., -1.], (len(heights), 1))
        front = -back
        neck = np.tile([.55, .45, .35], (4, 1))
        forehead = np.array([.85, .75, .65])
        posterior = head_low_frequency_target(points, back, 0., 1., neck, forehead)
        anterior = head_low_frequency_target(points, front, 0., 1., neck, forehead)
        np.testing.assert_allclose(posterior[:3], np.tile(neck[0], (3, 1)))
        np.testing.assert_allclose(posterior[-2:], np.tile(forehead, (2, 1)))
        self.assertGreater(anterior[1, 0], posterior[1, 0])
        self.assertTrue(np.all(np.diff(posterior[:, 0]) >= 0))

    def test_surface_correction_matches_uv_seams_and_preserves_other_atlas_pixels(self):
        from skin.scalp import apply_surface_correction, physical_seam_pairs, rasterize_occupancy, seam_error, surface_low_frequency
        image = np.zeros((16, 16, 3), dtype=np.float32)
        image[2:6, 2:6] = .2
        image[2:6, 9:13] = .8
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 0]])
        uv = np.array([[2.5/16, 1-2.5/16], [4.5/16, 1-2.5/16], [2.5/16, 1-4.5/16], [9.5/16, 1-2.5/16], [11.5/16, 1-2.5/16], [9.5/16, 1-4.5/16]])
        faces = np.array([[0, 1, 2], [4, 3, 5]])
        pairs = physical_seam_pairs(points, uv, faces, 16)
        self.assertEqual(len(pairs), 3)
        low, report = surface_low_frequency(points, uv, faces, image, 1.)
        self.assertGreater(report['weldedSeamVertices'], 0)
        self.assertEqual(report['targetScaleHeight'], .01)
        np.testing.assert_allclose(low[0], low[3], atol=1e-7)
        np.testing.assert_allclose(low[1], low[4], atol=1e-7)
        occupied = rasterize_occupancy(uv, faces, 16)
        occupied[0, 0] = True
        original = image.copy()
        correction = .5 - low
        before = seam_error(image, pairs)['p95']
        result = apply_surface_correction(image, original, original, occupied.astype(np.float32), occupied, uv, faces, correction, np.ones(len(points)), padding=2)
        reversed_image = original.copy()
        apply_surface_correction(reversed_image, original, original, occupied.astype(np.float32), occupied, uv, faces[::-1], correction, np.ones(len(points)), padding=2)
        self.assertGreater(result['gutterTexels'], 0)
        np.testing.assert_allclose(image[0, 0], original[0, 0])
        np.testing.assert_allclose(image[occupied], reversed_image[occupied], atol=1e-6)
        self.assertLessEqual(seam_error(image, pairs)['p95'], before + .02)

    def test_surface_correction_retains_high_frequency_detail(self):
        from skin.scalp import apply_surface_correction, rasterize_occupancy
        uv = np.array([[2.2/32, 1-2.2/32], [29.2/32, 1-2.2/32], [2.2/32, 1-29.2/32]])
        faces = np.array([[0, 1, 2]])
        rows, columns = np.indices((32, 32))
        image = np.repeat((.4 + .02 * ((rows + columns) % 2))[..., None], 3, axis=2).astype(np.float32)
        original = image.copy()
        occupied = rasterize_occupancy(uv, faces, 32)
        apply_surface_correction(image, original, original, occupied.astype(np.float32), occupied, uv, faces, np.full((3, 3), .05), np.ones(3), padding=2)
        self.assertAlmostEqual(float(image[8, 9, 0] - image[8, 8, 0]), float(original[8, 9, 0] - original[8, 8, 0]), places=6)
        np.testing.assert_allclose(image[31, 31], original[31, 31])

    def test_subpixel_diagonal_occupancy_matches_pixel_centers(self):
        from skin.scalp import rasterize_occupancy
        uv = np.array([[1.2/8, 1-1.2/8], [6.1/8, 1-1.9/8], [2.3/8, 1-6.2/8]])
        occupied = rasterize_occupancy(uv, np.array([[0, 1, 2]]), 8)
        a, b, c = uv * np.array([8, -8]) + np.array([0, 8])
        for row in range(8):
            for column in range(8):
                point = np.array([column + .5, row + .5])
                cross = lambda x, y: x[0] * y[1] - x[1] * y[0]
                signs = [cross(b - a, point - a), cross(c - b, point - b), cross(a - c, point - c)]
                expected = all(value >= -1e-10 for value in signs) or all(value <= 1e-10 for value in signs)
                self.assertEqual(bool(occupied[row, column]), expected)

    def test_head_selection_keeps_triangles_crossing_the_nape_cutoff(self):
        points = np.array([[0., -.03, 0.], [.1, -.03, 0.], [0., .02, 0.], [.1, .05, 0.], [0., -.08, 0.]])
        triangles = np.array([[0, 1, 2], [1, 3, 2], [0, 4, 1]])
        self.assertEqual(engine._head_surface_faces(points, triangles, 0., 0., 1.).tolist(), [0, 1])
        values = engine._scalp_transition(np.array([-.03, 0., .02, .05]), np.full(4, -1.), 0., .5, 1.)
        self.assertTrue(np.all(values[:3] == 0.))
        self.assertGreater(values[3], 0.)

    def test_neck_ring_balance_and_continuous_head_base(self):
        from skin.scalp import directional_offsets, head_base_weight, neck_balance_offsets
        native = np.full((16, 16, 3), .5, dtype=np.float32)
        bald = native - np.array([.04, -.03, .02], dtype=np.float32)
        rows, columns = np.indices((16, 16))
        position = np.zeros((256, 3), dtype=np.float32)
        position[:, 1] = -.05
        normal = np.tile(np.repeat(np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]], dtype=np.float32), 64, axis=0), (1, 1))
        offsets, colors, metrics = neck_balance_offsets(native, bald, rows.ravel(), columns.ravel(), position, normal, 0., 0., 1., 1.)
        np.testing.assert_allclose(offsets, np.tile([.04, -.03, .02], (4, 1)), atol=1e-6)
        np.testing.assert_allclose(colors, np.full((4, 3), .5), atol=1e-6)
        np.testing.assert_allclose(directional_offsets(normal, offsets), np.tile([.04, -.03, .02], (256, 1)), atol=1e-6)
        self.assertLess(max(metrics['sectorGamutFractions']), .05)
        seam_normals = np.array([[.4, .2, .8], [.4, .2, .8]])
        varied = np.array([[.06, .08, .12], [.12, .15, .19], [.09, .10, .14], [.08, .09, .14]])
        field = directional_offsets(seam_normals, varied)
        np.testing.assert_allclose(field[0], field[1], atol=1e-12)
        detail = np.array([[.40, .35, .30], [.41, .34, .305]])
        np.testing.assert_allclose((detail + field)[1] - (detail + field)[0], detail[1] - detail[0], atol=1e-12)
        weight = head_base_weight(np.array([-.081, -.08, -.079, .019, .02, .021]), 0., 1.)
        self.assertTrue(np.all(weight[:2] == 0.))
        self.assertTrue(np.all(weight[-2:] == 1.))
        self.assertLess(weight[2], .001)
        self.assertGreater(weight[3], .999)
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            neck_balance_offsets(native, bald, rows.ravel(), columns.ravel(), position, np.zeros_like(normal), 0., 0., 1., 1.)

    def test_back_nape_is_covered_but_neck_and_front_face_are_not(self):
        y = np.array([0., .1, .3, .3, .8])
        normal_z = np.array([-1., -1., -1., 1., 1.])
        weight = engine._scalp_transition(y, normal_z, neck_base=0., face_center=.5, head_height=1.)
        self.assertEqual(weight[0], 0.)
        self.assertGreater(weight[1], 0.)
        self.assertEqual(weight[2], 1.)
        self.assertEqual(weight[3], 0.)
        self.assertEqual(weight[4], 1.)


class SkinOrmTests(unittest.TestCase):
    def test_texture_is_multiplied_by_roughness_factor_and_skin_is_nonmetallic(self):
        material = trimesh.visual.material.PBRMaterial(
            roughnessFactor=.5, metallicFactor=.8,
            metallicRoughnessTexture=Image.new('RGB', (2, 2), (90, 200, 150)))
        image, metrics = engine.skin_orm(material, 4)
        self.assertEqual(image.size, (4, 4))
        self.assertEqual(image.getpixel((0, 0)), (90, 100, 0))
        self.assertAlmostEqual(image.getpixel((0, 0))[1] / 255, .5 * 200 / 255, places=6)
        self.assertEqual(metrics['metallicFactor'], .8)
        default, _ = engine.skin_orm(trimesh.visual.material.PBRMaterial(), 2)
        self.assertEqual(default.getpixel((0, 0)), (255, 255, 0))
        with self.assertRaisesRegex(ValueError, 'roughnessFactor'):
            engine.skin_orm(types.SimpleNamespace(roughnessFactor=float('nan')), 2)


if __name__ == '__main__':
    unittest.main()
