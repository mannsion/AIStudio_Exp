import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import trimesh

engines = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(engines / 'common'))
spec = importlib.util.spec_from_file_location('hi3d_engine', engines / 'hi3d' / 'run.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


class PreservationTests(unittest.TestCase):
    def setUp(self):
        self.coarse = trimesh.creation.icosphere(subdivisions=4, radius=1)
        self.proposal = self.coarse.copy()
        self.proposal.vertices *= 1.005
        self.labels = np.zeros(len(self.proposal.faces), dtype=int)
        self.height = float(np.ptp(self.coarse.vertices[:, 1]))

    def carry(self, **kwargs):
        return engine.carried_onto(self.coarse, self.proposal, self.labels, self.height, **kwargs)[0]

    def test_topology_and_displacement_bound(self):
        result = self.carry()
        np.testing.assert_array_equal(result.faces, self.coarse.faces)
        displacement = np.linalg.norm(result.vertices - self.coarse.vertices, axis=1)
        self.assertGreater(displacement.max(), 1e-5)
        self.assertLessEqual(displacement.max(), self.height * 0.001 + 1e-12)
        # Every orthographic silhouette bound follows from the vertex displacement cap.
        self.assertLessEqual(np.max(np.abs(result.bounds - self.coarse.bounds)), self.height * 0.001 + 1e-12)
        before = self.coarse.face_normals
        after = result.face_normals
        self.assertTrue(np.all(np.einsum('ij,ij->i', before, after) > 0))

    def test_sampler_progress_reports_completed_pass_steps(self):
        messages = []
        previous = engine.say
        engine.say = lambda stage, value, maximum: messages.append((stage, value, maximum))
        try:
            event = types.SimpleNamespace(num_passes=2, num_inference_steps=25, pass_index=1, step=7)
            engine.report_part_progress('head', 0, 1, 0, event)
        finally:
            engine.say = previous
        self.assertEqual(messages[0][1:], (32, 50))
        self.assertIn('pass 2/2, step 7/25', messages[0][0])

    def test_offload_policy_uses_requested_first_attempt(self):
        self.assertEqual(engine.offload_attempts({}), (False, True))
        self.assertEqual(engine.offload_attempts({'retryOffload': False}), (False,))
        self.assertEqual(engine.offload_attempts({'sequentialOffload': True, 'retryOffload': False}), (True,))

    def test_unchanged_when_proposal_outside_reach(self):
        self.proposal.vertices += [10, 0, 0]
        result = self.carry()
        np.testing.assert_allclose(result.vertices, self.coarse.vertices, atol=1e-12)

    def test_named_region_does_not_move_other_vertices(self):
        marks = {'center_x': 0, 'shoulder_reach': 0.5, 'elbow_reach': 0.7, 'wrist_reach': 0.8,
                 'neck_base': 0.4, 'crotch': -0.2, 'knee': -0.5, 'ankle': -0.8, 'height': self.height}
        previous = sys.modules.get('body')
        sys.modules['body'] = types.SimpleNamespace(measure=lambda vertices, faces: marks)
        try:
            result = self.carry(only=['head'])
        finally:
            if previous is None:
                del sys.modules['body']
            else:
                sys.modules['body'] = previous
        mask = engine.regions(marks, np.asarray(self.coarse.vertices))[0](0)['head']
        np.testing.assert_array_equal(result.vertices[~mask], self.coarse.vertices[~mask])
        self.assertGreater(np.linalg.norm(result.vertices[mask] - self.coarse.vertices[mask], axis=1).max(), 1e-5)


if __name__ == '__main__':
    unittest.main()


class FingerTests(unittest.TestCase):
    def hand(self, radii):
        """Fingers as capsules along +x from a palm block: each with its own radius."""
        parts = [trimesh.creation.box(extents=(0.3, 0.3, 0.06), transform=trimesh.transformations.translation_matrix((0.25, 0, 0)))]
        for k, radius in enumerate(radii):
            tube = trimesh.creation.capsule(height=0.3, radius=radius, count=(16, 16))
            tube.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
            tube.apply_translation((0.55, (k - 1.5) * 0.07, 0))
            parts.append(tube)
        return trimesh.util.concatenate(parts)

    def test_thin_fingers_fill_out_and_thick_ones_stay(self):
        mesh = self.hand([0.012, 0.02, 0.02, 0.02])
        # the box and tubes are separate shells: densify the thin finger so vertices exist along it
        mesh = mesh.subdivide().subdivide()
        shaped, report = engine.round_fingers(mesh, 1.0, wrist=0.1)
        before, after = np.asarray(mesh.vertices), np.asarray(shaped.vertices)
        np.testing.assert_array_equal(shaped.faces, mesh.faces)
        thin = (np.abs(before[:, 1] + 0.105) < 0.03) & (before[:, 0] > 0.5)
        thick = (np.abs(before[:, 1] - 0.035) < 0.03) & (before[:, 0] > 0.5)
        self.assertGreater(np.linalg.norm(after[thin] - before[thin], axis=1).max(), 0.002)
        self.assertLess(np.linalg.norm(after[thick] - before[thick], axis=1).max(), 1e-3)
        self.assertIn('left', report)


class JointTests(unittest.TestCase):
    def test_a_ladder_of_ridges_at_the_wrist_is_relaxed_and_the_rest_stays(self):
        tube = trimesh.creation.cylinder(radius=0.02, height=0.8, sections=24, transform=trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
        tube = tube.subdivide().subdivide()
        points = np.asarray(tube.vertices).copy()
        wrist = 0.2
        ridge = np.abs(np.abs(points[:, 0]) - wrist) < 0.02
        scale = 1.0 + 0.08 * np.sign(np.sin(points[ridge, 0] * 900))
        points[ridge, 1] *= scale
        points[ridge, 2] *= scale
        ridged = trimesh.Trimesh(points, tube.faces, process=False)
        smoothed, report = engine.smooth_joints(ridged, 1.0, wrist=wrist, ankle=-5.0, hands=0.0)
        after = np.asarray(smoothed.vertices)
        radius = lambda p: np.hypot(p[:, 1], p[:, 2])
        self.assertLess(np.ptp(radius(after[ridge])), np.ptp(radius(points[ridge])) * 0.8)
        far = np.abs(points[:, 0]) < 0.05
        np.testing.assert_allclose(after[far], points[far], atol=1e-9)
        self.assertGreater(report['vertices'], 100)
