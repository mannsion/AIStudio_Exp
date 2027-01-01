"""Compare MPFB elbow and wrist preservation under rest-pose baking."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.rig_pose import pose_arms_to_target


def areas(points, faces):
    v = points[faces]
    return (np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
            + np.linalg.norm(np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]), axis=1)) / 2


def joint_data(human, first, second):
    a, b = human.vertex_groups[first].index, human.vertex_groups[second].index
    selected = set()
    visible = human.vertex_groups['body'].index
    for vertex in human.data.vertices:
        weights = {group.group: group.weight for group in vertex.groups}
        if weights.get(a, 0) > .05 and weights.get(b, 0) > .05 and weights.get(visible, 0) > 0:
            selected.add(vertex.index)
    faces = np.array([tuple(poly.vertices) for poly in human.data.polygons
                      if len(poly.vertices) == 4 and all(index in selected for index in poly.vertices)], dtype=np.int64)
    return np.array(sorted(selected)), faces


def section(points, ids, axis):
    axis = axis / np.linalg.norm(axis)
    plane = np.eye(3) - np.outer(axis, axis)
    values = np.linalg.eigvalsh(np.cov((points[ids] @ plane).T))
    return float(np.sqrt(max(values[-1] * values[-2], 0)))


class PoseVolumeTests(unittest.TestCase):
    def test_joint_area_and_section(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        repo = bpy.context.preferences.extensions.repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
        repo.enabled = True
        bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
        services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
        human = services.HumanService.create_human()
        services.TargetService.bake_targets(human)
        rig = services.HumanService.add_builtin_rig(human, 'mixamo')
        original = np.array([tuple(v.co) for v in human.data.vertices])
        joints = {'elbow': joint_data(human, 'mixamorig:LeftArm', 'mixamorig:LeftForeArm'),
                  'wrist': joint_data(human, 'mixamorig:LeftForeArm', 'mixamorig:LeftHand')}
        for ids, faces in joints.values():
            self.assertGreater(len(ids), 20)
            self.assertGreater(len(faces), 10)
        arm = rig.data.bones['mixamorig:LeftArm']
        axis_before = np.array(arm.tail_local - arm.head_local)
        baseline = {name: (areas(original, faces), section(original, ids, axis_before)) for name, (ids, faces) in joints.items()}
        outcomes = {}
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'neutral.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            for use_dqs in (False, True):
                bpy.ops.wm.open_mainfile(filepath=path)
                human = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and obj.vertex_groups.get('body'))
                rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
                pose_arms_to_target(human, rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)}, preserve_volume=use_dqs)
                posed = np.array([tuple(v.co) for v in human.data.vertices])
                for name, (ids, faces) in joints.items():
                    old_area, old_section = baseline[name]
                    ratio = areas(posed, faces) / np.maximum(old_area, 1e-12)
                    outcomes[use_dqs, name] = (float(np.quantile(ratio, .05)), float(section(posed, ids, np.array([1, 0, 0])) / old_section))
                    print(f'JOINT_EVIDENCE {"DQS" if use_dqs else "LBS"} {name} area_p05={outcomes[use_dqs,name][0]:.6f} section_ratio={outcomes[use_dqs,name][1]:.6f}', flush=True)
        for name in joints:
            self.assertGreater(outcomes[True, name][0], 0)
            self.assertGreater(outcomes[True, name][1], 0)
        self.assertGreater(outcomes[True, 'elbow'][0], outcomes[False, 'elbow'][0])
        self.assertGreater(outcomes[True, 'elbow'][1], outcomes[False, 'elbow'][1])
        self.assertGreater(outcomes[True, 'elbow'][0], .64)
        self.assertLess(abs(outcomes[True, 'elbow'][1] - 1), .025)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
