"""Compare identical authored body cross-sections before and after T posing."""
import importlib
import json
import sys

import bpy
import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.body_fit import calibrated_macros, local_arm_fit, reference_arm_thickness, sections
from anatomy.rig_pose import pose_arms_to_target
import body

bpy.ops.wm.read_factory_settings(use_empty=True)
repos = bpy.context.preferences.extensions.repos
repo = repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
repo.enabled = True
bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
macros = services.TargetService.get_default_macro_info_dict()
macros['gender'] = 0.0
human = services.HumanService.create_human(macro_detail_dict=macros)
services.TargetService.bake_targets(human)
body_group = human.vertex_groups['body'].index
mask = np.asarray([any(g.group == body_group and g.weight > 0 for g in v.groups) for v in human.data.vertices])
human.data.calc_loop_triangles()
faces = np.asarray([triangle.vertices[:] for triangle in human.data.loop_triangles], dtype=np.int64)
faces = faces[mask[faces].all(axis=1)]

def measure():
    points = np.asarray([vertex.co[:] for vertex in human.data.vertices], dtype=np.float64)
    visible = points[mask]
    return sections(points, faces, (visible.min(axis=0), visible.max(axis=0)))

def arm_level():
    points = np.asarray([vertex.co[:] for vertex in human.data.vertices], dtype=np.float64)[mask]
    marks = body.measure(points)
    return (marks['arm_height'] - marks['floor']) / marks['height']

neutral = measure()
neutral_arm = arm_level()
assert np.array_equal(neutral, measure())
rig = services.HumanService.add_builtin_rig(human, 'mixamo')
pose_arms_to_target(human, rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)})
posed = measure()
posed_arm = arm_level()
assert np.linalg.norm(posed[:8] - neutral[:8]) < 1e-5
print(json.dumps({'recipe': macros, 'aPose': neutral.tolist(), 'tPose': posed.tolist(), 'aArm': neutral_arm, 'tArm': posed_arm,
                  'difference': float(np.linalg.norm(posed - neutral))}))
different = dict(macros)
different.update(cupsize=.65)
target = services.HumanService.create_human(macro_detail_dict=different)
services.TargetService.bake_targets(target)
target_rig = services.HumanService.add_builtin_rig(target, 'mixamo')
pose_arms_to_target(target, target_rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)})
group = target.vertex_groups['body'].index
target_mask = np.asarray([any(g.group == group and g.weight > 0 for g in v.groups) for v in target.data.vertices])
points = np.asarray([v.co[:] for v in target.data.vertices], dtype=np.float64)
target.data.calc_loop_triangles()
target_faces = np.asarray([triangle.vertices[:] for triangle in target.data.loop_triangles], dtype=np.int64)
target_faces = target_faces[target_mask[target_faces].all(axis=1)]
visible = points[target_mask]
recipe, metrics = calibrated_macros(services, points, target_faces, (visible.min(axis=0), visible.max(axis=0)), macros)
print(json.dumps({'targetRecipe': different, 'selectedRecipe': recipe, 'fit': metrics}))
assert metrics['used'] and metrics['fittedError'] < metrics['baselineError'] * .9
assert metrics['protectedWithinTolerance'], 'cup fit changed protected neck or arm sections'

heavy = dict(macros)
heavy['weight'] = .35
weighted = services.HumanService.create_human(macro_detail_dict=heavy)
services.TargetService.bake_targets(weighted)
weighted_rig = services.HumanService.add_builtin_rig(weighted, 'mixamo')
pose_arms_to_target(weighted, weighted_rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)})
group = weighted.vertex_groups['body'].index
mask = np.asarray([any(g.group == group and g.weight > 0 for g in v.groups) for v in weighted.data.vertices])
points = np.asarray([v.co[:] for v in weighted.data.vertices], dtype=np.float64)
weighted.data.calc_loop_triangles()
triangles = np.asarray([triangle.vertices[:] for triangle in weighted.data.loop_triangles], dtype=np.int64)
triangles = triangles[mask[triangles].all(axis=1)]
visible = points[mask]
recipe, metrics = calibrated_macros(services, points, triangles, (visible.min(axis=0), visible.max(axis=0)), macros)
assert metrics['protectedWithinTolerance'], 'torso fitting changed protected neck or arm sections'
assert abs(recipe['weight'] - macros['weight']) < .001, 'global weight changed protected anatomy'

synthetic = np.asarray([[.5, .1, .1], [.02, .1, .1], [.98, .1, .1], [.5, 0, 0], [-.5, .1, .1], [0, 0, 1.]])
weights = {'Left': np.asarray([1., 1., 1., 1., 0., 0.]), 'Right': np.asarray([0., 0., 0., 0., 1., 0.])}
bones = {'Left': ([0, 0, 0], [1, 0, 0]), 'Right': ([0, 0, 0], [-1, 0, 0])}
measured = {'leftUpperArm': [.1, .1], 'rightUpperArm': [.1, .1]}
desired = {'leftUpperArm': [.09, .11], 'rightUpperArm': [.09, .11]}
adjusted, changes = local_arm_fit(synthetic, weights, bones, desired, measured)
assert np.linalg.norm(adjusted[0] - synthetic[0]) > 0 and np.linalg.norm(adjusted[4] - synthetic[4]) > 0
np.testing.assert_allclose(adjusted[[1, 2, 3, 5]], synthetic[[1, 2, 3, 5]])
assert changes['Left']['ratio'] == changes['Right']['ratio']

alpha = np.zeros((256, 256), dtype=np.float32)
alpha[20:236, 115:141] = 1
alpha[75:87, 32:224] = 1
reference = reference_arm_thickness(alpha, .2)
assert abs(reference['Left'] - 12 / 215) < 1e-9 and abs(reference['Right'] - 12 / 215) < 1e-9
try:
    reference_arm_thickness(np.ones_like(alpha), .2)
    raise AssertionError('opaque background was accepted as a silhouette')
except ValueError:
    pass
