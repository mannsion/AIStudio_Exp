"""MPFB authored arm rig to T-pose without hip or finger distortion."""
import importlib
import math
import os
import sys
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path[:0] = ['/engine', '/engine/tools']
from anatomy.rig_pose import pose_arms_to_target
from anatomy.arm_evidence import hand_surface_directions
from anatomy.arm_poses import apply as apply_arm_pose, elbow_reference


class ArmPoseTests(unittest.TestCase):
    def test_mpfb_a_pose_to_t_pose(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        repos = bpy.context.preferences.extensions.repos
        repo = repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
        repo.enabled = True
        bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
        services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
        human = services.HumanService.create_human()
        services.TargetService.bake_targets(human)
        rig = services.HumanService.add_builtin_rig(human, 'mixamo')
        original_directions = {side: (rig.data.bones[f'mixamorig:{side}Arm'].tail_local - rig.data.bones[f'mixamorig:{side}Arm'].head_local).normalized() for side in ('Left', 'Right')}
        for side, direction in original_directions.items():
            self.assertLess(direction.z, -.05, f'{side} must start in an A-pose')
        groups = {group.index: group.name for group in human.vertex_groups}
        points = np.array([tuple(vertex.co) for vertex in human.data.vertices])
        visible_group = human.vertex_groups['body'].index
        visible = {v.index for v in human.data.vertices if any(g.group == visible_group and g.weight > 0 for g in v.groups)}
        hands = {}
        handsets = {}
        for side in ('Left', 'Right'):
            prefix = 'mixamorig:' + side + 'Hand'
            indices = set()
            for vertex in human.data.vertices:
                deform = [(groups[g.group], g.weight) for g in vertex.groups if g.group in groups and groups[g.group] in rig.data.bones and g.weight > 1e-7]
                if deform and sum(weight for name, weight in deform if name.startswith(prefix)) / sum(weight for _, weight in deform) > .999999:
                    indices.add(vertex.index)
            edges = [(edge.vertices[0], edge.vertices[1]) for edge in human.data.edges if all(v in indices for v in edge.vertices)]
            self.assertGreater(len(edges), 20)
            hands[side] = np.array(edges)
            handsets[side] = indices
        hips = []
        for vertex in human.data.vertices:
            deform = [(groups[g.group], g.weight) for g in vertex.groups if g.group in groups and groups[g.group] in rig.data.bones and g.weight > 1e-7]
            if deform and all(not any(part in name for part in ('Arm', 'Shoulder', 'Hand')) for name, _ in deform):
                hips.append(vertex.index)
        self.assertGreater(len(hips), 100)
        pose_arms_to_target(human, rig, {'Left': (1, 0, 0), 'Right': (-1, 0, 0)})
        after = np.array([tuple(vertex.co) for vertex in human.data.vertices])
        hip_delta = float(np.linalg.norm(after[hips] - points[hips], axis=1).max())
        self.assertLess(hip_delta, 1e-5)
        hand_errors = {}
        for side, edges in hands.items():
            boundary = np.array([(edge.vertices[0], edge.vertices[1]) for edge in human.data.edges
                                 if (edge.vertices[0] in handsets[side]) != (edge.vertices[1] in handsets[side]) and all(v in visible for v in edge.vertices)])
            base = np.linalg.norm(points[boundary[:, 0]] - points[boundary[:, 1]], axis=1)
            changed = np.linalg.norm(after[boundary[:, 0]] - after[boundary[:, 1]], axis=1)
            boundary_vertices = set(boundary.ravel().tolist())
            wrist_faces = [poly for poly in human.data.polygons if len(poly.vertices) >= 3 and any(v in boundary_vertices for v in poly.vertices) and all(v in visible for v in poly.vertices)]
            def area(coords, face):
                v = list(face.vertices)
                return sum(np.linalg.norm(np.cross(coords[v[i]] - coords[v[0]], coords[v[i + 1]] - coords[v[0]])) / 2 for i in range(1, len(v) - 1))
            prior = np.array([area(points, face) for face in wrist_faces])
            posed = np.array([area(after, face) for face in wrist_faces])
            positive = prior > 1e-10
            minimum = float((posed[positive] / prior[positive]).min())
            print(f'WRIST_EDGES {side} count={len(boundary)} max_ratio={float((changed / np.maximum(base, 1e-9)).max()):.5f} max_edge={float(changed.max()):.6f} base_max={float(base.max()):.6f} area_min_ratio={minimum:.5f} height={float(np.ptp(points[:,2])):.6f}', flush=True)
            self.assertLess(float(changed.max()), float(base.max()) * 1.15)
            self.assertGreater(minimum, .2)

            before_lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
            after_lengths = np.linalg.norm(after[edges[:, 0]] - after[edges[:, 1]], axis=1)
            hand_errors[side] = float(np.abs(after_lengths - before_lengths).max())
            self.assertLess(hand_errors[side], 1e-5)
            bone = rig.data.bones[f'mixamorig:{side}Arm']
            direction = (bone.tail_local - bone.head_local).normalized()
            self.assertGreater(direction.x if side == 'Left' else -direction.x, .999)
            self.assertLess(abs(direction.z), .01)
            forearm = rig.data.bones[f'mixamorig:{side}ForeArm']
            print(f'FOREARM_DIRECTION {side} {tuple(round(x, 5) for x in (forearm.tail_local - forearm.head_local).normalized())}', flush=True)
            wrist = rig.data.bones[f'mixamorig:{side}Hand'].head_local
            index = rig.data.bones[f'mixamorig:{side}HandIndex1'].head_local
            pinky = rig.data.bones[f'mixamorig:{side}HandPinky1'].head_local
            palm = (index - wrist).cross(pinky - wrist).normalized()
            print(f'PALM_NORMAL {side} {tuple(round(x, 5) for x in palm)}', flush=True)
            thumb = rig.data.bones[f'mixamorig:{side}HandThumb3'].tail_local
            pinky_tip = rig.data.bones[f'mixamorig:{side}HandPinky3'].tail_local
            palm_view, dorsal_view = hand_surface_directions(rig, side)
            self.assertGreater(dorsal_view.z, .8, f'{side} dorsal surface must face upward in the authored rest pose')
            self.assertLess(palm_view.z, -.8, f'{side} palm must face downward in the authored rest pose')
            self.assertLess(thumb.y, pinky_tip.y, f'{side} thumb must remain on the forward side of the hand')
            first = rig.data.bones[f'mixamorig:{side}HandMiddle1'].head_local
            last = rig.data.bones[f'mixamorig:{side}HandMiddle3'].tail_local
            finger = (last - first).normalized()
            print(f'HAND_DIRECTION {side} {tuple(round(x, 5) for x in finger)}', flush=True)
            self.assertGreater(finger.x if side == 'Left' else -finger.x, .9)
        print(f'T_POSE_EVIDENCE start_z={[round(original_directions[side].z, 5) for side in ("Left", "Right")]} hip_max={hip_delta:.9g} hand_edge_max={hand_errors} hip_vertices={len(hips)} hand_edges={[len(hands[side]) for side in ("Left", "Right")]}', flush=True)
        mask_states = [(mod, mod.show_viewport) for mod in human.modifiers if mod.type == 'MASK']
        for modifier, _ in mask_states:
            modifier.show_viewport = False
        for side in ('Left', 'Right'):
            reference = elbow_reference(human, side)
            faces = [tuple(face) for face in reference[0] if all(int(index) in visible for index in face)]
            self.assertGreater(len(faces), 10)
            apply_arm_pose(rig, side, 'elbow')
            evaluated = human.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = evaluated.to_mesh()
            try:
                posed = [human.matrix_world @ vertex.co for vertex in mesh.vertices]
            finally:
                evaluated.to_mesh_clear()
            tree = BVHTree.FromPolygons(posed, faces, all_triangles=True)
            edges = {tuple(sorted((face[index], face[(index + 1) % 3]))) for face in faces for index in range(3)}
            epsilon = float(np.ptp(points[:, 2])) * 1e-6
            crossings = 0
            for first, last in edges:
                start, end = posed[first], posed[last]
                direction = end - start
                length = direction.length
                if length <= 2 * epsilon:
                    continue
                direction.normalize()
                origin, remaining = start + direction * epsilon, length - 2 * epsilon
                for _ in range(8):
                    hit, _, face_index, distance = tree.ray_cast(origin, direction, remaining)
                    if hit is None:
                        break
                    if not any(min((posed[index] - start).length, (posed[index] - end).length) < 3 * epsilon for index in faces[face_index]):
                        crossings += 1
                        break
                    advance = distance + 2 * epsilon
                    remaining -= advance
                    if remaining <= 0:
                        break
                    origin += direction * advance
            self.assertLessEqual(crossings, 4, f'{side} neutral-to-flexed elbow has excessive self-crossings')
        for modifier, state in mask_states:
            modifier.show_viewport = state
        for bone in rig.pose.bones:
            bone.matrix_basis.identity()
        bpy.context.view_layer.update()
        skin_path = os.environ.get('AISTUDIO_NATIVE_SKIN')
        if skin_path:
            self.check_native_nail_side(human, rig, skin_path)

    def check_native_nail_side(self, human, rig, skin_path):
        from bpy_extras.object_utils import world_to_camera_view
        material = bpy.data.materials.new('native_skin')
        material.use_nodes = True
        image = material.node_tree.nodes.new('ShaderNodeTexImage')
        image.image = bpy.data.images.load(skin_path)
        material.node_tree.links.new(image.outputs['Color'], material.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
        human.data.materials.clear()
        human.data.materials.append(material)
        for polygon in human.data.polygons:
            polygon.material_index = 0
        human.data.shade_smooth()
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 8
        scene.cycles.use_denoising = True
        scene.render.resolution_x = scene.render.resolution_y = 512
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = 'PNG'
        world = bpy.data.worlds.new('native skin test')
        world.use_nodes = True
        world.node_tree.nodes['Background'].inputs[0].default_value = (.5, .5, .5, 1)
        world.node_tree.nodes['Background'].inputs[1].default_value = .8
        scene.world = world
        for rotation, energy in (((math.radians(50), 0, math.radians(30)), 3.0), ((math.radians(70), 0, math.radians(200)), 1.2)):
            light = bpy.data.objects.new('test sun', bpy.data.lights.new('test sun', 'SUN'))
            light.data.energy = energy
            light.rotation_euler = rotation
            scene.collection.objects.link(light)
        camera = bpy.data.objects.new('test camera', bpy.data.cameras.new('test camera'))
        camera.data.type = 'ORTHO'
        scene.collection.objects.link(camera)
        scene.camera = camera
        fill = bpy.data.objects.new('hand fill', bpy.data.lights.new('hand fill', 'SUN'))
        fill.data.energy = 1.5
        fill.data.use_shadow = False
        scene.collection.objects.link(fill)
        names = {g.index: g.name for g in human.vertex_groups}
        points = [v.co.copy() for v in human.data.vertices if any(names.get(g.group, '').startswith('mixamorig:LeftHand') and g.weight > .1 for g in v.groups)]
        low = Vector(tuple(min(point[i] for point in points) for i in range(3)))
        high = Vector(tuple(max(point[i] for point in points) for i in range(3)))
        center = (low + high) / 2
        palm, dorsal = hand_surface_directions(rig, 'Left')
        with tempfile.TemporaryDirectory() as directory:
            samples = {}
            projections = {}
            for label, direction in (('palm', palm), ('dorsal', dorsal)):
                camera.location = center + direction * 4
                camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
                fill.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
                basis = camera.rotation_euler.to_matrix()
                projected = [basis.transposed() @ (point - center) for point in points]
                camera.data.ortho_scale = max(max(point.x for point in projected) - min(point.x for point in projected),
                                             max(point.y for point in projected) - min(point.y for point in projected)) * 1.35
                path = os.path.join(directory, label + '.png')
                scene.render.filepath = path
                bpy.ops.render.render(write_still=True)
                loaded = bpy.data.images.load(path, check_existing=False)
                samples[label] = np.array(loaded.pixels[:], dtype=np.float32).reshape(512, 512, 4)[::-1]
                bpy.data.images.remove(loaded)
                finger = rig.data.bones['mixamorig:LeftHandMiddle3']
                positions = [rig.matrix_world @ finger.head_local.lerp(finger.tail_local, share) for share in (.25, .8)]
                projections[label] = [world_to_camera_view(scene, camera, point) for point in positions]
            def red_green(label, position):
                x = min(509, max(2, round(position.x * 511)))
                y = min(509, max(2, round((1 - position.y) * 511)))
                pixels = samples[label][y-2:y+3, x-2:x+3, :3].mean(axis=(0, 1))
                return float(pixels[0] - pixels[1])
            dorsal_skin, dorsal_nail = [red_green('dorsal', point) for point in projections['dorsal']]
            palm_skin, palm_tip = [red_green('palm', point) for point in projections['palm']]
            print(f'NAIL_SIDE_EVIDENCE dorsal_nail={dorsal_nail:.5f} dorsal_skin={dorsal_skin:.5f} palm_tip={palm_tip:.5f} palm_skin={palm_skin:.5f}', flush=True)
            self.assertLess(dorsal_nail, dorsal_skin, 'The native nail should face the dorsal camera')
            self.assertLess(abs(palm_tip - palm_skin), .08, 'The corresponding palm fingertip should remain skin')


if __name__ == '__main__':
    unittest.main(argv=[__file__])
