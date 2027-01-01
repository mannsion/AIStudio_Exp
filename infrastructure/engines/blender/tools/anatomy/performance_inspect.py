"""Inspect retained retargeted motion without creating a Motion attempt."""
import hashlib
import json
import math
import os
import struct
import sys
import time

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, '/engine')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anatomy.performance_poses import select_peaks
from cycles_device import configure
from gltf_import import import_connected
from shoulder_recipe import install_live
from soma import validate_deform_skeleton


def digest(path):
    value = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_glb(path):
    with open(path, 'rb') as handle:
        header = handle.read(20)
        if len(header) != 20 or header[:4] != b'glTF' or struct.unpack_from('<I', header, 4)[0] != 2:
            raise ValueError('Performance inspection requires binary glTF inputs')
        length, kind = struct.unpack_from('<II', header, 12)
        if kind != 0x4e4f534a:
            raise ValueError('Performance GLB has no JSON chunk')
        document = json.loads(handle.read(length))
        chunk = handle.read(8)
        if len(chunk) != 8:
            raise ValueError('Performance GLB has no binary chunk')
        length, kind = struct.unpack('<II', chunk)
        if kind != 0x004e4942:
            raise ValueError('Performance GLB has an invalid binary chunk')
        binary = handle.read(length)
        if len(binary) != length:
            raise ValueError('Performance GLB binary chunk is truncated')
    return document, binary


def compact(value):
    if isinstance(value, dict):
        defaults = {'mode': 4, 'texCoord': 0, 'baseColorFactor': [1., 1., 1., 1.],
                    'emissiveFactor': [0., 0., 0.], 'metallicFactor': 1., 'roughnessFactor': 1.,
                    'alphaMode': 'OPAQUE', 'doubleSided': False, 'alphaCutoff': .5,
                    'wrapS': 10497, 'wrapT': 10497, 'byteOffset': 0, 'normalized': False}
        return {key: compact(item) for key, item in value.items()
                if item is not None and (key not in defaults or item != defaults[key])}
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def require_retargeted_actor(rig_path, clip_path):
    """The replay may append animation, but must not change the selected actor."""
    rig, source = read_glb(rig_path)
    clip, output = read_glb(clip_path)
    for key in ('nodes', 'skins', 'meshes', 'materials', 'images', 'textures', 'samplers', 'scenes'):
        if compact(rig.get(key, [])) != compact(clip.get(key, [])):
            raise ValueError(f'Retargeted inspection clip changed Rig {key}')
    for key in ('accessors', 'bufferViews'):
        original = rig.get(key, [])
        if compact(original) != compact(clip.get(key, [])[:len(original)]):
            raise ValueError(f'Retargeted inspection clip changed Rig {key}')
    length = int(rig.get('buffers', [{}])[0].get('byteLength', len(source)))
    if len(output) < length or source[:length] != output[:length]:
        raise ValueError('Retargeted inspection clip changed Rig binary data')
    if len(clip.get('animations', [])) != 1:
        raise ValueError('Retargeted inspection clip requires exactly one animation')


def render(args):
    rig_path, clip_path, out = (args[key] for key in ('rig', 'clip', 'out'))
    require_retargeted_actor(rig_path, clip_path)
    source = None
    if args.get('source'):
        with open(args['sourceMetadata'], encoding='utf-8') as handle:
            source = json.load(handle)
        if source.get('kind') != 'motionbricks-bvh' or source.get('sha256') != digest(args['source']) or source.get('fps') != 30:
            raise ValueError('MotionBricks source metadata does not match the BVH')
        count = source.get('sourceFrames')
        start_seconds = source.get('startSeconds')
        if not isinstance(count, int) or not isinstance(start_seconds, (float, int)) or not math.isfinite(start_seconds) or start_seconds < 0:
            raise ValueError('MotionBricks source frame count is invalid')
    else:
        with np.load(args['soma'], allow_pickle=False) as data:
            if 'global_rot_mats' not in data or data['global_rot_mats'].ndim != 4:
                raise ValueError('Retained SOMA has no frame-aligned global rotations')
            count = len(data['global_rot_mats'])
    if count < 2:
        raise ValueError('Retained performance needs at least two frames')
    fps = 30
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.render.fps_base = 1.
    import_report = import_connected(clip_path)
    rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE']
    meshes = [obj for obj in scene.objects if obj.type == 'MESH']
    if len(rigs) != 1 or not meshes:
        raise ValueError('Performance inspection needs one Rig and visible meshes')
    rig = rigs[0]
    bones = rig.data.bones
    skeleton = validate_deform_skeleton([bone.name for bone in bones],
                                        {bone.name: bone.parent.name if bone.parent else None for bone in bones})
    data = rig.animation_data
    action = data.action if data else None
    if action is None:
        raise ValueError('Retargeted inspection clip has no active armature animation')
    first, last = map(float, action.frame_range)
    if abs((last - first) - (count - 1)) > 1e-3:
        raise ValueError('Retargeted clip and retained SOMA frame counts differ')
    required = ('Hips', 'Spine2', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand',
                'RightArm', 'RightForeArm', 'RightHand')
    for key in required:
        if f'mixamorig:{key}' not in rig.pose.bones:
            raise ValueError(f'Performance Rig is missing {key}')
    recipe = rig.get('aistudio_shoulder_recipe')
    installed = install_live(rig, meshes)
    rest_spine = bones['mixamorig:Spine2'].matrix_local.to_quaternion().to_matrix()
    samples = {side: {'upper': [], 'forearm': [], 'torso': []} for side in ('Left', 'Right')}
    rest_upper = {}
    for side in samples:
        upper = bones[f'mixamorig:{side}ForeArm'].head_local - bones[f'mixamorig:{side}Arm'].head_local
        rest_upper[side] = np.asarray(rest_spine.inverted() @ upper, dtype=np.float64)
    for index in range(count):
        frame = first + index
        scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
        bpy.context.view_layer.update()
        torso = np.asarray(rig.pose.bones['mixamorig:Spine2'].matrix.to_quaternion().to_matrix())
        for side in samples:
            shoulder = rig.pose.bones[f'mixamorig:{side}Arm'].head
            elbow = rig.pose.bones[f'mixamorig:{side}ForeArm'].head
            wrist = rig.pose.bones[f'mixamorig:{side}Hand'].head
            samples[side]['upper'].append(np.asarray(elbow - shoulder))
            samples[side]['forearm'].append(np.asarray(wrist - elbow))
            samples[side]['torso'].append(torso)
    peaks = {}
    for side in samples:
        selected = select_peaks(rest_upper[side], samples[side]['upper'], samples[side]['forearm'], samples[side]['torso'])
        for kind, item in selected.items():
            item['seconds'] = item['sourceFrame'] / fps
            if source:
                item['sourceSeconds'] = start_seconds + item['seconds']
            peaks.setdefault(kind, {})[side] = item
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = int(args.get('samples', 8))
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'Standard'
    device = configure(scene)
    world = bpy.data.worlds.new('Performance inspection world')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (.4, .4, .42, 1)
    world.node_tree.nodes['Background'].inputs[1].default_value = 1.
    scene.world = world
    sun = bpy.data.objects.new('Performance inspection light', bpy.data.lights.new('Performance inspection light', 'SUN'))
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(55), 0, math.radians(30))
    scene.collection.objects.link(sun)
    camera = bpy.data.objects.new('Performance inspection camera', bpy.data.cameras.new('Performance inspection camera'))
    camera.data.type = 'ORTHO'
    scene.collection.objects.link(camera)
    scene.camera = camera
    base = np.asarray([rig.matrix_world @ bone.head_local for bone in bones])
    height = float(np.ptp(base[:, 2]))
    if height <= 1e-8:
        raise ValueError('Performance Rig height is invalid')
    up = (rig.matrix_world.to_3x3() @ (bones['mixamorig:Head'].head_local - bones['mixamorig:Hips'].head_local)).normalized()
    left = rig.matrix_world.to_3x3() @ (bones['mixamorig:LeftUpLeg'].head_local - bones['mixamorig:RightUpLeg'].head_local)
    left = (left - up * left.dot(up)).normalized()
    front = left.cross(up).normalized()
    if min(up.length, left.length, front.length) <= 1e-8:
        raise ValueError('Performance Rig frame is degenerate')
    images = {'performanceElbow': [], 'performanceShoulder': [], 'performanceBody': []}
    render_start = time.perf_counter()

    def at(index):
        frame = first + index
        scene.frame_set(math.floor(frame), subframe=frame - math.floor(frame))
        bpy.context.view_layer.update()

    def shoot(role, label, index, center, direction, scale):
        camera.data.ortho_scale = scale
        camera.data.clip_end = height * 20
        camera.location = center + direction * height * 4
        camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
        path = os.path.join(out, f'{role}-{len(images[role])}.png')
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        images[role].append({'file': path, 'name': f'{label} frame {index} ({index / fps:.2f}s)'})

    for kind, role in (('elbow', 'performanceElbow'), ('shoulder', 'performanceShoulder')):
        for side in ('Left', 'Right'):
            index = peaks[kind][side]['sourceFrame']
            at(index)
            bone = rig.pose.bones[f'mixamorig:{side}'+('ForeArm' if kind == 'elbow' else 'Arm')]
            center = rig.matrix_world @ bone.head
            for direction, view in ((front, 'front'), (left if side == 'Left' else -left, 'side')):
                shoot(role, f'{side} {kind} {view}', index, center, direction, height * (.32 if kind == 'elbow' else .38))
    body_frames = sorted({item['sourceFrame'] for group in peaks.values() for item in group.values()})
    for index in body_frames:
        at(index)
        graph = bpy.context.evaluated_depsgraph_get()
        corners = [obj.evaluated_get(graph).matrix_world @ Vector(corner)
                   for obj in meshes for corner in obj.evaluated_get(graph).bound_box]
        low = Vector(tuple(min(point[axis] for point in corners) for axis in range(3)))
        high = Vector(tuple(max(point[axis] for point in corners) for axis in range(3)))
        shoot('performanceBody', 'body front', index, (low + high) * .5, front, max(high - low) * 1.08)
    ablation = None
    if 'ablationSourceSeconds' in args:
        requested = float(args['ablationSourceSeconds'])
        origin = start_seconds if source else 0.
        if not math.isfinite(requested) or requested < origin or requested > origin + (count - 1) / fps + 1e-6:
            raise ValueError('Requested neck ablation time lies outside the sampled clip')
        index = min(count - 1, round((requested - origin) * fps))
        if 'mixamorig:Neck' not in rig.pose.bones:
            raise ValueError('Neck ablation requires the Neck bone')
        at(index)
        center = rig.matrix_world @ rig.pose.bones['mixamorig:Neck'].head
        posed_torso = (rig.matrix_world @ rig.pose.bones['mixamorig:Spine2'].matrix).copy()
        angles = {}
        for name in ('Neck', 'Head', 'Spine2'):
            rotation = rig.pose.bones[f'mixamorig:{name}'].matrix_basis.to_quaternion()
            angles[name] = math.degrees(2 * math.acos(min(1., abs(float(rotation.normalized().w)))))
        diffuse = bpy.data.materials.new('Inspection plain diffuse')
        diffuse.diffuse_color = (.55, .42, .34, 1.)
        diffuse.use_nodes = True
        diffuse.node_tree.nodes.clear()
        node = diffuse.node_tree.nodes.new('ShaderNodeBsdfDiffuse')
        node.inputs['Color'].default_value = (.55, .42, .34, 1.)
        output = diffuse.node_tree.nodes.new('ShaderNodeOutputMaterial')
        diffuse.node_tree.links.new(node.outputs['BSDF'], output.inputs['Surface'])
        images['performanceNeck'] = []
        for direction, view in ((front, 'front'), ((front + left * .7).normalized(), 'oblique')):
            scene.view_layers[0].material_override = None
            shoot('performanceNeck', f'{view} PBR', index, center, direction, height * .42)
            scene.view_layers[0].material_override = diffuse
            shoot('performanceNeck', f'{view} plain diffuse', index, center, direction, height * .42)
        body = max(meshes, key=lambda obj: len(obj.data.vertices))
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = body.evaluated_get(graph)
        evaluated_mesh = evaluated.to_mesh()
        vertices = [tuple(vertex.co) for vertex in evaluated_mesh.vertices]
        faces = [tuple(face.vertices) for face in evaluated_mesh.polygons]
        evaluated.to_mesh_clear()
        snapshot_mesh = bpy.data.meshes.new('Inspection evaluated surface')
        snapshot_mesh.from_pydata(vertices, [], faces)
        snapshot_mesh.update()
        for face in snapshot_mesh.polygons:
            face.use_smooth = True
        snapshot = bpy.data.objects.new('Inspection evaluated surface', snapshot_mesh)
        scene.collection.objects.link(snapshot)
        snapshot.matrix_world = evaluated.matrix_world.copy()
        body.hide_render = True
        for direction, view in ((front, 'front'), ((front + left * .7).normalized(), 'oblique')):
            shoot('performanceNeck', f'{view} recomputed normals', index, center, direction, height * .42)
        bm = bmesh.new()
        bm.from_mesh(snapshot_mesh)
        before_count = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=height * 1e-6)
        merged_count = before_count - len(bm.verts)
        tree = KDTree(len(bm.verts))
        for number, vertex in enumerate(bm.verts):
            tree.insert(vertex.co, number)
        tree.balance()
        max_displacement = max((tree.find(Vector(vertex))[2] for vertex in vertices), default=0.)
        bm.to_mesh(snapshot_mesh)
        bm.free()
        snapshot_mesh.update()
        for face in snapshot_mesh.polygons:
            face.use_smooth = True
        for direction, view in ((front, 'front'), ((front + left * .7).normalized(), 'oblique')):
            shoot('performanceNeck', f'{view} welded recomputed normals', index, center, direction, height * .42)
        bpy.data.objects.remove(snapshot, do_unlink=True)
        body.hide_render = False
        rig.data.pose_position = 'REST'
        bpy.context.view_layer.update()
        rest_torso = rig.matrix_world @ rig.pose.bones['mixamorig:Spine2'].matrix
        rest_from_posed = rest_torso @ posed_torso.inverted()
        rest_center = rest_from_posed @ center
        for direction, view in ((front, 'front'), ((front + left * .7).normalized(), 'oblique')):
            rest_direction = (rest_from_posed.to_3x3() @ direction).normalized()
            shoot('performanceNeck', f'{view} REST diffuse torso aligned, camera at', index, rest_center, rest_direction, height * .42)
        rig.data.pose_position = 'POSE'
        scene.view_layers[0].material_override = None
        ablation = {'requestedSourceSeconds': requested, 'sourceFrame': index,
                    'seconds': index / fps, 'sourceSeconds': origin + index / fps,
                    'views': ['front', 'oblique'], 'materials': ['PBR', 'plain diffuse'], 'restPoseDiffuse': True,
                    'restCamera': 'torso-relative', 'restRelativeAnglesDegrees': angles,
                    'normalDiagnostics': {'mergedVertices': merged_count, 'maxPositionDisplacement': max_displacement,
                                          'weldDistance': height * 1e-6, 'space': 'evaluated mesh local'}}
    return {'images': images, 'rigSha256': digest(rig_path), 'clipSha256': digest(clip_path),
            **({'source': source, 'sourceSha256': digest(args['source'])} if source else {'somaSha256': digest(args['soma'])}),
            'fps': fps, 'sourceFrames': count, 'peaks': peaks,
            'skeleton': skeleton, 'shoulderRecipe': recipe, 'liveRecipeMeshes': sorted(installed), 'connectedImport': import_report,
            **({'neckAblation': ablation} if ablation else {}),
            'renderDevice': device['backend'], 'renderDevices': device.get('devices', []),
            'renderSeconds': round(time.perf_counter() - render_start, 3)}


if __name__ == '__main__':
    args = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))
    metrics = render(args)
    with open(os.path.join(args['out'], 'performance.json'), 'w', encoding='utf-8') as handle:
        json.dump(metrics, handle)
