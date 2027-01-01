"""Inside Blender: what Bit looks at for a clip: frames across its length, from the front and the side, clay or textured as the file is."""
import bpy
import json
import math
import mathutils
import os
import sys
import time
import wave

sys.path.insert(0, '/engine')
from cycles_device import configure
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
bpy.ops.wm.read_factory_settings(use_empty=True)
import_report = import_connected(args['clip'])
scene = bpy.context.scene
armature = next((o for o in scene.objects if o.type == 'ARMATURE'), None)
meshes = [o for o in scene.objects if o.type == 'MESH']
head_follow = bool(args.get('headFollow'))
head_bone = None
if head_follow:
    if armature is None:
        raise ValueError('Head-follow inspection requires an armature')
    head_bone = next((bone for bone in armature.data.bones
                      if bone.name.split(':')[-1].replace('mixamorig', '') == 'Head'), None)
    if head_bone is None:
        raise ValueError('Head-follow inspection requires a Head bone')
take = args.get('take')
morph_tracks = 0
if take:
    # A glTF take can contain one armature slot and several shape-key slots.
    # Activate the matching NLA track on each datablock and silence all others.
    tracks = []
    for obj in scene.objects:
        keys = getattr(obj.data, 'shape_keys', None) if obj.type == 'MESH' else None
        for data, is_morph in ((obj.animation_data, False), (keys.animation_data if keys else None, True)):
            if not data:
                continue
            data.action = None
            selected = [track for track in data.nla_tracks if track.name == take]
            if len(selected) > 1:
                raise ValueError(f'Take {take!r} has duplicate animation tracks on one object')
            for track in data.nla_tracks:
                track.mute = track not in selected
            for track in selected:
                tracks.extend(strip for strip in track.strips if strip.action)
                if is_morph and any(strip.action for strip in track.strips):
                    morph_tracks += 1
    if not tracks:
        raise ValueError(f'Take {take!r} was not found in the exported GLB')
    if args.get('head') and not morph_tracks:
        raise ValueError(f'Take {take!r} has no facial morph animation')
    first = min(strip.frame_start for strip in tracks)
    last = max(strip.frame_end for strip in tracks)
else:
    action = armature.animation_data.action if armature and armature.animation_data and armature.animation_data.action else (bpy.data.actions[0] if bpy.data.actions else None)
    if armature and action:
        armature.animation_data_create()
        armature.animation_data.action = action
    first, last = (int(action.frame_range[0]), int(action.frame_range[1])) if action else (1, 1)
scene.render.engine = 'CYCLES'
scene.cycles.samples = 8
scene.cycles.use_denoising = True
device = configure(scene)
scene.render.resolution_x = scene.render.resolution_y = 384
scene.render.image_settings.file_format = 'JPEG'
scene.render.use_persistent_data = False
world = bpy.data.worlds.new('w')
world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (0.4, 0.4, 0.42, 1)
scene.world = world
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 2.5
sun.rotation_euler = (math.radians(55), 0, math.radians(30))
scene.collection.objects.link(sun)
camera = bpy.data.objects.new('c', bpy.data.cameras.new('c'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera
floor_mesh = bpy.data.meshes.new('floor')
if head_follow:
    neutral_points = [obj.matrix_world @ mathutils.Vector(corner) for obj in meshes for corner in obj.bound_box]
    neutral_low = mathutils.Vector(tuple(min(point[i] for point in neutral_points) for i in range(3)))
    neutral_high = mathutils.Vector(tuple(max(point[i] for point in neutral_points) for i in range(3)))
    neutral_height = neutral_high.z - neutral_low.z
    neutral_target = mathutils.Vector(((neutral_low.x + neutral_high.x) / 2, (neutral_low.y + neutral_high.y) / 2,
                                       neutral_high.z - neutral_height * .09))
    head_offset = neutral_target - armature.matrix_world @ head_bone.head_local


def place_head(low, high, center, reach):
    height = high.z - low.z
    if height <= 1e-8:
        raise ValueError('Cannot frame the speech head on an empty mesh')
    target = mathutils.Vector((center.x, center.y, high.z - height * .09))
    direction = mathutils.Vector((0, -1, 0))
    if head_follow:
        pose = armature.pose.bones[head_bone.name]
        world = armature.matrix_world
        delta = world.to_3x3() @ pose.matrix.to_3x3() @ head_bone.matrix_local.to_3x3().inverted() @ world.to_3x3().inverted()
        direction = (delta @ direction).normalized()
        target = world @ pose.head + delta @ head_offset
    camera.location = target + direction * reach * 3
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = height * .24
    camera.data.clip_end = reach * 10
    return list(direction)


count = int(args.get('frames', 8))
if count < 1 or count > 32:
    raise ValueError('Clip inspection requires between 1 and 32 frames')
frames = [first + (last - first) * i / max(count - 1, 1) for i in range(count)] if take else [first + round((last - first) * i / max(count - 1, 1)) for i in range(count)]
files = []
heads = []
head_directions = []
render_started = time.perf_counter()
for number, frame in enumerate(frames):
    whole = math.floor(frame)
    scene.frame_set(whole, subframe=frame - whole)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        points += [evaluated.matrix_world @ mathutils.Vector(c) for c in evaluated.bound_box]
    low = mathutils.Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = mathutils.Vector(tuple(max(p[i] for p in points) for i in range(3)))
    center = (low + high) / 2
    reach = max((high - low)[0], (high - low)[1], (high - low)[2]) * 1.15
    for name, direction in (('front', (0, -1, 0)), ('side', (1, 0, 0))):
        direction = mathutils.Vector(direction)
        camera.location = center + direction * reach * 3
        camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
        camera.data.ortho_scale = reach
        camera.data.clip_end = reach * 10
        path = f'{OUT}/f{number:02d}_{name}.jpg'
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        files.append(path)
    if args.get('head'):
        head_directions.append(place_head(low, high, center, reach))
        scene.render.resolution_x = scene.render.resolution_y = 512
        path = f'{OUT}/f{number:02d}_head.jpg'
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        heads.append(path)
        scene.render.resolution_x = scene.render.resolution_y = 384
    print('@@' + json.dumps({'stage': 'Rendering the clip', 'value': number + 1, 'max': len(frames)}), flush=True)
fps = scene.render.fps / scene.render.fps_base
video_info = None
if args.get('video') or args.get('bodyVideo'):
    body_video = bool(args.get('bodyVideo'))
    if not body_video and not (take and args.get('head') and head_follow):
        raise ValueError('Speech video requires a named take and a head-follow camera')
    audio_path = args.get('audio')
    if not body_video and (not audio_path or not os.path.isfile(audio_path)):
        raise ValueError('Speech video requires the original WAV input')
    if not bpy.app.build_options.codec_ffmpeg:
        raise RuntimeError('This Blender build cannot encode the speech preview')
    audio_duration = None
    if not body_video:
        with wave.open(audio_path, 'rb') as source:
            audio_duration = source.getnframes() / source.getframerate()
    video_fps = int(args.get('videoFps', 24))
    if video_fps < 1 or video_fps > 60 or (not body_video and audio_duration <= 0):
        raise ValueError('Speech preview has an invalid frame rate or audio duration')
    duration = (last - first) / fps
    if not body_video and abs(duration - audio_duration) > 2 / min(fps, video_fps):
        raise ValueError('Speech audio and animation durations do not match')
    video_count = max(1, math.ceil((duration if body_video else audio_duration) * video_fps))
    if body_video:
        floor_height = float(args.get('floorHeight'))
        if not math.isfinite(floor_height):
            raise ValueError('Body preview requires an inferred floor height')
        bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, floor_height))
        floor = bpy.context.object
        floor.name = 'Inferred floor (diagnostic)'
        material = bpy.data.materials.new('Inferred floor grid')
        material.use_nodes = True
        nodes = material.node_tree.nodes
        checker = nodes.new('ShaderNodeTexChecker')
        checker.inputs['Color1'].default_value = (.36, .36, .38, 1)
        checker.inputs['Color2'].default_value = (.48, .48, .50, 1)
        checker.inputs['Scale'].default_value = 200
        material.node_tree.links.new(checker.outputs['Color'], nodes.get('Principled BSDF').inputs['Base Color'])
        floor.data.materials.append(material)
    scene.render.resolution_x = scene.render.resolution_y = 512
    # Only the user-facing movie uses a broad sun; the contact sheets above
    # retain their original diagnostic lighting and geometry.
    sun.data.angle = math.radians(25)
    video_files = []
    for index in range(video_count):
        position = first + min(index / video_fps, duration) * fps
        whole = math.floor(position)
        scene.frame_set(whole, subframe=position - whole)
        bpy.context.view_layer.update()
        if body_video:
            graph = bpy.context.evaluated_depsgraph_get()
            bounds = [obj.evaluated_get(graph).matrix_world @ mathutils.Vector(corner) for obj in meshes for corner in obj.evaluated_get(graph).bound_box]
            lo = mathutils.Vector(tuple(min(p[i] for p in bounds) for i in range(3)))
            hi = mathutils.Vector(tuple(max(p[i] for p in bounds) for i in range(3)))
            target = (lo + hi) / 2
            direction = mathutils.Vector((1, -2, .35)).normalized()
            camera.location = target + direction * reach * 3
            camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
            camera.data.ortho_scale = reach
        else:
            place_head(low, high, center, reach)
        path = f'{OUT}/speech_{index:06d}.jpg'
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        video_files.append(path)
        print('@@' + json.dumps({'stage': 'Rendering speech preview', 'value': index + 1, 'max': video_count}), flush=True)
    editor = scene.sequence_editor_create()
    strip = editor.strips.new_image(name='Speech frames', filepath=video_files[0], channel=1, frame_start=1)
    for path in video_files[1:]:
        strip.elements.append(os.path.basename(path))
    if not body_video:
        editor.strips.new_sound(name='Original speech', filepath=audio_path, channel=2, frame_start=1)
    scene.frame_start, scene.frame_end = 1, video_count
    scene.render.fps, scene.render.fps_base = video_fps, 1.0
    scene.render.use_sequencer = True
    scene.render.image_settings.media_type = 'VIDEO'
    scene.render.image_settings.file_format = 'FFMPEG'
    scene.render.ffmpeg.format = 'MPEG4'
    scene.render.ffmpeg.codec = 'H264'
    scene.render.ffmpeg.audio_codec = 'NONE' if body_video else 'AAC'
    scene.render.filepath = f'{OUT}/motionPreview.mp4' if body_video else f'{OUT}/speechPreview.mp4'
    bpy.ops.render.render(animation=True)
    video_info = {'file': scene.render.filepath, 'fps': video_fps, 'frames': video_count,
                  'audioDuration': audio_duration, 'animationDuration': duration, 'audioCodec': None if body_video else 'AAC',
                  'floor': {'kind': 'inferred', 'height': floor_height} if body_video else None,
                  'lightingMode': 'soft-studio', 'sunAngleDegrees': 25}
json.dump({'files': files, 'headFiles': heads, 'frames': frames, 'sampleSeconds': [(frame - first) / fps for frame in frames],
           'fps': fps, 'first': first, 'last': last, 'take': take, 'morphTracks': morph_tracks,
           'headFollow': head_follow, 'headDirections': head_directions, 'video': video_info, 'connectedImport': import_report,
           'renderDevice': device['backend'], 'renderDevices': device['devices'], 'renderSeconds': round(time.perf_counter() - render_started, 3)}, open(f'{OUT}/clip.json', 'w'))
