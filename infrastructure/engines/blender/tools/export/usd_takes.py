"""Package independently selectable USD takes with their texture dependencies."""
import json
import math
import os
import tempfile
import zipfile

import bpy
from pxr import Sdf, Usd, UsdShade, UsdSkel
from export.correctives import PREFIX as CORRECTIVE_PREFIX


def _stage_info(path, root, allowed_correctives):
    stage = Usd.Stage.Open(path)
    if not stage:
        raise RuntimeError('The exported USD stage could not be reopened')
    skeletons, meshes, animations, assets = {}, {}, {}, set()
    for prim in stage.Traverse():
        if prim.IsA(UsdSkel.Skeleton):
            skeletons[str(prim.GetPath())] = list(UsdSkel.Skeleton(prim).GetJointsAttr().Get() or [])
        elif prim.IsA(UsdSkel.Animation):
            animation = UsdSkel.Animation(prim)
            names = list(animation.GetBlendShapesAttr().Get() or [])
            curve = animation.GetBlendShapeWeightsAttr()
            forbidden = [index for index, name in enumerate(names)
                         if name.startswith(CORRECTIVE_PREFIX) and name not in allowed_correctives]
            for time in curve.GetTimeSamples():
                values = curve.Get(time) or []
                if any(index < len(values) and abs(values[index]) > 1e-6 for index in forbidden):
                    raise RuntimeError('USD take contains a corrective from another clip')
            animations[str(prim.GetPath())] = {
                'joints': list(animation.GetJointsAttr().Get() or []),
                'blendShapes': names,
                'samples': max(animation.GetTranslationsAttr().GetNumTimeSamples(),
                               animation.GetRotationsAttr().GetNumTimeSamples(),
                               animation.GetBlendShapeWeightsAttr().GetNumTimeSamples()),
            }
        elif prim.GetTypeName() == 'Mesh':
            binding = prim.GetRelationship('skel:skeleton')
            blend = prim.GetAttribute('skel:blendShapes')
            meshes[str(prim.GetPath())] = {'skeleton': [str(path) for path in binding.GetTargets()] if binding else [],
                                           'blendShapes': list(blend.Get() or []) if blend else []}
        if prim.IsA(UsdShade.Shader):
            for item in UsdShade.Shader(prim).GetInputs():
                value = item.Get()
                if isinstance(value, Sdf.AssetPath) and value.path:
                    if not value.resolvedPath:
                        raise RuntimeError(f'USD texture could not be resolved: {value.path}')
                    resolved = os.path.realpath(value.resolvedPath)
                    if os.path.commonpath((os.path.realpath(root), resolved)) != os.path.realpath(root):
                        raise RuntimeError(f'USD texture is outside the package: {value.path}')
                    assets.add(os.path.relpath(resolved, root).replace(os.sep, '/'))
    signature = {'skeletons': skeletons, 'meshes': meshes,
                 'animations': {name: {'joints': value['joints'], 'blendShapes': value['blendShapes']}
                                for name, value in animations.items()}}
    return signature, animations, assets, float(stage.GetTimeCodesPerSecond())


def export_usd_takes(armature, meshes, takes, output, defaults, corrective_names):
    """Export each NLA take separately and bundle it with shared images."""
    scene = bpy.context.scene
    datablocks = []
    for obj in [armature] + list(meshes) if armature else list(meshes):
        if obj.animation_data:
            datablocks.append(obj.animation_data)
        if obj.type == 'MESH' and obj.data.shape_keys and obj.data.shape_keys.animation_data:
            datablocks.append(obj.data.shape_keys.animation_data)
    saved = [(data, data.action, [(track, track.mute) for track in data.nla_tracks]) for data in datablocks]
    original_frame, original_start, original_end = scene.frame_current, scene.frame_start, scene.frame_end
    names = list(takes) if takes else ['rest']
    if len(names) != len(set(names)):
        raise ValueError('USD take names must be unique')
    manifest = {'format': 'USD takes with shared textures', 'takes': [], 'textures': []}
    try:
        with tempfile.TemporaryDirectory(prefix='aistudio-usd-takes-') as folder:
            reference = None
            assets = set()
            for index, name in enumerate(names):
                # Evaluation of one take can leave shape values at its last
                # sample. Reset the authored neutral state before each take.
                for data, _, states in saved:
                    data.action = None
                    for track, _ in states:
                        track.mute = True
                scene.frame_set(math.floor(min((strip.frame_start for data, _, states in saved
                                                for track, _ in states for strip in track.strips), default=0)) - 1)
                for obj in meshes:
                    values = defaults.get(obj, {})
                    if obj.data.shape_keys:
                        for block in obj.data.shape_keys.key_blocks:
                            if block.name != 'Basis':
                                block.value = values.get(block.name, 0.)
                if armature:
                    for bone in armature.pose.bones:
                        bone.matrix_basis.identity()
                bpy.context.view_layer.update()
                selected = []
                for data, _, states in saved:
                    for track, _ in states:
                        track.mute = track.name != name
                        if not track.mute:
                            selected.extend(strip for strip in track.strips if strip.action)
                if takes and not selected:
                    raise RuntimeError(f'USD take {name!r} has no matching animation track')
                start = min((strip.frame_start for strip in selected), default=0.)
                end = max((strip.frame_end for strip in selected), default=start)
                scene.frame_start, scene.frame_end = math.floor(start), max(math.ceil(end), math.floor(start))
                scene.frame_set(scene.frame_start)
                # Setting the selected frame may restore stale values left by
                # glTF's NLA sampling, even after all foreign tracks were muted.
                # Clear only foreign corrective channels after that evaluation;
                # selected corrective, facial and skeletal curves stay live.
                allowed = set(corrective_names.get(name, ()))
                for obj in meshes:
                    keys = obj.data.shape_keys
                    if not keys:
                        continue
                    values = defaults.get(obj, {})
                    for block in keys.key_blocks:
                        if block.name.startswith(CORRECTIVE_PREFIX) and block.name not in allowed:
                            block.value = values.get(block.name, 0.)
                    keys.update_tag()
                bpy.context.view_layer.update()
                filename = f'take-{index:03d}.usdc'
                path = os.path.join(folder, filename)
                bpy.ops.wm.usd_export(filepath=path, export_animation=bool(selected), export_armatures=True,
                                      export_shapekeys=True, export_textures_mode='NEW',
                                      generate_preview_surface=True, evaluation_mode='RENDER')
                signature, animations, textures, fps = _stage_info(path, folder, allowed)
                if reference is None:
                    reference = signature
                elif signature != reference:
                    raise RuntimeError(f'USD take {name!r} changes skeleton or blendshape bindings')
                if selected and not any(item['samples'] for item in animations.values()):
                    raise RuntimeError(f'USD take {name!r} has no sampled skeleton or blendshape animation')
                assets.update(textures)
                manifest['takes'].append({'name': name, 'file': filename, 'startFrame': scene.frame_start,
                                          'endFrame': scene.frame_end, 'framesPerSecond': fps})
            manifest['textures'] = sorted(assets)
            with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as package:
                # crate files and PNG/JPEG maps are compressed already: storing them is as small and a lot faster
                package.writestr('manifest.json', json.dumps(manifest, indent=2), compress_type=zipfile.ZIP_DEFLATED)
                for item in manifest['takes']:
                    package.write(os.path.join(folder, item['file']), item['file'], compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
                for relative in manifest['textures']:
                    package.write(os.path.join(folder, *relative.split('/')), relative)
    finally:
        scene.frame_start, scene.frame_end = original_start, original_end
        for data, action, states in saved:
            data.action = action
            for track, muted in states:
                track.mute = muted
        scene.frame_set(original_frame)
    return manifest
