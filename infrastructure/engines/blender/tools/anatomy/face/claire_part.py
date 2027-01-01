"""Fit NVIDIA's indexed Claire tongue to the native dental arches."""
import json
import os

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from anatomy.face.dental import DENTAL_CORRECTIVES, DENTAL_JAW_KEYS, rigid_fit
from anatomy.face.tongue import TONGUE_NAMES, fit_claire_tongue


GEOMETRY = '/opt/mpfb-assets/native-face/claire-mouth.npz'
LICENSE = '/opt/mpfb-assets/native-face/claire-LICENSE.txt'
SOURCE = 'https://github.com/NVIDIA/Maya-ACE/tree/release/2.0'
LICENSE_URL = 'https://github.com/NVIDIA/Maya-ACE/blob/release/2.0/LICENSE.txt'
SHA256 = '6320bc3c07b8ab981a0f7deda3a555cc9347bfc56e1ac7461133a55a3b5046c0'


def calibrate_width(neutral, triangles, targets, teeth, dental_world, upper, lower):
    """Fit the neutral tongue inside the crowns using bounded independent axes."""
    crown_indices = set(map(int, np.concatenate((upper, lower))))
    crown_faces = [tuple(poly.vertices) for poly in teeth.data.polygons
                   if all(index in crown_indices for index in poly.vertices)]
    if not crown_faces:
        raise ValueError('Native dental crown surfaces are unavailable for tongue calibration')
    keys = teeth.data.shape_keys.key_blocks
    matrix = np.asarray(teeth.matrix_world, dtype=np.float64)
    jaw_local = np.asarray([point.co[:] for point in keys['jawOpen'].data], dtype=np.float64)
    jaw_world = jaw_local @ matrix[:3, :3].T + matrix[:3, 3]
    center_jaw, translation, rotation = rigid_fit(dental_world[lower], jaw_world[lower])
    quaternion = Matrix(rotation.T.tolist()).to_quaternion()
    identity = Quaternion((1, 0, 0, 0))
    correctives = []
    for name in DENTAL_CORRECTIVES:
        values = np.asarray([point.co[:] for point in keys[name].data], dtype=np.float64)
        base = np.asarray([point.co[:] for point in keys['Basis'].data], dtype=np.float64)
        correctives.append((values - base) @ matrix[:3, :3].T)
    jaw_trees = []
    for jaw in (0., .25, .5, .75, 1.):
        posed = dental_world + jaw * (jaw_world - dental_world)
        for amount, delta in zip((.25, .5, .75), correctives):
            posed += max(0., 1. - abs(jaw - amount) / .25) * delta
        jaw_trees.append((jaw, BVHTree.FromPolygons([Vector(point) for point in posed], crown_faces)))
    center = (float(neutral[:, 0].min()) + float(neutral[:, 0].max())) * .5
    back = float(neutral[:, 1].max())
    front = float(neutral[:, 1].min())
    faces = triangles.tolist()
    lateral_steps = depth_steps = 0
    for _ in range(101):
        lateral = 1.0 - lateral_steps * .001
        depth = 1.0 - depth_steps * .001
        points = neutral.copy()
        points[:, 0] = center + (points[:, 0] - center) * lateral
        points[:, 1] = back + (points[:, 1] - back) * depth
        pairs = []
        for jaw, crown_tree in jaw_trees:
            partial = np.asarray(identity.slerp(quaternion, jaw).to_matrix()).T
            posed_points = (points - center_jaw) @ partial + center_jaw + jaw * translation
            tongue_tree = BVHTree.FromPolygons([Vector(point) for point in posed_points], faces, all_triangles=True)
            pairs = tongue_tree.overlap(crown_tree)
            if pairs:
                break
        if not pairs:
            adjusted = {name: delta.copy() for name, delta in targets.items()}
            for delta in adjusted.values():
                delta[:, 0] *= lateral
                delta[:, 1] *= depth
            return points, adjusted, {'lateralScale': lateral, 'depthScale': depth,
                                      'neutralCrownIntersections': 0,
                                      'jawSamples': [jaw for jaw, _ in jaw_trees]}
        contact_y = np.asarray([points[triangles[index], 1].mean() for index, _ in pairs])
        if float(np.median(contact_y)) < back - .8 * (back - front) * depth:
            depth_steps += 1
        else:
            lateral_steps += 1
        if lateral_steps > 50 or depth_steps > 50:
            break
    raise ValueError('Claire tongue cannot fit the native crowns within bounded anatomical adjustments')


def mucosal_material(original):
    """Use a clean photographic mucosa region with restrained PBR detail."""
    if original is None or not original.use_nodes:
        raise ValueError('Native tongue texture is unavailable')
    images = [node.image for node in original.node_tree.nodes if node.type == 'TEX_IMAGE' and node.image]
    if not images:
        raise ValueError('Native tongue texture image is unavailable')
    source = images[0]
    width, height = source.size
    if min(width, height) < 256:
        raise ValueError('Native tongue texture is too small')
    pixels = np.empty(width * height * 4, np.float32)
    source.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, 4)
    # The upper-right photographic region avoids the source texture's black
    # projection gaps; coordinates are in Blender's bottom-up image space.
    crop = pixels[int(height * .62):int(height * .92), int(width * .45):int(width * .88)]
    if not len(crop) or np.quantile(crop[:, :, :3], .01) < .02:
        raise ValueError('Native tongue texture has no usable mucosal region')
    y = np.linspace(0, len(crop) - 1, 512).astype(np.int64)
    x = np.linspace(0, crop.shape[1] - 1, 512).astype(np.int64)
    color = crop[y[:, None], x[None, :]].copy()
    image = bpy.data.images.new('ClaireTongueMucosa', width=512, height=512, alpha=True)
    image.pixels.foreach_set(color.ravel())
    image.pack()
    luminance = color[:, :, :3] @ np.array([.2126, .7152, .0722], dtype=np.float32)
    gy, gx = np.gradient(luminance)
    normals = np.dstack((-.15 * gx, -.15 * gy, np.ones_like(gx)))
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
    normal_pixels = np.concatenate((normals * .5 + .5, np.ones((512, 512, 1), np.float32)), axis=2)
    normal_image = bpy.data.images.new('ClaireTongueNormal', width=512, height=512, alpha=True)
    normal_image.colorspace_settings.name = 'Non-Color'
    normal_image.pixels.foreach_set(normal_pixels.astype(np.float32).ravel())
    normal_image.pack()
    material = bpy.data.materials.new('ClaireTongueMucosa')
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    shader = nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value = .34
    shader.inputs['Metallic'].default_value = 0
    color_node = nodes.new('ShaderNodeTexImage')
    color_node.image = image
    links.new(color_node.outputs['Color'], shader.inputs['Base Color'])
    normal_node = nodes.new('ShaderNodeTexImage')
    normal_node.image = normal_image
    normal_map = nodes.new('ShaderNodeNormalMap')
    normal_map.inputs['Strength'].default_value = .2
    links.new(normal_node.outputs['Color'], normal_map.inputs['Color'])
    links.new(normal_map.outputs['Normal'], shader.inputs['Normal'])
    return material


def replace_tongue(piece, teeth, upper, lower, names, model_path):
    """Replace only the tongue part; leave body and dentition untouched."""
    if not os.path.isfile(GEOMETRY) or not os.path.isfile(LICENSE):
        raise FileNotFoundError('Pinned Claire mouth geometry or MIT license is unavailable')
    dental_basis = np.array([point.co[:] for point in teeth.data.shape_keys.key_blocks['Basis'].data], dtype=np.float64)
    dental_world = np.asarray([teeth.matrix_world @ Vector(point) for point in dental_basis])
    with np.load(model_path, allow_pickle=False) as model, np.load(GEOMETRY, allow_pickle=False) as geometry:
        neutral_world, triangles, tongue_targets, calibration = fit_claire_tongue(model, geometry,
            dental_world[upper], dental_world[lower])
        uv = geometry['tongueUV'].copy()
        uv_triangles = geometry['tongueUVTriangles'].copy()
    neutral_world, tongue_targets, width_metrics = calibrate_width(
        neutral_world, triangles, tongue_targets, teeth, dental_world, upper, lower)
    calibration.update(width_metrics)
    if uv.shape[1:] != (2,) or uv_triangles.shape != triangles.shape or uv_triangles.min() < 0 or uv_triangles.max() >= len(uv):
        raise ValueError('Claire tongue authored UV topology is invalid')
    original = piece.data
    material = mucosal_material(original.materials[0] if original.materials else None)
    inverse = np.asarray(piece.matrix_world.inverted(), dtype=np.float64)
    neutral = neutral_world @ inverse[:3, :3].T + inverse[:3, 3]
    mesh = bpy.data.meshes.new('ClaireTongue')
    mesh.from_pydata(neutral.tolist(), [], triangles.tolist())
    mesh.update()
    layer = mesh.uv_layers.new(name='ClaireUV')
    for polygon, uv_indices in zip(mesh.polygons, uv_triangles):
        for loop_index, uv_index in zip(polygon.loop_indices, uv_indices):
            layer.data[loop_index].uv = uv[uv_index]
        polygon.use_smooth = True
    mesh.materials.append(material)
    piece.data = mesh
    piece.vertex_groups.clear()
    head = piece.vertex_groups.new(name='mixamorig:Head')
    head.add(list(range(len(neutral))), 1.0, 'REPLACE')
    piece.shape_key_add(name='Basis', from_mix=False)
    for name in names:
        points = neutral.copy()
        if name in DENTAL_JAW_KEYS:
            dental_key = teeth.data.shape_keys.key_blocks[name]
            posed_local = np.array([point.co[:] for point in dental_key.data], dtype=np.float64)
            posed_world = np.asarray([teeth.matrix_world @ Vector(point) for point in posed_local])
            center, translation, rotation = rigid_fit(dental_world[lower], posed_world[lower])
            posed = (neutral_world - center) @ rotation + center + translation
            points = posed @ inverse[:3, :3].T + inverse[:3, 3]
        elif name == 'tongueOut':
            posed = neutral_world + tongue_targets['tongueStretch']
            points = posed @ inverse[:3, :3].T + inverse[:3, 3]
        key = piece.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set('co', points.astype(np.float32).ravel())
        key.value = 0
    for name in TONGUE_NAMES:
        points = (neutral_world + tongue_targets[name]) @ inverse[:3, :3].T + inverse[:3, 3]
        key = piece.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set('co', points.astype(np.float32).ravel())
        key.value = 0
    dental_key = teeth.data.shape_keys.key_blocks['jawOpen']
    posed_local = np.asarray([point.co[:] for point in dental_key.data], dtype=np.float64)
    posed_world = np.asarray([teeth.matrix_world @ Vector(point) for point in posed_local])
    center_jaw, translation, rotation = rigid_fit(dental_world[lower], posed_world[lower])
    quaternion = Matrix(rotation.T.tolist()).to_quaternion()
    identity = Quaternion((1, 0, 0, 0))
    full = (neutral_world - center_jaw) @ rotation + center_jaw + translation
    for name, amount in zip(DENTAL_CORRECTIVES, (.25, .5, .75)):
        partial = np.asarray(identity.slerp(quaternion, amount).to_matrix()).T
        exact = (neutral_world - center_jaw) @ partial + center_jaw + amount * translation
        linear = neutral_world + amount * (full - neutral_world)
        delta = (exact - linear) @ inverse[:3, :3].T
        key = piece.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set('co', (neutral + delta).astype(np.float32).ravel())
        key.value = 0
    piece['asset_name'] = 'NVIDIA Maya-ACE Claire tongue'
    piece['asset_license'] = 'MIT'
    piece['asset_source'] = SOURCE
    piece['asset_license_url'] = LICENSE_URL
    piece['asset_geometry_sha256'] = SHA256
    piece['asset_pose_source'] = 'https://huggingface.co/nvidia/Audio2Face-3D-v3.0'
    with open(LICENSE, encoding='utf-8') as handle:
        license_text = handle.read()
    asset = {'name': piece['asset_name'], 'license': 'MIT', 'licenseUrl': LICENSE_URL,
             'source': SOURCE, 'geometrySha256': SHA256, 'poseSource': piece['asset_pose_source'],
             'licenseText': license_text}
    return calibration, asset
