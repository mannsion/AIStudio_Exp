"""Create removable garments and the authored skin material."""
import bpy
import numpy as np
import json

from anatomy.garment_surface import SKIN, body_surface_and_weights
from anatomy.bandeau import make_bandeau
from anatomy.body_briefs import make_briefs
import body as body_measure


def fit_helper_garments(human, rig, height):
    body = human.vertex_groups['body'].index
    points = [human.matrix_world @ vertex.co for vertex in human.data.vertices
              if any(group.group == body and group.weight > 0 for group in vertex.groups)]
    low = min(point.z for point in points)
    coordinates = np.asarray([point[:] for point in points], dtype=np.float64)
    metadata = json.loads(human.get('native_fit_metadata', '{}'))
    neck = metadata.get('neckArtDirection') or {}
    head_shift = float(neck.get('neckShorten', 0.)) * float(neck.get('originalJointSpan', 0.))
    canonical_leg_height = float(np.ptp(coordinates[:, 2])) + head_shift
    marks = body_measure.measure(coordinates, leg_sampling_height=canonical_leg_height)
    surface, positions, triangles, weights = body_surface_and_weights(human, rig)
    skin = bpy.data.materials.new('AIStudioSkin')
    skin.use_nodes = True
    shader = skin.node_tree.nodes.get('Principled BSDF')
    texture = skin.node_tree.nodes.new('ShaderNodeTexImage')
    texture.image = bpy.data.images.load(SKIN, check_existing=True)
    texture.image.pack()
    skin.node_tree.links.new(texture.outputs['Color'], shader.inputs['Base Color'])
    human.data.materials.clear()
    human.data.materials.append(skin)
    for polygon in human.data.polygons:
        polygon.material_index = 0
    human['skin_asset'] = 'middleage_lightskinned_female_diffuse'
    human['skin_asset_license'] = 'CC0'
    human['skin_asset_source'] = 'https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html'
    dark = bpy.data.materials.new('AIStudioUnderwear')
    dark.use_nodes = True
    bsdf = dark.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (.025, .025, .03, 1)
    bsdf.inputs['Roughness'].default_value = .8
    band_material = dark.copy()
    band_material.name = 'AIStudioUnderwearBandeau'
    band, band_report = make_bandeau(human, rig, height, low, surface, positions, triangles, weights, band_material)
    briefs_material = dark.copy()
    briefs_material.name = 'AIStudioUnderwearBriefs'
    briefs, briefs_report = make_briefs(human, rig, height, low, marks['crotch'], briefs_material)
    reports = {'AIStudioBandeau': band_report, 'AIStudioBriefs': briefs_report}
    return [band, briefs], {'garmentUvs': {name: value['uv'] for name, value in reports.items()}, 'helperFit': reports,
                           'materials': {'AIStudioSkin': {'textureSize': [2048, 2048], 'uv': 'native body atlas'},
                                         'AIStudioUnderwearBandeau': {'baseColor': [.025, .025, .03, 1], 'uv': 'independent atlas'},
                                         'AIStudioUnderwearBriefs': {'baseColor': [.025, .025, .03, 1], 'uv': 'independent atlas'}},
                           'assets': [{'name': 'mpfb_body_fitted_bandeau', 'license': 'CC0', 'source': 'https://github.com/makehumancommunity/mpfb2', 'modification': 'continuous bandeau fitted to body'},
                                      {'name': 'mpfb_body_fitted_briefs', 'license': 'CC0', 'source': 'https://github.com/makehumancommunity/mpfb2', 'modification': 'curved cuts from evaluated body'},
                                      {'name': 'middleage_lightskinned_female_diffuse', 'license': 'CC0'}]}
