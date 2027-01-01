"""Surface and UV utilities used by the fitted native garments."""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from uv_quality import raster_coverage, validity

SKIN = '/opt/mpfb-assets/skin.png'


def body_surface_and_weights(human, rig):
    """Capture the final subdivided, unoccluded skin and interpolated weights."""
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    evaluated = human.evaluated_get(graph)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        mesh.calc_loop_triangles()
        points = np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype=np.float64)
        faces = np.asarray([triangle.vertices[:] for triangle in mesh.loop_triangles], dtype=np.int64)
        names = {group.index: group.name for group in human.vertex_groups if group.name in rig.data.bones}
        weights = [{names[group.group]: float(group.weight) for group in vertex.groups if group.group in names and group.weight > 0} for vertex in mesh.vertices]
        surface = BVHTree.FromPolygons([Vector(point) for point in points], faces.tolist(), all_triangles=True)
        return surface, points, faces, weights
    finally:
        evaluated.to_mesh_clear()


def barycentric(point, triangle):
    """Barycentrics on a nondegenerate body triangle."""
    a, b, c = triangle
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) < 1e-18:
        return None
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return np.clip(np.array([1 - v - w, v, w]), 0, 1)


def garment_uv_metrics(piece, resolution=512):
    """Measure one garment atlas independently of the body's native UVs."""
    piece.data.calc_loop_triangles()
    layer = piece.data.uv_layers.active
    if layer is None:
        raise ValueError(f'{piece.name} has no UV map')
    triangles = list(piece.data.loop_triangles)
    uvs = np.asarray([[layer.data[index].uv[:] for index in triangle.loops] for triangle in triangles], dtype=np.float64)
    xyz = np.asarray([[piece.data.vertices[index].co[:] for index in triangle.vertices] for triangle in triangles], dtype=np.float64)
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
    checked = validity(uvs, area)
    covered, overlap = raster_coverage(uvs, resolution)
    return {'nonfinite': checked['uvNonfinite'], 'outside': checked['uvOutside'], 'degenerate': checked['uvDegenerate'],
            'coveredPixels': covered, 'overlapPixels': overlap, 'resolution': resolution, 'solidMaterial': True}


def repair_solid_garment_uv(piece, resolution=512):
    """Repack only a solid-color garment with an invalid or overlapping atlas."""
    before = garment_uv_metrics(piece, resolution)
    if not any(before[name] for name in ('nonfinite', 'outside', 'degenerate', 'overlapPixels')):
        return {**before, 'repacked': False}
    mesh = bmesh.new()
    mesh.from_mesh(piece.data)
    bmesh.ops.triangulate(mesh, faces=list(mesh.faces), quad_method='BEAUTY', ngon_method='BEAUTY')
    mesh.to_mesh(piece.data)
    mesh.free()
    piece.data.update()
    bpy.ops.object.select_all(action='DESELECT')
    piece.select_set(True)
    bpy.context.view_layer.objects.active = piece
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(30), island_margin=.01)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    after = garment_uv_metrics(piece, resolution)
    if any(after[name] for name in ('nonfinite', 'outside', 'degenerate', 'overlapPixels')):
        raise ValueError(f'{piece.name} UV repacking did not produce a valid atlas: {after}')
    return {**after, 'repacked': True, 'triangulatedForUv': True, 'previousDegenerate': before['degenerate'], 'previousOverlapPixels': before['overlapPixels']}
