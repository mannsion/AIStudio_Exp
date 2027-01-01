"""Cut a removable brief surface from the evaluated weighted body."""
import bmesh
import bpy
from mathutils import Vector

from anatomy.garment_surface import repair_solid_garment_uv
from anatomy.garment_uv import unwrap_garment
from anatomy.hem_reference import capture


def make_briefs(human, rig, height, low, crotch, material):
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    evaluated = human.evaluated_get(graph)
    obj = human.copy()
    obj.data = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=graph)
    bpy.context.collection.objects.link(obj)
    obj.name = 'AIStudioBriefs'
    obj.modifiers.clear()
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    points = [obj.matrix_world @ vertex.co for vertex in mesh.verts]
    center = (min(point.x for point in points) + max(point.x for point in points)) / 2
    bottom = (crotch - low) / height - .015
    def curve(world):
        across = min(abs(world.x - center) / max(height * .16, 1e-9), 1.)
        across = across * across * (3 - 2 * across)
        return height * .065 * across
    inverse = obj.matrix_world.inverted()
    normal = obj.matrix_world.to_3x3().transposed() @ Vector((0, 0, 1))
    for level, inner, outer in ((bottom, True, False), (.56, False, True)):
        if inner:
            for vertex in mesh.verts:
                world = obj.matrix_world @ vertex.co
                world.z -= curve(world)
                vertex.co = inverse @ world
        plane = inverse @ Vector((0, 0, low + height * level))
        bmesh.ops.bisect_plane(mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
                               dist=height * 1e-7, plane_co=plane, plane_no=normal, clear_inner=inner, clear_outer=outer)
        if inner:
            for vertex in mesh.verts:
                world = obj.matrix_world @ vertex.co
                world.z += curve(world)
                vertex.co = inverse @ world
    bmesh.ops.delete(mesh, geom=[vertex for vertex in mesh.verts if not vertex.link_faces], context='VERTS')
    if not mesh.faces:
        mesh.free()
        raise ValueError('Body-derived briefs cut is empty')
    mesh.normal_update()
    for vertex in mesh.verts:
        vertex.co += vertex.normal * height * .001
    mesh.verts.index_update()
    hem_edges = [(edge.verts[0].index, edge.verts[1].index) for edge in mesh.edges if edge.is_boundary]
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    for name in [attribute.name for attribute in obj.data.attributes if attribute.name.startswith('native_')]:
        obj.data.attributes.remove(obj.data.attributes[name])
    for group in list(obj.vertex_groups):
        if group.name not in rig.data.bones:
            obj.vertex_groups.remove(group)
    for key in list(obj.keys()):
        if key.startswith('skin_asset') or key.startswith('native_'):
            del obj[key]
    obj.data.materials.clear()
    obj.data.materials.append(material)
    obj.data.shade_smooth()
    armature = obj.modifiers.new('Armature', 'ARMATURE')
    armature.object = rig
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    count = len(obj.data.vertices)
    solidify = obj.modifiers.new('Underwear thickness', 'SOLIDIFY')
    solidify.thickness = height * .0005
    solidify.offset = -1.
    solidify.use_rim = True
    bpy.ops.object.modifier_move_to_index(modifier=solidify.name, index=0)
    bpy.ops.object.modifier_apply(modifier=solidify.name)
    unwrap_garment(obj, count, height, True)
    uv = repair_solid_garment_uv(obj, resolution=2048)
    if any(uv[key] for key in ('nonfinite', 'outside', 'degenerate', 'overlapPixels')):
        raise ValueError(f'Body-derived briefs atlas is invalid: {uv}')
    obj['asset_name'] = 'mpfb_body_fitted_briefs'
    obj['asset_license'] = 'CC0'
    obj['asset_source'] = 'https://github.com/makehumancommunity/mpfb2'
    obj['asset_modification'] = 'curved garment cuts from evaluated body surface'
    outer_faces = {polygon.index for polygon in obj.data.polygons if all(index < count for index in polygon.vertices)}
    hem_count = capture(obj, hem_edges, outer_faces)
    return obj, {'vertices': len(obj.data.vertices), 'thicknessHeight': .0005, 'uv': uv, 'source': 'evaluated body',
                 'authoredHemEdges': hem_count}
