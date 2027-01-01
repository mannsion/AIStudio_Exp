"""Hide only body faces covered by opaque garments in every sampled pose."""
import json
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_point_line
from mathutils.kdtree import KDTree
sys.path.insert(0, '/engine')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anatomy.hem_reference import resolve
from twist_rig import install_twist_drivers
from shoulder_recipe import install_live, remove_live
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
import_report = import_connected(args['mesh'])
meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
arms = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
garments = [obj for obj in meshes if obj.get('asset_name') in (
    'punkduck_bandeau_bikini_slip', 'skalldyrssuppe_tube_top_funky_colors',
    'mpfb_helper_bandeau', 'mpfb_helper_briefs', 'mpfb_body_fitted_bandeau', 'mpfb_body_fitted_briefs') or obj.name in ('HelperBandeau', 'HelperBriefs')]
if len(arms) != 1 or len(garments) != 2:
    raise RuntimeError('Garment masking requires the authored armature and both garments')
arm = arms[0]
install_twist_drivers(arm)
install_live(arm, meshes)
body = max((obj for obj in meshes if obj not in garments), key=lambda obj: len(obj.data.vertices))
points = [body.matrix_world @ v.co for v in body.data.vertices]
height = max(p.z for p in points) - min(p.z for p in points)
if height <= 1e-8:
    raise RuntimeError('Garment masking cannot measure body height')
poses = json.load(open(args['poses']))['poses']
if not poses:
    raise RuntimeError('Garment masking has no sampled poses')

# This source remains fully skinned and unmasked for later clothing changes.
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=args['unmasked'])
eligible = set(range(len(body.data.polygons)))
margin = height * .002
counts = {}
boundary_sources = {}
for sample in poses:
    for bone in arm.pose.bones:
        bone.matrix_basis = Matrix(sample['boneBasis'].get(bone.name, Matrix.Identity(4)))
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    be = body.evaluated_get(graph)
    bm = be.to_mesh()
    if len(bm.polygons) != len(body.data.polygons):
        raise RuntimeError('Body topology changed while evaluating garment coverage')
    sources = []
    evaluated = []
    for garment in garments:
        obj = garment.evaluated_get(graph)
        mesh = obj.to_mesh()
        evaluated.append(obj)
        world = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
        tree = BVHTree.FromPolygons(world, [tuple(face.vertices) for face in mesh.polygons])
        boundary = resolve(garment, mesh)
        boundary_sources[garment.name] = 'authored UV hems' if boundary is not None else 'legacy split edges'
        if boundary is None:
            topology = bmesh.new()
            topology.from_mesh(mesh)
            boundary = [(edge.verts[0].index, edge.verts[1].index) for edge in topology.edges if edge.is_boundary]
            topology.free()
        if not boundary:
            raise RuntimeError('Cannot determine garment boundary for safe masking')
        endpoints = set(index for edge in boundary for index in edge)
        kd = KDTree(len(endpoints))
        for index in endpoints:
            kd.insert(world[index], index)
        kd.balance()
        incident = {index: [] for index in endpoints}
        max_length = 0.
        for a, b in boundary:
            incident[a].append((a, b))
            incident[b].append((a, b))
            max_length = max(max_length, (world[a] - world[b]).length)
        sources.append((tree, kd, incident, world, max_length))

    normal_matrix = be.matrix_world.to_3x3().inverted().transposed()
    kept = set()
    for index in eligible:
        face = bm.polygons[index]
        normal = (normal_matrix @ face.normal).normalized()
        samples = [be.matrix_world @ bm.vertices[i].co for i in face.vertices]
        samples.append(sum(samples, Vector()) / len(samples))
        for tree, kd, incident, world, max_length in sources:
            covered = True
            for point in samples:
                hit = tree.ray_cast(point - normal * height * .015, normal, height * .03)[0]
                if hit is None:
                    hit = tree.ray_cast(point + normal * height * .015, -normal, height * .03)[0]
                if hit is None:
                    covered = False
                    break
                for _, endpoint, _ in kd.find_range(hit, margin + max_length):
                    for a, b in incident[endpoint]:
                        closest, fraction = intersect_point_line(hit, world[a], world[b])
                        closest = world[a].lerp(world[b], max(0., min(1., fraction)))
                        if (hit - closest).length < margin:
                            covered = False
                            break
                    if not covered:
                        break
                if not covered:
                    break
            if covered:
                kept.add(index)
                break
    eligible = kept
    counts[sample['name']] = len(eligible)
    for obj in evaluated:
        obj.to_mesh_clear()
    be.to_mesh_clear()

for bone in arm.pose.bones:
    bone.matrix_basis = Matrix.Identity(4)
bpy.context.view_layer.update()
topology = bmesh.new()
topology.from_mesh(body.data)
topology.faces.ensure_lookup_table()
bmesh.ops.delete(topology, geom=[topology.faces[index] for index in sorted(eligible)], context='FACES')
bmesh.ops.delete(topology, geom=[vertex for vertex in topology.verts if not vertex.link_faces], context='VERTS')
topology.to_mesh(body.data)
topology.free()
remove_live(meshes)
bpy.ops.export_scene.gltf(filepath=args['out'], export_format='GLB', export_yup=True,
                          export_animations=False, export_skins=True, export_all_influences=False, export_extras=True)
with open(args['metrics'], 'w') as handle:
    json.dump({'bodyFacesMasked': len(eligible), 'marginHeight': .002, 'coveredFacesAfterPose': counts,
               'boundarySources': boundary_sources, 'connectedImport': import_report}, handle)
