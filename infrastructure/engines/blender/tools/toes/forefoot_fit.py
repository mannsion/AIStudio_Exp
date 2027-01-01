"""Nonselectable, open-junction forefoot fitting experiment; not a finished asset."""
import hashlib
from collections import Counter
import json
import os
import sys

import bmesh
import bpy
import mathutils
import numpy as np

sys.path.insert(0, '/engine')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gltf_import import import_connected

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
shade_only = bool(args.get('shadeOnly', False))
out = args['out']
prior_path = '/opt/mpfb/mpfb/data/3dobjs/base.obj'
bpy.ops.wm.read_factory_settings(use_empty=True)
import_connected(args['mesh'])
source = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if len(source) != 1:
    raise ValueError('Forefoot fit requires a single source mesh.')
obj = source[0]
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
points = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
obj.data.vertices.foreach_get('co', points)
points = points.reshape(-1, 3)
source_corner_points = source_corner_normals = None
if shade_only:
    loops = np.empty(len(obj.data.loops), dtype=np.int32)
    obj.data.loops.foreach_get('vertex_index', loops)
    normals = np.empty(len(obj.data.loops) * 3, dtype=np.float64)
    obj.data.corner_normals.foreach_get('vector', normals)
    source_corner_points = points[loops].copy()
    source_corner_normals = normals.reshape(-1, 3).copy()
low, high = points.min(axis=0), points.max(axis=0)
height = float(high[2] - low[2])
mid = float((low[0] + high[0]) / 2)
if height <= 0:
    raise ValueError('Source bounds are invalid.')
vertices, faces, body = [], [], False
with open(prior_path) as stream:
    for line in stream:
        if line.startswith('v '):
            x, y, z = map(float, line.split()[1:4])
            vertices.append((x, -z, y))
        elif line.startswith('g '):
            body = line.strip() == 'g body'
        elif body and line.startswith('f '):
            faces.append(tuple(int(v.split('/')[0]) - 1 for v in line.split()[1:]))
prior = np.asarray(vertices)
used = np.unique(np.concatenate(faces))
prior_low, prior_high = prior[used].min(axis=0), prior[used].max(axis=0)
prior_height = prior_high[2] - prior_low[2]
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.resolution_x = scene.render.resolution_y = 768
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.world = bpy.data.worlds.new('inspection world')
scene.world.color = (.3, .3, .3)
light = bpy.data.objects.new('inspection light', bpy.data.lights.new('inspection light', 'SUN'))
light.rotation_euler = (.5, -.4, -.5)
light.data.energy = 3
scene.collection.objects.link(light)
camera = bpy.data.objects.new('inspection camera', bpy.data.cameras.new('inspection camera'))
camera.data.type = 'ORTHO'
scene.collection.objects.link(camera)
scene.camera = camera
clay = bpy.data.materials.new('inspection clay')
clay.diffuse_color = (.6, .58, .55, 1)
scene.view_layers[0].material_override = clay
foot_bounds = {}
for label, sign in (('Left', 1), ('Right', -1)):
    side = points[((points[:, 0] - mid) * sign > 0) & (points[:, 2] < low[2] + .08 * height)]
    foot_bounds[label] = (side.min(axis=0), side.max(axis=0))

def render_foot(label, stage):
    p0, p1 = foot_bounds[label]
    target = mathutils.Vector((p0 + p1) / 2)
    direction = mathutils.Vector((.3 if label == 'Left' else -.3, -1, .55)).normalized()
    camera.location = target + direction * height * 2
    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = float(max(p1 - p0) * 1.55)
    scene.render.filepath = os.path.join(out, 'foot' + label + stage + '.png')
    bpy.ops.render.render(write_still=True)

for label in ('Left', 'Right'):
    render_foot(label, 'Original')
def boundary_components(bm, cut, sign, normal):
    edges = [e for e in bm.edges if len(e.link_faces) == 1 and all(abs(v.co.x * normal[0] + v.co.y * normal[1] - cut) < height * 1e-6 and (v.co.x - mid) * sign > 0 for v in e.verts)]
    remaining = set(edges)
    components = []
    while remaining:
        first = remaining.pop()
        component = [first]
        stack = [first]
        while stack:
            edge = stack.pop()
            for vertex in edge.verts:
                for neighbor in vertex.link_edges:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.append(neighbor)
                        stack.append(neighbor)
        components.append(component)
    return components

def cut_boundaries(bm, cut, sign, normal):
    components = boundary_components(bm, cut, sign, normal)
    return {'edges': sum(map(len, components)), 'components': len(components)}

patches = []
source_rings = {}
bridge = bool(args.get('bridge', False))
paint = bool(args.get('paint', False))
tangent_ring = bool(args.get('tangentRing', False))
if shade_only and (tangent_ring or not paint):
    raise ValueError('C0 normal blending requires paint and cannot use a tangent ring.')
cut_fraction = float(args.get('cutFraction', .55))
if not .5 <= cut_fraction <= .8:
    raise ValueError('Cut fraction must be between 0.5 and 0.8.')
focus_values = args.get('crossingFocus')
focus = mathutils.Vector(focus_values) if focus_values is not None else None
if focus is not None and (len(focus) != 3 or not all(np.isfinite(focus))):
    raise ValueError('Crossing focus must contain three finite coordinates.')
if paint and not bridge:
    raise ValueError('Paint requires the bridged diagnostic.')
paint_faces = []
report = {'experimental': True, 'selectable': False, 'junctions': 'open and unstitched; both source shells remain open',
          'paintTransferred': False, 'cutFraction': cut_fraction, 'crossingFocus': list(focus) if focus is not None else None, 'prior': {'asset': 'MPFB base.obj, body group distal feet only', 'license': 'CC0',
          'sha256': hashlib.sha256(open(prior_path, 'rb').read()).hexdigest()}, 'feet': {}}
for label, sign in (('Left', 1), ('Right', -1)):
    src = points[((points[:, 0] - mid) * sign > 0) & (points[:, 2] < low[2] + .08 * height)]
    pp = prior[used][((prior[used, 0]) * sign > 0) & (prior[used, 2] < prior_low[2] + .08 * prior_height)]
    if len(src) < 50 or len(pp) < 50:
        raise ValueError('Could not isolate both foot bounds.')
    def foot_frame(foot):
        ymin, ymax = foot[:, 1].min(), foot[:, 1].max()
        spread = ymax - ymin
        toe = np.median(foot[foot[:, 1] < ymin + .18 * spread, :2], axis=0)
        heel = np.median(foot[foot[:, 1] > ymax - .18 * spread, :2], axis=0)
        forward = toe - heel
        if np.linalg.norm(forward) < height * 1e-7:
            raise ValueError('Could not estimate the foot axis.')
        forward /= np.linalg.norm(forward)
        width = np.array([-forward[1], forward[0]])
        return np.column_stack((width, forward))
    source_frame = foot_frame(src)
    prior_frame = foot_frame(pp)
    src_local, prior_local = src.copy(), prior.copy()
    src_local[:, :2] = src[:, :2] @ source_frame
    prior_local[:, :2] = prior[:, :2] @ prior_frame
    prior_foot_local = pp.copy()
    prior_foot_local[:, :2] = pp[:, :2] @ prior_frame
    s0, s1 = src_local.min(axis=0), src_local.max(axis=0)
    p0, p1 = prior_foot_local.min(axis=0), prior_foot_local.max(axis=0)
    normal = source_frame[:, 1]
    cut = float(s0[1] + cut_fraction * (s1[1] - s0[1]))
    source_distal = src_local[src_local[:, 1] >= cut]
    prior_cut = p0[1] + cut_fraction * (p1[1] - p0[1])
    prior_distal = prior_foot_local[prior_foot_local[:, 1] >= prior_cut]
    if len(source_distal) < 10 or len(prior_distal) < 10:
        raise ValueError('Could not isolate the distal footprint.')
    s0[0], s1[0] = source_distal[:, 0].min(), source_distal[:, 0].max()
    p0[0], p1[0] = prior_distal[:, 0].min(), prior_distal[:, 0].max()
    s0[2], s1[2] = source_distal[:, 2].min(), source_distal[:, 2].max()
    p0[2], p1[2] = prior_distal[:, 2].min(), prior_distal[:, 2].max()
    scale = (s1 - s0) / (p1 - p0)
    source_world_low, source_world_high = src.min(axis=0), src.max(axis=0)
    transformed = (prior_local - p0) * scale + s0
    transformed[:, :2] = transformed[:, :2] @ source_frame.T
    valid = ((prior[:, 0] * sign > 0) & (prior[:, 2] < prior_low[2] + .08 * prior_height))
    chosen = [f for f in faces if all(valid[i] for i in f)]
    indices = sorted({i for face in chosen for i in face})
    remap = {n: i for i, n in enumerate(indices)}
    mesh = bpy.data.meshes.new('prior forefoot ' + label)
    mesh.from_pydata(transformed[indices].tolist(), [], [[remap[i] for i in f] for f in chosen])
    mesh.update()
    patch = bpy.data.objects.new('prior forefoot ' + label, mesh)
    bpy.context.scene.collection.objects.link(patch)
    bm = bmesh.new(); bm.from_mesh(mesh)
    bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True, smooth=.3)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(bm, geom=geom, dist=height * 1e-8, plane_co=(normal[0] * cut, normal[1] * cut, 0), plane_no=(normal[0], normal[1], 0), clear_outer=False, clear_inner=True)
    patch_boundary = cut_boundaries(bm, cut, sign, normal)
    bm.to_mesh(mesh); bm.free(); mesh.update(); mesh.shade_smooth()
    if not len(mesh.polygons):
        raise ValueError('Prior clipping produced no faces.')
    patches.append(patch)
    report['feet'][label] = {'sourceBounds': [s0.tolist(), s1.tolist()], 'priorFootBounds': [p0.tolist(), p1.tolist()],
        'scale': scale.tolist(), 'sourceFootFrame': source_frame.tolist(), 'priorFootFrame': prior_frame.tolist(), 'cutPlaneOffset': cut, 'cutPlaneNormal': normal.tolist(), 'patchFaces': len(mesh.polygons), 'patchBoundary': patch_boundary}
# Bisect only the source triangles wholly within each low foot region; body and hands are not selected.
bm = bmesh.new(); bm.from_mesh(obj.data)
outside_vertices = Counter(tuple(v.co) for v in bm.verts if v.co.z >= low[2] + .14 * height)
for label, sign in (('Left', 1), ('Right', -1)):
    cut = report['feet'][label]['cutPlaneOffset']
    normal = np.asarray(report['feet'][label]['cutPlaneNormal'])
    selected = [f for f in bm.faces if all((v.co.x - mid) * sign > 0 and v.co.z < low[2] + .14 * height for v in f.verts)]
    geom = set(selected)
    for f in selected:
        geom.update(f.edges); geom.update(f.verts)
    bmesh.ops.bisect_plane(bm, geom=list(geom), dist=height * 1e-8, plane_co=(normal[0] * cut, normal[1] * cut, 0), plane_no=(normal[0], normal[1], 0), clear_outer=False, clear_inner=False)
    remove = [f for f in bm.faces if all((v.co.x - mid) * sign > 0 and v.co.z < low[2] + .14 * height for v in f.verts) and (f.calc_center_median().x * normal[0] + f.calc_center_median().y * normal[1]) > cut + height * 1e-8]
    removed_points = np.asarray([tuple(v.co) for f in remove for v in f.verts])
    if not len(removed_points):
        raise ValueError('Source clipping removed no forefoot faces.')
    report['feet'][label]['removedFaceBounds'] = [removed_points.min(axis=0).tolist(), removed_points.max(axis=0).tolist()]
    report['feet'][label]['removedFacesOutsideLocalFoot'] = int(sum(any((v.co.x - mid) * sign <= 0 or v.co.z >= low[2] + .14 * height for v in f.verts) for f in remove))
    bmesh.ops.delete(bm, geom=remove, context='FACES_ONLY')
    report['feet'][label]['sourceFacesRemoved'] = len(remove)
    report['feet'][label]['sourceBoundary'] = cut_boundaries(bm, cut, sign, normal)
    source_rings[label] = boundary_components(bm, cut, sign, normal)
if bridge:
    report['junctions'] = 'experimental boundary bridge and inner cap; inspect before use'
    for (label, sign), patch in zip((('Left', 1), ('Right', -1)), patches):
        cut = report['feet'][label]['cutPlaneOffset']
        normal = np.asarray(report['feet'][label]['cutPlaneNormal'])
        rings = source_rings[label]
        if len(rings) != 2:
            raise ValueError(f'{label} requires exactly two source boundary loops; found {len(rings)}.')
        rings.sort(key=lambda edges: sum(e.calc_length() for e in edges), reverse=True)
        outer, inner = rings
        srcverts = {v for e in outer for v in e.verts}
        srcxyz = np.asarray([tuple(v.co) for v in srcverts])
        pm = bmesh.new(); pm.from_mesh(patch.data)
        prings = boundary_components(pm, cut, sign, normal)
        if len(prings) != 1:
            raise ValueError(f'{label} prior requires one boundary loop; found {len(prings)}.')
        pv = {v for e in prings[0] for v in e.verts}
        pxyz = np.asarray([tuple(v.co) for v in pv])
        width = np.asarray(report['feet'][label]['sourceFootFrame'])[:, 0]
        source_profile = np.column_stack((srcxyz[:, :2] @ width, srcxyz[:, 2]))
        prior_profile = np.column_stack((pxyz[:, :2] @ width, pxyz[:, 2]))
        slo, shi = source_profile.min(axis=0), source_profile.max(axis=0)
        plo, phi = prior_profile.min(axis=0), prior_profile.max(axis=0)
        if np.any(phi - plo < height * 1e-6):
            raise ValueError('Prior boundary is degenerate.')
        factors = (shi - slo) / (phi - plo)
        tip = max(v.co.x * normal[0] + v.co.y * normal[1] for v in pm.verts)
        bridge_gap = height * (.006 if tangent_ring else .002)
        for v in pm.verts:
            t = max(0., min(1., (tip - (v.co.x * normal[0] + v.co.y * normal[1])) / max(tip - cut, height * 1e-6)))
            w = t * t * (3 - 2 * t)
            across = v.co.x * width[0] + v.co.y * width[1]
            delta = w * (slo[0] + (across - plo[0]) * factors[0] - across)
            v.co.x += delta * width[0] + w * normal[0] * bridge_gap
            v.co.y += delta * width[1] + w * normal[1] * bridge_gap
            v.co.z += w * (slo[1] + (v.co.z - plo[1]) * factors[1] - v.co.z)
        pm.to_mesh(patch.data); pm.free(); patch.data.update()
        bm.normal_update()
        anchor_data = [(v.co.copy(), v.normal.copy()) for v in srcverts]
        before = set(bm.edges)
        before_faces = set(bm.faces)
        bm.from_mesh(patch.data)
        new_faces = set(bm.faces) - before_faces
        new_edges = set(bm.edges) - before
        patch_cut = [e for e in new_edges if len(e.link_faces) == 1 and all(abs(v.co.x * normal[0] + v.co.y * normal[1] - (cut + bridge_gap)) < height * 1e-6 for v in e.verts)]
        if not patch_cut:
            raise ValueError(f'{label} fitted patch boundary is missing.')
        before_bridge = set(bm.faces)
        bridge_outer = outer
        if tangent_ring:
            prior_vertices = set(bm.verts)
            extrusion = bmesh.ops.extrude_edge_only(bm, edges=outer)
            ring_vertices = [v for v in extrusion['geom'] if isinstance(v, bmesh.types.BMVert) and v not in prior_vertices]
            ring_set = set(ring_vertices)
            bridge_outer = [e for e in extrusion['geom'] if isinstance(e, bmesh.types.BMEdge) and all(v in ring_set for v in e.verts)]
            if not bridge_outer or len(ring_vertices) != len(anchor_data):
                raise ValueError('The tangent transition ring could not be constructed.')
            from mathutils.kdtree import KDTree
            ring_tree = KDTree(len(anchor_data))
            for index, (point, source_normal) in enumerate(anchor_data):
                ring_tree.insert(point, index)
            ring_tree.balance()
            forward = mathutils.Vector((normal[0], normal[1], 0))
            progression = []
            for vertex in ring_vertices:
                _, index, _ = ring_tree.find(vertex.co)
                _, source_normal = anchor_data[index]
                tangent = forward - source_normal * forward.dot(source_normal)
                if tangent.length < 1e-6:
                    tangent = forward.copy()
                tangent.normalize()
                displacement = tangent * height * .003
                advance = displacement.dot(forward)
                if not 0 < advance < bridge_gap:
                    raise ValueError('Tangent ring must advance forward without passing the graft boundary.')
                vertex.co += displacement
                progression.append(advance)
            report['feet'][label]['tangentRingVertices'] = len(ring_vertices)
            report['feet'][label]['tangentRingForwardRange'] = [float(min(progression)), float(max(progression))]
        joined = bmesh.ops.bridge_loops(bm, edges=bridge_outer + patch_cut)
        if not joined['faces']:
            raise ValueError(f'{label} bridge failed.')
        boundary_edges = set(bridge_outer + patch_cut)
        cross_edges = list({edge for face in joined['faces'] for edge in face.edges if edge not in boundary_edges})
        subdivided = bmesh.ops.subdivide_edges(bm, edges=cross_edges, cuts=2, use_grid_fill=True)
        interior = [element for element in subdivided['geom_inner'] if isinstance(element, bmesh.types.BMVert)]
        focus_affected = 0
        if interior:
            for _ in range(3):
                bmesh.ops.smooth_vert(bm, verts=interior, factor=.35, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            bm.normal_update()
            from mathutils.kdtree import KDTree
            tree = KDTree(len(anchor_data))
            for index, (point, anchor_direction) in enumerate(anchor_data):
                tree.insert(point, index)
            tree.balance()
            for vertex in interior:
                _, index, distance = tree.find(vertex.co)
                point, anchor_normal = anchor_data[index]
                if anchor_normal.length > 0:
                    anchor_normal.normalize()
                    weight = max(0., 1. - distance / (height * .006)) * .7
                    if focus is not None:
                        t = min(1., (vertex.co - focus).length / (height * .006))
                        local_weight = t * t * (3. - 2. * t)
                        if local_weight < 1.:
                            focus_affected += 1
                        weight *= .2 + .8 * local_weight
                    if not shade_only:
                        vertex.co -= anchor_normal * (vertex.co - point).dot(anchor_normal) * weight
                if tangent_ring or shade_only:
                    forward_position = vertex.co.x * normal[0] + vertex.co.y * normal[1] - cut
                    clamped = min(bridge_gap, max(0., forward_position))
                    vertex.co.x += (clamped - forward_position) * normal[0]
                    vertex.co.y += (clamped - forward_position) * normal[1]
        bridge_faces = list(set(bm.faces) - before_bridge)
        if tangent_ring or shade_only:
            bridge_vertices = {vertex for edge in outer + bridge_outer + patch_cut for vertex in edge.verts} | set(interior)
            advance = [vertex.co.x * normal[0] + vertex.co.y * normal[1] - cut for vertex in bridge_vertices]
            report['feet'][label]['bridgeForwardRange'] = [float(min(advance)), float(max(advance))]
            if min(advance) < -height * 1e-6 or max(advance) > bridge_gap + height * 1e-6:
                raise ValueError(f'Bridge overhang: min={min(advance)}, max={max(advance)}, gap={bridge_gap}.')
        cap = bmesh.ops.holes_fill(bm, edges=inner, sides=0)
        if not bridge_faces or not cap['faces']:
            raise ValueError(f'{label} bridge or inner cap failed.')
        junction_edges = set(outer + bridge_outer + inner + patch_cut)
        report['feet'][label]['remainingJunctionBoundaryEdges'] = sum(len(e.link_faces) == 1 for e in junction_edges)
        report['feet'][label]['junctionNonmanifoldEdges'] = sum(len(e.link_faces) > 2 for e in junction_edges)
        paint_faces.extend(new_faces)
        paint_faces.extend(bridge_faces)
        bm.normal_update()
        seam_dots = [edge.link_faces[0].normal.dot(edge.link_faces[1].normal) for edge in outer if len(edge.link_faces) == 2]
        report['feet'][label]['seamNormalDotP05'] = float(np.percentile(seam_dots, 5)) if seam_dots else None
        report['feet'][label]['seamNormalDotMedian'] = float(np.median(seam_dots)) if seam_dots else None
        report['feet'][label]['seamNegativeNormalEdges'] = sum(value < 0 for value in seam_dots)
        report['feet'][label]['bridgeFaces'] = len(bridge_faces)
        report['feet'][label]['transitionInteriorVertices'] = len(interior)
        report['feet'][label]['crossingFocusVertices'] = focus_affected
        report['feet'][label]['innerCapFaces'] = len(cap['faces'])
        report['feet'][label]['boundaryFitScaleXZ'] = factors.tolist()
        bpy.data.objects.remove(patch, do_unlink=True)
    patches = []
    outside_after = Counter(tuple(v.co) for v in bm.verts if v.co.z >= low[2] + .14 * height)
    report['outsideFootVerticesChecked'] = sum(outside_vertices.values())
    report['outsideFootVerticesMissing'] = sum((outside_vertices - outside_after).values())
    if report['outsideFootVerticesMissing']:
        raise ValueError(f"Outside-foot vertices missing={report['outsideFootVerticesMissing']}.")
    if paint:
        from forefoot_paint import transfer
        triangulated = bmesh.ops.triangulate(bm, faces=paint_faces)['faces']
        report['collapsedNewFaces'] = sum(face.calc_area() < height * height * 1e-12 for face in triangulated)
        if report['collapsedNewFaces']:
            raise ValueError('The forefoot contains collapsed triangles.')
        from mathutils.bvhtree import BVHTree
        from intersections import strict_triangle_cross
        bm.verts.index_update()
        coordinates = np.asarray([tuple(v.co) for v in bm.verts])
        local_faces = [face for face in bm.faces if len(face.verts) == 3 and all(v.co.z < low[2] + .14 * height for v in face.verts)]
        triangles = [tuple(v.index for v in face.verts) for face in local_faces]
        triangulated_set = set(triangulated)
        changed = {index for index, face in enumerate(local_faces) if face in triangulated_set}
        tree = BVHTree.FromPolygons(coordinates.tolist(), triangles, all_triangles=True)
        pairs = {(min(a, b), max(a, b)) for a, b in tree.overlap(tree) if a != b and (a in changed or b in changed)}
        crossings = sum(strict_triangle_cross(coordinates[list(triangles[a])], coordinates[list(triangles[b])])
            for a, b in pairs if not (set(triangles[a]) & set(triangles[b])))
        report['localCrossingCheck'] = {'strictTransversePairsInvolvingNewFaces': crossings,
            'candidatePairs': len(pairs), 'limitation': 'Excludes coplanar contacts; no original-versus-result comparison.'}

        report['paintBake'] = transfer(obj, bm, triangulated, height, int(args.get('paintResolution', 2048)))
        report['paintTransferred'] = True
bm.to_mesh(obj.data); bm.free(); obj.data.update()
if shade_only:
    from mathutils.kdtree import KDTree
    trees = {}
    for label, sign in (('Left', 1), ('Right', -1)):
        settings = report['feet'][label]
        normal = np.asarray(settings['cutPlaneNormal'])
        projection = source_corner_points[:, :2] @ normal
        mask = ((source_corner_points[:, 0] - mid) * sign > 0) & (source_corner_points[:, 2] < low[2] + .14 * height) & (np.abs(projection - settings['cutPlaneOffset']) < height * .004)
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError('No source corner normals near the foot boundary.')
        tree = KDTree(len(indices))
        for position, index in enumerate(indices):
            tree.insert(source_corner_points[index], int(position))
        tree.balance()
        trees[label] = (tree, indices)
    obj.data.update()
    current = [value.vector.copy() for value in obj.data.corner_normals]
    from normal_blend import choose_normal
    graft_material = len(obj.data.materials) - 1
    graft_faces = [face for face in obj.data.polygons if face.material_index == graft_material]
    normal_sums = {}
    for face in graft_faces:
        for vertex_index in face.vertices:
            if vertex_index not in normal_sums:
                normal_sums[vertex_index] = mathutils.Vector((0, 0, 0))
            normal_sums[vertex_index] += face.normal * face.area
    changed_normals = 0
    for face in graft_faces:
        for loop_index in face.loop_indices:
            vertex_index = obj.data.loops[loop_index].vertex_index
            vertex = obj.data.vertices[vertex_index]
            label = 'Left' if vertex.co.x > mid else 'Right'
            settings = report['feet'][label]
            normal = settings['cutPlaneNormal']
            advance = vertex.co.x * normal[0] + vertex.co.y * normal[1] - settings['cutPlaneOffset']
            weight = max(0., min(1., 1. - max(0., advance) / (height * .012)))
            tree, indices = trees[label]
            choices = tree.find_n(vertex.co, 6) if weight > 0 else []
            donors = [(source_corner_normals[indices[match[1]]], match[2] / max(height, 1e-9)) for match in choices]
            current[loop_index] = mathutils.Vector(choose_normal(face.normal, normal_sums[vertex_index], donors, weight))
            changed_normals += 1
    inverted = sum(current[i].dot(face.normal) <= 0 for face in graft_faces for i in face.loop_indices)
    if inverted:
        raise ValueError('A graft corner normal faces away from its geometric face.')
    obj.data.normals_split_custom_set(current)
    report['boundaryNormalBlend'] = {'cornerNormalsChanged': changed_normals, 'invertedGraftCorners': inverted, 'widthInBodyHeights': .012,
        'note': 'Forefoot normals blend toward nearby original source corner normals; source body primitive is retained by assembly.'}
for label in ('Left', 'Right'):
    render_foot(label, 'Candidate')
if paint:
    scene.view_layers[0].material_override = None
    scene.display.shading.color_type = 'TEXTURE'
    for label in ('Left', 'Right'):
        render_foot(label, 'Painted')
# Only the diagnostic mesh is exported; the retained original is copied by the runner.
bpy.ops.object.select_all(action='DESELECT')
for item in [obj] + patches:
    item.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.export_scene.gltf(filepath=os.path.join(out, 'mesh.glb'), export_format='GLB', use_selection=True)
with open(os.path.join(out, 'forefoot-fit.json'), 'w') as stream:
    json.dump(report, stream, indent=2)
