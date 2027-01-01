"""Inside Blender: the finished quads saved as what later steps read: OBJ keeps the quads, GLB is the triangles every other tool takes."""
import bpy
import json
import sys

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=args['obj'], forward_axis='Y', up_axis='Z')
for obj in bpy.context.scene.objects:
    if obj.type == 'MESH':
        obj.data.shade_smooth()
# what QuadWild left open is closed, with quads where it can be: nothing later may see a hole. A patch it gave up on can be large, so what fills it is grown to the size of its neighbours and laid on the source
if args.get('fill'):
    import bmesh
    from mathutils.bvhtree import BVHTree

    def source_tree():
        if not args.get('source'):
            return None
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=args['source'])
        made = [item for item in bpy.data.objects if item not in before]
        graph = bpy.context.evaluated_depsgraph_get()
        found = [item for item in made if item.type == 'MESH']
        tree = None
        if found:
            data = found[0].evaluated_get(graph).to_mesh()
            matrix = found[0].matrix_world
            tree = BVHTree.FromPolygons([matrix @ vert.co for vert in data.vertices], [tuple(poly.vertices) for poly in data.polygons])
            found[0].evaluated_get(graph).to_mesh_clear()
        for item in made:
            bpy.data.objects.remove(item)
        return tree

    def crumbs_of(bm):
        seen, pieces = set(), []
        for vert in bm.verts:
            if vert in seen:
                continue
            seen.add(vert)
            stack, piece = [vert], []
            while stack:
                at = stack.pop()
                piece.append(at)
                for edge in at.link_edges:
                    other = edge.other_vert(at)
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            pieces.append(piece)
        pieces.sort(key=len, reverse=True)
        return [vert for piece in pieces[1:] if len(piece) < 0.01 * len(bm.verts) for vert in piece]

    def loops_of(edges):
        left, loops = set(edges), []
        while left:
            start = left.pop()
            stack, loop = [start], [start]
            while stack:
                edge = stack.pop()
                for vert in edge.verts:
                    for other in vert.link_edges:
                        if other in left:
                            left.remove(other)
                            stack.append(other)
                            loop.append(other)
            loops.append(loop)
        return loops

    def structured_fill(bm, edges, tree, matrix, usual):
        """Fit a small four-cornered boundary on its source, or leave it untouched."""
        import math
        if tree is None or len(edges) < 8 or len(edges) > 24:
            return False
        adjacent = {}
        for edge in edges:
            for vert in edge.verts:
                adjacent.setdefault(vert, []).append(edge)
        if len(adjacent) != len(edges) or any(len(items) != 2 for items in adjacent.values()):
            return False
        start = edges[0].verts[0]
        vertices, ordered = [start], []
        current, edge = start, edges[0]
        while True:
            ordered.append(edge)
            current = edge.other_vert(current)
            if current == start:
                break
            if current in vertices or len(ordered) >= len(edges):
                return False
            vertices.append(current)
            edge = next(item for item in adjacent[current] if item is not edge)
        if len(ordered) != len(edges):
            return False
        corners = []
        for i, vertex in enumerate(vertices):
            incoming = vertex.co - vertices[i - 1].co
            outgoing = vertices[(i + 1) % len(vertices)].co - vertex.co
            if min(incoming.length, outgoing.length) < 1e-12:
                return False
            dot = incoming.normalized().dot(outgoing.normalized())
            if dot <= 0.5:
                corners.append(i)
            elif dot < math.cos(math.radians(30)):
                return False
        if len(corners) != 4:
            return False
        counts = [(corners[(i + 1) % 4] - corners[i]) % len(vertices) for i in range(4)]
        if min(counts) < 2 or counts[0] != counts[2] or counts[1] != counts[3]:
            return False
        side = 0 if counts[0] >= counts[1] else 1
        def chain(index):
            return [(corners[index] + k) % len(vertices) for k in range(counts[index])]
        rail_indices = chain(side) + chain((side + 2) % 4)
        patch = bmesh.new()
        try:
            pv = [patch.verts.new(vert.co) for vert in vertices]
            pe = [patch.edges.new((pv[i], pv[(i + 1) % len(pv)])) for i in range(len(pv))]
            made = bmesh.ops.grid_fill(patch, edges=[pe[i] for i in rail_indices], mat_nr=0, use_smooth=False, use_interp_simple=False)['faces']
            if not made or any(len(edge.link_faces) != 1 for edge in pe):
                return False
            inverse = matrix.inverted()
            for vert in patch.verts:
                if vert in pv:
                    continue
                point, _, _, distance = tree.find_nearest(matrix @ vert.co)
                if point is None or (inverse @ point - vert.co).length > 2 * usual:
                    return False
                vert.co = inverse @ point
            patch.normal_update()
            # Orient the patch opposite its existing neighbor along a shared edge.
            old_loop = edges[0].link_loops[0]
            new_loop = pe[0].link_loops[0]
            if (old_loop.vert is vertices[0]) == (new_loop.vert is pv[0]):
                bmesh.ops.reverse_faces(patch, faces=made)
                patch.normal_update()
            normal_matrix = matrix.to_3x3().inverted().transposed()
            for face in made:
                if len(face.verts) != 4 or face.calc_area() <= 1e-12:
                    return False
                point, normal, _, distance = tree.find_nearest(matrix @ face.calc_center_median())
                if point is None or (inverse @ point - face.calc_center_median()).length > 2 * usual or (normal_matrix @ face.normal).normalized().dot(normal) < 0.9:
                    return False
                # Both triangles must agree with the quad normal; this rejects folds.
                v = [vert.co for vert in face.verts]
                if any((v[(i + 1) % 4] - v[i]).cross(v[(i + 2) % 4] - v[i]).dot(face.normal) <= 1e-12 for i in range(4)):
                    return False
            # Nonadjacent faces must not intersect, including across a folded patch.
            patch.verts.index_update()
            coords = [vert.co.copy() for vert in patch.verts]
            trees = [BVHTree.FromPolygons(coords, [[vert.index for vert in face.verts]]) for face in made]
            for i, first in enumerate(made):
                for j in range(i + 1, len(made)):
                    if set(first.verts).isdisjoint(made[j].verts) and trees[i].overlap(trees[j]):
                        return False
            mapping = {pv[i]: vertices[i] for i in range(len(pv))}
            for vert in patch.verts:
                if vert not in mapping:
                    mapping[vert] = bm.verts.new(vert.co)
            for face in made:
                bm.faces.new([mapping[vert] for vert in face.verts])
            return True
        finally:
            patch.free()

    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    tree = source_tree()
    boundary_count = nonmanifold_count = structured_count = 0
    distances, reversed_area, sampled_area = [], 0.0, 0.0
    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=max(obj.dimensions) * 1e-6)
        # a crumb of a piece is no part of a body
        crumbs = crumbs_of(bm)
        if crumbs:
            print(f'{len(crumbs)} vertices of crumbs go', flush=True)
            bmesh.ops.delete(bm, geom=crumbs, context='VERTS')
        lengths = sorted(edge.calc_length() for edge in bm.edges)
        usual = lengths[len(lengths) // 2]
        grown = []
        # a band left open has two edges of about one size around one middle: they are bridged, for a cap on each would leave a slit between the caps
        def middle(loop):
            total = None
            for edge in loop:
                for vert in edge.verts:
                    total = vert.co.copy() if total is None else total + vert.co
            return total / (2 * len(loop))
        big = sorted((loop for loop in loops_of([edge for edge in bm.edges if edge.is_boundary]) if len(loop) > 24), key=len, reverse=True)
        size = max(obj.dimensions)
        while len(big) >= 2:
            first = big.pop(0)
            partner = min(big, key=lambda loop: (middle(loop) - middle(first)).length)
            if (middle(partner) - middle(first)).length < 0.05 * size and 0.6 < len(partner) / len(first):
                big.remove(partner)
                grown += bmesh.ops.bridge_loops(bm, edges=first + partner)['faces']
        boundary = [edge for edge in bm.edges if edge.is_boundary]
        if boundary:
            for loop in loops_of(boundary):
                if structured_fill(bm, loop, tree, obj.matrix_world, usual):
                    structured_count += 1
            boundary = [edge for edge in bm.edges if edge.is_boundary]
        if boundary:
            made = bmesh.ops.holes_fill(bm, edges=boundary, sides=0)['faces']
            large = [face for face in made if len(face.verts) > 24]
            small = [face for face in made if len(face.verts) <= 24]
            print(f'{len(made)} holes closed, the largest of {max((len(face.verts) for face in made), default=0)} edges', flush=True)
            if small:
                filled = bmesh.ops.triangulate(bm, faces=small)['faces']
                bmesh.ops.join_triangles(bm, faces=filled, angle_face_threshold=3.14, angle_shape_threshold=3.14, cmp_seam=False, cmp_sharp=False, cmp_uvs=False, cmp_vcols=False, cmp_materials=False)
            grown += large
        if grown and tree is not None:
            for face in bm.faces:
                face.tag = False

            def mark(geom):
                for item in geom:
                    if isinstance(item, bmesh.types.BMFace):
                        item.tag = True

            def region():
                return [face for face in bm.faces if face.tag]

            def inside():
                return [vert for vert in bm.verts if vert.link_faces and all(face.tag for face in vert.link_faces)]

            def lay(verts):
                for vert in verts:
                    nearest = tree.find_nearest(vert.co)[0]
                    if nearest is not None:
                        vert.co = nearest

            mark(bmesh.ops.triangulate(bm, faces=grown)['faces'])
            for _ in range(8):
                # (only edges wholly inside: the edge of the region is shared with the quads around it, and stays as it is)
                edges = [edge for edge in bm.edges if edge.calc_length() > 1.4 * usual and edge.link_faces and all(face.tag for face in edge.link_faces)]
                if not edges:
                    break
                mark(bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=False, quad_corner_type='STRAIGHT_CUT')['geom'])
                mark(bmesh.ops.triangulate(bm, faces=[face for face in region() if len(face.verts) > 3])['faces'])
                lay(inside())
                now = region()
                mark(bmesh.ops.beautify_fill(bm, faces=now, edges=[edge for edge in bm.edges if edge.link_faces and all(face.tag for face in edge.link_faces)])['geom'])
            for _ in range(4):
                bmesh.ops.smooth_vert(bm, verts=inside(), factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
                lay(inside())
            print(f'The large holes took {len(region())} faces, laid on the source', flush=True)
        # whatever the fills left: an edge with a third face loses its smallest, and what that opens is closed again
        for _ in range(4):
            for edge in list(bm.edges):
                while len(edge.link_faces) > 2:
                    bm.faces.remove(min(edge.link_faces, key=lambda face: face.calc_area()))
            bmesh.ops.delete(bm, geom=[edge for edge in bm.edges if not edge.link_faces], context='EDGES')
            boundary = [edge for edge in bm.edges if edge.is_boundary]
            if not boundary:
                break
            bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
            # (a hole that touches another at one corner is no simple loop for holes_fill: each is walked round and closed by hand)
            at = {}
            for edge in [edge for edge in bm.edges if edge.is_boundary]:
                for vert in edge.verts:
                    at.setdefault(vert, []).append(edge)
            used, made = set(), []
            for first in {edge for edges in at.values() for edge in edges}:
                if first in used:
                    continue
                used.add(first)
                start, vert = first.verts[0], first.verts[1]
                loop = [start]
                while vert is not start:
                    loop.append(vert)
                    following = next((edge for edge in at[vert] if edge not in used), None)
                    if following is None:
                        loop = None
                        break
                    used.add(following)
                    vert = following.other_vert(vert)
                if loop and len(loop) >= 3:
                    try:
                        made.append(bm.faces.new(loop))
                    except ValueError:
                        pass
            if made:
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        # Diagnostics only: calibrated acceptance limits need examples of good and torn outputs.
        if tree is not None:
            bm.normal_update()
            faces = list(bm.faces)
            step = max(1, len(faces) // 10000)
            normal_matrix = obj.matrix_world.to_3x3().inverted().transposed()
            for face in faces[::step]:
                point = obj.matrix_world @ face.calc_center_median()
                nearest, normal, _, distance = tree.find_nearest(point)
                if nearest is None:
                    continue
                distances.append(float(distance / max(size, 1e-12)))
                area = face.calc_area()
                sampled_area += area
                if (normal_matrix @ face.normal).dot(normal) < 0:
                    reversed_area += area
        boundary_count += sum(1 for edge in bm.edges if edge.is_boundary)
        nonmanifold_count += sum(1 for edge in bm.edges if len(edge.link_faces) > 2)
        left = sum(1 for edge in bm.edges if edge.is_boundary or len(edge.link_faces) > 2)
        if left:
            print(f'{left} edges stay open or doubled', flush=True)
        bm.to_mesh(obj.data)
        bm.free()
    if args.get('metrics'):
        findings = []
        if boundary_count:
            findings.append(f'{boundary_count} boundary edges remain open')
        if nonmanifold_count:
            findings.append(f'{nonmanifold_count} edges have more than two faces')
        metrics = {'boundaryEdges': boundary_count, 'nonManifoldEdges': nonmanifold_count, 'structuredFills': structured_count, 'quality': {'accepted': not findings, 'findings': findings}}
        if distances:
            distances.sort()
            metrics['sourceDistance95'] = distances[int((len(distances) - 1) * 0.95)]
            metrics['sourceDistance99'] = distances[int((len(distances) - 1) * 0.99)]
            metrics['sourceDistanceMax'] = distances[-1]
            metrics['sourceReversedArea'] = reversed_area / max(sampled_area, 1e-12)
            metrics['sourceSamples'] = len(distances)
        with open(args['metrics'], 'w') as file:
            json.dump(metrics, file)
    bpy.ops.wm.obj_export(filepath=args['obj'], export_materials=False, export_uv=False, export_normals=False, forward_axis='Y', up_axis='Z')
bpy.ops.export_scene.gltf(filepath=args['glb'], export_format='GLB', export_yup=True, export_materials='NONE', export_apply=False)
