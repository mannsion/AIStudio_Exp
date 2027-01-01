"""Unwrap continuous garment panels and their finite-thickness rims."""
import heapq
import math

import bmesh
import bpy


def unwrap_garment(piece, original_vertices, height, briefs):
    mesh = bmesh.new()
    mesh.from_mesh(piece.data)
    mesh.verts.ensure_lookup_table()
    mesh.edges.ensure_lookup_table()
    mesh.faces.ensure_lookup_table()
    def side(face):
        original = [vertex.index < original_vertices for vertex in face.verts]
        return 0 if all(original) else 1 if not any(original) else 2
    categories = {face: side(face) for face in mesh.faces}
    for edge in mesh.edges:
        edge.seam = len({categories[face] for face in edge.link_faces}) > 1
    for layer in (0, 1):
        faces = [face for face in mesh.faces if categories[face] == layer]
        edges = {edge for face in faces for edge in face.edges
                 if all(categories[face] == layer for face in edge.link_faces if categories[face] != 2)}
        boundary = {vertex for edge in edges if edge.seam for vertex in edge.verts}
        if not boundary:
            raise ValueError(f'{piece.name} has no panel boundary')
        low = min(vertex.co.z for vertex in boundary)
        high = max(vertex.co.z for vertex in boundary)
        top = [vertex for vertex in boundary if vertex.co.z > high - height * .015]
        bottom = [vertex for vertex in boundary if vertex.co.z < (low + (high - low) * .7 if briefs else low + height * .025)]
        if not top or not bottom:
            raise ValueError(f'{piece.name} has no distinct upper and lower hem')
        center_x = sum(vertex.co.x for vertex in boundary) / len(boundary)
        extent = max(abs(vertex.co.x - center_x) for vertex in boundary)
        directions = (-1, 1) if briefs else (0,)
        adjacency = {}
        for edge in edges:
            for a, b in (edge.verts, tuple(reversed(edge.verts))):
                adjacency.setdefault(a, []).append((b, edge))
        for direction in directions:
            target_x = center_x + extent * direction * .8
            def bias(vertex):
                return abs(vertex.co.x - target_x) / max(height, 1e-9)
            start = min(top, key=lambda vertex: bias(vertex) + (vertex.co.y / height if direction == 0 else 0))
            goals = {min(bottom, key=lambda vertex: bias(vertex))} if briefs else set(bottom)
            queue = [(0., start.index, start)]
            distance = {start: 0.}
            previous = {}
            end = None
            while queue:
                cost, _, vertex = heapq.heappop(queue)
                if cost != distance[vertex]:
                    continue
                if vertex in goals:
                    end = vertex
                    break
                for neighbor, edge in adjacency.get(vertex, ()):
                    step = edge.calc_length() * (1 + 15 * bias(neighbor))
                    value = cost + step
                    if value < distance.get(neighbor, math.inf):
                        distance[neighbor] = value
                        previous[neighbor] = (vertex, edge)
                        heapq.heappush(queue, (value, neighbor.index, neighbor))
            if end is None:
                raise ValueError(f'{piece.name} panel has no path between hems')
            for vertex in (start, end):
                for edge in vertex.link_edges:
                    if any(categories[face] == 2 for face in edge.link_faces):
                        edge.seam = True
            while end != start:
                end, edge = previous[end]
                edge.seam = True
        if briefs:
            # Separate the curved gusset from the front and back panels with
            # two continuous cuts joining the medial leg-opening boundaries.
            center_y = sum(vertex.co.y for vertex in boundary) / len(boundary)
            for front in (True, False):
                candidates = [vertex for vertex in bottom if (vertex.co.y <= center_y) == front]
                left = [vertex for vertex in candidates if vertex.co.x < center_x]
                right = [vertex for vertex in candidates if vertex.co.x > center_x]
                if not left or not right:
                    raise ValueError(f'{piece.name} has no paired gusset boundaries')
                def endpoint(vertex):
                    return abs(abs(vertex.co.x - center_x) - height * .025) + abs(vertex.co.z - low)
                start, goal = min(left, key=endpoint), min(right, key=endpoint)
                queue = [(0., start.index, start)]
                distance = {start: 0.}
                previous = {}
                while queue:
                    cost, _, vertex = heapq.heappop(queue)
                    if cost != distance[vertex]:
                        continue
                    if vertex == goal:
                        break
                    for neighbor, edge in adjacency.get(vertex, ()):
                        wrong_side = max((neighbor.co.y - center_y) * (1 if front else -1), 0.)
                        vertical = max(neighbor.co.z - low, 0.)
                        value = cost + edge.calc_length() * (1 + 12 * (wrong_side + vertical) / max(height, 1e-9))
                        if value < distance.get(neighbor, math.inf):
                            distance[neighbor] = value
                            previous[neighbor] = (vertex, edge)
                            heapq.heappush(queue, (value, neighbor.index, neighbor))
                if goal not in distance:
                    raise ValueError(f'{piece.name} gusset has no continuous seam')
                while goal != start:
                    goal, edge = previous[goal]
                    edge.seam = True
    mesh.to_mesh(piece.data)
    mesh.free()
    piece.data.update()
    bpy.ops.object.select_all(action='DESELECT')
    piece.select_set(True)
    bpy.context.view_layer.objects.active = piece
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', iterations=600, no_flip=True, correct_aspect=True, margin=.01)
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(margin=.01)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
