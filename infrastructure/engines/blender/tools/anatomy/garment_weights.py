"""Transfer a fitted body's final skin field to its nearby garment surfaces."""
import math

from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


def transfer(body, garments, bones, *, audit=False):
    points = [body.matrix_world @ vertex.co for vertex in body.data.vertices]
    height = max(point.z for point in points) - min(point.z for point in points)
    if height <= 1e-9:
        raise ValueError('Cannot transfer garment weights from a zero-height body')
    body.data.calc_loop_triangles()
    triangles = [tuple(triangle.vertices) for triangle in body.data.loop_triangles]
    if not triangles:
        raise ValueError('Cannot transfer garment weights without body triangles')
    tree = BVHTree.FromPolygons(points, triangles, all_triangles=True)
    body_names = {group.index: group.name for group in body.vertex_groups}
    source = [{body_names[group.group]: float(group.weight) for group in vertex.groups
               if body_names.get(group.group) in bones and group.weight > 0} for vertex in body.data.vertices]
    output = {}
    for obj in garments:
        assignments = []
        max_distance = max_discarded = 0.0
        distance_failures = discard_failures = 0
        for vertex in obj.data.vertices:
            point = obj.matrix_world @ vertex.co
            hit, _, face, distance = tree.find_nearest(point)
            if hit is None or not math.isfinite(distance):
                raise ValueError(f'{obj.name} vertex {vertex.index} is too far from the body for weight transfer')
            if distance > height * .01:
                distance_failures += 1
                if not audit:
                    raise ValueError(f'{obj.name} vertex {vertex.index} is too far from the body for weight transfer')
            indices = triangles[face]
            p, q, r = (points[index] for index in indices)
            bary = barycentric_transform(hit, p, q, r, Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
            if any(not math.isfinite(value) or value < -1e-5 or value > 1.00001 for value in bary):
                raise ValueError(f'{obj.name} vertex {vertex.index} has invalid body correspondence')
            weights = {}
            for index, share in zip(indices, bary):
                for name, weight in source[index].items():
                    weights[name] = weights.get(name, 0.0) + max(0.0, float(share)) * weight
            ordered = sorted(((name, value) for name, value in weights.items() if value > 1e-12), key=lambda item: (-item[1], item[0]))
            discarded = sum(value for _, value in ordered[4:])
            if discarded > .01:
                discard_failures += 1
                if not audit:
                    raise ValueError(f'{obj.name} vertex {vertex.index} would discard {discarded:.6g} garment influence mass')
            retained = ordered[:4]
            total = sum(value for _, value in retained)
            if total <= 1e-12:
                raise ValueError(f'{obj.name} vertex {vertex.index} has no body skin weights')
            assignments.append([(name, value / total) for name, value in retained])
            max_distance = max(max_distance, distance / height)
            max_discarded = max(max_discarded, discarded)
        obj.vertex_groups.clear()
        groups = {}
        for vertex, weights in zip(obj.data.vertices, assignments):
            for name, weight in weights:
                if name not in groups:
                    groups[name] = obj.vertex_groups.new(name=name)
                groups[name].add([vertex.index], weight, 'REPLACE')
        output[obj.name] = {'vertices': len(assignments), 'maxDistanceHeight': max_distance, 'maxDiscardedWeight': max_discarded,
                            'distanceFailures': distance_failures, 'discardFailures': discard_failures}
    return output
